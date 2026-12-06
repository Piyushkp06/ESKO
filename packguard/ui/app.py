from __future__ import annotations

import html
import os
from pathlib import Path
from typing import Any, Literal

import streamlit as st
import yaml
from PIL import Image, ImageDraw
from pydantic import ValidationError

from packguard.chat.agent import prepare_finding_question, run_agent_turn
from packguard.chat.tools import ChatToolContext
from packguard.evidence.overlay import create_page_overlays
from packguard.llm.factory import create_provider
from packguard.llm.groq_adapter import groq_is_configured
from packguard.llm.provider import CacheMissError, ProviderError
from packguard.models import ArtworkModel, ProductSpec, Rule
from packguard.specs import load_product_spec_bytes
from packguard.rules.compiler import (
    CompiledRuleCandidate,
    compile_text,
    dry_run_rules,
    extract_document_text,
)
from packguard.rules.loader import load_rulebook, merge_rulebooks
from packguard.rules.schema import Rulebook, RulebookDocument
from packguard.ui.service import (
    AnalysisState,
    load_analysis_state,
    load_human_decisions,
    rerun_rule,
    rule_thresholds,
    run_analysis,
    run_id,
    save_human_decision,
    update_rule_thresholds,
)

ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = ROOT / "runs" / "ui"
_VERDICT_META = {
    "fail": ("✕", "FAIL"),
    "needs_review": ("⚠", "REVIEW"),
    "pass": ("✓", "PASS"),
}

_REGULATIONS = {
    "INDIA Regulation": ("in_fssai_comprehensive.yaml", "IN"),
    "US Regulation": ("us_fda_comprehensive.yaml", "US"),
}


def _read_spec(uploaded: Any) -> tuple[ProductSpec, bytes, str]:
    content = uploaded.getvalue()
    name = Path(uploaded.name).name
    return load_product_spec_bytes(content, name), content, name


def _read_regulation(
    selected: str,
) -> tuple[Rulebook, bytes, str, str]:
    try:
        filename, market = _REGULATIONS[selected]
    except KeyError as error:
        raise ValueError(f"Unsupported regulation selection: {selected}") from error
    path = ROOT / "data" / "rulebooks" / filename
    return load_rulebook(path), path.read_bytes(), path.name, market


def _inherit_rulebook_markets(rulebook: Rulebook) -> Rulebook:
    return rulebook.model_copy(
        update={
            "rules": [
                rule.model_copy(update={"markets": rule.markets or rulebook.markets})
                for rule in rulebook.rules
            ]
        }
    )


def _read_supplemental_rulebook(
    uploaded: Any,
    selected: str,
) -> tuple[Rulebook | None, bytes, str]:
    if uploaded is not None:
        content = uploaded.getvalue()
        name = Path(uploaded.name).name
        payload = yaml.safe_load(content)
        if not isinstance(payload, dict):
            raise ValueError(f"Rulebook must be a YAML mapping: {name}")
        return (
            _inherit_rulebook_markets(Rulebook.model_validate(payload)),
            content,
            name,
        )
    if selected == "None":
        return None, b"", ""
    if selected == "Company brand demo":
        path = ROOT / "data" / "rulebooks" / "company_brand_demo.yaml"
    elif selected.startswith("Compiled: "):
        name = Path(selected.removeprefix("Compiled: ")).name
        path = ROOT / "runs" / "compiled" / name
    else:
        raise ValueError(f"Unsupported supplemental rulebook: {selected}")
    return load_rulebook(path), path.read_bytes(), path.name


def _safe_write_input(run_dir: Path, group: str, name: str, content: bytes) -> Path:
    directory = run_dir / "inputs" / group
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / Path(name).name
    path.write_bytes(content)
    return path


def _available_runs() -> list[Path]:
    if not RUNS_DIR.is_dir():
        return []
    return sorted(
        (
            path
            for path in RUNS_DIR.iterdir()
            if path.is_dir() and (path / "analysis.json").is_file()
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )


def _cache_default() -> str:
    configured = os.getenv("LLM_CACHE_DIR")
    if configured:
        return str(Path(configured).expanduser())
    return str(ROOT / "tests" / "fixtures" / "llm_cache")


def _live_cache_default() -> str:
    configured = os.getenv("LLM_CACHE_DIR")
    if configured:
        return str(Path(configured).expanduser())
    return str(ROOT / "runs" / "llm_cache")


def _threshold_values_from_form(
    rule: Rule,
    form_prefix: str,
) -> dict[tuple[str, ...], float]:
    values: dict[tuple[str, ...], float] = {}
    for path, current in rule_thresholds(rule):
        key = form_prefix + "-" + "-".join(path)
        values[path] = st.number_input(
            ".".join(path),
            min_value=0.0,
            value=float(current),
            format="%.3f",
            key=key,
        )
    return values


def _finding_text(artwork: ArtworkModel, finding: dict[str, Any]) -> str:
    bbox = finding["bbox"]
    contained = [
        block
        for block in artwork.text
        if block.bbox.page == bbox["page"]
        and block.bbox.x0 >= bbox["x0"]
        and block.bbox.y0 >= bbox["y0"]
        and block.bbox.x1 <= bbox["x1"]
        and block.bbox.y1 <= bbox["y1"]
    ]
    return "; ".join(
        f"{block.text} (x-height {block.x_height_mm:.2f} mm)"
        if block.x_height_mm is not None
        else block.text
        for block in contained
    ) or str(finding.get("title", "No extracted text in this region"))


def _readiness(report: dict[str, Any]) -> None:
    readiness = str(report["readiness"])
    icon, label = {
        "READY": ("✓", "READY FOR RELEASE"),
        "READY_PENDING_REVIEW": ("⚠", "READY — PENDING HUMAN REVIEW"),
        "NOT_READY": ("✕", "NOT READY — ACTION REQUIRED"),
    }[readiness]
    css_class = readiness.casefold()
    meta = (
        f"{html.escape(str(report.get('product', '')))} · "
        f"SKU {html.escape(str(report.get('sku', '')))} · "
        f"Market {html.escape(str(report.get('market', '')))} · "
        f"{html.escape(str(report.get('rulebook', '')))}"
    )
    st.markdown(
        f'<div class="readiness {css_class}">'
        f'<div class="readiness-title">{icon} &nbsp; {label}</div>'
        f'<div class="readiness-meta">{meta}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _render_summary(state: AnalysisState) -> None:
    report = state.report
    _readiness(report)
    counts = report["counts"]
    total_rules = counts["pass"] + counts["fail"] + counts["review"]
    metrics = st.columns(4)
    card_specs = [
        ("pass", "✓ PASS", counts["pass"], "#188038"),
        ("fail", "✕ FAIL", counts["fail"], "#b3261e"),
        ("review", "⚠ NEEDS REVIEW", counts["review"], "#a56a00"),
        ("total", "≡ TOTAL RULES", total_rules, "#2563eb"),
    ]
    for column, (_, label, value, accent) in zip(metrics, card_specs):
        column.markdown(
            f'<div class="kpi-card" style="border-top: 4px solid {accent};">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("")
    issue_cols = st.columns(2)
    blocking = [
        finding
        for finding in report["findings"]
        if finding["verdict"] == "fail"
    ]
    reviews = [
        finding
        for finding in report["findings"]
        if finding["verdict"] == "needs_review"
    ]
    with issue_cols[0]:
        st.subheader("Blocking issues")
        if not blocking:
            st.success("No blocking failures identified.")
        for finding in blocking[:5]:
            st.markdown(
                f"- **✕ {finding['rule_id']}** — {finding['title']} "
                f"*(conf {finding['confidence']:.2f})*"
            )
    with issue_cols[1]:
        st.subheader("Pending human review")
        if not reviews:
            st.success("No items pending human review.")
        for finding in reviews[:5]:
            st.markdown(
                f"- **⚠ {finding['rule_id']}** — {finding['title']} "
                f"*(conf {finding['confidence']:.2f})*"
            )

    st.divider()
    st.subheader("Export & downloads")
    report_html = state.run_dir / "report.html"
    report_json = state.run_dir / "report.json"
    download_columns = st.columns(2 + len(report["annotated_pages"]))
    download_columns[0].download_button(
        "Download HTML report",
        data=report_html.read_bytes(),
        file_name="packguard-report.html",
        mime="text/html",
        key="download-html-report",
        use_container_width=True,
    )
    download_columns[1].download_button(
        "Download JSON report",
        data=report_json.read_bytes(),
        file_name="packguard-report.json",
        mime="application/json",
        key="download-json-report",
        use_container_width=True,
    )
    for index, relative_path in enumerate(report["annotated_pages"], start=1):
        path = state.run_dir / relative_path
        download_columns[1 + index].download_button(
            f"Annotated page {index} (PNG)",
            data=path.read_bytes(),
            file_name=f"annotated-page-{index}.png",
            mime="image/png",
            key=f"download-annotated-{index}",
            use_container_width=True,
        )


def _render_findings(state: AnalysisState) -> None:
    findings = state.report["findings"]
    verdicts = sorted({finding["verdict"] for finding in findings})
    severities = sorted({finding["severity"] for finding in findings})
    categories = sorted({finding["category"] for finding in findings})
    panels = sorted({finding.get("panel") or "Unassigned" for finding in findings})
    filters = st.columns(4)
    selected_verdicts = filters[0].multiselect(
        "Verdict", verdicts, default=verdicts, format_func=lambda value: _VERDICT_META[value][1]
    )
    selected_severities = filters[1].multiselect(
        "Severity", severities, default=severities
    )
    selected_categories = filters[2].multiselect(
        "Category", categories, default=categories
    )
    selected_panels = filters[3].multiselect("Panel", panels, default=panels)
    decisions = {
        item["finding_id"]: item for item in load_human_decisions(state.run_dir)
    }

    visible = [
        finding
        for finding in findings
        if finding["verdict"] in selected_verdicts
        and finding["severity"] in selected_severities
        and finding["category"] in selected_categories
        and (finding.get("panel") or "Unassigned") in selected_panels
    ]
    if not visible:
        st.info("No findings match the selected filters.")
    for finding in visible:
        icon, label = _VERDICT_META[finding["verdict"]]
        with st.container(border=True):
            st.markdown(
                f'<div class="finding-heading {finding["verdict"]}">'
                f'{icon} &nbsp; {label} &nbsp; {html.escape(finding["rule_id"])}'
                f' — {html.escape(finding["title"])}</div>',
                unsafe_allow_html=True,
            )
            st.caption(
                f"Severity: {finding['severity']} · Category: {finding['category']} · "
                f"Panel: {finding.get('panel') or 'Unassigned'} · "
                f"Confidence: {finding['confidence']:.3f} · "
                f"Reason codes: {', '.join(finding['reason_codes']) or 'none'}"
            )
            columns = st.columns(2)
            columns[0].markdown("**Observed**")
            columns[0].json(finding["observed"], expanded=False)
            columns[1].markdown("**Required**")
            columns[1].json(finding["expected"], expanded=False)
            citation = finding["rule_citation"]
            st.markdown(
                f"**{citation['doc']}**"
                + (f" · {citation['clause']}" if citation.get("clause") else "")
            )
            st.markdown(f"> {citation['quote']}")
            image_columns = st.columns(min(3, max(1, len(finding["evidence"]))))
            for index, evidence in enumerate(finding["evidence"]):
                image_path = state.run_dir / evidence["crop_path"]
                if image_path.is_file():
                    image_columns[index % len(image_columns)].image(
                        str(image_path),
                        caption=f"Page {evidence['bbox']['page']} evidence",
                    )
            st.markdown(f"**Why it matters:** {finding['explanation']}")
            st.markdown(f"**Fix:** {finding['fix']}")
            old_decision = decisions.get(finding["id"])
            if old_decision:
                disposition = old_decision["decision"].capitalize()
                st.info(f"Human disposition: {disposition}. Note: {old_decision['note']}")
            st.caption(
                "Human dispositions are recorded separately and do not rewrite the "
                "automated verdict or release readiness."
            )

            if st.button(
                "Ask about this in Chat",
                key=f"ask-{finding['id']}",
                help="Queue this finding as context in the Chat tab.",
            ):
                st.session_state["chat_context"] = {
                    "finding_id": finding["id"],
                    "rule_id": finding["rule_id"],
                    "question": prepare_finding_question(finding["id"]),
                }
            with st.form(f"decision-form-{finding['id']}"):
                note = st.text_area(
                    "Required note for acceptance or override",
                    key=f"decision-note-{finding['id']}",
                )
                btn_cols = st.columns(2)
                accepted = btn_cols[0].form_submit_button(
                    "Accept", type="secondary", use_container_width=True
                )
                overridden = btn_cols[1].form_submit_button(
                    "Override", type="primary", use_container_width=True
                )
                if accepted or overridden:
                    try:
                        save_human_decision(
                            state.run_dir,
                            finding_id=finding["id"],
                            rule_id=finding["rule_id"],
                            decision="accepted" if accepted else "overridden",
                            note=note,
                        )
                    except ValueError as exc:
                        st.error(str(exc))
                    else:
                        st.success("Human decision saved to this run and report.")
                        st.rerun()


def _draw_highlight(
    image_path: Path,
    finding: dict[str, Any] | None,
    output_path: Path,
    page_number: int,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    if finding:
        draw = ImageDraw.Draw(image)
        width, height = image.size
        for evidence in finding["evidence"]:
            bbox = evidence["bbox"]
            if bbox["page"] != page_number:
                continue
            x0, y0, x1, y1 = (
                round(bbox["x0"] * width),
                round(bbox["y0"] * height),
                round(bbox["x1"] * width),
                round(bbox["y1"] * height),
            )
            draw.rectangle((x0, y0, x1, y1), outline=(22, 111, 190), width=8)
    image.save(output_path, format="PNG", optimize=False)
    return output_path


def _render_artwork_viewer(state: AnalysisState) -> None:
    findings = state.report["findings"]
    available_verdicts = sorted({item["verdict"] for item in findings})
    available_categories = sorted({item["category"] for item in findings})
    options = st.columns(2)
    selected_verdicts = options[0].multiselect(
        "Show verdicts",
        available_verdicts,
        default=available_verdicts,
        format_func=lambda value: f"{_VERDICT_META[value][0]} {_VERDICT_META[value][1]}",
    )
    selected_categories = options[1].multiselect(
        "Show categories",
        available_categories,
        default=available_categories,
    )
    visible = [
        item
        for item in findings
        if item["verdict"] in selected_verdicts
        and item["category"] in selected_categories
    ]
    if not state.artwork.pages:
        st.info("No artwork pages are available.")
        return
    page_number = st.selectbox(
        "Page",
        options=list(range(1, len(state.artwork.pages) + 1)),
        format_func=lambda value: f"Page {value}",
    )
    page_findings = [
        item
        for item in visible
        if any(
            evidence["bbox"]["page"] == page_number for evidence in item["evidence"]
        )
    ]
    overlay_dir = state.run_dir / "viewer" / (
        f"page_{page_number}_{len(page_findings)}"
    )
    overlays = create_page_overlays(
        state.artwork,
        page_findings,
        overlay_dir,
    )
    selected_id = st.session_state.get("highlight_finding_id")
    selected = next(
        (item for item in page_findings if item["id"] == selected_id),
        None,
    )
    image_path = _draw_highlight(
        overlays[page_number - 1],
        selected,
        state.run_dir / "viewer" / f"highlighted_page_{page_number}.png",
        page_number,
    )
    st.image(str(image_path), caption=f"Annotated artwork page {page_number}")
    st.caption(
        "Verdicts use both colour and a symbol. Numbered buttons select a finding "
        "and highlight its evidence."
    )
    if page_findings:
        button_columns = st.columns(min(6, len(page_findings)))
        for index, finding in enumerate(page_findings):
            icon, _ = _VERDICT_META[finding["verdict"]]
            help_text = _finding_text(state.artwork, finding)
            if button_columns[index % len(button_columns)].button(
                f"{icon} #{finding['number']} {finding['rule_id']}",
                key=f"viewer-tag-{finding['id']}",
                help=help_text,
            ):
                st.session_state["highlight_finding_id"] = (
                    None if selected_id == finding["id"] else finding["id"]
                )
        if selected:
            selected_label = _VERDICT_META[selected["verdict"]][1]
            st.markdown(
                f"**Selected #{selected['number']} — {selected['rule_id']}** "
                f"({selected_label})"
            )
            st.write(_finding_text(state.artwork, selected))
            st.json({"observed": selected["observed"], "expected": selected["expected"]})


def _render_rulebook(state: AnalysisState) -> AnalysisState:
    updated_state = state
    for rule in state.rulebook.rules:
        with st.expander(f"{rule.id} — {rule.title}"):
            st.caption(
                f"{rule.source.doc}"
                + (f" · {rule.source.clause}" if rule.source.clause else "")
            )
            st.markdown(f"> {rule.source.quote}")
            thresholds = rule_thresholds(rule)
            if not thresholds:
                st.caption("No editable numeric thresholds in this rule.")
                continue
            with st.form(f"threshold-form-{rule.id}"):
                new_values = _threshold_values_from_form(
                    rule,
                    f"threshold-{rule.id}",
                )
                submitted = st.form_submit_button(
                    f"Save and re-run {rule.id}",
                    type="primary",
                )
            if submitted:
                new_rule = update_rule_thresholds(rule, new_values)
                if new_rule.check == rule.check:
                    st.info("Thresholds are unchanged.")
                    continue
                updated_state = rerun_rule(updated_state, rule.id, new_rule)
                st.session_state["active_run_dir"] = str(updated_state.run_dir)
                st.success(
                    f"Re-ran only {rule.id}; the updated report is saved in this run."
                )
                st.rerun()
    _render_compiler(state)
    return updated_state


def _render_compiler(state: AnalysisState) -> None:
    st.subheader("Compile rules from a document")
    uploaded = st.file_uploader(
        "Upload a regulation or internal guideline",
        type=["pdf", "docx", "md", "markdown", "txt"],
        key="compiler-document-upload",
    )
    pasted_text = st.text_area(
        "Or paste rule text",
        key="compiler-pasted-text",
        height=120,
    )
    if st.button("Compile and dry-run on current artwork", key="compile-rules"):
        if uploaded is None and not pasted_text.strip():
            st.error("Upload a document or paste text before compiling.")
        else:
            document_name = (
                Path(uploaded.name).name
                if uploaded is not None
                else "Demo internal guideline.txt"
            )
            try:
                text = (
                    extract_document_text(document_name, uploaded.getvalue())
                    if uploaded is not None
                    else pasted_text
                )
                provider = create_provider(
                    state.llm_mode,
                    cache_dir=state.cache_dir,
                )
                compilation = compile_text(text, document_name, provider)
                dry_runs = dry_run_rules(
                    [candidate.rule for candidate in compilation.candidates],
                    state.artwork,
                    state.spec,
                )
            except (
                FileNotFoundError,
                OSError,
                ProviderError,
                ValueError,
                ValidationError,
            ) as error:
                st.error(f"Rule compilation or artwork dry-run failed: {error}")
            else:
                st.session_state.pop("compiler-review-table", None)
                verdict_by_rule = {
                    item.rule_id: item.verdict for item in dry_runs
                }
                candidates = [
                    candidate.model_copy(
                        update={
                            "dry_run_verdict": verdict_by_rule[candidate.rule.id]
                        }
                    ).model_dump(mode="json")
                    for candidate in compilation.candidates
                ]
                st.session_state["compiler-review"] = {
                    "document_name": document_name,
                    "candidates": candidates,
                    "discarded": compilation.discarded,
                }
                st.rerun()

    review = st.session_state.get("compiler-review")
    if not review:
        return
    for message in review["discarded"]:
        st.warning(message)
    candidates = [
        CompiledRuleCandidate.model_validate(item)
        for item in review["candidates"]
    ]
    if not candidates:
        st.info("No verbatim rules were compiled from this document.")
        return

    table_rows = [
        {
            "decision": candidate.decision,
            "rule_id": candidate.rule.id,
            "title": candidate.rule.title,
            "check_type": candidate.rule.check.type or "all",
            "dry_run": candidate.dry_run_verdict or "not run",
            "source_quote": candidate.rule.source.quote,
        }
        for candidate in candidates
    ]
    reviewed = st.data_editor(
        table_rows,
        key="compiler-review-table",
        hide_index=True,
        disabled=["rule_id", "title", "check_type", "dry_run", "source_quote"],
        column_config={
            "decision": st.column_config.SelectboxColumn(
                "Review decision",
                options=["pending", "accept", "edit", "reject"],
                required=True,
            )
        },
        use_container_width=True,
    )
    reviewed_rows: list[dict[str, str]] = reviewed
    edited_yaml: dict[int, str] = {}
    for index, row in enumerate(reviewed_rows):
        if row["decision"] != "edit":
            continue
        candidate = candidates[index]
        st.text_area(
            f"Edit YAML for {candidate.rule.id}",
            value=yaml.safe_dump(
                candidate.rule.model_dump(mode="json", exclude_none=True),
                sort_keys=False,
                allow_unicode=True,
            ),
            key=f"compiler-rule-edit-{candidate.rule.id}",
        )
        edited_yaml[index] = st.session_state[
            f"compiler-rule-edit-{candidate.rule.id}"
        ]

    if st.button("Save accepted rules to rulebook.yaml", key="save-compiled-rules"):
        accepted: list[Rule] = []
        try:
            for index, row in enumerate(reviewed_rows):
                if row["decision"] == "accept":
                    accepted.append(candidates[index].rule)
                elif row["decision"] == "edit":
                    rule = Rule.model_validate(yaml.safe_load(edited_yaml[index]))
                    if rule.source.quote not in candidates[index].chunk_text:
                        raise ValueError(
                            f"{rule.id}: edited source.quote is not verbatim in its source chunk."
                        )
                    accepted.append(rule)
            if not accepted:
                raise ValueError("Accept or edit at least one rule before saving.")
            dry_run_rules(accepted, state.artwork, state.spec)
            book = Rulebook(
                rulebook="compiled_rulebook",
                version="1.0",
                market=state.spec.market,
                documents=[RulebookDocument(id=review["document_name"])],
                rules=accepted,
            )
            output = ROOT / "runs" / "compiled" / "rulebook.yaml"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                yaml.safe_dump(
                    book.model_dump(mode="json", by_alias=True, exclude_none=True),
                    sort_keys=False,
                    allow_unicode=True,
                ),
                encoding="utf-8",
            )
        except (OSError, TypeError, ValueError, ValidationError, yaml.YAMLError) as error:
            st.error(f"Could not save the reviewed rulebook: {error}")
        else:
            st.success(
                "Saved only accepted rules. Select Compiled: rulebook.yaml under "
                "Optional supplemental rules to use it with either regulation."
            )
            st.session_state.pop("compiler-review", None)
            st.rerun()


def _render_chat(state: AnalysisState) -> None:
    st.subheader("Grounded chat")
    findings = state.report.get("findings", [])
    queued = st.session_state.get("chat_context")
    if queued:
        st.markdown(
            f"**Focused on {queued['rule_id']}** (finding {queued['finding_id']})"
        )
        st.caption(f"Suggested question: {queued['question']}")
        if st.button(
            "Ask the suggested question",
            key=f"chat-queued-{state.run_dir.name}",
        ):
            st.session_state["chat-pending-question"] = queued["question"]
            st.rerun()

    finding_options = [item["id"] for item in findings] + ["__all__"]
    finding_labels = {
        item["id"]: f"{item['rule_id']} · {_VERDICT_META[item['verdict']][1]} · {item['title']}"
        for item in findings
    }
    finding_labels["__all__"] = "All findings (general)"
    default_focus = (
        queued.get("finding_id")
        if queued and queued.get("finding_id") in finding_labels
        else next(
            (item["id"] for item in findings if item["verdict"] == "fail"),
            next(
                (item["id"] for item in findings if item["verdict"] == "needs_review"),
                finding_options[0],
            ),
        )
    )
    selected_focus = st.selectbox(
        "Focus finding",
        finding_options,
        index=finding_options.index(default_focus),
        format_func=lambda fid: finding_labels.get(fid, fid),
        key=f"chat-focus-{state.run_dir.name}",
    )
    focused_id = None if selected_focus == "__all__" else selected_focus
    finding = next(
        (
            item
            for item in findings
            if item["id"] == focused_id
        ),
        None,
    )
    focused_panel = (finding or {}).get("panel") or "front_pdp"
    history_key = f"chat-history-{state.run_dir.name}"
    messages = st.session_state.setdefault(history_key, [])
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("tool_calls"):
                with st.expander("Tool calls and results"):
                    st.json(
                        {
                            "calls": message["tool_calls"],
                            "outputs": message.get("tool_outputs", []),
                        }
                    )
            citations = message.get("citations")
            if citations:
                st.caption(f"Cited ids: {', '.join(citations)}")

    st.caption(
        "Answers use the report, selected rulebook, product spec, and extracted artwork. "
        "Regulatory interpretation must be confirmed by the regulatory team."
    )
    suggestion_columns = st.columns(4)
    suggestions = (
        "Why is this a fail?",
        "What clause is this from?",
        "What would fix it?",
        f"What if the {focused_panel} panel shrinks 10%?",
    )
    for index, suggestion in enumerate(suggestions):
        if suggestion_columns[index].button(
            suggestion,
            key=f"chat-suggestion-{state.run_dir.name}-{index}",
        ):
            if focused_id and index < 3:
                question = suggestion.replace("this", focused_id)
                if index == 0:
                    question = f"Why is {focused_id} a fail?"
                elif index == 1:
                    question = f"What clause is finding {focused_id} from?"
                else:
                    question = f"What would fix finding {focused_id}?"
            else:
                question = suggestion
            st.session_state["chat-pending-question"] = question
            st.rerun()

    question = st.chat_input("Ask about this review")
    pending = st.session_state.pop("chat-pending-question", None)
    if pending:
        question = pending
    if not question:
        return

    messages.append({"role": "user", "content": question})
    chat_context = ChatToolContext(
        report=state.report,
        rulebook=state.rulebook,
        artwork=state.artwork,
        spec=state.spec,
        check_results=state.results,
        focus_finding_id=focused_id,
    )
    provider = create_provider(state.llm_mode, cache_dir=state.cache_dir)
    try:
        with st.spinner("Generating grounded answer..."):
            turn = run_agent_turn(
                question,
                chat_context,
                provider,
                history=messages[:-1][-10:],
            )
    except (FileNotFoundError, ProviderError, ValueError) as error:
        st.error(f"Could not answer from the configured chat provider: {error}")
        return
    messages.append(
        {
            "role": "assistant",
            "content": turn.answer,
            "tool_calls": turn.tool_calls,
            "tool_outputs": turn.tool_outputs,
            "citations": (
                turn.cited_finding_ids
                + turn.cited_rule_ids
                + turn.cited_element_ids
            ),
        }
    )
    st.rerun()


def _render_run(state: AnalysisState) -> None:
    if any(
        "VISUAL_EXTRACTION_UNAVAILABLE" in page.reason_codes
        for page in state.artwork.pages
    ):
        st.warning(
            "No matching cached vision response was available. PackGuard used "
            "local text and template extraction only; any passing findings were "
            "downgraded to needs review. Verify symbols, claims, and other visual "
            "details manually before relying on this report."
        )
    st.info(
        "The FDA Food Labeling Guide and FSSAI Packaging and Labelling Regulations "
        "are the two selectable references. The built-in YAML checks are illustrative, "
        "are not complete transcriptions of those PDFs, and are not legal advice."
    )
    tabs = st.tabs(
        ["Summary", "Findings", "Artwork viewer", "Rulebook", "Chat"]
    )
    with tabs[0]:
        _render_summary(state)
    with tabs[1]:
        _render_findings(state)
    with tabs[2]:
        _render_artwork_viewer(state)
    with tabs[3]:
        _render_rulebook(state)
    with tabs[4]:
        _render_chat(state)


def _sidebar() -> AnalysisState | None:
    st.sidebar.header("New artwork review")
    st.sidebar.markdown("## 🛡️ PackGuard")
    st.sidebar.caption("Packaging artwork compliance review")
    st.sidebar.divider()
    artwork_upload = st.sidebar.file_uploader(
        "Upload artwork",
        type=["pdf", "png", "jpg", "jpeg"],
        key="artwork-upload",
    )

    spec_upload = st.sidebar.file_uploader(
        "Upload product spec (YAML or XLSX)",
        type=["yaml", "yml", "xlsx"],
        help=(
            "Upload a verified product spec for this exact product. "
            "The spec supplies expected ingredients, quantity, nutrition, and "
            "claims; it is not inferred from the artwork."
        ),
        key="spec-upload",
    )

    selected_regulation = st.sidebar.selectbox(
        "Regulation",
        list(_REGULATIONS),
        key="regulation-selection",
    )

    parse_error: str | None = None
    spec: ProductSpec | None = None
    rulebook: Rulebook | None = None
    spec_bytes = b""
    rulebook_bytes = b""
    spec_name = ""
    rulebook_name = ""
    market = ""
    try:
        if spec_upload is not None:
            spec, spec_bytes, spec_name = _read_spec(spec_upload)
        rulebook, rulebook_bytes, rulebook_name, market = _read_regulation(
            selected_regulation,
        )
    except (OSError, ValueError, ValidationError, yaml.YAMLError) as exc:
        parse_error = str(exc)
        st.sidebar.error(parse_error)

    if spec is not None and rulebook is not None:
        if spec.market.casefold() != market.casefold():
            st.sidebar.warning(
                f"The selected product spec says {spec.market}; the chosen "
                f"regulation is {market}. This run will use {market} rules."
            )
        st.sidebar.caption(f"Market set by regulation: {market}")
        with st.sidebar.expander(
            f"Review product facts — {spec.name}",
            expanded=True,
        ):
            st.caption(
                "Check these against approved product data before running. "
                "Missing values are not guessed."
            )
            st.write(f"SKU: {spec.sku}")
            st.write(f"Product: {spec.name}")
            st.write(f"Spec market: {spec.market}")
            st.write(f"Category: {spec.category}")
            st.write(
                f"Net quantity: {spec.net_quantity.value:g} "
                f"{spec.net_quantity.unit}"
            )
            st.write(f"Ingredients: {', '.join(spec.ingredients) or 'Not supplied'}")
            st.write(f"Allergens: {', '.join(spec.allergens) or 'Not supplied'}")
            st.write(f"Nutrition per 100: {spec.nutrition_per_100 or 'Not supplied'}")
            st.write(
                "Serving size: "
                + (
                    f"{spec.serving_size.value:g} {spec.serving_size.unit}"
                    if spec.serving_size
                    else "Not supplied"
                )
            )
            st.write(f"GTIN: {spec.gtin or 'Not supplied'}")
            st.write(f"FSSAI license: {spec.fssai_license or 'Not supplied'}")
            st.write(
                f"Allowed claims: {', '.join(spec.allowed_claims) or 'Not supplied'}"
            )
        spec = spec.model_copy(update={"market": market})

    is_raster = (
        artwork_upload is not None
        and Path(artwork_upload.name).suffix.casefold()
        in {".png", ".jpg", ".jpeg"}
    )
    width_mm = height_mm = dpi = None
    scale: dict[str, float | None] = {}
    if is_raster:
        scale_method = st.sidebar.radio(
            "Physical scale",
            ["DPI", "Pack dimensions (mm)", "Unknown"],
            key="raster-scale-method",
        )
        if scale_method == "DPI":
            dpi = st.sidebar.number_input(
                "Artwork DPI",
                min_value=1.0,
                value=300.0,
                step=1.0,
            )
        elif scale_method == "Pack dimensions (mm)":
            dimensions = st.sidebar.columns(2)
            width_mm = dimensions[0].number_input(
                "Width (mm)", min_value=0.1, value=180.0, step=1.0
            )
            height_mm = dimensions[1].number_input(
                "Height (mm)", min_value=0.1, value=120.0, step=1.0
            )
        scale = {
            "width_mm": width_mm,
            "height_mm": height_mm,
            "dpi": dpi,
        }

    groq_available = groq_is_configured()
    llm_mode: Literal["cache", "live"] = "live"
    cache_dir = Path(_live_cache_default())
    if not groq_available:
        st.sidebar.error(
            "API key not configured: set GROQ_API_KEY in .env or Streamlit Secrets."
        )

    def _start_run() -> None:
        st.session_state["is_running"] = True
        st.session_state.pop("run_error", None)

    is_running = bool(st.session_state.get("is_running", False))
    st.sidebar.divider()
    st.sidebar.button(
        "Running..." if is_running else "Run",
        type="primary",
        disabled=(
            is_running
            or artwork_upload is None
            or spec is None
            or rulebook is None
            or not groq_available
        ),
        on_click=_start_run,
        use_container_width=True,
        key="run-packguard",
    )
    if st.session_state.get("run_error"):
        st.error(st.session_state["run_error"])

    if is_running:
        if parse_error:
            st.session_state["is_running"] = False
            st.session_state["run_error"] = (
                "Resolve the selected spec or rulebook error before running."
            )
            st.rerun()
        elif artwork_upload is None or spec is None or rulebook is None:
            st.session_state["is_running"] = False
            st.session_state["run_error"] = (
                "Artwork, a valid spec, and a valid rulebook are required."
            )
            st.rerun()
        else:
            artwork_bytes = artwork_upload.getvalue()
            scale = scale if is_raster else {}
            identifier = run_id(
                artwork_bytes,
                spec_bytes,
                rulebook_bytes,
                market,
                scale,
            )
            run_dir = RUNS_DIR / identifier
            artwork_path = _safe_write_input(
                run_dir,
                "artwork",
                artwork_upload.name,
                artwork_bytes,
            )
            _safe_write_input(run_dir, "spec", spec_name, spec_bytes)
            _safe_write_input(run_dir, "rulebook", rulebook_name, rulebook_bytes)
            progress_bar = st.sidebar.progress(0, text="0% — Preparing analysis...")

            def progress(value: float, label: str) -> None:
                pct = max(0, min(100, round(value * 100)))
                progress_bar.progress(pct, text=f"{pct}% — {label}")

            try:
                state = run_analysis(
                    artwork_path,
                    spec,
                    rulebook,
                    run_dir,
                    llm_mode=llm_mode,
                    cache_dir=cache_dir,
                    width_mm=width_mm,
                    height_mm=height_mm,
                    dpi=dpi,
                    progress=progress,
                )
            except (FileNotFoundError, OSError, ValueError, ProviderError, ValidationError) as exc:
                st.session_state["run_error"] = (
                    f"PackGuard could not complete this run: {exc}"
                )
            else:
                st.session_state["active_run_dir"] = str(state.run_dir)
            finally:
                st.session_state["is_running"] = False
            st.rerun()

    active_run_dir = st.session_state.get("active_run_dir")
    if not active_run_dir or not Path(active_run_dir).is_dir():
        st.session_state.pop("active_run_dir", None)
        return None
    return load_analysis_state(Path(active_run_dir))


def main() -> None:
    st.set_page_config(
        page_title="PackGuard",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .block-container { padding-top: 2rem; padding-bottom: 2.5rem; }
        h1 { font-size: 2.25rem !important; font-weight: 800 !important; letter-spacing: -0.02em; }
        h2 { font-size: 1.5rem !important; font-weight: 700 !important; }
        h3 { font-size: 1.2rem !important; font-weight: 600 !important; }
        .readiness { padding: 1.15rem 1.4rem; border-radius: .65rem; margin: .4rem 0 1.2rem; }
        .readiness-title { font-size: 1.45rem; font-weight: 800; }
        .readiness-meta { font-size: 0.92rem; opacity: 0.85; margin-top: 0.25rem; }
        .ready { background: #d7f0dd; color: #14532d; border: 2px solid #188038; }
        .ready_pending_review { background: #fff3cd; color: #593f00; border: 2px solid #a56a00; }
        .not_ready { background: #fde2e1; color: #7a1712; border: 2px solid #b3261e; }
        .kpi-card { border-radius: .6rem; padding: .9rem 1rem; background: rgba(127, 127, 127, 0.08);
                    border: 1px solid rgba(127, 127, 127, 0.22); }
        .kpi-label { font-size: 0.82rem; font-weight: 700; opacity: 0.8; letter-spacing: 0.03em; }
        .kpi-value { font-size: 2rem; font-weight: 800; margin-top: 0.2rem; }
        .step-card { border-radius: .65rem; padding: 1.1rem 1.15rem; height: 100%;
                     background: rgba(127, 127, 127, 0.07); border: 1px solid rgba(127, 127, 127, 0.22); }
        .step-num { font-size: 0.8rem; font-weight: 700; text-transform: uppercase; opacity: 0.7; }
        .step-title { font-size: 1.1rem; font-weight: 700; margin: 0.25rem 0 0.35rem; }
        .step-desc { font-size: 0.93rem; opacity: 0.85; line-height: 1.45; }
        .finding-heading { border-left: 6px solid; padding: .7rem 1rem; border-radius: .35rem;
                           font-size: 1.15rem; font-weight: 700; margin-bottom: .4rem; }
        .finding-heading.pass { border-color: #188038; background: #e5f4e9; color: #14532d; }
        .finding-heading.fail { border-color: #b3261e; background: #fde2e1; color: #7a1712; }
        .finding-heading.needs_review { border-color: #a56a00; background: #fff3cd; color: #593f00; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("PackGuard artwork review")
    state = _sidebar()
    if state is None:
        st.caption(
            "Automated compliance review for packaging artwork against approved product specifications."
        )
        steps = st.columns(3)
        cards = [
            ("Step 1", "Upload Artwork", "Upload your carton or label proof as PDF, PNG, or JPG in the left sidebar."),
            ("Step 2", "Upload Product Spec", "Provide the approved YAML or Excel (.xlsx) specification with net quantity, ingredients, allergens, nutrition, and claims."),
            ("Step 3", "Select Regulation & Run", "Choose INDIA Regulation or US Regulation and click Run to generate evidence-backed findings and downloadable reports."),
        ]
        for col, (num, title, desc) in zip(steps, cards):
            col.markdown(
                f'<div class="step-card">'
                f'<div class="step-num">{num}</div>'
                f'<div class="step-title">{title}</div>'
                f'<div class="step-desc">{desc}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        st.markdown("")
        st.info(
            "PackGuard combines deterministic rules (net quantity, nutrition arithmetic, barcodes, typography, cross-panel checks) "
            "with visual & claim analysis. All findings include cropped evidence for human sign-off."
        )
        return
    _render_run(state)


if __name__ == "__main__":
    main()
