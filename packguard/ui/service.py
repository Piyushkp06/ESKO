from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

import yaml

from packguard.cli import _assign_panels, _needs_absence_verification, _target_text
from packguard.config import Settings
from packguard.engine.registry import CheckResult
from packguard.engine.runner import run_checks
from packguard.engine.triage import ExtractionQuality, TriageResult, triage
from packguard.extract.absence import verify_absence
from packguard.extract.fields import extract_fields
from packguard.extract.symbols import detect_symbols
from packguard.extract.text_blocks import extract_text_blocks
from packguard.ingest.image_loader import load_image
from packguard.ingest.pdf_loader import load_pdf
from packguard.llm.factory import create_provider
from packguard.llm.provider import (
    CacheMissError,
    LLMProvider,
    ProviderMode,
    ProviderRateLimitError,
    ProviderTimeoutError,
)
from packguard.models import ArtworkModel, ProductSpec, Rule
from packguard.report.html_report import update_report_human_decisions, write_report
from packguard.rules.schema import Rulebook

ProgressCallback = Callable[[float, str], None]
AnalysisResult = tuple[CheckResult, Rule, TriageResult | None]
HumanDecision = Literal["accepted", "overridden"]


@dataclass
class AnalysisState:
    run_dir: Path
    artwork: ArtworkModel
    spec: ProductSpec
    rulebook: Rulebook
    results: list[AnalysisResult]
    llm_mode: ProviderMode
    cache_dir: Path
    report: dict[str, Any]


def _cache_prefix(stem: str) -> str:
    match = re.match(r"^(pack_\d{2})_", stem, re.IGNORECASE)
    return match.group(1) if match else stem


def _load_artwork(
    artwork_path: Path,
    pages_dir: Path,
    settings: Settings,
    *,
    width_mm: float | None,
    height_mm: float | None,
    dpi: float | None,
) -> ArtworkModel:
    suffix = artwork_path.suffix.casefold()
    if suffix == ".pdf":
        artwork = load_pdf(artwork_path, pages_dir, dpi=settings.render_dpi)
    elif suffix in {".png", ".jpg", ".jpeg"}:
        artwork = ArtworkModel(
            pages=[
                load_image(
                    artwork_path,
                    width_mm=width_mm,
                    height_mm=height_mm,
                    dpi=dpi,
                )
            ]
        )
    else:
        raise ValueError(f"Unsupported artwork type: {artwork_path.suffix}")

    extracted = []
    for page_number, page in enumerate(artwork.pages, start=1):
        vector_blocks = [
            block for block in artwork.text if block.bbox.page == page_number
        ]
        if not vector_blocks or page.box_type == "raster":
            result = extract_text_blocks(
                page,
                vector_blocks=vector_blocks,
                engine=settings.ocr_engine,
            )
            extracted.extend(result.blocks)
        else:
            extracted.extend(vector_blocks)
    return _assign_panels(artwork.model_copy(update={"text": extracted}))


def _provider(mode: ProviderMode, cache_dir: Path) -> LLMProvider:
    return create_provider(mode, cache_dir=cache_dir)


def _triage_result(
    result: CheckResult,
    rule: Rule,
    artwork: ArtworkModel,
    spec: ProductSpec,
    provider: LLMProvider,
    settings: Settings,
) -> TriageResult | None:
    if result.verdict == "skipped":
        return None

    absence_status = None
    if _needs_absence_verification(result):
        page_number = int(result.observed.get("page", 1))
        page = artwork.pages[page_number - 1]
        panels = rule.check.params.get("panels")
        panel = next(
            (item.bbox for item in artwork.panels if panels and item.name in panels),
            None,
        )
        try:
            verification = verify_absence(
                page,
                rule.title,
                _target_text(rule, spec),
                provider,
                cache_key=f"absence_{rule.id}",
                panel_bbox=panel,
                engine=settings.ocr_engine,
            )
        except (CacheMissError, ProviderRateLimitError, ProviderTimeoutError):
            absence_status = "unverified"
            result.reason_codes.append("VISUAL_EXTRACTION_UNAVAILABLE")
        else:
            absence_status = verification.status
            result.reason_codes.extend(verification.reason_codes)

    quality = ExtractionQuality(
        input_confidences=result.input_confidences,
        physical_scale_known=all(
            page.mm_per_px is not None for page in artwork.pages
        ),
        complex_background=bool(result.observed.get("complex_background", False)),
        conflicting_sources="CONFLICTING_SOURCES" in result.reason_codes,
        absence_verification=absence_status,
    )
    return triage(result, rule, quality)


def run_analysis(
    artwork_path: Path | str,
    spec: ProductSpec,
    rulebook: Rulebook,
    run_dir: Path | str,
    *,
    llm_mode: ProviderMode,
    cache_dir: Path | str,
    width_mm: float | None = None,
    height_mm: float | None = None,
    dpi: float | None = None,
    progress: ProgressCallback | None = None,
) -> AnalysisState:
    source_path = Path(artwork_path).resolve()
    output = Path(run_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    settings = Settings.from_env()
    provider = _provider(llm_mode, Path(cache_dir))

    if progress:
        progress(0.05, "Loading & rendering artwork")
    artwork = _load_artwork(
        source_path,
        output / "pages",
        settings,
        width_mm=width_mm,
        height_mm=height_mm,
        dpi=dpi,
    )
    if progress:
        progress(0.22, "Detecting symbols & visual elements")
    artwork = detect_symbols(
        artwork,
        provider,
        cache_prefix=_cache_prefix(source_path.stem),
        reference_dir=Path(__file__).resolve().parents[2]
        / "assets"
        / "reference_symbols",
    )
    if progress:
        progress(0.36, "Extracting text, panels & nutrition")
    artwork = extract_fields(artwork)

    if progress:
        progress(0.50, f"Evaluating {len(rulebook.rules)} compliance rules")
    raw_results = run_checks(rulebook, artwork, spec, provider=provider)
    if any(
        "VISUAL_EXTRACTION_UNAVAILABLE" in page.reason_codes
        for page in artwork.pages
    ):
        for result in raw_results:
            if (
                result.verdict == "pass"
                and "VISUAL_EXTRACTION_UNAVAILABLE" not in result.reason_codes
            ):
                result.reason_codes.append("VISUAL_EXTRACTION_UNAVAILABLE")

    if progress:
        progress(0.72, "Triaging findings")
    rule_by_id = {rule.id: rule for rule in rulebook.rules}
    results: list[AnalysisResult] = [
        (
            result,
            rule_by_id[result.rule_id],
            _triage_result(
                result,
                rule_by_id[result.rule_id],
                artwork,
                spec,
                provider,
                settings,
            ),
        )
        for result in raw_results
    ]
    decisions = load_human_decisions(output)
    if progress:
        progress(0.88, "Generating evidence crops & report")
    report = write_report(
        artwork,
        spec,
        rulebook,
        results,
        output,
        provider=provider,
        human_decisions=decisions,
    )
    state = AnalysisState(
        run_dir=output,
        artwork=artwork,
        spec=spec,
        rulebook=rulebook,
        results=results,
        llm_mode=llm_mode,
        cache_dir=Path(cache_dir),
        report=report,
    )
    save_analysis_state(state)
    if progress:
        progress(1.0, "Report ready")
    return state


def _state_payload(state: AnalysisState) -> dict[str, Any]:
    return {
        "version": 1,
        "artwork": state.artwork.model_dump(mode="json"),
        "spec": state.spec.model_dump(mode="json"),
        "rulebook": state.rulebook.model_dump(mode="json", by_alias=True),
        "results": [
            {
                "check": result.model_dump(mode="json"),
                "triage": triage_result.model_dump(mode="json")
                if triage_result
                else None,
            }
            for result, _, triage_result in state.results
        ],
        "llm_mode": state.llm_mode,
        "cache_dir": str(state.cache_dir),
    }


def save_analysis_state(state: AnalysisState) -> None:
    (state.run_dir / "rulebook.edited.yaml").write_text(
        yaml.safe_dump(
            state.rulebook.model_dump(mode="json", by_alias=True),
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    state_path = state.run_dir / "analysis.json"
    state_path.write_text(
        json.dumps(_state_payload(state), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_analysis_state(run_dir: Path | str) -> AnalysisState:
    output = Path(run_dir).resolve()
    state_path = output / "analysis.json"
    if not state_path.is_file():
        raise FileNotFoundError(f"Saved analysis state not found: {state_path}")
    payload = json.loads(state_path.read_text(encoding="utf-8"))
    if payload.get("version") != 1:
        raise ValueError(f"Unsupported saved analysis state version: {payload.get('version')}")
    artwork = ArtworkModel.model_validate(payload["artwork"])
    relocated_pages = []
    for page in artwork.pages:
        image_path = Path(page.image_path)
        if not image_path.is_file():
            fallback = output / "pages" / Path(page.image_path.replace("\\", "/")).name
            if fallback.is_file():
                image_path = fallback
        relocated_pages.append(page.model_copy(update={"image_path": str(image_path)}))
    artwork = artwork.model_copy(update={"pages": relocated_pages})
    spec = ProductSpec.model_validate(payload["spec"])
    rulebook = Rulebook.model_validate(payload["rulebook"])
    rule_by_id = {rule.id: rule for rule in rulebook.rules}
    results = [
        (
            CheckResult.model_validate(item["check"]),
            rule_by_id[item["check"]["rule_id"]],
            TriageResult.model_validate(item["triage"])
            if item.get("triage")
            else None,
        )
        for item in payload["results"]
    ]
    report_path = output / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return AnalysisState(
        run_dir=output,
        artwork=artwork,
        spec=spec,
        rulebook=rulebook,
        results=results,
        llm_mode=payload["llm_mode"],
        cache_dir=Path(payload["cache_dir"]),
        report=report,
    )


def _threshold_values(value: Any, path: tuple[str, ...] = ()) -> list[tuple[tuple[str, ...], float]]:
    threshold_keys = {
        "max",
        "max_de",
        "max_gap_mm",
        "max_mm",
        "max_ratio",
        "min_height_mm",
        "min_mm",
        "min_ratio",
        "min_width_mm",
        "threshold",
        "tol_pct",
        "tolerance",
    }
    found: list[tuple[tuple[str, ...], float]] = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = path + (str(key),)
            if key in threshold_keys and isinstance(child, (int, float)):
                found.append((child_path, float(child)))
            else:
                found.extend(_threshold_values(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(_threshold_values(child, path + (str(index),)))
    return found


def rule_thresholds(rule: Rule) -> list[tuple[tuple[str, ...], float]]:
    return _threshold_values(rule.check.model_dump(mode="json", exclude_none=True))


def update_rule_thresholds(
    rule: Rule,
    values: dict[tuple[str, ...], float],
) -> Rule:
    payload = rule.check.model_dump(mode="json", exclude_none=True)
    for path, value in values.items():
        current: Any = payload
        for key in path[:-1]:
            current = current[int(key)] if isinstance(current, list) else current[key]
        final_key = path[-1]
        if isinstance(current, list):
            current[int(final_key)] = value
        else:
            current[final_key] = value
    return rule.model_copy(
        update={"check": type(rule.check).model_validate(payload)}
    )


def rerun_rule(
    state: AnalysisState,
    rule_id: str,
    updated_rule: Rule,
) -> AnalysisState:
    rulebook = state.rulebook.model_copy(
        update={
            "rules": [
                updated_rule if rule.id == rule_id else rule
                for rule in state.rulebook.rules
            ]
        }
    )
    notes = [note for note in rulebook.notes if rule_id in note.rule_ids]
    selected_rulebook = rulebook.model_copy(
        update={"rules": [updated_rule], "notes": notes}
    )
    settings = Settings.from_env()
    provider = _provider(state.llm_mode, state.cache_dir)
    updated_result = run_checks(
        selected_rulebook,
        state.artwork,
        state.spec,
        provider=provider,
    )[0]
    updated_triage = _triage_result(
        updated_result,
        updated_rule,
        state.artwork,
        state.spec,
        provider,
        settings,
    )
    results = [
        (
            updated_result if result.rule_id == rule_id else result,
            updated_rule if result.rule_id == rule_id else rule,
            updated_triage if result.rule_id == rule_id else triage_result,
        )
        for result, rule, triage_result in state.results
    ]
    report = write_report(
        state.artwork,
        state.spec,
        rulebook,
        results,
        state.run_dir,
        provider=provider,
        human_decisions=load_human_decisions(state.run_dir),
    )
    updated_state = AnalysisState(
        run_dir=state.run_dir,
        artwork=state.artwork,
        spec=state.spec,
        rulebook=rulebook,
        results=results,
        llm_mode=state.llm_mode,
        cache_dir=state.cache_dir,
        report=report,
    )
    save_analysis_state(updated_state)
    return updated_state


def load_human_decisions(run_dir: Path | str) -> list[dict[str, Any]]:
    path = Path(run_dir) / "human_decisions.json"
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Human decisions must be a JSON list: {path}")
    return payload


def save_human_decision(
    run_dir: Path | str,
    *,
    finding_id: str,
    rule_id: str,
    decision: HumanDecision,
    note: str,
) -> list[dict[str, Any]]:
    normalized_note = note.strip()
    if not normalized_note:
        raise ValueError("A note is required for an accepted or overridden finding")
    output = Path(run_dir)
    decisions = load_human_decisions(output)
    entry = {
        "finding_id": finding_id,
        "rule_id": rule_id,
        "decision": decision,
        "note": normalized_note,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    decisions = [item for item in decisions if item.get("finding_id") != finding_id]
    decisions.append(entry)
    decisions.sort(key=lambda item: item["finding_id"])
    path = output / "human_decisions.json"
    path.write_text(
        json.dumps(decisions, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    update_report_human_decisions(output, decisions)
    return decisions


def run_id(
    artwork_bytes: bytes,
    spec_bytes: bytes,
    rulebook_bytes: bytes,
    market: str,
    scale: dict[str, float | None],
) -> str:
    digest = hashlib.sha256()
    for value in (artwork_bytes, spec_bytes, rulebook_bytes):
        digest.update(len(value).to_bytes(8, "big"))
        digest.update(value)
    digest.update(market.encode("utf-8"))
    digest.update(json.dumps(scale, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()[:16]
