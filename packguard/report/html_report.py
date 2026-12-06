from __future__ import annotations

import base64
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from jinja2 import Environment, FileSystemLoader, select_autoescape
from PIL import Image

from packguard.engine.checks._common import get_text_blocks
from packguard.engine.registry import CheckResult
from packguard.engine.triage import TriageResult, release_readiness
from packguard.evidence.crops import create_padded_crop
from packguard.evidence.explain import explain_finding
from packguard.evidence.overlay import create_page_overlays
from packguard.models import ArtworkModel, BBox, ProductSpec, Rule, Verdict
from packguard.rules.schema import Rulebook

_TEMPLATE_DIR = Path(__file__).parent / "templates"


def _bbox_in(value: Any) -> list[BBox]:
    found: list[BBox] = []
    if isinstance(value, dict):
        if {"page", "x0", "y0", "x1", "y1"}.issubset(value):
            try:
                found.append(BBox.model_validate(value))
            except ValueError:
                pass
        else:
            for item in value.values():
                found.extend(_bbox_in(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(_bbox_in(item))
    return found


def _find_text_boxes(
    artwork: ArtworkModel,
    result: CheckResult,
    rule: Rule,
) -> list[BBox]:
    text_values: list[str] = []

    def collect(value: Any) -> None:
        if isinstance(value, str) and value.strip():
            text_values.append(value.strip())
        elif isinstance(value, dict):
            for nested in value.values():
                collect(nested)
        elif isinstance(value, list):
            for nested in value:
                collect(nested)

    collect(result.observed)
    if result.check_type == "min_text_height":
        text_values = [
            str(item.get("text", ""))
            for item in result.observed.get("measurements", [])
            if isinstance(item, dict) and item.get("text")
        ]
    if result.check_type == "required_text":
        text_values = [str(value) for value in result.observed.get("matches", [])]
    if result.check_type == "all" and rule.check.all:
        for child_result, child_check in zip(
            result.sub_results,
            rule.check.all,
            strict=False,
        ):
            child_rule = rule.model_copy(update={"check": child_check})
            boxes = _find_text_boxes(artwork, child_result, child_rule)
            if boxes:
                return boxes
    if result.check_type == "symbol_rule":
        identifiers = {
            str(item.get("id"))
            for item in result.observed.get("elements", [])
            if isinstance(item, dict) and item.get("id")
        }
        boxes = [
            element.bbox
            for element in artwork.elements
            if element.id in identifiers
        ]
        if boxes:
            return boxes

    params = rule.check.params | (rule.check.model_extra or {})
    field = params.get("field")
    if (
        result.check_type == "numeric_consistency"
        or (result.check_type == "spec_match" and field == "nutrition_per_100")
    ):
        boxes = [
            block.bbox
            for block in get_text_blocks(artwork, "nutrition_table")
        ]
        if boxes:
            return boxes

    pattern = params.get("pattern")
    if pattern:
        try:
            regex = re.compile(str(pattern), re.IGNORECASE)
            boxes = [
                block.bbox
                for block in artwork.text
                if regex.search(block.text)
            ]
            if boxes:
                return boxes
        except re.error:
            pass

    boxes = []
    normalized_values = [value.casefold() for value in text_values if len(value) > 2]
    for block in artwork.text:
        folded = block.text.casefold()
        if any(value in folded or folded in value for value in normalized_values):
            boxes.append(block.bbox)
    if boxes:
        return boxes
    return _bbox_in(result.observed)


def _evidence_boxes(
    artwork: ArtworkModel,
    result: CheckResult,
    rule: Rule,
) -> list[tuple[BBox, str]]:
    boxes = _find_text_boxes(artwork, result, rule)
    if not boxes and result.check_type == "symbol_rule":
        target_kind = str(
            rule.check.params.get("kind")
            or (rule.check.model_extra or {}).get("kind", "")
        )
        boxes = [element.bbox for element in artwork.elements if element.kind == target_kind]
    if not boxes and result.check_type == "barcode_valid":
        boxes = [barcode.bbox for barcode in artwork.barcodes]
    if not boxes:
        params = rule.check.params | (rule.check.model_extra or {})
        panel_name = params.get("panel")
        panel = next(
            (item for item in artwork.panels if item.name == panel_name),
            None,
        )
        if panel:
            boxes = [panel.bbox]
    if not boxes:
        if not artwork.pages:
            raise ValueError(f"{rule.id}: no page is available for report evidence")
        boxes = [BBox(page=1, x0=0, y0=0, x1=1, y1=1)]
    unique: list[BBox] = []
    seen: set[tuple[int, float, float, float, float]] = set()
    for bbox in boxes:
        key = (bbox.page, bbox.x0, bbox.y0, bbox.x1, bbox.y1)
        if key not in seen:
            seen.add(key)
            unique.append(bbox)
    return [(bbox, f"Evidence for {rule.id}") for bbox in unique]


def _image_data_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _panel_for_bbox(artwork: ArtworkModel, bbox: BBox | dict[str, Any]) -> str | None:
    box = bbox if isinstance(bbox, BBox) else BBox.model_validate(bbox)
    center_x = (box.x0 + box.x1) / 2
    center_y = (box.y0 + box.y1) / 2
    return next(
        (
            panel.name
            for panel in artwork.panels
            if panel.bbox.page == box.page
            and panel.bbox.x0 <= center_x <= panel.bbox.x1
            and panel.bbox.y0 <= center_y <= panel.bbox.y1
        ),
        None,
    )


def _render_report_html(report: dict[str, Any], output: Path) -> None:
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    findings = []
    for original in report["findings"]:
        finding = dict(original)
        finding["evidence"] = [
            item
            | {"data_uri": _image_data_uri(output / item["crop_path"])}
            for item in original["evidence"]
        ]
        findings.append(finding)
        by_category[finding["category"]].append(finding)
    annotated_pages = [
        {
            "path": relative_path,
            "data_uri": _image_data_uri(output / relative_path),
        }
        for relative_path in report["annotated_pages"]
    ]
    template = Environment(
        loader=FileSystemLoader(str(_TEMPLATE_DIR)),
        autoescape=select_autoescape(["html", "j2"]),
    ).get_template("report.html.j2")
    html = template.render(
        report=report,
        findings_by_category=dict(sorted(by_category.items())),
        annotated_pages=annotated_pages,
    )
    (output / "report.html").write_text(html, encoding="utf-8")


def update_report_human_decisions(
    output_dir: Path | str,
    decisions: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    output = Path(output_dir)
    json_path = output / "report.json"
    if not json_path.is_file():
        raise FileNotFoundError(f"Report JSON not found: {json_path}")
    report = json.loads(json_path.read_text(encoding="utf-8"))
    report["human_decisions"] = list(decisions)
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _render_report_html(report, output)
    return report


def write_report(
    artwork: ArtworkModel,
    spec: ProductSpec,
    rulebook: Rulebook,
    results: Sequence[tuple[CheckResult, Rule, TriageResult | None]],
    output_dir: Path | str,
    *,
    timestamp: str | None = None,
    provider: Any = None,
    polish_explanations: bool = False,
    human_decisions: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    evidence_dir = output / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    page_by_number = {index: page for index, page in enumerate(artwork.pages, start=1)}
    page_images: dict[int, Image.Image] = {}
    findings: list[dict[str, Any]] = []
    coverage: list[dict[str, Any]] = []

    try:
        for check_result, rule, triage_result in results:
            if triage_result is None:
                coverage.append(
                    {
                        "rule_id": rule.id,
                        "title": rule.title,
                        "category": rule.category,
                        "verdict": check_result.verdict,
                        "finding_id": None,
                        "skipped_reason": check_result.skipped_reason,
                    }
                )
                continue

            finding_id = f"F-{len(findings) + 1:04d}-{rule.id}"
            evidence: list[dict[str, Any]] = []
            for evidence_number, (bbox, label) in enumerate(
                _evidence_boxes(artwork, check_result, rule),
                start=1,
            ):
                page = page_by_number.get(bbox.page)
                if page is None:
                    raise ValueError(f"{rule.id}: evidence references missing page {bbox.page}")
                if bbox.page not in page_images:
                    img_path = Path(page.image_path)
                    if not img_path.is_file():
                        raise FileNotFoundError(f"Evidence page image not found: {img_path}")
                    with Image.open(img_path) as src_img:
                        page_images[bbox.page] = src_img.convert("RGB")
                relative_path = Path("evidence") / f"{finding_id}_{evidence_number}.png"
                create_padded_crop(
                    page,
                    bbox,
                    output / relative_path,
                    source_image=page_images[bbox.page],
                )
                evidence.append(
                    {
                        "bbox": bbox.model_dump(),
                        "crop_path": relative_path.as_posix(),
                        "label": label,
                    }
                )
            why, fix = explain_finding(
                rule,
                check_result,
                spec,
                provider=provider,
                polish=polish_explanations,
            )
            result_data = check_result.model_dump(mode="json")
            finding = {
                "id": finding_id,
                "rule_id": rule.id,
                "title": rule.title,
                "category": rule.category,
                "severity": rule.severity,
                "verdict": triage_result.verdict.value,
                "confidence": triage_result.confidence,
                "reason_codes": triage_result.reason_codes,
                "bbox": evidence[0]["bbox"],
                "panel": _panel_for_bbox(artwork, evidence[0]["bbox"]),
                "observed": result_data["observed"],
                "expected": result_data["expected"],
                "rule_citation": rule.source.model_dump(),
                "evidence": evidence,
                "explanation": why,
                "fix": fix,
            }
            findings.append(finding)
            coverage.append(
                {
                    "rule_id": rule.id,
                    "title": rule.title,
                    "category": rule.category,
                    "verdict": finding["verdict"],
                    "finding_id": finding_id,
                    "skipped_reason": None,
                }
            )
    finally:
        for cached_img in page_images.values():
            cached_img.close()

    severity_order = {
        "legal_mandatory": 0,
        "numeric_match": 1,
        "brand": 2,
        "advisory": 3,
    }
    verdict_order = {"fail": 0, "needs_review": 1, "pass": 2}
    findings.sort(
        key=lambda item: (
            severity_order.get(item["severity"], 4),
            verdict_order.get(item["verdict"], 3),
            item["category"],
            item["rule_id"],
        )
    )
    for number, finding in enumerate(findings, start=1):
        finding["number"] = number
    count_by_verdict = Counter(finding["verdict"] for finding in findings)
    readiness = release_readiness(
        [Verdict(finding["verdict"]) for finding in findings]
    )

    overlay_paths = create_page_overlays(
        artwork,
        findings,
        output / "annotated",
    )
    annotated_pages = [
        {
            "path": path.relative_to(output).as_posix(),
            "data_uri": _image_data_uri(path),
        }
        for path in overlay_paths
    ]
    for finding in findings:
        for item in finding["evidence"]:
            item["data_uri"] = _image_data_uri(output / item["crop_path"])

    report: dict[str, Any] = {
        "product": spec.name,
        "sku": spec.sku,
        "market": spec.market,
        "rulebook": rulebook.name,
        "rulebook_version": rulebook.version,
        "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
        "readiness": readiness,
        "counts": {
            "pass": count_by_verdict["pass"],
            "fail": count_by_verdict["fail"],
            "review": count_by_verdict["needs_review"],
        },
        "findings": [
            {
                key: value
                for key, value in finding.items()
                if key != "evidence"
            }
            | {
                "evidence": [
                    {key: value for key, value in item.items() if key != "data_uri"}
                    for item in finding["evidence"]
                ]
            }
            for finding in findings
        ],
        "rules_coverage": coverage,
        "annotated_pages": [page["path"] for page in annotated_pages],
        "human_decisions": list(human_decisions),
    }
    json_path = output / "report.json"
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    _render_report_html(report, output)
    return report
