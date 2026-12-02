from __future__ import annotations

import math
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Mapping, Sequence

from packguard.engine.registry import CheckResult
from packguard.engine.triage import TriageResult
from packguard.models import ArtworkModel, CheckSpec, ProductSpec, Rule
from packguard.rules.schema import Rulebook


@dataclass(frozen=True)
class ChatToolContext:
    report: Mapping[str, Any]
    rulebook: Rulebook
    artwork: ArtworkModel
    spec: ProductSpec
    check_results: Sequence[tuple[CheckResult, Rule, TriageResult | None]]
    focus_finding_id: str | None = None


def _finding_number(value: str) -> int | None:
    match = re.fullmatch(r"F-0*(\d+)", value.strip(), re.IGNORECASE)
    return int(match.group(1)) if match else None


def get_finding(finding_id: str, context: ChatToolContext) -> dict[str, Any]:
    requested = finding_id.strip().casefold()
    requested_number = _finding_number(finding_id)
    for finding in context.report.get("findings", []):
        if str(finding.get("id", "")).casefold() == requested:
            return dict(finding)
        if requested_number is not None and finding.get("number") == requested_number:
            return dict(finding)
    raise LookupError(f"Finding {finding_id!r} is not present in this report")


def get_rule(rule_id: str, context: ChatToolContext) -> dict[str, Any]:
    target = rule_id.strip().casefold()
    rule = next(
        (item for item in context.rulebook.rules if item.id.casefold() == target),
        None,
    )
    if rule is None:
        raise LookupError(f"Rule {rule_id!r} is not present in the selected rulebook")
    return rule.model_dump(mode="json")


def _terms(value: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", value.casefold()))


def search_rulebook(
    query: str,
    context: ChatToolContext,
    *,
    limit: int = 5,
) -> list[dict[str, Any]]:
    query_terms = _terms(query)
    if not query_terms:
        return []
    normalized_query = " ".join(sorted(query_terms))
    matches: list[tuple[float, Rule]] = []
    for rule in context.rulebook.rules:
        source_text = " ".join(
            (rule.id, rule.title, rule.category, rule.source.doc,
             rule.source.clause or "", rule.source.quote)
        )
        source_terms = _terms(source_text)
        overlap = len(query_terms & source_terms) / len(query_terms)
        fuzzy = SequenceMatcher(
            None,
            normalized_query,
            " ".join(sorted(source_terms)),
        ).ratio()
        score = max(overlap, fuzzy * 0.8)
        if score >= 0.15:
            matches.append((score, rule))
    matches.sort(key=lambda item: (-item[0], item[1].id))
    return [
        {
            "id": rule.id,
            "title": rule.title,
            "category": rule.category,
            "source": rule.source.model_dump(mode="json"),
            "score": round(score, 3),
        }
        for score, rule in matches[: max(1, limit)]
    ]


def get_element(element_id: str, context: ChatToolContext) -> dict[str, Any]:
    target = element_id.strip().casefold()
    for element in context.artwork.elements:
        if element.id.casefold() == target:
            return {"kind": "visual_element", **element.model_dump(mode="json")}
    for block in context.artwork.text:
        if block.id.casefold() == target:
            return {"kind": "text_block", **block.model_dump(mode="json")}
    for index, barcode in enumerate(context.artwork.barcodes, start=1):
        if target in {
            f"barcode-{index}",
            f"barcode:{barcode.gtin}".casefold(),
            barcode.gtin.casefold(),
        }:
            return {"kind": "barcode", **barcode.model_dump(mode="json")}
    raise LookupError(f"Extracted element {element_id!r} is not present in this run")


def _check_params(check: CheckSpec) -> dict[str, Any]:
    return check.params | (check.model_extra or {})


def _leaf_checks(
    spec: CheckSpec,
    result: CheckResult,
) -> list[tuple[CheckSpec, CheckResult]]:
    if spec.all is None:
        return [(spec, result)]
    leaves: list[tuple[CheckSpec, CheckResult]] = []
    for index, child_spec in enumerate(spec.all):
        if index < len(result.sub_results):
            leaves.extend(_leaf_checks(child_spec, result.sub_results[index]))
    return leaves


def _finding_for_rule(
    rule_id: str,
    context: ChatToolContext,
) -> tuple[str | None, int | None]:
    finding = next(
        (
            item
            for item in context.report.get("findings", [])
            if item.get("rule_id") == rule_id
        ),
        None,
    )
    if finding is None:
        return None, None
    return str(finding["id"]), finding.get("number")


def _min_height_check(
    check: CheckSpec,
    result: CheckResult,
    rule: Rule,
    panel: str,
    factor: float,
    context: ChatToolContext,
) -> dict[str, Any] | None:
    params = _check_params(check)
    declared_panel = params.get("panel") or params.get("target_panel")
    if declared_panel is not None and str(declared_panel) != panel:
        return None
    threshold = result.expected.get("min_mm")
    measurements = result.observed.get("measurements")
    if not isinstance(threshold, (int, float)) or not isinstance(measurements, list):
        return None

    values = []
    for measurement in measurements:
        if not isinstance(measurement, dict):
            continue
        old_mm = measurement.get("height_mm")
        if not isinstance(old_mm, (int, float)):
            continue
        text = str(measurement.get("text", ""))
        text_blocks = [
            block
            for block in context.artwork.text
            if block.text == text and block.panel == panel
        ]
        if context.artwork.panels and not text_blocks:
            panel_info = next(
                (item for item in context.artwork.panels if item.name == panel),
                None,
            )
            if panel_info is not None:
                text_blocks = [
                    block
                    for block in context.artwork.text
                    if block.text == text
                    and block.bbox.page == panel_info.bbox.page
                    and panel_info.bbox.x0 <= (block.bbox.x0 + block.bbox.x1) / 2 <= panel_info.bbox.x1
                    and panel_info.bbox.y0 <= (block.bbox.y0 + block.bbox.y1) / 2 <= panel_info.bbox.y1
                ]
        if context.artwork.panels and not text_blocks:
            continue
        values.append(
            {
                "text": text,
                "old_mm": round(float(old_mm), 4),
                "new_mm": round(float(old_mm) * factor, 4),
                "threshold_mm": float(threshold),
            }
        )
    if not values:
        return None
    old_verdict = result.verdict
    new_verdict = (
        "fail"
        if any(value["new_mm"] < value["threshold_mm"] for value in values)
        else "pass"
    )
    finding_id, finding_number = _finding_for_rule(rule.id, context)
    return {
        "rule_id": rule.id,
        "finding_id": finding_id,
        "finding_number": finding_number,
        "check_type": "min_text_height",
        "old_verdict": old_verdict,
        "new_verdict": new_verdict,
        "values": values,
        "flipped": old_verdict != new_verdict,
    }


def _zone_check(
    check: CheckSpec,
    result: CheckResult,
    rule: Rule,
    panel: str,
    context: ChatToolContext,
) -> dict[str, Any] | None:
    params = _check_params(check)
    declared_panel = params.get("panel")
    if declared_panel is not None and str(declared_panel) != panel:
        return None
    positions = result.observed.get("positions")
    region = result.expected.get("region")
    if not isinstance(positions, list) or not isinstance(region, dict):
        return None
    values = []
    for position in positions:
        if not isinstance(position, dict):
            continue
        center_x = position.get("center_x")
        center_y = position.get("center_y")
        if not isinstance(center_x, (int, float)) or not isinstance(center_y, (int, float)):
            continue
        inside = (
            float(region.get("x_from", 0)) <= float(center_x) <= float(region.get("x_to", 1))
            and float(region.get("y_from", 0)) <= float(center_y) <= float(region.get("y_to", 1))
        )
        values.append(
            {
                "text": str(position.get("text", "")),
                "old_center_x": float(center_x),
                "new_center_x": float(center_x),
                "old_center_y": float(center_y),
                "new_center_y": float(center_y),
                "inside_region": inside,
            }
        )
    if not values:
        return None
    old_verdict = result.verdict
    new_verdict = "pass" if any(item["inside_region"] for item in values) else "fail"
    finding_id, finding_number = _finding_for_rule(rule.id, context)
    return {
        "rule_id": rule.id,
        "finding_id": finding_id,
        "finding_number": finding_number,
        "check_type": "zone_position",
        "old_verdict": old_verdict,
        "new_verdict": new_verdict,
        "values": values,
        "flipped": old_verdict != new_verdict,
        "position_invariant_under_uniform_scale": True,
    }


def what_if_scale(
    panel: str,
    pct: float,
    context: ChatToolContext,
) -> dict[str, Any]:
    if not panel.strip():
        raise ValueError("panel must not be empty")
    if not math.isfinite(pct) or pct <= -100:
        raise ValueError("pct must be finite and greater than -100")
    factor = 1 + pct / 100
    evaluated: list[dict[str, Any]] = []
    for result, rule, _ in context.check_results:
        for check, leaf_result in _leaf_checks(rule.check, result):
            if check.type == "min_text_height":
                item = _min_height_check(check, leaf_result, rule, panel, factor, context)
            elif check.type == "zone_position":
                item = _zone_check(check, leaf_result, rule, panel, context)
            else:
                continue
            if item is not None:
                evaluated.append(item)
    flips = [item for item in evaluated if item["flipped"]]
    return {
        "panel": panel,
        "change_pct": pct,
        "magnitude_pct": abs(pct),
        "scale_factor": round(factor, 6),
        "checks_evaluated": evaluated,
        "flips": flips,
        "note": (
            "Zone positions are normalized to their panel, so uniform scaling "
            "does not change their relative coordinates."
        ),
    }


def execute_tool(
    name: str,
    arguments: Mapping[str, Any],
    context: ChatToolContext,
) -> Any:
    if name == "get_finding":
        return get_finding(str(arguments.get("finding_id", "")), context)
    if name == "get_rule":
        return get_rule(str(arguments.get("rule_id", "")), context)
    if name == "search_rulebook":
        return search_rulebook(str(arguments.get("query", "")), context)
    if name == "get_element":
        return get_element(str(arguments.get("element_id", "")), context)
    if name == "what_if_scale":
        raw_pct = arguments.get("pct")
        if not isinstance(raw_pct, (int, float)):
            raise ValueError("what_if_scale requires a numeric pct")
        return what_if_scale(str(arguments.get("panel", "")), float(raw_pct), context)
    raise ValueError(f"Unsupported chat tool: {name}")
