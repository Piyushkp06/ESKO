from __future__ import annotations

import colorsys
import re
from typing import Any

from packguard.engine.checks._common import check_params
from packguard.engine.registry import CheckResult, register_check, result_for
from packguard.models import ArtworkModel, ProductSpec, Rule


def _element_color_passes(rgb: tuple[int, int, int] | None, expected: str) -> bool | None:
    if rgb is None:
        return None
    hue = colorsys.rgb_to_hsv(*(channel / 255 for channel in rgb))[0] * 360
    expected = expected.lower()
    if expected in {"green", "veg"}:
        return 75 <= hue <= 165
    if expected in {"brown", "nonveg", "red"}:
        return hue <= 45 or hue >= 345
    return None


@register_check("symbol_rule")
def symbol_rule(
    rule: Rule,
    artwork: ArtworkModel,
    spec: ProductSpec,
    *,
    provider: Any = None,
) -> CheckResult:
    del spec, provider
    params = check_params(rule.check)
    kind = str(params.get("kind", ""))
    if not kind:
        raise ValueError(f"{rule.id}: symbol_rule requires kind")
    allowed_panels = params.get("panels")
    panel_names = set(allowed_panels) if isinstance(allowed_panels, list) else None
    panel_bboxes = {panel.name: panel for panel in artwork.panels}
    elements = [
        element
        for element in artwork.elements
        if element.kind == kind
        and (
            panel_names is None
            or element.panel in panel_names
            or (
                element.panel is None
                and any(
                    panel_name in panel_bboxes
                    and panel_bbox.bbox.page == element.bbox.page
                    and panel_bbox.bbox.x0 <= element.bbox.x0
                    and panel_bbox.bbox.y0 <= element.bbox.y0
                    and panel_bbox.bbox.x1 >= element.bbox.x1
                    and panel_bbox.bbox.y1 >= element.bbox.y1
                    for panel_name, panel_bbox in panel_bboxes.items()
                    if panel_name in panel_names
                )
            )
        )
    ]
    minimum_size = params.get("min_mm")
    color_config = params.get(
        "colour",
        params.get("color", params.get("colour_spec", params.get("color_spec", {}))),
    )
    expected_hue = color_config.get("hue") if isinstance(color_config, dict) else color_config
    adjacent_config = params.get("adjacent_text")
    checks: list[dict[str, Any]] = []
    confidences: list[float] = []
    for element in elements:
        passed = True
        evidence: dict[str, Any] = {"id": element.id, "kind": element.kind}
        confidences.append(element.detect_confidence)
        if minimum_size is not None:
            evidence["size_mm"] = min(element.width_mm, element.height_mm)
            passed = passed and min(element.width_mm, element.height_mm) >= float(minimum_size)
        if expected_hue:
            color_match = _element_color_passes(element.dominant_rgb, str(expected_hue))
            evidence["color_match"] = color_match
            passed = passed and color_match is True
        clear_space_mm = params.get("clear_space_mm", params.get("clear_space"))
        if clear_space_mm is not None:
            page = next(
                (page for page in artwork.pages if page.width_mm and page.height_mm),
                None,
            )
            if page is None or page.width_mm is None or page.height_mm is None:
                evidence["clear_space_valid"] = None
                passed = False
            else:
                x_margin = float(clear_space_mm) / page.width_mm
                y_margin = float(clear_space_mm) / page.height_mm
                expanded = (
                    element.bbox.x0 - x_margin,
                    element.bbox.y0 - y_margin,
                    element.bbox.x1 + x_margin,
                    element.bbox.y1 + y_margin,
                )
                other_boxes = [
                    block.bbox
                    for block in artwork.text
                    if block.bbox.page == element.bbox.page
                    and not (
                        isinstance(adjacent_config, dict)
                        and adjacent_config.get("pattern")
                        and re.search(
                            str(adjacent_config["pattern"]),
                            block.text,
                            flags=re.IGNORECASE,
                        )
                    )
                ] + [
                    other.bbox
                    for other in artwork.elements
                    if other.id != element.id
                    and other.bbox.page == element.bbox.page
                ]
                clear = not any(
                    box.x0 < expanded[2]
                    and box.x1 > expanded[0]
                    and box.y0 < expanded[3]
                    and box.y1 > expanded[1]
                    for box in other_boxes
                )
                evidence["clear_space_valid"] = clear
                passed = passed and clear
        if isinstance(adjacent_config, dict):
            pattern = str(adjacent_config.get("pattern", ""))
            position = str(adjacent_config.get("position", "below")).lower()
            logo_page = next(
                (page for page in artwork.pages if page.width_mm and page.height_mm),
                None,
            )
            matching_text = [
                block
                for block in artwork.text
                if (not pattern or re.search(pattern, block.text, flags=re.IGNORECASE))
            ]
            adjacent_matches: list[tuple[str, float]] = []
            if (
                logo_page is not None
                and logo_page.width_mm is not None
                and logo_page.height_mm is not None
            ):
                for block in matching_text:
                    if block.bbox.page != element.bbox.page:
                        continue
                    if position == "below":
                        gap = (block.bbox.y0 - element.bbox.y1) * logo_page.height_mm
                        valid_side = gap >= 0
                    elif position == "right":
                        gap = (block.bbox.x0 - element.bbox.x1) * logo_page.width_mm
                        valid_side = gap >= 0
                    elif position == "left":
                        gap = (element.bbox.x0 - block.bbox.x1) * logo_page.width_mm
                        valid_side = gap >= 0
                    elif position == "above":
                        gap = (element.bbox.y0 - block.bbox.y1) * logo_page.height_mm
                        valid_side = gap >= 0
                    else:
                        raise ValueError(f"Unsupported adjacent text position: {position}")
                    if valid_side:
                        adjacent_matches.append((block.text, gap))
            limit = float(adjacent_config.get("max_gap_mm", float("inf")))
            closest = min(adjacent_matches, key=lambda match: match[1]) if adjacent_matches else None
            evidence["adjacent_text"] = closest[0] if closest else None
            evidence["gap_mm"] = closest[1] if closest else None
            if closest is not None:
                confidences.extend(
                    block.confidence
                    for block in matching_text
                    if block.text == closest[0]
                )
            passed = passed and closest is not None and closest[1] <= limit
        checks.append({"element": evidence, "pass": passed})

    has_element = bool(elements)
    passed = has_element and all(check["pass"] for check in checks)
    return result_for(
        rule,
        "symbol_rule",
        "pass" if passed else "fail",
        observed={"elements": checks},
        expected={
            "kind": kind,
            "min_mm": minimum_size,
            "colour": expected_hue,
            "adjacent_text": adjacent_config,
            "panels": sorted(panel_names) if panel_names else None,
        },
        reason_codes=[] if passed else ["SYMBOL_RULE_NOT_SATISFIED"],
        input_confidences=confidences,
    )
