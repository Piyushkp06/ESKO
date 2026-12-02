from __future__ import annotations

from typing import Any

from packguard.engine.checks._common import (
    check_params,
    get_text_blocks,
    panel_for,
)
from packguard.engine.registry import CheckResult, register_check, result_for
from packguard.models import ArtworkModel, ProductSpec, Rule


def _height(block, measure: str) -> float | None:
    if measure == "x_height":
        return block.x_height_mm
    if measure == "cap_height":
        return block.cap_height_mm
    if measure == "em":
        return block.font_size_pt * 0.352778 if block.font_size_pt is not None else None
    raise ValueError(f"Unsupported text height measure: {measure}")


def _threshold(params: dict[str, Any], area_cm2: float) -> float | None:
    tiers = params.get("tiers_by_pdp_area_cm2", [])
    for tier in tiers:
        maximum = tier.get("max")
        if maximum is None or area_cm2 <= float(maximum):
            return float(tier["min_mm"])
    if "min_mm" in params:
        return float(params["min_mm"])
    return None


@register_check("min_text_height")
def min_text_height(
    rule: Rule,
    artwork: ArtworkModel,
    spec: ProductSpec,
    *,
    provider: Any = None,
) -> CheckResult:
    del spec, provider
    params = check_params(rule.check)
    measure = str(params.get("measure", "x_height"))
    targets = params.get("targets", ["all_mandatory"])
    panel = panel_for(artwork, str(params.get("panel", "front_pdp")))
    target_panel = params.get("target_panel")
    area = params.get("pdp_area_cm2")
    if area is None and panel is not None:
        area = panel.area_cm2
    if area is None:
        return result_for(
            rule,
            "min_text_height",
            "needs_review",
            observed={"pdp_area_cm2": None},
            expected={"measure": measure, "min_mm": None},
            reason_codes=["NO_PDP_AREA"],
        )
    minimum = _threshold(params, float(area))
    if minimum is None:
        return result_for(
            rule,
            "min_text_height",
            "needs_review",
            observed={"pdp_area_cm2": area},
            reason_codes=["NO_HEIGHT_THRESHOLD"],
        )

    measurements: list[dict[str, Any]] = []
    confidences: list[float] = []
    missing: list[str] = []
    for target in targets:
        blocks = get_text_blocks(
            artwork,
            str(target),
            panel=str(target_panel) if target_panel else None,
        )
        if not blocks:
            missing.append(str(target))
            continue
        for block in blocks:
            measured = _height(block, measure)
            if measured is None:
                missing.append(block.id)
                continue
            measurements.append(
                {
                    "target": str(target),
                    "text": block.text,
                    "height_mm": measured,
                    "height_method": block.height_method,
                }
            )
            confidences.append(block.confidence)

    if not measurements:
        verdict = "needs_review"
        reason_codes = ["MISSING_TARGET_TEXT"]
    else:
        below = [item for item in measurements if item["height_mm"] < minimum]
        verdict = "fail" if below else "pass"
        reason_codes = ["MIN_TEXT_HEIGHT_BELOW_LIMIT"] if below else []
        if missing:
            reason_codes.append("INCOMPLETE_TARGET_MEASUREMENTS")
    return result_for(
        rule,
        "min_text_height",
        verdict,
        observed={"measurements": measurements, "missing": missing, "pdp_area_cm2": area},
        expected={"measure": measure, "min_mm": minimum},
        reason_codes=reason_codes,
        input_confidences=confidences,
    )
