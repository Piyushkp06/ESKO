from __future__ import annotations

from typing import Any

from packguard.engine.checks._common import (
    check_params,
    get_text_blocks,
    panel_for,
)
from packguard.engine.registry import CheckResult, register_check, result_for
from packguard.models import ArtworkModel, ProductSpec, Rule


@register_check("zone_position")
def zone_position(
    rule: Rule,
    artwork: ArtworkModel,
    spec: ProductSpec,
    *,
    provider: Any = None,
) -> CheckResult:
    del spec, provider
    params = check_params(rule.check)
    target = str(params.get("target", ""))
    if not target:
        raise ValueError(f"{rule.id}: zone_position requires target")
    panel_name = str(params.get("panel", ""))
    blocks = get_text_blocks(artwork, target, panel=panel_name or None)
    region = params.get("region", {})
    y_from, y_to = float(region.get("y_from", 0)), float(region.get("y_to", 1))
    x_from, x_to = float(region.get("x_from", 0)), float(region.get("x_to", 1))
    panel = panel_for(artwork, panel_name or None)

    positions: list[dict[str, Any]] = []
    for block in blocks:
        bbox = block.bbox
        if panel is not None:
            panel_width = panel.bbox.x1 - panel.bbox.x0
            panel_height = panel.bbox.y1 - panel.bbox.y0
            if panel_width <= 0 or panel_height <= 0:
                raise ValueError(f"Panel {panel_name!r} has an empty bbox")
            center_x = ((bbox.x0 + bbox.x1) / 2 - panel.bbox.x0) / panel_width
            center_y = ((bbox.y0 + bbox.y1) / 2 - panel.bbox.y0) / panel_height
        else:
            center_x = (bbox.x0 + bbox.x1) / 2
            center_y = (bbox.y0 + bbox.y1) / 2
        positions.append(
            {
                "text": block.text,
                "center_x": center_x,
                "center_y": center_y,
                "inside_region": x_from <= center_x <= x_to
                and y_from <= center_y <= y_to,
                "confidence": block.confidence,
            }
        )

    matches = [position for position in positions if position["inside_region"]]
    return result_for(
        rule,
        "zone_position",
        "pass" if matches else "fail",
        observed={"positions": positions, "panel": panel_name or None},
        expected={"region": {"x_from": x_from, "x_to": x_to, "y_from": y_from, "y_to": y_to}},
        reason_codes=[] if matches else ["TARGET_OUTSIDE_ZONE"],
        input_confidences=[position["confidence"] for position in positions],
    )
