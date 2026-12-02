from __future__ import annotations

import math
import re
from typing import Any

from packguard.engine.checks._common import check_params
from packguard.engine.registry import CheckResult, register_check, result_for
from packguard.models import ArtworkModel, ProductSpec, Rule


def srgb_to_lab(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    def linearize(value: int) -> float:
        channel = value / 255
        return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4

    red, green, blue = (linearize(channel) for channel in rgb)
    x = (0.4124564 * red + 0.3575761 * green + 0.1804375 * blue) / 0.95047
    y = 0.2126729 * red + 0.7151522 * green + 0.0721750 * blue
    z = (0.0193339 * red + 0.1191920 * green + 0.9503041 * blue) / 1.08883

    def f(value: float) -> float:
        return value ** (1 / 3) if value > 0.008856451679 else 7.787037037 * value + 16 / 116

    fx, fy, fz = f(x), f(y), f(z)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def delta_e_2000(
    first: tuple[float, float, float],
    second: tuple[float, float, float],
) -> float:
    l1, a1, b1 = first
    l2, a2, b2 = second
    c1, c2 = math.hypot(a1, b1), math.hypot(a2, b2)
    mean_c = (c1 + c2) / 2
    g = 0.5 * (1 - math.sqrt(mean_c**7 / (mean_c**7 + 25**7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = math.hypot(a1p, b1), math.hypot(a2p, b2)
    h1p = math.degrees(math.atan2(b1, a1p)) % 360 if c1p else 0
    h2p = math.degrees(math.atan2(b2, a2p)) % 360 if c2p else 0
    delta_l = l2 - l1
    delta_c = c2p - c1p
    if c1p * c2p == 0:
        delta_h_angle = 0
    else:
        delta_h_angle = h2p - h1p
        if delta_h_angle > 180:
            delta_h_angle -= 360
        elif delta_h_angle < -180:
            delta_h_angle += 360
    delta_h = 2 * math.sqrt(c1p * c2p) * math.sin(math.radians(delta_h_angle / 2))
    mean_l = (l1 + l2) / 2
    mean_cp = (c1p + c2p) / 2
    if c1p * c2p == 0:
        mean_hp = h1p + h2p
    elif abs(h1p - h2p) <= 180:
        mean_hp = (h1p + h2p) / 2
    elif h1p + h2p < 360:
        mean_hp = (h1p + h2p + 360) / 2
    else:
        mean_hp = (h1p + h2p - 360) / 2
    t = (
        1
        - 0.17 * math.cos(math.radians(mean_hp - 30))
        + 0.24 * math.cos(math.radians(2 * mean_hp))
        + 0.32 * math.cos(math.radians(3 * mean_hp + 6))
        - 0.20 * math.cos(math.radians(4 * mean_hp - 63))
    )
    delta_theta = 30 * math.exp(-((mean_hp - 275) / 25) ** 2)
    rc = 2 * math.sqrt(mean_cp**7 / (mean_cp**7 + 25**7))
    sl = 1 + 0.015 * (mean_l - 50) ** 2 / math.sqrt(20 + (mean_l - 50) ** 2)
    sc = 1 + 0.045 * mean_cp
    sh = 1 + 0.015 * mean_cp * t
    rt = -math.sin(math.radians(2 * delta_theta)) * rc
    dl, dc, dh = delta_l / sl, delta_c / sc, delta_h / sh
    return math.sqrt(dl * dl + dc * dc + dh * dh + rt * dc * dh)


def _hex_rgb(value: str) -> tuple[int, int, int]:
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        raise ValueError(f"Invalid sRGB hex colour: {value}")
    return (
        int(value[1:3], 16),
        int(value[3:5], 16),
        int(value[5:7], 16),
    )


@register_check("colour_match")
def colour_match(
    rule: Rule,
    artwork: ArtworkModel,
    spec: ProductSpec,
    *,
    provider: Any = None,
) -> CheckResult:
    del spec, provider
    params = check_params(rule.check)
    reference_lab_raw = params.get("reference_lab")
    if reference_lab_raw is not None:
        reference_lab = tuple(float(value) for value in reference_lab_raw)
        if len(reference_lab) != 3:
            raise ValueError("reference_lab must have three components")
    elif "reference_hex" in params:
        reference_lab = srgb_to_lab(_hex_rgb(str(params["reference_hex"])))
    else:
        raise ValueError(f"{rule.id}: colour_match requires reference_lab or reference_hex")
    target = str(params.get("target", ""))
    candidates = [
        element
        for element in artwork.elements
        if not target
        or element.kind == target
        or element.id == target
        or (target == "logo_primary" and element.kind in {"brand_logo", "fssai_logo"})
    ]
    max_difference = float(params.get("max_de", 5))
    measurements: list[dict[str, Any]] = []
    for element in candidates:
        if element.dominant_rgb is None:
            continue
        difference = delta_e_2000(srgb_to_lab(element.dominant_rgb), reference_lab)
        measurements.append(
            {
                "element_id": element.id,
                "rgb": element.dominant_rgb,
                "delta_e_2000": difference,
                "pass": difference <= max_difference,
                "confidence": element.detect_confidence,
            }
        )
    if not measurements:
        verdict = "needs_review"
        reason_codes = ["TARGET_COLOUR_UNAVAILABLE"]
    else:
        passed = all(item["pass"] for item in measurements)
        verdict = "pass" if passed else "fail"
        reason_codes = [] if passed else ["COLOUR_OUT_OF_TOLERANCE"]
    return result_for(
        rule,
        "colour_match",
        verdict,
        observed={"measurements": measurements},
        expected={"target": target, "reference_lab": reference_lab, "max_de": max_difference},
        reason_codes=reason_codes,
        input_confidences=[item["confidence"] for item in measurements],
    )
