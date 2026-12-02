from __future__ import annotations

from typing import Any

from packguard.engine.checks._common import check_params, get_text_blocks
from packguard.engine.registry import CheckResult, register_check, result_for
from packguard.models import ArtworkModel, ProductSpec, Rule, TextBlock


def _linearize(channel: int) -> float:
    value = channel / 255
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    red, green, blue = (_linearize(channel) for channel in rgb)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def contrast_ratio(
    foreground: tuple[int, int, int],
    background: tuple[int, int, int],
) -> float:
    lighter, darker = sorted(
        (_relative_luminance(foreground), _relative_luminance(background)),
        reverse=True,
    )
    return (lighter + 0.05) / (darker + 0.05)


@register_check("contrast_ratio")
def contrast_ratio_check(
    rule: Rule,
    artwork: ArtworkModel,
    spec: ProductSpec,
    *,
    provider: Any = None,
) -> CheckResult:
    del spec, provider
    params = check_params(rule.check)
    minimum = float(params.get("min_ratio", 4.5))
    targets = params.get("targets")
    if not targets:
        targets = ["all"]
    blocks: list[TextBlock] = []
    for target in targets:
        blocks.extend(
            artwork.text if str(target) == "all" else get_text_blocks(artwork, str(target))
        )
    measurements: list[dict[str, Any]] = []
    missing_background: list[str] = []
    for block in blocks:
        if block.color_rgb is None or block.bg_rgb is None:
            missing_background.append(block.id)
            continue
        ratio = contrast_ratio(block.color_rgb, block.bg_rgb)
        measurements.append(
            {"text": block.text, "ratio": ratio, "pass": ratio >= minimum}
        )
    if not measurements:
        verdict = "needs_review"
        reason_codes = ["COMPLEX_BACKGROUND"]
    else:
        failures = [measurement for measurement in measurements if not measurement["pass"]]
        if failures:
            verdict = "fail"
            reason_codes = ["CONTRAST_BELOW_LIMIT"]
        elif missing_background:
            verdict = "needs_review"
            reason_codes = ["COMPLEX_BACKGROUND"]
        else:
            verdict = "pass"
            reason_codes = []
    return result_for(
        rule,
        "contrast_ratio",
        verdict,
        observed={"measurements": measurements, "missing_background": missing_background},
        expected={"min_ratio": minimum},
        reason_codes=reason_codes,
        input_confidences=[block.confidence for block in blocks],
    )
