from __future__ import annotations

from typing import Any

from packguard.engine.checks._common import check_params
from packguard.engine.registry import CheckResult, register_check, result_for
from packguard.models import ArtworkModel, ProductSpec, Rule


@register_check("barcode_valid")
def barcode_valid(
    rule: Rule,
    artwork: ArtworkModel,
    spec: ProductSpec,
    *,
    provider: Any = None,
) -> CheckResult:
    del provider
    params = check_params(rule.check)
    match_spec = bool(params.get("match_spec", False))
    minimum_width = float(params.get("min_width_mm", 0))
    expected_gtin = spec.gtin if match_spec else None
    checks = [
        {
            "gtin": barcode.gtin,
            "check_digit_valid": barcode.check_digit_valid,
            "matches_spec": expected_gtin is None or barcode.gtin == expected_gtin,
            "width_mm": barcode.width_mm,
            "width_valid": barcode.width_mm >= minimum_width,
            "confidence": barcode.confidence,
        }
        for barcode in artwork.barcodes
    ]
    passed = bool(checks) and all(
        item["check_digit_valid"]
        and item["matches_spec"]
        and item["width_valid"]
        for item in checks
    )
    return result_for(
        rule,
        "barcode_valid",
        "pass" if passed else "fail",
        observed={"barcodes": checks},
        expected={
            "gtin": expected_gtin,
            "min_width_mm": minimum_width,
            "check_digit_valid": True,
        },
        reason_codes=[] if passed else ["BARCODE_INVALID_OR_MISMATCHED"],
        input_confidences=[item["confidence"] for item in checks],
    )
