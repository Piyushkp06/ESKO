from __future__ import annotations

import re
from typing import Any

from packguard.engine.checks._common import (
    check_params,
    field_value,
    normalized_nutrient_key,
    spec_value,
)
from packguard.engine.registry import CheckResult, register_check, result_for
from packguard.models import ArtworkModel, ProductSpec, Quantity, Rule


def _nutrition_map(value: dict[str, float]) -> dict[str, float]:
    return {normalized_nutrient_key(key): float(amount) for key, amount in value.items()}


def _quantity_base(quantity: Quantity) -> tuple[str | None, float]:
    unit = quantity.unit.strip().lower()
    conversions = {
        "g": ("mass", 1.0),
        "kg": ("mass", 1000.0),
        "oz": ("mass", 28.349523125),
        "ml": ("volume", 1.0),
        "l": ("volume", 1000.0),
        "fl oz": ("volume", 29.5735295625),
    }
    dimension, factor = conversions.get(unit, (None, 1.0))
    return dimension, quantity.value * factor


@register_check("spec_match")
def spec_match(
    rule: Rule,
    artwork: ArtworkModel,
    spec: ProductSpec,
    *,
    provider: Any = None,
) -> CheckResult:
    del provider
    params = check_params(rule.check)
    field = str(params.get("field", ""))
    if not field:
        raise ValueError(f"{rule.id}: spec_match requires field")
    observed = field_value(artwork, field)
    expected = spec_value(spec, field)
    if observed is None or expected is None:
        missing = "MISSING_SPEC_FIELD" if expected is None else "MISSING_EXTRACTED_FIELD"
        return result_for(
            rule,
            "spec_match",
            "needs_review",
            observed={field: observed},
            expected={field: expected},
            reason_codes=[missing],
        )

    mode = str(params.get("mode", "exact"))
    tolerance_pct = float(params.get("tol_pct", 0.0))
    tolerance_abs = float(params.get("tol", 0.0))
    if field == "nutrition_per_100" and isinstance(observed, dict) and isinstance(expected, dict):
        actual_map = _nutrition_map(observed)
        expected_map = _nutrition_map(expected)
        comparisons = {
            key: key in actual_map
            and abs(actual_map[key] - value) <= abs(value) * tolerance_pct / 100
            for key, value in expected_map.items()
        }
        passes = bool(comparisons) and all(comparisons.values())
        actual_value: Any = actual_map
        expected_value: Any = expected_map
    elif isinstance(observed, Quantity) and isinstance(expected, Quantity):
        if mode == "unit_aware":
            observed_dimension, observed_value = _quantity_base(observed)
            expected_dimension, expected_value = _quantity_base(expected)
            units_match = (
                observed_dimension == expected_dimension
                if observed_dimension is not None and expected_dimension is not None
                else observed.unit.strip().lower() == expected.unit.strip().lower()
            )
        elif mode == "exact":
            observed_value, expected_value = observed.value, expected.value
            units_match = observed.unit.strip().lower() == expected.unit.strip().lower()
        else:
            observed_value, expected_value = observed.value, expected.value
            units_match = True
        allowed_difference = max(
            tolerance_abs,
            abs(expected_value) * tolerance_pct / 100,
        )
        values_match = abs(observed_value - expected_value) <= allowed_difference
        passes = values_match and units_match
        actual_value = observed.model_dump()
        expected_value = expected.model_dump()
    elif isinstance(observed, (int, float)) and isinstance(expected, (int, float)):
        passes = abs(float(observed) - float(expected)) <= (
            abs(float(expected)) * tolerance_pct / 100
        )
        actual_value, expected_value = observed, expected
    else:
        passes = observed == expected
        actual_value, expected_value = observed, expected

    confidence_patterns = {
        "net_quantity": r"\bnet\s*(?:quantity|qty|wt|weight)\b",
        "nutrition_per_100": r"\b(?:energy|protein|carbohydrate|sugars?|fat)\b",
        "ingredients": r"\bingredients?\b",
        "allergens": r"\b(?:contains|may contain)\b",
        "gtin": r"\b\d{12,14}\b",
        "license_no": r"\b\d{14}\b",
    }
    confidence_pattern = confidence_patterns.get(field)
    return result_for(
        rule,
        "spec_match",
        "pass" if passes else "fail",
        observed={field: actual_value},
        expected={
            field: expected_value,
            "mode": mode,
            "tol": tolerance_abs,
            "tol_pct": tolerance_pct,
        },
        reason_codes=[] if passes else ["SPEC_MISMATCH"],
        input_confidences=[
            block.confidence
            for block in artwork.text
            if confidence_pattern
            and re.search(confidence_pattern, block.text, flags=re.IGNORECASE)
        ],
    )
