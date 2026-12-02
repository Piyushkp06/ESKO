from __future__ import annotations

from typing import Any

from packguard.engine.checks._common import (
    check_params,
    input_confidences,
    normalized_nutrient_key,
)
from packguard.engine.registry import CheckResult, register_check, result_for
from packguard.models import ArtworkModel, ProductSpec, Rule


@register_check("numeric_consistency")
def numeric_consistency(
    rule: Rule,
    artwork: ArtworkModel,
    spec: ProductSpec,
    *,
    provider: Any = None,
) -> CheckResult:
    del provider
    params = check_params(rule.check)
    tolerance_pct = float(params.get("tol_pct", 10))
    nutrition = {
        normalized_nutrient_key(key): float(value)
        for key, value in artwork.fields.nutrition_per_100.items()
    }
    results: list[dict[str, Any]] = []
    missing: list[str] = []

    required = ("energy", "protein", "carbohydrate", "total_fat")
    if all(key in nutrition for key in required):
        expected_energy = (
            4 * nutrition["protein"]
            + 4 * nutrition["carbohydrate"]
            + 9 * nutrition["total_fat"]
        )
        observed_energy = nutrition["energy"]
        difference_pct = (
            abs(observed_energy - expected_energy) / abs(expected_energy) * 100
            if expected_energy
            else (0.0 if observed_energy == 0 else float("inf"))
        )
        results.append(
            {
                "check": "energy_kcal",
                "observed": observed_energy,
                "expected": expected_energy,
                "difference_pct": difference_pct,
                "pass": difference_pct <= tolerance_pct,
            }
        )
    else:
        missing.extend(key for key in required if key not in nutrition)

    if "sugars" in nutrition and "carbohydrate" in nutrition:
        results.append(
            {
                "check": "sugars_le_carbohydrate",
                "observed": nutrition["sugars"],
                "expected": {"maximum": nutrition["carbohydrate"]},
                "pass": nutrition["sugars"] <= nutrition["carbohydrate"],
            }
        )

    serving = spec.serving_size
    for row in artwork.fields.nutrition_rows:
        if row.per_serving is None:
            continue
        if serving is None:
            missing.append(f"{row.nutrient}.serving_size")
            continue
        basis_unit = spec.net_quantity.unit
        if serving.unit and basis_unit and serving.unit.lower() != basis_unit.lower():
            missing.append(f"{row.nutrient}.incompatible_serving_unit")
            continue
        expected_serving = row.per_100 * serving.value / 100
        difference_pct = (
            abs(row.per_serving - expected_serving) / abs(expected_serving) * 100
            if expected_serving
            else (0.0 if row.per_serving == 0 else float("inf"))
        )
        results.append(
            {
                "check": f"{row.nutrient}.per_serving",
                "observed": row.per_serving,
                "expected": expected_serving,
                "difference_pct": difference_pct,
                "pass": difference_pct <= tolerance_pct,
            }
        )

    failures = [item for item in results if not item["pass"]]
    if failures:
        verdict = "fail"
        reason_codes = ["NUMERIC_INCONSISTENCY"]
    elif missing:
        verdict = "needs_review"
        reason_codes = ["INCOMPLETE_NUMERIC_DATA"]
    else:
        verdict = "pass"
        reason_codes = []

    confidence_blocks = [
        block
        for block in artwork.text
        if any(
            token in block.text.lower()
            for token in ("energy", "protein", "carbohydrate", "sugar", "fat")
        )
    ]
    return result_for(
        rule,
        "numeric_consistency",
        verdict,
        observed={"checks": results, "missing": missing},
        expected={"energy_formula": "4*protein + 4*carbohydrate + 9*fat", "tol_pct": tolerance_pct},
        reason_codes=reason_codes,
        input_confidences=input_confidences(confidence_blocks),
    )
