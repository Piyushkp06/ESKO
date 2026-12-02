from __future__ import annotations

import re
from typing import Any

from packguard.extract.fields import parse_quantity
from packguard.engine.checks._common import check_params
from packguard.engine.registry import CheckResult, register_check, result_for
from packguard.models import ArtworkModel, ProductSpec, Rule


def _values_for_field(artwork: ArtworkModel, field: str) -> list[dict[str, Any]]:
    patterns = {
        "gtin": r"(?<!\d)(?:\d{12,14})(?!\d)",
        "license_no": r"(?<!\d)\d{14}(?!\d)",
    }
    values: list[dict[str, Any]] = []
    for block in artwork.text:
        if field == "net_quantity":
            if not re.search(r"\bnet\s*(?:quantity|qty|wt|weight)\b", block.text, re.I):
                continue
            parsed = parse_quantity(block.text)
            value = (
                {"value": parsed.value, "unit": parsed.unit}
                if parsed is not None
                else None
            )
        elif field in patterns:
            match = re.search(patterns[field], block.text)
            value = match.group() if match else None
        else:
            value = None
        if value is not None:
            values.append(
                {
                    "panel": block.panel,
                    "value": value,
                    "text": block.text,
                    "confidence": block.confidence,
                }
            )
    return values


@register_check("cross_panel_consistency")
def cross_panel_consistency(
    rule: Rule,
    artwork: ArtworkModel,
    spec: ProductSpec,
    *,
    provider: Any = None,
) -> CheckResult:
    del spec, provider
    params = check_params(rule.check)
    fields = params.get("fields", [])
    comparisons: list[dict[str, Any]] = []
    mismatches: list[str] = []
    for field in fields:
        values = _values_for_field(artwork, str(field))
        unique_values = {
            tuple(sorted(item["value"].items()))
            if isinstance(item["value"], dict)
            else item["value"]
            for item in values
        }
        consistent = len(unique_values) <= 1
        if not consistent:
            mismatches.append(str(field))
        comparisons.append(
            {
                "field": str(field),
                "values": values,
                "consistent": consistent,
            }
        )
    passed = not mismatches
    return result_for(
        rule,
        "cross_panel_consistency",
        "pass" if passed else "fail",
        observed={"comparisons": comparisons},
        expected={"fields": fields, "consistent": True},
        reason_codes=[] if passed else ["CROSS_PANEL_MISMATCH"],
        input_confidences=[
            item["confidence"]
            for comparison in comparisons
            for item in comparison["values"]
        ],
    )
