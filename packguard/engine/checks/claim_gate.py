from __future__ import annotations

import re
from typing import Any

from packguard.engine.checks._common import (
    check_params,
    normalized_nutrient_key,
    normalize_text,
)
from packguard.engine.registry import CheckResult, register_check, result_for
from packguard.models import ArtworkModel, ProductSpec, Rule

_CONDITION_RE = re.compile(
    r"^\s*(?P<field>[a-zA-Z0-9_]+)\s*(?P<op><=|>=|==|!=|<|>)\s*(?P<value>-?\d+(?:\.\d+)?)\s*$"
)


def _condition_passes(condition: str, artwork: ArtworkModel) -> tuple[bool | None, Any, Any]:
    match = _CONDITION_RE.match(condition)
    if match is None:
        raise ValueError(f"Unsupported claim-gate condition: {condition}")
    field = match.group("field")
    expected = float(match.group("value"))
    key = field.removesuffix("_per_100")
    key = normalized_nutrient_key(key)
    observed = artwork.fields.nutrition_per_100.get(key)
    if observed is None:
        return None, None, expected
    operators = {
        "<=": lambda left, right: left <= right,
        ">=": lambda left, right: left >= right,
        "==": lambda left, right: left == right,
        "!=": lambda left, right: left != right,
        "<": lambda left, right: left < right,
        ">": lambda left, right: left > right,
    }
    return operators[match.group("op")](float(observed), expected), observed, expected


@register_check("claim_gate")
def claim_gate(
    rule: Rule,
    artwork: ArtworkModel,
    spec: ProductSpec,
    *,
    provider: Any = None,
) -> CheckResult:
    del spec, provider
    params = check_params(rule.check)
    claim_rules = params.get("claims", [])
    detected = list(artwork.fields.claims)
    full_text = "\n".join(block.text for block in artwork.text)
    for entry in claim_rules:
        phrases = entry.get("phrases", []) if isinstance(entry, dict) else [entry]
        for phrase in phrases:
            if normalize_text(str(phrase)) in normalize_text(full_text):
                detected.append(str(phrase))
    detected = list(dict.fromkeys(detected))

    evaluations: list[dict[str, Any]] = []
    missing_value = False
    failures = False
    for phrase in detected:
        matching_rule = next(
            (
                entry
                for entry in claim_rules
                if isinstance(entry, dict)
                and any(
                    normalize_text(str(variant)) in normalize_text(phrase)
                    for variant in entry.get("phrases", [])
                )
            ),
            None,
        )
        if matching_rule is None:
            evaluations.append({"claim": phrase, "condition": None, "pass": True})
            continue
        outcome, observed, expected = _condition_passes(
            str(matching_rule.get("condition", "")), artwork
        )
        if outcome is None:
            missing_value = True
        elif not outcome:
            failures = True
        evaluations.append(
            {
                "claim": phrase,
                "condition": matching_rule.get("condition"),
                "observed": observed,
                "expected": expected,
                "pass": outcome,
            }
        )
    verdict = "fail" if failures else "needs_review" if missing_value else "pass"
    reason_codes = (
        ["CLAIM_PRECONDITION_FAILED"]
        if failures
        else ["MISSING_CLAIM_DATA"]
        if missing_value
        else []
    )
    confidences = [
        block.confidence
        for block in artwork.text
        if any(normalize_text(claim) in normalize_text(block.text) for claim in detected)
    ]
    return result_for(
        rule,
        "claim_gate",
        verdict,
        observed={"claims": evaluations},
        expected={"rules": claim_rules},
        reason_codes=reason_codes,
        input_confidences=confidences,
    )
