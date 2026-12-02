from __future__ import annotations

import re
from typing import Any

from packguard.engine.checks._common import check_params, normalize_text
from packguard.engine.registry import CheckResult, register_check, result_for
from packguard.models import ArtworkModel, ProductSpec, Rule

_SYNONYMS = {
    "soya": "soy",
    "soy": "soy",
    "dairy": "milk",
    "milk": "milk",
    "groundnut": "peanut",
    "peanut": "peanut",
}


def _canonical(value: str) -> str:
    normalized = normalize_text(value)
    return _SYNONYMS.get(normalized, normalized)


def _allergen_pattern(canonical: str) -> re.Pattern[str]:
    variants = [
        term for term, normalized in _SYNONYMS.items() if normalized == canonical
    ]
    variants.append(canonical)
    alternatives = "|".join(
        re.escape(term) for term in sorted(set(variants), key=len, reverse=True)
    )
    return re.compile(rf"\b(?:{alternatives})\b", re.IGNORECASE)


@register_check("allergen_emphasis")
def allergen_emphasis(
    rule: Rule,
    artwork: ArtworkModel,
    spec: ProductSpec,
    *,
    provider: Any = None,
) -> CheckResult:
    del provider
    params = check_params(rule.check)
    emphasis = str(params.get("emphasis", "bold")).lower()
    require_statement = bool(params.get("require_contains_statement", True))
    actual_ingredients = " ".join(artwork.fields.ingredients)
    statement_allergens = {
        _canonical(allergen)
        for statement in artwork.fields.allergen_statements
        if statement.kind == "contains"
        for allergen in statement.allergens
    }
    checks: list[dict[str, Any]] = []
    confidences: list[float] = []
    for allergen in spec.allergens:
        canonical = _canonical(allergen)
        token_pattern = _allergen_pattern(canonical)
        ingredients_match = token_pattern.search(actual_ingredients) is not None
        emphasis_blocks = [
            block
            for block in artwork.text
            if token_pattern.search(block.text)
            and (
                (emphasis == "bold" and block.bold is True)
                or (emphasis == "caps" and block.text == block.text.upper())
            )
        ]
        statement_match = canonical in statement_allergens
        if require_statement and not statement_allergens:
            statement_match = any(
                re.search(r"\bcontains\b", block.text, flags=re.IGNORECASE)
                and token_pattern.search(block.text)
                for block in artwork.text
            )
        checks.append(
            {
                "allergen": allergen,
                "ingredients_match": ingredients_match,
                "emphasis_match": bool(emphasis_blocks),
                "contains_statement_match": statement_match if require_statement else True,
            }
        )
        input_blocks = [
            block
            for block in artwork.text
            if token_pattern.search(block.text)
            or re.search(r"\b(?:contains|may contain)\b", block.text, re.I)
        ]
        confidences.extend(block.confidence for block in input_blocks)
    passed = all(
        item["ingredients_match"]
        and item["emphasis_match"]
        and item["contains_statement_match"]
        for item in checks
    )
    return result_for(
        rule,
        "allergen_emphasis",
        "pass" if passed else "fail",
        observed={"allergens": checks},
        expected={
            "allergens": spec.allergens,
            "emphasis": emphasis,
            "require_contains_statement": require_statement,
        },
        reason_codes=[] if passed else ["ALLERGEN_EMPHASIS_MISSING"],
        input_confidences=confidences,
    )
