from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from typing import Any

from packguard.engine.registry import CheckResult, get_check
from packguard.models import ArtworkModel, CheckSpec, ProductSpec, Rule
from packguard.rules.schema import Rulebook
from packguard.llm.provider import LLMProvider


def _read_condition_value(
    key: str,
    artwork: ArtworkModel,
    spec: ProductSpec,
    market: str,
) -> tuple[bool, Any]:
    if key == "market":
        return True, market
    if key.startswith("spec."):
        key = key[5:]
    if hasattr(spec, key):
        return True, getattr(spec, key)
    if hasattr(artwork.fields, key):
        return True, getattr(artwork.fields, key)
    return False, None


def _condition_matches(
    applies_if: Mapping[str, Any],
    artwork: ArtworkModel,
    spec: ProductSpec,
    market: str,
) -> tuple[bool, str | None]:
    for key, expected in applies_if.items():
        exists, actual = _read_condition_value(key, artwork, spec, market)
        if isinstance(expected, dict):
            if "exists" in expected:
                actual_exists = exists and actual is not None
                matched = actual_exists == bool(expected["exists"])
            elif not exists:
                matched = False
            elif "in" in expected:
                matched = actual in expected["in"]
            elif "not_in" in expected:
                matched = actual not in expected["not_in"]
            elif "equals" in expected:
                matched = actual == expected["equals"]
            else:
                raise ValueError(f"Unsupported applies_if operator for {key!r}")
        else:
            matched = exists and actual == expected
        if not matched:
            if not exists:
                return False, f"applies_if field {key!r} is unavailable"
            return False, f"applies_if condition {key!r} did not match"
    return True, None


def _evaluate_check(
    rule: Rule,
    check: CheckSpec,
    artwork: ArtworkModel,
    spec: ProductSpec,
    provider: LLMProvider | None,
) -> CheckResult:
    if check.all is not None:
        children = [
            _evaluate_check(rule, child, artwork, spec, provider)
            for child in check.all
        ]
        if any(child.verdict == "fail" for child in children):
            verdict = "fail"
        elif any(child.verdict == "needs_review" for child in children):
            verdict = "needs_review"
        else:
            verdict = "pass"
        confidences = [
            value for child in children for value in child.input_confidences
        ]
        return CheckResult(
            rule_id=rule.id,
            check_type="all",
            verdict=verdict,
            observed={"children": [child.observed for child in children]},
            expected={"all": [child.expected for child in children]},
            reason_codes=[
                code for child in children for code in child.reason_codes
            ],
            input_confidences=confidences,
            confidence=min(confidences) if confidences else 1.0,
            sub_results=children,
        )
    if check.type is None:
        raise ValueError(f"Rule {rule.id} contains a check without a type")
    handler = get_check(check.type)
    return handler(rule.model_copy(update={"check": check}), artwork, spec, provider=provider)


def run_checks(
    rulebook: Rulebook | Sequence[Rulebook],
    artwork: ArtworkModel,
    spec: ProductSpec,
    *,
    provider: LLMProvider | None = None,
) -> list[CheckResult]:
    importlib.import_module("packguard.engine.checks")
    if isinstance(rulebook, Rulebook):
        book = rulebook
    else:
        from packguard.rules.loader import merge_rulebooks

        book = merge_rulebooks(rulebook)
    market = spec.market
    results: list[CheckResult] = []
    for rule in book.rules:
        if rule.markets and market not in rule.markets:
            results.append(
                CheckResult(
                    rule_id=rule.id,
                    check_type=rule.check.type or "all",
                    verdict="skipped",
                    applicable=False,
                    skipped_reason=(
                        f"market {market!r} is not in {rule.markets!r}"
                    ),
                    reason_codes=["MARKET_NOT_APPLICABLE"],
                )
            )
            continue
        if rule.applies_if:
            applicable, reason = _condition_matches(
                rule.applies_if, artwork, spec, market
            )
            if not applicable:
                results.append(
                    CheckResult(
                        rule_id=rule.id,
                        check_type=rule.check.type or "all",
                        verdict="skipped",
                        applicable=False,
                        skipped_reason=reason,
                        reason_codes=["APPLIES_IF_NOT_SATISFIED"],
                    )
                )
                continue
        result = _evaluate_check(rule, rule.check, artwork, spec, provider)
        if any(rule.id in note.rule_ids for note in book.notes if note.code == "RULE_CONFLICT"):
            result.reason_codes.append("RULE_CONFLICT")
            result.observed["rulebook_notes"] = [
                note.model_dump()
                for note in book.notes
                if note.code == "RULE_CONFLICT" and rule.id in note.rule_ids
            ]
        results.append(result)
    return results


def run_rulebook(
    rulebook: Rulebook,
    artwork: ArtworkModel,
    spec: ProductSpec,
    *,
    provider: LLMProvider | None = None,
) -> list[CheckResult]:
    return run_checks(rulebook, artwork, spec, provider=provider)
