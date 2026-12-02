from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import yaml

from packguard.models import CheckSpec, Rule
from packguard.rules.schema import Rulebook, RulebookNote

_MIN_THRESHOLDS = (
    "min_mm",
    "min_height_mm",
    "min_width_mm",
    "min_size_mm",
    "min_ratio",
)
_MAX_THRESHOLDS = ("max_de", "max_gap_mm", "tol_pct", "tolerance")


def load_rulebook(path: Path | str) -> Rulebook:
    source_path = Path(path)
    with source_path.open("r", encoding="utf-8") as file:
        payload = yaml.safe_load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"Rulebook must contain a YAML mapping: {source_path}")
    rulebook = Rulebook.model_validate(payload)
    inherited_markets = rulebook.markets
    rules = [
        rule.model_copy(update={"markets": rule.markets or inherited_markets})
        for rule in rulebook.rules
    ]
    return rulebook.model_copy(update={"rules": rules})


def load_rulebooks(paths: Iterable[Path | str]) -> list[Rulebook]:
    return [load_rulebook(path) for path in paths]


def _check_params(check: CheckSpec) -> dict[str, Any]:
    params = dict(check.params)
    if check.model_extra:
        params.update(check.model_extra)
    return params


def _target_keys(check: CheckSpec) -> list[tuple[str, str]]:
    if check.all is not None:
        return [key for child in check.all for key in _target_keys(child)]
    check_type = check.type or ""
    params = _check_params(check)
    targets = params.get("targets")
    if isinstance(targets, list) and targets:
        return [(check_type, str(target)) for target in targets]
    target = next(
        (
            params[key]
            for key in ("target", "field", "kind", "formula", "pattern")
            if key in params
        ),
        check_type,
    )
    return [(check_type, str(target))]


def _threshold_values(check: CheckSpec) -> dict[str, float | tuple[float, ...]]:
    if check.all is not None:
        combined: dict[str, float | tuple[float, ...]] = {}
        for child in check.all:
            combined.update(_threshold_values(child))
        return combined
    params = _check_params(check)
    values: dict[str, float | tuple[float, ...]] = {}
    for key in _MIN_THRESHOLDS + _MAX_THRESHOLDS:
        value = params.get(key)
        if isinstance(value, (int, float)):
            values[key] = float(value)
    tiers = params.get("tiers_by_pdp_area_cm2")
    if isinstance(tiers, list):
        tier_values = tuple(
            float(tier["min_mm"])
            for tier in tiers
            if isinstance(tier, dict) and isinstance(tier.get("min_mm"), (int, float))
        )
        if tier_values:
            values["min_mm"] = tier_values
    return values


def _threshold_comparison(first: Rule, second: Rule) -> tuple[bool, Rule]:
    first_values = _threshold_values(first.check)
    second_values = _threshold_values(second.check)
    differences = [
        key
        for key in first_values.keys() & second_values.keys()
        if first_values[key] != second_values[key]
    ]
    if not differences:
        return False, first
    prefers_first = False
    prefers_second = False
    for key in differences:
        first_value, second_value = first_values[key], second_values[key]
        if isinstance(first_value, tuple) or isinstance(second_value, tuple):
            if not isinstance(first_value, tuple) or not isinstance(second_value, tuple):
                continue
            if len(first_value) != len(second_value):
                continue
            if key in _MAX_THRESHOLDS:
                first_is_stricter = all(left <= right for left, right in zip(first_value, second_value))
                second_is_stricter = all(right <= left for left, right in zip(first_value, second_value))
            else:
                first_is_stricter = all(left >= right for left, right in zip(first_value, second_value))
                second_is_stricter = all(right >= left for left, right in zip(first_value, second_value))
            prefers_first = prefers_first or (first_is_stricter and first_value != second_value)
            prefers_second = prefers_second or (second_is_stricter and first_value != second_value)
            continue
        if key in _MAX_THRESHOLDS:
            prefers_first = prefers_first or float(first_value) < float(second_value)
            prefers_second = prefers_second or float(second_value) < float(first_value)
        else:
            prefers_first = prefers_first or float(first_value) > float(second_value)
            prefers_second = prefers_second or float(second_value) > float(first_value)
    winner = second if prefers_second and not prefers_first else first
    return True, winner


def _conflict_key(rule: Rule) -> tuple[str, str] | None:
    keys = _target_keys(rule.check)
    return keys[0] if len(keys) == 1 else None


def merge_rulebooks(rulebooks: Sequence[Rulebook]) -> Rulebook:
    if not rulebooks:
        raise ValueError("At least one rulebook is required for merging")

    merged_rules: list[Rule] = []
    winner_by_target: dict[tuple[str, str], int] = {}
    notes: list[RulebookNote] = [
        note for rulebook in rulebooks for note in rulebook.notes
    ]

    for rulebook in rulebooks:
        for rule in rulebook.rules:
            conflict_key = _conflict_key(rule)
            existing_index = winner_by_target.get(conflict_key) if conflict_key else None
            if existing_index is None:
                if any(existing.id == rule.id for existing in merged_rules):
                    raise ValueError(f"Duplicate rule id while merging: {rule.id}")
                merged_rules.append(rule)
                if conflict_key is not None:
                    winner_by_target[conflict_key] = len(merged_rules) - 1
                continue

            existing = merged_rules[existing_index]
            is_conflict, winner = _threshold_comparison(existing, rule)
            if not is_conflict:
                continue
            if conflict_key is None:
                raise RuntimeError("Conflict key unexpectedly missing")
            loser = existing if winner is rule else rule
            if winner is rule:
                merged_rules[existing_index] = rule
            notes.append(
                RulebookNote(
                    code="RULE_CONFLICT",
                    message=(
                        f"Rules {existing.id} and {rule.id} target "
                        f"{conflict_key[1]!r} with different thresholds; "
                        f"{winner.id} is retained as stricter where the thresholds are comparable."
                    ),
                    rule_ids=[winner.id, loser.id],
                )
            )

    markets = list(dict.fromkeys(market for book in rulebooks for market in book.markets))
    documents_by_id: dict[str, Any] = {}
    for book in rulebooks:
        for document in book.documents:
            documents_by_id.setdefault(document.id, document)

    return Rulebook(
        rulebook="+".join(book.name for book in rulebooks),
        version="+".join(dict.fromkeys(book.version for book in rulebooks)),
        market=markets,
        documents=list(documents_by_id.values()),
        rules=merged_rules,
        notes=notes,
    )
