from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from packguard.models import Rule

CheckVerdict = Literal["pass", "fail", "needs_review", "skipped"]
CheckFunction = Callable[..., "CheckResult"]


class CheckResult(BaseModel):
    rule_id: str
    check_type: str
    verdict: CheckVerdict
    applicable: bool = True
    skipped_reason: str | None = None
    reason_codes: list[str] = Field(default_factory=list)
    observed: dict[str, Any] = Field(default_factory=dict)
    expected: dict[str, Any] = Field(default_factory=dict)
    input_confidences: list[float] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0, le=1)
    sub_results: list[CheckResult] = Field(default_factory=list)


CHECK_REGISTRY: dict[str, CheckFunction] = {}


def register_check(check_type: str) -> Callable[[CheckFunction], CheckFunction]:
    if not check_type.strip():
        raise ValueError("Check type cannot be empty")

    def decorator(function: CheckFunction) -> CheckFunction:
        existing = CHECK_REGISTRY.get(check_type)
        if existing is not None and existing is not function:
            raise ValueError(f"Check type {check_type!r} is already registered")
        CHECK_REGISTRY[check_type] = function
        return function

    return decorator


def get_check(check_type: str) -> CheckFunction:
    try:
        return CHECK_REGISTRY[check_type]
    except KeyError as exc:
        raise ValueError(f"Unregistered check type: {check_type}") from exc


def result_for(
    rule: Rule,
    check_type: str,
    verdict: CheckVerdict,
    *,
    observed: dict[str, Any] | None = None,
    expected: dict[str, Any] | None = None,
    reason_codes: list[str] | None = None,
    input_confidences: list[float] | None = None,
) -> CheckResult:
    confidences = input_confidences or []
    return CheckResult(
        rule_id=rule.id,
        check_type=check_type,
        verdict=verdict,
        observed=observed or {},
        expected=expected or {},
        reason_codes=reason_codes or [],
        input_confidences=confidences,
        confidence=min(confidences) if confidences else 1.0,
    )
