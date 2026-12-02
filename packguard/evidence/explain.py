from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel

from packguard.engine.registry import CheckResult
from packguard.llm.provider import LLMProvider
from packguard.models import ProductSpec, Rule

_NUMBER_PATTERN = re.compile(
    r"(?<![\w.])\d+(?:[.,]\d+)?"
    r"(?:\s*(?:%|mm|cm|m|g|kg|ml|l|oz|fl\s?oz|kcal|kj|mg|pt|dpi|px))?"
    r"(?![\w])",
    re.IGNORECASE,
)


class ExplanationResponse(BaseModel):
    why_it_matters: str
    fix: str


class _TemplateMapping(dict[str, Any]):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


def _template_value(value: Any) -> Any:
    if isinstance(value, dict):
        return _TemplateMapping(
            {key: _template_value(item) for key, item in value.items()}
        )
    if isinstance(value, list):
        return [_template_value(item) for item in value]
    return value


def _format_template(template: str, values: dict[str, Any]) -> str:
    try:
        return template.format_map(_template_value(values))
    except (AttributeError, TypeError, ValueError):
        return template


def _number_tokens(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set().union(*(_number_tokens(item) for item in value.values())) if value else set()
    if isinstance(value, (list, tuple, set)):
        return set().union(*(_number_tokens(item) for item in value)) if value else set()
    if isinstance(value, (int, float)):
        text = f"{value:g}" if isinstance(value, float) else str(value)
    elif isinstance(value, str):
        text = value
    else:
        return set()
    return {
        " ".join(match.group(0).casefold().split())
        for match in _NUMBER_PATTERN.finditer(text)
    }


def _polish_is_safe(response: ExplanationResponse, allowed: set[str]) -> bool:
    return all(
        _number_tokens(text).issubset(allowed)
        for text in (response.why_it_matters, response.fix)
    )


def explain_finding(
    rule: Rule,
    check_result: CheckResult,
    spec: ProductSpec,
    *,
    provider: LLMProvider | None = None,
    polish: bool = False,
) -> tuple[str, str]:
    values = {
        "spec": spec.model_dump(),
        "expected": check_result.expected,
        "observed": check_result.observed,
    }
    why = _format_template(rule.why_it_matters, values)
    fix = _format_template(rule.fix_template, values)
    if not polish or provider is None:
        return why, fix

    allowed_numbers = (
        _number_tokens(check_result.observed)
        | _number_tokens(check_result.expected)
        | _number_tokens(rule.source.quote)
    )
    prompt = (
        "Polish the explanation and required fix for clarity without adding facts. "
        "Do not introduce any numbers or units absent from the provided evidence.\n"
        f"Rule: {rule.title}\n"
        f"Rule quote: {rule.source.quote}\n"
        f"Observed: {check_result.observed}\n"
        f"Expected: {check_result.expected}\n"
        f"Why it matters: {why}\n"
        f"Fix: {fix}"
    )
    response = provider.generate_json(
        prompt,
        ExplanationResponse,
        cache_key=f"explain_{rule.id}",
    )
    if not _polish_is_safe(response, allowed_numbers):
        return why, fix
    return response.why_it_matters, response.fix
