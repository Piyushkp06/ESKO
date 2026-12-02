from __future__ import annotations

import hashlib
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from packguard.engine.checks._common import check_params
from packguard.engine.registry import CheckResult, register_check, result_for
from packguard.llm.prompts import LLM_JUDGMENT_PROMPT_TEMPLATE
from packguard.llm.provider import (
    LLMProvider,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
)
from packguard.models import ArtworkModel, ProductSpec, Rule


class JudgmentResponse(BaseModel):
    verdict: Literal["ok", "possible_issue"]
    text_ids: list[str] = Field(default_factory=list)
    reasoning: str
    confidence: float = Field(ge=0, le=1)

    @field_validator("reasoning")
    @classmethod
    def limit_reasoning_words(cls, value: str) -> str:
        if len(value.split()) > 40:
            raise ValueError("reasoning must be at most 40 words")
        return value


def judgment_prompt(rule: Rule, artwork: ArtworkModel, spec: ProductSpec) -> str:
    params = check_params(rule.check)
    text_blocks = [{"id": block.id, "text": block.text} for block in artwork.text]
    return LLM_JUDGMENT_PROMPT_TEMPLATE.format(
        criterion=str(params.get("criterion", rule.title)),
        allowed_claims=spec.allowed_claims,
        text_blocks=text_blocks,
    )


def judgment_cache_key(rule: Rule, prompt: str) -> str:
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
    return f"check_{rule.id}_{digest}"


@register_check("llm_judgment")
def llm_judgment(
    rule: Rule,
    artwork: ArtworkModel,
    spec: ProductSpec,
    *,
    provider: LLMProvider | None = None,
) -> CheckResult:
    params = check_params(rule.check)
    if provider is None:
        return result_for(
            rule,
            "llm_judgment",
            "needs_review",
            observed={"provider_available": False},
            expected={"criterion": params.get("criterion", rule.title)},
            reason_codes=["LLM_PROVIDER_UNAVAILABLE"],
        )
    prompt = judgment_prompt(rule, artwork, spec)
    cache_key = judgment_cache_key(rule, prompt)
    if (
        provider.mode == "mock"
        and cache_key not in provider.fixtures
        and f"check_{rule.id}" in provider.fixtures
    ):
        cache_key = f"check_{rule.id}"
    try:
        response = provider.generate_json(
            prompt,
            JudgmentResponse,
            cache_key=cache_key,
        )
    except ProviderError as error:
        if isinstance(error, ProviderTimeoutError):
            reason_code = "LLM_TIMEOUT"
        elif isinstance(error, ProviderRateLimitError):
            reason_code = "LLM_RATE_LIMIT"
        elif isinstance(error, ProviderResponseError):
            reason_code = "LLM_INVALID_RESPONSE"
        else:
            reason_code = "LLM_PROVIDER_ERROR"
        return result_for(
            rule,
            "llm_judgment",
            "needs_review",
            observed={"provider_error": str(error)},
            expected={"criterion": params.get("criterion", rule.title)},
            reason_codes=[reason_code],
        )
    selected_blocks = [
        block for block in artwork.text if block.id in response.text_ids
    ]
    verdict = "pass" if response.verdict == "ok" else "needs_review"
    return result_for(
        rule,
        "llm_judgment",
        verdict,
        observed={
            "verdict": response.verdict,
            "text_ids": response.text_ids,
            "reasoning": response.reasoning,
            "confidence": response.confidence,
        },
        expected={"criterion": params.get("criterion", rule.title)},
        reason_codes=[] if verdict == "pass" else ["SUBJECTIVE_RULE"],
        input_confidences=[block.confidence for block in selected_blocks],
    )
