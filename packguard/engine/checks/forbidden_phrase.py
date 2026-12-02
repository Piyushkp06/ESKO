from __future__ import annotations

from typing import Any

from packguard.engine.checks._common import check_params, normalize_text
from packguard.engine.registry import CheckResult, register_check, result_for
from packguard.models import ArtworkModel, ProductSpec, Rule


@register_check("forbidden_phrase")
def forbidden_phrase(
    rule: Rule,
    artwork: ArtworkModel,
    spec: ProductSpec,
    *,
    provider: Any = None,
) -> CheckResult:
    del spec, provider
    params = check_params(rule.check)
    phrases = [str(phrase) for phrase in params.get("phrases", [])]
    exceptions = [str(item) for item in params.get("context_exceptions", [])]
    occurrences: list[dict[str, Any]] = []
    confidences: list[float] = []
    for block in artwork.text:
        normalized_block = normalize_text(block.text)
        if any(normalize_text(exception) in normalized_block for exception in exceptions):
            continue
        for phrase in phrases:
            normalized_phrase = normalize_text(phrase)
            if normalized_phrase and normalized_phrase in normalized_block:
                occurrences.append({"phrase": phrase, "text": block.text})
                confidences.append(block.confidence)
    passed = not occurrences
    return result_for(
        rule,
        "forbidden_phrase",
        "pass" if passed else "fail",
        observed={"occurrences": occurrences},
        expected={"forbidden_phrases": phrases, "context_exceptions": exceptions},
        reason_codes=[] if passed else ["FORBIDDEN_PHRASE_FOUND"],
        input_confidences=confidences,
    )
