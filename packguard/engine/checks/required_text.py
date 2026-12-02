from __future__ import annotations

from typing import Any

from packguard.engine.checks._common import check_params, fuzzy_match
from packguard.engine.registry import CheckResult, register_check, result_for
from packguard.models import ArtworkModel, ProductSpec, Rule


@register_check("required_text")
def required_text(
    rule: Rule,
    artwork: ArtworkModel,
    spec: ProductSpec,
    *,
    provider: Any = None,
) -> CheckResult:
    del spec, provider
    params = check_params(rule.check)
    pattern = str(params.get("pattern", ""))
    if not pattern:
        raise ValueError(f"{rule.id}: required_text requires pattern")
    panels = params.get("panels")
    panel_names = set(panels) if isinstance(panels, list) else None
    min_ratio = float(params.get("min_ratio", 1.0))
    matches = [
        block
        for block in artwork.text
        if (panel_names is None or block.panel in panel_names)
        and fuzzy_match(block.text, pattern, min_ratio)
    ]
    return result_for(
        rule,
        "required_text",
        "pass" if matches else "fail",
        observed={"matches": [block.text for block in matches]},
        expected={"pattern": pattern, "panels": sorted(panel_names) if panel_names else None},
        reason_codes=[] if matches else ["REQUIRED_TEXT_MISSING"],
        input_confidences=[block.confidence for block in matches],
    )
