from __future__ import annotations

from pathlib import Path
from typing import Any

from packguard.llm.provider import LLMProvider, ProviderMode


def create_provider(
    mode: ProviderMode,
    *,
    cache_dir: Path | str,
    fixtures: dict[str, dict[str, Any]] | None = None,
) -> LLMProvider:
    if mode != "live":
        return LLMProvider(
            mode,
            cache_dir=cache_dir,
            fixtures=fixtures,
        )

    from packguard.llm.groq_adapter import GroqAdapter

    adapter = GroqAdapter.from_env()
    return LLMProvider(
        mode,
        cache_dir=cache_dir,
        fixtures=fixtures,
        live_call=adapter.text_call,
        vision_call=adapter.vision_call,
    )
