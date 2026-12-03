from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import BaseModel
from pydantic import ValidationError

ResponseModel = TypeVar("ResponseModel", bound=BaseModel)
ProviderMode = Literal["live", "cache", "mock"]
LiveCall = Callable[[str, dict[str, Any]], dict[str, Any]]
VisionLiveCall = Callable[
    [str, dict[str, Any], tuple[Path, ...]], dict[str, Any]
]


class ProviderError(RuntimeError):
    """Raised when a provider cannot produce a valid structured response."""


class ProviderTimeoutError(ProviderError):
    """Raised when an injected LLM provider times out."""


class ProviderRateLimitError(ProviderError):
    """Raised when an injected LLM provider reports a rate limit."""


class ProviderResponseError(ProviderError):
    """Raised when a provider response is not valid JSON for its schema."""


class CacheMissError(ProviderError):
    """Raised when cache mode has no response for a requested key."""


class LLMProvider:
    _LIVE_ATTEMPTS = 3

    def __init__(
        self,
        mode: ProviderMode,
        *,
        cache_dir: Path | str = Path("runs/llm_cache"),
        fixtures: Mapping[str, dict[str, Any]] | None = None,
        live_call: LiveCall | None = None,
        vision_call: VisionLiveCall | None = None,
    ) -> None:
        self.mode = mode
        self.cache_dir = Path(cache_dir)
        self.fixtures = dict(fixtures or {})
        self.live_call = live_call
        self.vision_call = vision_call

    def generate_json(
        self,
        prompt: str,
        response_model: type[ResponseModel],
        *,
        cache_key: str,
        image_paths: Sequence[Path | str] = (),
    ) -> ResponseModel:
        if self.mode == "mock":
            if cache_key not in self.fixtures:
                raise ProviderError(f"No mock fixture for cache key {cache_key!r}")
            payload = self.fixtures[cache_key]
        elif self.mode == "cache":
            cache_path = self.cache_dir / f"{self._safe_key(cache_key)}.json"
            if not cache_path.is_file():
                raise CacheMissError(
                    f"Cached LLM response not found: {cache_path}"
                )
            try:
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ProviderResponseError(
                    f"Invalid cached JSON for {cache_key!r}: {exc}"
                ) from exc
        else:
            return self._generate_live_json(
                prompt,
                response_model,
                cache_key=cache_key,
                image_paths=image_paths,
            )
        try:
            return response_model.model_validate(payload)
        except ValidationError as exc:
            raise ProviderResponseError(
                f"Invalid {self.mode} response for {cache_key!r}: {exc}"
            ) from exc

    def _generate_live_json(
        self,
        prompt: str,
        response_model: type[ResponseModel],
        *,
        cache_key: str,
        image_paths: Sequence[Path | str],
    ) -> ResponseModel:
        last_error: ProviderError | None = None
        schema = response_model.model_json_schema()
        for attempt in range(1, self._LIVE_ATTEMPTS + 1):
            try:
                if image_paths:
                    if self.vision_call is None:
                        raise ProviderError(
                            "Live vision requests require an injected vision_call"
                        )
                    payload = self.vision_call(
                        prompt,
                        schema,
                        tuple(Path(image_path) for image_path in image_paths),
                    )
                else:
                    if self.live_call is None:
                        raise ProviderError("Live mode requires an injected live_call")
                    payload = self.live_call(prompt, schema)
                response = response_model.model_validate(payload)
            except ProviderTimeoutError as exc:
                last_error = exc
            except ProviderRateLimitError as exc:
                last_error = exc
            except ProviderResponseError as exc:
                last_error = exc
            except TimeoutError as exc:
                last_error = ProviderTimeoutError(
                    f"LLM request timed out for cache key {cache_key!r}"
                )
                last_error.__cause__ = exc
            except ValidationError as exc:
                last_error = ProviderResponseError(
                    f"Invalid live response for {cache_key!r}: {exc}"
                )
                last_error.__cause__ = exc
            else:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                cache_path = self.cache_dir / f"{self._safe_key(cache_key)}.json"
                cache_path.write_text(
                    json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                return response

            if attempt < self._LIVE_ATTEMPTS:
                continue

        if isinstance(last_error, ProviderTimeoutError):
            raise ProviderTimeoutError(
                f"LLM request timed out after {self._LIVE_ATTEMPTS} attempts "
                f"for cache key {cache_key!r}"
            ) from last_error
        if isinstance(last_error, ProviderRateLimitError):
            raise ProviderRateLimitError(
                f"LLM rate limit persisted after {self._LIVE_ATTEMPTS} attempts "
                f"for cache key {cache_key!r}: {last_error}"
            ) from last_error
        if last_error is not None:
            raise ProviderResponseError(
                f"Invalid live response after {self._LIVE_ATTEMPTS} attempts "
                f"for cache key {cache_key!r}: {last_error}"
            ) from last_error
        raise ProviderError(f"LLM request failed for cache key {cache_key!r}")

    @staticmethod
    def _safe_key(key: str) -> str:
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", key).strip("._")
        if not safe:
            raise ValueError("cache_key must contain at least one safe character")
        return safe
