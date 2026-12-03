from __future__ import annotations

import base64
import json
import os
from io import BytesIO
from pathlib import Path
from typing import Any

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    Groq,
    RateLimitError,
)
from PIL import Image, ImageOps

from packguard.config import load_environment
from packguard.llm.provider import (
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
)


class GroqAdapter:
    def __init__(
        self,
        api_key: str,
        *,
        text_model: str,
        vision_model: str,
        client: Any | None = None,
    ) -> None:
        if not api_key:
            raise ProviderError("Groq API key is empty")
        self.text_model = text_model
        self.vision_model = vision_model
        self.client = client or Groq(api_key=api_key, timeout=60, max_retries=0)

    @classmethod
    def from_env(cls) -> GroqAdapter:
        load_environment()
        provider_name = os.getenv("LLM_PROVIDER", "groq").strip().casefold()
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key and provider_name == "groq":
            api_key = os.getenv("LLM_API_KEY")
        if not api_key:
            try:
                import streamlit as st

                api_key = st.secrets.get("GROQ_API_KEY") or (
                    st.secrets.get("LLM_API_KEY") if provider_name == "groq" else None
                )
            except Exception:
                api_key = None
        if isinstance(api_key, str):
            api_key = api_key.strip().strip('"').strip("'")
        if not api_key:
            raise ProviderError(
                "Groq API key not found; set GROQ_API_KEY in the project .env file"
            )
        return cls(
            api_key,
            text_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
            vision_model=os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b"),
        )

    def text_call(
        self,
        prompt: str,
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        return self._call(prompt, schema, (), self.text_model)

    def vision_call(
        self,
        prompt: str,
        schema: dict[str, Any],
        image_paths: tuple[Path, ...],
    ) -> dict[str, Any]:
        if not image_paths:
            raise ProviderError("Groq vision requests require at least one image")
        if len(image_paths) > 3:
            raise ProviderError("Groq vision requests support at most three images")
        return self._call(prompt, schema, image_paths, self.vision_model)

    def _call(
        self,
        prompt: str,
        schema: dict[str, Any],
        image_paths: tuple[Path, ...],
        model: str,
    ) -> dict[str, Any]:
        schema_prompt = (
            "Return one JSON object that conforms to this JSON Schema. "
            "Do not include markdown or extra text.\n"
            f"JSON Schema:\n{json.dumps(schema, ensure_ascii=False)}\n\n"
            f"Task:\n{prompt}"
        )
        content: str | list[dict[str, Any]] = schema_prompt
        if image_paths:
            content = [{"type": "text", "text": schema_prompt}]
            content.extend(
                {
                    "type": "image_url",
                    "image_url": {"url": self._image_data_url(path)},
                }
                for path in image_paths
            )

        try:
            completion = self.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": content}],
                response_format={"type": "json_object"},
                temperature=0,
                max_completion_tokens=4096,
            )
        except APITimeoutError as exc:
            raise ProviderTimeoutError("Groq request timed out") from exc
        except RateLimitError as exc:
            raise ProviderRateLimitError("Groq rate limit reached") from exc
        except APIConnectionError as exc:
            raise ProviderTimeoutError("Could not connect to Groq") from exc
        except APIStatusError as exc:
            raise ProviderError(
                f"Groq request failed with HTTP {exc.status_code}"
            ) from exc

        if not completion.choices:
            raise ProviderResponseError("Groq returned no response choices")
        response_text = completion.choices[0].message.content
        if not response_text:
            raise ProviderResponseError("Groq returned an empty response")
        try:
            payload = json.loads(response_text)
        except json.JSONDecodeError as exc:
            raise ProviderResponseError("Groq returned invalid JSON") from exc
        if not isinstance(payload, dict):
            raise ProviderResponseError("Groq response must be a JSON object")
        return payload

    @staticmethod
    def _image_data_url(image_path: Path) -> str:
        try:
            with Image.open(image_path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.thumbnail((2048, 2048))
                encoded_image = BytesIO()
                image.save(encoded_image, format="JPEG", quality=82, optimize=True)
                if encoded_image.tell() > 14 * 1024 * 1024:
                    image.thumbnail((1536, 1536))
                    encoded_image = BytesIO()
                    image.save(
                        encoded_image,
                        format="JPEG",
                        quality=70,
                        optimize=True,
                    )
        except OSError as exc:
            raise ProviderError(
                f"Unable to prepare image for Groq: {image_path.name}"
            ) from exc
        if encoded_image.tell() > 14 * 1024 * 1024:
            raise ProviderError(
                f"Prepared image exceeds Groq's image size limit: {image_path.name}"
            )
        encoded = base64.b64encode(encoded_image.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"


def groq_is_configured() -> bool:
    load_environment()
    provider_name = os.getenv("LLM_PROVIDER", "groq").strip().casefold()
    return bool(
        os.getenv("GROQ_API_KEY")
        or (provider_name == "groq" and os.getenv("LLM_API_KEY"))
    )
