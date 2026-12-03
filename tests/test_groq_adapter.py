from __future__ import annotations

import base64
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from packguard.llm.factory import create_provider
from packguard.llm.groq_adapter import GroqAdapter, groq_is_configured


class FakeGroqClient:
    def __init__(self, response: str = '{"ok": true}') -> None:
        self.response = response
        self.request: dict[str, Any] | None = None
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self.create_completion)
        )

    def create_completion(self, **request: Any) -> Any:
        self.request = request
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=self.response)
                )
            ]
        )


def test_text_call_uses_groq_json_mode() -> None:
    client = FakeGroqClient()
    adapter = GroqAdapter(
        "test-key",
        text_model="text-model",
        vision_model="vision-model",
        client=client,
    )

    assert adapter.text_call("Return status", {"type": "object"}) == {"ok": True}
    assert client.request is not None
    assert client.request["model"] == "text-model"
    assert client.request["response_format"] == {"type": "json_object"}
    assert "Return status" in client.request["messages"][0]["content"]


def test_vision_call_encodes_image_and_uses_vision_model(tmp_path: Path) -> None:
    image_path = tmp_path / "label.png"
    Image.new("RGB", (20, 10), "white").save(image_path)
    client = FakeGroqClient()
    adapter = GroqAdapter(
        "test-key",
        text_model="text-model",
        vision_model="vision-model",
        client=client,
    )

    assert adapter.vision_call(
        "Inspect label",
        {"type": "object"},
        (image_path,),
    ) == {"ok": True}
    assert client.request is not None
    assert client.request["model"] == "vision-model"
    content = client.request["messages"][0]["content"]
    image_url = content[1]["image_url"]["url"]
    assert image_url.startswith("data:image/jpeg;base64,")
    assert base64.b64decode(image_url.partition(",")[2])


def test_groq_configuration_detects_key_without_exposing_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "not-a-real-key")
    assert groq_is_configured()


def test_live_provider_factory_injects_groq_callbacks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    adapter = GroqAdapter(
        "test-key",
        text_model="text-model",
        vision_model="vision-model",
        client=FakeGroqClient(),
    )
    monkeypatch.setattr(
        GroqAdapter,
        "from_env",
        staticmethod(lambda: adapter),
    )

    provider = create_provider("live", cache_dir=tmp_path)

    assert provider.live_call == adapter.text_call
    assert provider.vision_call == adapter.vision_call
