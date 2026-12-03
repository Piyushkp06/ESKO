from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest
import fitz
from pydantic import BaseModel

from packguard.config import Settings
from packguard.llm.provider import (
    CacheMissError,
    LLMProvider,
    ProviderError,
    ProviderRateLimitError,
)
from packguard.models import BBox


class SampleResponse(BaseModel):
    answer: str
    confidence: float


def test_bbox_rejects_out_of_order_coordinates() -> None:
    with pytest.raises(ValueError):
        BBox(page=1, x0=0.8, y0=0.2, x1=0.4, y1=0.9)


def test_mock_provider_validates_fixture() -> None:
    provider = LLMProvider(
        "mock",
        fixtures={"sample": {"answer": "found", "confidence": 0.9}},
    )
    result = provider.generate_json("prompt", SampleResponse, cache_key="sample")
    assert result.answer == "found"
    assert result.confidence == 0.9


def test_cache_provider_replays_response(tmp_path: Path) -> None:
    (tmp_path / "panel_response.json").write_text(
        json.dumps({"answer": "present", "confidence": 0.95}),
        encoding="utf-8",
    )
    provider = LLMProvider("cache", cache_dir=tmp_path)
    assert provider.generate_json(
        "prompt", SampleResponse, cache_key="panel response"
    ).answer == "present"


def test_cache_provider_reports_missing_response(tmp_path: Path) -> None:
    with pytest.raises(CacheMissError, match="Cached LLM response not found"):
        LLMProvider("cache", cache_dir=tmp_path).generate_json(
            "prompt",
            SampleResponse,
            cache_key="missing",
        )


def test_live_provider_caches_response(tmp_path: Path) -> None:
    def live_call(prompt: str, _schema: dict[str, Any]) -> dict[str, Any]:
        assert "properties" in _schema
        return {"answer": prompt, "confidence": 1.0}

    provider = LLMProvider(
        "live",
        cache_dir=tmp_path,
        live_call=live_call,
    )
    assert provider.generate_json("result", SampleResponse, cache_key="live").answer == "result"
    assert (tmp_path / "live.json").is_file()


def test_live_provider_retries_rate_limit_and_invalid_response(
    tmp_path: Path,
) -> None:
    calls = 0

    def live_call(prompt: str, _schema: dict[str, Any]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ProviderRateLimitError("HTTP 429")
        if calls == 2:
            return {"answer": prompt, "confidence": "invalid"}
        return {"answer": prompt, "confidence": 1.0}

    provider = LLMProvider("live", cache_dir=tmp_path, live_call=live_call)

    result = provider.generate_json("retried", SampleResponse, cache_key="retry")

    assert calls == 3
    assert result.answer == "retried"
    assert (tmp_path / "retry.json").is_file()


def test_provider_surfaces_missing_configuration() -> None:
    with pytest.raises(ProviderError, match="injected live_call"):
        LLMProvider("live").generate_json("prompt", SampleResponse, cache_key="x")


def test_settings_load_environment_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODE", "mock")
    monkeypatch.setenv("RENDER_DPI", "240")
    settings = Settings.from_env()
    assert settings.llm_mode == "mock"
    assert settings.render_dpi == 240


def test_generator_creates_sixteen_pdfs_and_ground_truth(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    ground_truth_dir = tmp_path / "ground_truth"
    subprocess.run(
        [
            sys.executable,
            str(root / "tools" / "make_synthetic_artwork.py"),
            "--spec",
            str(root / "data" / "specs" / "demo.yaml"),
            "--output",
            str(tmp_path),
            "--ground-truth-dir",
            str(ground_truth_dir),
        ],
        check=True,
        cwd=root,
    )
    pdfs = sorted(tmp_path.glob("pack_*.pdf"))
    assert len(pdfs) == 16
    ground_truth_files = sorted(ground_truth_dir.glob("pack_*.json"))
    assert len(ground_truth_files) == 16

    clean_text = fitz.open(tmp_path / "pack_01_clean.pdf")[0].get_text()
    mismatch_text = fitz.open(tmp_path / "pack_02_unit_mismatch.pdf")[0].get_text()
    assert "Net quantity: 500 ml" in clean_text
    assert "Net quantity: 500 g" in mismatch_text
    assert "Licence No. 12345678901234" in clean_text
    assert "Licence No." not in fitz.open(tmp_path / "pack_03_missing_license.pdf")[0].get_text()
    small_text_page = fitz.open(tmp_path / "pack_04_small_text.pdf")[0]
    small_text_dict = cast(dict[str, Any], small_text_page.get_text("dict"))
    nutrition_spans = [
        span
        for block in small_text_dict["blocks"]
        for line in block.get("lines", [])
        for span in line["spans"]
        if "Energy Kcal" in span["text"]
    ]
    assert len(nutrition_spans) == 1
    expected_nutrition_height = json.loads(
        (ground_truth_dir / "pack_04_small_text.json").read_text(encoding="utf-8")
    )["nutrition_x_height_mm"]
    measured_nutrition_height = (
        fitz.Font("helv").glyph_bbox(ord("x")).height
        * nutrition_spans[0]["size"]
        * 0.352778
    )
    assert measured_nutrition_height == pytest.approx(expected_nutrition_height, abs=0.02)
    assert json.loads((ground_truth_dir / "pack_01_clean.json").read_text(encoding="utf-8"))[
        "expected"
    ]["R-IN-001"] == "pass"
    assert json.loads(
        (ground_truth_dir / "pack_02_unit_mismatch.json").read_text(encoding="utf-8")
    )["expected"]["R-IN-004"] == "fail"
    assert json.loads(
        (ground_truth_dir / "pack_10_near_threshold_text.json").read_text(encoding="utf-8")
    )["expected"]["R-IN-003"] == "needs_review"
    near_threshold_truth = json.loads(
        (ground_truth_dir / "pack_10_near_threshold_text.json").read_text(encoding="utf-8")
    )
    assert near_threshold_truth["net_quantity_x_height_mm"] == pytest.approx(1.52, abs=0.01)
    assert json.loads(
        (ground_truth_dir / "pack_13_low_resolution_scan.json").read_text(encoding="utf-8")
    )["raster_dpi"] == 96
    bait_text = fitz.open(tmp_path / "pack_05_sugar_free_claim.pdf")[0].get_text()
    assert "Sugar Free" in bait_text
    assert "2.1" in bait_text
    assert "Energy Kcal: 60" in fitz.open(
        tmp_path / "pack_07_energy_inconsistent.pdf"
    )[0].get_text()
    assert "Contains: Soya" in fitz.open(
        tmp_path / "pack_12_allergen_synonym.pdf"
    )[0].get_text()
    assert "Boosts daily energy!" in fitz.open(
        tmp_path / "pack_14_tagline_claim.pdf"
    )[0].get_text()
    quantity_mismatch = fitz.open(
        tmp_path / "pack_15_cross_panel_quantity.pdf"
    )[0].get_text()
    assert "Net quantity: 250 g" in quantity_mismatch
    assert "Net quantity: 225 g" in quantity_mismatch
    assert "illustrated" in json.loads(
        (ground_truth_dir / "pack_16_low_contrast_illustrated_ingredients.json")
        .read_text(encoding="utf-8")
    )["pack"]
    low_resolution_page = fitz.open(
        tmp_path / "pack_13_low_resolution_scan.pdf"
    )[0]
    assert not cast(str, low_resolution_page.get_text()).strip()
    image_info = low_resolution_page.get_image_info()[0]
    assert image_info["width"] == pytest.approx(
        low_resolution_page.rect.width * 96 / 72,
        abs=1,
    )
    assert image_info["height"] == pytest.approx(
        low_resolution_page.rect.height * 96 / 72,
        abs=1,
    )
