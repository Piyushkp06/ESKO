from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from packguard.extract.absence import verify_absence
from packguard.extract.barcode import validate_gs1_mod10
from packguard.extract.fields import extract_fields, parse_quantity
from packguard.extract.ocr_engine import OCRBackend
from packguard.extract.symbols import VLMPageResponse, detect_symbols
from packguard.ingest.pdf_loader import load_pdf
from packguard.llm.provider import LLMProvider
from packguard.models import BBox, OCRWord

ROOT = Path(__file__).resolve().parents[1]
PACK_01 = ROOT / "runs" / "p0" / "pack_01_clean.pdf"
PACK_02 = ROOT / "runs" / "p0" / "pack_02_unit_mismatch.pdf"
PACK_03 = ROOT / "runs" / "p0" / "pack_03_missing_license.pdf"
FIXTURES = ROOT / "tests" / "fixtures" / "llm_cache"


class FixtureOCRBackend(OCRBackend):
    def __init__(self, text: str) -> None:
        self.text = text
        self.image_dimensions: tuple[int, int] | None = None

    def recognize(self, image_path: Path) -> list[OCRWord]:
        with Image.open(image_path) as image:
            self.image_dimensions = image.size
        if not self.text:
            return []
        return [
            OCRWord(
                text=self.text,
                bbox=BBox(page=1, x0=0.1, y0=0.1, x1=0.9, y1=0.2),
                confidence=0.94,
            )
        ]


def _provider() -> LLMProvider:
    return LLMProvider("cache", cache_dir=FIXTURES)


def _artwork(pdf_path: Path, tmp_path: Path, key: str):
    return load_pdf(pdf_path, tmp_path / key, dpi=300)


def test_pack_01_symbols_barcode_and_fields(tmp_path: Path) -> None:
    artwork = _artwork(PACK_01, tmp_path, "pack_01")
    extracted = detect_symbols(
        artwork,
        _provider(),
        cache_prefix="pack_01",
        reference_dir=ROOT / "assets" / "reference_symbols",
    )
    extracted = extract_fields(extracted)

    symbols = {element.kind: element for element in extracted.elements}
    assert "nonveg_mark" not in symbols
    for kind in ("veg_mark", "fssai_logo", "barcode"):
        assert kind in symbols
        assert symbols[kind].detect_confidence >= 0.9
        assert len(symbols[kind].detect_methods) >= 2
    assert any("template" in element.detect_methods for element in extracted.elements)

    assert len(extracted.barcodes) == 1
    assert extracted.barcodes[0].gtin == "8901234567890"
    assert extracted.barcodes[0].check_digit_valid
    assert extracted.barcodes[0].width_mm > 15
    assert extracted.fields.net_quantity is not None
    assert extracted.fields.net_quantity.value == 500
    assert extracted.fields.net_quantity.unit == "ml"
    assert extracted.fields.ingredients == ["water", "oats"]
    assert extracted.fields.allergen_statements[0].kind == "contains"
    assert extracted.fields.allergen_statements[0].allergens == ["oats"]
    assert extracted.fields.nutrition_per_100["energy"] == 46.0
    assert all(
        isinstance(row.per_100, float) for row in extracted.fields.nutrition_rows
    )
    assert extracted.fields.license_no == "12345678901234"
    assert extracted.fields.license_position == "below"


def test_missing_symbol_cache_uses_local_fallback(tmp_path: Path) -> None:
    artwork = _artwork(PACK_01, tmp_path, "uncached_pack")
    extracted = detect_symbols(
        artwork,
        LLMProvider("cache", cache_dir=tmp_path / "empty_cache"),
        cache_prefix="uncached_pack",
        reference_dir=ROOT / "assets" / "reference_symbols",
    )

    assert "VISUAL_EXTRACTION_UNAVAILABLE" in extracted.pages[0].reason_codes


def test_transposed_digit_barcode_fails_mod10(tmp_path: Path) -> None:
    artwork = _artwork(PACK_02, tmp_path, "pack_02")
    extracted = detect_symbols(
        artwork,
        _provider(),
        cache_prefix="pack_02",
        reference_dir=ROOT / "assets" / "reference_symbols",
    )

    assert len(extracted.barcodes) == 1
    assert extracted.barcodes[0].gtin == "8901235467890"
    assert not extracted.barcodes[0].check_digit_valid
    assert validate_gs1_mod10("8901234567890")
    assert not validate_gs1_mod10("8901235467890")


def test_quantity_parsing_normalizes_units_and_spacing() -> None:
    grams = parse_quantity("Net Wt: 500g")
    millilitres = parse_quantity("Net quantity: 500 ml")
    assert grams is not None and grams.value == 500 and grams.unit == "g"
    assert millilitres is not None and millilitres.value == 500
    assert millilitres.unit == "ml"
    assert parse_quantity("2 fl oz") == parse_quantity("2floz")


@pytest.mark.parametrize(
    ("pdf_path", "cache_key", "ocr_text", "expected_status", "expected_ocr"),
    [
        (PACK_01, "pack_01_absence_licence", "12345678901234", "present", True),
        (PACK_03, "pack_03_absence_licence", "", "absent_verified", False),
    ],
)
def test_absence_uses_vlm_and_2x_ocr_rescan(
    tmp_path: Path,
    pdf_path: Path,
    cache_key: str,
    ocr_text: str,
    expected_status: str,
    expected_ocr: bool,
) -> None:
    artwork = _artwork(pdf_path, tmp_path, cache_key)
    if pdf_path == PACK_03:
        assert not any("Licence No." in block.text for block in artwork.text)
    page = artwork.pages[0]
    with Image.open(page.image_path) as source:
        expected_dimensions = (source.width * 2, source.height * 2)
    backend = FixtureOCRBackend(ocr_text)
    result = verify_absence(
        page,
        "the 14-digit FSSAI licence number",
        "12345678901234",
        _provider(),
        cache_key=cache_key,
        backend=backend,
    )

    assert result.status == expected_status
    assert result.ocr_found is expected_ocr
    assert result.vlm_found is (expected_status == "present")
    assert backend.image_dimensions == expected_dimensions


def test_p2_fixture_cache_has_responses_for_all_four_packs() -> None:
    for pack_number in range(1, 5):
        symbol_fixture = FIXTURES / f"pack_{pack_number:02d}_symbols_page_1.json"
        absence_fixture = FIXTURES / f"pack_{pack_number:02d}_absence_licence.json"
        assert json.loads(symbol_fixture.read_text(encoding="utf-8"))["elements"]
        assert "present" in json.loads(absence_fixture.read_text(encoding="utf-8"))


def test_vision_provider_receives_image_paths(tmp_path: Path) -> None:
    image_path = tmp_path / "page.png"
    Image.new("RGB", (20, 20), "white").save(image_path)
    observed: list[Path] = []

    def vision_call(prompt, schema, images):
        assert prompt == "inspect"
        assert "properties" in schema
        observed.extend(images)
        return {"panels": [], "elements": [], "tables": [], "claims": [], "groups": []}

    provider = LLMProvider("live", cache_dir=tmp_path / "cache", vision_call=vision_call)
    result = provider.generate_json(
        "inspect",
        VLMPageResponse,
        cache_key="vision",
        image_paths=[image_path],
    )
    assert result.elements == []
    assert observed == [image_path]
    assert (tmp_path / "cache" / "vision.json").is_file()


def test_absence_disagreement_remains_unverified(tmp_path: Path) -> None:
    artwork = _artwork(PACK_03, tmp_path, "pack_03_disagreement")
    result = verify_absence(
        artwork.pages[0],
        "the 14-digit FSSAI licence number",
        "12345678901234",
        _provider(),
        cache_key="pack_03_absence_licence",
        backend=FixtureOCRBackend("12345678901234"),
    )
    assert result.status == "unverified"
    assert "OCR_VLM_DISAGREE" in result.reason_codes
