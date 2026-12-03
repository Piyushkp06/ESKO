from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import fitz
import pytest
from PIL import Image

from packguard.extract.ocr_engine import OCRBackend, TesseractBackend
from packguard.extract.text_blocks import extract_text_blocks, group_vector_spans
from packguard.ingest.image_loader import NO_PHYSICAL_SCALE, load_image
from packguard.ingest.panels import load_manual_panels
from packguard.ingest.pdf_loader import load_pdf
from packguard.models import BBox, OCRWord, TextBlock

ROOT = Path(__file__).resolve().parents[1]
PACK_01 = ROOT / "runs" / "p0" / "pack_01_clean.pdf"


class EmptyOCRBackend(OCRBackend):
    def recognize(self, image_path: Path) -> list[OCRWord]:
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        return []


class FixtureOCRBackend(OCRBackend):
    def recognize(self, image_path: Path) -> list[OCRWord]:
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        return [
            OCRWord(
                text="Front",
                bbox=BBox(page=1, x0=0.1, y0=0.2, x1=0.3, y1=0.35),
                confidence=0.9,
            ),
            OCRWord(
                text="panel",
                bbox=BBox(page=1, x0=0.32, y0=0.2, x1=0.52, y1=0.35),
                confidence=0.8,
            ),
        ]


def test_tesseract_backend_detects_standard_windows_install(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executable = tmp_path / "Tesseract-OCR" / "tesseract.exe"
    executable.parent.mkdir()
    executable.touch()
    monkeypatch.delenv("TESSERACT_CMD", raising=False)
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    monkeypatch.setattr("packguard.extract.ocr_engine.shutil.which", lambda _: None)

    backend = TesseractBackend()

    assert backend.command == str(executable)


def test_pack_01_vector_text_height_matches_generator_ground_truth(
    tmp_path: Path,
) -> None:
    artwork = load_pdf(PACK_01, tmp_path / "pages", dpi=300)
    net_quantity = next(block for block in artwork.text if "Net quantity:" in block.text)
    truth = json.loads(
        (ROOT / "tests" / "ground_truth" / "pack_01_clean.json").read_text(
            encoding="utf-8"
        )
    )
    expected_x_height_mm = truth["net_quantity_x_height_mm"]
    text = [block.text for block in artwork.text]

    assert net_quantity.text == "Net quantity: 500 ml"
    assert net_quantity.source == "vector"
    assert net_quantity.font_size_pt == truth["net_quantity_font_size_pt"]
    assert net_quantity.font_name == "Helvetica-Bold"
    assert net_quantity.bold is True
    assert net_quantity.x_height_mm is not None
    assert abs(net_quantity.x_height_mm - expected_x_height_mm) / expected_x_height_mm < 0.05
    assert "Ingredients" in text
    assert "water, oats" in text
    assert "Contains" in text
    assert "oats" in text
    assert "NUTRITION INFORMATION" in text
    assert "Energy Kcal: 46" in text
    assert not any(
        "FRONT PANEL" in block.text and "BACK PANEL" in block.text
        for block in artwork.text
    )
    assert not any(
        "Net quantity:" in block.text and "Per 100" in block.text
        for block in artwork.text
    )
    assert len(artwork.pages) == 1
    page = artwork.pages[0]
    assert page.dpi == 300
    assert page.mm_per_px == 25.4 / 300
    assert page.box_type == "media"
    assert Path(page.image_path).is_file()


def test_pdf_loader_prefers_trim_box_and_normalizes_text_to_it(
    tmp_path: Path,
) -> None:
    pdf_path = tmp_path / "boxed.pdf"
    document = fitz.open()
    page = document.new_page(width=200, height=100)
    page.insert_text((30, 45), "Box test")
    page.set_cropbox(fitz.Rect(10, 10, 190, 90))
    page.set_trimbox(fitz.Rect(20, 20, 180, 80))
    document.save(pdf_path)
    document.close()

    artwork = load_pdf(pdf_path, tmp_path / "rendered")
    text = next(block for block in artwork.text if block.text == "Box test")

    assert artwork.pages[0].box_type == "trim"
    assert text.bbox.x0 == 0.0625
    with Image.open(artwork.pages[0].image_path) as rendered:
        assert abs(rendered.width - 160 * 300 / 72) <= 1.5
        assert abs(rendered.height - 60 * 300 / 72) <= 1


def test_pdf_loader_falls_back_to_crop_box(tmp_path: Path) -> None:
    pdf_path = tmp_path / "cropped.pdf"
    document = fitz.open()
    page = document.new_page(width=200, height=100)
    page.set_cropbox(fitz.Rect(10, 10, 190, 90))
    document.save(pdf_path)
    document.close()

    artwork = load_pdf(pdf_path, tmp_path / "rendered")

    assert artwork.pages[0].box_type == "crop"
    assert artwork.pages[0].width_mm == 180 * 0.352778
    assert artwork.pages[0].height_mm == 80 * 0.352778


def test_ocr_only_path_reads_rasterized_pack_with_confidence(tmp_path: Path) -> None:
    if not (os.getenv("TESSERACT_CMD") or shutil.which("tesseract")):
        pytest.skip("Tesseract executable is required for the OCR integration test")
    with fitz.open(PACK_01) as document:
        page = document[0]
        raster_path = tmp_path / "pack_01.png"
        page.get_pixmap(matrix=fitz.Matrix(300 / 72, 300 / 72), alpha=False).save(
            str(raster_path)
        )
    page_info = load_image(raster_path, dpi=300)

    extracted = extract_text_blocks(page_info, engine="tesseract")
    text = " ".join(block.text for block in extracted.blocks)
    assert "500 ml" in text
    assert all(block.source == "ocr" for block in extracted.blocks)
    assert all(0 <= block.confidence <= 1 for block in extracted.blocks)
    assert all(block.confidence > 0 for block in extracted.blocks)


def test_unknown_raster_scale_returns_review_reason_without_crashing(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "unknown_scale.png"
    Image.new("RGB", (240, 160), "white").save(image_path)
    page = load_image(image_path)

    extracted = extract_text_blocks(page, backend=EmptyOCRBackend())

    assert page.width_mm is None
    assert page.mm_per_px is None
    assert NO_PHYSICAL_SCALE in page.reason_codes
    assert NO_PHYSICAL_SCALE in extracted.reason_codes


def test_ocr_words_are_grouped_and_keep_backend_confidence(tmp_path: Path) -> None:
    image_path = tmp_path / "sample.png"
    Image.new("RGB", (240, 160), "white").save(image_path)
    page = load_image(image_path, dpi=300)

    extracted = extract_text_blocks(page, backend=FixtureOCRBackend())

    assert len(extracted.blocks) == 1
    assert extracted.blocks[0].text == "Front panel"
    assert extracted.blocks[0].confidence == pytest.approx(0.85)
    assert extracted.blocks[0].source == "ocr"


def test_vector_spans_are_kept_and_grouped_as_line_blocks() -> None:
    spans = [
        TextBlock(
            id="T-1",
            text="Allergen",
            bbox=BBox(page=1, x0=0.1, y0=0.2, x1=0.3, y1=0.24),
            height_method="pixel_measure",
            confidence=1,
            source="vector",
        ),
        TextBlock(
            id="T-2",
            text="bold",
            bbox=BBox(page=1, x0=0.32, y0=0.2, x1=0.4, y1=0.24),
            bold=True,
            height_method="pixel_measure",
            confidence=1,
            source="vector",
        ),
    ]

    grouped = group_vector_spans(spans)

    assert len(grouped) == 3
    line = next(block for block in grouped if block.child_ids)
    assert line.text == "Allergen bold"
    assert line.child_ids == ["T-1", "T-2"]


def test_manual_panel_override_uses_normalized_boxes_and_known_scale(
    tmp_path: Path,
) -> None:
    artwork = load_pdf(PACK_01, tmp_path / "pages")
    panels_path = tmp_path / "panels.json"
    panels_path.write_text(
        json.dumps(
            {
                "panels": [
                    {
                        "name": "front_pdp",
                        "bbox": {"page": 1, "x0": 0.0, "y0": 0.0, "x1": 0.5, "y1": 1.0},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    panels = load_manual_panels(panels_path, artwork.pages)

    assert len(panels) == 1
    assert panels[0].name == "front_pdp"
    assert artwork.pages[0].width_mm is not None
    assert artwork.pages[0].height_mm is not None
    panel_width = panels[0].width_mm
    panel_height = panels[0].height_mm
    panel_area = panels[0].area_cm2
    assert panel_width is not None
    assert panel_height is not None
    assert panel_area is not None
    assert panel_width == artwork.pages[0].width_mm / 2
    assert panel_height == artwork.pages[0].height_mm
    assert panel_area == panel_width * panel_height / 100
