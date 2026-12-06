from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import fitz
from PIL import Image

from packguard.extract.text_blocks import (
    group_vector_spans,
    measure_vector_glyph_heights,
)
from packguard.models import ArtworkModel, BBox, PageInfo, TextBlock

PDFBoxType = Literal["trim", "crop", "media"]


def _rect_values(rect: fitz.Rect) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = rect.x0, rect.y0, rect.x1, rect.y1
    if x0 is None or y0 is None or x1 is None or y1 is None:
        raise ValueError("PDF page box contains missing coordinates")
    return float(x0), float(y0), float(x1), float(y1)


def _selected_page_box(
    document: fitz.Document, page: fitz.Page
) -> tuple[fitz.Rect, PDFBoxType]:
    candidates: tuple[tuple[str, PDFBoxType, str], ...] = (
        ("TrimBox", "trim", "trimbox"),
        ("CropBox", "crop", "cropbox"),
        ("MediaBox", "media", "mediabox"),
    )
    for key, box_type, attribute in candidates:
        value_type, _ = document.xref_get_key(page.xref, key)
        box = fitz.Rect(getattr(page, attribute))
        is_explicit = value_type == "array"
        is_effective_crop = box_type == "crop" and box != page.mediabox
        if is_explicit or is_effective_crop:
            if (
                not box.is_empty
                and all(math.isfinite(value) for value in (box.x0, box.y0, box.x1, box.y1))
            ):
                return box, box_type
    raise ValueError("PDF page has no usable page box")


def _normalized_bbox(
    coordinates: tuple[float, float, float, float],
    page_number: int,
    box: fitz.Rect,
    rotation: fitz.Matrix,
) -> BBox:
    rect = fitz.Rect(coordinates) * rotation
    rotated_box = box * rotation
    box_width = rotated_box.width
    box_height = rotated_box.height
    if (
        rotated_box.is_empty
        or box_width is None
        or box_height is None
        or box_width <= 0
        or box_height <= 0
    ):
        raise ValueError("Selected PDF page box is empty")
    rect_x0, rect_y0, rect_x1, rect_y1 = _rect_values(rect)
    box_x0, box_y0, _, _ = _rect_values(rotated_box)
    return BBox(
        page=page_number,
        x0=min(1.0, max(0.0, (rect_x0 - box_x0) / box_width)),
        y0=min(1.0, max(0.0, (rect_y0 - box_y0) / box_height)),
        x1=min(1.0, max(0.0, (rect_x1 - box_x0) / box_width)),
        y1=min(1.0, max(0.0, (rect_y1 - box_y0) / box_height)),
    )


def _rgb_from_integer(color: int) -> tuple[int, int, int]:
    return ((color >> 16) & 255, (color >> 8) & 255, color & 255)


def _vector_text_blocks(
    page: fitz.Page,
    page_number: int,
    box: fitz.Rect,
    rotation: fitz.Matrix,
    page_image: Path,
    image_width: int,
    image_height: int,
    mm_per_px_y: float,
) -> list[TextBlock]:
    result: list[TextBlock] = []
    raw_page = page.get_text("rawdict")
    if not isinstance(raw_page, dict):
        raise TypeError("PyMuPDF did not return structured raw text")
    with Image.open(page_image) as source_image:
        rgb_image = source_image.convert("RGB")
        for block in raw_page["blocks"]:
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text = "".join(char["c"] for char in span.get("chars", []))
                    if not text.strip():
                        continue
                    bbox = _normalized_bbox(
                        tuple(span["bbox"]), page_number, box, rotation
                    )
                    char_boxes = [
                        (
                            char["c"],
                            _normalized_bbox(
                                tuple(char["bbox"]), page_number, box, rotation
                            ),
                        )
                        for char in span.get("chars", [])
                    ]
                    x_height_mm, cap_height_mm = measure_vector_glyph_heights(
                        rgb_image,
                        char_boxes,
                        image_width=image_width,
                        image_height=image_height,
                        mm_per_px_y=mm_per_px_y,
                    )
                    result.append(
                        TextBlock(
                            id=f"T-{page_number:04d}-{len(result) + 1:04d}",
                            text=text,
                            bbox=bbox,
                            font_size_pt=float(span["size"]),
                            font_name=str(span["font"]),
                            x_height_mm=x_height_mm,
                            cap_height_mm=cap_height_mm,
                            height_method="pixel_measure",
                            bold=bool(int(span.get("flags", 0)) & 16),
                            color_rgb=_rgb_from_integer(int(span.get("color", 0))),
                            confidence=1.0,
                            source="vector",
                        )
                    )
    return result


def load_pdf(
    pdf_path: Path | str,
    output_dir: Path | str,
    *,
    dpi: int = 300,
) -> ArtworkModel:
    """Render a PDF and extract its vector text using the effective print box."""
    if dpi <= 0:
        raise ValueError("dpi must be greater than zero")
    source_path = Path(pdf_path)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    pages: list[PageInfo] = []
    text_blocks: list[TextBlock] = []
    mm_per_px = 25.4 / dpi
    scale = dpi / 72

    try:
        document = fitz.open(source_path)
    except fitz.FileDataError as error:
        raise ValueError(f"Unable to read PDF file {source_path}: {error}") from error

    with document:
        if document.is_encrypted:
            raise ValueError(f"Encrypted PDF is not supported: {source_path}")
        if document.page_count == 0:
            raise ValueError(f"PDF contains no pages: {source_path}")
        for index in range(document.page_count):
            page = document.load_page(index)
            box, box_type = _selected_page_box(document, page)
            cropbox = page.cropbox
            box_x0, box_y0, box_x1, box_y1 = _rect_values(box)
            crop_x0, crop_y0, _, _ = _rect_values(cropbox)
            page_box = fitz.Rect(
                box_x0 - crop_x0,
                box_y0 - crop_y0,
                box_x1 - crop_x0,
                box_y1 - crop_y0,
            )
            image_path = output_path / f"page_{index + 1}.png"
            pixmap = page.get_pixmap(
                matrix=fitz.Matrix(scale, scale),
                clip=page_box,
                alpha=False,
                annots=False,
            )
            pixmap.save(str(image_path))
            rotated_box = page_box * page.rotation_matrix
            width_mm = rotated_box.width * 0.352778
            height_mm = rotated_box.height * 0.352778
            page_info = PageInfo(
                image_path=str(image_path),
                dpi=float(dpi),
                width_mm=width_mm,
                height_mm=height_mm,
                mm_per_px=mm_per_px,
                mm_per_px_x=mm_per_px,
                mm_per_px_y=mm_per_px,
                box_type=box_type,
                box_points=(box.x0, box.y0, box.x1, box.y1),
            )
            pages.append(page_info)
            text_blocks.extend(
                _vector_text_blocks(
                    page,
                    index + 1,
                    page_box,
                    page.rotation_matrix,
                    image_path,
                    pixmap.width,
                    pixmap.height,
                    mm_per_px,
                )
            )
    return ArtworkModel(pages=pages, text=group_vector_spans(text_blocks))
