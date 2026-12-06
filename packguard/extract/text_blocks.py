from __future__ import annotations

from collections.abc import Sequence
from difflib import SequenceMatcher
from pathlib import Path
from statistics import mean, median

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageStat

from packguard.extract.ocr_engine import (
    OCREngineError,
    OCREngineName,
    OCRBackend,
    recognize_words,
)
from packguard.models import (
    BBox,
    OCRWord,
    PageInfo,
    TextBlock,
    TextExtractionResult,
)

X_HEIGHT_LETTERS = set("acemnorsuvwxz")
CAP_HEIGHT_LETTERS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def _measure_character(
    image: Image.Image,
    bbox: BBox,
    *,
    image_width: int,
    image_height: int,
) -> int | None:
    left = max(0, int(bbox.x0 * image_width))
    top = max(0, int(bbox.y0 * image_height))
    right = min(image_width, int(np.ceil(bbox.x1 * image_width)))
    bottom = min(image_height, int(np.ceil(bbox.y1 * image_height)))
    if right <= left or bottom <= top:
        return None
    crop = image.crop((left, top, right, bottom)).convert("L")
    if crop.width < 2 or crop.height < 2:
        return None
    border = Image.new("L", crop.size, crop.getpixel((0, 0)))
    difference = ImageChops.difference(crop, border)
    threshold = max(30, int(ImageStat.Stat(difference).mean[0] * 1.4))
    mask = np.asarray(difference) > threshold
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    return int(rows[-1] - rows[0] + 1)


def measure_vector_glyph_heights(
    image_path: Path | str | Image.Image,
    char_boxes: Sequence[tuple[str, BBox]],
    *,
    image_width: int,
    image_height: int,
    mm_per_px_y: float,
) -> tuple[float | None, float | None]:
    x_heights: list[int] = []
    cap_heights: list[int] = []
    if isinstance(image_path, Image.Image):
        image = image_path if image_path.mode == "RGB" else image_path.convert("RGB")
    else:
        with Image.open(image_path) as source:
            image = source.convert("RGB")
    for character, bbox in char_boxes:
        height_px = _measure_character(
            image, bbox, image_width=image_width, image_height=image_height
        )
        if height_px is None:
            continue
        if character in X_HEIGHT_LETTERS:
            x_heights.append(height_px)
        if character in CAP_HEIGHT_LETTERS:
            cap_heights.append(height_px)
    x_height_mm = median(x_heights) * mm_per_px_y if x_heights else None
    cap_height_mm = median(cap_heights) * mm_per_px_y if cap_heights else None
    return x_height_mm, cap_height_mm


def _measure_raster_glyph_heights(
    image: Image.Image,
    bbox: BBox,
    text: str,
    page: PageInfo,
) -> tuple[float | None, float | None]:
    if page.mm_per_px_y is None:
        return None, None
    left = max(0, int(bbox.x0 * image.width))
    top = max(0, int(bbox.y0 * image.height))
    right = min(image.width, int(np.ceil(bbox.x1 * image.width)))
    bottom = min(image.height, int(np.ceil(bbox.y1 * image.height)))
    if right <= left or bottom <= top:
        return None, None
    crop = image.crop((left, top, right, bottom)).convert("L")
    pixels = np.asarray(crop)
    _, binary = cv2.threshold(
        pixels, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    heights = [
        int(stats[index, cv2.CC_STAT_HEIGHT])
        for index in range(1, count)
        if stats[index, cv2.CC_STAT_AREA] >= 2
    ]
    heights = [height for height in heights if height >= 2]
    if not heights:
        return None, None
    x_height_px = median(heights) if any(char.islower() for char in text) else None
    cap_height_px = max(heights) if any(char.isupper() for char in text) else None
    return (
        x_height_px * page.mm_per_px_y if x_height_px is not None else None,
        cap_height_px * page.mm_per_px_y if cap_height_px is not None else None,
    )


def _vertical_overlap(left: BBox, right: BBox) -> float:
    intersection = max(0.0, min(left.y1, right.y1) - max(left.y0, right.y0))
    smaller_height = min(left.y1 - left.y0, right.y1 - right.y0)
    return intersection / smaller_height if smaller_height > 0 else 0


def group_ocr_words(words: Sequence[OCRWord], page: PageInfo) -> list[TextBlock]:
    lines: list[list[OCRWord]] = []
    for word in sorted(words, key=lambda item: (item.bbox.y0, item.bbox.x0)):
        matching_line = next(
            (
                line
                for line in lines
                if _vertical_overlap(line[0].bbox, word.bbox) >= 0.45
            ),
            None,
        )
        if matching_line is None:
            lines.append([word])
        else:
            matching_line.append(word)

    result: list[TextBlock] = []
    with Image.open(page.image_path) as source:
        image = source.convert("RGB")
    for index, line in enumerate(lines, start=1):
        line.sort(key=lambda word: word.bbox.x0)
        bbox = BBox(
            page=line[0].bbox.page,
            x0=min(word.bbox.x0 for word in line),
            y0=min(word.bbox.y0 for word in line),
            x1=max(word.bbox.x1 for word in line),
            y1=max(word.bbox.y1 for word in line),
        )
        text = " ".join(word.text for word in line)
        x_height_mm, cap_height_mm = _measure_raster_glyph_heights(
            image, bbox, text, page
        )
        reason_codes = list(page.reason_codes)
        result.append(
            TextBlock(
                id=f"OCR-{bbox.page:04d}-{index:04d}",
                text=text,
                bbox=bbox,
                x_height_mm=x_height_mm,
                cap_height_mm=cap_height_mm,
                height_method="pixel_measure",
                confidence=mean(word.confidence for word in line),
                source="ocr",
                reason_codes=reason_codes,
            )
        )
    return result


def group_vector_spans(spans: Sequence[TextBlock]) -> list[TextBlock]:
    lines: list[list[TextBlock]] = []
    for span in sorted(
        spans, key=lambda item: (item.bbox.page, item.bbox.y0, item.bbox.x0)
    ):
        line = next(
            (
                candidate
                for candidate in lines
                if candidate[0].bbox.page == span.bbox.page
                and _vertical_overlap(candidate[0].bbox, span.bbox) >= 0.55
                and -0.002
                <= span.bbox.x0 - max(item.bbox.x1 for item in candidate)
                <= max(
                    0.004,
                    max(
                        candidate[0].bbox.y1 - candidate[0].bbox.y0,
                        span.bbox.y1 - span.bbox.y0,
                    )
                    * 1.5,
                )
            ),
            None,
        )
        if line is None:
            lines.append([span])
        else:
            line.append(span)

    grouped = list(spans)
    group_number = 0
    for line in lines:
        line.sort(key=lambda item: item.bbox.x0)
        if len(line) < 2:
            continue
        group_number += 1
        pieces: list[str] = []
        for index, span in enumerate(line):
            if index:
                previous = line[index - 1]
                gap = span.bbox.x0 - previous.bbox.x1
                line_height = max(
                    previous.bbox.y1 - previous.bbox.y0,
                    span.bbox.y1 - span.bbox.y0,
                )
                if gap > max(0.001, line_height * 0.12):
                    pieces.append(" ")
            pieces.append(span.text)
        x_heights = [span.x_height_mm for span in line if span.x_height_mm is not None]
        cap_heights = [span.cap_height_mm for span in line if span.cap_height_mm is not None]
        unique_sizes = {span.font_size_pt for span in line}
        unique_fonts = {span.font_name for span in line}
        unique_bold = {span.bold for span in line}
        unique_colors = {span.color_rgb for span in line}
        grouped.append(
            TextBlock(
                id=f"G-{line[0].bbox.page:04d}-{group_number:04d}",
                text="".join(pieces),
                bbox=BBox(
                    page=line[0].bbox.page,
                    x0=min(span.bbox.x0 for span in line),
                    y0=min(span.bbox.y0 for span in line),
                    x1=max(span.bbox.x1 for span in line),
                    y1=max(span.bbox.y1 for span in line),
                ),
                font_size_pt=next(iter(unique_sizes)) if len(unique_sizes) == 1 else None,
                font_name=next(iter(unique_fonts)) if len(unique_fonts) == 1 else "mixed",
                x_height_mm=median(x_heights) if x_heights else None,
                cap_height_mm=median(cap_heights) if cap_heights else None,
                height_method="pixel_measure",
                bold=next(iter(unique_bold)) if len(unique_bold) == 1 else None,
                color_rgb=next(iter(unique_colors)) if len(unique_colors) == 1 else None,
                confidence=min(span.confidence for span in line),
                source="vector",
                child_ids=[span.id for span in line],
            )
        )
    return sorted(
        grouped,
        key=lambda block: (
            block.bbox.page,
            block.bbox.y0,
            block.bbox.x0,
            bool(block.child_ids),
        ),
    )


def merge_text_blocks(
    vector_blocks: Sequence[TextBlock], ocr_blocks: Sequence[TextBlock]
) -> list[TextBlock]:
    merged = list(vector_blocks)
    for ocr_block in ocr_blocks:
        normalized_ocr = " ".join(ocr_block.text.casefold().split())
        duplicate = False
        for vector_block in vector_blocks:
            if vector_block.bbox.page != ocr_block.bbox.page:
                continue
            if _vertical_overlap(vector_block.bbox, ocr_block.bbox) < 0.35:
                continue
            normalized_vector = " ".join(vector_block.text.casefold().split())
            similarity = SequenceMatcher(
                a=normalized_vector, b=normalized_ocr
            ).ratio()
            if similarity >= 0.72 or normalized_ocr in normalized_vector:
                duplicate = True
                break
        if not duplicate:
            merged.append(ocr_block)
    return sorted(merged, key=lambda block: (block.bbox.page, block.bbox.y0, block.bbox.x0))


def extract_text_blocks(
    page: PageInfo,
    *,
    vector_blocks: Sequence[TextBlock] = (),
    engine: OCREngineName = "auto",
    backend: OCRBackend | None = None,
) -> TextExtractionResult:
    try:
        words = recognize_words(page.image_path, engine=engine, backend=backend)
    except OCREngineError:
        return TextExtractionResult(
            blocks=merge_text_blocks(vector_blocks, ()),
            reason_codes=list(dict.fromkeys([*page.reason_codes, "OCR_UNAVAILABLE"])),
        )
    ocr_blocks = group_ocr_words(words, page)
    return TextExtractionResult(
        blocks=merge_text_blocks(vector_blocks, ocr_blocks),
        reason_codes=list(page.reason_codes),
    )
