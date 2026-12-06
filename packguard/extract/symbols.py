from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field

from packguard.extract.barcode import BarcodeDecodeError, decode_barcode
from packguard.llm.prompts import PANEL_ELEMENT_EXTRACTION_PROMPT
from packguard.llm.provider import (
    CacheMissError,
    LLMProvider,
    ProviderRateLimitError,
    ProviderTimeoutError,
)
from packguard.models import ArtworkModel, BBox, BarcodeResult, PageInfo, VisualElement


class VLMElement(BaseModel):
    kind: str
    bbox_norm: tuple[float, float, float, float]
    panel: str | None = None
    description: str | None = None
    confidence: float = Field(default=0.7, ge=0, le=1)


class VLMPageResponse(BaseModel):
    panels: list[dict[str, Any]] = Field(default_factory=list)
    elements: list[VLMElement] = Field(default_factory=list)
    tables: list[dict[str, Any]] = Field(default_factory=list)
    claims: list[dict[str, Any]] = Field(default_factory=list)
    groups: list[dict[str, Any]] = Field(default_factory=list)


_TEMPLATE_SIZES = (0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0)
_TEMPLATE_THRESHOLD = 0.65
_TEMPLATE_FILES = {
    "veg_mark": "veg_mark.png",
    "nonveg_mark": "nonveg_mark.png",
    "fssai_logo": "fssai_logo.png",
}


def ensure_reference_symbols(directory: Path | str) -> list[Path]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=18)
    output: list[Path] = []
    for kind, filename in _TEMPLATE_FILES.items():
        path = directory / filename
        if path.is_file():
            output.append(path)
            continue
        image = Image.new("RGB", (64, 64), "white")
        draw = ImageDraw.Draw(image)
        if kind == "veg_mark":
            draw.rectangle((4, 4, 59, 59), outline=(0, 132, 61), width=3)
            draw.ellipse((18, 18, 45, 45), outline=(0, 132, 61), width=3)
        elif kind == "nonveg_mark":
            draw.rectangle((4, 4, 59, 59), outline=(146, 74, 34), width=3)
            draw.ellipse((18, 18, 45, 45), outline=(146, 74, 34), width=3)
        else:
            draw.rectangle((0, 0, 63, 63), fill=(14, 124, 134))
            draw.text((32, 32), "FSSAI", font=font, fill="white", anchor="mm")
        image.save(path)
        output.append(path)
    return output


def _norm_bbox(
    coordinates: tuple[float, float, float, float],
    page_number: int,
) -> BBox:
    x0, y0, x1, y1 = coordinates
    return BBox(
        page=page_number,
        x0=min(1.0, max(0.0, x0)),
        y0=min(1.0, max(0.0, y0)),
        x1=min(1.0, max(0.0, x1)),
        y1=min(1.0, max(0.0, y1)),
    )


def _iou(first: BBox, second: BBox) -> float:
    intersection_width = max(0.0, min(first.x1, second.x1) - max(first.x0, second.x0))
    intersection_height = max(0.0, min(first.y1, second.y1) - max(first.y0, second.y0))
    intersection = intersection_width * intersection_height
    union = (
        (first.x1 - first.x0) * (first.y1 - first.y0)
        + (second.x1 - second.x0) * (second.y1 - second.y0)
        - intersection
    )
    return intersection / union if union > 0 else 0.0


def _template_candidates(
    image: np.ndarray,
    reference_dir: Path,
    page_number: int,
) -> list[tuple[str, BBox, float]]:
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    candidates: list[tuple[str, BBox, float]] = []
    for kind, filename in _TEMPLATE_FILES.items():
        template_path = reference_dir / filename
        if not template_path.is_file():
            continue
        template = cv2.imread(str(template_path), cv2.IMREAD_GRAYSCALE)
        if template is None:
            raise ValueError(f"Unable to read reference symbol image: {template_path}")
        for scale in _TEMPLATE_SIZES:
            scaled_width = round(template.shape[1] * scale)
            scaled_height = round(template.shape[0] * scale)
            if scaled_width > width or scaled_height > height:
                continue
            scaled = cv2.resize(
                template, (scaled_width, scaled_height), interpolation=cv2.INTER_AREA
            )
            response = cv2.matchTemplate(gray, scaled, cv2.TM_CCOEFF_NORMED)
            _, score, _, location = cv2.minMaxLoc(response)
            if score < _TEMPLATE_THRESHOLD:
                continue
            candidate = BBox(
                page=page_number,
                x0=location[0] / width,
                y0=location[1] / height,
                x1=(location[0] + scaled_width) / width,
                y1=(location[1] + scaled_height) / height,
            )
            if kind in {"veg_mark", "nonveg_mark"} and not _color_evidence(
                image, candidate, kind
            )[0]:
                continue
            if not any(
                kind == existing_kind and _iou(candidate, existing_bbox) > 0.5
                for existing_kind, existing_bbox, _ in candidates
            ):
                candidates.append((kind, candidate, float(score)))
    return candidates


def _color_evidence(
    image: np.ndarray,
    bbox: BBox,
    kind: str,
) -> tuple[bool, tuple[int, int, int] | None]:
    height, width = image.shape[:2]
    x0 = max(0, min(width - 1, round(bbox.x0 * width)))
    x1 = max(x0 + 1, min(width, round(bbox.x1 * width)))
    y0 = max(0, min(height - 1, round(bbox.y0 * height)))
    y1 = max(y0 + 1, min(height, round(bbox.y1 * height)))
    crop = image[y0:y1, x0:x1]
    if crop.size == 0:
        return False, None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    chromatic = (saturation > 55) & (value > 35)
    if kind == "veg_mark":
        matching = chromatic & (hue >= 35) & (hue <= 90)
    elif kind == "nonveg_mark":
        matching = chromatic & (hue <= 25) & (value < 240)
    elif kind == "fssai_logo":
        matching = chromatic & (hue >= 75) & (hue <= 105)
    else:
        return False, None
    chromatic_count = int(np.count_nonzero(chromatic))
    match_count = int(np.count_nonzero(matching))
    if chromatic_count < 3 or match_count / chromatic_count < 0.55:
        return False, None
    pixels_rgb = crop[:, :, ::-1][matching]
    mean_rgb = np.mean(pixels_rgb, axis=0).round().astype(int)
    return True, (
        int(mean_rgb[0]),
        int(mean_rgb[1]),
        int(mean_rgb[2]),
    )


def _element_size(bbox: BBox, page: PageInfo) -> tuple[float, float]:
    width_mm = page.width_mm * (bbox.x1 - bbox.x0) if page.width_mm is not None else 0
    height_mm = page.height_mm * (bbox.y1 - bbox.y0) if page.height_mm is not None else 0
    return width_mm, height_mm


def _candidate_confidence(methods: list[str], vlm_confidence: float, match_score: float) -> float:
    if len(set(methods)) >= 2:
        return round(min(0.99, max(0.9, (vlm_confidence + match_score) / 2)), 3)
    if "vlm" in methods:
        return round(min(0.7, vlm_confidence), 3)
    return round(min(0.7, match_score), 3)


def detect_symbols(
    artwork: ArtworkModel,
    provider: LLMProvider,
    *,
    cache_prefix: str = "artwork",
    reference_dir: Path | str = Path("assets/reference_symbols"),
) -> ArtworkModel:
    reference_dir = Path(reference_dir)
    ensure_reference_symbols(reference_dir)
    detected: list[VisualElement] = []
    barcodes: list[BarcodeResult] = []
    pages = list(artwork.pages)

    for page_index, page in enumerate(artwork.pages, start=1):
        image = cv2.imread(page.image_path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Unable to read rendered page: {page.image_path}")
        try:
            response = provider.generate_json(
                PANEL_ELEMENT_EXTRACTION_PROMPT,
                VLMPageResponse,
                cache_key=f"{cache_prefix}_symbols_page_{page_index}",
                image_paths=[page.image_path],
            )
        except (CacheMissError, ProviderRateLimitError, ProviderTimeoutError):
            response = VLMPageResponse()
            pages[page_index - 1] = page.model_copy(
                update={
                    "reason_codes": list(
                        dict.fromkeys(
                            [*page.reason_codes, "VISUAL_EXTRACTION_UNAVAILABLE"]
                        )
                    )
                }
            )
        candidates: list[dict[str, Any]] = []
        for element in response.elements:
            candidates.append(
                {
                    "kind": element.kind,
                    "bbox": _norm_bbox(element.bbox_norm, page_index),
                    "panel": element.panel,
                    "methods": ["vlm"],
                    "vlm_confidence": element.confidence,
                    "match_score": element.confidence,
                }
            )

        for kind, template_bbox, score in _template_candidates(
            image, reference_dir, page_index
        ):
            matched = next(
                (
                    candidate
                    for candidate in candidates
                    if candidate["kind"] == kind
                    and _iou(candidate["bbox"], template_bbox) >= 0.2
                ),
                None,
            )
            if matched is None:
                candidates.append(
                    {
                        "kind": kind,
                        "bbox": template_bbox,
                        "panel": None,
                        "methods": ["template"],
                        "vlm_confidence": 0.0,
                        "match_score": score,
                    }
                )
            else:
                matched["methods"].append("template")
                matched["match_score"] = max(matched["match_score"], score)

        for candidate in candidates:
            kind = candidate["kind"]
            bbox = candidate["bbox"]
            dominant_rgb = None
            color_match, sampled_rgb = _color_evidence(image, bbox, kind)
            if color_match:
                candidate["methods"].append("color")
                dominant_rgb = sampled_rgb

            if kind == "barcode":
                try:
                    barcode = decode_barcode(page.image_path, bbox, page)
                except BarcodeDecodeError:
                    pass
                else:
                    barcodes.append(barcode)
                    candidate["methods"].append("barcode_decode")

            methods = list(dict.fromkeys(candidate["methods"]))
            confidence = _candidate_confidence(
                methods,
                candidate["vlm_confidence"],
                candidate["match_score"],
            )
            width_mm, height_mm = _element_size(bbox, page)
            detected.append(
                VisualElement(
                    id=f"E-{page_index:04d}-{len(detected) + 1:04d}",
                    kind=kind,
                    bbox=bbox,
                    panel=candidate["panel"],
                    width_mm=width_mm,
                    height_mm=height_mm,
                    dominant_rgb=dominant_rgb,
                    detect_confidence=confidence,
                    detect_methods=methods,
                )
            )

    return artwork.model_copy(
        update={"pages": pages, "elements": detected, "barcodes": barcodes}
    )
