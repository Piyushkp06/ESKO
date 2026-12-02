from __future__ import annotations

from pathlib import Path

from PIL import Image

from packguard.models import BBox, PageInfo


def create_padded_crop(
    page: PageInfo,
    bbox: BBox,
    output_path: Path | str,
    *,
    padding_ratio: float = 0.12,
    minimum_padding_px: int = 12,
) -> Path:
    image_path = Path(page.image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Evidence page image not found: {image_path}")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    width, height = image.size
    left = round(bbox.x0 * width)
    top = round(bbox.y0 * height)
    right = round(bbox.x1 * width)
    bottom = round(bbox.y1 * height)
    if right <= left or bottom <= top:
        raise ValueError(f"Evidence bbox is empty: {bbox}")
    pad_x = max(minimum_padding_px, round((right - left) * padding_ratio))
    pad_y = max(minimum_padding_px, round((bottom - top) * padding_ratio))
    crop = image.crop(
        (
            max(0, left - pad_x),
            max(0, top - pad_y),
            min(width, right + pad_x),
            min(height, bottom + pad_y),
        )
    )
    crop.save(output, format="PNG", optimize=False)
    return output
