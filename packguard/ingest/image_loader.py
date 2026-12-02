from __future__ import annotations

from pathlib import Path

from PIL import Image

from packguard.models import PageInfo

NO_PHYSICAL_SCALE = "NO_PHYSICAL_SCALE"


def load_image(
    image_path: Path | str,
    *,
    width_mm: float | None = None,
    height_mm: float | None = None,
    dpi: float | None = None,
) -> PageInfo:
    """Load raster dimensions and preserve whether physical scale is known."""
    path = Path(image_path)
    with Image.open(path) as image:
        pixel_width, pixel_height = image.size
    if pixel_width <= 0 or pixel_height <= 0:
        raise ValueError(f"Image has invalid dimensions: {path}")
    if (width_mm is None) != (height_mm is None):
        raise ValueError("Provide both width_mm and height_mm, or neither")
    if width_mm is not None and height_mm is not None and dpi is not None:
        raise ValueError("Provide physical dimensions or dpi, not both")
    if width_mm is not None and (width_mm <= 0 or height_mm is None or height_mm <= 0):
        raise ValueError("Physical dimensions must be greater than zero")
    if dpi is not None and dpi <= 0:
        raise ValueError("dpi must be greater than zero")

    if width_mm is not None and height_mm is not None:
        mm_per_px_x = width_mm / pixel_width
        mm_per_px_y = height_mm / pixel_height
        known_dpi = None
        resolved_width_mm = width_mm
        resolved_height_mm = height_mm
    elif dpi is not None:
        mm_per_px_x = mm_per_px_y = 25.4 / dpi
        known_dpi = dpi
        resolved_width_mm = pixel_width * mm_per_px_x
        resolved_height_mm = pixel_height * mm_per_px_y
    else:
        mm_per_px_x = mm_per_px_y = None
        known_dpi = None
        resolved_width_mm = resolved_height_mm = None

    reason_codes = [] if mm_per_px_y is not None else [NO_PHYSICAL_SCALE]
    return PageInfo(
        image_path=str(path),
        dpi=known_dpi,
        width_mm=resolved_width_mm,
        height_mm=resolved_height_mm,
        mm_per_px=mm_per_px_y,
        mm_per_px_x=mm_per_px_x,
        mm_per_px_y=mm_per_px_y,
        box_type="raster",
        reason_codes=reason_codes,
    )
