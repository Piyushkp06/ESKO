from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from packguard.models import BBox, PageInfo, Panel


def _read_bbox(raw_bbox: Any, page_number: int) -> BBox:
    if isinstance(raw_bbox, dict):
        values = (
            raw_bbox["x0"],
            raw_bbox["y0"],
            raw_bbox["x1"],
            raw_bbox["y1"],
        )
        page_number = int(raw_bbox.get("page", page_number))
    elif isinstance(raw_bbox, list) and len(raw_bbox) == 4:
        values = tuple(raw_bbox)
    else:
        raise ValueError("Panel bbox must be a mapping or [x0, y0, x1, y1]")
    return BBox(
        page=page_number,
        x0=float(values[0]),
        y0=float(values[1]),
        x1=float(values[2]),
        y1=float(values[3]),
    )


def load_manual_panels(
    panels_path: Path | str,
    pages: list[PageInfo],
) -> list[Panel]:
    """Load normalized panel boxes from the user-supplied panels.json override."""
    path = Path(panels_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_panels = payload.get("panels") if isinstance(payload, dict) else payload
    if not isinstance(raw_panels, list):
        raise ValueError("panels.json must contain a panel list")
    panels: list[Panel] = []
    for item in raw_panels:
        if not isinstance(item, dict) or "name" not in item or "bbox" not in item:
            raise ValueError("Each panel must include name and bbox")
        page_number = int(item.get("page", 1))
        if page_number < 1 or page_number > len(pages):
            raise ValueError(f"Panel page index is out of range: {page_number}")
        bbox = _read_bbox(item["bbox"], page_number)
        page = pages[page_number - 1]
        width_mm = (
            bbox.x1 - bbox.x0
        ) * page.width_mm if page.width_mm is not None else None
        height_mm = (
            bbox.y1 - bbox.y0
        ) * page.height_mm if page.height_mm is not None else None
        area_cm2 = (
            width_mm * height_mm / 100
            if width_mm is not None and height_mm is not None
            else None
        )
        panels.append(
            Panel(
                name=str(item["name"]),
                bbox=bbox,
                width_mm=width_mm,
                height_mm=height_mm,
                area_cm2=area_cm2,
            )
        )
    return panels
