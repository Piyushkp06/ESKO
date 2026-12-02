from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from packguard.models import ArtworkModel, BBox

_COLORS = {
    "fail": (208, 45, 37),
    "needs_review": (230, 160, 0),
    "pass": (24, 128, 56),
}


def create_page_overlays(
    artwork: ArtworkModel,
    findings: Sequence[dict[str, Any]],
    output_dir: Path | str,
) -> list[Path]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    overlays: list[Path] = []
    for page_number, page in enumerate(artwork.pages, start=1):
        source_path = Path(page.image_path)
        if not source_path.is_file():
            raise FileNotFoundError(f"Overlay page image not found: {source_path}")
        with Image.open(source_path) as source:
            image = source.convert("RGB")
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default()
        width, height = image.size
        for index, finding in enumerate(findings, start=1):
            number = finding.get("number", index)
            for item in finding.get("evidence", []):
                bbox = BBox.model_validate(item["bbox"])
                if bbox.page != page_number:
                    continue
                color = _COLORS.get(str(finding.get("verdict")), _COLORS["needs_review"])
                coordinates = (
                    round(bbox.x0 * width),
                    round(bbox.y0 * height),
                    round(bbox.x1 * width),
                    round(bbox.y1 * height),
                )
                draw.rectangle(coordinates, outline=color, width=4)
                tag = str(number)
                tag_box = draw.textbbox((0, 0), tag, font=font)
                tag_width = tag_box[2] - tag_box[0] + 8
                tag_height = tag_box[3] - tag_box[1] + 6
                tag_x = max(0, coordinates[0])
                tag_y = max(0, coordinates[1] - tag_height)
                draw.rectangle(
                    (tag_x, tag_y, tag_x + tag_width, tag_y + tag_height),
                    fill=color,
                )
                draw.text((tag_x + 4, tag_y + 3), tag, fill="white", font=font)
        output = directory / f"page_{page_number}.png"
        image.save(output, format="PNG", optimize=False)
        overlays.append(output)
    return overlays
