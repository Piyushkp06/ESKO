from __future__ import annotations

import re
from collections.abc import Iterable
from difflib import SequenceMatcher
from typing import Any

from packguard.models import (
    ArtworkModel,
    BBox,
    CheckSpec,
    Panel,
    ProductSpec,
    TextBlock,
)


def check_params(check: CheckSpec) -> dict[str, Any]:
    params = dict(check.params)
    if check.model_extra:
        params.update(check.model_extra)
    return params


def normalize_text(value: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value.lower()).split())


def get_text_blocks(
    artwork: ArtworkModel,
    target: str,
    *,
    panel: str | None = None,
) -> list[TextBlock]:
    matchers: dict[str, str] = {
        "net_quantity": r"\bnet\s*(?:quantity|qty|wt|weight)\b",
        "ingredients": r"\bingredients?\b",
        "nutrition_table": r"\b(?:nutrition|energy|protein|carbohydrate|sugars?|fat)\b",
        "allergen_statement": r"\b(?:contains|may contain)\b",
        "manufacturer": r"\b(?:manufactured|manufacturer|packed by|address)\b",
    }
    pattern = matchers.get(target)
    target_panel = next(
        (item for item in artwork.panels if item.name == panel),
        None,
    )
    matches: list[TextBlock] = []
    for block in artwork.text:
        if panel is not None:
            if block.panel is not None and block.panel != panel:
                continue
            if (
                block.panel is None
                and target_panel is not None
                and not bbox_within_panel(block.bbox, target_panel)
            ):
                continue
        if pattern:
            if re.search(pattern, block.text, flags=re.IGNORECASE):
                matches.append(block)
        elif target.lower() in block.text.lower():
            matches.append(block)
    if target.casefold() == "ingredients":
        headings = [
            block
            for block in matches
            if re.search(r"\bingredients?\b", block.text, flags=re.IGNORECASE)
        ]
        for heading in headings:
            following = sorted(
                (
                    block
                    for block in artwork.text
                    if block.id != heading.id
                    and block.bbox.page == heading.bbox.page
                    and block.panel == heading.panel
                    and 0 <= block.bbox.y0 - heading.bbox.y1 <= 0.12
                    and not re.search(
                        r"\b(?:contains|may contain|nutrition|manufacturer|packed by)\b",
                        block.text,
                        flags=re.IGNORECASE,
                    )
                ),
                key=lambda block: block.bbox.y0,
            )
            for block in following:
                if block not in matches:
                    matches.append(block)
    return matches


def input_confidences(blocks: Iterable[TextBlock]) -> list[float]:
    return [block.confidence for block in blocks]


def field_value(artwork: ArtworkModel, field: str) -> Any:
    if hasattr(artwork.fields, field):
        return getattr(artwork.fields, field)
    current: Any = artwork.fields
    for part in field.split("."):
        if isinstance(current, dict):
            current = current.get(part)
        else:
            current = getattr(current, part, None)
        if current is None:
            break
    return current


def spec_value(spec: ProductSpec, field: str) -> Any:
    if hasattr(spec, field):
        return getattr(spec, field)
    current: Any = spec
    for part in field.split("."):
        if isinstance(current, dict):
            current = current.get(part)
        else:
            current = getattr(current, part, None)
        if current is None:
            break
    return current


def panel_for(artwork: ArtworkModel, name: str | None) -> Panel | None:
    if name is None:
        return None
    return next((panel for panel in artwork.panels if panel.name == name), None)


def bbox_within_panel(bbox: BBox, panel: Panel) -> bool:
    return (
        bbox.page == panel.bbox.page
        and bbox.x0 >= panel.bbox.x0
        and bbox.y0 >= panel.bbox.y0
        and bbox.x1 <= panel.bbox.x1
        and bbox.y1 <= panel.bbox.y1
    )


def fuzzy_match(text: str, pattern: str, min_ratio: float) -> bool:
    if re.search(pattern, text, flags=re.IGNORECASE):
        return True
    normalized_text = normalize_text(text)
    normalized_pattern = normalize_text(pattern)
    if not normalized_pattern:
        return False
    return SequenceMatcher(None, normalized_pattern, normalized_text).ratio() >= min_ratio


def normalized_nutrient_key(key: str) -> str:
    normalized = key.lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "energy_kcal": "energy",
        "energy_kj": "energy",
        "protein_g": "protein",
        "carbohydrate_g": "carbohydrate",
        "carbohydrates_g": "carbohydrate",
        "sugar_g": "sugars",
        "sugars_g": "sugars",
        "fat_g": "total_fat",
        "total_fat_g": "total_fat",
        "saturated_fat_g": "saturated_fat",
        "sodium_mg": "sodium",
    }
    return aliases.get(normalized, normalized)


def find_text_values(
    artwork: ArtworkModel,
    pattern: str,
    *,
    panel: str | None = None,
) -> list[tuple[str, BBox, float]]:
    values: list[tuple[str, BBox, float]] = []
    for block in artwork.text:
        if panel is not None and block.panel not in {None, panel}:
            continue
        if re.search(pattern, block.text, flags=re.IGNORECASE):
            values.append((block.text, block.bbox, block.confidence))
    return values
