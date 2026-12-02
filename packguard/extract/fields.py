from __future__ import annotations

import re
from collections.abc import Iterable

from packguard.models import (
    AllergenStatement,
    ArtworkModel,
    BBox,
    ExtractedFields,
    NutritionRow,
    Quantity,
    TextBlock,
    VisualElement,
)

_QUANTITY_RE = re.compile(
    r"(?<![\w.])(?P<value>\d+(?:[.,]\d+)?)\s*"
    r"(?P<unit>fl\s*oz|fluid\s*ounces?|kilograms?|kg|grams?|g|"
    r"millilit(?:er|re)s?|ml|lit(?:er|re)s?|l|ounces?|oz)\b",
    re.IGNORECASE,
)
_UNIT_MAP = {
    "g": "g",
    "gram": "g",
    "grams": "g",
    "kg": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "ml": "ml",
    "milliliter": "ml",
    "milliliters": "ml",
    "millilitre": "ml",
    "millilitres": "ml",
    "l": "l",
    "liter": "l",
    "liters": "l",
    "litre": "l",
    "litres": "l",
    "oz": "oz",
    "ounce": "oz",
    "ounces": "oz",
    "floz": "fl oz",
    "fluidounce": "fl oz",
    "fluidounces": "fl oz",
}
_ALLERGEN_SYNONYMS = {
    "oat": "oats",
    "oats": "oats",
    "dairy": "milk",
    "milk": "milk",
    "soya": "soy",
    "soy": "soy",
    "groundnut": "peanut",
    "peanut": "peanut",
    "gluten": "gluten",
    "wheat": "wheat",
    "almond": "tree nuts",
    "cashew": "tree nuts",
    "hazelnut": "tree nuts",
    "walnut": "tree nuts",
    "tree nuts": "tree nuts",
    "egg": "egg",
    "eggs": "egg",
    "fish": "fish",
    "shellfish": "crustacean",
    "crustacean": "crustacean",
    "sesame": "sesame",
    "mustard": "mustard",
    "celery": "celery",
    "sulphite": "sulphites",
    "sulfite": "sulphites",
}
_NUTRIENT_LABELS = {
    "energy": ("energy", "kcal"),
    "calories": ("energy", "kcal"),
    "protein": ("protein", "g"),
    "carbohydrate": ("carbohydrate", "g"),
    "carbohydrates": ("carbohydrate", "g"),
    "sugars": ("sugars", "g"),
    "sugar": ("sugars", "g"),
    "total fat": ("total_fat", "g"),
    "fat": ("total_fat", "g"),
    "saturated fat": ("saturated_fat", "g"),
    "saturated fatty acids": ("saturated_fat", "g"),
    "trans fat": ("trans_fat", "g"),
    "trans fatty acids": ("trans_fat", "g"),
    "sodium": ("sodium", "mg"),
    "cholesterol": ("cholesterol", "mg"),
    "dietary fiber": ("dietary_fiber", "g"),
    "fibre": ("dietary_fiber", "g"),
    "fiber": ("dietary_fiber", "g"),
}
_CLAIM_RE = re.compile(
    r"\b(gluten[- ]free|sugar[- ]free|no added sugar|organic|natural|"
    r"high[- ]protein|source of protein|vegan|plant[- ]based|low[- ]fat)\b",
    re.IGNORECASE,
)
_LICENSE_RE = re.compile(r"(?<!\d)\d{14}(?!\d)")
_GTIN_RE = re.compile(r"(?<!\d)(?:\d{13}|\d{12})(?!\d)")


def parse_quantity(text: str) -> Quantity | None:
    match = _QUANTITY_RE.search(text)
    if match is None:
        return None
    raw_unit = re.sub(r"\s+", "", match.group("unit").lower())
    return Quantity(
        value=float(match.group("value").replace(",", ".")),
        unit=_UNIT_MAP[raw_unit],
    )


def _ordered_blocks(blocks: Iterable[TextBlock]) -> list[TextBlock]:
    return sorted(blocks, key=lambda block: (block.bbox.page, block.bbox.y0, block.bbox.x0))


def _parse_ingredients(blocks: list[TextBlock]) -> list[str]:
    items: list[str] = []
    collecting = False
    heading_x: float | None = None
    for block in blocks:
        text = block.text.strip()
        lowered = text.lower()
        if re.search(r"\bingredients?\b", lowered):
            collecting = True
            heading_x = block.bbox.x0
            text = re.sub(r"(?i)^.*?\bingredients?\s*:?\s*", "", text).strip()
            if text:
                items.extend(_split_items(text))
            continue
        if collecting and heading_x is not None and abs(block.bbox.x0 - heading_x) > 0.08:
            continue
        if collecting and re.match(
            r"(?i)^(contains|may contain|nutrition|per 100|allergen|"
            r"storage|manufacturer|net quantity|licen[cs]e)\b",
            text,
        ):
            collecting = False
        if collecting and text:
            items.extend(_split_items(text))
    unique: list[str] = []
    seen: set[str] = set()
    for item in items:
        normalized = item.casefold()
        if normalized not in seen:
            unique.append(item)
            seen.add(normalized)
    return unique


def _split_items(text: str) -> list[str]:
    return [
        item.strip(" .;")
        for item in re.split(r"[,;]", text)
        if item.strip(" .;")
    ]


def _canonical_allergens(text: str) -> list[str]:
    tokens = re.findall(r"[a-z]+(?:\s+[a-z]+)?", text.lower())
    return list(
        dict.fromkeys(
            _ALLERGEN_SYNONYMS[token]
            for token in tokens
            if token in _ALLERGEN_SYNONYMS
        )
    )


def _parse_allergen_statements(blocks: list[TextBlock]) -> list[AllergenStatement]:
    statements: list[AllergenStatement] = []
    pending_kind: str | None = None
    pending_x: float | None = None
    for block in blocks:
        text = block.text.strip()
        lowered = text.lower()
        match = re.match(r"^(may contain|contains)\b\s*:?\s*(.*)$", lowered)
        if match:
            pending_kind = "may_contain" if match.group(1) == "may contain" else "contains"
            pending_x = block.bbox.x0
            remainder = text[match.end(1) :].lstrip(" :")
            allergens = _canonical_allergens(remainder)
            if allergens:
                statements.append(
                    AllergenStatement(kind=pending_kind, allergens=allergens)
                )
                pending_kind = None
                pending_x = None
            continue
        if pending_kind is not None:
            if pending_x is not None and abs(block.bbox.x0 - pending_x) > 0.08:
                continue
            allergens = _canonical_allergens(text)
            if allergens:
                statements.append(
                    AllergenStatement(kind=pending_kind, allergens=allergens)
                )
            pending_kind = None
            pending_x = None

    unique: list[AllergenStatement] = []
    seen: set[tuple[str, tuple[str, ...]]] = set()
    for statement in statements:
        key = (statement.kind, tuple(statement.allergens))
        if key not in seen:
            seen.add(key)
            unique.append(statement)
    return unique


def _nutrition_rows(blocks: list[TextBlock]) -> list[NutritionRow]:
    rows: list[NutritionRow] = []
    for block in blocks:
        text = block.text.strip()
        match = re.match(
            r"(?i)^\s*(?P<label>[a-z][a-z ]*?)\s*"
            r"(?P<unit>kcal|kj|mg|g|mcg|µg)?\s*[:\-]\s*"
            r"(?P<value>\d+(?:[.,]\d+)?)"
            r"(?:\s*(?:\((?P<pct>\d+(?:[.,]\d+)?)\s*%?\)|"
            r"(?P<pct2>\d+(?:[.,]\d+)?)\s*%))?\s*$",
            text,
        )
        if match is None:
            continue
        label = " ".join(match.group("label").lower().split())
        nutrient_info = _NUTRIENT_LABELS.get(label)
        if nutrient_info is None:
            continue
        nutrient, default_unit = nutrient_info
        unit = (match.group("unit") or default_unit).lower()
        pct_value = match.group("pct") or match.group("pct2")
        rows.append(
            NutritionRow(
                nutrient=nutrient,
                per_100=float(match.group("value").replace(",", ".")),
                unit=unit,
                pct_rda=(
                    float(pct_value.replace(",", ".")) if pct_value is not None else None
                ),
            )
        )
    return rows


def _license_position(
    license_block: TextBlock | None, elements: list[VisualElement]
) -> str | None:
    if license_block is None:
        return None
    logo = next((element for element in elements if element.kind == "fssai_logo"), None)
    if logo is None:
        return "logo_not_detected"
    text_box = license_block.bbox
    logo_box: BBox = logo.bbox
    horizontal_overlap = max(0.0, min(text_box.x1, logo_box.x1) - max(text_box.x0, logo_box.x0))
    vertical_overlap = max(0.0, min(text_box.y1, logo_box.y1) - max(text_box.y0, logo_box.y0))
    if horizontal_overlap > 0 and vertical_overlap > 0:
        return "overlapping"
    if text_box.x0 >= logo_box.x1:
        return "right"
    if text_box.x1 <= logo_box.x0:
        return "left"
    if text_box.y1 <= logo_box.y0:
        return "above"
    if text_box.y0 >= logo_box.y1:
        return "below"
    return "nearby"


def parse_fields(artwork: ArtworkModel) -> ExtractedFields:
    blocks = _ordered_blocks(artwork.text)
    all_text = "\n".join(block.text for block in blocks)

    net_quantity: Quantity | None = None
    for block in blocks:
        if re.search(r"(?i)\bnet\s*(?:quantity|qty|wt|weight)\b", block.text):
            net_quantity = parse_quantity(block.text)
            if net_quantity is not None:
                break

    nutrition_rows = _nutrition_rows(blocks)
    nutrition_per_100 = {
        row.nutrient: row.per_100 for row in nutrition_rows
    }
    allergen_statements = _parse_allergen_statements(blocks)
    allergens = list(
        dict.fromkeys(
            allergen
            for statement in allergen_statements
            for allergen in statement.allergens
        )
    )

    license_block = next(
        (block for block in blocks if _LICENSE_RE.search(block.text)), None
    )
    license_match = _LICENSE_RE.search(license_block.text) if license_block else None
    gtin_match = _GTIN_RE.search(all_text)
    gtin = artwork.barcodes[0].gtin if artwork.barcodes else (
        gtin_match.group() if gtin_match else None
    )
    return ExtractedFields(
        net_quantity=net_quantity,
        nutrition_per_100=nutrition_per_100,
        nutrition_rows=nutrition_rows,
        ingredients=_parse_ingredients(blocks),
        allergens=allergens,
        allergen_statements=allergen_statements,
        claims=list(dict.fromkeys(match.group(0) for match in _CLAIM_RE.finditer(all_text))),
        license_no=license_match.group() if license_match else None,
        license_position=_license_position(license_block, artwork.elements),
        gtin=gtin,
    )


def extract_fields(artwork: ArtworkModel) -> ArtworkModel:
    return artwork.model_copy(update={"fields": parse_fields(artwork)})
