from __future__ import annotations

from io import BytesIO
from pathlib import Path
import re
from typing import Any

import openpyxl
import yaml

from packguard.models import ProductSpec

_FIELD_ALIASES = {
    "sku": "sku",
    "product_sku": "sku",
    "item_code": "sku",
    "label_identifier": "sku",
    "name": "name",
    "product_name": "name",
    "product": "name",
    "market": "market",
    "country": "market",
    "country_of_market": "market",
    "region": "market",
    "category": "category",
    "product_category": "category",
    "product_type": "category",
    "net_quantity": "net_quantity",
    "net_weight": "net_quantity",
    "net_volume": "net_quantity",
    "quantity": "net_quantity",
    "package_size_net_weight": "net_quantity",
    "portions_selected": "net_quantity",
    "net_quantity_value": "net_quantity_value",
    "net_quantity_unit": "net_quantity_unit",
    "ingredients": "ingredients",
    "ingredient_list": "ingredients",
    "allergens": "allergens",
    "allergen_information": "allergens",
    "allergen_declaration": "allergens",
    "nutrition_per_100": "nutrition_per_100",
    "nutrition_per_100g": "nutrition_per_100",
    "nutrition_per_100ml": "nutrition_per_100",
    "nutrition": "nutrition_per_100",
    "serving_size": "serving_size",
    "serving_size_value": "serving_size_value",
    "serving_size_unit": "serving_size_unit",
    "gtin": "gtin",
    "barcode": "gtin",
    "upc_barcode": "gtin",
    "ean": "gtin",
    "upc": "gtin",
    "fssai_license": "fssai_license",
    "fssai_licence": "fssai_license",
    "fssai": "fssai_license",
    "license_no": "fssai_license",
    "allowed_claims": "allowed_claims",
    "claims": "allowed_claims",
    "front_back_panel_claims_certifications": "allowed_claims",
}

_MARKET_ALIASES = {
    "united states": "US",
    "united states of america": "US",
    "usa": "US",
    "us": "US",
    "india": "IN",
    "in": "IN",
}

_NUTRIENT_ALIASES = {
    "calories": "energy_kcal",
    "energy": "energy_kcal",
    "energy_kcal": "energy_kcal",
    "energy_kj": "energy_kj",
    "protein": "protein_g",
    "protein_g": "protein_g",
    "total_carbohydrate": "carbohydrate_g",
    "carbohydrate": "carbohydrate_g",
    "carbohydrate_g": "carbohydrate_g",
    "carbohydrates_g": "carbohydrate_g",
    "total_sugars": "sugars_g",
    "sugars": "sugars_g",
    "sugars_g": "sugars_g",
    "incl_added_sugars": "added_sugars_g",
    "added_sugars": "added_sugars_g",
    "added_sugars_g": "added_sugars_g",
    "total_fat": "fat_g",
    "fat": "fat_g",
    "fat_g": "fat_g",
    "total_fat_g": "fat_g",
    "saturated_fat": "saturated_fat_g",
    "saturated_fat_g": "saturated_fat_g",
    "trans_fat": "trans_fat_g",
    "trans_fat_g": "trans_fat_g",
    "dietary_fiber": "fiber_g",
    "fiber": "fiber_g",
    "fiber_g": "fiber_g",
    "dietary_fiber_g": "fiber_g",
    "sodium": "sodium_mg",
    "sodium_mg": "sodium_mg",
    "salt": "salt_g",
    "salt_g": "salt_g",
    "cholesterol": "cholesterol_mg",
    "cholesterol_mg": "cholesterol_mg",
}

_QUANTITY_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]+)\s*$")
_QUANTITY_SEARCH_RE = re.compile(
    r"([0-9]+(?:\.[0-9]+)?)\s*(mg|mcg|ug|kg|g|ml|l|oz|lb)\b",
    re.IGNORECASE,
)
_NUMBER_PREFIX_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)")
_LIST_FIELDS = {"ingredients", "allergens", "allowed_claims"}


def _normalize_key(raw: Any) -> str:
    text = str(raw or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return _FIELD_ALIASES.get(text, text)


def _is_empty(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _parse_quantity(value: Any, *, optional: bool = False) -> Any:
    if isinstance(value, dict):
        return value
    if _is_empty(value):
        return None
    text = str(value).strip()
    if text.startswith("{"):
        parsed = yaml.safe_load(text)
        if isinstance(parsed, dict):
            return parsed
    match = _QUANTITY_RE.match(text) or _QUANTITY_SEARCH_RE.search(text)
    if match:
        return {"value": float(match.group(1)), "unit": match.group(2).lower()}
    if optional:
        return None
    raise ValueError(f"Invalid quantity format: {value!r} (expected e.g. '480 g')")


def _parse_list(value: Any, *, field_name: str = "") -> list[str]:
    if _is_empty(value):
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    if text.startswith("["):
        parsed = yaml.safe_load(text)
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]
    if field_name == "ingredients":
        text = re.sub(r"^\s*ingredients\s*:\s*", "", text, flags=re.IGNORECASE)
    elif field_name == "allergens":
        text = re.sub(r"^\s*allergen\s*(?:information|declaration)?\s*:\s*", "", text, flags=re.IGNORECASE)
    parts = re.split(r"[,;\n]+", text)
    return [part.strip().rstrip(".") for part in parts if part.strip().rstrip(".")]


def _parse_nutrition(value: Any) -> dict[str, float]:
    if _is_empty(value):
        return {}
    if isinstance(value, dict):
        return {str(k).strip(): float(v) for k, v in value.items() if not _is_empty(v)}
    text = str(value).strip()
    if text.startswith("{"):
        parsed = yaml.safe_load(text)
        if isinstance(parsed, dict):
            return {str(k).strip(): float(v) for k, v in parsed.items() if not _is_empty(v)}
    result: dict[str, float] = {}
    for item in re.split(r"[,;\n]+", text):
        if ":" not in item:
            continue
        k, v = item.split(":", 1)
        k_norm = _normalize_key(k)
        v_clean = v.strip()
        if k_norm and v_clean:
            result[k_norm] = float(v_clean)
    return result


def _parse_numeric_cell(value: Any) -> float | None:
    if _is_empty(value):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    match = _NUMBER_PREFIX_RE.match(str(value).strip())
    return float(match.group(1)) if match else None


def _rows_from_sheet(sheet: Any) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for row in sheet.iter_rows(values_only=True):
        if any(not _is_empty(cell) for cell in row):
            rows.append(list(row))
    return rows


def _extract_nutrition_table(rows: list[list[Any]]) -> dict[str, float]:
    """Extract per-100g nutrition values from an embedded Nutrition Values table if present."""
    for idx, row in enumerate(rows):
        if not row or _is_empty(row[0]):
            continue
        if _normalize_key(row[0]) != "nutrient_composition":
            continue
        # Look for a 100g or 1000g column in the header row.
        target_col: int | None = None
        divisor = 1.0
        for col_idx, cell in enumerate(row[1:], start=1):
            label = str(cell or "").strip().lower().replace(" ", "")
            if label in {"100g", "100ml", "per100g", "per100ml"}:
                target_col = col_idx
                divisor = 1.0
                break
            if label in {"1000g", "1000ml"}:
                target_col = col_idx
                divisor = 10.0
                break
        if target_col is None:
            return {}
        nutrition: dict[str, float] = {}
        for data_row in rows[idx + 1 :]:
            if not data_row or _is_empty(data_row[0]) or len(data_row) <= target_col:
                continue
            raw_name = _normalize_key(data_row[0])
            nutrient_key = _NUTRIENT_ALIASES.get(raw_name)
            if not nutrient_key:
                continue
            num = _parse_numeric_cell(data_row[target_col])
            if num is not None:
                nutrition[nutrient_key] = round(num / divisor, 4)
        return nutrition
    return {}


def _extract_raw_dict_from_rows(rows: list[list[Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("Excel spec sheet is empty.")
    headers = [_normalize_key(cell) for cell in rows[0]]
    # Tabular format: row 1 has multiple recognized spec headers, row 2 has values.
    if len(rows) >= 2 and sum(1 for h in headers if h in _FIELD_ALIASES.values()) >= 3:
        data_row = rows[1]
        return {
            headers[idx]: data_row[idx]
            for idx in range(min(len(headers), len(data_row)))
            if headers[idx]
        }

    # Multi-section / key-value format: scan adjacent (label, value) pairs across each row.
    val_col = 1
    for idx, h in enumerate(headers[1:], start=1):
        if h in {"value", "val", "expected", "spec", "spec_value", "approved", "baseline"}:
            val_col = idx
            break
    start_row = 1 if headers[0] in {"field", "key", "attribute", "property", "parameter"} else 0

    known_keys = set(_FIELD_ALIASES.values()) | set(_NUTRIENT_ALIASES.values())
    raw: dict[str, Any] = {}
    for row in rows[start_row:]:
        # First check explicit val_col for col 0 if headers specified an Expected/Spec column.
        if val_col > 1 and len(row) > val_col and not _is_empty(row[0]):
            k0 = _normalize_key(row[0])
            if k0 in known_keys:
                raw[k0] = row[val_col]
                continue
        # Scan all (col, col + 1) pairs in the row so side-by-side blocks work seamlessly.
        for col in range(len(row) - 1):
            if _is_empty(row[col]):
                continue
            key = _normalize_key(row[col])
            if key not in known_keys:
                continue
            value = row[col + 1]
            if _is_empty(value):
                continue
            if key == "net_quantity" and _parse_quantity(value, optional=True) is None:
                continue
            # Prefer specific net_quantity aliases over fallback ones like portions_selected.
            raw_cell_key = re.sub(r"[^a-z0-9]+", "_", str(row[col]).strip().lower()).strip("_")
            if key in raw and raw_cell_key == "portions_selected":
                continue
            raw[key] = value
    return raw


def _build_spec_payload(raw: dict[str, Any], extra_nutrition: dict[str, float]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    nutrition: dict[str, float] = dict(extra_nutrition)

    for key, value in raw.items():
        if key in _NUTRIENT_ALIASES.values() and not _is_empty(value):
            num = _parse_numeric_cell(value)
            if num is not None:
                nutrition[key] = num
        elif key == "nutrition_per_100":
            nutrition.update(_parse_nutrition(value))
        elif key in _LIST_FIELDS:
            payload[key] = _parse_list(value, field_name=key)
        elif key == "net_quantity":
            parsed = _parse_quantity(value, optional=False)
            if parsed is not None:
                payload[key] = parsed
        elif key == "serving_size":
            parsed = _parse_quantity(value, optional=True)
            if parsed is not None:
                payload[key] = parsed
        elif key in {"net_quantity_value", "net_quantity_unit", "serving_size_value", "serving_size_unit"}:
            if not _is_empty(value):
                payload[key] = value
        elif key in {"gtin", "fssai_license"}:
            if not _is_empty(value):
                if isinstance(value, float) and value.is_integer():
                    payload[key] = str(int(value))
                elif key == "gtin":
                    digits = re.sub(r"\s+", "", str(value).strip())
                    payload[key] = digits
                else:
                    payload[key] = str(value).strip()
        elif key == "market":
            if not _is_empty(value):
                market_text = str(value).strip()
                payload[key] = _MARKET_ALIASES.get(market_text.lower(), market_text)
        elif not _is_empty(value):
            payload[key] = str(value).strip()

    if "net_quantity" not in payload and "net_quantity_value" in payload and "net_quantity_unit" in payload:
        payload["net_quantity"] = {
            "value": float(payload.pop("net_quantity_value")),
            "unit": str(payload.pop("net_quantity_unit")).strip(),
        }
    if "serving_size" not in payload and "serving_size_value" in payload and "serving_size_unit" in payload:
        payload["serving_size"] = {
            "value": float(payload.pop("serving_size_value")),
            "unit": str(payload.pop("serving_size_unit")).strip(),
        }
    for leftover in ("net_quantity_value", "net_quantity_unit", "serving_size_value", "serving_size_unit"):
        payload.pop(leftover, None)

    if nutrition:
        payload["nutrition_per_100"] = nutrition
    return payload


def load_product_spec_bytes(content: bytes, filename: str) -> ProductSpec:
    """Parse a ProductSpec from YAML or XLSX bytes."""
    suffix = Path(filename).suffix.lower()
    if suffix in {".yaml", ".yml"}:
        payload = yaml.safe_load(content)
        if not isinstance(payload, dict):
            raise ValueError(f"Product spec must be a YAML mapping: {filename}")
        return ProductSpec.model_validate(payload)

    if suffix == ".xlsx":
        try:
            workbook = openpyxl.load_workbook(BytesIO(content), data_only=True, read_only=True)
        except Exception as exc:
            raise ValueError(f"Failed to read Excel spec {filename}: {exc}") from exc
        try:
            primary_sheet = workbook.worksheets[0]
            primary_rows = _rows_from_sheet(primary_sheet)
            raw = _extract_raw_dict_from_rows(primary_rows)
            extra_nutrition = _extract_nutrition_table(primary_rows)
            for sheet in workbook.worksheets[1:]:
                if _normalize_key(sheet.title) in {"nutrition", "nutrition_per_100", "nutrition_facts"}:
                    for row in _rows_from_sheet(sheet):
                        if len(row) >= 2 and not _is_empty(row[0]) and not _is_empty(row[1]):
                            nk = _normalize_key(row[0])
                            if nk in {"nutrient", "name", "field"}:
                                continue
                            num = _parse_numeric_cell(row[1])
                            if num is not None:
                                extra_nutrition[_NUTRIENT_ALIASES.get(nk, nk)] = num
            payload = _build_spec_payload(raw, extra_nutrition)
            return ProductSpec.model_validate(payload)
        finally:
            workbook.close()

    raise ValueError(f"Unsupported product spec format '{suffix}': {filename} (expected .yaml, .yml, or .xlsx)")


def load_product_spec(path: Path) -> ProductSpec:
    """Load a ProductSpec from a YAML or XLSX file on disk."""
    return load_product_spec_bytes(path.read_bytes(), path.name)
