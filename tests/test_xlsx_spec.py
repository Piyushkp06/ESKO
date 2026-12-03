from __future__ import annotations

from io import BytesIO
from pathlib import Path

import openpyxl
from pydantic import ValidationError
import pytest

from packguard.specs import load_product_spec, load_product_spec_bytes


def _make_xlsx_bytes(sheets: dict[str, list[list[object]]]) -> bytes:
    wb = openpyxl.Workbook()
    first = True
    for title, rows in sheets.items():
        ws = wb.active if first else wb.create_sheet(title=title)
        ws.title = title
        first = False
        for row in rows:
            ws.append(row)
    buf = BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


def test_load_xlsx_key_value_spec(tmp_path: Path) -> None:
    content = _make_xlsx_bytes(
        {
            "Spec": [
                ["Field", "Value"],
                ["SKU", "SKU-GRAN-01"],
                ["Product Name", "Granola Berry Crunch"],
                ["Market", "US"],
                ["Category", "granola"],
                ["Net Quantity", "480 g"],
                ["Ingredients", "oats, almonds, honey"],
                ["Allergens", "oats; almonds"],
                ["Serving Size", "85 g"],
                ["GTIN", 1234567890123],
                ["Allowed Claims", "No Added Sugar, GMO Free"],
                ["energy_kcal", 445],
                ["protein_g", 9.0],
            ]
        }
    )
    xlsx_path = tmp_path / "granola.xlsx"
    xlsx_path.write_bytes(content)

    spec = load_product_spec(xlsx_path)

    assert spec.sku == "SKU-GRAN-01"
    assert spec.name == "Granola Berry Crunch"
    assert spec.market == "US"
    assert spec.category == "granola"
    assert spec.net_quantity.value == 480.0
    assert spec.net_quantity.unit == "g"
    assert spec.ingredients == ["oats", "almonds", "honey"]
    assert spec.allergens == ["oats", "almonds"]
    assert spec.serving_size is not None
    assert spec.serving_size.value == 85.0
    assert spec.serving_size.unit == "g"
    assert spec.gtin == "1234567890123"
    assert spec.allowed_claims == ["No Added Sugar", "GMO Free"]
    assert spec.nutrition_per_100 == {"energy_kcal": 445.0, "protein_g": 9.0}


def test_load_xlsx_tabular_and_nutrition_sheet() -> None:
    content = _make_xlsx_bytes(
        {
            "Product": [
                ["sku", "name", "market", "category", "net_quantity_value", "net_quantity_unit", "fssai_license"],
                ["SKU-402", "Oat Drink", "IN", "beverage", 500, "ml", 12345678901234],
            ],
            "Nutrition": [
                ["Nutrient", "Value"],
                ["energy_kcal", 46],
                ["protein_g", 1.0],
            ],
        }
    )

    spec = load_product_spec_bytes(content, "oat_drink.xlsx")

    assert spec.sku == "SKU-402"
    assert spec.net_quantity.value == 500.0
    assert spec.net_quantity.unit == "ml"
    assert spec.fssai_license == "12345678901234"
    assert spec.nutrition_per_100 == {"energy_kcal": 46.0, "protein_g": 1.0}


def test_load_xlsx_missing_required_fields_raises() -> None:
    content = _make_xlsx_bytes({"Spec": [["sku", "SKU-1"], ["name", "Incomplete"]]})
    with pytest.raises(ValidationError):
        load_product_spec_bytes(content, "bad.xlsx")


def test_load_unsupported_extension_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported product spec format"):
        load_product_spec_bytes(b"{}", "spec.json")


def test_load_xlsx_handles_descriptive_serving_size_and_expected_col() -> None:
    content = _make_xlsx_bytes(
        {
            "Spec": [
                ["Field", "Observed", "Expected"],
                ["SKU", "x", "SKU-GRAN-02"],
                ["Name", "x", "Granola"],
                ["Market", "x", "US"],
                ["Category", "x", "granola"],
                ["Net Quantity", "480g", "Net Weight: 480 g (approx)"],
                ["Serving Size", "85", "Not clearly legible in extracted artwork text"],
            ]
        }
    )

    spec = load_product_spec_bytes(content, "granola_notes.xlsx")

    assert spec.sku == "SKU-GRAN-02"
    assert spec.net_quantity.value == 480.0
    assert spec.net_quantity.unit == "g"
    assert spec.serving_size is None


def test_load_xlsx_multi_section_label_sheet() -> None:
    content = _make_xlsx_bytes(
        {
            "Label Spec": [
                ["Label Information", None, None, None, None, None],
                ["Label Identifier", "DF-GRAN-BERRY-US-001", "notes", None, None, None],
                ["Portions Selected", "480g", None, "Status", "Draft / In Review", None],
                ["Country of Market", "United States", None, "Product Name", "Granola Berry Crunch", None],
                ["Last Published Date", "N/A", None, "UPC / Barcode", "1 20000 00003 6", None],
                ["Brand", "Dancing Fish", None, "Product Type", "Granola - High-Grain", None],
                ["Allergen Information", "ALLERGEN INFORMATION:\nMay Contain Almonds, Oats.", None, None, None, None],
                ["Ingredient List", "INGREDIENTS: Organic Wholegrain Oat Flakes (79%), Almonds, Honey (9%).", None, None, None, None],
                ["Front/Back Panel Claims & Certifications", "USDA Organic; No Added Sugar; GMO Free", None, None, None, None],
                ["Package Size / Net Weight", "480g", None, None, None, None],
                ["Serving Size", "Not clearly legible in extracted artwork text", None, None, None, None],
                ["Nutrient Composition", "250g", None, "480g", None, "1000g"],
                ["Calories", "166", "—", "319", "—", "664"],
                ["Total Fat", "15g", "2.2%*", "28.8g", "4.2%*", "60g"],
                ["Protein", "34g", "—", "65.3g", "—", "136g"],
            ]
        }
    )

    spec = load_product_spec_bytes(content, "df_granola.xlsx")

    assert spec.sku == "DF-GRAN-BERRY-US-001"
    assert spec.name == "Granola Berry Crunch"
    assert spec.market == "US"
    assert spec.category == "Granola - High-Grain"
    assert spec.net_quantity.value == 480.0
    assert spec.net_quantity.unit == "g"
    assert spec.serving_size is None
    assert spec.gtin == "120000000036"
    assert spec.allergens == ["May Contain Almonds", "Oats"]
    assert spec.ingredients == ["Organic Wholegrain Oat Flakes (79%)", "Almonds", "Honey (9%)"]
    assert spec.allowed_claims == ["USDA Organic", "No Added Sugar", "GMO Free"]
    assert spec.nutrition_per_100 == {"energy_kcal": 66.4, "fat_g": 6.0, "protein_g": 13.6}
