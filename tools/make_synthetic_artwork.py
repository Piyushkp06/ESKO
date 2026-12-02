from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml
import fitz
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from packguard.extract.barcode import encode_ean13_bits

PACKS: tuple[dict[str, Any], ...] = (
    {
        "name": "clean",
        "quantity": "500 ml",
        "license": True,
        "nutrition_height_mm": 2.0,
        "gtin": "8901234567890",
        "expected": {"R-IN-001": "pass", "R-IN-003": "pass", "R-IN-004": "pass"},
    },
    {
        "name": "unit_mismatch",
        "quantity": "500 g",
        "license": True,
        "nutrition_height_mm": 2.0,
        "gtin": "8901235467890",
        "expected": {"R-IN-001": "pass", "R-IN-003": "pass", "R-IN-004": "fail"},
    },
    {
        "name": "missing_license",
        "quantity": "500 ml",
        "license": False,
        "nutrition_height_mm": 2.0,
        "gtin": "8901234567890",
        "expected": {"R-IN-001": "fail", "R-IN-003": "pass", "R-IN-004": "pass"},
    },
    {
        "name": "small_text",
        "quantity": "500 ml",
        "license": True,
        "nutrition_height_mm": 0.85,
        "gtin": "8901234567890",
        "expected": {"R-IN-001": "pass", "R-IN-003": "fail", "R-IN-004": "pass"},
    },
    {
        "name": "sugar_free_claim",
        "quantity": "500 ml",
        "license": True,
        "nutrition_height_mm": 2.0,
        "nutrition_overrides": {"sugars_g": 2.1},
        "claim": "Sugar Free",
        "gtin": "8901234567890",
        "expected": {"R-IN-008": "fail"},
    },
    {
        "name": "unemphasized_soy",
        "quantity": "500 ml",
        "license": True,
        "nutrition_height_mm": 2.0,
        "ingredients": ["water", "soy"],
        "allergens": ["soy"],
        "emphasize_allergens": False,
        "gtin": "8901234567890",
        "expected": {"R-IN-005": "fail"},
    },
    {
        "name": "energy_inconsistent",
        "quantity": "500 ml",
        "license": True,
        "nutrition_height_mm": 2.0,
        "nutrition_overrides": {"energy_kcal": 60},
        "gtin": "8901234567890",
        "expected": {"R-IN-007": "fail"},
    },
    {
        "name": "transposed_barcode",
        "quantity": "500 ml",
        "license": True,
        "nutrition_height_mm": 2.0,
        "gtin": "8901235467890",
        "expected": {"R-BR-003": "fail"},
    },
    {
        "name": "brown_veg_mark",
        "quantity": "500 ml",
        "license": True,
        "nutrition_height_mm": 2.0,
        "veg_color": "#924A22",
        "gtin": "8901234567890",
        "expected": {"R-IN-002": "fail"},
    },
    {
        "name": "near_threshold_text",
        "quantity": "500 ml",
        "license": True,
        "nutrition_height_mm": 2.0,
        "quantity_x_height_mm": 1.52,
        "gtin": "8901234567890",
        "expected": {"R-IN-003": "needs_review"},
    },
    {
        "name": "supported_sugar_free",
        "quantity": "500 ml",
        "license": True,
        "nutrition_height_mm": 2.0,
        "nutrition_overrides": {"sugars_g": 0.4},
        "claim": "Sugar Free",
        "gtin": "8901234567890",
        "expected": {"R-IN-008": "pass"},
    },
    {
        "name": "allergen_synonym",
        "quantity": "500 ml",
        "license": True,
        "nutrition_height_mm": 2.0,
        "ingredients": ["water", "soya"],
        "allergens": ["soy"],
        "contains_text": "Contains: Soya",
        "gtin": "8901234567890",
        "expected": {"R-IN-005": "pass"},
    },
    {
        "name": "low_resolution_scan",
        "quantity": "500 ml",
        "license": True,
        "nutrition_height_mm": 2.0,
        "gtin": "8901234567890",
        "rasterize_dpi": 96,
        "expected": {
            "R-IN-003": "needs_review",
            "R-IN-006": "needs_review",
        },
    },
    {
        "name": "tagline_claim",
        "quantity": "500 ml",
        "license": True,
        "nutrition_height_mm": 2.0,
        "claim": "Boosts daily energy!",
        "gtin": "8901234567890",
        "expected": {"R-BR-001": "needs_review"},
    },
    {
        "name": "cross_panel_quantity",
        "quantity": "250 g",
        "back_quantity": "225 g",
        "license": True,
        "nutrition_height_mm": 2.0,
        "gtin": "8901234567890",
        "expected": {"R-IN-009": "fail"},
    },
    {
        "name": "low_contrast_illustrated_ingredients",
        "quantity": "500 ml",
        "license": True,
        "nutrition_height_mm": 2.0,
        "illustrated_background": True,
        "ingredients_color": "#B8B8B8",
        "gtin": "8901234567890",
        "expected": {"R-COMP-002": "needs_review"},
    },
)
NET_QUANTITY_FONT_SIZE_PT = 12.0
VEG_GREEN = colors.HexColor("#00843D")
BARCODE_MODULE_MM = 0.28


def _draw_veg_mark(
    document: canvas.Canvas,
    color: colors.Color = VEG_GREEN,
) -> None:
    x, y, size = 76 * mm, 73 * mm, 8 * mm
    document.setStrokeColor(color)
    document.setLineWidth(0.35 * mm)
    document.rect(x, y, size, size, fill=0, stroke=1)
    document.circle(x + size / 2, y + size / 2, size * 0.23, fill=0, stroke=1)


def _draw_barcode(document: canvas.Canvas, gtin: str) -> None:
    bits = encode_ean13_bits(gtin)
    x, y, bar_height = 136 * mm, 38 * mm, 15 * mm
    document.setFillColor(colors.black)
    for index, bit in enumerate(bits):
        if bit == "1":
            document.rect(
                x + index * BARCODE_MODULE_MM * mm,
                y,
                BARCODE_MODULE_MM * mm,
                bar_height,
                fill=1,
                stroke=0,
            )
    text = gtin
    font_size = 5
    text_width = stringWidth(text, "Helvetica", font_size)
    document.setFont("Helvetica", font_size)
    document.drawString(
        x + (len(bits) * BARCODE_MODULE_MM * mm - text_width) / 2,
        y - 2 * mm,
        text,
    )


def _draw_ingredients(
    document: canvas.Canvas,
    spec: dict[str, Any],
    baseline_y: float,
    *,
    emphasize_allergens: bool = True,
    text_color: colors.Color = colors.black,
) -> None:
    allergens = {str(item).strip().lower() for item in spec.get("allergens", [])}
    cursor_x = 98 * mm
    ingredients = [str(item) for item in spec.get("ingredients", [])]
    for index, ingredient in enumerate(ingredients):
        if index:
            separator = ", "
            document.setFillColor(text_color)
            document.setFont("Helvetica", 8)
            document.drawString(cursor_x, baseline_y, separator)
            cursor_x += stringWidth(separator, "Helvetica", 8)
        font_name = (
            "Helvetica-Bold"
            if emphasize_allergens and ingredient.lower() in allergens
            else "Helvetica"
        )
        document.setFillColor(text_color)
        document.setFont(font_name, 8)
        document.drawString(cursor_x, baseline_y, ingredient)
        cursor_x += stringWidth(ingredient, font_name, 8)


def create_pack(
    spec: dict[str, Any],
    pack: dict[str, Any],
    pdf_path: Path,
    ground_truth_path: Path,
    pack_number: int,
) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    ground_truth_path.parent.mkdir(parents=True, exist_ok=True)
    page_width, page_height = 180 * mm, 120 * mm
    quantity_font_size_pt = float(
        pack.get("quantity_font_size_pt", NET_QUANTITY_FONT_SIZE_PT)
    )
    if "quantity_x_height_mm" in pack:
        x_height_per_pt = fitz.Font("hebo").glyph_bbox(ord("x")).height * 0.352778
        quantity_font_size_pt = float(pack["quantity_x_height_mm"]) / x_height_per_pt
    document = canvas.Canvas(str(pdf_path), pagesize=(page_width, page_height))
    document.setTitle(f"{spec['name']} - {pack['name']}")

    panel_fill = colors.HexColor("#F7FAF8")
    accent = colors.HexColor("#0E7C86")
    document.setFillColor(panel_fill)
    document.rect(5 * mm, 5 * mm, 82 * mm, 110 * mm, fill=1, stroke=0)
    document.rect(93 * mm, 5 * mm, 82 * mm, 110 * mm, fill=1, stroke=0)
    document.setStrokeColor(colors.HexColor("#A9B8B8"))
    document.rect(5 * mm, 5 * mm, 82 * mm, 110 * mm)
    document.rect(93 * mm, 5 * mm, 82 * mm, 110 * mm)

    document.setFillColor(accent)
    document.rect(5 * mm, 98 * mm, 82 * mm, 17 * mm, fill=1, stroke=0)
    document.setFillColor(colors.white)
    document.setFont("Helvetica-Bold", 12)
    document.drawString(10 * mm, 105 * mm, "FRONT PANEL")
    document.setFillColor(colors.black)
    document.setFont("Helvetica-Bold", 16)
    document.drawString(11 * mm, 79 * mm, spec["name"])
    document.setFont("Helvetica", 9)
    document.setFillColor(colors.HexColor("#43545A"))
    document.drawString(11 * mm, 71 * mm, str(spec["category"]).title())
    document.setFillColor(colors.black)
    document.setFont("Helvetica-Bold", quantity_font_size_pt)
    document.drawString(11 * mm, 30 * mm, f"Net quantity: {pack['quantity']}")
    _draw_veg_mark(
        document,
        colors.HexColor(str(pack.get("veg_color", "#00843D"))),
    )

    document.setFillColor(accent)
    document.rect(93 * mm, 98 * mm, 82 * mm, 17 * mm, fill=1, stroke=0)
    document.setFillColor(colors.white)
    document.setFont("Helvetica-Bold", 12)
    document.drawString(98 * mm, 105 * mm, "BACK PANEL")
    document.setFillColor(colors.black)
    allergens = ", ".join(str(item) for item in spec.get("allergens", []))
    document.setFont("Helvetica-Bold", 8)
    document.drawString(98 * mm, 88 * mm, "Ingredients")
    if pack.get("illustrated_background"):
        document.saveState()
        document.setFillColor(colors.HexColor("#F0EAD3"))
        document.rect(96 * mm, 78 * mm, 77 * mm, 9 * mm, fill=1, stroke=0)
        document.setStrokeColor(colors.HexColor("#A5B98B"))
        document.setLineWidth(0.7)
        document.line(99 * mm, 79 * mm, 105 * mm, 86 * mm)
        document.line(99 * mm, 86 * mm, 105 * mm, 79 * mm)
        document.setFillColor(colors.HexColor("#CFDDB7"))
        document.circle(168 * mm, 82 * mm, 4 * mm, fill=1, stroke=0)
        document.restoreState()
    _draw_ingredients(
        document,
        spec,
        83 * mm,
        emphasize_allergens=bool(pack.get("emphasize_allergens", True)),
        text_color=colors.HexColor(str(pack.get("ingredients_color", "#000000"))),
    )
    document.setFont("Helvetica-Bold", 8)
    if pack.get("contains_text"):
        document.drawString(98 * mm, 74 * mm, str(pack["contains_text"]))
    else:
        document.drawString(98 * mm, 74 * mm, "Contains")
        document.setFont("Helvetica", 8)
        document.drawString(98 * mm, 69 * mm, allergens)

    if pack.get("claim"):
        document.setFillColor(colors.black)
        document.setFont("Helvetica-Bold", 9)
        document.drawString(11 * mm, 55 * mm, str(pack["claim"]))

    document.setFillColor(accent)
    document.setFont("Helvetica-Bold", 9)
    document.drawString(98 * mm, 59 * mm, "NUTRITION INFORMATION")
    document.setFillColor(colors.black)
    document.setFont("Helvetica", 7)
    document.drawString(98 * mm, 54 * mm, f"Per 100 {spec['net_quantity']['unit']}")
    nutrition_values = spec.get("nutrition_per_100", {})
    font_size_pt = float(pack["nutrition_height_mm"]) / (
        fitz.Font("helv").glyph_bbox(ord("x")).height * 0.352778
    )
    document.setFont("Helvetica", font_size_pt)
    nutrition_y = 48 * mm
    for nutrient, value in nutrition_values.items():
        document.drawString(
            98 * mm,
            nutrition_y,
            f"{nutrient.replace('_', ' ').title()}: {value:g}",
        )
        nutrition_y -= 4 * mm

    if pack["license"]:
        document.setFillColor(accent)
        document.rect(98 * mm, 27 * mm, 10 * mm, 10 * mm, fill=1, stroke=0)
        document.setFillColor(colors.white)
        document.setFont("Helvetica-Bold", 6)
        document.drawCentredString(103 * mm, 31 * mm, "FSSAI")
        document.setFillColor(colors.black)
        document.setFont("Helvetica", 7)
        document.drawString(98 * mm, 22.5 * mm, f"Licence No. {spec['fssai_license']}")
    if pack.get("back_quantity"):
        document.setFillColor(colors.black)
        document.setFont("Helvetica", 8)
        document.drawString(
            98 * mm,
            14 * mm,
            f"Net quantity: {pack['back_quantity']}",
        )
    _draw_barcode(document, pack["gtin"])
    document.save()

    rasterize_dpi = pack.get("rasterize_dpi")
    if rasterize_dpi:
        with fitz.open(str(pdf_path)) as source:
            page = source[0]
            scale = float(rasterize_dpi) / 72
            pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
            image_bytes = pixmap.tobytes("png")
            page_rect = page.rect
        raster_pdf = fitz.open()
        raster_page = raster_pdf.new_page(width=page_rect.width, height=page_rect.height)
        raster_page.insert_image(raster_page.rect, stream=image_bytes)
        raster_path = pdf_path.with_name(f"{pdf_path.stem}_raster.pdf")
        raster_pdf.save(str(raster_path), garbage=4, deflate=True)
        raster_pdf.close()
        raster_path.replace(pdf_path)

    truth = {
        "pack": f"pack_{pack_number:02d}_{pack['name']}",
        "sku": spec["sku"],
        "artwork": pdf_path.name,
        "gtin": pack["gtin"],
        "net_quantity_font_size_pt": round(quantity_font_size_pt, 4),
        "net_quantity_x_height_mm": round(
            fitz.Font("hebo").glyph_bbox(ord("x")).height
            * quantity_font_size_pt
            * 0.352778,
            4,
        ),
        "nutrition_x_height_mm": float(pack["nutrition_height_mm"]),
        "raster_dpi": rasterize_dpi,
        "classification": (
            "clean"
            if pack_number == 1
            else "bait"
            if 10 <= pack_number <= 13
            else "defect"
        ),
        "quantity": pack.get("quantity"),
        "back_quantity": pack.get("back_quantity"),
        "expected": pack["expected"],
    }
    ground_truth_path.write_text(
        json.dumps(truth, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_spec(spec_path: Path) -> dict[str, Any]:
    with spec_path.open("r", encoding="utf-8") as file:
        spec = yaml.safe_load(file)
    if not isinstance(spec, dict):
        raise ValueError(f"Spec must contain a YAML mapping: {spec_path}")
    required = {"sku", "name", "fssai_license"}
    missing = required - spec.keys()
    if missing:
        raise ValueError(f"Spec is missing required fields: {', '.join(sorted(missing))}")
    return spec


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate P0 PackGuard synthetic PDFs")
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--ground-truth-dir",
        type=Path,
        default=Path("tests/ground_truth"),
    )
    args = parser.parse_args()
    spec = load_spec(args.spec)

    for index, pack in enumerate(PACKS, start=1):
        filename = f"pack_{index:02d}_{pack['name']}.pdf"
        pack_spec = dict(spec)
        if "ingredients" in pack:
            pack_spec["ingredients"] = pack["ingredients"]
        if "allergens" in pack:
            pack_spec["allergens"] = pack["allergens"]
        pack_spec["nutrition_per_100"] = {
            **spec.get("nutrition_per_100", {}),
            **pack.get("nutrition_overrides", {}),
        }
        create_pack(
            pack_spec,
            pack,
            args.output / filename,
            args.ground_truth_dir / f"pack_{index:02d}_{pack['name']}.json",
            index,
        )
        print(f"Generated {args.output / filename}")


if __name__ == "__main__":
    main()
