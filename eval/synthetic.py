"""Synthetic fixture construction and expected outcomes for offline evaluation."""

from __future__ import annotations

from packguard.engine.registry import CheckResult
from packguard.engine.triage import ExtractionQuality
from packguard.models import (
    AllergenStatement,
    ArtworkModel,
    BBox,
    BarcodeResult,
    ExtractedFields,
    NutritionRow,
    PageInfo,
    Panel,
    ProductSpec,
    Quantity,
    TextBlock,
    VisualElement,
)

_NUTRIENT_LABELS = {
    "energy": "Energy Kcal",
    "protein": "Protein G",
    "carbohydrate": "Carbohydrate G",
    "sugars": "Sugars G",
    "total_fat": "Fat G",
}


def spec_for_pack(pack_number: int, base: ProductSpec) -> ProductSpec:
    spec = base.model_copy(deep=True)
    if pack_number in {6, 12}:
        spec.allergens = ["soy"]
        spec.ingredients = ["water", "soy"]
    elif pack_number == 15:
        spec.net_quantity = Quantity(value=250, unit="g")
    if pack_number == 5:
        spec.nutrition_per_100["sugars_g"] = 2.1
    elif pack_number == 7:
        spec.nutrition_per_100["energy_kcal"] = 60.0
    elif pack_number == 11:
        spec.nutrition_per_100["sugars_g"] = 0.4
    return spec


def _block(
    identifier: str,
    text: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    panel: str,
    *,
    bold: bool | None = False,
    height: float = 1.7,
    confidence: float = 0.98,
    foreground: tuple[int, int, int] = (20, 20, 20),
    background: tuple[int, int, int] | None = (247, 250, 248),
) -> TextBlock:
    return TextBlock(
        id=identifier,
        text=text,
        bbox=BBox(page=1, x0=x0, y0=y0, x1=x1, y1=y1),
        panel=panel,
        font_size_pt=8,
        x_height_mm=height,
        cap_height_mm=height * 1.4,
        height_method="pixel_measure",
        bold=bold,
        color_rgb=foreground,
        bg_rgb=background,
        confidence=confidence,
        source="vector",
    )


def build_artwork(
    pack_number: int,
    spec: ProductSpec,
    page: PageInfo,
) -> ArtworkModel:
    if not 1 <= pack_number <= 16:
        raise ValueError(f"Unsupported synthetic pack number: {pack_number}")
    nutrition = {
        "energy": spec.nutrition_per_100.get("energy_kcal", 46.0),
        "protein": spec.nutrition_per_100.get("protein_g", 1.0),
        "carbohydrate": spec.nutrition_per_100.get("carbohydrate_g", 7.0),
        "sugars": spec.nutrition_per_100.get("sugars_g", 3.0),
        "total_fat": spec.nutrition_per_100.get("fat_g", 1.5),
    }
    quantity_text = "Net quantity: 500 ml"
    nutrition_height = 2.0
    claim_text: str | None = None
    ingredient_items = list(spec.ingredients)
    allergens = list(spec.allergens)
    bold_allergen = True
    license_present = True
    barcode_gtin = spec.gtin or "8901234567890"
    barcode_valid = True
    veg_rgb = (0, 132, 61)

    if pack_number == 2:
        quantity_text = "Net quantity: 500 g"
    elif pack_number == 3:
        license_present = False
    elif pack_number == 4:
        nutrition_height = 0.85
    elif pack_number == 5:
        claim_text = "Sugar Free"
    elif pack_number == 6:
        ingredient_items = ["water", "soy"]
        allergens = ["soy"]
        bold_allergen = False
    elif pack_number == 7:
        nutrition["energy"] = 60.0
    elif pack_number == 8:
        barcode_gtin = "8901235467890"
        barcode_valid = False
    elif pack_number == 9:
        veg_rgb = (146, 74, 34)
    elif pack_number == 10:
        nutrition_height = 1.52
    elif pack_number == 11:
        claim_text = "Sugar Free"
    elif pack_number == 12:
        ingredient_items = ["water", "soya"]
        allergens = ["soya"]
    elif pack_number == 14:
        claim_text = "Boosts daily energy!"
    elif pack_number == 15:
        quantity_text = "Net quantity: 250 g"
    elif pack_number == 13:
        pass

    panels = [
        Panel(
            name="front_pdp",
            bbox=BBox(page=1, x0=0.03, y0=0.04, x1=0.49, y1=0.96),
            width_mm=82,
            height_mm=110,
            area_cm2=90.2,
        ),
        Panel(
            name="back",
            bbox=BBox(page=1, x0=0.51, y0=0.04, x1=0.97, y1=0.96),
            width_mm=82,
            height_mm=110,
            area_cm2=90.2,
        ),
    ]
    text = [
        _block(
            "T-QTY",
            quantity_text,
            0.07,
            0.73,
            0.34,
            0.77,
            "front_pdp",
            bold=True,
            height=1.52 if pack_number == 10 else 2.2,
        ),
        _block("T-ING-H", "Ingredients", 0.55, 0.20, 0.72, 0.23, "back", bold=True),
        _block(
            "T-ING",
            ", ".join(ingredient_items),
            0.55,
            0.24,
            0.79,
            0.27,
            "back",
            foreground=(184, 184, 184) if pack_number == 16 else (20, 20, 20),
            background=None if pack_number == 16 else (247, 250, 248),
        ),
        _block(
            "T-ALLERGEN-ING",
            allergens[0] if allergens else "",
            0.60,
            0.24,
            0.70,
            0.27,
            "back",
            bold=bold_allergen,
        ),
        _block(
            "T-CONTAINS",
            "Contains: Soya" if pack_number == 12 else f"Contains {', '.join(allergens)}",
            0.55,
            0.31,
            0.78,
            0.34,
            "back",
            height=1.7,
        ),
        _block(
            "T-NUTRITION",
            "NUTRITION INFORMATION",
            0.55,
            0.40,
            0.82,
            0.43,
            "back",
            bold=True,
            height=nutrition_height,
            confidence=0.70 if pack_number == 13 else 0.98,
        ),
    ]
    for index, (name, value) in enumerate(nutrition.items()):
        text.append(
            _block(
                f"T-NUT-{index}",
                f"{_NUTRIENT_LABELS[name]}: {value:g}",
                0.55,
                0.45 + index * 0.04,
                0.76,
                0.48 + index * 0.04,
                "back",
                height=nutrition_height,
                confidence=0.70 if pack_number == 13 else 0.98,
            )
        )
    if license_present:
        text.append(
            _block(
                "T-LIC",
                f"Licence No. {spec.fssai_license}",
                0.55,
                0.76,
                0.82,
                0.79,
                "back",
                height=1.7,
            )
        )
    if pack_number == 15:
        text.append(
            _block(
                "T-QTY-BACK",
                "Net quantity: 225 g",
                0.55,
                0.84,
                0.78,
                0.87,
                "back",
                height=1.7,
            )
        )
    if claim_text:
        text.append(
            _block(
                "T-CLAIM",
                claim_text,
                0.08,
                0.60,
                0.30,
                0.64,
                "front_pdp",
            )
        )

    nutrition_rows = [
        NutritionRow(
            nutrient=name,
            per_100=value,
            unit="kcal" if name == "energy" else "g",
        )
        for name, value in nutrition.items()
    ]
    barcode_bbox = BBox(page=1, x0=0.74, y0=0.50, x1=0.90, y1=0.65)
    fields = ExtractedFields(
        net_quantity=(
            Quantity(value=250, unit="g")
            if pack_number == 15
            else Quantity(value=500, unit="g" if pack_number == 2 else "ml")
        ),
        nutrition_per_100=nutrition,
        nutrition_rows=nutrition_rows,
        ingredients=ingredient_items,
        allergens=allergens,
        allergen_statements=[
            AllergenStatement(
                kind="contains",
                allergens=["soy"] if pack_number == 12 else allergens,
            )
        ],
        claims=[claim_text] if claim_text else [],
        license_no=spec.fssai_license if license_present else None,
        license_position="below" if license_present else None,
        gtin=barcode_gtin,
    )
    elements = [
        VisualElement(
            id="E-VEG",
            kind="veg_mark",
            bbox=BBox(page=1, x0=0.40, y0=0.32, x1=0.45, y1=0.39),
            panel="front_pdp",
            width_mm=9,
            height_mm=8,
            dominant_rgb=veg_rgb,
            detect_confidence=0.98,
            detect_methods=["vector", "color"],
        ),
        VisualElement(
            id="E-FSSAI",
            kind="fssai_logo",
            bbox=BBox(page=1, x0=0.55, y0=0.68, x1=0.61, y1=0.75),
            panel="back",
            width_mm=10,
            height_mm=10,
            dominant_rgb=(14, 124, 134),
            detect_confidence=0.98,
            detect_methods=["vector", "template"],
        ),
        VisualElement(
            id="E-BRAND",
            kind="brand_logo",
            bbox=BBox(page=1, x0=0.55, y0=0.50, x1=0.65, y1=0.57),
            panel="back",
            width_mm=18,
            height_mm=8,
            dominant_rgb=(14, 124, 134),
            detect_confidence=0.98,
            detect_methods=["vector", "color"],
        ),
    ]
    barcode = BarcodeResult(
        gtin=barcode_gtin,
        format="EAN-13",
        bbox=barcode_bbox,
        width_mm=28.8,
        check_digit_valid=barcode_valid,
        confidence=0.98,
    )
    return ArtworkModel(
        pages=[page],
        panels=panels,
        text=text,
        elements=elements,
        barcodes=[barcode],
        fields=fields,
    )


def quality_for_result(
    pack_number: int,
    result: CheckResult,
) -> ExtractionQuality:
    if pack_number == 3 and result.rule_id == "R-IN-001":
        absence = "absent_verified"
    else:
        absence = None
    return ExtractionQuality(
        input_confidences=[0.70]
        if pack_number == 13 and result.rule_id in {"R-IN-003", "R-IN-006"}
        else [],
        absence_verification=absence,
        height_method="pixel_measure",
        physical_scale_known=True,
    )


def expected_by_pack() -> dict[int, dict[str, str]]:
    return {
        1: {"all": "pass"},
        2: {"R-IN-004": "fail"},
        3: {"R-IN-001": "fail"},
        4: {"R-IN-003": "fail"},
        5: {"R-IN-008": "fail"},
        6: {"R-IN-005": "fail"},
        7: {"R-IN-007": "fail"},
        8: {"R-BR-003": "fail"},
        9: {"R-IN-002": "fail"},
        10: {"R-IN-003": "needs_review"},
        11: {"R-IN-008": "pass"},
        12: {"R-IN-005": "pass"},
        13: {
            "R-IN-003": "needs_review",
            "R-IN-006": "needs_review",
        },
        14: {"R-BR-001": "needs_review"},
        15: {"R-IN-009": "fail"},
        16: {"R-COMP-002": "needs_review"},
    }
