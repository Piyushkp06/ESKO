from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pytest
import yaml

importlib.import_module("packguard.engine.checks")
from packguard.engine.registry import CHECK_REGISTRY, CheckResult
from packguard.engine.runner import run_checks
from packguard.llm.provider import LLMProvider
from packguard.models import (
    AllergenStatement,
    ArtworkModel,
    BBox,
    BarcodeResult,
    CheckSpec,
    ExtractedFields,
    NutritionRow,
    PageInfo,
    Panel,
    ProductSpec,
    Quantity,
    Rule,
    SourceRef,
    TextBlock,
    VisualElement,
)
from packguard.rules.loader import load_rulebook, merge_rulebooks
from packguard.rules.schema import Rulebook

ROOT = Path(__file__).resolve().parents[1]


def _block(
    identifier: str,
    text: str,
    *,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    panel: str,
    bold: bool | None = False,
    height: float = 1.7,
    color: tuple[int, int, int] = (20, 20, 20),
    background: tuple[int, int, int] = (247, 250, 248),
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
        color_rgb=color,
        bg_rgb=background,
        confidence=0.98,
        source="vector",
    )


def base_spec(*, allergens: list[str] | None = None) -> ProductSpec:
    return ProductSpec(
        sku="SKU-402",
        name="Oat Drink",
        market="IN",
        category="beverage",
        net_quantity=Quantity(value=500, unit="ml"),
        ingredients=["water", "oats"],
        allergens=allergens if allergens is not None else ["oats"],
        nutrition_per_100={
            "energy_kcal": 46,
            "protein_g": 1,
            "carbohydrate_g": 7,
            "sugars_g": 3,
            "fat_g": 1.5,
        },
        serving_size=Quantity(value=100, unit="ml"),
        gtin="8901234567890",
        fssai_license="12345678901234",
        allowed_claims=[],
    )


def injected_artwork(
    defect: int | None = None,
    *,
    quantity_y: float = 0.73,
    nutrition_height: float = 1.7,
    nutrition_values: dict[str, float] | None = None,
    bold_allergen: bool = True,
) -> ArtworkModel:
    nutrition = nutrition_values or {
        "energy": 46,
        "protein": 1,
        "carbohydrate": 7,
        "sugars": 3,
        "total_fat": 1.5,
    }
    quantity_text = "Net quantity: 500 ml"
    license_no: str | None = "12345678901234"
    claims: list[str] = []
    allergen_name = "oats"
    ingredient_items = ["water", "oats"]
    barcode_gtin = "8901234567890"
    barcode_valid = True
    veg_rgb = (0, 132, 61)
    if defect == 2:
        quantity_text = "Net quantity: 500 g"
    elif defect == 3:
        license_no = None
    elif defect == 4:
        nutrition_height = 0.85
    elif defect == 5:
        claims = ["Sugar Free"]
        nutrition["sugars"] = 2.1
    elif defect == 6:
        allergen_name = "soy"
        ingredient_items = ["water", "soy"]
        bold_allergen = False
    elif defect == 7:
        nutrition["energy"] = 60
    elif defect == 8:
        barcode_gtin = "8901235467890"
        barcode_valid = False
    elif defect == 9:
        veg_rgb = (146, 74, 34)

    quantity = (
        Quantity(value=500, unit="g")
        if defect == 2
        else Quantity(value=500, unit="ml")
    )
    nutrition_rows = [
        NutritionRow(
            nutrient=name,
            per_100=value,
            unit="kcal" if name == "energy" else "g",
        )
        for name, value in nutrition.items()
    ]
    statement = AllergenStatement(kind="contains", allergens=[allergen_name])
    fields = ExtractedFields(
        net_quantity=quantity,
        nutrition_per_100=nutrition,
        nutrition_rows=nutrition_rows,
        ingredients=ingredient_items,
        allergens=[allergen_name],
        allergen_statements=[statement],
        claims=claims,
        license_no=license_no,
        license_position="below" if license_no else None,
        gtin=barcode_gtin,
    )

    text = [
        _block(
            "T-QTY",
            quantity_text,
            x0=0.07,
            y0=quantity_y,
            x1=0.34,
            y1=quantity_y + 0.04,
            panel="front_pdp",
        ),
        _block(
            "T-ING-H",
            "Ingredients",
            x0=0.55,
            y0=0.20,
            x1=0.66,
            y1=0.23,
            panel="back",
        ),
        _block(
            "T-ING",
            ", ".join(ingredient_items),
            x0=0.55,
            y0=0.24,
            x1=0.70,
            y1=0.27,
            panel="back",
            bold=False,
        ),
        _block(
            "T-ALLERGEN-ING",
            allergen_name,
            x0=0.60,
            y0=0.24,
            x1=0.68,
            y1=0.27,
            panel="back",
            bold=bold_allergen,
        ),
        _block(
            "T-CONTAINS",
            f"Contains {allergen_name}",
            x0=0.55,
            y0=0.31,
            x1=0.70,
            y1=0.34,
            panel="back",
        ),
        _block(
            "T-NUTRITION",
            "NUTRITION INFORMATION",
            x0=0.55,
            y0=0.40,
            x1=0.78,
            y1=0.43,
            panel="back",
            height=nutrition_height,
        ),
    ]
    nutrition_labels = {
        "energy": "Energy Kcal",
        "protein": "Protein G",
        "carbohydrate": "Carbohydrate G",
        "sugars": "Sugars G",
        "total_fat": "Fat G",
    }
    for index, (name, value) in enumerate(nutrition.items()):
        text.append(
            _block(
                f"T-NUT-{index}",
                f"{nutrition_labels.get(name, name)}: {value:g}",
                x0=0.55,
                y0=0.45 + index * 0.04,
                x1=0.72,
                y1=0.48 + index * 0.04,
                panel="back",
                height=nutrition_height,
            )
        )
    if license_no is not None:
        text.append(
            _block(
                "T-LIC",
                f"Licence No. {license_no}",
                x0=0.55,
                y0=0.76,
                x1=0.78,
                y1=0.79,
                panel="back",
            )
        )
    for index, claim in enumerate(claims):
        text.append(
            _block(
                f"T-CLAIM-{index}",
                claim,
                x0=0.08,
                y0=0.60,
                x1=0.30,
                y1=0.64,
                panel="front_pdp",
            )
        )

    page = PageInfo(
        image_path="injected.png",
        dpi=300,
        width_mm=180,
        height_mm=120,
        mm_per_px=25.4 / 300,
    )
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
    fssai = VisualElement(
        id="E-FSSAI",
        kind="fssai_logo",
        bbox=BBox(page=1, x0=0.55, y0=0.68, x1=0.61, y1=0.75),
        panel="back",
        width_mm=10.8,
        height_mm=8.4,
        dominant_rgb=(18, 126, 135),
        detect_confidence=0.95,
        detect_methods=["vlm", "template"],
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
            detect_confidence=0.95,
            detect_methods=["vlm", "color"],
        ),
        fssai,
        VisualElement(
            id="E-BRAND",
            kind="brand_logo",
            bbox=BBox(page=1, x0=0.55, y0=0.50, x1=0.65, y1=0.57),
            panel="back",
            width_mm=18,
            height_mm=8,
            dominant_rgb=(18, 126, 135),
            detect_confidence=0.95,
            detect_methods=["template", "color"],
        ),
    ]
    barcode_bbox = BBox(page=1, x0=0.74, y0=0.50, x1=0.90, y1=0.65)
    barcodes = [
        BarcodeResult(
            gtin=barcode_gtin,
            format="EAN-13",
            bbox=barcode_bbox,
            width_mm=28.8,
            check_digit_valid=barcode_valid,
            confidence=0.98,
        )
    ]
    return ArtworkModel(
        pages=[page],
        panels=panels,
        text=text,
        elements=elements,
        barcodes=barcodes,
        fields=fields,
    )


def _rule(
    check_type: str,
    params: dict[str, Any],
    *,
    rule_id: str | None = None,
    markets: list[str] | None = None,
    applies_if: dict[str, Any] | None = None,
) -> Rule:
    identifier = rule_id or f"TEST-{check_type}"
    return Rule(
        id=identifier,
        title=identifier,
        category="test",
        severity="legal_mandatory",
        markets=markets or ["IN"],
        applies_if=applies_if,
        check=CheckSpec.model_validate({"type": check_type, **params}),
        source=SourceRef(doc="test", quote="Test rule requirement."),
    )


def _book(*rules: Rule) -> Rulebook:
    return Rulebook(
        rulebook="test",
        version="1",
        market="IN",
        rules=list(rules),
    )


def _llm_provider(verdict: str = "ok") -> LLMProvider:
    return LLMProvider(
        "mock",
        fixtures={
            "check_R-BR-001": {
                "verdict": verdict,
                "text_ids": [],
                "reasoning": "No unsupported health claim was identified.",
                "confidence": 0.95,
            },
            "check_TEST-llm_judgment": {
                "verdict": verdict,
                "text_ids": [],
                "reasoning": "The provided text was checked against the criterion.",
                "confidence": 0.95,
            },
        },
    )


def injected_spec_for_defect(defect: int | None) -> ProductSpec:
    spec = base_spec(allergens=["soy"] if defect == 6 else None)
    if defect == 5:
        spec.nutrition_per_100["sugars_g"] = 2.1
    elif defect == 7:
        spec.nutrition_per_100["energy_kcal"] = 60
    return spec


def _run(
    rule: Rule,
    artwork: ArtworkModel | None = None,
    spec: ProductSpec | None = None,
    *,
    provider: LLMProvider | None = None,
) -> CheckResult:
    result = run_checks(
        _book(rule),
        artwork or injected_artwork(),
        spec or base_spec(),
        provider=provider,
    )
    return result[0]


def test_required_text_passes_and_fails() -> None:
    rule = _rule("required_text", {"pattern": "Contains"})
    assert _run(rule).verdict == "pass"
    absent = injected_artwork().model_copy(
        update={"text": [block for block in injected_artwork().text if "Contains" not in block.text]}
    )
    assert _run(rule, absent).verdict == "fail"


def test_spec_match_passes_and_fails() -> None:
    rule = _rule("spec_match", {"field": "net_quantity", "mode": "unit_aware"})
    assert _run(rule).verdict == "pass"
    assert _run(rule, injected_artwork(defect=2)).verdict == "fail"
    converted = injected_artwork()
    converted.fields.net_quantity = Quantity(value=0.5, unit="l")
    assert _run(rule, converted).verdict == "pass"
    exact_rule = _rule("spec_match", {"field": "net_quantity", "mode": "exact"})
    assert _run(exact_rule, converted).verdict == "fail"


def test_numeric_consistency_passes_and_fails() -> None:
    rule = _rule("numeric_consistency", {"formula": "energy_kcal", "tol_pct": 10})
    assert _run(rule).verdict == "pass"
    assert _run(rule, injected_artwork(defect=7)).verdict == "fail"


def test_numeric_consistency_checks_sugars_and_serving_math() -> None:
    rule = _rule("numeric_consistency", {"tol_pct": 10})
    sugar_artwork = injected_artwork(
        nutrition_values={
            "energy": 46,
            "protein": 1,
            "carbohydrate": 7,
            "sugars": 8,
            "total_fat": 1.5,
        }
    )
    assert _run(rule, sugar_artwork).verdict == "fail"

    base = injected_artwork()
    base.fields.nutrition_rows = [
        NutritionRow(nutrient="energy", per_100=46, per_serving=30, unit="kcal")
    ]
    assert _run(rule, base).verdict == "fail"


def test_min_text_height_passes_and_fails() -> None:
    rule = _rule(
        "min_text_height",
        {
            "measure": "x_height",
            "targets": ["nutrition_table"],
            "panel": "front_pdp",
            "tiers_by_pdp_area_cm2": [{"max": 100, "min_mm": 1.0}],
        },
    )
    assert _run(rule).verdict == "pass"
    assert _run(rule, injected_artwork(defect=4)).verdict == "fail"


def test_zone_position_passes_and_fails() -> None:
    rule = _rule(
        "zone_position",
        {
            "target": "net_quantity",
            "panel": "front_pdp",
            "region": {"y_from": 0.70, "y_to": 1.0},
        },
    )
    assert _run(rule).verdict == "pass"
    assert _run(rule, injected_artwork(quantity_y=0.2)).verdict == "fail"


def test_symbol_rule_passes_and_fails() -> None:
    rule = _rule(
        "symbol_rule",
        {"kind": "veg_mark", "colour": {"hue": "green"}, "panels": ["front_pdp"]},
    )
    assert _run(rule).verdict == "pass"
    assert _run(rule, injected_artwork(defect=9)).verdict == "fail"


def test_symbol_rule_checks_physical_clear_space() -> None:
    rule = _rule("symbol_rule", {"kind": "veg_mark", "clear_space_mm": 1})
    assert _run(rule).verdict == "pass"
    crowded = injected_artwork()
    crowded.text.append(
        _block(
            "T-NEAR-VEG",
            "Near mark",
            x0=0.452,
            y0=0.33,
            x1=0.49,
            y1=0.35,
            panel="front_pdp",
        )
    )
    assert _run(rule, crowded).verdict == "fail"


def test_barcode_valid_passes_and_fails() -> None:
    rule = _rule(
        "barcode_valid",
        {"match_spec": True, "min_width_mm": 25},
        rule_id="R-BR-003",
    )
    assert _run(rule).verdict == "pass"
    assert _run(rule, injected_artwork(defect=8)).verdict == "fail"


def test_contrast_ratio_passes_and_fails() -> None:
    rule = _rule("contrast_ratio", {"min_ratio": 4.5, "targets": ["allergen_statement"]})
    assert _run(rule).verdict == "pass"
    artwork = injected_artwork()
    artwork.text = [
        block.model_copy(update={"color_rgb": (170, 170, 170)})
        if block.id == "T-CONTAINS"
        else block
        for block in artwork.text
    ]
    assert _run(rule, artwork).verdict == "fail"


def test_colour_match_passes_and_fails() -> None:
    rule = _rule(
        "colour_match",
        {"target": "logo_primary", "reference_hex": "#0E7C86", "max_de": 5},
    )
    assert _run(rule).verdict == "pass"
    artwork = injected_artwork()
    artwork.elements = [
        element.model_copy(update={"dominant_rgb": (220, 20, 30)})
        if element.kind == "brand_logo"
        else element
        for element in artwork.elements
    ]
    assert _run(rule, artwork).verdict == "fail"


def test_ciede2000_reference_values() -> None:
    from packguard.engine.checks.colour_match import delta_e_2000

    assert delta_e_2000((50, 2.6772, -79.7751), (50, 0, -82.7485)) == pytest.approx(
        2.0425, abs=0.0001
    )
    assert delta_e_2000((50, 0, 0), (50, 0, 0)) == pytest.approx(0)


def test_claim_gate_passes_and_fails() -> None:
    rule = _rule(
        "claim_gate",
        {
            "claims": [
                {"phrases": ["sugar free", "sugar-free"], "condition": "sugars_g_per_100 <= 0.5"}
            ]
        },
    )
    assert _run(rule).verdict == "pass"
    substantiated = injected_artwork()
    substantiated.fields.claims = ["Sugar Free"]
    substantiated.fields.nutrition_per_100["sugars"] = 0.4
    assert _run(rule, substantiated).verdict == "pass"
    assert _run(rule, injected_artwork(defect=5)).verdict == "fail"


def test_forbidden_phrase_passes_and_fails() -> None:
    rule = _rule("forbidden_phrase", {"phrases": ["cures", "doctor recommended"]})
    assert _run(rule).verdict == "pass"
    artwork = injected_artwork()
    artwork.text.append(
        _block(
            "T-FORBIDDEN",
            "Doctor recommended",
            x0=0.08,
            y0=0.60,
            x1=0.32,
            y1=0.64,
            panel="front_pdp",
        )
    )
    assert _run(rule, artwork).verdict == "fail"


def test_allergen_emphasis_passes_and_fails() -> None:
    rule = _rule(
        "allergen_emphasis",
        {"emphasis": "bold", "require_contains_statement": True},
    )
    assert _run(rule).verdict == "pass"
    synonym_artwork = injected_artwork(defect=6)
    synonym_artwork.fields.ingredients = ["water", "soya"]
    synonym_artwork.fields.allergen_statements = [
        AllergenStatement(kind="contains", allergens=["soya"])
    ]
    synonym_artwork.text = [
        block.model_copy(update={"text": "soya", "bold": True})
        if block.id == "T-ALLERGEN-ING"
        else block
        for block in synonym_artwork.text
    ]
    synonym_spec = base_spec(allergens=["soy"])
    assert _run(rule, synonym_artwork, synonym_spec).verdict == "pass"
    assert _run(rule, injected_artwork(defect=6), base_spec(allergens=["soy"])).verdict == "fail"


def test_cross_panel_consistency_passes_and_fails() -> None:
    rule = _rule("cross_panel_consistency", {"fields": ["net_quantity"]})
    assert _run(rule).verdict == "pass"
    artwork = injected_artwork()
    artwork.text.append(
        _block(
            "T-QTY-BACK",
            "Net quantity: 250 ml",
            x0=0.55,
            y0=0.82,
            x1=0.80,
            y1=0.86,
            panel="back",
        )
    )
    assert _run(rule, artwork).verdict == "fail"


def test_llm_judgment_passes_or_requests_review_never_fails() -> None:
    rule = _rule("llm_judgment", {"criterion": "Is the claim supported?"})
    assert _run(rule, provider=_llm_provider("ok")).verdict == "pass"
    review = _run(rule, provider=_llm_provider("possible_issue"))
    assert review.verdict == "needs_review"
    assert review.verdict != "fail"


def test_all_composite_check_passes_and_fails() -> None:
    rule = Rule(
        id="TEST-ALL",
        title="Composite",
        category="test",
        severity="legal_mandatory",
        markets=["IN"],
        check=CheckSpec.model_validate(
            {
                "all": [
                    {"type": "spec_match", "field": "net_quantity", "mode": "unit_aware"},
                    {"type": "required_text", "pattern": "Contains"},
                ]
            }
        ),
        source=SourceRef(doc="test", quote="All children must pass."),
    )
    assert _run(rule).verdict == "pass"
    assert _run(rule, injected_artwork(defect=2)).verdict == "fail"


@pytest.mark.parametrize(
    ("defect", "rule_id"),
    [
        (2, "R-IN-004"),
        (3, "R-IN-001"),
        (4, "R-IN-003"),
        (5, "R-IN-008"),
        (6, "R-IN-005"),
        (7, "R-IN-007"),
        (8, "R-BR-003"),
        (9, "R-IN-002"),
    ],
)
def test_section_9_defects_fail_the_expected_rule(defect: int, rule_id: str) -> None:
    rulebook = load_rulebook(ROOT / "data" / "rulebooks" / "in_fssai_demo.yaml")
    results = run_checks(
        rulebook,
        injected_artwork(defect),
        injected_spec_for_defect(defect),
        provider=_llm_provider(),
    )
    by_id = {result.rule_id: result for result in results}
    assert by_id[rule_id].verdict == "fail"
    assert all(
        result.verdict == "pass"
        for result in results
        if result.applicable and result.rule_id != rule_id
    )


def test_clean_artwork_passes_every_applicable_demo_rule() -> None:
    rulebooks = [
        load_rulebook(ROOT / "data" / "rulebooks" / "in_fssai_demo.yaml"),
        load_rulebook(ROOT / "data" / "rulebooks" / "us_fda_demo.yaml"),
        load_rulebook(ROOT / "data" / "rulebooks" / "company_brand_demo.yaml"),
    ]
    results = run_checks(
        rulebooks,
        injected_artwork(),
        base_spec(),
        provider=_llm_provider(),
    )
    assert results
    assert all(
        result.verdict == "pass"
        for result in results
        if result.applicable
    )
    skipped_us_rules = [
        result for result in results if result.verdict == "skipped"
    ]
    assert {result.rule_id for result in skipped_us_rules} == {"R-US-001", "R-US-002"}


def test_rulebook_merge_keeps_stricter_threshold_and_records_conflict() -> None:
    def book(name: str, version: str, minimum: float) -> Rulebook:
        rule = Rule(
            id=f"R-{name}",
            title="Minimum ingredient type height",
            category="typography",
            severity="legal_mandatory",
            markets=["IN"],
            check=CheckSpec.model_validate(
                {"type": "min_text_height", "target": "ingredients", "min_mm": minimum}
            ),
            source=SourceRef(doc=name, quote="Minimum height requirement."),
        )
        return Rulebook(rulebook=name, version=version, market="IN", rules=[rule])

    merged = merge_rulebooks([book("A", "1", 1.0), book("B", "1", 1.5)])
    assert len(merged.rules) == 1
    assert merged.rules[0].id == "R-B"
    assert merged.rules[0].check.model_extra is not None
    assert merged.rules[0].check.model_extra["min_mm"] == 1.5
    assert merged.notes[0].code == "RULE_CONFLICT"
    result = _run(merged.rules[0], injected_artwork())
    assert "RULE_CONFLICT" not in result.reason_codes
    merged_result = run_checks(merged, injected_artwork(), base_spec())[0]
    assert "RULE_CONFLICT" in merged_result.reason_codes


def test_runner_skips_market_and_applies_if_rules_with_reasons() -> None:
    market_rule = _rule(
        "required_text",
        {"pattern": "Contains"},
        rule_id="US-ONLY",
        markets=["US"],
    )
    conditional_rule = _rule(
        "required_text",
        {"pattern": "Contains"},
        rule_id="NOT-BEVERAGE",
        applies_if={"category": "snack"},
    )
    results = run_checks(
        _book(market_rule, conditional_rule),
        injected_artwork(),
        base_spec(),
    )
    assert [result.verdict for result in results] == ["skipped", "skipped"]
    assert all(result.skipped_reason for result in results)


def test_all_check_types_are_registered() -> None:
    expected = {
        "required_text",
        "spec_match",
        "numeric_consistency",
        "min_text_height",
        "zone_position",
        "symbol_rule",
        "barcode_valid",
        "contrast_ratio",
        "colour_match",
        "claim_gate",
        "forbidden_phrase",
        "allergen_emphasis",
        "cross_panel_consistency",
        "llm_judgment",
    }
    assert set(CHECK_REGISTRY) == expected


def test_pack_specs_validate_against_product_spec_model() -> None:
    for path in sorted((ROOT / "data" / "specs").glob("pack_*.yaml")):
        ProductSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def coverage_table() -> dict[str, dict[str, str]]:
    rulebook = load_rulebook(ROOT / "data" / "rulebooks" / "in_fssai_demo.yaml")
    packs = {"1": None, **{str(number): number for number in range(2, 10)}}
    table: dict[str, dict[str, str]] = {}
    for pack_number, defect in packs.items():
        results = run_checks(
            rulebook,
            injected_artwork(defect),
            injected_spec_for_defect(defect),
            provider=_llm_provider(),
        )
        table[pack_number] = {
            result.rule_id: result.verdict for result in results
        }
    return table
