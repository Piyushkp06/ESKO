from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml
from PIL import Image

from packguard.engine.registry import CheckResult, CheckVerdict
from packguard.engine.checks.llm_judgment import judgment_cache_key, judgment_prompt
from packguard.engine.runner import run_checks
from packguard.engine.triage import (
    ExtractionQuality,
    release_readiness,
    triage,
)
from packguard.evidence.explain import explain_finding
from packguard.llm.provider import LLMProvider
from packguard.models import (
    ArtworkModel,
    BBox,
    CheckSpec,
    PageInfo,
    ProductSpec,
    Quantity,
    Rule,
    SourceRef,
    TextBlock,
    Verdict,
)
from packguard.report.html_report import write_report
from packguard.rules.loader import load_rulebook
from packguard.rules.schema import Rulebook
from eval.synthetic import (
    build_artwork,
    expected_by_pack,
    quality_for_result,
    spec_for_pack,
)

ROOT = Path(__file__).resolve().parents[1]


def _rule(
    check_type: str = "required_text",
    *,
    params: dict | None = None,
    auto_fail_allowed: bool = True,
) -> Rule:
    return Rule(
        id="TEST-RULE",
        title="Test rule",
        category="test",
        severity="legal_mandatory",
        markets=["IN"],
        check=CheckSpec.model_validate({"type": check_type, **(params or {})}),
        source=SourceRef(doc="Test standard", clause="4.2", quote="The item is required."),
        why_it_matters="The requirement protects consumers.",
        fix_template="Correct the observed value.",
        auto_fail_allowed=auto_fail_allowed,
    )


def _check(
    verdict: CheckVerdict,
    *,
    check_type: str = "required_text",
    reason_codes: list[str] | None = None,
    confidence: float = 0.98,
    observed: dict | None = None,
    expected: dict | None = None,
    input_confidences: list[float] | None = None,
) -> CheckResult:
    return CheckResult(
        rule_id="TEST-RULE",
        check_type=check_type,
        verdict=verdict,
        reason_codes=reason_codes or [],
        confidence=confidence,
        input_confidences=input_confidences or [],
        observed=observed or {},
        expected=expected or {},
    )


@pytest.mark.parametrize(
    ("name", "check", "rule", "quality", "verdict", "reason"),
    [
        ("pass", _check("pass"), _rule(), ExtractionQuality(), Verdict.PASS, None),
        (
            "visual extraction unavailable",
            _check("pass", reason_codes=["VISUAL_EXTRACTION_UNAVAILABLE"]),
            _rule(),
            ExtractionQuality(),
            Verdict.REVIEW,
            "VISUAL_EXTRACTION_UNAVAILABLE",
        ),
        (
            "deterministic fail",
            _check("fail", check_type="spec_match"),
            _rule("spec_match"),
            ExtractionQuality(),
            Verdict.FAIL,
            None,
        ),
        (
            "low input confidence",
            _check("fail", input_confidences=[0.7]),
            _rule(),
            ExtractionQuality(),
            Verdict.REVIEW,
            "LOW_OCR_CONF",
        ),
        (
            "low applicability confidence",
            _check("fail"),
            _rule(),
            ExtractionQuality(rule_applicability_confidence=0.8),
            Verdict.REVIEW,
            "LOW_OCR_CONF",
        ),
        (
            "missing spec field",
            _check("needs_review", reason_codes=["MISSING_SPEC_FIELD"]),
            _rule("spec_match"),
            ExtractionQuality(),
            Verdict.REVIEW,
            "MISSING_SPEC_FIELD",
        ),
        (
            "subjective judgment",
            _check("pass", check_type="llm_judgment"),
            _rule("llm_judgment"),
            ExtractionQuality(),
            Verdict.REVIEW,
            "SUBJECTIVE_RULE",
        ),
        (
            "auto fail disabled",
            _check("fail", check_type="spec_match"),
            _rule("spec_match", auto_fail_allowed=False),
            ExtractionQuality(),
            Verdict.REVIEW,
            "SUBJECTIVE_RULE",
        ),
        (
            "conflicting sources",
            _check("pass"),
            _rule(),
            ExtractionQuality(conflicting_sources=True),
            Verdict.REVIEW,
            "CONFLICTING_SOURCES",
        ),
        (
            "rule conflict",
            _check("pass", reason_codes=["RULE_CONFLICT"]),
            _rule(),
            ExtractionQuality(),
            Verdict.REVIEW,
            "RULE_CONFLICT",
        ),
        (
            "complex background",
            _check("fail", check_type="contrast_ratio"),
            _rule("contrast_ratio"),
            ExtractionQuality(complex_background=True),
            Verdict.REVIEW,
            "COMPLEX_BACKGROUND",
        ),
        (
            "unknown physical scale",
            _check("fail", check_type="min_text_height"),
            _rule("min_text_height"),
            ExtractionQuality(physical_scale_known=False),
            Verdict.REVIEW,
            "NO_PHYSICAL_SCALE",
        ),
        (
            "absence verified",
            _check(
                "fail",
                reason_codes=["REQUIRED_TEXT_MISSING"],
                observed={"matches": []},
            ),
            _rule("required_text"),
            ExtractionQuality(absence_verification="absent_verified"),
            Verdict.FAIL,
            "ELEMENT_ABSENT_VERIFIED",
        ),
        (
            "absence unverified",
            _check(
                "fail",
                reason_codes=["REQUIRED_TEXT_MISSING"],
                observed={"matches": []},
            ),
            _rule("required_text"),
            ExtractionQuality(absence_verification="unverified"),
            Verdict.REVIEW,
            "ABSENCE_UNVERIFIED",
        ),
    ],
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_triage_branches(
    name: str,
    check: CheckResult,
    rule: Rule,
    quality: ExtractionQuality,
    verdict: Verdict,
    reason: str | None,
) -> None:
    del name
    result = triage(check, rule, quality)
    assert result.verdict == verdict
    if reason is not None:
        assert reason in result.reason_codes


@pytest.mark.parametrize(
    ("confidence", "verdict", "reason"),
    [
        (0.849, Verdict.REVIEW, "LOW_OCR_CONF"),
        (0.85, Verdict.FAIL, None),
    ],
)
def test_triage_confidence_fail_boundary(
    confidence: float,
    verdict: Verdict,
    reason: str | None,
) -> None:
    check = _check(
        "fail",
        check_type="spec_match",
        input_confidences=[confidence],
    )
    result = triage(check, _rule("spec_match"), ExtractionQuality())
    assert result.verdict == verdict
    if reason:
        assert reason in result.reason_codes


def test_triage_uses_minimum_of_all_input_confidences() -> None:
    check = _check(
        "fail",
        check_type="spec_match",
        input_confidences=[0.99, 0.84],
    )
    result = triage(
        check,
        _rule("spec_match"),
        ExtractionQuality(input_confidences=[0.93]),
    )

    assert result.confidence == 0.84
    assert result.verdict == Verdict.REVIEW
    assert "LOW_OCR_CONF" in result.reason_codes


def test_composite_with_subjective_child_cannot_auto_fail() -> None:
    rule = _rule("required_text")
    rule = rule.model_copy(
        update={
            "check": CheckSpec.model_validate(
                {
                    "all": [
                        {"type": "required_text", "pattern": "Contains"},
                        {"type": "llm_judgment", "criterion": "Review the claim."},
                    ]
                }
            )
        }
    )
    result = triage(_check("fail", check_type="all"), rule, ExtractionQuality())
    assert result.verdict == Verdict.REVIEW
    assert "SUBJECTIVE_RULE" in result.reason_codes


@pytest.mark.parametrize(
    ("height", "method", "verdict", "reason"),
    [
        (0.89, "pixel_measure", Verdict.FAIL, None),
        (0.90, "pixel_measure", Verdict.REVIEW, "NEAR_THRESHOLD"),
        (1.09, "pixel_measure", Verdict.REVIEW, "NEAR_THRESHOLD"),
        (1.10, "pixel_measure", Verdict.PASS, None),
        (0.79, "estimate", Verdict.FAIL, None),
        (0.80, "estimate", Verdict.REVIEW, "NEAR_THRESHOLD"),
        (1.19, "estimate", Verdict.REVIEW, "NEAR_THRESHOLD"),
        (1.20, "estimate", Verdict.PASS, None),
    ],
)
def test_triage_numeric_margin_bands(
    height: float,
    method: str,
    verdict: Verdict,
    reason: str | None,
) -> None:
    check = _check(
        "fail" if height < 1 else "pass",
        check_type="min_text_height",
        observed={
            "measurements": [
                {"height_mm": height, "height_method": method, "text": "Nutrition"}
            ]
        },
        expected={"min_mm": 1.0},
    )
    result = triage(check, _rule("min_text_height"), ExtractionQuality())
    assert result.verdict == verdict
    if reason:
        assert reason in result.reason_codes


@pytest.mark.parametrize(
    ("observed", "verdict", "reason"),
    [
        (0.51, Verdict.REVIEW, "NEAR_THRESHOLD"),
        (0.60, Verdict.FAIL, None),
        (0.40, Verdict.PASS, None),
    ],
)
def test_triage_maximum_threshold_margin(
    observed: float,
    verdict: Verdict,
    reason: str | None,
) -> None:
    check = _check(
        "fail" if observed > 0.5 else "pass",
        check_type="claim_gate",
        observed={
            "claims": [
                {
                    "condition": "sugars_g_per_100 <= 0.5",
                    "observed": observed,
                    "expected": 0.5,
                    "pass": observed <= 0.5,
                }
            ]
        },
    )
    result = triage(check, _rule("claim_gate"), ExtractionQuality())
    assert result.verdict == verdict
    if reason:
        assert reason in result.reason_codes


def test_numeric_margins_do_not_hide_categorical_barcode_failure() -> None:
    check = _check(
        "fail",
        check_type="barcode_valid",
        observed={
            "barcodes": [
                {
                    "gtin": "8901235467890",
                    "check_digit_valid": False,
                    "matches_spec": False,
                    "width_mm": 28.8,
                }
            ]
        },
        expected={"min_width_mm": 25},
    )
    assert triage(check, _rule("barcode_valid"), ExtractionQuality()).verdict == Verdict.FAIL


def test_release_readiness_states() -> None:
    assert release_readiness([Verdict.PASS]) == "READY"
    assert release_readiness([Verdict.PASS, Verdict.REVIEW]) == "READY_PENDING_REVIEW"
    assert release_readiness([Verdict.REVIEW, Verdict.FAIL]) == "NOT_READY"


def test_number_guardrail_rejects_invented_value() -> None:
    rule = _rule()
    provider = LLMProvider(
        "mock",
        fixtures={
            "explain_TEST-RULE": {
                "why_it_matters": "The declared amount is 500 ml and supports consumers.",
                "fix": "Change the declaration to 900 ml.",
            }
        },
    )
    check = _check(
        "fail",
        observed={"quantity": "500 ml"},
        expected={"quantity": "500 ml"},
    )
    why, fix = explain_finding(
        rule,
        check,
        ProductSpec(
            sku="SKU-1",
            name="Sample",
            market="IN",
            category="food",
            net_quantity=Quantity(value=500, unit="ml"),
        ),
        provider=provider,
        polish=True,
    )
    assert why == rule.why_it_matters
    assert fix == rule.fix_template


def test_explanation_templates_resolve_nested_values() -> None:
    rule = _rule().model_copy(
        update={
            "fix_template": (
                "Increase the x-height to {expected.min_mm} mm and print "
                "licence {spec.fssai_license}."
            )
        }
    )
    check = _check("fail", expected={"min_mm": 1.5})
    spec = ProductSpec(
        sku="SKU-1",
        name="Sample",
        market="IN",
        category="food",
        net_quantity=Quantity(value=500, unit="ml"),
        fssai_license="12345678901234",
    )

    _, fix = explain_finding(rule, check, spec)

    assert fix == (
        "Increase the x-height to 1.5 mm and print licence 12345678901234."
    )


def test_report_findings_have_bbox_values_and_rule_citation(tmp_path: Path) -> None:
    page_path = tmp_path / "source.png"
    Image.new("RGB", (200, 120), "white").save(page_path)
    artwork = ArtworkModel(
        pages=[
            PageInfo(
                image_path=str(page_path),
                width_mm=20,
                height_mm=12,
                mm_per_px=0.1,
            )
        ],
        text=[],
    )
    rule = _rule()
    result = _check("pass", observed={"seen": "yes"}, expected={"required": "yes"})
    triage_result = triage(result, rule, ExtractionQuality())
    rulebook = Rulebook(
        rulebook="test",
        version="1",
        market="IN",
        rules=[rule],
    )
    report = write_report(
        artwork,
        ProductSpec(
            sku="SKU-1",
            name="Sample",
            market="IN",
            category="food",
            net_quantity=Quantity(value=500, unit="ml"),
        ),
        rulebook,
        [(result, rule, triage_result)],
        tmp_path / "report",
        timestamp="2026-01-01T00:00:00+00:00",
    )
    finding = report["findings"][0]
    assert finding["bbox"]
    assert finding["observed"]
    assert finding["expected"]
    assert finding["rule_citation"]["doc"]
    assert finding["rule_citation"]["quote"]
    assert finding["explanation"]
    assert finding["fix"]
    assert finding["evidence"]
    for evidence in finding["evidence"]:
        assert evidence["bbox"]
        assert evidence["crop_path"]
        assert (tmp_path / "report" / evidence["crop_path"]).is_file()
    html = (tmp_path / "report" / "report.html").read_text(encoding="utf-8")
    assert "Rules are user-supplied; demo thresholds are illustrative." in html
    assert (tmp_path / "report" / "report.html").is_file()
    assert (tmp_path / "report" / "annotated" / "page_1.png").is_file()


def test_nutrition_findings_use_nutrition_text_evidence(tmp_path: Path) -> None:
    page_path = tmp_path / "source.png"
    Image.new("RGB", (200, 120), "white").save(page_path)
    quantity_bbox = BBox(page=1, x0=0.05, y0=0.75, x1=0.35, y1=0.8)
    energy_bbox = BBox(page=1, x0=0.55, y0=0.2, x1=0.9, y1=0.25)
    artwork = ArtworkModel(
        pages=[
            PageInfo(
                image_path=str(page_path),
                width_mm=20,
                height_mm=12,
                mm_per_px=0.1,
            )
        ],
        text=[
            TextBlock(
                id="quantity",
                text="Net quantity: 500 g",
                bbox=quantity_bbox,
                height_method="pixel_measure",
                confidence=0.99,
                source="vector",
            ),
            TextBlock(
                id="energy",
                text="Energy Kcal: 46",
                bbox=energy_bbox,
                height_method="pixel_measure",
                confidence=0.99,
                source="vector",
            ),
        ],
    )
    spec = ProductSpec(
        sku="SKU-1",
        name="Sample",
        market="IN",
        category="food",
        net_quantity=Quantity(value=500, unit="ml"),
    )
    spec_rule = _rule(
        "spec_match",
        params={"field": "nutrition_per_100"},
    ).model_copy(update={"id": "NUTRITION-SPEC"})
    numeric_rule = _rule(
        "numeric_consistency",
        params={"formula": "energy_kcal"},
    ).model_copy(update={"id": "NUTRITION-MATH"})
    results = [
        _check(
            "fail",
            check_type="spec_match",
            observed={"nutrition_per_100": {"energy": 46.0}},
            expected={"nutrition_per_100": {"energy": 45.0}},
        ),
        _check(
            "fail",
            check_type="numeric_consistency",
            observed={"checks": [{"check": "energy_kcal", "observed": 46.0}]},
            expected={"tol_pct": 10},
        ),
    ]
    rules = [spec_rule, numeric_rule]
    book = Rulebook(rulebook="test", version="1", market="IN", rules=rules)

    report = write_report(
        artwork,
        spec,
        book,
        [
            (result, rule, triage(result, rule, ExtractionQuality()))
            for result, rule in zip(results, rules, strict=True)
        ],
        tmp_path / "report",
        timestamp="2026-01-01T00:00:00+00:00",
    )

    evidence_by_rule = {item["rule_id"]: item["bbox"] for item in report["findings"]}
    assert evidence_by_rule["NUTRITION-SPEC"] == energy_bbox.model_dump()
    assert evidence_by_rule["NUTRITION-MATH"] == energy_bbox.model_dump()


def test_cache_report_json_is_identical_except_timestamp(tmp_path: Path) -> None:
    page_path = tmp_path / "source.png"
    Image.new("RGB", (200, 120), "white").save(page_path)
    artwork = ArtworkModel(
        pages=[
            PageInfo(
                image_path=str(page_path),
                width_mm=20,
                height_mm=12,
                mm_per_px=0.1,
            )
        ]
    )
    rule = _rule("llm_judgment", params={"criterion": "Review this statement."})
    rule = rule.model_copy(update={"id": "R-CACHE"})
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    spec = ProductSpec(
        sku="SKU-1",
        name="Sample",
        market="IN",
        category="food",
        net_quantity=Quantity(value=500, unit="ml"),
    )
    cache_key = judgment_cache_key(rule, judgment_prompt(rule, artwork, spec))
    (cache_dir / f"{cache_key}.json").write_text(
        json.dumps(
            {
                "verdict": "ok",
                "text_ids": [],
                "reasoning": "No issue was identified in the supplied text.",
                "confidence": 0.95,
            }
        ),
        encoding="utf-8",
    )
    provider = LLMProvider("cache", cache_dir=cache_dir)
    rulebook = Rulebook(rulebook="cache", version="1", market="IN", rules=[rule])
    outputs = []
    for folder in ("first", "second"):
        raw_result = run_checks(rulebook, artwork, spec, provider=provider)[0]
        triage_result = triage(raw_result, rule, ExtractionQuality())
        write_report(
            artwork,
            spec,
            rulebook,
            [(raw_result, rule, triage_result)],
            tmp_path / folder,
        )
        raw_json = (tmp_path / folder / "report.json").read_text(encoding="utf-8")
        outputs.append(
            re.sub(
                r'("timestamp": )"[^"]+"',
                r'\1"<TIMESTAMP>"',
                raw_json,
            )
        )
    assert outputs[0] == outputs[1]


def test_bait_packs_never_triage_to_fail() -> None:
    base = ProductSpec.model_validate(
        yaml.safe_load((ROOT / "data" / "specs" / "demo.yaml").read_text(encoding="utf-8"))
    )
    rulebooks = [
        load_rulebook(ROOT / "data" / "rulebooks" / "in_fssai_demo.yaml"),
        load_rulebook(ROOT / "data" / "rulebooks" / "company_brand_demo.yaml"),
    ]
    provider = LLMProvider(
        "mock",
        fixtures={
            "check_R-BR-001": {
                "verdict": "ok",
                "text_ids": [],
                "reasoning": "No unsupported health or medical claim was identified.",
                "confidence": 0.95,
            }
        },
    )
    page = PageInfo(
        image_path="unused.png",
        dpi=300,
        width_mm=180,
        height_mm=120,
        mm_per_px=25.4 / 300,
    )
    for pack_number in (1, 10, 11, 12, 13):
        spec = spec_for_pack(pack_number, base)
        artwork = build_artwork(pack_number, spec, page)
        results = run_checks(rulebooks, artwork, spec, provider=provider)
        rule_by_id = {
            rule.id: rule
            for book in rulebooks
            for rule in book.rules
        }
        verdicts = [
            triage(
                result,
                rule_by_id[result.rule_id],
                quality_for_result(pack_number, result),
            ).verdict
            for result in results
            if result.verdict != "skipped"
        ]
        assert Verdict.FAIL not in verdicts
    assert expected_by_pack()[10]["R-IN-003"] == "needs_review"
