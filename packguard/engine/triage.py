from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal, Sequence

from pydantic import BaseModel, Field

from packguard.config import DEFAULT_FAIL_CONFIDENCE_MIN
from packguard.engine.registry import CheckResult
from packguard.models import CheckSpec, Rule, Verdict

AbsenceStatus = Literal["present", "absent_verified", "unverified"]
Readiness = Literal["NOT_READY", "READY_PENDING_REVIEW", "READY"]


@dataclass(frozen=True)
class TriageMargins:
    fail: float = 0.90
    pass_: float = 1.10
    estimate_fail: float = 0.80
    estimate_pass: float = 1.20
    confidence_fail_min: float = DEFAULT_FAIL_CONFIDENCE_MIN

    @classmethod
    def from_env(cls) -> TriageMargins:
        return cls(
            fail=float(os.getenv("TRIAGE_MARGIN_FAIL", "0.90")),
            pass_=float(os.getenv("TRIAGE_MARGIN_PASS", "1.10")),
            estimate_fail=float(os.getenv("TRIAGE_MARGIN_ESTIMATE_FAIL", "0.80")),
            estimate_pass=float(os.getenv("TRIAGE_MARGIN_ESTIMATE_PASS", "1.20")),
            confidence_fail_min=float(
                os.getenv("CONF_FAIL_MIN", str(DEFAULT_FAIL_CONFIDENCE_MIN))
            ),
        )


class ExtractionQuality(BaseModel):
    input_confidences: list[float] = Field(default_factory=list)
    rule_applicability_confidence: float = Field(default=1.0, ge=0, le=1)
    absence_verification: AbsenceStatus | None = None
    height_method: Literal["vector_metrics", "pixel_measure", "estimate"] | None = None
    physical_scale_known: bool | None = None
    complex_background: bool = False
    conflicting_sources: bool = False
    margins: TriageMargins = Field(default_factory=TriageMargins.from_env)


class TriageResult(BaseModel):
    verdict: Verdict
    confidence: float = Field(ge=0, le=1)
    reason_codes: list[str] = Field(default_factory=list)


def _classify_ratio(
    ratio: float,
    method: str,
    margins: TriageMargins,
) -> Verdict:
    estimated = method == "estimate"
    fail_margin = margins.estimate_fail if estimated else margins.fail
    pass_margin = margins.estimate_pass if estimated else margins.pass_
    if ratio < fail_margin:
        return Verdict.FAIL
    if ratio < pass_margin:
        return Verdict.REVIEW
    return Verdict.PASS


def _numeric_outcome(
    result: CheckResult,
    quality: ExtractionQuality,
) -> tuple[Verdict | None, bool]:
    ratios: list[tuple[float, str]] = []
    method = quality.height_method or "pixel_measure"
    if result.check_type == "min_text_height":
        minimum = result.expected.get("min_mm")
        measurements = result.observed.get("measurements")
        if not isinstance(minimum, (int, float)) or not isinstance(measurements, list):
            return None, False
        for measurement in measurements:
            if not isinstance(measurement, dict):
                continue
            height = measurement.get("height_mm")
            if isinstance(height, (int, float)) and float(minimum) > 0:
                ratios.append(
                    (
                        float(height) / float(minimum),
                        str(measurement.get("height_method") or method),
                    )
                )
    elif result.check_type == "claim_gate":
        for claim in result.observed.get("claims", []):
            if not isinstance(claim, dict):
                continue
            observed = claim.get("observed")
            expected = claim.get("expected")
            condition = str(claim.get("condition", ""))
            if not isinstance(observed, (int, float)) or not isinstance(
                expected, (int, float)
            ):
                continue
            if "<" in condition and observed > 0:
                ratios.append((float(expected) / float(observed), method))
            elif ">" in condition and expected > 0:
                ratios.append((float(observed) / float(expected), method))
    elif result.check_type == "numeric_consistency":
        tolerance = result.expected.get("tol_pct")
        if isinstance(tolerance, (int, float)):
            for check in result.observed.get("checks", []):
                if not isinstance(check, dict):
                    continue
                difference = check.get("difference_pct")
                if isinstance(difference, (int, float)):
                    ratio = (
                        float("inf")
                        if float(difference) == 0
                        else float(tolerance) / float(difference)
                    )
                    ratios.append((ratio, method))
                elif isinstance(check.get("observed"), (int, float)):
                    expected = check.get("expected")
                    if isinstance(expected, dict):
                        expected = expected.get("maximum")
                        observed = float(check["observed"])
                        if isinstance(expected, (int, float)) and observed > 0:
                            ratios.append((float(expected) / observed, method))
    elif result.check_type == "barcode_valid":
        minimum = result.expected.get("min_width_mm")
        if isinstance(minimum, (int, float)) and float(minimum) > 0:
            barcodes = result.observed.get("barcodes", [])
            if any(
                isinstance(barcode, dict)
                and (
                    not barcode.get("check_digit_valid", False)
                    or not barcode.get("matches_spec", False)
                )
                for barcode in barcodes
            ):
                return None, False
            for barcode in barcodes:
                if isinstance(barcode, dict) and isinstance(
                    barcode.get("width_mm"), (int, float)
                ):
                    ratios.append((float(barcode["width_mm"]) / float(minimum), method))

    if not ratios:
        return None, False
    verdicts = [
        _classify_ratio(ratio, height_method, quality.margins)
        for ratio, height_method in ratios
    ]
    if Verdict.FAIL in verdicts:
        return Verdict.FAIL, False
    if Verdict.REVIEW in verdicts:
        return Verdict.REVIEW, True
    return Verdict.PASS, False


def _missing_item(result: CheckResult) -> bool:
    if result.check_type == "required_text":
        return not result.observed.get("matches")
    if result.check_type == "symbol_rule":
        elements = result.observed.get("elements", [])
        if not elements:
            return True
        adjacent_required = result.expected.get("adjacent_text")
        return bool(adjacent_required) and any(
            not isinstance(item, dict)
            or not isinstance(item.get("element"), dict)
            or not item["element"].get("adjacent_text")
            for item in elements
        )
    if result.check_type == "barcode_valid":
        return not result.observed.get("barcodes")
    return False


def _deterministic(check: CheckSpec) -> bool:
    if check.all is not None:
        return all(_deterministic(child) for child in check.all)
    return check.type != "llm_judgment"


def triage(
    check_result: CheckResult,
    rule: Rule,
    extraction_quality: ExtractionQuality,
) -> TriageResult:
    """Apply the false-alarm firewall to one raw check result."""
    confidence_values = (
        check_result.input_confidences + extraction_quality.input_confidences
    )
    if not confidence_values:
        confidence_values.append(check_result.confidence)
    confidence_values.append(extraction_quality.rule_applicability_confidence)
    confidence = min(confidence_values)
    reasons = list(dict.fromkeys(check_result.reason_codes))

    def review(reason: str) -> TriageResult:
        if reason not in reasons:
            reasons.append(reason)
        return TriageResult(
            verdict=Verdict.REVIEW,
            confidence=confidence,
            reason_codes=reasons,
        )

    if check_result.check_type == "llm_judgment":
        return review("SUBJECTIVE_RULE")
    if check_result.verdict == "skipped":
        return review("RULE_NOT_APPLICABLE")
    if check_result.reason_codes and "MISSING_SPEC_FIELD" in check_result.reason_codes:
        return review("MISSING_SPEC_FIELD")
    if "RULE_CONFLICT" in check_result.reason_codes:
        return review("RULE_CONFLICT")
    if extraction_quality.conflicting_sources or "CONFLICTING_SOURCES" in reasons:
        return review("CONFLICTING_SOURCES")
    if extraction_quality.complex_background or "COMPLEX_BACKGROUND" in reasons:
        return review("COMPLEX_BACKGROUND")
    if extraction_quality.physical_scale_known is False or "NO_PHYSICAL_SCALE" in reasons:
        return review("NO_PHYSICAL_SCALE")
    if confidence < extraction_quality.margins.confidence_fail_min:
        return review("LOW_OCR_CONF")
    if (
        check_result.verdict == "pass"
        and "VISUAL_EXTRACTION_UNAVAILABLE" in reasons
    ):
        return review("VISUAL_EXTRACTION_UNAVAILABLE")

    numeric_verdict, near_threshold = _numeric_outcome(
        check_result, extraction_quality
    )
    if near_threshold:
        if "NEAR_THRESHOLD" not in reasons:
            reasons.append("NEAR_THRESHOLD")
        return TriageResult(
            verdict=Verdict.REVIEW,
            confidence=confidence,
            reason_codes=reasons,
        )
    if numeric_verdict == Verdict.PASS and check_result.verdict == "pass":
        return TriageResult(
            verdict=Verdict.PASS,
            confidence=confidence,
            reason_codes=reasons,
        )

    if check_result.verdict == "pass" and numeric_verdict != Verdict.FAIL:
        return TriageResult(
            verdict=Verdict.PASS,
            confidence=confidence,
            reason_codes=reasons,
        )
    if check_result.verdict == "needs_review":
        return TriageResult(
            verdict=Verdict.REVIEW,
            confidence=confidence,
            reason_codes=reasons,
        )

    absence_required = _missing_item(check_result)
    if absence_required:
        if extraction_quality.absence_verification != "absent_verified":
            return review("ABSENCE_UNVERIFIED")
        if "ELEMENT_ABSENT_VERIFIED" not in reasons:
            reasons.append("ELEMENT_ABSENT_VERIFIED")

    deterministic = _deterministic(rule.check)
    if not rule.auto_fail_allowed or not deterministic:
        return review("SUBJECTIVE_RULE")
    if confidence < extraction_quality.margins.confidence_fail_min:
        return review("LOW_OCR_CONF")
    return TriageResult(
        verdict=Verdict.FAIL,
        confidence=confidence,
        reason_codes=reasons,
    )


def release_readiness(verdicts: Sequence[Verdict]) -> Readiness:
    if Verdict.FAIL in verdicts:
        return "NOT_READY"
    if Verdict.REVIEW in verdicts:
        return "READY_PENDING_REVIEW"
    return "READY"
