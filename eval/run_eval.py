from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from packguard.engine.registry import CheckResult
from packguard.engine.runner import run_checks
from packguard.engine.triage import TriageResult, triage
from eval.synthetic import (
    build_artwork,
    expected_by_pack,
    quality_for_result,
    spec_for_pack,
)
from packguard.ingest.pdf_loader import load_pdf
from packguard.llm.provider import LLMProvider
from packguard.models import ProductSpec, Rule
from packguard.report.html_report import write_report
from packguard.rules.loader import load_rulebook, merge_rulebooks
from packguard.rules.schema import Rulebook


def _provider() -> LLMProvider:
    return LLMProvider("cache", cache_dir=ROOT / "tests" / "fixtures" / "llm_cache")


def _load_base_spec() -> ProductSpec:
    raw = yaml.safe_load(
        (ROOT / "data" / "specs" / "demo.yaml").read_text(encoding="utf-8")
    )
    return ProductSpec.model_validate(raw)


def _run_pack(
    pack_number: int,
    truth: dict[str, Any],
    base_spec: ProductSpec,
    rulebook: Rulebook,
    provider: LLMProvider,
    run_root: Path,
) -> tuple[dict[str, Any], list[tuple[CheckResult, Rule, TriageResult | None]]]:
    pack_name = str(truth["pack"])
    pdf_path = run_root / "generated" / str(truth["artwork"])
    report_dir = run_root / pack_name
    rendered = load_pdf(pdf_path, report_dir / "source_pages", dpi=300)
    spec = spec_for_pack(pack_number, base_spec)
    artwork = build_artwork(pack_number, spec, rendered.pages[0])
    results = run_checks(rulebook, artwork, spec, provider=provider)
    rules = {rule.id: rule for rule in rulebook.rules}
    report_results: list[tuple[CheckResult, Rule, TriageResult | None]] = []
    for result in results:
        rule = rules[result.rule_id]
        triage_result = (
            None
            if result.verdict == "skipped"
            else triage(result, rule, quality_for_result(pack_number, result))
        )
        report_results.append((result, rule, triage_result))
    report = write_report(
        artwork,
        spec,
        rulebook,
        report_results,
        report_dir,
        provider=provider,
    )
    return report, report_results


def _check_targets(
    report: dict[str, Any],
    report_results: list[tuple[CheckResult, Rule, TriageResult | None]],
    expected: dict[str, str],
) -> list[str]:
    actual = {
        result.rule_id: triage_result.verdict.value
        for result, _, triage_result in report_results
        if triage_result is not None
    }
    misses = []
    for rule_id, verdict in expected.items():
        if rule_id == "all":
            continue
        if actual.get(rule_id) != verdict:
            misses.append(
                f"{report['sku']} {rule_id}: expected {verdict}, got {actual.get(rule_id)}"
            )
    return misses


def _normalized_report_json(path: Path) -> str:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.pop("timestamp", None)
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def _percentage(numerator: int, denominator: int) -> float:
    return 100.0 * numerator / denominator if denominator else 100.0


def run_evaluation() -> tuple[list[tuple[str, str, str, bool]], Path]:
    run_root = ROOT / "runs" / "p7"
    generated = run_root / "generated"
    ground_truth = ROOT / "tests" / "ground_truth"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "make_synthetic_artwork.py"),
            "--spec",
            str(ROOT / "data" / "specs" / "demo.yaml"),
            "--output",
            str(generated),
            "--ground-truth-dir",
            str(ground_truth),
        ],
        check=True,
        cwd=ROOT,
    )

    books = [
        load_rulebook(ROOT / "data" / "rulebooks" / "in_fssai_demo.yaml"),
        load_rulebook(ROOT / "data" / "rulebooks" / "us_fda_demo.yaml"),
        load_rulebook(ROOT / "data" / "rulebooks" / "company_brand_demo.yaml"),
    ]
    rulebook = merge_rulebooks(books)
    base_spec = _load_base_spec()
    expected = expected_by_pack()
    provider = _provider()
    reports: dict[int, dict[str, Any]] = {}
    pack_results: dict[int, list[tuple[CheckResult, Rule, TriageResult | None]]] = {}
    misses: list[str] = []
    ground_truth_by_pack: dict[int, dict[str, Any]] = {}
    for pack_number in range(1, 17):
        truth_path = next(
            ground_truth.glob(f"pack_{pack_number:02d}_*.json"),
            None,
        )
        if truth_path is None:
            raise FileNotFoundError(f"Ground truth is missing for pack {pack_number}")
        truth = json.loads(truth_path.read_text(encoding="utf-8"))
        ground_truth_by_pack[pack_number] = truth
        report, results = _run_pack(
            pack_number,
            truth,
            base_spec,
            rulebook,
            provider,
            run_root,
        )
        reports[pack_number] = report
        pack_results[pack_number] = results
        expected_verdicts = truth.get("expected", {})
        misses.extend(_check_targets(report, results, expected_verdicts))

    fail_count = sum(report["counts"]["fail"] for report in reports.values())
    true_fail_count = sum(
        1
        for pack_number, truth in ground_truth_by_pack.items()
        if truth.get("classification") == "defect"
        for rule_id, verdict in expected[pack_number].items()
        if verdict == "fail"
        and any(
            finding["rule_id"] == rule_id and finding["verdict"] == "fail"
            for finding in reports[pack_number]["findings"]
        )
    )
    false_fail_count = sum(
        1
        for pack_number, report in reports.items()
        for finding in report["findings"]
        if finding["verdict"] == "fail"
        and expected[pack_number].get(finding["rule_id"], "pass")
        in {"pass", "needs_review"}
    )
    clean_false_fails = reports[1]["counts"]["fail"]
    total_checks = sum(
        1
        for pack_number in reports
        for result, _, _ in pack_results[pack_number]
        if result.applicable
    )
    expected_defects = [
        (pack_number, rule_id)
        for pack_number, truth in ground_truth_by_pack.items()
        if truth.get("classification") == "defect"
        for rule_id, verdict in expected[pack_number].items()
        if verdict in {"fail", "needs_review"}
    ]
    detected_defects = sum(
        1
        for pack_number, rule_id in expected_defects
        if any(
            finding["rule_id"] == rule_id
            and finding["verdict"] in {"fail", "needs_review"}
            for finding in reports[pack_number]["findings"]
        )
    )
    expected_failures = [
        (pack_number, rule_id)
        for pack_number, truth in ground_truth_by_pack.items()
        if truth.get("classification") == "defect"
        for rule_id, verdict in expected[pack_number].items()
        if verdict == "fail"
    ]
    reported_defects_as_fail = sum(
        1
        for pack_number, rule_id in expected_failures
        if any(
            finding["rule_id"] == rule_id and finding["verdict"] == "fail"
            for finding in reports[pack_number]["findings"]
        )
    )
    total_reviews = sum(report["counts"]["review"] for report in reports.values())
    findings = [
        finding
        for report in reports.values()
        for finding in report["findings"]
    ]
    complete_evidence = sum(
        bool(
            finding.get("bbox")
            and finding.get("observed") is not None
            and finding.get("expected") is not None
            and finding.get("rule_citation", {}).get("doc")
            and finding.get("rule_citation", {}).get("quote")
        )
        for finding in findings
    )

    first_report = run_root / str(
        json.loads(
            next(ground_truth.glob("pack_01_*.json")).read_text(encoding="utf-8")
        )["pack"]
    ) / "report.json"
    first_report_payload = _normalized_report_json(first_report)
    clean_truth = json.loads(
        next(ground_truth.glob("pack_01_*.json")).read_text(encoding="utf-8")
    )
    _run_pack(1, clean_truth, base_spec, rulebook, provider, run_root)
    deterministic = first_report_payload == _normalized_report_json(first_report)

    false_fail_rate = _percentage(false_fail_count, total_checks)
    defect_recall = _percentage(detected_defects, len(expected_defects))
    fail_recall = _percentage(reported_defects_as_fail, len(expected_failures))
    fail_precision = _percentage(true_fail_count, fail_count)
    review_load = _percentage(total_reviews, total_checks)
    evidence_completeness = _percentage(complete_evidence, len(findings))

    metrics = [
        (
            "False-FAIL rate (overall)",
            f"{false_fail_rate:.2f}% (pack 1 FAILs: {clean_false_fails})",
            "0 on clean pack; <= 2%",
            clean_false_fails == 0 and false_fail_rate <= 2.0,
        ),
        (
            "Defect recall",
            f"{defect_recall:.2f}%",
            ">= 95%",
            defect_recall >= 95.0,
        ),
        (
            "FAIL recall",
            f"{fail_recall:.2f}%",
            ">= 85%",
            fail_recall >= 85.0,
        ),
        (
            "FAIL precision",
            f"{fail_precision:.2f}%",
            ">= 95%",
            fail_precision >= 95.0,
        ),
        (
            "Review load",
            f"{review_load:.2f}%",
            "<= 25%",
            review_load <= 25.0,
        ),
        (
            "Evidence completeness",
            f"{evidence_completeness:.2f}%",
            "100%",
            evidence_completeness == 100.0,
        ),
        (
            "Determinism",
            "100%" if deterministic else "0%",
            "100%",
            deterministic,
        ),
    ]
    if misses:
        metrics.append(("Ground-truth checks", f"{len(misses)} misses", "0 misses", False))
        for miss in misses:
            print(f"MISS: {miss}")
    return metrics, run_root / "pack_01_clean" / "report.html"


def main() -> int:
    metrics, report_path = run_evaluation()
    columns = ("Metric", "Result", "Target", "Status")
    widths = (31, 42, 31, 8)
    row_format = " | ".join(f"{{:<{width}}}" for width in widths)
    print(row_format.format(*columns))
    print("-+-".join("-" * width for width in widths))
    for metric, result, target, passed in metrics:
        print(
            row_format.format(
                metric,
                result,
                target,
                "PASS" if passed else "FAIL",
            )
        )
    print(f"\nPack 1 HTML report: {report_path}")
    return 0 if all(item[3] for item in metrics) else 1


if __name__ == "__main__":
    raise SystemExit(main())
