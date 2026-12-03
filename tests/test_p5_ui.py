from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import pytest
import yaml
from streamlit.testing.v1 import AppTest

from packguard.llm.groq_adapter import groq_is_configured
from packguard.models import ProductSpec
from packguard.rules.loader import load_rulebook, merge_rulebooks
from packguard.ui import service
from packguard.ui.app import (
    _REGULATIONS,
    _live_cache_default,
    _read_regulation,
)
from packguard.ui.service import (
    AnalysisState,
    load_analysis_state,
    load_human_decisions,
    rerun_rule,
    rule_thresholds,
    run_analysis,
    save_human_decision,
    update_rule_thresholds,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cache_mode_runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    temp_root = tmp_path_factory.mktemp("packguard-p5")
    generated = temp_root / "generated"
    ground_truth = temp_root / "ground_truth"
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
    spec = ProductSpec.model_validate(
        yaml.safe_load(
            (ROOT / "data" / "specs" / "demo.yaml").read_text(encoding="utf-8")
        )
    )
    rulebook = merge_rulebooks(
        [
            load_rulebook(ROOT / "data" / "rulebooks" / filename)
            for filename in (
                "in_fssai_demo.yaml",
                "us_fda_demo.yaml",
                "company_brand_demo.yaml",
            )
        ]
    )
    cache_dir = ROOT / "tests" / "fixtures" / "llm_cache"
    states: dict[str, AnalysisState] = {}
    durations: dict[str, float] = {}
    for pack in ("pack_01_clean", "pack_02_unit_mismatch"):
        start = perf_counter()
        states[pack] = run_analysis(
            generated / f"{pack}.pdf",
            spec,
            rulebook,
            temp_root / "runs" / pack,
            llm_mode="cache",
            cache_dir=cache_dir,
        )
        durations[pack] = perf_counter() - start
    return {"states": states, "durations": durations}


def _state(cache_mode_runs: dict[str, object], pack: str) -> AnalysisState:
    states = cache_mode_runs["states"]
    assert isinstance(states, dict)
    return states[pack]


def test_streamlit_ui_smoke() -> None:
    app = AppTest.from_file(str(ROOT / "packguard" / "ui" / "app.py")).run(
        timeout=30
    )
    assert not app.exception
    assert app.title[0].value == "PackGuard artwork review"
    assert app.sidebar.button[0].label == "Run"
    product_spec = next(
        item
        for item in app.sidebar.selectbox
        if item.label == "Product facts to compare against"
    )
    assert product_spec.value == "Choose a product spec..."
    regulation = next(
        item for item in app.sidebar.selectbox if item.label == "Regulation"
    )
    assert regulation.options == list(_REGULATIONS)
    llm_mode = next(
        item for item in app.sidebar.selectbox if item.label == "LLM mode"
    )
    assert llm_mode.value == ("live" if groq_is_configured() else "cache")


def test_regulation_choices_load_the_matching_market_rulebook() -> None:
    expected_rule_ids = {
        "United States — FDA Food Labeling Guide": "R-US-001",
        "India — FSSAI Packaging and Labelling Regulations": "R-IN-001",
    }
    for selection, expected_rule_id in expected_rule_ids.items():
        rulebook, content, filename, market = _read_regulation(selection)
        assert content
        assert expected_rule_id in {rule.id for rule in rulebook.rules}
        assert market == _REGULATIONS[selection][1]
        assert filename == _REGULATIONS[selection][0]


def test_live_model_responses_use_runtime_cache_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM_CACHE_DIR", raising=False)

    assert Path(_live_cache_default()) == ROOT / "runs" / "llm_cache"


def test_cache_mode_upload_flow_creates_reports_under_one_minute(
    cache_mode_runs: dict[str, object],
) -> None:
    durations = cache_mode_runs["durations"]
    assert isinstance(durations, dict)
    states = cache_mode_runs["states"]
    assert isinstance(states, dict)
    for pack in ("pack_01_clean", "pack_02_unit_mismatch"):
        state = states[pack]
        assert isinstance(state, AnalysisState)
        assert durations[pack] < 60
        assert (state.run_dir / "report.html").is_file()
        assert (state.run_dir / "report.json").is_file()
    clean = _state(cache_mode_runs, "pack_01_clean")
    defect = _state(cache_mode_runs, "pack_02_unit_mismatch")
    assert clean.report["counts"]["fail"] == 0
    assert any(
        finding["rule_id"] == "R-IN-004" and finding["verdict"] == "fail"
        for finding in defect.report["findings"]
    )


def test_human_override_note_survives_reload_and_is_in_report(
    cache_mode_runs: dict[str, object],
) -> None:
    state = _state(cache_mode_runs, "pack_01_clean")
    finding = state.report["findings"][0]
    with pytest.raises(ValueError, match="note is required"):
        save_human_decision(
            state.run_dir,
            finding_id=finding["id"],
            rule_id=finding["rule_id"],
            decision="overridden",
            note="   ",
        )
    note = "Reviewed by the packaging team; retain this disposition."
    decisions = save_human_decision(
        state.run_dir,
        finding_id=finding["id"],
        rule_id=finding["rule_id"],
        decision="overridden",
        note=note,
    )
    reloaded = load_analysis_state(state.run_dir)
    report_json = json.loads(
        (state.run_dir / "report.json").read_text(encoding="utf-8")
    )
    report_html = (state.run_dir / "report.html").read_text(encoding="utf-8")

    assert load_human_decisions(state.run_dir) == decisions
    assert reloaded.report["human_decisions"][0]["note"] == note
    assert report_json["human_decisions"][0]["decision"] == "overridden"
    assert note in report_html


def test_threshold_edit_reruns_only_its_rule_and_changes_verdict(
    cache_mode_runs: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = load_analysis_state(_state(cache_mode_runs, "pack_01_clean").run_dir)
    rule = next(rule for rule in state.rulebook.rules if rule.id == "R-IN-007")
    before = next(result for result, candidate, _ in state.results if candidate.id == rule.id)
    threshold_path, old_value = rule_thresholds(rule)[0]
    changed_rule = update_rule_thresholds(rule, {threshold_path: 0.0})
    actual_run_checks = service.run_checks
    evaluated_ids: list[list[str]] = []

    def track_affected(book, *args, **kwargs):
        evaluated_ids.append([item.id for item in book.rules])
        return actual_run_checks(book, *args, **kwargs)

    monkeypatch.setattr(service, "run_checks", track_affected)
    updated = rerun_rule(state, rule.id, changed_rule)
    after = next(
        result for result, candidate, _ in updated.results if candidate.id == rule.id
    )

    assert old_value == 10.0
    assert evaluated_ids == [["R-IN-007"]]
    assert before.verdict == "pass"
    assert after.verdict == "fail"
    assert any(
        finding["rule_id"] == "R-IN-007" and finding["verdict"] == "fail"
        for finding in updated.report["findings"]
    )


def test_load_analysis_state_relocates_foreign_page_image_paths(
    cache_mode_runs: dict[str, object],
) -> None:
    state = _state(cache_mode_runs, "pack_01_clean")
    analysis_path = state.run_dir / "analysis.json"
    payload = json.loads(analysis_path.read_text(encoding="utf-8"))
    payload["artwork"]["pages"][0]["image_path"] = r"C:\nonexistent\machine\pages\page_1.png"
    analysis_path.write_text(json.dumps(payload), encoding="utf-8")

    reloaded = load_analysis_state(state.run_dir)

    assert Path(reloaded.artwork.pages[0].image_path).is_file()
    assert Path(reloaded.artwork.pages[0].image_path).parent == state.run_dir / "pages"
