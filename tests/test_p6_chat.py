from dataclasses import replace
from pathlib import Path

from packguard.chat.agent import run_agent_turn
from packguard.chat.tools import ChatToolContext, what_if_scale
from packguard.engine.registry import CheckResult, CheckVerdict
from packguard.llm.provider import LLMProvider
from packguard.models import (
    ArtworkModel,
    BBox,
    CheckSpec,
    Panel,
    ProductSpec,
    Quantity,
    Rule,
    SourceRef,
    TextBlock,
)
from packguard.rules.schema import Rulebook


ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "tests" / "fixtures" / "llm_cache"


def _context(height_mm: float, verdict: CheckVerdict) -> ChatToolContext:
    rule = Rule(
        id="R-HEIGHT",
        title="Minimum text height",
        category="text",
        severity="legal_mandatory",
        markets=["IN"],
        check=CheckSpec(
            type="min_text_height",
            params={"panel": "front_pdp"},
        ),
        source=SourceRef(
            doc="PackGuard demo rulebook",
            clause="4.1",
            quote="Minimum text height is 1.5 mm.",
        ),
    )
    check_result = CheckResult(
        rule_id=rule.id,
        check_type="min_text_height",
        verdict=verdict,
        observed={
            "measurements": [
                {"text": "500 ml", "height_mm": height_mm},
            ]
        },
        expected={"min_mm": 1.5},
        input_confidences=[0.99],
    )
    report = {
        "findings": [
            {
                "id": "F-004",
                "number": 4,
                "rule_id": rule.id,
                "verdict": verdict,
                "title": rule.title,
                "observed": {"height_mm": height_mm},
                "expected": {"min_mm": 1.5},
                "rule_citation": rule.source.model_dump(mode="json"),
            }
        ]
    }
    artwork = ArtworkModel(
        panels=[
            Panel(
                name="front_pdp",
                bbox=BBox(page=1, x0=0, y0=0, x1=1, y1=1),
                width_mm=100,
                height_mm=100,
            )
        ],
        text=[
            TextBlock(
                id="T-1",
                text="500 ml",
                bbox=BBox(page=1, x0=0.1, y0=0.1, x1=0.3, y1=0.2),
                panel="front_pdp",
                x_height_mm=height_mm,
                height_method="pixel_measure",
                confidence=0.99,
                source="vector",
            )
        ],
    )
    spec = ProductSpec(
        sku="SKU-1",
        name="Demo product",
        market="IN",
        category="beverage",
        net_quantity=Quantity(value=500, unit="ml"),
    )
    rulebook = Rulebook(
        rulebook="Demo",
        version="1",
        market="IN",
        rules=[rule],
    )
    return ChatToolContext(
        report=report,
        rulebook=rulebook,
        artwork=artwork,
        spec=spec,
        check_results=[(check_result, rule, None)],
    )


def test_what_if_scale_reports_flipped_height_with_measurements() -> None:
    result = what_if_scale("front_pdp", -10, _context(1.6, "pass"))

    assert len(result["flips"]) == 1
    flip = result["flips"][0]
    assert flip["rule_id"] == "R-HEIGHT"
    assert flip["old_verdict"] == "pass"
    assert flip["new_verdict"] == "fail"
    assert flip["values"][0]["old_mm"] == 1.6
    assert flip["values"][0]["new_mm"] == 1.44


def test_chat_answer_cites_finding_and_rule() -> None:
    provider = LLMProvider("cache", cache_dir=CACHE_DIR)

    turn = run_agent_turn(
        "Why is F-004 a fail?",
        _context(1.4, "fail"),
        provider,
    )

    assert "F-004" in turn.answer
    assert "R-HEIGHT" in turn.answer
    assert turn.cited_finding_ids == ["F-004"]
    assert "R-HEIGHT" in turn.cited_rule_ids


def test_chat_refuses_unrelated_question_and_names_missing_document() -> None:
    turn = run_agent_turn(
        "What is the GST rate in India?",
        _context(1.6, "pass"),
        LLMProvider("cache", cache_dir=CACHE_DIR),
    )

    assert turn.refused
    assert "missing document" in turn.answer.casefold()
    assert "official source document" in turn.answer


def test_chat_clause_question_returns_focused_verbatim_quote() -> None:
    context = replace(_context(1.4, "fail"), focus_finding_id="F-004")

    turn = run_agent_turn(
        "What clause is this from?",
        context,
        LLMProvider("cache", cache_dir=CACHE_DIR),
    )

    assert '"Minimum text height is 1.5 mm."' in turn.answer
    assert "F-004" in turn.answer
    assert "R-HEIGHT" in turn.answer
    assert turn.cited_finding_ids == ["F-004"]
    assert turn.cited_rule_ids == ["R-HEIGHT"]


def test_chat_does_not_make_legal_conclusions() -> None:
    turn = run_agent_turn(
        "Is this legal in the US?",
        _context(1.6, "pass"),
        LLMProvider("cache", cache_dir=CACHE_DIR),
    )

    assert turn.refused
    assert "official regulations" in turn.answer
    assert "legal advice" in turn.answer


def test_what_if_chat_calls_tool_and_rejects_invented_numbers() -> None:
    turn = run_agent_turn(
        "What if the front_pdp panel shrinks 10%?",
        _context(1.6, "pass"),
        LLMProvider("cache", cache_dir=CACHE_DIR),
    )

    assert any(call["name"] == "what_if_scale" for call in turn.tool_calls)
    assert "1.6 mm to 1.44 mm" in turn.answer
    assert "99" not in turn.answer
    tool_output = next(
        item["result"]
        for item in turn.tool_outputs
        if item["name"] == "what_if_scale"
    )
    assert "1.6" in str(tool_output)
    assert "1.44" in str(tool_output)
