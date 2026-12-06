from __future__ import annotations

import json

from packguard.chat.agent import run_agent_turn
from packguard.chat.rag import build_context_index
from packguard.chat.tools import ChatToolContext
from packguard.engine.registry import CheckResult
from packguard.llm.provider import LLMProvider
from packguard.models import (
    ArtworkModel,
    BBox,
    CheckSpec,
    ProductSpec,
    Quantity,
    Rule,
    SourceRef,
    TextBlock,
)
from packguard.rules.schema import Rulebook


def _sample_context() -> ChatToolContext:
    rule_allergen = Rule(
        id="R-US-004",
        title="Allergens declared and consistent with spec",
        category="copy_fidelity",
        severity="legal_mandatory",
        markets=["US"],
        check=CheckSpec(type="allergen_emphasis"),
        source=SourceRef(
            doc="FDA-21CFR101",
            clause="FALCPA",
            quote="Major food allergens must be declared clearly.",
        ),
        why_it_matters="Undeclared allergens pose a severe health risk.",
        fix_template="Declare almonds and oats clearly.",
    )
    rule_barcode = Rule(
        id="R-US-010",
        title="Barcode decodes and matches GTIN",
        category="barcode",
        severity="numeric_match",
        markets=["US"],
        check=CheckSpec(type="barcode_valid", match_spec=True),
        source=SourceRef(
            doc="BRAND-QA-GUIDE",
            clause="Barcode",
            quote="The barcode has a valid check digit and matches the approved GTIN.",
        ),
    )
    check_res = CheckResult(
        rule_id="R-US-004",
        check_type="allergen_emphasis",
        verdict="fail",
        observed={"missing": ["almonds"]},
        expected={"allergens": ["almonds", "oats"]},
        input_confidences=[0.95],
    )
    report = {
        "findings": [
            {
                "id": "F-0004-R-US-004",
                "number": 4,
                "rule_id": "R-US-004",
                "verdict": "fail",
                "title": rule_allergen.title,
                "observed": {"missing": ["almonds"]},
                "expected": {"allergens": ["almonds", "oats"]},
                "fix": "Declare almonds and oats clearly.",
            }
        ]
    }
    artwork = ArtworkModel(
        text=[
            TextBlock(
                id="T-1",
                text="INGREDIENTS: Organic Wholegrain Oat Flakes, Almonds, Honey.",
                bbox=BBox(page=1, x0=0.1, y0=0.2, x1=0.4, y1=0.3),
                panel="back",
                height_method="pixel_measure",
                confidence=0.99,
                source="vector",
            ),
            TextBlock(
                id="T-2",
                text="480g Granola Berry Crunch",
                bbox=BBox(page=1, x0=0.5, y0=0.2, x1=0.8, y1=0.4),
                panel="front_pdp",
                height_method="pixel_measure",
                confidence=0.99,
                source="vector",
            ),
        ]
    )
    spec = ProductSpec(
        sku="DF-GRAN-US-001",
        name="Granola Berry Crunch",
        market="US",
        category="granola",
        net_quantity=Quantity(value=480, unit="g"),
        allergens=["almonds", "oats"],
        gtin="120000000036",
    )
    rulebook = Rulebook(
        rulebook="us_fda_comprehensive",
        version="0.1",
        market="US",
        rules=[rule_allergen, rule_barcode],
    )
    return ChatToolContext(
        report=report,
        rulebook=rulebook,
        artwork=artwork,
        spec=spec,
        check_results=[(check_res, rule_allergen, None)],
        focus_finding_id="F-0004-R-US-004",
    )


def test_rag_index_retrieves_relevant_chunks_within_budget() -> None:
    ctx = _sample_context()
    index = build_context_index(ctx)

    results = index.retrieve("How do I fix the missing almonds allergen?", top_k=3, max_chars=1200)

    assert 1 <= len(results) <= 3
    assert sum(len(item["text"]) for item in results) <= 1200
    sources = {item["source"] for item in results}
    assert "regulation" in sources or "finding" in sources


def test_live_chat_injects_compact_rag_context(tmp_path) -> None:
    ctx = _sample_context()
    seen_prompts: list[str] = []

    def fake_live(prompt: str, schema: dict) -> dict:
        seen_prompts.append(prompt)
        return {
            "answer": "Declare almonds clearly per F-0004-R-US-004 and R-US-004.",
            "cited_finding_ids": ["F-0004-R-US-004"],
            "cited_rule_ids": ["R-US-004"],
            "cited_element_ids": [],
        }

    provider = LLMProvider("live", cache_dir=tmp_path, live_call=fake_live)
    turn = run_agent_turn("What allergens are missing and how to fix it?", ctx, provider)

    assert len(seen_prompts) == 1
    assert "Retrieved context (RAG top-" in seen_prompts[0]
    assert len(seen_prompts[0]) < 6000
    assert "F-0004-R-US-004" in turn.answer
