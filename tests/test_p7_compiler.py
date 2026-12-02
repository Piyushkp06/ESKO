from __future__ import annotations

import hashlib
import io

from docx import Document

from packguard.rules.compiler import (
    chunk_text,
    compile_text,
    dry_run_rules,
    extract_document_text,
)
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


def _rule(
    rule_id: str,
    quote: str,
    *,
    check_type: str = "required_text",
    params: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "id": rule_id,
        "title": rule_id,
        "category": "labeling",
        "severity": "legal_mandatory",
        "markets": ["IN"],
        "check": {"type": check_type, **(params or {})},
        "source": {"doc": "ignored", "clause": "1.1", "quote": quote},
    }


def test_compiler_discards_nonverbatim_fake_clause() -> None:
    document_name = "guidelines.txt"
    text = (
        "Section 1 Requirements\n"
        "The label shall show the lot number.\n"
        "The product must display its best-before date."
    )
    chunks = chunk_text(text)
    assert len(chunks) == 1
    digest = hashlib.sha256(
        f"{document_name}\0{chunks[0].heading}\0{chunks[0].text}".encode("utf-8")
    ).hexdigest()[:16]
    provider = LLMProvider(
        "mock",
        fixtures={
            f"compile_{digest}": {
                "rules": [
                    _rule(
                        "R-COMPILE-001",
                        "The label shall show the lot number.",
                        params={"pattern": "lot number"},
                    ),
                    _rule(
                        "R-COMPILE-002",
                        "The label shall show an invented expiry date.",
                        params={"pattern": "expiry date"},
                    ),
                ]
            }
        },
    )

    result = compile_text(text, document_name, provider)

    assert [candidate.rule.id for candidate in result.candidates] == [
        "R-COMPILE-001"
    ]
    assert len(result.discarded) == 1
    assert "not a verbatim substring" in result.discarded[0]


def test_compiler_falls_back_to_review_only_for_unknown_check_type() -> None:
    document_name = "guide.md"
    text = "# Claims\nAll subjective benefit claims need review."
    chunk = chunk_text(text)[0]
    digest = hashlib.sha256(
        f"{document_name}\0{chunk.heading}\0{chunk.text}".encode("utf-8")
    ).hexdigest()[:16]
    provider = LLMProvider(
        "mock",
        fixtures={
            f"compile_{digest}": {
                "rules": [
                    _rule(
                        "R-COMPILE-003",
                        "All subjective benefit claims need review.",
                        check_type="unregistered_magic_check",
                    )
                ]
            }
        },
    )

    result = compile_text(text, document_name, provider)

    rule = result.candidates[0].rule
    assert rule.check.type == "llm_judgment"
    assert rule.check.params["criterion"] == "All subjective benefit claims need review."
    assert not rule.auto_fail_allowed


def test_document_text_supports_pdf_docx_markdown_and_plain_text() -> None:
    import fitz

    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Section 1\nKeep this quote.")
    pdf_bytes = pdf.tobytes()
    pdf.close()

    docx = Document()
    docx.add_heading("Section 2", level=1)
    docx.add_paragraph("Keep this DOCX quote.")
    docx_buffer = io.BytesIO()
    docx.save(docx_buffer)

    assert "Keep this quote." in extract_document_text("rules.pdf", pdf_bytes)
    assert "Keep this DOCX quote." in extract_document_text(
        "rules.docx", docx_buffer.getvalue()
    )
    assert "# Claims" in extract_document_text("rules.md", b"# Claims")
    assert "Rule line." in extract_document_text("rules.txt", b"Rule line.")


def test_dry_run_checks_compiled_rule_and_required_parameters() -> None:
    rule = Rule(
        id="R-COMPILE-004",
        title="Quantity statement is visible",
        category="labeling",
        severity="legal_mandatory",
        check=CheckSpec(type="required_text", params={"pattern": "Net quantity"}),
        source=SourceRef(
            doc="Guide",
            clause="1",
            quote="The net quantity is displayed.",
        ),
    )
    artwork = ArtworkModel(
        text=[
            TextBlock(
                id="T-1",
                text="Net quantity: 500 ml",
                bbox=BBox(page=1, x0=0.1, y0=0.1, x1=0.4, y1=0.2),
                height_method="pixel_measure",
                confidence=0.99,
                source="vector",
            )
        ]
    )
    spec = ProductSpec(
        sku="SKU-1",
        name="Demo",
        market="IN",
        category="beverage",
        net_quantity=Quantity(value=500, unit="ml"),
    )

    dry_run = dry_run_rules([rule], artwork, spec)

    assert dry_run[0].rule_id == rule.id
    assert dry_run[0].verdict == "pass"

