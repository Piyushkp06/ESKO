from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import fitz
import pytest
import yaml
from PIL import Image, ImageDraw

from packguard.cli import main
from packguard.extract.ocr_engine import OCREngineError
import packguard.extract.ocr_engine as ocr_engine
from packguard.engine.runner import run_checks
from packguard.llm.provider import (
    LLMProvider,
    ProviderRateLimitError,
)
from packguard.models import (
    ArtworkModel,
    CheckSpec,
    ProductSpec,
    Quantity,
    Rule,
    SourceRef,
)
from packguard.rules.schema import Rulebook

ROOT = Path(__file__).resolve().parents[1]


def test_p1_p2_artwork_fixtures_exist_on_clean_checkout() -> None:
    for filename in (
        "pack_01_clean.pdf",
        "pack_02_unit_mismatch.pdf",
        "pack_03_missing_license.pdf",
    ):
        assert (ROOT / "runs" / "p0" / filename).is_file()


def _write_pdf(path: Path) -> None:
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "QA label text")
    document.save(path)
    document.close()


def _write_zero_page_pdf(path: Path) -> None:
    parts = [b"%PDF-1.4\n"]
    offsets = []
    for obj in (
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n",
    ):
        offsets.append(sum(map(len, parts)))
        parts.append(obj)
    xref_offset = sum(map(len, parts))
    parts.append(b"xref\n0 3\n0000000000 65535 f \n")
    parts.extend(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    parts.append(
        f"trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode()
    )
    path.write_bytes(b"".join(parts))


def _invoke_cli(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    artwork: Path,
    spec: Path,
    rulebook: Path,
    output: Path,
) -> str:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "packguard",
            "run",
            "--artwork",
            str(artwork),
            "--spec",
            str(spec),
            "--rulebook",
            str(rulebook),
            "--out",
            str(output),
            "--llm-mode",
            "mock",
        ],
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "Traceback" not in message
    return message


@pytest.mark.parametrize(
    ("contents", "filename", "expected_message"),
    [
        (b"", "empty.pdf", "Unable to read PDF file"),
        (b"not a PDF", "corrupt.pdf", "Unable to read PDF file"),
        (None, "zero-pages.pdf", "PDF contains no pages"),
    ],
)
def test_cli_reports_empty_and_corrupt_pdfs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    contents: bytes | None,
    filename: str,
    expected_message: str,
) -> None:
    artwork = tmp_path / filename
    if contents is None:
        _write_zero_page_pdf(artwork)
    else:
        artwork.write_bytes(contents)

    message = _invoke_cli(
        monkeypatch,
        capsys,
        artwork,
        ROOT / "data" / "specs" / "demo.yaml",
        ROOT / "data" / "rulebooks" / "in_fssai_demo.yaml",
        tmp_path / "runs",
    )

    assert expected_message in message
    assert filename in message


def test_cli_reports_missing_required_spec_field(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    artwork = tmp_path / "valid.pdf"
    _write_pdf(artwork)
    spec_payload: dict[str, Any] = yaml.safe_load(
        (ROOT / "data" / "specs" / "demo.yaml").read_text(encoding="utf-8")
    )
    spec_payload.pop("sku")
    spec_path = tmp_path / "missing-sku.yaml"
    spec_path.write_text(yaml.safe_dump(spec_payload), encoding="utf-8")

    message = _invoke_cli(
        monkeypatch,
        capsys,
        artwork,
        spec_path,
        ROOT / "data" / "rulebooks" / "in_fssai_demo.yaml",
        tmp_path / "runs",
    )

    assert "MISSING_SPEC_FIELD" in message
    assert "sku" in message
    assert "Field required" in message


def test_cli_reports_unregistered_check_type(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    artwork = tmp_path / "valid.pdf"
    _write_pdf(artwork)
    rulebook_path = tmp_path / "unknown-check.yaml"
    rulebook_path.write_text(
        yaml.safe_dump(
            {
                "rulebook": "qa",
                "version": "1",
                "market": "IN",
                "rules": [
                    {
                        "id": "R-UNKNOWN",
                        "title": "Unknown test check",
                        "category": "qa",
                        "severity": "advisory",
                        "check": {"type": "unknown_check"},
                        "source": {"doc": "QA", "quote": "Unknown check."},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    message = _invoke_cli(
        monkeypatch,
        capsys,
        artwork,
        ROOT / "data" / "specs" / "demo.yaml",
        rulebook_path,
        tmp_path / "runs",
    )

    assert "Unregistered check type: unknown_check" in message


def test_cli_reports_duplicate_rule_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    artwork = tmp_path / "valid.pdf"
    _write_pdf(artwork)
    rulebook_path = tmp_path / "duplicate-rule-ids.yaml"
    duplicate_rule = {
        "id": "R-DUP",
        "title": "Duplicate test rule",
        "category": "qa",
        "severity": "advisory",
        "check": {"type": "required_text", "pattern": "x"},
        "source": {"doc": "QA", "quote": "x"},
    }
    rulebook_path.write_text(
        yaml.safe_dump(
            {
                "rulebook": "qa",
                "version": "1",
                "market": "IN",
                "rules": [duplicate_rule, duplicate_rule],
            }
        ),
        encoding="utf-8",
    )

    message = _invoke_cli(
        monkeypatch,
        capsys,
        artwork,
        ROOT / "data" / "specs" / "demo.yaml",
        rulebook_path,
        tmp_path / "runs",
    )

    assert "Duplicate rule id(s): R-DUP" in message


@pytest.mark.parametrize("artwork_type", ["raster", "outline_pdf"])
def test_ocr_unavailable_inputs_return_review_not_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    artwork_type: str,
) -> None:
    raster_path = tmp_path / "outline.png"
    image = Image.new("RGB", (480, 240), "white")
    ImageDraw.Draw(image).text((40, 80), "Text rendered as artwork", fill="black")
    image.save(raster_path)
    if artwork_type == "raster":
        artwork = raster_path
    else:
        artwork = tmp_path / "outline.pdf"
        document = fitz.open()
        page = document.new_page(width=480, height=240)
        page.insert_image(page.rect, filename=str(raster_path))
        document.save(artwork)
        document.close()

    def unavailable_backend(*_: Any, **__: Any) -> Any:
        raise OCREngineError("No offline OCR backend is configured")

    monkeypatch.setattr(ocr_engine, "create_ocr_backend", unavailable_backend)
    output = tmp_path / "runs"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "packguard",
            "run",
            "--artwork",
            str(artwork),
            "--spec",
            str(ROOT / "data" / "specs" / "demo.yaml"),
            "--rulebook",
            str(ROOT / "data" / "rulebooks" / "in_fssai_demo.yaml"),
            "--out",
            str(output),
            "--llm-mode",
            "mock",
        ],
    )

    main()

    assert "readiness" in capsys.readouterr().out
    report_path = output / artwork.stem / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["readiness"] == "READY_PENDING_REVIEW"
    assert report["counts"]["fail"] == 0
    assert any(
        "OCR_UNAVAILABLE" in finding["reason_codes"]
        for finding in report["findings"]
    )
    if artwork_type == "raster":
        height_finding = next(
            finding for finding in report["findings"] if finding["rule_id"] == "R-IN-003"
        )
        assert "NO_PHYSICAL_SCALE" in height_finding["reason_codes"]


@pytest.mark.parametrize(
    ("failure", "reason_code"),
    [
        ("timeout", "LLM_TIMEOUT"),
        ("rate_limit", "LLM_RATE_LIMIT"),
        ("invalid_response", "LLM_INVALID_RESPONSE"),
    ],
)
def test_llm_failures_retry_and_return_needs_review(
    failure: str,
    reason_code: str,
) -> None:
    rule = Rule(
        id="R-TIMEOUT",
        title="Review claim",
        category="claims",
        severity="advisory",
        check=CheckSpec(
            type="llm_judgment",
            params={"criterion": "Review this claim."},
        ),
        source=SourceRef(doc="QA", quote="Claims need review."),
    )
    book = Rulebook(rulebook="qa", version="1", market="IN", rules=[rule])
    spec = ProductSpec(
        sku="qa",
        name="QA product",
        market="IN",
        category="food",
        net_quantity=Quantity(value=1, unit="g"),
    )

    calls = 0

    def failing_provider(*_: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if failure == "timeout":
            raise TimeoutError("provider deadline exceeded")
        if failure == "rate_limit":
            raise ProviderRateLimitError("HTTP 429 rate limit")
        return {
            "verdict": "invalid",
            "text_ids": [],
            "reasoning": "Malformed judgment response.",
            "confidence": 0.95,
        }

    result = run_checks(
        book,
        ArtworkModel(),
        spec,
        provider=LLMProvider("live", live_call=failing_provider),
    )[0]

    assert result.verdict == "needs_review"
    assert reason_code in result.reason_codes
    assert calls == 3
    assert result.observed["provider_error"]
