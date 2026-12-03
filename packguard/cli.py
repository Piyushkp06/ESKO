from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from packguard.config import Settings
from packguard.engine.runner import run_checks
from packguard.engine.registry import CheckResult
from packguard.engine.triage import ExtractionQuality, TriageResult, triage
from packguard.extract.absence import verify_absence
from packguard.extract.fields import extract_fields
from packguard.extract.symbols import detect_symbols
from packguard.extract.text_blocks import extract_text_blocks
from packguard.ingest.image_loader import load_image
from packguard.ingest.panels import load_manual_panels
from packguard.ingest.pdf_loader import load_pdf
from packguard.llm.factory import create_provider
from packguard.llm.provider import ProviderError
from packguard.models import ArtworkModel, CheckSpec, ProductSpec, Rule
from packguard.report.html_report import write_report
from packguard.rules.loader import load_rulebook

_MOCK_FIXTURE_DIR = Path(__file__).resolve().parents[1] / "data" / "llm_mock"


def _read_mock_fixture(name: str) -> dict[str, Any]:
    path = _MOCK_FIXTURE_DIR / name
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Mock LLM fixture must be a JSON object: {path}")
    return payload


def _contains_check_type(check: CheckSpec, check_type: str) -> bool:
    if check.type == check_type:
        return True
    return check.all is not None and any(
        _contains_check_type(child, check_type) for child in check.all
    )


def _mock_fixtures(
    page_count: int,
    rules: list[Rule],
    cache_prefix: str,
) -> dict[str, dict[str, Any]]:
    empty_page = _read_mock_fixture("symbols_empty.json")
    fixtures = {
        f"{cache_prefix}_symbols_page_{page}": dict(empty_page)
        for page in range(1, page_count + 1)
    }
    judgment_fixture = _read_mock_fixture("judgment_no_issue.json")
    absence_fixture = _read_mock_fixture("absence_unverified.json")
    for rule in rules:
        if _contains_check_type(rule.check, "llm_judgment"):
            fixtures[f"check_{rule.id}"] = dict(judgment_fixture)
        params = rule.check.params | (rule.check.model_extra or {})
        target = str(params.get("pattern") or params.get("kind") or rule.title)
        fixture = dict(absence_fixture)
        fixture["evidence_text"] = target
        fixtures[f"absence_{rule.id}"] = fixture
    return fixtures


def _assign_panels(artwork: ArtworkModel) -> ArtworkModel:
    if not artwork.panels:
        return artwork
    blocks = []
    for block in artwork.text:
        panel = next(
            (
                item.name
                for item in artwork.panels
                if item.bbox.page == block.bbox.page
                and block.bbox.x0 >= item.bbox.x0
                and block.bbox.y0 >= item.bbox.y0
                and block.bbox.x1 <= item.bbox.x1
                and block.bbox.y1 <= item.bbox.y1
            ),
            block.panel,
        )
        blocks.append(block.model_copy(update={"panel": panel}))
    return artwork.model_copy(update={"text": blocks})


def _load_artwork(
    path: Path,
    page_output: Path,
    *,
    dpi: int,
    ocr_engine: str,
) -> ArtworkModel:
    suffix = path.suffix.casefold()
    if suffix == ".pdf":
        artwork = load_pdf(path, page_output, dpi=dpi)
    elif suffix in {".png", ".jpg", ".jpeg"}:
        page = load_image(path)
        artwork = ArtworkModel(pages=[page])
    else:
        raise ValueError(f"Unsupported artwork type: {path.suffix}")

    extracted = []
    pages = list(artwork.pages)
    for page_number, page in enumerate(artwork.pages, start=1):
        page_vector_blocks = [
            block for block in artwork.text if block.bbox.page == page_number
        ]
        if not page_vector_blocks or page.box_type == "raster":
            result = extract_text_blocks(
                page,
                vector_blocks=page_vector_blocks,
                engine=ocr_engine,  # type: ignore[arg-type]
            )
            extracted.extend(result.blocks)
            pages[page_number - 1] = page.model_copy(
                update={"reason_codes": result.reason_codes}
            )
        else:
            extracted.extend(page_vector_blocks)
    return artwork.model_copy(update={"pages": pages, "text": extracted})


def _target_text(rule: Rule, spec: ProductSpec) -> str:
    params = rule.check.params | (rule.check.model_extra or {})
    if params.get("kind") == "fssai_logo" and spec.fssai_license:
        return spec.fssai_license
    if params.get("pattern"):
        return str(params["pattern"])
    return str(params.get("kind") or rule.title)


def run_command(args: argparse.Namespace) -> Path:
    artwork_path = Path(args.artwork).resolve()
    spec_path = Path(args.spec).resolve()
    rulebook_path = Path(args.rulebook).resolve()
    for path in (artwork_path, spec_path, rulebook_path):
        if not path.is_file():
            raise FileNotFoundError(f"Input file not found: {path}")

    settings = Settings.from_env()
    mode = args.llm_mode or settings.llm_mode
    out_root = Path(args.out).resolve()
    run_dir = out_root / artwork_path.stem
    run_dir.mkdir(parents=True, exist_ok=True)
    artwork = _load_artwork(
        artwork_path,
        run_dir / "pages",
        dpi=settings.render_dpi,
        ocr_engine=settings.ocr_engine,
    )
    if args.panels:
        artwork = artwork.model_copy(
            update={"panels": load_manual_panels(args.panels, artwork.pages)}
        )
    artwork = _assign_panels(artwork)

    raw_spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec = ProductSpec.model_validate(raw_spec)
    rulebook = load_rulebook(rulebook_path)
    provider = create_provider(
        mode,
        cache_dir=args.llm_cache_dir or settings.llm_cache_dir,
        fixtures=(
            _mock_fixtures(
                len(artwork.pages),
                rulebook.rules,
                artwork_path.stem,
            )
            if mode == "mock"
            else None
        ),
    )
    artwork = detect_symbols(
        artwork,
        provider,
        cache_prefix=artwork_path.stem,
        reference_dir=Path(__file__).resolve().parents[1] / "assets" / "reference_symbols",
    )
    artwork = extract_fields(artwork)
    check_results = run_checks(rulebook, artwork, spec, provider=provider)
    report_results: list[tuple[CheckResult, Rule, TriageResult | None]] = []
    artwork_reason_codes = list(
        dict.fromkeys(code for page in artwork.pages for code in page.reason_codes)
    )
    ocr_unavailable = "OCR_UNAVAILABLE" in artwork_reason_codes
    for result in check_results:
        result.reason_codes.extend(
            code for code in artwork_reason_codes if code not in result.reason_codes
        )
        rule = next(rule for rule in rulebook.rules if rule.id == result.rule_id)
        if result.verdict == "skipped":
            report_results.append((result, rule, None))
            continue
        absence_status = None
        if _needs_absence_verification(result):
            page_number = result.observed.get("page", 1)
            page = artwork.pages[int(page_number) - 1]
            panel = None
            panels = rule.check.params.get("panels")
            if panels:
                target_panel = next(
                    (item for item in artwork.panels if item.name in panels),
                    None,
                )
                panel = target_panel.bbox if target_panel else None
            verification = verify_absence(
                page,
                rule.title,
                _target_text(rule, spec),
                provider,
                cache_key=f"absence_{rule.id}",
                panel_bbox=panel,
                engine=settings.ocr_engine,
            )
            absence_status = verification.status
            result.reason_codes.extend(verification.reason_codes)
        quality = ExtractionQuality(
            input_confidences=(
                result.input_confidences + ([0.0] if ocr_unavailable else [])
            ),
            physical_scale_known=all(
                page.mm_per_px is not None for page in artwork.pages
            ),
            complex_background=bool(
                result.observed.get("complex_background", False)
            ),
            conflicting_sources="CONFLICTING_SOURCES" in result.reason_codes,
            absence_verification=absence_status,
        )
        report_results.append((result, rule, triage(result, rule, quality)))

    report = write_report(
        artwork,
        spec,
        rulebook,
        report_results,
        run_dir,
        provider=provider,
    )
    report_path = run_dir / "report.html"
    print(
        json.dumps(
            {
                "readiness": report["readiness"],
                "counts": report["counts"],
                "report": str(report_path),
            },
            indent=2,
        )
    )
    return report_path


def _needs_absence_verification(result: Any) -> bool:
    if result.verdict != "fail":
        return False
    if result.check_type == "required_text":
        return not result.observed.get("matches")
    if result.check_type == "symbol_rule":
        checks = result.observed.get("elements", [])
        if not checks:
            return True
        if result.expected.get("adjacent_text"):
            return any(
                not item.get("element", {}).get("adjacent_text")
                for item in checks
                if isinstance(item, dict)
            )
    if result.check_type == "barcode_valid":
        return not result.observed.get("barcodes")
    return False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="packguard")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="Run compliance checks on artwork")
    run.add_argument("--artwork", required=True, type=Path)
    run.add_argument("--spec", required=True, type=Path)
    run.add_argument("--rulebook", required=True, type=Path)
    run.add_argument("--out", default=Path("runs"), type=Path)
    run.add_argument("--panels", type=Path)
    run.add_argument("--llm-mode", choices=("mock", "cache", "live"))
    run.add_argument("--llm-cache-dir", type=Path)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "run":
        try:
            run_command(args)
        except (
            OSError,
            ValueError,
            ValidationError,
            yaml.YAMLError,
            ProviderError,
        ) as error:
            if isinstance(error, ValidationError) and any(
                item.get("type") == "missing" for item in error.errors()
            ):
                parser.error(f"MISSING_SPEC_FIELD: {error}")
            parser.error(str(error))


if __name__ == "__main__":
    main()
