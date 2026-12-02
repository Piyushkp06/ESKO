from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from packguard.chat.agent import run_agent_turn
from packguard.chat.tools import ChatToolContext
from packguard.engine.runner import run_checks
from eval.synthetic import build_artwork, spec_for_pack
from packguard.llm.provider import LLMProvider
from packguard.models import ArtworkModel, PageInfo, ProductSpec
from packguard.rules.compiler import compile_text, dry_run_rules
from packguard.rules.loader import load_rulebook, merge_rulebooks
from packguard.rules.schema import Rulebook, RulebookDocument


_COMPILER_DOCUMENT = "Demo internal guideline.txt"
_COMPILER_TEXT = (
    "Section 1 - Legibility\n"
    "The net quantity statement must be clearly visible on the front panel."
)


def _base_spec() -> ProductSpec:
    payload = yaml.safe_load(
        (ROOT / "data" / "specs" / "demo.yaml").read_text(encoding="utf-8")
    )
    return ProductSpec.model_validate(payload)


def _rulebook() -> Rulebook:
    return merge_rulebooks(
        [
            load_rulebook(ROOT / "data" / "rulebooks" / name)
            for name in (
                "in_fssai_demo.yaml",
                "us_fda_demo.yaml",
                "company_brand_demo.yaml",
            )
        ]
    )


def _sample_artwork(spec: ProductSpec, pack_number: int) -> ArtworkModel:
    return build_artwork(
        pack_number,
        spec,
        PageInfo(
            image_path=f"synthetic-pack-{pack_number}",
            width_mm=180,
            height_mm=120,
            mm_per_px=0.1,
            box_type="media",
        ),
    )


def _run_compiler_demo(provider: LLMProvider, spec: ProductSpec) -> Path:
    result = compile_text(_COMPILER_TEXT, _COMPILER_DOCUMENT, provider)
    if not result.candidates:
        raise RuntimeError("The cached compiler example produced no candidates.")
    artwork = _sample_artwork(spec, 1)
    dry_run_rules(
        [candidate.rule for candidate in result.candidates],
        artwork,
        spec,
    )
    accepted_candidates = [
        candidate.model_copy(update={"decision": "accept"})
        for candidate in result.candidates
    ]
    book = Rulebook(
        rulebook="compiled_demo",
        version="1.0",
        market=spec.market,
        documents=[RulebookDocument(id=_COMPILER_DOCUMENT)],
        rules=[candidate.rule for candidate in accepted_candidates],
    )
    output = ROOT / "runs" / "demo" / "compiler" / "rulebook.yaml"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        yaml.safe_dump(
            book.model_dump(mode="json", by_alias=True, exclude_none=True),
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    return output


def _run_chat_demo(
    provider: LLMProvider,
    spec: ProductSpec,
    rulebook: Rulebook,
) -> None:
    pack_number = 10
    pack_spec = spec_for_pack(pack_number, spec)
    artwork = _sample_artwork(pack_spec, pack_number)
    results = run_checks(rulebook, artwork, pack_spec, provider=provider)
    report_path = (
        ROOT
        / "runs"
        / "p7"
        / "pack_10_near_threshold_text"
        / "report.json"
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    finding = next(
        item for item in report["findings"] if item["rule_id"] == "R-IN-003"
    )
    context = ChatToolContext(
        report=report,
        rulebook=rulebook,
        artwork=artwork,
        spec=pack_spec,
        check_results=[
            (result, next(rule for rule in rulebook.rules if rule.id == result.rule_id), None)
            for result in results
        ],
        focus_finding_id=finding["id"],
    )
    turn = run_agent_turn(
        "What if the front_pdp panel shrinks 10%?",
        context,
        provider,
    )
    print("\nCached chat demo")
    print(f"User: {turn.question}")
    print(f"Tool call: {turn.tool_calls[0]}")
    print(f"Assistant: {turn.answer}")


def main() -> int:
    result = subprocess.run(
        [sys.executable, str(ROOT / "eval" / "run_eval.py")],
        cwd=ROOT,
        check=False,
    )
    if result.returncode:
        return result.returncode

    cache_dir = ROOT / "tests" / "fixtures" / "llm_cache"
    provider = LLMProvider("cache", cache_dir=cache_dir)
    spec = _base_spec()
    rulebook = _rulebook()
    compiler_rulebook = _run_compiler_demo(provider, spec)
    _run_chat_demo(provider, spec, rulebook)
    print("\nDemo artifacts")
    print(f"Pack 2 mismatch report: {ROOT / 'runs' / 'p7' / 'pack_02_unit_mismatch' / 'report.html'}")
    print(f"Pack 10 near-threshold report: {ROOT / 'runs' / 'p7' / 'pack_10_near_threshold_text' / 'report.html'}")
    print(f"Compiler demo rulebook: {compiler_rulebook}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
