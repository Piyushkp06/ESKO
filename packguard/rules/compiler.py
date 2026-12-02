from __future__ import annotations

import hashlib
import importlib
import io
import re
from pathlib import Path
from typing import Any, Literal

import fitz
from docx import Document
from pydantic import BaseModel, Field

from packguard.engine.registry import CHECK_REGISTRY
from packguard.engine.runner import run_checks
from packguard.llm.prompts import RULE_COMPILATION_PROMPT_TEMPLATE
from packguard.llm.provider import LLMProvider
from packguard.models import ArtworkModel, CheckSpec, ProductSpec, Rule
from packguard.rules.schema import Rulebook


class DocumentChunk(BaseModel):
    heading: str
    text: str


class CompilationResponse(BaseModel):
    rules: list[dict[str, Any]] = Field(default_factory=list)


class CompiledRuleCandidate(BaseModel):
    rule: Rule
    heading: str
    chunk_text: str
    decision: Literal["pending", "accept", "reject"] = "pending"
    dry_run_verdict: str | None = None


class RuleCompilationResult(BaseModel):
    candidates: list[CompiledRuleCandidate] = Field(default_factory=list)
    discarded: list[str] = Field(default_factory=list)
    chunk_count: int = 0


class DryRunResult(BaseModel):
    rule_id: str
    verdict: str


_HEADING_PATTERNS = (
    re.compile(r"^\s*#{1,6}\s+(.+?)\s*#*\s*$"),
    re.compile(
        r"^\s*(?:(?:section|chapter|article)\s+)?\d+(?:\.\d+)*(?:[.)])?\s+\S",
        re.IGNORECASE,
    ),
)
_REQUIRED_PARAMS: dict[str, tuple[tuple[str, ...], ...]] = {
    "required_text": (("pattern",),),
    "spec_match": (("field",),),
    "numeric_consistency": (("formula",),),
    "min_text_height": (("targets",),),
    "zone_position": (("target",), ("region",)),
    "symbol_rule": (("kind",),),
    "colour_match": (("reference_hex", "reference_lab"),),
    "claim_gate": (("claims",),),
    "forbidden_phrase": (("phrases",),),
    "cross_panel_consistency": (("fields",),),
    "llm_judgment": (("criterion",),),
}


def _heading(line: str) -> str | None:
    stripped = line.strip()
    if not stripped:
        return None
    markdown_match = _HEADING_PATTERNS[0].match(stripped)
    if markdown_match:
        return markdown_match.group(1).strip()
    if _HEADING_PATTERNS[1].match(stripped):
        return stripped
    letters = [character for character in stripped if character.isalpha()]
    if (
        3 <= len(stripped) <= 80
        and len(letters) >= 3
        and sum(character.isupper() for character in letters) / len(letters) >= 0.8
        and not stripped.endswith((".", ";", ","))
    ):
        return stripped
    return None


def chunk_text(text: str) -> list[DocumentChunk]:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    chunks: list[DocumentChunk] = []
    current_heading = "Document"
    current_lines: list[str] = []
    for line in lines:
        detected_heading = _heading(line)
        if detected_heading is not None and current_lines:
            body = "\n".join(current_lines).strip()
            if body:
                chunks.append(DocumentChunk(heading=current_heading, text=body))
            current_heading = detected_heading
            current_lines = [line]
        else:
            if detected_heading is not None:
                current_heading = detected_heading
            current_lines.append(line)
    body = "\n".join(current_lines).strip()
    if body:
        chunks.append(DocumentChunk(heading=current_heading, text=body))
    return chunks


def extract_document_text(filename: str, content: bytes) -> str:
    suffix = Path(filename).suffix.casefold()
    if suffix == ".pdf":
        with fitz.open(stream=content, filetype="pdf") as document:
            return "\n".join(str(page.get_text("text")) for page in document)
    if suffix == ".docx":
        document = Document(io.BytesIO(content))
        parts: list[str] = []
        for paragraph in document.paragraphs:
            if paragraph.text.strip():
                parts.append(paragraph.text)
        for table in document.tables:
            for row in table.rows:
                parts.append(" | ".join(str(cell.text) for cell in row.cells))
        return "\n".join(parts)
    if suffix in {".md", ".markdown", ".txt"}:
        return content.decode("utf-8-sig")
    raise ValueError("Rule documents must be PDF, DOCX, Markdown, or plain text.")


def _check_params(check: CheckSpec) -> dict[str, Any]:
    return check.params | (check.model_extra or {})


def _normalize_check(check: CheckSpec, quote: str) -> tuple[CheckSpec, bool]:
    if check.all is not None:
        normalized: list[CheckSpec] = []
        contains_judgment = False
        for child in check.all:
            normalized_child, child_judgment = _normalize_check(child, quote)
            normalized.append(normalized_child)
            contains_judgment = contains_judgment or child_judgment
        return check.model_copy(update={"all": normalized}), contains_judgment
    if check.type not in CHECK_REGISTRY:
        return (
            CheckSpec(
                type="llm_judgment",
                params={"criterion": quote},
            ),
            True,
        )
    return check, check.type == "llm_judgment"


def _validated_rule(payload: dict[str, Any], document_name: str) -> Rule:
    rule = Rule.model_validate(payload)
    source = rule.source.model_copy(update={"doc": document_name})
    check, has_judgment = _normalize_check(rule.check, source.quote)
    return rule.model_copy(
        update={
            "source": source,
            "check": check,
            "auto_fail_allowed": rule.auto_fail_allowed and not has_judgment,
        }
    )


def compile_text(
    text: str,
    document_name: str,
    provider: LLMProvider,
) -> RuleCompilationResult:
    if not text.strip():
        raise ValueError("The rule document contains no text.")

    importlib.import_module("packguard.engine.checks")

    chunks = chunk_text(text)
    candidates: list[CompiledRuleCandidate] = []
    discarded: list[str] = []
    seen_ids: set[str] = set()
    registry = ", ".join(sorted(CHECK_REGISTRY))
    for chunk_index, chunk in enumerate(chunks, start=1):
        prompt = RULE_COMPILATION_PROMPT_TEMPLATE.format(
            registry=registry,
            document_name=document_name,
            heading=chunk.heading,
            chunk=chunk.text,
        )
        cache_digest = hashlib.sha256(
            f"{document_name}\0{chunk.heading}\0{chunk.text}".encode("utf-8")
        ).hexdigest()[:16]
        response = provider.generate_json(
            prompt,
            CompilationResponse,
            cache_key=f"compile_{cache_digest}",
        )
        for payload in response.rules:
            rule = _validated_rule(payload, document_name)
            quote = rule.source.quote
            if not quote or quote not in chunk.text:
                discarded.append(
                    f"Chunk {chunk_index}, rule {rule.id}: source.quote is not a verbatim substring."
                )
                continue
            if rule.id in seen_ids:
                raise ValueError(f"Compiler returned duplicate rule id {rule.id!r}.")
            seen_ids.add(rule.id)
            candidates.append(
                CompiledRuleCandidate(
                    rule=rule,
                    heading=chunk.heading,
                    chunk_text=chunk.text,
                )
            )
    return RuleCompilationResult(
        candidates=candidates,
        discarded=discarded,
        chunk_count=len(chunks),
    )


def _check_missing_params(check: CheckSpec, rule_id: str) -> None:
    if check.all is not None:
        for child in check.all:
            _check_missing_params(child, rule_id)
        return
    if check.type is None or check.type not in CHECK_REGISTRY:
        raise ValueError(f"{rule_id}: check type is not registered.")
    params = _check_params(check)
    required_groups = _REQUIRED_PARAMS.get(check.type, ())
    missing = [
        " or ".join(group)
        for group in required_groups
        if not any(params.get(name) for name in group)
    ]
    if check.type == "min_text_height" and not (
        params.get("min_mm") or params.get("tiers_by_pdp_area_cm2")
    ):
        missing.append("min_mm or tiers_by_pdp_area_cm2")
    if missing:
        raise ValueError(
            f"{rule_id}: missing required parameter(s): {', '.join(missing)}."
        )


def dry_run_rules(
    rules: list[Rule],
    artwork: ArtworkModel,
    spec: ProductSpec,
) -> list[DryRunResult]:
    dry_runs: list[DryRunResult] = []
    for rule in rules:
        _check_missing_params(rule.check, rule.id)
        rulebook = Rulebook(
            rulebook="compiler-dry-run",
            version="1",
            market=spec.market,
            rules=[rule],
        )
        result = run_checks(rulebook, artwork, spec)[0]
        dry_runs.append(
            DryRunResult(rule_id=rule.id, verdict=result.verdict)
        )
    return dry_runs
