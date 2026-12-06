from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re
from typing import Any

import numpy as np

from packguard.chat.tools import ChatToolContext

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_EMBED_DIM = 512


def _tokenize(text: str) -> list[str]:
    words = _TOKEN_RE.findall(text.lower())
    tokens = list(words)
    # Add character 3-grams for fuzzy/subword resilience (e.g. "allergen" ~ "allergens").
    for word in words:
        if len(word) >= 4:
            for idx in range(len(word) - 2):
                tokens.append(f"~{word[idx : idx + 3]}")
    return tokens


def _embed_text(text: str, idf: dict[str, float] | None = None) -> np.ndarray:
    vec = np.zeros(_EMBED_DIM, dtype=np.float32)
    tokens = _tokenize(text)
    if not tokens:
        return vec
    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "little") % _EMBED_DIM
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        weight = idf.get(tok, 1.0) if idf else 1.0
        vec[bucket] += sign * weight
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec


@dataclass(frozen=True)
class RagChunk:
    chunk_id: str
    source: str  # "artwork" | "regulation" | "finding" | "spec"
    title: str
    text: str


class RagIndex:
    """Lightweight in-memory vector index using hashed TF-IDF embeddings + cosine similarity."""

    def __init__(self, chunks: list[RagChunk]) -> None:
        self.chunks = chunks
        doc_freq: dict[str, int] = {}
        for chunk in chunks:
            for tok in set(_tokenize(chunk.text)):
                doc_freq[tok] = doc_freq.get(tok, 0) + 1
        n_docs = max(1, len(chunks))
        self.idf: dict[str, float] = {
            tok: math.log((n_docs + 1) / (df + 1)) + 1.0
            for tok, df in doc_freq.items()
        }
        if chunks:
            self.matrix = np.vstack([_embed_text(c.text, self.idf) for c in chunks])
        else:
            self.matrix = np.zeros((0, _EMBED_DIM), dtype=np.float32)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 4,
        max_chars: int = 2000,
    ) -> list[dict[str, Any]]:
        if not self.chunks:
            return []
        q_vec = _embed_text(query, self.idf)
        scores = self.matrix @ q_vec
        ranked = np.argsort(-scores)
        results: list[dict[str, Any]] = []
        used_chars = 0
        for idx in ranked[: max(top_k * 2, top_k)]:
            score = float(scores[idx])
            if score <= 0.0 and results:
                break
            chunk = self.chunks[int(idx)]
            snippet = chunk.text[:600] + ("..." if len(chunk.text) > 600 else "")
            if used_chars + len(snippet) > max_chars and results:
                break
            results.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "source": chunk.source,
                    "title": chunk.title,
                    "score": round(score, 4),
                    "text": snippet,
                }
            )
            used_chars += len(snippet)
            if len(results) >= top_k:
                break
        return results


def build_context_index(context: ChatToolContext) -> RagIndex:
    """Index artwork panels, regulation rules, report findings, and product spec."""
    chunks: list[RagChunk] = []

    # 1. Index regulation rules
    for rule in getattr(context.rulebook, "rules", []):
        source = getattr(rule, "source", None)
        quote = getattr(source, "quote", "") if source else ""
        clause = getattr(source, "clause", "") if source else ""
        doc = getattr(source, "doc", "") if source else ""
        text = (
            f"Rule {rule.id}: {rule.title}. Category: {rule.category}. "
            f"Citation: {doc} {clause}. Quote: {quote}. "
            f"Why: {rule.why_it_matters}. Fix: {rule.fix_template}"
        )
        chunks.append(
            RagChunk(
                chunk_id=f"rule:{rule.id}",
                source="regulation",
                title=f"{rule.id} — {rule.title}",
                text=text,
            )
        )

    # 2. Index report findings
    for finding in context.report.get("findings", []):
        if not isinstance(finding, dict):
            continue
        fid = str(finding.get("id", ""))
        text = (
            f"Finding {fid} (Rule {finding.get('rule_id', '')}): "
            f"Verdict={finding.get('verdict', '')}. {finding.get('title', '')}. "
            f"Reasons={finding.get('reason_codes', [])}. "
            f"Observed={finding.get('observed', {})}. Expected={finding.get('expected', {})}. "
            f"Fix={finding.get('fix', '')}"
        )
        chunks.append(
            RagChunk(
                chunk_id=f"finding:{fid}",
                source="finding",
                title=f"{fid} ({finding.get('verdict', '')})",
                text=text,
            )
        )

    # 3. Index artwork text grouped by panel
    panel_texts: dict[str, list[str]] = {}
    for block in getattr(context.artwork, "text", []):
        panel = getattr(block, "panel", None) or "unassigned"
        txt = str(getattr(block, "text", "")).strip()
        if txt:
            panel_texts.setdefault(panel, []).append(txt)
    for panel, parts in panel_texts.items():
        joined = " | ".join(parts)
        for offset in range(0, len(joined), 550):
            piece = joined[offset : offset + 550]
            chunks.append(
                RagChunk(
                    chunk_id=f"artwork:{panel}:{offset // 550 + 1}",
                    source="artwork",
                    title=f"Artwork panel {panel}",
                    text=f"Artwork panel {panel}: {piece}",
                )
            )

    # 4. Index product spec
    spec = context.spec
    if spec is not None:
        spec_text = (
            f"Product Spec: SKU={spec.sku}, Name={spec.name}, Market={spec.market}, "
            f"Category={spec.category}, NetQuantity={spec.net_quantity.value:g} {spec.net_quantity.unit}, "
            f"Ingredients={spec.ingredients}, Allergens={spec.allergens}, "
            f"GTIN={spec.gtin}, Claims={spec.allowed_claims}, "
            f"NutritionPer100={spec.nutrition_per_100}"
        )
        chunks.append(
            RagChunk(
                chunk_id=f"spec:{spec.sku}",
                source="spec",
                title=f"Product Spec ({spec.sku})",
                text=spec_text,
            )
        )

    return RagIndex(chunks)
