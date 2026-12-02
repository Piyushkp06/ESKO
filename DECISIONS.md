# PackGuard decisions

## P0

- The first synthetic packs are single-page vector PDFs with front/back panels on one sheet. This keeps generator acceptance deterministic while leaving panel inference for P1.
- The P0 generator reads a small YAML spec, writes PDFs under the selected output directory, and writes matching ground-truth JSON under `tests/ground_truth/` by default.
- P0 implements the provider boundary and its three execution modes. Provider-specific network clients are deferred; live mode accepts an injected callable so credentials and vendor SDK choices stay outside the core.
- The initial fixture set is deliberately limited to the P0 generator's three checks: licence presence, net quantity, and text height.
- P1 uses Tesseract as the default offline OCR backend. PaddleOCR requires explicit local model directories so OCR initialization never downloads models at runtime.
- P1 manual panel overrides use normalized page-coordinate boxes from `panels.json`; unknown raster scale remains `None` and carries `NO_PHYSICAL_SCALE`.
- The real raster OCR integration test skips when no Tesseract executable is configured. This environment has `pytesseract` but no executable, and its user-local installer launch was blocked.
- P1 is accepted; the optional live Tesseract integration remains skipped until an executable is configured.

## P2

- Vision requests use a separate injected `vision_call` that receives local image paths; the existing text-only live provider callback remains unchanged.
- Synthetic P2 symbol grounding is replayed from cached JSON fixtures for packs 1–4. OpenCV reference templates and color sampling are local and deterministic.
- EAN-13/UPC-A decoding and GS1 mod-10 validation are implemented in Python to keep barcode acceptance tests offline and avoid a native decoder dependency.
- Absence is marked `absent_verified` only when the relaxed 2x OCR rescan and VLM response agree; disagreement or unavailable OCR remains unverified.

## P3

- Rulebook and rule schemas are validated with Pydantic after safe YAML loading. Multiple rulebooks merge by target; when thresholds conflict, the stricter threshold is retained and a `RULE_CONFLICT` note is attached to affected check results.
- Every P3 check consumes injected `ArtworkModel` and `ProductSpec` data. The runner reports non-applicable rules as skipped with a reason; the only check allowed to call the provider is `llm_judgment`, which cannot return fail.
- The Section 9.2 defect coverage and per-check pass/fail tests run without the full extraction pipeline so rule behavior remains independently testable.

## P4

- Triage is a pure transformation of a raw check result, its rule, and explicit extraction-quality metadata. Margin and confidence defaults come from the Section 9.2 environment settings; missing-item failures require an `absent_verified` result.
- Evidence paths in `report.json` are relative to the run directory, keeping the JSON deterministic across equivalent runs. The HTML embeds crops and annotated pages as data URIs so it remains a single file.
- The Section 9.3 evaluator uses deterministic synthetic `ArtworkModel` fixtures and a local cache response for the judgment check; it does not depend on an OCR executable, live VLM, or network provider.

## P5

- Streamlit runs persist analysis state and human disposition notes beneath `runs/ui/<run-id>/`, allowing a saved run and its notes to be reopened after refresh.
- Accept/override decisions are recorded alongside, but do not rewrite, the automated check verdict or release readiness.
- Rulebook threshold edits update the saved rulebook and re-run only the edited rule. The report is then rebuilt from the stored results.
- Cache mode defaults to checked-in fixtures for synthetic packs. Live mode remains dependent on injected provider callbacks; no external API client is configured by default.

## P6

- The provider remains callback-based; no vendor-specific live model client is configured. Cache mode supports recorded agent turns, while arbitrary uncached questions require a configured live provider or a matching fixture.
- Clause lookups with a focused finding are deterministic and quote the selected rule verbatim. Legal/conformity questions are refused rather than answered with a compliance conclusion.

## P7

- The Section 9.3 metrics use injected synthetic extraction models and cached judgment responses. They validate rule, triage, and report behavior, but do not measure end-to-end OCR/VLM extraction accuracy.
- The three additional audit packs are kept under `runs/audit/`; their ground truth covers the planted rule only, so they are not included in the 16-pack aggregate metrics.
