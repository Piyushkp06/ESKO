# PackGuard offline demo

The demo runs without network access by replaying the checked-in responses in
`tests/fixtures/llm_cache/`. Python 3.11 and the project dependencies must
already be installed.

## Run the evaluation and cached demo flows

From the repository root, run:

```powershell
mingw32-make demo
```

The command generates the 16 PDFs and matching JSON ground truth, runs the
Section 9.3 evaluation, compiles and dry-runs a sample rule, and executes a
cached chat/what-if turn. Expected outcomes:

- Every Section 9.3 metric meets its target and the command exits successfully.
- Pack 1 is clean; pack 2 has a net-quantity unit mismatch; pack 10 has near-
  threshold text and the cached what-if output shows the recalculated height.
- The transcript cites the affected finding and rule IDs.
- The compiler sample writes a rulebook to `runs/demo/compiler/rulebook.yaml`.

Reports are written under `runs/p7/`, including:

- `runs/p7/pack_01_clean/report.html`
- `runs/p7/pack_02_unit_mismatch/report.html`
- `runs/p7/pack_10_near_threshold_text/report.html`
- `runs/p7/pack_15_cross_panel_quantity/report.html`
- `runs/p7/pack_16_low_contrast_illustrated_ingredients/report.html`

## Streamlit walkthrough

Start the app:

```powershell
streamlit run packguard/ui/app.py
```

Use cache mode and the checked-in cache folder (`tests/fixtures/llm_cache/`).
For PDF text extraction, install Tesseract locally as described in the README.
Upload these exact generated files and select the listed YAML inputs:

| Purpose | Artwork to upload | Product spec | Rulebook | Expected result |
| --- | --- | --- | --- | --- |
| Clean baseline | `runs/p7/generated/pack_01_clean.pdf` | `data/specs/demo.yaml` | `data/rulebooks/in_fssai_demo.yaml` | No net-quantity or minimum-height failure |
| Unit mismatch | `runs/p7/generated/pack_02_unit_mismatch.pdf` | `data/specs/pack_02_unit_mismatch.yaml` | `data/rulebooks/in_fssai_demo.yaml` | Net-quantity check reports `500 g` against the `500 ml` spec |
| Near-threshold what-if | `runs/p7/generated/pack_10_near_threshold_text.pdf` | `data/specs/demo.yaml` | `data/rulebooks/in_fssai_demo.yaml` | Front-panel text is near the minimum; chat can evaluate a 10% shrink scenario |
| Cross-panel mismatch | `runs/p7/generated/pack_15_cross_panel_quantity.pdf` | `data/specs/pack_15_cross_panel_quantity.yaml` | `data/rulebooks/in_fssai_demo.yaml` | Front/back quantities disagree |
| Low-contrast ingredients | `runs/p7/generated/pack_16_low_contrast_illustrated_ingredients.pdf` | `data/specs/demo.yaml` | `data/rulebooks/company_brand_demo.yaml` | Ingredients contrast is flagged for review |

These are synthetic demonstration artworks. The UI exercises extraction and
review on the uploaded PDFs; its results need not be identical to the injected
data evaluation reports.

## Rule compiler sample

Open the Rulebook tab while cache mode is selected, paste the following text,
and click **Compile and dry-run on pack 1**:

```text
Section 1 - Legibility
The net quantity statement must be clearly visible on the front panel.
```

The compiled quote should match the source sentence exactly. Review the
candidate and explicitly accept it before saving. The saved rulebook appears at
`runs/compiled/rulebook.yaml`. The offline compiler cache is keyed to this exact
text and its pasted-document name.

## What the packs demonstrate

- Packs 1–9 cover clean artwork and planted defects.
- Packs 10–13 cover near-threshold text, supported claim/allergen baits, and a
  low-resolution scan.
- Packs 14–16 cover a tagline claim, front/back quantity disagreement, and
  low-contrast ingredients on an illustrated background.

Rulebook thresholds are illustrative. This demo is not legal advice.
