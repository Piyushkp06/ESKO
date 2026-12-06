# PackGuard

**AI-assisted packaging artwork compliance reviewer** with deterministic rule evaluation, evidence-grounded findings, and human-in-the-loop sign-off.

**Live App:** [https://eskoaiforge.streamlit.app/](https://eskoaiforge.streamlit.app/)

PackGuard ingests packaging artwork (PDF, PNG, JPEG), extracts text, layout, nutrition, barcode, and visual elements, compares them against an approved product specification (**YAML or Excel `.xlsx`**) and regulatory/brand rulebooks, and generates auditable **HTML/JSON reports** with cropped visual evidence and annotated page overlays.

> **Important:** Built-in FDA (`us_fda_demo.yaml`) and FSSAI (`in_fssai_demo.yaml`) rulebooks are illustrative demo checks, not complete transcriptions of regulatory law. PackGuard is a review assistant—final compliance decisions remain the responsibility of qualified regulatory reviewers.

---

## Verified Benchmark & Test Results

PackGuard is designed for **zero false-FAILs on clean packs**, **100% evidence completeness**, and **deterministic** rule execution:

| Metric | Measured Result | Target | Status |
| --- | --- | --- | --- |
| **False-FAIL rate (overall)** | `0.00%` (clean pack FAILs: `0`) | `0` on clean pack; `<= 2%` | PASS |
| **Defect recall** | `100.00%` | `>= 95%` | PASS |
| **FAIL recall** | `100.00%` | `>= 85%` | PASS |
| **FAIL precision** | `100.00%` | `>= 95%` | PASS |
| **Review load** | `9.38%` | `<= 25%` | PASS |
| **Evidence completeness** | `100.00%` | `100%` | PASS |
| **Determinism** | `100%` | `100%` | PASS |

- **Automated test suite (`python -m pytest`):** covers ingestion, extraction, rule engine, triage, UI state/portability, vector RAG, grounded chat, rule compiler, XLSX spec parsing, and QA checks.
- **Evaluation suite (`python eval/run_eval.py`):** runs 16 synthetic packs (`pack_01_clean` through `pack_16_low_contrast_illustrated_ingredients`) against ground-truth expectations. *(Note: `eval/run_eval.py` evaluates the rule engine and reporting deterministically using injected extraction models rather than live OCR.)*

---

## Architecture & Pipeline

```mermaid
flowchart LR
    A["Artwork (PDF / PNG / JPG)"] --> B["Ingest & OCR (PyMuPDF + Tesseract/Paddle)"]
    S["Product Spec (YAML / XLSX)"] --> E["Deterministic Rule Engine"]
    R["Rulebooks (Regulation + Supplemental YAML)"] --> E
    B --> C["Extraction (Panels, Nutrition, Net Qty, Barcodes, Symbols)"]
    C --> E
    E --> T["Triage (PASS / FAIL / NEEDS_REVIEW)"]
    T --> V["Evidence Crops & Annotated Page Overlays"]
    V --> O["HTML & JSON Reports + Streamlit UI + Grounded Chat"]
```

### Core Design Principles
1. **Spec-vs-Artwork Separation:** Expected values (net quantity, ingredients, allergens, GTIN, nutrition, allowed claims) come from an explicit product spec—never guessed from the artwork.
2. **Deterministic First, LLM Where Needed:** Numeric math, unit conversions, barcode check digits, cross-panel consistency, and text height checks are 100% deterministic. LLMs (Groq) are isolated behind a provider abstraction (`mock`, `cache`, `live`) for visual symbol detection, absence verification, subjective claim review, and grounded Q&A.
3. **Conservative Triage:** Missing or low-confidence extractions downgrade to `NEEDS_REVIEW` rather than emitting false `FAIL`s.
4. **In-Memory Vector RAG for Grounded Chat (`packguard/chat/rag.py`):** Indexes regulation rules, artwork panel text, report findings, and product specs into 512-dim TF-IDF + character-trigram hashed `numpy` embeddings (`RagIndex`) and retrieves only the top-K cosine-similar chunks (`top_k=4`, `max_chars=1800`)—keeping Groq prompts compact (~5–20 ms local retrieval, zero external embedding API calls, and preventing `HTTP 413` token-limit errors).
5. **Lossless Image & OCR Caching:** Page images are decoded once per page for PDF glyph measurement (`pdf_loader.py`) and evidence cropping (`html_report.py` / `crops.py`), and `absence.py` skips redundant 2× upscaling on already high-resolution (`>= 3500 px`) 300-DPI pages—cutting local CPU processing on a 97-MP carton PDF from ~115s to **42.22s** (`load_pdf`: 47.84s → 7.49s, `write_report`: 29.03s → 9.15s, `triage`: 23.96s → 10.14s) with identical output quality.
6. **Verbatim Citation Enforcement:** The Rule Compiler rejects candidate rules whose source quote does not appear verbatim in the source regulation document.

---

## Repository Structure

```text
packguard/
├── cli.py                 # CLI entrypoint (`packguard run ...`)
├── config.py              # Environment & Settings loader (.env)
├── models.py              # Pydantic schemas (ArtworkModel, ProductSpec, Rule, Finding)
├── specs.py               # Product spec loader (YAML + key-value/tabular/multi-section XLSX)
├── ingest/                # PDF vector text, page rendering, raster scaling, OCR adapters
├── extract/               # Panel mapping, field/nutrition/quantity/barcode/symbol extraction
├── engine/                # Rule runner, triage logic, and pluggable check registry
│   └── checks/            # @register_check handlers (required_text, spec_match, claim_gate, etc.)
├── rules/                 # Rulebook YAML loader, merger, and PDF/DOCX/MD rule compiler
├── evidence/              # Bounding-box crops and annotated page overlays
├── report/                # Jinja2 HTML (self-contained) & JSON report builders
├── llm/                   # Provider interface, GroqAdapter, cache/mock/live modes
├── chat/                  # Vector RAG (`rag.py`), grounded finding Q&A (`agent.py`), and `what_if_scale` tools
├── evaluation/            # Benchmark runner and metric calculations
└── ui/                    # Streamlit web app (`app.py`) and run-state service (`service.py`)
data/
├── rulebooks/             # Comprehensive & demo US FDA (`us_fda_comprehensive.yaml`) and India FSSAI (`in_fssai_comprehensive.yaml`) rulebooks
├── specs/                 # Built-in sample YAML specs (Oat Drink demo & test cases)
└── llm_mock/              # Offline mock fixtures
eval/                      # 16-pack benchmark runner (`run_eval.py`)
tools/                     # End-to-end demo runner (`run_demo.py`)
tests/                     # Pytest test suite
```

---

## Quickstart (Local Setup)

### 1. Prerequisites
- **Python 3.11** (`>=3.11,<3.12`)
- **Tesseract OCR** (for raster images or scanned PDFs without vector text; PDFs with embedded text work out of the box):
  - **Windows:** `winget install --id UB-Mannheim.TesseractOCR --exact` (auto-detected at `C:\Program Files\Tesseract-OCR\tesseract.exe`)
  - **Ubuntu/Debian:** `sudo apt-get install tesseract-ocr`
  - **macOS:** `brew install tesseract`

### 2. Install
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

### 3. Configure Environment (Optional for `live` Groq Mode)
Copy `.env.example` to `.env` and add your Groq API key if using `live` mode:
```env
LLM_PROVIDER=groq
LLM_MODE=cache
GROQ_API_KEY=gsk_your_key_here
GROQ_MODEL=openai/gpt-oss-20b
GROQ_VISION_MODEL=qwen/qwen3.8-27b
```
> **Note:** `mock` and `cache` modes work completely offline without any API key.

---

## Usage

### Option A: Streamlit Web App
Use the hosted app at **[https://eskoaiforge.streamlit.app/](https://eskoaiforge.streamlit.app/)** or run it locally:

```powershell
streamlit run packguard/ui/app.py
```
Open `http://localhost:8501` and configure the sidebar:
1. **Upload artwork:** PDF, PNG, or JPG proof.
2. **Upload product spec (YAML or XLSX):** Upload a verified `.yaml`, `.yml`, or `.xlsx` product specification.
3. **Regulation:** Select **INDIA Regulation** (`in_fssai_comprehensive.yaml`, 13 rules) or **US Regulation** (`us_fda_comprehensive.yaml`, 11 rules).
4. Click **Run** and track the live `%` progress bar to inspect the readiness banner (`READY`, `READY_PENDING_REVIEW`, `NOT_READY`), KPI cards, findings, cropped evidence, annotated artwork viewer, rulebook coverage, and grounded chat.

### Option B: Command-Line Interface (`packguard`)
```powershell
packguard run `
  --artwork .\runs\p7\generated\pack_01_clean.pdf `
  --spec .\data\specs\pack_01_clean.yaml `
  --rulebook .\data\rulebooks\in_fssai_demo.yaml `
  --llm-mode mock `
  --out .\runs\cli_check
```
Outputs `report.html`, `report.json`, `annotated/page_*.png`, and `evidence/*.png`, and prints JSON summary counts to stdout.

---

## Product Specification Formats (`YAML` & `XLSX`)

Required `ProductSpec` fields: `sku`, `name`, `market`, `category`, `net_quantity`.  
Optional fields: `ingredients`, `allergens`, `nutrition_per_100`, `serving_size`, `gtin`, `fssai_license`, `allowed_claims`.

### YAML Example
```yaml
sku: SAMPLE-001
name: Granola Berry Crunch
market: US
category: granola
net_quantity:
  value: 480
  unit: g
ingredients: [Organic Wholegrain Oat Flakes, Almonds, Honey]
allergens: [Almonds, Oats]
nutrition_per_100:
  energy_kcal: 445
  protein_g: 9.0
  fat_g: 15.0
  sugars_g: 15.0
gtin: "120000000036"
allowed_claims: [USDA Organic, No Added Sugar, GMO Free]
```

### Excel (`.xlsx`) Support
`packguard/specs.py` supports three common `.xlsx` layouts:
- **2-column Key-Value sheets** (`Field` / `Value`, or `Observed` / `Expected`).
- **Tabular sheets** (header row + data row, including split columns like `net_quantity_value` and `net_quantity_unit`).
- **Multi-section Label Specification sheets** (side-by-side field pairs such as `Label Identifier`, `Product Name`, `Country of Market`, `Package Size / Net Weight`, `UPC / Barcode`, `Ingredient List`, `Allergen Information`, `Front/Back Panel Claims & Certifications`, plus an embedded `Nutrient Composition` table with a `100g` or `1000g` column or a separate `Nutrition` sheet).

---

## Deploying to Streamlit Community Cloud

1. Push the repository to GitHub (includes `packages.txt` with `tesseract-ocr` for Linux container support).
2. In Streamlit Cloud, set the main file path to `packguard/ui/app.py`.
3. Add your secrets in **App Settings → Secrets** as top-level TOML (no extra inner quotes):
   ```toml
   GROQ_API_KEY = "gsk_your_actual_key_here"
   LLM_MODE = "live"
   ```

---

## Replicating Tests, Benchmarks, & Demos

Run all verification commands from the repository root:

```powershell
# 1. Full unit & integration test suite
python -m pytest

# 2. 16-pack deterministic evaluation benchmark
python eval/run_eval.py

# 3. End-to-end demo (eval + cached chat + rule compiler)
python tools/run_demo.py
```

---

## Extending PackGuard

### Adding a New Check Type
1. Create a handler in `packguard/engine/checks/<check_name>.py` and decorate it with `@register_check("<check_name>")`.
2. Accept `(rule: Rule, artwork: ArtworkModel, spec: ProductSpec, provider: LLMProvider | None = None)`.
3. Return a `CheckResult` with `verdict` (`pass`, `fail`, `needs_review`), `reason_codes`, `observed`, `expected`, and `evidence`.
4. Add unit tests in `tests/`.

### Compiling Rules from Regulation Documents
Use the **Rulebook** tab in the UI to upload a PDF, DOCX, Markdown, or TXT regulation document, extract candidate rules, edit/approve them, and save them into `runs/compiled/` as supplemental YAML rulebooks.

---

## Configuration Reference

| Variable | Purpose | Default |
| --- | --- | --- |
| `LLM_MODE` | Default provider mode: `mock`, `cache`, or `live` | `cache` |
| `LLM_PROVIDER` | Provider used by Live mode | `groq` |
| `GROQ_API_KEY` | Groq API credential (also checks `LLM_API_KEY` and `st.secrets`) | Unset |
| `GROQ_MODEL` | Groq text model | `openai/gpt-oss-20b` |
| `GROQ_VISION_MODEL` | Groq vision model | `qwen/qwen3.8-27b` |
| `LLM_CACHE_DIR` | Directory for cached JSON LLM responses | `runs/llm_cache` |
| `OCR_ENGINE` | OCR backend: `tesseract`, `paddle`, or `auto` | `tesseract` |
| `TESSERACT_CMD` | Explicit path to `tesseract` executable | Auto-detected |
| `OCR_MIN_CONF` | Minimum OCR confidence threshold | `0.85` |
| `RENDER_DPI` | PDF rasterization resolution | `300` |

For architectural decisions and project history, see [DECISIONS.md](DECISIONS.md), [DEMO.md](DEMO.md), and [TODO.md](TODO.md).
