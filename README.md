<div align="center">

# 🛡️ PackGuard

### Deterministic-First, AI-Assisted Packaging Artwork Compliance Reviewer

[![Live App](https://img.shields.io/badge/Live_App-eskoaiforge.streamlit.app-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://eskoaiforge.streamlit.app/)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-Pytest_Verified-188038?style=for-the-badge&logo=pytest&logoColor=white)](#replicating-tests-benchmarks--demos)
[![False-FAIL Rate](https://img.shields.io/badge/False--FAIL_Rate-0.00%25-0E7C86?style=for-the-badge)](#verified-benchmarks--performance)

**Zero False-FAILs · 100% Evidence-Grounded · In-Memory Vector RAG · Human-in-the-Loop Sign-Off**

[Live Demo](https://eskoaiforge.streamlit.app/) · [Architecture](#architecture--pipeline) · [Benchmarks](#verified-benchmarks--performance) · [Quickstart](#quickstart) · [Market Rulebooks](#market-rulebooks) · [Extending](#extending-packguard)

</div>

---

> **Regulatory Disclaimer:** Built-in FDA (`us_fda_demo.yaml`, `us_fda_comprehensive.yaml`) and FSSAI (`in_fssai_demo.yaml`, `in_fssai_comprehensive.yaml`) rulebooks are illustrative checks, not complete transcriptions of regulatory law. PackGuard is a review assistant—final compliance sign-off remains the responsibility of qualified regulatory reviewers.

---

## ✨ Why PackGuard?

| Traditional Manual QA | Pure LLM Wrappers | 🛡️ PackGuard (Hybrid Architecture) |
| :--- | :--- | :--- |
| Slow, manual cross-checks across 50+ carton details | Hallucinated failures & unreliable calorie/unit math | **Deterministic-first** math, units, barcodes & typography |
| Missed defects when dieline guides overlap artwork | Black-box answers with no visual proof | **100% bounding-box evidence crops** & annotated overlays |
| Alert fatigue on complex proofs | Token-limit (`HTTP 413`) crashes on large reports | **Conservative triage** (`NEEDS_REVIEW`) + **512-dim numpy RAG** |

---

## 🏗️ Architecture & Pipeline

```mermaid
flowchart LR
    subgraph IN["1 · Inputs"]
        A["📄 Artwork<br/>PDF · PNG · JPG"]
        S["📊 Product Spec<br/>YAML · Excel (.xlsx)"]
        R["⚖️ Rulebooks<br/>US · INDIA YAML"]
    end

    subgraph EXT["2 · Ingest & Extraction"]
        B["PyMuPDF Vector + 300 DPI<br/>Tesseract / PaddleOCR"]
        C["Panel Mapping · Net Qty<br/>Nutrition · Barcodes · Symbols"]
    end

    subgraph ENG["3 · Rule Engine & Triage"]
        E["@register_check<br/>Deterministic Engine"]
        T["Conservative Triage<br/>PASS · FAIL · NEEDS_REVIEW"]
    end

    subgraph RAG["4 · In-Memory Vector RAG"]
        G["RagIndex<br/>512-dim numpy TF-IDF Embeddings"]
        Q["💬 Grounded Chat<br/>Cosine Top-K + what_if_scale"]
    end

    subgraph OUT["5 · Audit Outputs"]
        V["🖼️ Evidence Crops &<br/>Annotated Overlays"]
        O["📑 Self-Contained HTML / JSON<br/>Human Accept / Override"]
    end

    A --> B --> C --> E
    S --> E
    R --> E
    E --> T --> V --> O
    C --> G
    R --> G
    S --> G
    T --> G
    G -->|"Top-4 Chunks (~600 tokens)"| Q

    style IN fill:#1e293b,stroke:#475569,color:#f8fafc
    style EXT fill:#0f172a,stroke:#38bdf8,color:#f8fafc
    style ENG fill:#0f172a,stroke:#22c55e,color:#f8fafc
    style RAG fill:#0f172a,stroke:#a855f7,color:#f8fafc
    style OUT fill:#0f172a,stroke:#f59e0b,color:#f8fafc
```

### Core Engineering Pillars
1. **Spec-vs-Artwork Separation:** Expected values (`net_quantity`, `ingredients`, `allergens`, `nutrition_per_100`, `gtin`, `allowed_claims`) come strictly from an explicit **YAML** or **Excel (`.xlsx`)** spec—never guessed from the artwork.
2. **Deterministic First, LLM Where Needed:** Macro-to-calorie arithmetic, unit conversions, EAN-13/UPC-A check digits, cross-panel consistency, and x-height typography run deterministically. Groq LLMs handle visual symbol/absence checks, subjective claim review, and grounded Q&A.
3. **In-Memory Vector RAG (`packguard/chat/rag.py`):** Embeds artwork panels, regulation rules, findings, and product specs into **512-dim TF-IDF + character-trigram `numpy` vectors**, retrieving only the top-K cosine-similar chunks (`top_k=4`, `max_chars=1800`) in ~5–20 ms—preventing `HTTP 413` token-limit errors with zero external embedding APIs.
4. **Conservative Triage:** Ambiguous or low-confidence extractions route to `NEEDS_REVIEW` with cropped visual evidence rather than emitting false `FAIL`s.
5. **Verbatim Citation Enforcement:** The Rule Compiler rejects candidate rules whose source quote does not appear verbatim in the regulation source chunk.

---

## 📊 Verified Benchmarks & Performance

### 1. Engine & Triage Regression (`eval/run_eval.py` — 16 Synthetic Packs)
> Evaluates `pack_01_clean` through `pack_16_low_contrast_illustrated_ingredients` deterministically using injected extraction models to isolate rule-engine, math, triage, and evidence accuracy independently of OCR noise.

| Metric | Measured Result | Target | Status |
| :--- | :--- | :--- | :---: |
| **False-FAIL rate (overall)** | **`0.00%`** (`0` FAILs on clean pack) | `0` clean; `<= 2%` | ✅ PASS |
| **Defect recall** | **`100.00%`** | `>= 95%` | ✅ PASS |
| **FAIL recall** | **`100.00%`** | `>= 85%` | ✅ PASS |
| **FAIL precision** | **`100.00%`** | `>= 95%` | ✅ PASS |
| **Review load** | **`9.38%`** | `<= 25%` | ✅ PASS |
| **Evidence completeness** | **`100.00%`** | `100%` | ✅ PASS |
| **Determinism** | **`100%`** | `100%` | ✅ PASS |

### 2. Lossless Pipeline Speedups (`DancingFish_Granola_Berry_US_Carton` · 97-MP 300-DPI PDF)
> Single-pass in-memory page image caching and smart 2× upscaling (`< 3500 px`) eliminate redundant PNG decodes with **100% identical** output quality.

| Pipeline Stage | Before | After | Speedup |
| :--- | :---: | :---: | :---: |
| **PDF Ingestion (`load_pdf`)** | `47.84s` | **`7.49s`** | **6.4× faster** |
| **Report Cropping (`write_report`)** | `29.03s` | **`9.15s`** | **3.1× faster** |
| **Triage & Absence (`verify_absence`)** | `23.96s` | **`10.14s`** | **2.3× faster** |
| **Total Local CPU Pipeline** | `~115s` | **`42.22s`** | **~2.7× faster** |

---

## 🚀 Quickstart

### Prerequisites
- **Python 3.11** (`>=3.11,<3.12`)
- **Tesseract OCR** (for raster images or scanned PDFs without vector text):
  - **Windows:** `winget install --id UB-Mannheim.TesseractOCR --exact` *(auto-detected at `C:\Program Files\Tesseract-OCR\tesseract.exe`)*
  - **Ubuntu/Debian:** `sudo apt-get install tesseract-ocr`
  - **macOS:** `brew install tesseract`

### Local Installation
```powershell
git clone https://github.com/Piyushkp06/ESKO.git
cd ESKO
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Configure `.env` (copy from `.env.example` and add your Groq API key for live mode):
```env
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_your_key_here
GROQ_MODEL=openai/gpt-oss-20b
GROQ_VISION_MODEL=qwen/qwen3.8-27b
```
> `mock` and `cache` CLI/test modes run completely offline without an API key.

---

## 🖥️ Usage

### Option A: Streamlit Web App
Try the hosted app at **[https://eskoaiforge.streamlit.app/](https://eskoaiforge.streamlit.app/)** or launch locally:

```powershell
streamlit run packguard/ui/app.py
```

1. **Upload artwork:** PDF, PNG, or JPG proof.
2. **Upload product spec (YAML or XLSX):** Upload a verified `.yaml`, `.yml`, or `.xlsx` specification.
3. **Regulation:** Choose **INDIA Regulation** (`in_fssai_comprehensive.yaml`, 13 rules) or **US Regulation** (`us_fda_comprehensive.yaml`, 11 rules).
4. Click **Run** and watch the `%` progress bar to inspect:
   - **Summary:** Readiness banner (`READY`, `READY — PENDING REVIEW`, `NOT READY`), 4 KPI cards, blocking/review lists, and HTML/JSON/PNG exports.
   - **Findings:** Observed vs. Required JSON, verbatim rule citations, cropped evidence, and Accept/Override audit forms.
   - **Artwork viewer:** Interactive page overlays with finding highlights.
   - **Rulebook:** Coverage table, threshold tuning, and verbatim-citation Rule Compiler.
   - **Chat:** Per-finding isolated threads powered by `RagIndex` + `what_if_scale`.

### Option B: Command-Line Interface (`packguard`)
```powershell
packguard run `
  --artwork .\runs\p7\generated\pack_01_clean.pdf `
  --spec .\data\specs\pack_01_clean.yaml `
  --rulebook .\data\rulebooks\in_fssai_demo.yaml `
  --llm-mode mock `
  --out .\runs\cli_check
```

---

## ⚖️ Market Rulebooks

<details>
<summary><b>Click to expand US Regulation (11 Rules) & INDIA Regulation (13 Rules)</b></summary>

| US Regulation (`us_fda_comprehensive.yaml`) | INDIA Regulation (`in_fssai_comprehensive.yaml`) |
| :--- | :--- |
| `R-US-001` Nutrition Facts panel is present | `R-IN-001` FSSAI licence number beneath logo |
| `R-US-002` Net quantity matches approved spec | `R-IN-002` Green vegetarian mark on front PDP |
| `R-US-003` Ingredient list is present | `R-IN-003` Minimum text height by PDP area |
| `R-US-004` Allergens declared & consistent | `R-IN-004` Net quantity & lower-third PDP zone |
| `R-US-005` Nutrition values match approved spec | `R-IN-005` Allergen emphasis & Contains statement |
| `R-US-006` Nutrition calorie arithmetic consistent | `R-IN-006` Nutrition values match approved spec |
| `R-US-007` Sugar-free / no-added-sugar claim gate | `R-IN-007` Nutrition calorie arithmetic consistent |
| `R-US-008` Cross-panel net quantity consistency | `R-IN-008` Sugar-free claim threshold (`<= 0.5 g/100g`) |
| `R-US-009` Unsubstantiated claims human review | `R-IN-009` Cross-panel net quantity consistency |
| `R-US-010` Barcode check digit & GTIN match | `R-IN-010` Ingredient list is present |
| `R-US-011` Minimum text height by PDP area | `R-BR-001`–`003` Claims, Brand colour & Barcode |

</details>

---

## 📋 Product Specification Formats (`YAML` & `XLSX`)

<details>
<summary><b>Click to expand YAML schema & supported Excel (.xlsx) layouts</b></summary>

**Required fields:** `sku`, `name`, `market`, `category`, `net_quantity`  
**Optional fields:** `ingredients`, `allergens`, `nutrition_per_100`, `serving_size`, `gtin`, `fssai_license`, `allowed_claims`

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

**Supported `.xlsx` Layouts (`packguard/specs.py`):**
- **2-column Key-Value sheets** (`Field` / `Value`, or `Observed` / `Expected`).
- **Tabular sheets** (header row + data row, including split `net_quantity_value` / `net_quantity_unit`).
- **Multi-section Label Sheets** (side-by-side field pairs like `Label Identifier`, `Product Name`, `Country of Market`, `Package Size / Net Weight`, `UPC / Barcode`, `Ingredient List`, `Allergen Information`, `Claims`, plus embedded `Nutrient Composition` `100g` / `1000g` tables or a `Nutrition` sheet).

</details>

---

## 📁 Repository Structure

```text
packguard/
├── cli.py                 # CLI entrypoint (`packguard run ...`)
├── config.py              # Environment & Settings loader (.env)
├── models.py              # Pydantic v2 schemas (ArtworkModel, ProductSpec, Rule, Finding)
├── specs.py               # YAML + multi-layout Excel (.xlsx) product spec parser
├── ingest/                # PDF vector text, 300-DPI rendering, raster scaling, OCR adapters
├── extract/               # Panel mapping, field/nutrition/quantity/barcode/symbol extraction
├── engine/                # Rule runner, conservative triage, and @register_check handlers
├── rules/                 # Rulebook YAML loader, merger, and verbatim-citation compiler
├── evidence/              # Padded evidence crops, explanations, and annotated page overlays
├── report/                # Self-contained Jinja2 HTML & JSON report builders
├── llm/                   # Provider interface, GroqAdapter, and mock/cache/live modes
├── chat/                  # 512-dim numpy Vector RAG (`rag.py`), agent (`agent.py`), & tools
├── evaluation/            # 16-pack benchmark runner & metric evaluators
└── ui/                    # Streamlit web app (`app.py`) & portable run-state service (`service.py`)
data/
├── rulebooks/             # Comprehensive & demo US FDA and India FSSAI rulebooks
├── specs/                 # Sample YAML specs
└── llm_mock/              # Offline mock fixtures
eval/                      # Evaluation benchmark (`run_eval.py`)
tools/                     # End-to-end demo (`run_demo.py`) & synthetic pack generator
tests/                     # Pytest test suite
```

---

## ☁️ Deploying to Streamlit Community Cloud

1. Push the repository to GitHub (includes `packages.txt` with `tesseract-ocr`).
2. Set the main file path to `packguard/ui/app.py`.
3. Add top-level TOML secrets in **App Settings → Secrets**:
   ```toml
   GROQ_API_KEY = "gsk_your_actual_key_here"
   ```

---

## 🧪 Replicating Tests, Benchmarks, & Demos

```powershell
# Full unit & integration test suite
python -m pytest

# 16-pack deterministic evaluation benchmark
python eval/run_eval.py

# End-to-end demo (eval + cached chat + rule compiler)
python tools/run_demo.py
```

---

## 🧩 Extending PackGuard

1. Create a handler in `packguard/engine/checks/<check_name>.py` decorated with `@register_check("<check_name>")`.
2. Accept `(rule: Rule, artwork: ArtworkModel, spec: ProductSpec, provider: LLMProvider | None = None)` and return a `CheckResult`.
3. Add focused unit tests in `tests/`.

<details>
<summary><b>Configuration Environment Variables</b></summary>

| Variable | Purpose | Default |
| :--- | :--- | :--- |
| `LLM_MODE` | Default CLI mode: `mock`, `cache`, or `live` | `cache` |
| `LLM_PROVIDER` | Provider used by Live mode | `groq` |
| `GROQ_API_KEY` | Groq credential (also checks `LLM_API_KEY` and `st.secrets`) | Unset |
| `GROQ_MODEL` | Groq text model | `openai/gpt-oss-20b` |
| `GROQ_VISION_MODEL` | Groq vision model | `qwen/qwen3.8-27b` |
| `LLM_CACHE_DIR` | Directory for cached JSON LLM responses | `runs/llm_cache` |
| `OCR_ENGINE` | OCR backend: `tesseract`, `paddle`, or `auto` | `tesseract` |
| `TESSERACT_CMD` | Explicit path to `tesseract` executable | Auto-detected |
| `OCR_MIN_CONF` | Minimum OCR confidence threshold | `0.85` |
| `RENDER_DPI` | PDF rasterization resolution | `300` |

</details>

---

<div align="center">
<sub>Architectural decisions and history: <a href="DECISIONS.md">DECISIONS.md</a> · <a href="DEMO.md">DEMO.md</a> · <a href="TODO.md">TODO.md</a></sub>
</div>
