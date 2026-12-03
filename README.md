# PackGuard

PackGuard is a review assistant for packaging artwork. It extracts text and
visual information, compares it with a product specification and a selected
rulebook, then produces findings with evidence and a report. A person must
review the findings; PackGuard does not make a legal determination.

> **Important:** The built-in FDA and FSSAI YAML rulebooks contain illustrative
> demo checks. They are not complete transcriptions of the supplied regulation
> PDFs and do not establish that artwork complies with the law. Verify
> requirements against the applicable source documents and qualified reviewers.

## What works today

- Artwork input: PDF, PNG, or JPEG.
- Product specification: built-in YAML examples or a YAML file you upload.
- Regulation profile: choose the US FDA profile or the India FSSAI profile.
  The selected profile sets the market and loads its matching demo rulebook.
- Optional supplementary YAML rules: company/internal rules can be added
  separately from the selected regulation.
- Reports: HTML and JSON reports, annotated pages, evidence crops, and saved
  human decision notes.
- Offline demonstrations: cached or mock responses are available for the
  checked-in demo material.

The supplied regulation PDFs are human reference documents; the application
does not parse or automatically apply their full contents. The XLSX content
sheet is not an accepted artwork or product-spec upload. Create or edit a YAML
product spec from verified product data before running a review.

## Requirements

- Windows, macOS, or Linux.
- Python 3.11.
- Tesseract OCR for raster artwork or PDFs without usable vector text. PDFs with
  extractable vector text may not need OCR.
- GNU Make is optional. On Windows, use `mingw32-make` if installed, or run the
  Python commands directly.

PackGuard uses headless OpenCV; a desktop OpenGL library such as `libGL` is not
required.

## Install

From the repository root, open PowerShell and run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Install Tesseract separately if you will review raster artwork. On Windows,
you can install the UB-Mannheim build with:

```powershell
winget install --id UB-Mannheim.TesseractOCR --exact
```

PackGuard auto-detects the default Windows installer location,
`C:\Program Files\Tesseract-OCR\tesseract.exe`. For a custom location, add its
directory to `PATH` or set `TESSERACT_CMD` to the executable path. Confirm it
is available with:

```powershell
tesseract --version
```

PackGuard does not download OCR models. PaddleOCR can be used when its model
files are already installed locally; set the model-directory variables listed
under [Configuration](#configuration).

## Launch the web app

From the repository root, with the virtual environment active:

```powershell
streamlit run packguard/ui/app.py
```

Open the local address printed by Streamlit, usually `http://localhost:8501`.
Keep the terminal running while you use the page.

### Choose the sidebar options

For each new review:

1. **Upload artwork:** choose the PDF, PNG, or JPG artwork. Use the actual
   artwork/proof—not a content spreadsheet.
2. **Product facts:** choose a matching YAML file under `data/specs/`, or
   upload a product spec YAML containing verified data for this exact product.
   The spec is the expected-value baseline for ingredients, quantity,
   nutrition, allergens, GTIN, and claims; it is not inferred from the artwork.
   Review the product facts shown in the sidebar before running. The built-in
   specs are examples only; `demo.yaml` describes the Oat Drink demo.
3. **Regulation:** choose the market that applies:
   - **United States — FDA Food Labeling Guide** for US-market artwork.
   - **India — FSSAI Packaging and Labelling Regulations** for India-market
     artwork.

   This also sets the market used by checks. The matching demo rulebook is
   illustrative, not a complete transcription of the regulation.
4. **Optional supplemental rules:** leave this as **None** unless you have
   applicable company or internal YAML rules. An uploaded supplemental
   rulebook is combined with the selected regulation profile.
5. **Physical scale:** this appears only for PNG/JPG artwork. Select **DPI** if
   the image's DPI is known, **Pack dimensions (mm)** if the physical width and
   height are known, or **Unknown** if neither is available. Unknown scale can
   result in text-height checks needing review. PDFs do not show this control.
6. **LLM mode:** **Live** uses Groq when `GROQ_API_KEY` is configured; it sends
   artwork images and review context to Groq. Use **Cache** for local-only
   demos. For uncached artwork, local text/template extraction is used and
   passing findings are marked for human review.
7. Click **Run**. Review the readiness banner, findings, evidence crops, and
   report. Human accept/override decisions require a note and are saved with
   the run.

Runs are saved under `runs/ui/`. The Summary tab provides HTML, JSON, and
annotated-image downloads. The Findings tab shows observed versus expected
values and evidence. Use the Artwork viewer to inspect evidence locations, and
the Chat tab for cached, grounded demo conversations.

### Example: supplied granola carton

The repository includes [granola_us.yaml](granola_us.yaml), a minimal sample
spec for the supplied Dancing Fish US carton. It uses the product name,
US market, and 480 g net quantity from the content sheet. Its sample SKU is an
internal placeholder; uncertain ingredients, allergens, serving size, and
nutrition values are intentionally omitted.

In the UI, upload the carton PDF, upload `granola_us.yaml`, choose the US FDA
profile, leave supplemental rules as **None**, and click **Run**. The previously
tested result was one pass, one needs-review, and zero fails. The quantity
finding remained in review because the artwork contains a standalone “480g”
that the extractor could not confidently associate with the net-quantity
field. The content sheet also describes the artwork as a draft/in-review
dieline proof.

### Run the granola example from PowerShell

The CLI's `mock` mode uses local fixtures and makes no API call:

```powershell
python -m packguard.cli run `
  --artwork "$env:USERPROFILE\Downloads\DancingFish_Granola_Berry_US_Carton 1 (1)f953358.pdf" `
  --spec .\granola_us.yaml `
  --rulebook .\data\rulebooks\us_fda_demo.yaml `
  --llm-mode mock `
  --out .\runs\supplied-granola
```

The command prints the readiness, finding counts, and HTML report path. CLI
`mock` mode is not offered in the Streamlit sidebar.

## API keys and provider modes

The app loads `.env` from the repository root. Set `GROQ_API_KEY` there to
enable Groq Live mode; the UI selects Live by default when the key is present.
The key is never written to reports or logs. Live requests send uploaded
artwork page images, relevant extracted text, and product/rule context to
Groq. Use Cache mode for local-only processing.

| Mode | Behavior | Suitable use |
| --- | --- | --- |
| `mock` | Uses explicitly supplied in-memory fixtures; no network request. | CLI examples and tests. |
| `cache` | Replays matching JSON responses; a missing visual response uses local extraction and forces passing findings to review. | Offline demos and cautious local-only runs. |
| `live` | Uses the Groq API for text and vision calls, then caches validated responses locally. | New artwork when external processing is approved and configured. |

Custom artwork generally does not have a matching checked-in visual response.
Local text/template extraction can still run, but it does not replace visual
model review; passing findings are therefore downgraded to needs review.
Groq Vision currently defaults to `qwen/qwen3.8-27b`; text calls default to
`openai/gpt-oss-20b`. Override these with `GROQ_VISION_MODEL` and `GROQ_MODEL`.

## Configuration

Set these variables in the process environment before launching the app or CLI:

| Variable | Purpose | Default |
| --- | --- | --- |
| `LLM_MODE` | Default provider mode: `mock`, `cache`, or `live`. | `cache` |
| `LLM_PROVIDER` | Provider used by Live mode. | `groq` |
| `GROQ_API_KEY` | Groq API credential; keep it only in `.env` or the process environment. | Unset |
| `GROQ_MODEL` | Groq text model. | `openai/gpt-oss-20b` |
| `GROQ_VISION_MODEL` | Groq model for artwork/image requests. | `qwen/qwen3.8-27b` |
| `LLM_CACHE_DIR` | Directory containing cached JSON responses. | `runs/llm_cache` |
| `OCR_ENGINE` | OCR backend: `tesseract`, `paddle`, or `auto`. | `tesseract` |
| `TESSERACT_CMD` | Tesseract executable path when it is not on `PATH`. | Auto-detected |
| `PADDLEOCR_DET_MODEL_DIR` | Local PaddleOCR detection model directory. | Unset |
| `PADDLEOCR_REC_MODEL_DIR` | Local PaddleOCR recognition model directory. | Unset |
| `OCR_MIN_CONF` | Minimum OCR confidence used by extraction. | `0.85` |
| `RENDER_DPI` | PDF render resolution. | `300` |

For example, set a cache directory for one PowerShell session with:

```powershell
$env:LLM_CACHE_DIR = ".\tests\fixtures\llm_cache"
```

## Product spec format

Product specs are YAML mappings. Required fields are `sku`, `name`, `market`,
`category`, and `net_quantity`. Other fields may be omitted when unknown; do not
invent values to make a run pass.

```yaml
sku: SAMPLE-001
name: Example Product
market: US
category: snack
net_quantity:
  value: 250
  unit: g
ingredients: []
allergens: []
nutrition_per_100: {}
allowed_claims: []
```

Supported quantity units depend on the parser, including `g`, `kg`, `ml`, `l`,
and common ounce units. The regulation selection in the UI overrides the spec's
`market` for that run.

## Command-line review

Run a PDF or image against a spec and rulebook:

```powershell
python -m packguard.cli run `
  --artwork .\path\to\artwork.pdf `
  --spec .\path\to\product.yaml `
  --rulebook .\data\rulebooks\us_fda_demo.yaml `
  --llm-mode mock `
  --out .\runs
```

Use the matching rulebook for the product market:

- US: `data/rulebooks/us_fda_demo.yaml`
- India: `data/rulebooks/in_fssai_demo.yaml`

Add `--panels .\path\to\panels.json` to provide manual panel locations. Raster
artwork scale is configured in the UI; for CLI raster input, use the relevant
loader/API or provide a PDF with known page dimensions.

## Reports and saved runs

Each run produces `report.html` and `report.json`, plus evidence crops and
annotated page images. HTML reports embed their images so they can be opened
offline. The Streamlit UI saves a reloadable run state and human decision notes
under `runs/ui/<run-id>/`.

Readiness values:

- `READY`: no blocking fail or pending review.
- `READY_PENDING_REVIEW`: a human needs to inspect one or more findings.
- `NOT_READY`: at least one blocking failure.

These are workflow statuses, not legal approval.

## Tests, evaluation, and demo

From the repository root:

```powershell
python -m pytest
python eval/run_eval.py
python tools/run_demo.py
```

Or, if GNU Make is installed:

```powershell
mingw32-make test
mingw32-make eval
mingw32-make demo
```

The offline demo generates 16 synthetic packs and matching ground truth,
evaluates them, then runs cached compiler and chat examples. See
[DEMO.md](DEMO.md) for generated inputs and expected results. Evaluation uses
injected extraction models to test the rule engine and reports; it is not a
measure of real-world OCR or visual-model accuracy.

## Rulebooks and adding checks

Rulebooks live under `data/rulebooks/`. Each rule has a unique ID, title,
category, severity, check definition, and a source citation. For new rules,
quote the source document verbatim and verify each threshold with a qualified
reviewer. Multiple checks can be combined with `all`; `markets` and `applies_if`
control when a rule runs.

The Rulebook tab can compile a PDF, DOCX, Markdown, or text document into
candidate rules. Review and accept/edit/reject candidates before saving; the
compiler rejects citations that are not verbatim in the source chunk. Compiled
rules are supplementary and do not replace the selected FDA/FSSAI profile.

To add a check type, add one module under `packguard/engine/checks/`, register
it with `@register_check("name")`, and add focused tests. Check handlers receive
a `Rule`, `ArtworkModel`, and `ProductSpec`; only the judgment check is allowed
to use an LLM provider.

## Limitations

- Demo rulebooks and thresholds are illustrative and incomplete; they are not
  legal advice or a substitute for review against the original regulations.
- The application does not currently load or parse the supplied FDA/FSSAI PDFs
  automatically.
- OCR and visual extraction can miss or misread text, especially on low-quality,
  outlined, complex, or multilingual artwork. Review the evidence crops.
- The evaluation is deterministic and uses injected extraction data; its
  metrics do not establish extraction accuracy on arbitrary packaging.
- Cached LLM responses only cover recorded cache keys. New artwork may need a
  new fixture or a configured provider adapter.
- Live API calls are unavailable until an adapter is supplied. An API key by
  itself is not enough.
- Final regulatory decisions and approval remain the responsibility of
  qualified people.

Project progress is listed in [TODO.md](TODO.md), and implementation decisions
are recorded in [DECISIONS.md](DECISIONS.md).
