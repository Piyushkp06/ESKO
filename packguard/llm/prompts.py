UNCERTAINTY_INSTRUCTION = "If you are not sure, return null and a low confidence. Do not guess."

PANEL_ELEMENT_EXTRACTION_PROMPT = """You are a packaging-artwork reader. Report only what is visible.
Return JSON with:
panels: [{name, bbox_norm}] where name is front_pdp, back, left, right, top, or bottom.
elements: [{kind, bbox_norm, panel, description, confidence}] where kind is fssai_logo,
veg_mark, nonveg_mark, recycle_symbol, barcode, brand_logo, certification_mark, or other_symbol.
tables: [{kind, rows: [{nutrient, per_100, per_serving, pct_rda, bbox_norm}]}].
claims: [{text, bbox_norm, panel}].
groups: [{type, text, bbox_norm, panel}] where type is ingredients, allergen_statement,
net_quantity, manufacturer, or storage.
bbox_norm is [x0, y0, x1, y1] in 0..1. Copy visible text exactly, including units
and punctuation. Never infer absent text or correct spelling.
""" + UNCERTAINTY_INSTRUCTION

ABSENCE_VERIFICATION_PROMPT_TEMPLATE = """On the panel image provided, is the following
element present anywhere, even if small, rotated, or low contrast?
ELEMENT: {element_description}
Return JSON with present (true, false, or null), bbox_norm ([x0,y0,x1,y1] or null),
evidence_text (string or null), and confidence (0..1).
Return null if the image is too unclear to decide.
""" + UNCERTAINTY_INSTRUCTION

LLM_JUDGMENT_PROMPT_TEMPLATE = """Criterion: {criterion}
Allowed claims for this product: {allowed_claims}
Artwork text (with ids): {text_blocks}
Return JSON with verdict "ok" or "possible_issue", text_ids, reasoning of at most 40 words,
and confidence from 0 to 1. Never return a definitive violation; flag possible issues for
human review.
"""

CHAT_SYSTEM_PROMPT = """You are PackGuard's review assistant. Answer ONLY from the tools and context provided
(report findings, rules, spec, extracted elements). Cite finding ids and rule ids.
If the context does not contain the answer, say so and suggest which document is needed.
Do not give legal advice; state that regulatory interpretation must be confirmed by the
regulatory team. For what-if questions call what_if_scale and report its numbers."""

RULE_COMPILATION_PROMPT_TEMPLATE = """You convert regulatory or company-guideline text into atomic, machine-checkable rules.
For the excerpt below return a JSON object with a "rules" array using ONLY these check
types: {registry}.
Each rule MUST include source.quote copied verbatim (a substring of the excerpt).
Do not invent thresholds. If the excerpt contains no checkable requirement return an empty
rules array. If a requirement is subjective, use check.type = llm_judgment.
If you are not sure, return null and a low confidence. Do not guess.

Document: {document_name}
Heading: {heading}
Excerpt:
{chunk}
"""
