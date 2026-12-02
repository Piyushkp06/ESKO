from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Verdict(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    REVIEW = "needs_review"


class BBox(BaseModel):
    page: int = Field(ge=1)
    x0: float = Field(ge=0, le=1)
    y0: float = Field(ge=0, le=1)
    x1: float = Field(ge=0, le=1)
    y1: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def ordered_coordinates(self) -> BBox:
        if self.x0 > self.x1 or self.y0 > self.y1:
            raise ValueError("bbox coordinates must be ordered")
        return self


class Quantity(BaseModel):
    value: float
    unit: str


class PageInfo(BaseModel):
    image_path: str
    dpi: float | None = None
    width_mm: float | None = None
    height_mm: float | None = None
    mm_per_px: float | None = None
    mm_per_px_x: float | None = None
    mm_per_px_y: float | None = None
    box_type: Literal["trim", "crop", "media", "raster"] | None = None
    box_points: tuple[float, float, float, float] | None = None
    reason_codes: list[str] = Field(default_factory=list)


class TextBlock(BaseModel):
    id: str
    text: str
    bbox: BBox
    panel: str | None = None
    font_size_pt: float | None = None
    font_name: str | None = None
    x_height_mm: float | None = None
    cap_height_mm: float | None = None
    height_method: Literal["vector_metrics", "pixel_measure", "estimate"]
    bold: bool | None = None
    color_rgb: tuple[int, int, int] | None = None
    bg_rgb: tuple[int, int, int] | None = None
    confidence: float = Field(ge=0, le=1)
    source: Literal["vector", "ocr", "vlm"]
    reason_codes: list[str] = Field(default_factory=list)
    child_ids: list[str] = Field(default_factory=list)


class OCRWord(BaseModel):
    text: str
    bbox: BBox
    confidence: float = Field(ge=0, le=1)


class NutritionRow(BaseModel):
    nutrient: str
    per_100: float
    per_serving: float | None = None
    pct_rda: float | None = None
    unit: str | None = None


class AllergenStatement(BaseModel):
    kind: Literal["contains", "may_contain"]
    allergens: list[str] = Field(default_factory=list)


class TextExtractionResult(BaseModel):
    blocks: list[TextBlock] = Field(default_factory=list)
    reason_codes: list[str] = Field(default_factory=list)


class VisualElement(BaseModel):
    id: str
    kind: str
    bbox: BBox
    panel: str | None = None
    width_mm: float = Field(ge=0)
    height_mm: float = Field(ge=0)
    dominant_rgb: tuple[int, int, int] | None = None
    detect_confidence: float = Field(ge=0, le=1)
    detect_methods: list[str] = Field(default_factory=list)


class Panel(BaseModel):
    name: str
    bbox: BBox
    width_mm: float | None = Field(default=None, ge=0)
    height_mm: float | None = Field(default=None, ge=0)
    area_cm2: float | None = Field(default=None, ge=0)


class ExtractedFields(BaseModel):
    net_quantity: Quantity | None = None
    nutrition_per_100: dict[str, float] = Field(default_factory=dict)
    nutrition_rows: list[NutritionRow] = Field(default_factory=list)
    ingredients: list[str] = Field(default_factory=list)
    allergens: list[str] = Field(default_factory=list)
    allergen_statements: list[AllergenStatement] = Field(default_factory=list)
    claims: list[str] = Field(default_factory=list)
    license_no: str | None = None
    license_position: str | None = None
    gtin: str | None = None
    manufacturer: str | None = None


class BarcodeResult(BaseModel):
    gtin: str
    format: Literal["EAN-13", "UPC-A"]
    bbox: BBox
    width_mm: float = Field(ge=0)
    check_digit_valid: bool
    confidence: float = Field(ge=0, le=1)


class ArtworkModel(BaseModel):
    pages: list[PageInfo] = Field(default_factory=list)
    panels: list[Panel] = Field(default_factory=list)
    text: list[TextBlock] = Field(default_factory=list)
    elements: list[VisualElement] = Field(default_factory=list)
    barcodes: list[BarcodeResult] = Field(default_factory=list)
    fields: ExtractedFields = Field(default_factory=ExtractedFields)


class ProductSpec(BaseModel):
    sku: str
    name: str
    market: str
    category: str
    net_quantity: Quantity
    ingredients: list[str] = Field(default_factory=list)
    allergens: list[str] = Field(default_factory=list)
    nutrition_per_100: dict[str, float] = Field(default_factory=dict)
    serving_size: Quantity | None = None
    gtin: str | None = None
    fssai_license: str | None = None
    allowed_claims: list[str] = Field(default_factory=list)


class CheckSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    all: list[CheckSpec] | None = None

    @model_validator(mode="after")
    def valid_check_shape(self) -> CheckSpec:
        if (self.type is None) == (self.all is None):
            raise ValueError("CheckSpec must define exactly one of type or all")
        if self.type is not None and not self.type.strip():
            raise ValueError("CheckSpec.type cannot be empty")
        if self.all is not None and not self.all:
            raise ValueError("CheckSpec.all cannot be empty")
        return self


class SourceRef(BaseModel):
    doc: str
    clause: str | None = None
    quote: str


class Rule(BaseModel):
    id: str
    title: str
    category: str
    severity: Literal["legal_mandatory", "numeric_match", "brand", "advisory"]
    markets: list[str] = Field(default_factory=list)
    applies_if: dict[str, Any] | None = None
    check: CheckSpec
    source: SourceRef
    why_it_matters: str = ""
    fix_template: str = ""
    auto_fail_allowed: bool = True


class EvidenceRef(BaseModel):
    bbox: BBox
    crop_path: str | None = None
    label: str


class Finding(BaseModel):
    id: str
    rule_id: str
    verdict: Verdict
    confidence: float = Field(ge=0, le=1)
    reason_codes: list[str] = Field(default_factory=list)
    observed: dict[str, Any] = Field(default_factory=dict)
    expected: dict[str, Any] = Field(default_factory=dict)
    evidence: list[EvidenceRef] = Field(default_factory=list)
    explanation: str = ""
    fix: str = ""
