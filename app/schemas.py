"""Pydantic v2 request and response models for BedCheckCV."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

BedType = Literal["auto", "smooth", "textured", "grid"]


def _validate_point(pt: list[float], label: str) -> list[float]:
    if len(pt) != 2:
        raise ValueError(f"{label} points must have exactly 2 coordinates [x, y].")
    x, y = float(pt[0]), float(pt[1])
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise ValueError(f"{label} coordinates must be normalized in [0.0, 1.0], got [{x}, {y}].")
    return [x, y]


class BedCheckParams(BaseModel):
    """Shared parameters for a bed-clear check."""

    roi: list[list[float]] = Field(
        ...,
        description="4 normalized [x, y] points (0.0-1.0) defining the print bed quadrilateral.",
        min_length=4,
        max_length=4,
    )
    sensitivity: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Detection sensitivity (0.0 = relaxed, 0.5 = balanced, 1.0 = strict).",
    )
    bed_type: BedType = Field(
        default="auto",
        description="Bed surface hint: auto, smooth, textured, or grid.",
    )
    exclusion_zones: list[list[list[float]]] | None = Field(
        default=None,
        description="Optional list of normalized polygons (each >=3 [x, y] points) to mask out.",
    )
    debug: bool = Field(
        default=False,
        description="When true, include diagnostic sub-scores and an annotated base64 JPEG overlay.",
    )

    @field_validator("roi")
    @classmethod
    def validate_roi(cls, value: list[list[float]]) -> list[list[float]]:
        if len(value) != 4:
            raise ValueError("roi must contain exactly 4 [x, y] points.")
        return [_validate_point(pt, "roi") for pt in value]

    @field_validator("exclusion_zones")
    @classmethod
    def validate_exclusion_zones(
        cls, value: list[list[list[float]]] | None
    ) -> list[list[list[float]]] | None:
        if value is None:
            return None
        validated: list[list[list[float]]] = []
        for idx, poly in enumerate(value):
            if len(poly) < 3:
                raise ValueError(f"exclusion_zones[{idx}] must have at least 3 [x, y] points.")
            validated.append([_validate_point(pt, f"exclusion_zones[{idx}]") for pt in poly])
        return validated


class BedCheckJsonRequest(BedCheckParams):
    """JSON request body for POST /check."""

    image_base64: str = Field(
        ...,
        min_length=1,
        description="Base64-encoded image (raw base64 or data URI like data:image/jpeg;base64,...).",
    )
    reference_image_base64: str | None = Field(
        default=None,
        description=(
            "Optional base64-encoded empty-bed reference image for lighting-invariant "
            "comparison on beds with permanent silkscreen markings/logos."
        ),
    )


class ObstructionItem(BaseModel):
    """Detected obstruction region."""

    bbox_normalized: list[float] = Field(
        ..., description="[x1, y1, x2, y2] bounding box in normalized original image coordinates."
    )
    bbox_warped: list[int] = Field(
        ..., description="[x, y, w, h] bounding box in canonical top-down bed coordinates."
    )
    area_ratio: float = Field(..., description="Fraction of valid bed area covered by this region.")
    score: float = Field(..., ge=0.0, le=1.0, description="Anomaly strength score (0.0-1.0).")


class DebugInfoResponse(BaseModel):
    """Diagnostic breakdown returned when debug=true."""

    detected_bed_type: str
    color_peak: float
    edge_peak: float
    texture_peak: float
    fused_peak: float
    threshold_used: float
    min_area_px: int
    valid_area_ratio: float
    processing_ms: float
    debug_image_base64: str


class BedCheckResponse(BaseModel):
    """Response returned by POST /check."""

    is_clear: bool = Field(..., description="True if no obstructions were detected on the bed.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Decision confidence (0.0-1.0).")
    obstruction_score: float = Field(
        ..., ge=0.0, le=1.0, description="Overall obstruction severity score (0.0-1.0)."
    )
    obstructions: list[ObstructionItem] = Field(
        default_factory=list, description="List of detected obstruction regions."
    )
    debug: DebugInfoResponse | None = Field(
        default=None, description="Diagnostic metrics and annotated overlay when debug=true."
    )


class HealthResponse(BaseModel):
    """Response returned by GET /health."""

    status: Literal["ok"] = "ok"
    version: str
    opencv_version: str
