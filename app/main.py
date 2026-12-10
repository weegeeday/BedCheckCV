"""FastAPI application for BedCheckCV."""

from __future__ import annotations

import base64
import binascii
import json
from dataclasses import asdict

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError
from starlette.datastructures import UploadFile

from app.cv.detector import BedCheckDetector
from app.schemas import (
    BedCheckJsonRequest,
    BedCheckParams,
    BedCheckResponse,
    DebugInfoResponse,
    HealthResponse,
    ObstructionItem,
)

APP_VERSION = "0.1.0"
MAX_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MB safety limit

app = FastAPI(
    title="BedCheckCV",
    version=APP_VERSION,
    description=(
        "Reference-free 3D printer bed clear detection API powered by pure OpenCV. "
        "POST an image + normalized 4-point ROI (via multipart/form-data or JSON base64) "
        "to check if the print bed is clear."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

detector = BedCheckDetector()


def _decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode raw JPEG/PNG/WebP bytes into a 3-channel BGR numpy array."""
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Image payload is empty.",
        )
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image exceeds maximum allowed size of {MAX_IMAGE_BYTES // (1024 * 1024)} MB.",
        )

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not decode image. Provide a valid JPEG, PNG, or WebP image.",
        )
    return image


def _decode_base64_image(data: str) -> np.ndarray:
    """Decode a raw base64 string or data URI into a BGR image."""
    payload = data.strip()
    if "," in payload and payload.lower().startswith("data:"):
        payload = payload.split(",", 1)[1]
    try:
        raw_bytes = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid base64 image data: {exc}",
        ) from exc
    return _decode_image_bytes(raw_bytes)


def _parse_bool(value: str | bool | None, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return value.strip().lower() in ("1", "true", "yes", "on")


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(
        status="ok",
        version=APP_VERSION,
        opencv_version=cv2.__version__,
    )


@app.post(
    "/check",
    response_model=BedCheckResponse,
    tags=["detection"],
    summary="Check if a 3D printer bed is clear",
)
async def check_bed(request: Request) -> BedCheckResponse:
    """Check whether a 3D printer bed is clear using pure OpenCV.

    Accepts either:
    - **application/json**: `BedCheckJsonRequest` with `image_base64`, `roi`, and optional
      `sensitivity`, `bed_type`, `exclusion_zones`, `debug`.
    - **multipart/form-data**: `image` file field + `roi` (JSON string of 4 `[x, y]` points)
      and optional `sensitivity`, `bed_type`, `exclusion_zones` (JSON string), `debug`.
    """
    content_type = request.headers.get("content-type", "").lower()

    if "application/json" in content_type:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid JSON body: {exc}",
            ) from exc

        try:
            req_model = BedCheckJsonRequest.model_validate(body)
        except ValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail=json.loads(exc.json()),
            ) from exc

        image = _decode_base64_image(req_model.image_base64)
        reference_image = (
            _decode_base64_image(req_model.reference_image_base64)
            if req_model.reference_image_base64
            else None
        )
        params: BedCheckParams = req_model

    elif "multipart/form-data" in content_type:
        form = await request.form()
        image_field = form.get("image")
        if not isinstance(image_field, UploadFile):
            raise HTTPException(
                status_code=422,
                detail="Missing required file field 'image'.",
            )
        raw_bytes = await image_field.read()
        image = _decode_image_bytes(raw_bytes)

        ref_field = form.get("reference_image")
        reference_image = None
        if isinstance(ref_field, UploadFile):
            ref_bytes = await ref_field.read()
            if ref_bytes:
                reference_image = _decode_image_bytes(ref_bytes)

        roi_raw = form.get("roi")
        if not isinstance(roi_raw, str) or not roi_raw.strip():
            raise HTTPException(
                status_code=422,
                detail="Missing required form field 'roi' (JSON 4-point polygon).",
            )
        try:
            roi_parsed = json.loads(roi_raw)
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid JSON in 'roi': {exc}",
            ) from exc

        excl_raw = form.get("exclusion_zones")
        excl_parsed = None
        if isinstance(excl_raw, str) and excl_raw.strip():
            try:
                excl_parsed = json.loads(excl_raw)
            except json.JSONDecodeError as exc:
                raise HTTPException(
                    status_code=422,
                    detail=f"Invalid JSON in 'exclusion_zones': {exc}",
                ) from exc

        sens_raw = form.get("sensitivity")
        try:
            sensitivity = float(sens_raw) if isinstance(sens_raw, str) and sens_raw.strip() else 0.5
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid float in 'sensitivity': {exc}",
            ) from exc

        bed_type_raw = form.get("bed_type")
        bed_type = (
            bed_type_raw.strip()
            if isinstance(bed_type_raw, str) and bed_type_raw.strip()
            else "auto"
        )
        debug_flag = _parse_bool(form.get("debug") if isinstance(form.get("debug"), str) else None)

        try:
            params = BedCheckParams(
                roi=roi_parsed,
                sensitivity=sensitivity,
                bed_type=bed_type,  # type: ignore[arg-type]
                exclusion_zones=excl_parsed,
                debug=debug_flag,
            )
        except ValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail=json.loads(exc.json()),
            ) from exc

    else:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Content-Type must be 'application/json' or 'multipart/form-data'.",
        )

    try:
        result = detector.check(
            image=image,
            roi=params.roi,
            sensitivity=params.sensitivity,
            bed_type=params.bed_type,
            exclusion_zones=params.exclusion_zones,
            debug=params.debug,
            reference_image=reference_image,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    return BedCheckResponse(
        is_clear=result.is_clear,
        confidence=result.confidence,
        obstruction_score=result.obstruction_score,
        obstructions=[ObstructionItem(**asdict(o)) for o in result.obstructions],
        debug=DebugInfoResponse(**asdict(result.debug)) if result.debug is not None else None,
    )
