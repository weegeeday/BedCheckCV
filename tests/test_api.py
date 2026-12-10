"""FastAPI integration tests for BedCheckCV."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.main import app
from tests.conftest import (
    FULL_ROI,
    add_colored_print,
    embed_bed_in_tilted_camera_frame,
    encode_jpg_base64,
    encode_jpg_bytes,
    make_smooth_bed,
    make_textured_pei_bed,
)

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "opencv_version" in data


def test_check_json_clear_and_obstructed() -> None:
    clear_bed = make_textured_pei_bed()
    frame_clear, roi = embed_bed_in_tilted_camera_frame(clear_bed)

    resp = client.post(
        "/check",
        json={
            "image_base64": encode_jpg_base64(frame_clear, with_data_uri=True),
            "roi": roi,
            "sensitivity": 0.5,
            "bed_type": "auto",
            "debug": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["is_clear"] is True
    assert body["debug"] is not None
    assert body["debug"]["debug_image_base64"]

    obs_bed = add_colored_print(clear_bed, color_bgr=(20, 150, 240))
    frame_obs, roi = embed_bed_in_tilted_camera_frame(obs_bed)
    resp2 = client.post(
        "/check",
        json={
            "image_base64": encode_jpg_base64(frame_obs),
            "roi": roi,
        },
    )
    assert resp2.status_code == 200
    body2 = resp2.json()
    assert body2["is_clear"] is False
    assert len(body2["obstructions"]) >= 1
    assert body2["debug"] is None


def test_check_multipart_upload() -> None:
    bed = add_colored_print(make_smooth_bed(), color_bgr=(240, 240, 240))
    jpg = encode_jpg_bytes(bed)

    resp = client.post(
        "/check",
        files={"image": ("bed.jpg", jpg, "image/jpeg")},
        data={
            "roi": json.dumps(FULL_ROI),
            "sensitivity": "0.5",
            "bed_type": "smooth",
            "debug": "true",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["is_clear"] is False
    assert len(body["obstructions"]) >= 1
    assert body["debug"]["detected_bed_type"] == "smooth"


def test_check_multipart_with_exclusion_zones() -> None:
    bed = add_colored_print(make_smooth_bed(), center=(90, 90), size=(65, 65), color_bgr=(240, 60, 60))
    jpg = encode_jpg_bytes(bed)
    excl = [[[0.0, 0.0], [0.28, 0.0], [0.28, 0.28], [0.0, 0.28]]]

    resp = client.post(
        "/check",
        files={"image": ("bed.jpg", jpg, "image/jpeg")},
        data={
            "roi": json.dumps(FULL_ROI),
            "exclusion_zones": json.dumps(excl),
        },
    )
    assert resp.status_code == 200
    assert resp.json()["is_clear"] is True


def test_validation_errors() -> None:
    bed = make_smooth_bed()

    # Invalid ROI (only 3 points)
    resp = client.post(
        "/check",
        json={
            "image_base64": encode_jpg_base64(bed),
            "roi": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
        },
    )
    assert resp.status_code == 422

    # Out-of-range ROI coordinate
    resp2 = client.post(
        "/check",
        json={
            "image_base64": encode_jpg_base64(bed),
            "roi": [[-0.1, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        },
    )
    assert resp2.status_code == 422

    # Bad base64
    resp3 = client.post(
        "/check",
        json={
            "image_base64": "not-valid-base64!!!",
            "roi": FULL_ROI,
        },
    )
    assert resp3.status_code == 400

    # Unsupported content-type
    resp4 = client.post("/check", content=b"hello", headers={"Content-Type": "text/plain"})
    assert resp4.status_code == 415

    # Corrupt image bytes via multipart
    resp5 = client.post(
        "/check",
        files={"image": ("bad.jpg", b"not-a-real-image", "image/jpeg")},
        data={"roi": json.dumps(FULL_ROI)},
    )
    assert resp5.status_code == 400

    # Degenerate ROI via JSON
    resp6 = client.post(
        "/check",
        json={
            "image_base64": encode_jpg_base64(bed),
            "roi": [[0.2, 0.2], [0.2, 0.2], [0.2, 0.2], [0.2, 0.2]],
        },
    )
    assert resp6.status_code == 422


def test_png_upload_and_openapi_schema() -> None:
    import cv2

    bed = make_smooth_bed()
    ok, buf = cv2.imencode(".png", bed)
    assert ok

    resp = client.post(
        "/check",
        files={"image": ("bed.png", buf.tobytes(), "image/png")},
        data={"roi": json.dumps(FULL_ROI)},
    )
    assert resp.status_code == 200
    assert resp.json()["is_clear"] is True

    schema_resp = client.get("/openapi.json")
    assert schema_resp.status_code == 200
    paths = schema_resp.json()["paths"]
    assert "/health" in paths
    assert "/check" in paths

