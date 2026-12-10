"""Synthetic 3D printer bed image generators for testing BedCheckCV."""

from __future__ import annotations

import base64

import cv2
import numpy as np

FULL_ROI = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]


def make_smooth_bed(
    size: int = 640,
    base_bgr: tuple[int, int, int] = (45, 45, 48),
    lighting_gradient: float = 40.0,
    noise_std: float = 1.5,
    seed: int = 42,
) -> np.ndarray:
    """Create a smooth glass/PEI bed with realistic uneven LED lighting."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), dtype=np.float32)
    img[:, :, 0] = base_bgr[0]
    img[:, :, 1] = base_bgr[1]
    img[:, :, 2] = base_bgr[2]

    # Add smooth 2D lighting gradient + subtle vignette
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    grad = lighting_gradient * (0.65 * xx + 0.35 * yy - 0.5)
    vignette = -12.0 * ((xx - 0.5) ** 2 + (yy - 0.5) ** 2)
    img += (grad + vignette)[:, :, None]

    if noise_std > 0:
        img += rng.normal(0.0, noise_std, size=img.shape).astype(np.float32)

    return np.clip(img, 0, 255).astype(np.uint8)


def make_textured_pei_bed(
    size: int = 640,
    base_bgr: tuple[int, int, int] = (55, 65, 80),
    grain_std: float = 10.0,
    lighting_gradient: float = 45.0,
    seed: int = 101,
) -> np.ndarray:
    """Create a textured PEI bed with uniform speckle grain and uneven lighting."""
    rng = np.random.default_rng(seed)
    base = make_smooth_bed(
        size=size,
        base_bgr=base_bgr,
        lighting_gradient=lighting_gradient,
        noise_std=0.0,
        seed=seed,
    ).astype(np.float32)

    # Fine-grained PEI texture (1-2px speckles)
    grain = rng.normal(0.0, grain_std, size=(size, size)).astype(np.float32)
    grain = cv2.GaussianBlur(grain, (3, 3), 0.6)
    base += grain[:, :, None]
    return np.clip(base, 0, 255).astype(np.uint8)


def make_grid_bed(
    size: int = 640,
    base_bgr: tuple[int, int, int] = (42, 42, 46),
    grid_color: tuple[int, int, int] = (95, 95, 100),
    spacing: int = 64,
    lighting_gradient: float = 35.0,
    seed: int = 7,
) -> np.ndarray:
    """Create a gridded build plate (e.g. Prusa/Bambu style) with thin printed lines."""
    img = make_smooth_bed(
        size=size,
        base_bgr=base_bgr,
        lighting_gradient=lighting_gradient,
        noise_std=1.5,
        seed=seed,
    )
    for pos in range(spacing, size, spacing):
        cv2.line(img, (0, pos), (size - 1, pos), grid_color, 1, cv2.LINE_AA)
        cv2.line(img, (pos, 0), (pos, size - 1), grid_color, 1, cv2.LINE_AA)
    return img


def add_colored_print(
    img: np.ndarray,
    center: tuple[int, int] = (320, 320),
    size: tuple[int, int] = (90, 70),
    color_bgr: tuple[int, int, int] = (40, 140, 235),
) -> np.ndarray:
    """Draw a 3D print object with a subtle cast shadow."""
    out = img.copy()
    cx, cy = center
    w, h = size
    # Cast shadow
    cv2.rectangle(
        out,
        (cx - w // 2 + 8, cy - h // 2 + 8),
        (cx + w // 2 + 8, cy + h // 2 + 8),
        (15, 15, 18),
        -1,
    )
    # Main print body
    cv2.rectangle(
        out,
        (cx - w // 2, cy - h // 2),
        (cx + w // 2, cy + h // 2),
        color_bgr,
        -1,
    )
    # Top highlight bevel
    cv2.rectangle(
        out,
        (cx - w // 2, cy - h // 2),
        (cx + w // 2, cy + h // 2),
        tuple(min(255, c + 25) for c in color_bgr),
        2,
    )
    return out


def add_same_color_print(
    img: np.ndarray,
    center: tuple[int, int] = (320, 320),
    size: tuple[int, int] = (100, 100),
) -> np.ndarray:
    """Draw a smooth flat-top object matching the bed's mean color, with a subtle shadow edge."""
    out = img.copy()
    cx, cy = center
    w, h = size
    x0, y0 = cx - w // 2, cy - h // 2
    x1, y1 = cx + w // 2, cy + h // 2

    # Sample local bed mean color so the object has the exact same color as the bed
    patch = img[y0:y1, x0:x1]
    mean_bgr = tuple(int(round(v)) for v in patch.mean(axis=(0, 1)))

    # Subtle cast shadow along bottom-right edge
    shadow_bgr = tuple(max(0, c - 24) for c in mean_bgr)
    cv2.rectangle(out, (x0 + 5, y0 + 5), (x1 + 5, y1 + 5), shadow_bgr, -1)

    # Smooth flat-top print body (breaks textured PEI grain + has crisp edge)
    cv2.rectangle(out, (x0, y0), (x1, y1), mean_bgr, -1)
    highlight_bgr = tuple(min(255, c + 14) for c in mean_bgr)
    cv2.line(out, (x0, y0), (x1, y0), highlight_bgr, 2)
    cv2.line(out, (x0, y0), (x0, y1), highlight_bgr, 2)
    return out


def add_purge_line(
    img: np.ndarray,
    color_bgr: tuple[int, int, int] = (220, 220, 225),
) -> np.ndarray:
    """Draw a thin purge line near the left edge of the bed."""
    out = img.copy()
    h = img.shape[0]
    cv2.line(out, (42, int(h * 0.25)), (42, int(h * 0.60)), color_bgr, 4, cv2.LINE_AA)
    return out


def add_spaghetti(
    img: np.ndarray,
    color_bgr: tuple[int, int, int] = (230, 230, 230),
    seed: int = 99,
) -> np.ndarray:
    """Draw tangled spaghetti filament strands across the center of the bed."""
    rng = np.random.default_rng(seed)
    out = img.copy()
    h, w = img.shape[:2]
    for _ in range(18):
        pts = np.column_stack(
            [
                rng.integers(int(w * 0.28), int(w * 0.72), size=6),
                rng.integers(int(h * 0.28), int(h * 0.72), size=6),
            ]
        ).astype(np.int32)
        cv2.polylines(out, [pts], False, color_bgr, 2, cv2.LINE_AA)
    return out


def embed_bed_in_tilted_camera_frame(
    bed_img: np.ndarray,
    frame_w: int = 960,
    frame_h: int = 720,
) -> tuple[np.ndarray, list[list[float]]]:
    """Project a top-down bed image into a tilted trapezoid inside a cluttered camera frame."""
    rng = np.random.default_rng(55)
    # Distracting cluttered background outside the bed (printer frame, rails, cables)
    frame = rng.integers(20, 220, size=(frame_h, frame_w, 3), dtype=np.uint8)

    roi_norm = [
        [0.20, 0.22],
        [0.80, 0.20],
        [0.90, 0.85],
        [0.10, 0.87],
    ]
    bh, bw = bed_img.shape[:2]
    src = np.array([[0, 0], [bw - 1, 0], [bw - 1, bh - 1], [0, bh - 1]], dtype=np.float32)
    dst = np.array([[p[0] * frame_w, p[1] * frame_h] for p in roi_norm], dtype=np.float32)

    M = cv2.getPerspectiveTransform(src, dst)
    warped_bed = cv2.warpPerspective(bed_img, M, (frame_w, frame_h))
    mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(dst).astype(np.int32)], 255)
    frame[mask > 0] = warped_bed[mask > 0]
    return frame, roi_norm


def encode_jpg_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    assert ok
    return buf.tobytes()


def encode_jpg_base64(img: np.ndarray, with_data_uri: bool = False) -> str:
    b64 = base64.b64encode(encode_jpg_bytes(img)).decode("ascii")
    if with_data_uri:
        return f"data:image/jpeg;base64,{b64}"
    return b64
