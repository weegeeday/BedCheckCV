"""Perspective geometry, ROI warping, and exclusion mask utilities."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

CANONICAL_SIZE = 512


def order_quad_points(points: np.ndarray) -> np.ndarray:
    """Order 4 2D points into [top-left, top-right, bottom-right, bottom-left].

    Raises ValueError if the polygon is degenerate (near-zero area).
    """
    pts = np.asarray(points, dtype=np.float32)
    if pts.shape != (4, 2):
        raise ValueError(f"ROI must have exactly 4 points of [x, y], got shape {pts.shape}.")

    # Sort by sum (x + y) and difference (y - x)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).ravel()  # y - x

    tl = pts[np.argmin(sums)]
    br = pts[np.argmax(sums)]
    tr = pts[np.argmin(diffs)]
    bl = pts[np.argmax(diffs)]

    ordered = np.array([tl, tr, br, bl], dtype=np.float32)

    # Check non-degenerate area using shoelace formula
    area = float(cv2.contourArea(ordered))
    if area < 16.0:
        raise ValueError("ROI polygon area is too small or degenerate.")

    return ordered


def warp_roi(
    image: np.ndarray,
    roi_norm: Sequence[Sequence[float]],
    canonical_size: int = CANONICAL_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Warp a normalized 4-point ROI into a canonical top-down square image.

    Args:
        image: BGR uint8 image (H, W, 3).
        roi_norm: 4 normalized [x, y] points in [0.0, 1.0].
        canonical_size: Output width and height in pixels.

    Returns:
        (warped_bgr, homography_M, inverse_homography_M_inv)
    """
    h, w = image.shape[:2]
    src_px = np.array([[p[0] * w, p[1] * h] for p in roi_norm], dtype=np.float32)
    src_ordered = order_quad_points(src_px)

    dst = np.array(
        [
            [0, 0],
            [canonical_size - 1, 0],
            [canonical_size - 1, canonical_size - 1],
            [0, canonical_size - 1],
        ],
        dtype=np.float32,
    )

    M = cv2.getPerspectiveTransform(src_ordered, dst)
    M_inv = cv2.getPerspectiveTransform(dst, src_ordered)

    warped = cv2.warpPerspective(
        image,
        M,
        (canonical_size, canonical_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return warped, M, M_inv


def build_valid_mask(
    exclusion_zones_norm: Sequence[Sequence[Sequence[float]]] | None,
    image_shape: tuple[int, int],
    homography: np.ndarray,
    canonical_size: int = CANONICAL_SIZE,
    border_margin: int = 8,
) -> np.ndarray:
    """Create a uint8 mask (255=valid bed, 0=excluded) in canonical warped space."""
    mask = np.zeros((canonical_size, canonical_size), dtype=np.uint8)
    m = max(0, min(border_margin, canonical_size // 8))
    mask[m : canonical_size - m, m : canonical_size - m] = 255

    if not exclusion_zones_norm:
        return mask

    h, w = image_shape
    for poly in exclusion_zones_norm:
        if len(poly) < 3:
            continue
        pts_px = np.array([[[p[0] * w, p[1] * h]] for p in poly], dtype=np.float32)
        warped_pts = cv2.perspectiveTransform(pts_px, homography)
        poly_int = np.round(warped_pts.reshape(-1, 2)).astype(np.int32)
        cv2.fillPoly(mask, [poly_int], 0)

    return mask


def project_bbox_to_normalized_image(
    bbox_warped: tuple[int, int, int, int],
    M_inv: np.ndarray,
    img_w: int,
    img_h: int,
) -> list[float]:
    """Project a warped-space [x, y, w, h] box back to normalized [x1, y1, x2, y2]."""
    x, y, w, h = bbox_warped
    corners = np.array(
        [
            [[x, y]],
            [[x + w, y]],
            [[x + w, y + h]],
            [[x, y + h]],
        ],
        dtype=np.float32,
    )
    projected = cv2.perspectiveTransform(corners, M_inv).reshape(-1, 2)
    x1 = float(np.clip(projected[:, 0].min() / img_w, 0.0, 1.0))
    y1 = float(np.clip(projected[:, 1].min() / img_h, 0.0, 1.0))
    x2 = float(np.clip(projected[:, 0].max() / img_w, 0.0, 1.0))
    y2 = float(np.clip(projected[:, 1].max() / img_h, 0.0, 1.0))
    return [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]
