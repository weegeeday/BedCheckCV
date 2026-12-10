"""Pure-OpenCV multi-signal anomaly extraction for reference-free bed checking."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class NormalizedBed:
    """Illumination- and color-cast-normalized LAB channels."""

    L_corr: np.ndarray  # float32 residual luminance
    a_corr: np.ndarray  # float32 residual green-red
    b_corr: np.ndarray  # float32 residual blue-yellow


def _robust_mad(values: np.ndarray) -> tuple[float, float]:
    """Return (median, scaled_MAD) where scaled_MAD ~= std for Gaussian data."""
    if values.size == 0:
        return 0.0, 1.0
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med))) * 1.4826
    return med, mad


def _fit_trimmed_surface(
    channel: np.ndarray,
    valid_mask: np.ndarray,
    quadratic: bool = True,
    keep_fraction: float = 0.55,
) -> np.ndarray:
    """Fit a 2D polynomial illumination surface using robust trimmed least squares.

    Pass 1 fits a linear plane (which cannot dome over a large centered print) to
    identify the background inliers. Pass 2 fits the target surface (linear or
    quadratic) on those background inliers, followed by one refinement pass.
    This prevents large prints covering 30-40% of the bed from biasing the estimate.
    """
    h, w = channel.shape
    ys_full, xs_full = np.mgrid[0:h, 0:w]
    xn_full = (xs_full.astype(np.float32) / max(w - 1, 1)) * 2.0 - 1.0
    yn_full = (ys_full.astype(np.float32) / max(h - 1, 1)) * 2.0 - 1.0

    # Subsample by stride 4 for speed
    stride = 4
    valid_sub = valid_mask[::stride, ::stride] > 0
    if int(valid_sub.sum()) < 32:
        med = float(np.median(channel[valid_mask > 0])) if np.any(valid_mask > 0) else 0.0
        return np.full_like(channel, med, dtype=np.float32)

    x = xn_full[::stride, ::stride][valid_sub]
    y = yn_full[::stride, ::stride][valid_sub]
    z = channel[::stride, ::stride][valid_sub].astype(np.float32)

    A_lin = np.column_stack([np.ones_like(x), x, y])
    A_quad = np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])

    # Pass 1: robust median-centered linear plane (cannot dome over centered prints)
    z_med = float(np.median(z))
    init_res = np.abs(z - z_med)
    init_cut = float(np.quantile(init_res, keep_fraction))
    inliers = init_res <= max(init_cut, 1e-3)
    if int(inliers.sum()) < 12:
        inliers = np.ones_like(z, dtype=bool)

    coeffs_lin, _, _, _ = np.linalg.lstsq(A_lin[inliers], z[inliers], rcond=None)
    residuals = np.abs(z - A_lin @ coeffs_lin)
    cutoff = float(np.quantile(residuals, keep_fraction))
    inliers = residuals <= max(cutoff, 1e-3)

    if not quadratic:
        if int(inliers.sum()) >= 6:
            coeffs_lin, _, _, _ = np.linalg.lstsq(A_lin[inliers], z[inliers], rcond=None)
        surface = coeffs_lin[0] + coeffs_lin[1] * xn_full + coeffs_lin[2] * yn_full
        return surface.astype(np.float32)

    # Pass 2 & 3: quadratic fit refined on background inliers
    if int(inliers.sum()) >= 12:
        coeffs, _, _, _ = np.linalg.lstsq(A_quad[inliers], z[inliers], rcond=None)
        residuals2 = np.abs(z - A_quad @ coeffs)
        cutoff2 = float(np.quantile(residuals2, min(keep_fraction + 0.05, 0.65)))
        inliers2 = residuals2 <= max(cutoff2, 1e-3)
        if int(inliers2.sum()) >= 12:
            coeffs, _, _, _ = np.linalg.lstsq(A_quad[inliers2], z[inliers2], rcond=None)
    else:
        coeffs, _, _, _ = np.linalg.lstsq(A_quad, z, rcond=None)

    surface = (
        coeffs[0]
        + coeffs[1] * xn_full
        + coeffs[2] * yn_full
        + coeffs[3] * (xn_full * xn_full)
        + coeffs[4] * (xn_full * yn_full)
        + coeffs[5] * (yn_full * yn_full)
    )
    return surface.astype(np.float32)


def normalize_lab_illumination(warped_bgr: np.ndarray, valid_mask: np.ndarray) -> NormalizedBed:
    """Convert BGR bed image to LAB and remove smooth lighting gradients & color casts."""
    lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    L_bg = _fit_trimmed_surface(L, valid_mask, quadratic=True)
    a_bg = _fit_trimmed_surface(a, valid_mask, quadratic=False)
    b_bg = _fit_trimmed_surface(b, valid_mask, quadratic=False)

    L_corr = L - L_bg
    a_corr = a - a_bg
    b_corr = b - b_bg

    # Re-center residuals on valid median so background sits cleanly at 0
    valid = valid_mask > 0
    if np.any(valid):
        L_corr -= float(np.median(L_corr[valid]))
        a_corr -= float(np.median(a_corr[valid]))
        b_corr -= float(np.median(b_corr[valid]))

    return NormalizedBed(L_corr=L_corr, a_corr=a_corr, b_corr=b_corr)


def _count_clusters(indices: np.ndarray, min_gap: int = 8) -> int:
    """Count distinct 1D clusters of line coordinates separated by at least min_gap."""
    if indices.size == 0:
        return 0
    clusters = 1
    for i in range(1, indices.size):
        if indices[i] - indices[i - 1] >= min_gap:
            clusters += 1
    return clusters


def detect_grid_lines(
    L_corr: np.ndarray,
    valid_mask: np.ndarray,
    force_grid: bool = False,
) -> tuple[bool, np.ndarray]:
    """Detect thin, spanning horizontal/vertical printed bed grid lines.

    Returns (is_grid_detected, grid_mask_uint8) where grid_mask_uint8 has 255 on
    thin grid line pixels. Requires multiple horizontal AND vertical spanning lines
    (unless force_grid=True) so a single straight purge line is never masked out.
    """
    h, w = L_corr.shape
    grid_mask = np.zeros((h, w), dtype=np.uint8)
    valid = valid_mask > 0
    if not np.any(valid):
        return False, grid_mask

    # Shift L_corr to uint8-friendly range for morphological top-hat / black-hat
    L_u8 = np.clip(L_corr + 128.0, 0, 255).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    tophat = cv2.morphologyEx(L_u8, cv2.MORPH_TOPHAT, kernel).astype(np.float32)
    blackhat = cv2.morphologyEx(L_u8, cv2.MORPH_BLACKHAT, kernel).astype(np.float32)
    thin = np.maximum(tophat, blackhat)
    thin[~valid] = 0.0

    med, mad = _robust_mad(thin[valid])
    thresh = max(8.0, med + 3.2 * mad)
    thin_bin = (thin > thresh).astype(np.uint8)

    # Compute row and column occupancy ratios relative to valid pixels
    valid_u8 = valid.astype(np.float32)
    row_valid = valid_u8.sum(axis=1)
    col_valid = valid_u8.sum(axis=0)

    row_occ = np.divide(thin_bin.sum(axis=1), np.maximum(row_valid, 1.0))
    col_occ = np.divide(thin_bin.sum(axis=0), np.maximum(col_valid, 1.0))

    occ_threshold = 0.30 if force_grid else 0.35
    min_valid_span = 0.25 * w

    h_rows = np.where((row_occ >= occ_threshold) & (row_valid >= min_valid_span))[0]
    v_cols = np.where((col_occ >= occ_threshold) & (col_valid >= min_valid_span))[0]

    h_clusters = _count_clusters(h_rows, min_gap=10)
    v_clusters = _count_clusters(v_cols, min_gap=10)

    is_grid = (h_clusters >= 2 and v_clusters >= 2) or (
        force_grid and (h_clusters >= 1 or v_clusters >= 1)
    )
    if not is_grid:
        return False, grid_mask

    line_band = np.zeros((h, w), dtype=np.uint8)
    for r in h_rows:
        r0, r1 = max(0, r - 2), min(h, r + 3)
        line_band[r0:r1, :] = 255
    for c in v_cols:
        c0, c1 = max(0, c - 2), min(w, c + 3)
        line_band[:, c0:c1] = 255

    # Only mask pixels that actually have thin-line response inside those bands
    dilated_thin = cv2.dilate(thin_bin * 255, np.ones((3, 3), np.uint8), iterations=1)
    grid_mask = cv2.bitwise_and(line_band, dilated_thin)
    return True, grid_mask


def classify_bed_type(
    L_corr: np.ndarray,
    valid_mask: np.ndarray,
    requested_bed_type: str,
) -> tuple[str, np.ndarray]:
    """Resolve bed_type ('smooth', 'textured', 'grid') and return any grid mask."""
    if requested_bed_type == "grid":
        _, grid_mask = detect_grid_lines(L_corr, valid_mask, force_grid=True)
        return "grid", grid_mask

    if requested_bed_type in ("smooth", "textured"):
        return requested_bed_type, np.zeros(L_corr.shape, dtype=np.uint8)

    # Auto mode: check for grid first, then measure fine grain texture
    is_grid, grid_mask = detect_grid_lines(L_corr, valid_mask, force_grid=False)
    if is_grid:
        return "grid", grid_mask

    mean_l = cv2.boxFilter(L_corr, cv2.CV_32F, (7, 7))
    mean_l2 = cv2.boxFilter(L_corr * L_corr, cv2.CV_32F, (7, 7))
    local_std = np.sqrt(np.maximum(mean_l2 - mean_l * mean_l, 0.0))

    valid = valid_mask > 0
    med_std = float(np.median(local_std[valid])) if np.any(valid) else 0.0
    detected = "textured" if med_std >= 4.0 else "smooth"
    return detected, np.zeros(L_corr.shape, dtype=np.uint8)


def compute_color_anomaly(
    norm_bed: NormalizedBed,
    valid_mask: np.ndarray,
    bed_type: str,
    grid_mask: np.ndarray,
) -> np.ndarray:
    """Compute [0, 1] robust color + luminance outlier map in LAB space."""
    sigma = 2.2 if bed_type == "textured" else 1.2
    L_s = cv2.GaussianBlur(norm_bed.L_corr, (0, 0), sigma)
    a_s = cv2.GaussianBlur(norm_bed.a_corr, (0, 0), sigma)
    b_s = cv2.GaussianBlur(norm_bed.b_corr, (0, 0), sigma)

    stat_mask = (valid_mask > 0) & (grid_mask == 0)
    if int(stat_mask.sum()) < 32:
        stat_mask = valid_mask > 0

    med_L, mad_L = _robust_mad(L_s[stat_mask])
    med_a, mad_a = _robust_mad(a_s[stat_mask])
    med_b, mad_b = _robust_mad(b_s[stat_mask])

    scale_L = max(4.5 if bed_type == "textured" else 3.8, mad_L)
    scale_a = max(3.0, mad_a)
    scale_b = max(3.0, mad_b)

    z = np.sqrt(
        ((L_s - med_L) / scale_L) ** 2
        + ((a_s - med_a) / scale_a) ** 2
        + ((b_s - med_b) / scale_b) ** 2
    )

    anomaly = np.clip((z - 3.2) / 5.5, 0.0, 1.0).astype(np.float32)
    anomaly[valid_mask == 0] = 0.0
    if np.any(grid_mask > 0):
        anomaly[grid_mask > 0] = 0.0
    return anomaly


def compute_edge_anomaly(
    norm_bed: NormalizedBed,
    valid_mask: np.ndarray,
    bed_type: str,
    grid_mask: np.ndarray,
) -> np.ndarray:
    """Compute [0, 1] structural gradient / 3D relief anomaly map.

    Detects same-color objects and thin purge lines via object boundaries and
    cast shadows while suppressing fine uniform PEI grain and printed grids.
    """
    L_u8 = np.clip(norm_bed.L_corr + 128.0, 0, 255).astype(np.uint8)
    sigma_color = 28.0 if bed_type == "textured" else 16.0
    filtered = cv2.bilateralFilter(L_u8, d=7, sigmaColor=sigma_color, sigmaSpace=7).astype(
        np.float32
    )

    gx = cv2.Scharr(filtered, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(filtered, cv2.CV_32F, 0, 1)
    grad = np.sqrt(gx * gx + gy * gy) / 16.0

    if np.any(grid_mask > 0):
        grid_dil = cv2.dilate(grid_mask, np.ones((5, 5), np.uint8), iterations=1)
        grad[grid_dil > 0] = 0.0

    stat_mask = (valid_mask > 0) & (grid_mask == 0)
    if int(stat_mask.sum()) < 32:
        stat_mask = valid_mask > 0

    med_g, mad_g = _robust_mad(grad[stat_mask])
    scale_g = max(5.0 if bed_type == "textured" else 3.2, mad_g)
    z_g = (grad - med_g) / scale_g

    # Slightly blur gradient z-score so parallel edges of a thin object/purge line merge
    z_g_smooth = cv2.GaussianBlur(np.maximum(z_g, 0.0), (5, 5), 1.2)
    anomaly = np.clip((z_g_smooth - 2.6) / 5.0, 0.0, 1.0).astype(np.float32)
    anomaly[valid_mask == 0] = 0.0
    return anomaly


def compute_texture_anomaly(
    norm_bed: NormalizedBed,
    valid_mask: np.ndarray,
    bed_type: str,
    grid_mask: np.ndarray,
) -> np.ndarray:
    """Compute [0, 1] local texture variance outlier map (two-sided).

    Catches both rougher anomalies (spaghetti/infill on smooth beds) and smoother
    anomalies (flat same-color prints covering rough textured PEI beds).
    """
    L_clean = norm_bed.L_corr.copy()
    if np.any(grid_mask > 0):
        grid_dil = cv2.dilate(grid_mask, np.ones((3, 3), np.uint8), iterations=1)
        L_clean[grid_dil > 0] = 0.0

    ksize = (15, 15)
    mean_l = cv2.boxFilter(L_clean, cv2.CV_32F, ksize)
    mean_l2 = cv2.boxFilter(L_clean * L_clean, cv2.CV_32F, ksize)
    local_std = np.sqrt(np.maximum(mean_l2 - mean_l * mean_l, 0.0))

    stat_mask = valid_mask > 0
    if int(stat_mask.sum()) < 32:
        return np.zeros_like(L_clean, dtype=np.float32)

    med_t, mad_t = _robust_mad(local_std[stat_mask])

    # Upward deviation: rougher than bed (e.g. spaghetti, infill, edges on smooth bed)
    scale_up = max(2.2 if bed_type == "textured" else 1.8, mad_t)
    z_up = (local_std - med_t) / scale_up
    anom_up = np.clip((z_up - 3.2) / 5.5, 0.0, 1.0)

    # Downward deviation: smoother than a textured bed (e.g. flat same-color print on PEI)
    if med_t >= 3.0:
        rel_drop = (med_t - local_std) / max(med_t, 1e-3)
        z_down = (med_t - local_std) / max(0.8, mad_t)
        anom_down = np.clip((rel_drop - 0.45) / 0.35, 0.0, 1.0) * np.clip(
            (z_down - 2.5) / 3.0, 0.0, 1.0
        )
    else:
        anom_down = np.zeros_like(anom_up)

    anomaly = np.maximum(anom_up, anom_down).astype(np.float32)
    anomaly[valid_mask == 0] = 0.0
    return anomaly
