"""Main BedCheckCV OpenCV detection pipeline and debug overlay renderer."""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from app.cv.geometry import (
    CANONICAL_SIZE,
    build_valid_mask,
    project_bbox_to_normalized_image,
    warp_roi,
)
from app.cv.signals import (
    classify_bed_type,
    compute_color_anomaly,
    compute_edge_anomaly,
    compute_reference_anomaly,
    compute_texture_anomaly,
    normalize_lab_illumination,
)


@dataclass
class DetectedObstruction:
    """Single detected obstruction region on the print bed."""

    bbox_normalized: list[float]  # [x1, y1, x2, y2] in original image coordinates
    bbox_warped: list[int]  # [x, y, w, h] in canonical warped coordinates
    area_ratio: float  # fraction of valid bed area
    score: float  # 0.0 - 1.0 mean anomaly strength


@dataclass
class DetectionDebugInfo:
    """Diagnostic breakdown returned when debug=True."""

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


@dataclass
class BedCheckResult:
    """Full result of a bed-clear check."""

    is_clear: bool
    confidence: float
    obstruction_score: float
    obstructions: list[DetectedObstruction]
    debug: DetectionDebugInfo | None = None


class BedCheckDetector:
    """Reference-free pure-OpenCV 3D printer bed clear detector."""

    def __init__(self, canonical_size: int = CANONICAL_SIZE) -> None:
        self.canonical_size = canonical_size

    def check(
        self,
        image: np.ndarray,
        roi: Sequence[Sequence[float]],
        sensitivity: float = 0.5,
        bed_type: str = "auto",
        exclusion_zones: Sequence[Sequence[Sequence[float]]] | None = None,
        debug: bool = False,
        reference_image: np.ndarray | None = None,
    ) -> BedCheckResult:
        """Analyze a printer bed image and determine if the bed is clear."""
        t0 = time.perf_counter()

        if image is None or image.size == 0 or image.ndim != 3:
            raise ValueError("Input image must be a valid non-empty 3-channel BGR image.")

        sensitivity = float(np.clip(sensitivity, 0.0, 1.0))
        img_h, img_w = image.shape[:2]

        # 1. Perspective-warp ROI to canonical top-down bed view
        warped, M, M_inv = warp_roi(image, roi, canonical_size=self.canonical_size)

        # 2. Build valid bed mask excluding border margin & user exclusion zones
        valid_mask = build_valid_mask(
            exclusion_zones_norm=exclusion_zones,
            image_shape=(img_h, img_w),
            homography=M,
            canonical_size=self.canonical_size,
            border_margin=14,
        )
        valid_pixels = int((valid_mask > 0).sum())
        if valid_pixels < 100:
            raise ValueError("Valid bed area after applying exclusion zones is too small.")

        # 3. Illumination & color-cast normalization in LAB
        norm_bed = normalize_lab_illumination(warped, valid_mask)

        # 4. Classify bed surface type & detect printed grid lines if applicable
        if reference_image is not None:
            if reference_image.size == 0 or reference_image.ndim != 3:
                raise ValueError("reference_image must be a valid non-empty 3-channel BGR image.")
            ref_warped, _, _ = warp_roi(reference_image, roi, canonical_size=self.canonical_size)
            norm_ref = normalize_lab_illumination(ref_warped, valid_mask)
            resolved_bed_type = "reference"
            color_map, edge_map, texture_map = compute_reference_anomaly(
                norm_bed, norm_ref, valid_mask
            )
            w_c, w_e, w_t = 0.45, 0.35, 0.20
        else:
            resolved_bed_type, grid_mask = classify_bed_type(
                norm_bed.L_corr, valid_mask, requested_bed_type=bed_type
            )

            # 5. Extract complementary pure-OpenCV anomaly signals
            color_map = compute_color_anomaly(norm_bed, valid_mask, resolved_bed_type, grid_mask)
            edge_map = compute_edge_anomaly(norm_bed, valid_mask, resolved_bed_type, grid_mask)
            texture_map = compute_texture_anomaly(norm_bed, valid_mask, resolved_bed_type, grid_mask)

            # 6. Fuse signals (weighted sum + max-boost so strong single-cue objects aren't diluted)
            if resolved_bed_type == "smooth":
                w_c, w_e, w_t = 0.45, 0.35, 0.20
            elif resolved_bed_type == "textured":
                w_c, w_e, w_t = 0.45, 0.30, 0.25
            else:  # grid
                w_c, w_e, w_t = 0.50, 0.25, 0.25

        weighted = w_c * color_map + w_e * edge_map + w_t * texture_map
        max_signal = np.maximum(np.maximum(color_map, edge_map), texture_map)
        fused = np.clip(0.55 * weighted + 0.45 * max_signal, 0.0, 1.0).astype(np.float32)
        fused[valid_mask == 0] = 0.0

        # 7. Sensitivity-scaled thresholding & morphological cleanup
        # sensitivity=0.0 -> relaxed (high threshold 0.48, min_area 420 px)
        # sensitivity=0.5 -> balanced (threshold 0.30, min_area 232 px ~0.1% of bed)
        # sensitivity=1.0 -> very sensitive (threshold 0.16, min_area 45 px)
        threshold = float(0.48 - 0.32 * sensitivity)
        min_area_px = int(round(420 - 375 * sensitivity))

        binary = (fused >= threshold).astype(np.uint8) * 255

        # Remove isolated 1-2px sensor speckles, then connect nearby fragments
        open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_kernel)
        cleaned[valid_mask == 0] = 0

        # 8. Extract & filter obstruction contours
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        obstructions: list[DetectedObstruction] = []

        def _append_contour(sub_cnt: np.ndarray) -> None:
            sx, sy, sbw, sbh = cv2.boundingRect(sub_cnt)
            s_area = float(cv2.contourArea(sub_cnt))
            if s_area < min_area_px:
                return
            s_mask = np.zeros((sbh, sbw), dtype=np.uint8)
            cv2.drawContours(
                s_mask, [sub_cnt - np.array([sx, sy], dtype=np.int32)], -1, 255, thickness=-1
            )
            roi_f = fused[sy : sy + sbh, sx : sx + sbw]
            m_score = float(roi_f[s_mask > 0].mean()) if np.any(s_mask > 0) else 0.0
            p_score = float(roi_f[s_mask > 0].max()) if np.any(s_mask > 0) else 0.0
            if m_score < threshold * 0.85:
                return
            r_score = float(np.clip(0.5 * m_score + 0.5 * p_score, 0.0, 1.0))
            a_ratio = s_area / float(valid_pixels)
            b_norm = project_bbox_to_normalized_image((sx, sy, sbw, sbh), M_inv, img_w, img_h)
            obstructions.append(
                DetectedObstruction(
                    bbox_normalized=b_norm,
                    bbox_warped=[int(sx), int(sy), int(sbw), int(sbh)],
                    area_ratio=round(a_ratio, 6),
                    score=round(r_score, 4),
                )
            )

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area_px:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            cnt_mask = np.zeros((bh, bw), dtype=np.uint8)
            cv2.drawContours(cnt_mask, [cnt - [x, y]], -1, 255, thickness=-1)
            roi_fused = fused[y : y + bh, x : x + bw]
            mean_score = float(roi_fused[cnt_mask > 0].mean()) if np.any(cnt_mask > 0) else 0.0

            if mean_score < threshold * 0.85:
                continue

            # Reject soft illumination/specular glare blobs in reference-free mode,
            # while rescuing any real physical objects swallowed inside a glare blob.
            if reference_image is None:
                pad = 6
                y0, y1 = max(0, y - pad), min(self.canonical_size, y + bh + pad)
                x0, x1 = max(0, x - pad), min(self.canonical_size, x + bw + pad)
                local_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
                offset = np.array([x0, y0], dtype=np.int32)
                cv2.drawContours(local_mask, [cnt - offset], -1, 255, thickness=-1)
                k = np.ones((11, 11), np.uint8)
                dil = cv2.dilate(local_mask, k, iterations=1)
                e_patch = edge_map[y0:y1, x0:x1]
                t_patch = texture_map[y0:y1, x0:x1]
                if np.any(dil > 0):
                    if area <= 150.0:
                        e_max = float(e_patch[dil > 0].max())
                        t_max = float(t_patch[dil > 0].max())
                        if e_max < 0.15 and t_max < 0.25:
                            continue
                    else:
                        ero = cv2.erode(local_mask, k, iterations=1)
                        boundary = cv2.subtract(dil, ero)
                        check_region = boundary if np.any(boundary > 0) else dil
                        support = (e_patch[check_region > 0] >= 0.12) | (
                            t_patch[check_region > 0] >= 0.32
                        )
                        if float(support.mean()) < 0.14:
                            inner = (((e_patch >= 0.25) | (t_patch >= 0.38)).astype(np.uint8)) * 255
                            inner = cv2.dilate(inner, np.ones((7, 7), np.uint8), iterations=1)
                            inner = cv2.bitwise_and(inner, local_mask)
                            sub_cnts, _ = cv2.findContours(
                                inner, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                            )
                            for sc in sub_cnts:
                                _append_contour(sc + offset)
                            continue

            _append_contour(cnt)

        # Sort largest/strongest obstructions first
        obstructions.sort(key=lambda o: (o.score * np.sqrt(max(o.area_ratio, 1e-6))), reverse=True)

        is_clear = len(obstructions) == 0
        fused_peak = float(fused[valid_mask > 0].max())

        if is_clear:
            obstruction_score = round(float(np.clip(fused_peak * 0.5, 0.0, threshold * 0.9)), 4)
            margin = max(0.0, (threshold - fused_peak) / max(threshold, 1e-3))
            confidence = round(float(np.clip(0.60 + 0.38 * margin, 0.55, 0.99)), 4)
        else:
            top_score = max(o.score for o in obstructions)
            total_area = sum(o.area_ratio for o in obstructions)
            area_boost = float(np.clip(total_area * 12.0, 0.0, 0.25))
            obstruction_score = round(float(np.clip(top_score + area_boost, 0.0, 1.0)), 4)
            margin = max(0.0, (top_score - threshold) / max(1.0 - threshold, 1e-3))
            confidence = round(float(np.clip(0.62 + 0.36 * margin + area_boost * 0.4, 0.55, 0.99)), 4)

        debug_info: DetectionDebugInfo | None = None
        if debug:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            overlay_b64 = self._render_debug_overlay(
                warped=warped,
                valid_mask=valid_mask,
                fused=fused,
                obstructions=obstructions,
                is_clear=is_clear,
                bed_type=resolved_bed_type,
                obstruction_score=obstruction_score,
            )
            debug_info = DetectionDebugInfo(
                detected_bed_type=resolved_bed_type,
                color_peak=round(float(color_map[valid_mask > 0].max()), 4),
                edge_peak=round(float(edge_map[valid_mask > 0].max()), 4),
                texture_peak=round(float(texture_map[valid_mask > 0].max()), 4),
                fused_peak=round(fused_peak, 4),
                threshold_used=round(threshold, 4),
                min_area_px=min_area_px,
                valid_area_ratio=round(valid_pixels / float(self.canonical_size**2), 4),
                processing_ms=round(elapsed_ms, 2),
                debug_image_base64=overlay_b64,
            )

        return BedCheckResult(
            is_clear=is_clear,
            confidence=confidence,
            obstruction_score=obstruction_score,
            obstructions=obstructions,
            debug=debug_info,
        )

    def _render_debug_overlay(
        self,
        warped: np.ndarray,
        valid_mask: np.ndarray,
        fused: np.ndarray,
        obstructions: list[DetectedObstruction],
        is_clear: bool,
        bed_type: str,
        obstruction_score: float,
    ) -> str:
        """Render annotated warped bed + heatmap overlay and return base64 JPEG."""
        vis = warped.copy()

        # Blend anomaly heatmap over valid area
        heat_u8 = np.clip(fused * 255.0, 0, 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
        active = (fused > 0.12) & (valid_mask > 0)
        if np.any(active):
            vis[active] = cv2.addWeighted(vis[active], 0.55, heatmap[active], 0.45, 0)

        # Darken excluded regions
        excluded = valid_mask == 0
        vis[excluded] = (vis[excluded].astype(np.float32) * 0.35).astype(np.uint8)

        # Draw obstruction bounding boxes
        for idx, obs in enumerate(obstructions, start=1):
            x, y, bw, bh = obs.bbox_warped
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 0, 255), 2)
            label = f"#{idx} {obs.score:.2f}"
            cv2.putText(
                vis,
                label,
                (x, max(16, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )

        # Status banner
        status_text = f"{'CLEAR' if is_clear else 'OBSTRUCTED'} | bed={bed_type} | score={obstruction_score:.2f}"
        banner_color = (40, 160, 40) if is_clear else (30, 30, 210)
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), banner_color, -1)
        cv2.putText(
            vis,
            status_text,
            (8, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return ""
        return base64.b64encode(buf.tobytes()).decode("ascii")
