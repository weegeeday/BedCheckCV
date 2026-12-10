"""Unit tests for the pure-OpenCV BedCheckDetector pipeline."""

from __future__ import annotations

import pytest

from app.cv.detector import BedCheckDetector
from tests.conftest import (
    FULL_ROI,
    add_colored_print,
    add_purge_line,
    add_same_color_print,
    add_spaghetti,
    embed_bed_in_tilted_camera_frame,
    make_grid_bed,
    make_smooth_bed,
    make_textured_pei_bed,
)


@pytest.fixture
def detector() -> BedCheckDetector:
    return BedCheckDetector()


def test_clear_smooth_bed_uneven_lighting(detector: BedCheckDetector) -> None:
    img = make_smooth_bed(lighting_gradient=70.0)
    res = detector.check(img, roi=FULL_ROI, debug=True)
    assert res.is_clear is True
    assert res.confidence >= 0.65
    assert res.obstructions == []
    assert res.debug is not None
    assert res.debug.detected_bed_type == "smooth"
    assert len(res.debug.debug_image_base64) > 100


def test_clear_textured_pei_bed_uneven_lighting(detector: BedCheckDetector) -> None:
    img = make_textured_pei_bed(grain_std=10.0, lighting_gradient=65.0)
    res = detector.check(img, roi=FULL_ROI, debug=True)
    assert res.is_clear is True
    assert res.obstructions == []
    assert res.debug is not None
    assert res.debug.detected_bed_type == "textured"


def test_clear_gridded_bed_uneven_lighting(detector: BedCheckDetector) -> None:
    img = make_grid_bed(lighting_gradient=55.0)
    res = detector.check(img, roi=FULL_ROI, debug=True)
    assert res.is_clear is True
    assert res.obstructions == []
    assert res.debug is not None
    assert res.debug.detected_bed_type == "grid"


def test_clear_tilted_dashed_grid_bed(detector: BedCheckDetector) -> None:
    import cv2

    # Simulate a Prusa-style dashed grid with slightly skewed ROI
    img = make_smooth_bed(base_bgr=(65, 78, 72), lighting_gradient=45.0)
    h, w = img.shape[:2]
    for y in range(120, h, 140):
        for x in range(0, w, 18):
            cv2.line(img, (x, y), (min(w - 1, x + 9), y), (145, 155, 145), 2, cv2.LINE_AA)
    for x in range(120, w, 140):
        for y in range(0, h, 18):
            cv2.line(img, (x, y), (x, min(h - 1, y + 9)), (145, 155, 145), 2, cv2.LINE_AA)

    # Slightly skewed hand-drawn ROI
    skewed_roi = [[0.06, 0.04], [0.94, 0.08], [0.96, 0.94], [0.02, 0.92]]
    res = detector.check(img, roi=skewed_roi, bed_type="auto", debug=True)
    assert res.is_clear is True
    assert res.debug is not None
    assert res.debug.detected_bed_type == "grid"


def test_colored_print_on_smooth_bed(detector: BedCheckDetector) -> None:
    img = add_colored_print(make_smooth_bed(), color_bgr=(30, 140, 240))
    res = detector.check(img, roi=FULL_ROI)
    assert res.is_clear is False
    assert len(res.obstructions) >= 1
    assert res.obstruction_score > 0.35


def test_colored_print_on_textured_pei_bed(detector: BedCheckDetector) -> None:
    img = add_colored_print(make_textured_pei_bed(), color_bgr=(230, 230, 230))
    res = detector.check(img, roi=FULL_ROI)
    assert res.is_clear is False
    assert len(res.obstructions) >= 1


def test_colored_print_on_gridded_bed(detector: BedCheckDetector) -> None:
    img = add_colored_print(make_grid_bed(), color_bgr=(40, 180, 70))
    res = detector.check(img, roi=FULL_ROI, debug=True)
    assert res.is_clear is False
    assert len(res.obstructions) >= 1
    assert res.debug is not None
    assert res.debug.detected_bed_type == "grid"


def test_same_color_print_on_textured_pei_bed(detector: BedCheckDetector) -> None:
    img = add_same_color_print(make_textured_pei_bed(grain_std=12.0))
    res = detector.check(img, roi=FULL_ROI)
    assert res.is_clear is False
    assert len(res.obstructions) >= 1


def test_purge_line_detected(detector: BedCheckDetector) -> None:
    img = add_purge_line(make_smooth_bed())
    res = detector.check(img, roi=FULL_ROI)
    assert res.is_clear is False
    assert len(res.obstructions) >= 1


def test_spaghetti_detected(detector: BedCheckDetector) -> None:
    img = add_spaghetti(make_textured_pei_bed())
    res = detector.check(img, roi=FULL_ROI)
    assert res.is_clear is False
    assert len(res.obstructions) >= 1


def test_tilted_camera_clear_and_obstructed(detector: BedCheckDetector) -> None:
    clear_bed = make_textured_pei_bed()
    frame_clear, roi = embed_bed_in_tilted_camera_frame(clear_bed)
    res_clear = detector.check(frame_clear, roi=roi)
    assert res_clear.is_clear is True

    obstructed_bed = add_colored_print(clear_bed, color_bgr=(50, 90, 230))
    frame_obs, roi = embed_bed_in_tilted_camera_frame(obstructed_bed)
    res_obs = detector.check(frame_obs, roi=roi)
    assert res_obs.is_clear is False
    assert len(res_obs.obstructions) >= 1
    # Projected normalized bbox should lie inside the ROI bounds
    x1, y1, x2, y2 = res_obs.obstructions[0].bbox_normalized
    assert 0.10 <= x1 < x2 <= 0.90
    assert 0.20 <= y1 < y2 <= 0.87


def test_exclusion_zone_masks_out_toolhead(detector: BedCheckDetector) -> None:
    bed = make_smooth_bed()
    # Place a parked toolhead in top-left corner of bed
    bed_with_toolhead = add_colored_print(bed, center=(95, 95), size=(70, 70), color_bgr=(210, 50, 50))

    # Without exclusion zone -> obstructed
    res_unmasked = detector.check(bed_with_toolhead, roi=FULL_ROI)
    assert res_unmasked.is_clear is False

    # With exclusion zone covering top-left corner -> clear
    excl = [[[0.0, 0.0], [0.28, 0.0], [0.28, 0.28], [0.0, 0.28]]]
    res_masked = detector.check(bed_with_toolhead, roi=FULL_ROI, exclusion_zones=excl)
    assert res_masked.is_clear is True


def test_unordered_roi_points_still_work(detector: BedCheckDetector) -> None:
    bed = make_smooth_bed()
    # Provide ROI corners in scrambled order
    scrambled_roi = [[1.0, 1.0], [0.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
    res = detector.check(bed, roi=scrambled_roi)
    assert res.is_clear is True


def test_extreme_lighting_dark_and_bright_clear_beds(detector: BedCheckDetector) -> None:
    # Very dim / night-time camera
    dim_bed = make_textured_pei_bed(base_bgr=(22, 24, 26), grain_std=5.0, lighting_gradient=15.0)
    res_dim = detector.check(dim_bed, roi=FULL_ROI)
    assert res_dim.is_clear is True

    # Very bright / strong overhead LED strip
    bright_bed = make_smooth_bed(base_bgr=(200, 202, 205), lighting_gradient=45.0)
    res_bright = detector.check(bright_bed, roi=FULL_ROI)
    assert res_bright.is_clear is True

    # Heavy warm amber LED color cast
    warm_bed = make_textured_pei_bed(base_bgr=(35, 95, 165), grain_std=9.0, lighting_gradient=50.0)
    res_warm = detector.check(warm_bed, roi=FULL_ROI)
    assert res_warm.is_clear is True


def test_gold_pei_bed_with_multiple_filament_colors(detector: BedCheckDetector) -> None:
    gold_pei = make_textured_pei_bed(base_bgr=(45, 125, 175), grain_std=9.5, lighting_gradient=40.0)
    assert detector.check(gold_pei, roi=FULL_ROI).is_clear is True

    # Black filament on gold PEI
    with_black = add_colored_print(gold_pei, color_bgr=(18, 18, 20))
    assert detector.check(with_black, roi=FULL_ROI).is_clear is False

    # White filament on gold PEI
    with_white = add_colored_print(gold_pei, color_bgr=(240, 240, 242))
    assert detector.check(with_white, roi=FULL_ROI).is_clear is False

    # Gold/same-color smooth print on gold PEI
    with_same = add_same_color_print(gold_pei)
    assert detector.check(with_same, roi=FULL_ROI).is_clear is False


def test_same_color_print_on_smooth_bed(detector: BedCheckDetector) -> None:
    smooth = make_smooth_bed(base_bgr=(40, 40, 44), lighting_gradient=30.0)
    with_same = add_same_color_print(smooth, size=(90, 90))
    res = detector.check(with_same, roi=FULL_ROI)
    assert res.is_clear is False
    assert len(res.obstructions) >= 1


def test_large_print_covering_35_percent_of_bed(detector: BedCheckDetector) -> None:
    # Verifies 2-pass trimmed illumination fit does not absorb a large print
    bed = make_textured_pei_bed()
    large_print = add_colored_print(bed, center=(320, 320), size=(360, 360), color_bgr=(215, 215, 220))
    res = detector.check(large_print, roi=FULL_ROI)
    assert res.is_clear is False
    assert res.obstruction_score > 0.5


def test_multiple_obstructions_detected(detector: BedCheckDetector) -> None:
    bed = make_smooth_bed()
    bed = add_colored_print(bed, center=(180, 180), size=(60, 60), color_bgr=(40, 180, 240))
    bed = add_colored_print(bed, center=(460, 440), size=(75, 55), color_bgr=(235, 70, 70))
    res = detector.check(bed, roi=FULL_ROI)
    assert res.is_clear is False
    assert len(res.obstructions) >= 2


def test_sensitivity_affects_small_debris(detector: BedCheckDetector) -> None:
    bed = make_smooth_bed()
    # Small 12x12 filament blob
    small_blob = add_colored_print(bed, center=(320, 320), size=(12, 12), color_bgr=(140, 140, 150))
    res_high = detector.check(small_blob, roi=FULL_ROI, sensitivity=0.9)
    assert res_high.is_clear is False


def test_degenerate_roi_and_full_exclusion_raise(detector: BedCheckDetector) -> None:
    bed = make_smooth_bed()
    # Collinear points
    with pytest.raises(ValueError):
        detector.check(bed, roi=[[0.1, 0.1], [0.2, 0.2], [0.3, 0.3], [0.4, 0.4]])

    # Exclusion zone covering 100% of bed
    with pytest.raises(ValueError):
        detector.check(
            bed,
            roi=FULL_ROI,
            exclusion_zones=[[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]],
        )


def test_debug_overlay_decodes_to_valid_image(detector: BedCheckDetector) -> None:
    import base64

    import cv2
    import numpy as np

    bed = add_colored_print(make_smooth_bed(), color_bgr=(40, 180, 240))
    res = detector.check(bed, roi=FULL_ROI, debug=True)
    assert res.debug is not None
    assert res.debug.processing_ms < 2000.0
    raw = base64.b64decode(res.debug.debug_image_base64)
    decoded = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape == (512, 512, 3)


def test_specular_glare_ignored_and_object_in_glare_rescued(detector: BedCheckDetector) -> None:
    import cv2
    import numpy as np

    bed = make_smooth_bed(base_bgr=(25, 28, 28), lighting_gradient=15.0)
    # Add a strong localized specular glare band across the bottom 35% of the bed
    glare_bed = bed.astype(np.float32)
    yy = np.linspace(0.0, 1.0, bed.shape[0], dtype=np.float32)[:, None]
    glare_band = np.clip((yy - 0.62) / 0.18, 0.0, 1.0) * 55.0
    glare_bed += glare_band[:, :, None]
    glare_bed_u8 = np.clip(glare_bed, 0, 255).astype(np.uint8)

    res_clear = detector.check(glare_bed_u8, roi=FULL_ROI, sensitivity=0.55)
    assert res_clear.is_clear is True

    # Place a small crisp print inside the glare zone and ensure it is rescued
    with_clip = add_colored_print(
        glare_bed_u8, center=(440, 540), size=(32, 32), color_bgr=(190, 190, 195)
    )
    res_obs = detector.check(with_clip, roi=FULL_ROI, sensitivity=0.55)
    assert res_obs.is_clear is False
    assert len(res_obs.obstructions) >= 1


def test_reference_mode_handles_markings_brightness_and_jitter(detector: BedCheckDetector) -> None:
    import cv2
    import numpy as np

    # Bed with permanent bright silkscreen markings
    ref_bed = make_smooth_bed(base_bgr=(35, 38, 38), lighting_gradient=20.0)
    cv2.putText(ref_bed, "PRINT AREA", (60, 560), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (230, 230, 230), 2)
    cv2.line(ref_bed, (40, 520), (600, 520), (220, 220, 220), 2)

    # Clear bed under +30% brightness + 1px camera shift
    cur_clear = np.clip(ref_bed.astype(np.float32) * 1.3 + 20.0, 0, 255).astype(np.uint8)
    M_shift = np.float32([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    cur_clear = cv2.warpAffine(cur_clear, M_shift, (ref_bed.shape[1], ref_bed.shape[0]))
    res_clear = detector.check(cur_clear, roi=FULL_ROI, reference_image=ref_bed, debug=True)
    assert res_clear.is_clear is True
    assert res_clear.debug is not None
    assert res_clear.debug.detected_bed_type == "reference"

    # With an actual print added
    cur_obs = add_colored_print(cur_clear, center=(320, 320), size=(70, 70), color_bgr=(40, 180, 90))
    res_obs = detector.check(cur_obs, roi=FULL_ROI, reference_image=ref_bed)
    assert res_obs.is_clear is False
    assert len(res_obs.obstructions) >= 1

