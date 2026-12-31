"""Regression tests for ComfyUI-NatuPy v0.2.6: view-independent detection, reference-anchored manual ROI, limited-animation cadence, and parallax drive hardening."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

import natupy_comfy
from natupy_comfy import tracker, warp


def _make_textured_bg(h: int, w: int, extra_w: int = 0, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    bg = rng.integers(30, 175, size=(h, w + extra_w, 3), dtype=np.uint8)
    bg = cv2.GaussianBlur(bg, (3, 3), 0.7)
    # High-contrast corner blocks so Shi-Tomasi + RANSAC lock cleanly across all 4 quadrants
    for y in range(16, h - 16, 40):
        for x in range(16, w + extra_w - 16, 40):
            cv2.rectangle(bg, (x, y), (x + 12, y + 12), (25, 45, 22), -1)
            cv2.circle(bg, (x + 24, y + 20), 5, (215, 225, 200), -1)
    return bg


def _draw_textured_torso(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    tw: int = 160,
    th: int = 210,
    *,
    chest_offset_y: float = 0.0,
    seed: int = 99,
) -> np.ndarray:
    """Draw a rich 2D-textured synthetic upper torso & return its boolean foreground mask."""
    h, w = canvas.shape[:2]
    x0 = int(round(cx - tw * 0.5))
    x1 = x0 + tw
    y0 = int(round(cy - th * 0.52))
    y1 = y0 + th

    rng = np.random.default_rng(seed)
    tex = np.full((th, tw, 3), (222, 138, 152), dtype=np.uint8)
    # Bold 2D collar, lapel, buttons, checkerboard crest, diagonal ribbons (strong NCC peaks in both X and Y!)
    for yy in range(0, th, 24):
        for xx in range(0, tw, 24):
            if ((yy // 24) + (xx // 24)) % 2 == 0:
                cv2.rectangle(tex, (xx + 2, yy + 2), (xx + 14, yy + 14), (175, 78, 102), -1)
    cv2.line(tex, (12, 10), (tw // 2, 58), (248, 238, 210), 6)
    cv2.line(tex, (tw - 12, 10), (tw // 2, 58), (248, 238, 210), 6)
    cv2.rectangle(tex, (tw // 2 - 18, 62), (tw // 2 + 18, 98), (75, 110, 210), -1)
    cv2.circle(tex, (tw // 2, 138), 18, (240, 220, 90), -1)
    cv2.circle(tex, (tw // 2 - 42, 46), 11, (65, 55, 85), -1)
    cv2.circle(tex, (tw // 2 + 42, 46), 11, (65, 55, 85), -1)
    grain = rng.integers(-14, 15, size=(th, tw, 3), dtype=np.int16)
    tex = np.clip(tex.astype(np.int16) + grain, 0, 255).astype(np.uint8)

    # Local chest shift for bounce-only drawing updates on stepped anime tests
    if abs(chest_offset_y) > 0.25:
        dy_i = int(round(chest_offset_y))
        patch = tex[max(0, 75) : min(th, 175), 24 : tw - 24].copy()
        dest_y0 = max(0, min(th - patch.shape[0], 75 + dy_i))
        tex[dest_y0 : dest_y0 + patch.shape[0], 24 : tw - 24] = patch

    fg_mask = np.zeros((h, w), dtype=bool)
    ix0, iy0 = max(0, x0), max(0, y0)
    ix1, iy1 = min(w, x1), min(h, y1)
    if ix1 > ix0 and iy1 > iy0:
        canvas[iy0:iy1, ix0:ix1] = tex[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0]
        fg_mask[iy0:iy1, ix0:ix1] = True
    return fg_mask


def _draw_anime_cel_character(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    *,
    pose_phase: float = 0.0,
) -> np.ndarray:
    """Draw a high-contrast cel-shaded anime upper torso + collar + hair edges on canvas."""
    h, w = canvas.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    tw, th = 164, 224
    x0, y0 = int(round(cx - tw * 0.5)), int(round(cy - th * 0.52))
    x1, y1 = x0 + tw, y0 + th
    cv2.rectangle(mask, (x0, y0), (x1, y1), 1, -1)
    fg = mask > 0
    canvas[fg] = (232, 165, 178)

    # Thick dark outline + crisp internal cel-shaded blouse/ribbon shapes shifting with pose_phase
    dy_c = int(round(12.0 * math.sin(pose_phase)))
    dx_c = int(round(5.0 * math.cos(pose_phase)))
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (28, 22, 34), 4)
    cv2.line(canvas, (x0 + 18, y0 + 16), (int(cx) + dx_c, y0 + 70 + dy_c), (245, 245, 250), 8)
    cv2.line(canvas, (x1 - 18, y0 + 16), (int(cx) + dx_c, y0 + 70 + dy_c), (245, 245, 250), 8)
    cv2.rectangle(canvas, (x0 + 28, y0 + 74 + dy_c), (x1 - 28, y0 + 126 + dy_c), (65, 88, 175), -1)
    cv2.rectangle(canvas, (x0 + 28, y0 + 74 + dy_c), (x1 - 28, y0 + 126 + dy_c), (20, 20, 28), 3)
    cv2.circle(canvas, (int(cx) + dx_c, y0 + 158 + dy_c), 22, (245, 215, 70), -1)
    cv2.circle(canvas, (int(cx) + dx_c, y0 + 158 + dy_c), 22, (24, 24, 30), 3)
    for k in range(3):
        lx = x0 + 36 + k * 46
        cv2.line(canvas, (lx, y0 + 18 + dy_c), (lx + 10, y0 + 195), (140, 62, 84), 4)
    return fg


def _make_pose_frame(cx: float, cy: float, w: int, h: int, *, side: bool = False) -> dict:
    pts = [(0.0, 0.0, 0.0)] * 18
    pts[0] = (cx + (24.0 if side else 0.0), cy - 110.0, 0.95)  # nose
    pts[1] = (cx, cy - 55.0, 0.95)  # neck
    if side:
        pts[2] = (cx - 4.0, cy - 50.0, 0.9)
        pts[5] = (cx + 4.0, cy - 50.0, 0.9)
        pts[8] = (cx - 4.0, cy + 125.0, 0.9)
        pts[11] = (cx + 4.0, cy + 125.0, 0.9)
    else:
        pts[2] = (cx - 75.0, cy - 48.0, 0.9)
        pts[5] = (cx + 75.0, cy - 48.0, 0.9)
        pts[8] = (cx - 52.0, cy + 125.0, 0.9)
        pts[11] = (cx + 52.0, cy + 125.0, 0.9)
    flat = [v for triple in pts for v in triple]
    return {"canvas_width": w, "canvas_height": h, "people": [{"pose_keypoints_2d": flat}]}


def test_v026_version():
    assert natupy_comfy.__version__ == "0.2.6"


def test_view_independent_detection_invariance_and_side_subsumption(monkeypatch):
    """All 4 view_angle hints MUST produce identical person_count, detection_method, and selected identity."""
    n, h, w = 32, 720, 960
    clip = np.repeat(_make_textured_bg(h, w, seed=11)[None, ...], n, axis=0)
    sids = [int(i) for i in np.unique(np.linspace(0, n - 1, 8, dtype=int))]
    monkeypatch.setattr(tracker, "_detect_hog_people_shot", lambda *a, **k: ([], 1))

    # 1) Exact boundary regression: native Haar ppm / anime ppm = 1.173 <= 1.40, whereas old side override
    #    scaled Haar ppm by 185/155 = 1.1935 -> 1.4002 > 1.40, falsely splitting 1 person into 2-3 tracks!
    def _anime_1(*a, view_hint="auto", **k):
        assert view_hint == "auto", f"Detector must be invoked view-independently, got {view_hint!r}"
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(n)]
        fx, fy, fw, fh = 340.0, 120.0, 270.0, 270.0
        ppm = fh / 270.0  # 1.000
        for i in sids:
            obs[i].append(
                tracker._PersonObs(
                    frame_idx=i,
                    bbox=(fx - 0.55 * fw, fy - 0.10 * fh, fx + 1.55 * fw, fy + 2.30 * fh),
                    torso_xy=(fx + 0.5 * fw, fy + 1.44 * fh),
                    anchor_type="thorax_midline",
                    px_per_mm=ppm,
                    yaw_rad=0.0,
                    confidence=0.80,
                    method="opencv_anime_lbp",
                    face_box=(fx, fy, fw, fh),
                    native_view="front",
                    native_px_per_mm=ppm,
                )
            )
        return obs, max(1, sids[1] - sids[0])

    def _haar_cheek_14002(*a, view_hint="auto", **k):
        assert view_hint == "auto", f"Detector must be invoked view-independently, got {view_hint!r}"
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(n)]
        # fh = 217.0 -> native front ppm = 217/185 = 1.17297 <= 1.40 (OLD side ppm = 217/155 = 1.4000.. -> 217.04 -> 1.40026!)
        fx, fy, fw, fh = 365.0, 145.0, 217.04, 217.04
        ppm = fh / 185.0  # 1.17319
        for i in (sids[0], sids[2]):
            obs[i].append(
                tracker._PersonObs(
                    frame_idx=i,
                    bbox=(fx - 0.8 * fw, fy - 0.2 * fh, fx + 1.8 * fw, fy + 3.2 * fh),
                    torso_xy=(fx + 0.5 * fw, fy + 2.42 * fh),
                    anchor_type="thorax_midline",
                    px_per_mm=ppm,
                    yaw_rad=0.0,
                    confidence=0.80,
                    method="opencv_haar",
                    face_box=(fx, fy, fw, fh),
                    native_view="front",
                    native_px_per_mm=ppm,
                )
            )
        return obs, max(1, sids[1] - sids[0])

    monkeypatch.setattr(tracker, "_detect_anime_face_shot", _anime_1)
    monkeypatch.setattr(tracker, "_detect_haar_shot", _haar_cheek_14002)

    results = {}
    for va in ("auto", "front", "side_left", "side_right"):
        r = tracker.analyze_video_track(clip, fps=24.0, view_angle=va)
        assert r.has_eligible_subject is True
        s = r.shots[0]
        assert s.person_count == 1, f"view_angle={va} falsely split into {s.person_count}!"
        assert s.detection_method == "opencv_anime_lbp"
        assert s.selected_track == 0
        results[va] = s

    assert results["side_left"].view_angle == "side_left"
    assert results["side_right"].view_angle == "side_right"
    assert results["front"].view_angle == "front"
    assert results["side_left"].anchor_x_px[0] > results["front"].anchor_x_px[0]
    assert results["side_right"].anchor_x_px[0] < results["front"].anchor_x_px[0]

    # 2) Genuine 2-person scene MUST fail closed identically across ALL 4 view_angle values!
    def _two_haar(*a, view_hint="auto", **k):
        assert view_hint == "auto"
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(n)]
        for i in sids:
            for fx in (140.0, 660.0):
                fy, fw, fh = 150.0, 120.0, 120.0
                ppm = fh / 185.0
                obs[i].append(
                    tracker._PersonObs(
                        frame_idx=i,
                        bbox=(fx - 0.8 * fw, fy - 0.2 * fh, fx + 1.8 * fw, fy + 3.2 * fh),
                        torso_xy=(fx + 0.5 * fw, fy + 2.42 * fh),
                        anchor_type="thorax_midline",
                        px_per_mm=ppm,
                        yaw_rad=0.0,
                        confidence=0.80,
                        method="opencv_haar",
                        face_box=(fx, fy, fw, fh),
                        native_view="front",
                        native_px_per_mm=ppm,
                    )
                )
        return obs, max(1, sids[1] - sids[0])

    monkeypatch.setattr(tracker, "_detect_anime_face_shot", lambda *a, **k: ([], 1))
    monkeypatch.setattr(tracker, "_detect_haar_shot", _two_haar)
    for va in ("auto", "front", "side_left", "side_right"):
        r2 = tracker.analyze_video_track(clip, fps=24.0, view_angle=va)
        assert r2.has_eligible_subject is False
        assert r2.shots[0].person_count == 2
        assert "SKIPPED_MULTI_PERSON_NO_TARGET" in r2.shots[0].reason

    # 3) _project_obs_for_view cleanly projects Haar scale/anchor using exact face_box
    haar_raw = tracker._PersonObs(
        frame_idx=0,
        bbox=(200.0, 100.0, 460.0, 440.0),
        torso_xy=(330.0, 442.0),
        anchor_type="thorax_midline",
        px_per_mm=100.0 / 185.0,
        yaw_rad=0.0,
        confidence=0.80,
        method="opencv_haar",
        face_box=(280.0, 120.0, 100.0, 100.0),
        native_view="front",
        native_px_per_mm=100.0 / 185.0,
    )
    proj_sl = tracker._project_obs_for_view(haar_raw, "side_left")
    assert math.isclose(proj_sl.px_per_mm, 100.0 / 155.0, abs_tol=1e-6)
    assert math.isclose(proj_sl.native_px_per_mm, 100.0 / 185.0, abs_tol=1e-6)
    assert math.isclose(proj_sl.yaw_rad, -math.pi * 0.5, abs_tol=1e-6)
    assert proj_sl.torso_xy[0] > haar_raw.torso_xy[0]


def test_manual_reference_anchored_tracking_drift_and_loss_safety(monkeypatch):
    """Reference-anchored manual ROI preserves f=0 exact, locks <= 5% torso width, and fades w_track->0 on sustained loss."""
    n, h, w = 64, 480, 560
    bg_big = _make_textured_bg(h, w, extra_w=320, seed=41)
    # No face detector involved!
    monkeypatch.setattr(tracker, "_detect_haar_shot", lambda *a, **k: ([], 1))
    monkeypatch.setattr(tracker, "_detect_anime_face_shot", lambda *a, **k: ([], 1))

    # 1) Diagonal moving + bouncing textured torso over scrolling distractor background
    frames = np.empty((n, h, w, 3), dtype=np.uint8)
    gt_x = np.empty(n, dtype=np.float64)
    gt_y = np.empty(n, dtype=np.float64)
    tw = 160
    for t in range(n):
        pan = int(round(4.0 * t))
        fr = bg_big[:, pan : pan + w].copy()
        cx = 200.0 + 1.8 * t
        cy = 240.0 + 0.6 * t + 14.0 * math.sin(2.0 * math.pi * 2.0 * t / 24.0)
        gt_x[t] = cx
        gt_y[t] = cy
        _draw_textured_torso(fr, cx, cy, tw=tw, th=220, seed=101)
        frames[t] = fr

    cx0_norm, cy0_norm = float(gt_x[0] / w), float(gt_y[0] / h)
    tr = tracker.analyze_video_track(
        frames,
        fps=24.0,
        roi_mode="manual",
        view_angle="front",
        manual_chest_x=cx0_norm,
        manual_chest_y=cy0_norm,
        manual_px_per_mm=0.80,
    )
    assert tr.has_eligible_subject is True
    s = tr.shots[0]
    assert math.isclose(float(s.anchor_x_px[0]), cx0_norm * w, abs_tol=1e-6)
    assert math.isclose(float(s.anchor_y_px[0]), cy0_norm * h, abs_tol=1e-6)
    err = np.hypot(s.anchor_x_px - gt_x, s.anchor_y_px - gt_y)
    assert float(np.median(err)) <= 0.05 * tw, f"Manual anchor drifted: median err={np.median(err):.2f}px > {0.05*tw:.2f}px"
    assert s.manual_tracking_lost_frames == 0
    assert float(np.min(s.w_track)) == 1.0

    # 2) Sustained complete occlusion (f=16..46) with a crossing textured distractor -> w_track fades to 0.0!
    frames_occ = np.empty((n, h, w, 3), dtype=np.uint8)
    for t in range(n):
        fr = bg_big[:, 0:w].copy()
        cx = 280.0
        cy = 240.0 + 12.0 * math.sin(2.0 * math.pi * 2.0 * t / 24.0)
        if 16 <= t <= 46:
            # Draw unrelated crossing distractor (completely different dark diagonal coat/bag texture, no original torso visible!)
            dx0 = int(round(190.0 + 6.0 * (t - 16) - 110.0))
            dx1 = dx0 + 220
            dy0, dy1 = 100, 390
            ix0, ix1 = max(0, dx0), min(w, dx1)
            if ix1 > ix0:
                rng_d = np.random.default_rng(777)
                dist_tex = np.full((dy1 - dy0, dx1 - dx0, 3), (38, 62, 48), dtype=np.uint8)
                for sy in range(-220, dy1 - dy0 + 220, 22):
                    cv2.line(dist_tex, (0, sy), (dx1 - dx0, sy + 90), (22, 128, 86), 5)
                dist_tex = np.clip(
                    dist_tex.astype(np.int16) + rng_d.integers(-18, 19, size=dist_tex.shape, dtype=np.int16), 0, 255
                ).astype(np.uint8)
                fr[dy0:dy1, ix0:ix1] = dist_tex[:, ix0 - dx0 : ix1 - dx0]
        else:
            _draw_textured_torso(fr, cx, cy, tw=tw, th=220, seed=101)
        frames_occ[t] = fr

    tr_occ = tracker.analyze_video_track(
        frames_occ,
        fps=24.0,
        roi_mode="manual",
        view_angle="front",
        manual_chest_x=280.0 / w,
        manual_chest_y=240.0 / h,
        manual_px_per_mm=0.80,
    )
    assert tr_occ.has_eligible_subject is True
    so = tr_occ.shots[0]
    assert so.manual_tracking_lost_frames > 0
    assert float(np.min(so.w_track[26:46])) == 0.0
    # Reacquires cleanly after distractor exits
    assert float(so.w_track[-1]) > 0.8

    wr_occ = warp.warp_video_self_refine(
        frames_occ,
        fps=24.0,
        volume_ml=600.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_occ,
        roi_mode="manual",
        warp_mode="additive",
        compact_output=True,
    )
    assert wr_occ.applied is True
    assert wr_occ.telemetry["manual_tracking_lost_frames"] > 0
    zero_frames = np.flatnonzero(so.w_track <= 1e-6)
    assert zero_frames.size > 0
    for zf in zero_frames:
        assert np.array_equal(wr_occ.images_rgb[int(zf)], frames_occ[int(zf)])

    # 3) Compatibility guard: solid low-texture synthetic clip & B==1 still NEVER falsely trigger tracking loss!
    flat_n = 24
    flat_clip = np.full((flat_n, 384, 384, 3), (40, 120, 60), dtype=np.uint8)
    cv2.rectangle(flat_clip[:, :, :], (0, 0), (0, 0), (0, 0, 0), 1)
    for t in range(flat_n):
        cv2.rectangle(flat_clip[t], (110, 90), (270, 310), (225, 165, 175), -1)
    tr_flat = tracker.analyze_video_track(
        flat_clip, fps=24.0, roi_mode="manual", manual_chest_x=0.5, manual_chest_y=0.5, manual_px_per_mm=0.8
    )
    assert tr_flat.shots[0].manual_tracking_lost_frames == 0
    assert float(np.min(tr_flat.shots[0].w_track)) == 1.0

    tr_still = tracker.analyze_video_track(
        frames[:1], fps=24.0, roi_mode="manual", manual_chest_x=cx0_norm, manual_chest_y=cy0_norm, manual_px_per_mm=0.8
    )
    assert tr_still.shots[0].manual_tracking_lost_frames == 0
    assert float(np.min(tr_still.shots[0].w_track)) == 1.0


@pytest.mark.parametrize("pattern,fps", [("2s", 24.0), ("2s", 23.976), ("3s", 24.0), ("mixed", 24.0)])
def test_mixed_cadence_stepped_foreground_with_24fps_panning_bg(pattern, fps):
    """2s/3s/mixed foreground holds stay locked on held cels while 24 fps panning background stays bit-exact."""
    n, h, w = 48, 384, 480
    bg_big = _make_textured_bg(h, w, extra_w=n * 5 + 32, seed=23)
    frames = np.empty((n, h, w, 3), dtype=np.uint8)
    bg_masks = np.zeros((n, h, w), dtype=bool)
    hold_expected = np.zeros(n, dtype=bool)

    last_phase = 0.0
    for t in range(n):
        pan = 4 * t  # Smooth 24 fps background pan on EVERY frame!
        fr = bg_big[:, pan : pan + w].copy()
        if pattern == "2s":
            is_active = (t == 0) or (t % 2 == 0)
        elif pattern == "3s":
            is_active = (t == 0) or (t % 3 == 0)
        else:
            # Mixed 2s / 3s cadence without fixed parity
            is_active = t in {0, 2, 5, 7, 10, 12, 14, 17, 20, 22, 24, 27, 30, 32, 34, 37, 40, 42, 44, 47}
        if is_active:
            last_phase = 2.0 * math.pi * 2.0 * t / fps
        else:
            hold_expected[t] = True
        fg_m = _draw_anime_cel_character(fr, 240.0, 210.0, pose_phase=last_phase)
        frames[t] = fr
        bg_masks[t] = ~fg_m

    tr = tracker.analyze_video_track(
        frames,
        fps=fps,
        roi_mode="manual",
        view_angle="front",
        manual_chest_x=240.0 / w,
        manual_chest_y=210.0 / h,
        manual_px_per_mm=0.80,
    )
    assert tr.has_eligible_subject is True
    s = tr.shots[0]
    assert s.cadence_mode == "stepped_foreground", f"pattern={pattern} fps={fps} not detected as stepped_foreground!"
    assert int(np.sum(s.fg_hold_mask)) >= int(np.sum(hold_expected)) - 4

    # Inject synthetic active vertical drive so warp is guaranteed well above deadband
    t_ax = np.arange(n, dtype=np.float64) / fps
    s.drive_y_m = 0.025 * np.sin(2.0 * math.pi * 2.0 * t_ax)
    s.drive_x_m = np.zeros(n, dtype=np.float64)

    res = warp.warp_video_self_refine(
        frames,
        fps=fps,
        volume_ml=743.54,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr,
        roi_mode="manual",
        warp_mode="additive",
        compact_output=True,
        capture_pixel_fields=True,
    )
    assert res.applied is True
    assert res.telemetry["cadence_mode"] == "stepped_foreground"
    assert res.telemetry["fg_hold_frames"] > 0
    assert res.telemetry["shots"][0]["reused_hold_frames"] > 0
    assert res.telemetry["min_det_j"] >= 0.20

    # Smooth 24 fps panning background stays BIT-EXACT on EVERY frame (0.0 diff)!
    diff = np.max(np.abs(res.images_rgb.astype(np.int16) - frames.astype(np.int16)), axis=-1)
    assert int(diff[bg_masks].max()) == 0
    assert int(diff[res.bust_mask == 0].max()) == 0

    # Held foreground frames reuse exact local deformation deltas when genuinely unoccluded
    # (clear internal occ patches on this assertion so we verify exact reuse without panning-ribbon DIS outlier blobs)
    tr_reuse = tr
    tr_reuse.occ_patches = None
    tr_reuse.occlusion_mask = np.zeros((n, h, w), dtype=np.uint8)
    s.occ_coverage = np.zeros(n, dtype=np.float32)
    s.is_quasi_static_occ = np.zeros(n, dtype=bool)
    res_reuse = warp.warp_video_self_refine(
        frames,
        fps=fps,
        volume_ml=743.54,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_reuse,
        roi_mode="manual",
        warp_mode="additive",
        compact_output=True,
    )
    sdy = res_reuse.telemetry["signed_dy_series_px"]
    hold_idxs = [int(i) for i in np.flatnonzero(s.fg_hold_mask)]
    assert len(hold_idxs) > 0
    same_dy_holds = sum(1 for hi in hold_idxs if abs(sdy[hi] - sdy[hi - 1]) <= 0.35)
    assert same_dy_holds == len(hold_idxs), f"Expected exact held dY reuse on unoccluded holds, got {same_dy_holds}/{len(hold_idxs)}"

    # Incoming external occluder entering on a hold frame MUST be masked out immediately!
    first_hold = int(np.flatnonzero(s.fg_hold_mask)[0])
    ext_occ = np.zeros((n, h, w), dtype=np.float32)
    ext_occ[first_hold, 150:290, 170:310] = 1.0
    res_occ = warp.warp_video_self_refine(
        frames,
        fps=fps,
        volume_ml=743.54,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr,
        occlusion_mask=ext_occ,
        roi_mode="manual",
        warp_mode="additive",
        compact_output=True,
    )
    assert res_occ.applied is True
    assert np.array_equal(
        res_occ.images_rgb[first_hold, 150:290, 170:310],
        frames[first_hold, 150:290, 170:310],
    )


def test_continuous_and_static_scenes_stay_continuous_cadence():
    """Static scenes (p75_fg < 6.0) and smooth 24 fps continuous scenes stay cadence_mode='continuous'."""
    n, h, w = 36, 384, 480
    bg = _make_textured_bg(h, w, seed=33)

    static_frames = np.empty((n, h, w, 3), dtype=np.uint8)
    cont_frames = np.empty((n, h, w, 3), dtype=np.uint8)
    for t in range(n):
        f_st = bg.copy()
        _draw_anime_cel_character(f_st, 240.0, 210.0, pose_phase=0.0)
        static_frames[t] = f_st

        f_ct = bg.copy()
        _draw_anime_cel_character(f_ct, 240.0, 210.0, pose_phase=2.0 * math.pi * 2.0 * t / 24.0)
        cont_frames[t] = f_ct

    for clip in (static_frames, cont_frames):
        tr = tracker.analyze_video_track(
            clip, fps=24.0, roi_mode="manual", view_angle="front",
            manual_chest_x=240.0 / w, manual_chest_y=210.0 / h, manual_px_per_mm=0.80,
        )
        assert tr.shots[0].cadence_mode == "continuous"
        assert int(np.sum(tr.shots[0].fg_hold_mask)) == 0


def test_tracking_pan_horizontal_attenuation_and_ransac_spike_clamp():
    """Constant-velocity lateral tracking pan produces negligible spurious horizontal drive while keeping vertical bounce."""
    n, h, w = 48, 288, 448
    bg_big = _make_textured_bg(h, w, extra_w=n * 8 + 40, seed=55)
    frames = np.empty((n, h, w, 3), dtype=np.uint8)
    poses = []
    for t in range(n):
        pan = 6 * t  # Strong constant-velocity tracking pan (+6 px/frame)
        fr = bg_big[:, pan : pan + w].copy()
        cx = 224.0
        cy = 150.0 + 12.0 * math.sin(2.0 * math.pi * 2.0 * t / 24.0)  # Genuine vertical bounce, centered horizontally!
        _draw_textured_torso(fr, cx, cy, tw=130, th=180, seed=5)
        frames[t] = fr
        poses.append(_make_pose_frame(cx, cy, w, h, side=True))

    tr = tracker.analyze_video_track(frames, fps=24.0, pose_keypoints=poses, camera_stabilize=True)
    assert tr.has_eligible_subject is True
    s = tr.shots[0]
    assert s.camera_comp_method == "ransac_similarity"
    dx_mm = s.drive_x_m * 1000.0
    dy_mm = s.drive_y_m * 1000.0
    # Horizontal drift/parallax must be strongly attenuated relative to the vertical bounce!
    assert float(np.ptp(dx_mm)) < 15.0, f"Spurious pan horizontal drive leaked: ptp={np.ptp(dx_mm):.2f} mm"
    assert float(np.ptp(dy_mm)) > 20.0, f"Vertical bounce was attenuated: ptp={np.ptp(dy_mm):.2f} mm"

    # Also verify isolated single-frame RANSAC layer-switch spike clamp (+45 px jump on 1 frame)
    orig_cam = tracker._compute_camera_motion_step
    calls = {"n": 0}

    def _spike_frame15(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 15:
            return (True, 45.0, 38.0)
        return orig_cam(*args, **kwargs)

    tracker._compute_camera_motion_step = _spike_frame15
    try:
        tr_sp = tracker.analyze_video_track(frames, fps=24.0, pose_keypoints=poses, camera_stabilize=True)
    finally:
        tracker._compute_camera_motion_step = orig_cam
    s_sp = tr_sp.shots[0]
    dy_step_max = float(np.max(np.abs(np.diff(s_sp.drive_y_m * 1000.0 * s_sp.px_per_mm))))
    assert dy_step_max < 15.0, f"Single-frame RANSAC spike not clamped: max step={dy_step_max:.2f} px"


def test_r1_hog_gap_bridging_preserves_two_subject_identity_all_views(monkeypatch):
    """P0 (Astra+Devin): 57/64-frame interior Haar gap NEVER steals Track 1's HOG anchor (x=310) for Track 0 (x=240)."""
    n, h, w = 64, 544, 640
    clip = np.repeat(_make_textured_bg(h, w, seed=61)[None, ...], n, axis=0)
    monkeypatch.setattr(tracker, "_detect_anime_face_shot", lambda *a, **k: ([], 1))

    # Two Haar subjects with a 57-frame gap (only f=0 and f=63 detected; x=240 and x=310 native!)
    def _haar_gap(*a, view_hint="auto", **k):
        assert view_hint == "auto"
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(n)]
        for fi in (0, 63):
            for fx_c in (240.0, 310.0):
                fw = fh = 52.0
                fx, fy = fx_c - 0.5 * fw, 120.0
                ppm = fh / 185.0
                obs[fi].append(
                    tracker._PersonObs(
                        frame_idx=fi,
                        bbox=(fx - 0.8 * fw, fy - 0.2 * fh, fx + 1.8 * fw, fy + 3.2 * fh),
                        torso_xy=(fx_c, fy + 2.42 * fh),
                        anchor_type="thorax_midline",
                        px_per_mm=ppm,
                        yaw_rad=0.0,
                        confidence=0.80,
                        method="opencv_haar",
                        face_box=(fx, fy, fw, fh),
                        native_view="front",
                        native_px_per_mm=ppm,
                    )
                )
        return obs, 63

    # HOG sees ONLY Track 1 at x=310 at f=32 (inside Track 0's side_left projected neighborhood!)
    def _hog_only_right(*a, view_hint="auto", **k):
        assert view_hint == "auto"
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(n)]
        for fi in (16, 32, 48):
            obs[fi].append(
                tracker._PersonObs(
                    frame_idx=fi,
                    bbox=(270.0, 60.0, 350.0, 440.0),
                    torso_xy=(310.0, 245.8),
                    anchor_type="thorax_midline",
                    px_per_mm=0.20,
                    yaw_rad=0.0,
                    confidence=0.80,
                    method="opencv_hog",
                    native_view="front",
                    native_px_per_mm=0.20,
                )
            )
            obs[fi].append(
                tracker._PersonObs(
                    frame_idx=fi,
                    bbox=(200.0, 60.0, 280.0, 440.0),
                    torso_xy=(240.0, 245.8),
                    anchor_type="thorax_midline",
                    px_per_mm=0.20,
                    yaw_rad=0.0,
                    confidence=0.80,
                    method="opencv_hog",
                    native_view="front",
                    native_px_per_mm=0.20,
                )
            )
        return obs, 16

    monkeypatch.setattr(tracker, "_detect_haar_shot", _haar_gap)
    monkeypatch.setattr(tracker, "_detect_hog_people_shot", _hog_only_right)

    ref_t0_x = None
    ref_t1_x = None
    for va in ("auto", "front", "side_left", "side_right"):
        r0 = tracker.analyze_video_track(clip, fps=24.0, view_angle=va, target_track=0)
        assert r0.has_eligible_subject is True
        s0 = r0.shots[0]
        assert s0.person_count == 2 and s0.selected_track == 0
        # Under side_left projection, Track 0 moves +0.65*52 = +33.8 px from 240 -> 273.8 (NEVER steals x=310!)
        expected_shift = 0.65 * 52.0 if va == "side_left" else (-0.65 * 52.0 if va == "side_right" else 0.0)
        assert abs(float(s0.anchor_x_px[32]) - (240.0 + expected_shift)) < 6.0, (
            f"va={va}: Track 0 drifted/stole Track 1 HOG anchor: x[32]={s0.anchor_x_px[32]:.1f}"
        )

        ra = tracker.analyze_video_track(clip, fps=24.0, view_angle=va, analyze_all_people=True)
        st0, st1 = ra.shots[0].sub_tracks[0], ra.shots[0].sub_tracks[1]
        assert abs(float(st0.anchor_x_px[32]) - (240.0 + expected_shift)) < 6.0
        assert abs(float(st1.anchor_x_px[32]) - (310.0 + expected_shift)) < 6.0
        if va == "auto":
            ref_t0_x = float(st0.anchor_x_px[32])
            ref_t1_x = float(st1.anchor_x_px[32])
    assert ref_t0_x is not None and ref_t1_x is not None and ref_t1_x - ref_t0_x > 60.0


def test_r1_manual_latch_distractor_stale_face_short_shot_inloop_occ_and_zoom(monkeypatch):
    """P0/P1: latch, repeating-fabric rejection, crossing distractor, stale face veto, 16f loss, in-loop occ, and 1.37x zoom."""
    import time

    n, h, w = 48, 480, 560
    bg = _make_textured_bg(h, w, seed=71)

    # 1) Ambiguous repeating-fabric latch: once manual_in_lost latches, rejected med_ncc >= 0.45 MUST NOT clear it!
    orig_reg = tracker._register_manual_ref_patches
    call_phase = {"mode": "occ"}

    def _mock_reg(frame_gray, bank, pred_x, pred_y, ppm, **kw):
        if call_phase["mode"] == "ambig":
            return (False, 0.0, 0.0, 0.60, 0.52, 0, 0.01, kw.get("cur_scale", 1.0))
        return orig_reg(frame_gray, bank, pred_x, pred_y, ppm, **kw)

    monkeypatch.setattr(tracker, "_detect_haar_shot", lambda *a, **k: ([], 1))
    monkeypatch.setattr(tracker, "_detect_anime_face_shot", lambda *a, **k: ([], 1))

    frames_latch = np.empty((n, h, w, 3), dtype=np.uint8)
    for t in range(n):
        fr = bg.copy()
        if t < 10:
            _draw_textured_torso(fr, 280.0, 240.0, tw=160, th=220, seed=101)
        else:
            # Blank/unrelated region after f=10 so latch engages, then mock ambiguous med_ncc=0.52 rejected hits
            cv2.rectangle(fr, (160, 90), (400, 390), (48, 72, 58), -1)
        frames_latch[t] = fr

    calls_l = {"n": 0}

    def _reg_latch(frame_gray, bank, pred_x, pred_y, ppm, **kw):
        calls_l["n"] += 1
        if calls_l["n"] >= 8:
            # Unaccepted repeating-fabric match with high med_ncc=0.55 MUST NOT unlock manual_in_lost!
            return (False, 0.0, 0.0, 0.62, 0.55, 0, 0.01, kw.get("cur_scale", 1.0))
        return orig_reg(frame_gray, bank, pred_x, pred_y, ppm, **kw)

    monkeypatch.setattr(tracker, "_register_manual_ref_patches", _reg_latch)
    tr_latch = tracker.analyze_video_track(
        frames_latch, fps=24.0, roi_mode="manual", view_angle="front",
        manual_chest_x=280.0 / w, manual_chest_y=240.0 / h, manual_px_per_mm=0.80,
    )
    assert tr_latch.shots[0].manual_tracking_lost_frames > 0
    assert float(tr_latch.shots[0].w_track[-1]) == 0.0
    monkeypatch.setattr(tracker, "_register_manual_ref_patches", orig_reg)

    # 2) Stale +-8 face hit MUST NOT veto loss when reference patches collapsed
    def _stale_face_only(*a, **k):
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(n)]
        for fi in (0, 6, 12, 18):
            obs[fi].append(
                tracker._PersonObs(
                    frame_idx=fi, bbox=(200, 20, 360, 260), torso_xy=(280, 240),
                    anchor_type="thorax_midline", px_per_mm=0.6, yaw_rad=0.0, confidence=0.8,
                    method="opencv_haar", face_box=(230, 50, 100, 100), native_view="front", native_px_per_mm=0.6,
                )
            )
        return obs, 6

    monkeypatch.setattr(tracker, "_detect_haar_shot", _stale_face_only)
    tr_sf = tracker.analyze_video_track(
        frames_latch, fps=24.0, roi_mode="manual", view_angle="front",
        manual_chest_x=280.0 / w, manual_chest_y=240.0 / h, manual_px_per_mm=0.80,
    )
    assert tr_sf.shots[0].manual_tracking_lost_frames > 0
    assert float(tr_sf.shots[0].w_track[-1]) == 0.0
    monkeypatch.setattr(tracker, "_detect_haar_shot", lambda *a, **k: ([], 1))

    # 3) Short-shot (n=16) sustained occlusion triggers tracking-loss zero-warp safety!
    frames_16 = frames_latch[:16].copy()
    # Keep first 4 frames visible, occlude f=4..15
    for t in range(4, 16):
        fr = bg.copy()
        cv2.rectangle(fr, (160, 90), (400, 390), (42, 65, 52), -1)
        frames_16[t] = fr
    tr_16 = tracker.analyze_video_track(
        frames_16, fps=24.0, roi_mode="manual", view_angle="front",
        manual_chest_x=280.0 / w, manual_chest_y=240.0 / h, manual_px_per_mm=0.80,
    )
    assert tr_16.shots[0].manual_tracking_lost_frames > 0
    assert float(tr_16.shots[0].w_track[-1]) == 0.0

    # 4) Crossing distractor with med_ncc hovering at 0.48 (rejected!) triggers drift/consecutive-reject latch!
    def _distractor_med048(frame_gray, bank, pred_x, pred_y, ppm, **kw):
        return (False, 0.0, 0.0, 0.56, 0.48, 0, 0.02, kw.get("cur_scale", 1.0))

    monkeypatch.setattr(tracker, "_register_manual_ref_patches", _distractor_med048)
    tr_d48 = tracker.analyze_video_track(
        frames_latch, fps=24.0, roi_mode="manual", view_angle="front",
        manual_chest_x=280.0 / w, manual_chest_y=240.0 / h, manual_px_per_mm=0.80,
    )
    assert tr_d48.shots[0].manual_tracking_lost_frames > 0
    assert float(tr_d48.shots[0].w_track[-1]) == 0.0
    monkeypatch.setattr(tracker, "_register_manual_ref_patches", orig_reg)

    # 5) 1.0 -> 1.37x face-free textured zoom stays <= 5% initial torso width median error AND runs fast (< 6s)!
    nz = 48
    base_torso_canvas = np.zeros((220, 160, 3), dtype=np.uint8)
    _draw_textured_torso(base_torso_canvas, 80.0, 114.4, tw=160, th=220, seed=101)
    zoom_frames = np.empty((nz, h, w, 3), dtype=np.uint8)
    for t in range(nz):
        sc = 1.0 + 0.37 * (t / float(nz - 1))
        zw, zh = int(round(160 * sc)), int(round(220 * sc))
        zt = cv2.resize(base_torso_canvas, (zw, zh), interpolation=cv2.INTER_LINEAR)
        fr = bg.copy()
        x0 = max(0, int(round(280.0 - 0.5 * zw)))
        y0 = max(0, int(round(240.0 - 0.52 * zh)))
        x1, y1 = min(w, x0 + zw), min(h, y0 + zh)
        fr[y0:y1, x0:x1] = zt[: y1 - y0, : x1 - x0]
        zoom_frames[t] = fr

    t0_z = time.perf_counter()
    tr_z = tracker.analyze_video_track(
        zoom_frames, fps=24.0, roi_mode="manual", view_angle="front",
        manual_chest_x=280.0 / w, manual_chest_y=240.0 / h, manual_px_per_mm=0.80,
    )
    dt_z = time.perf_counter() - t0_z
    sz = tr_z.shots[0]
    err_z = np.hypot(sz.anchor_x_px - 280.0, sz.anchor_y_px - 240.0)
    assert float(np.median(err_z)) <= 0.05 * 160.0, f"Zoom median err={np.median(err_z):.2f}px > 8.0px"
    assert sz.manual_tracking_lost_frames == 0
    assert dt_z < 6.0, f"Manual zoom tracking too slow: {dt_z:.2f}s"

    # 6) In-loop corrected coordinates keep occlusion mask aligned under induced +150 px DIS drift!
    frames_drift = np.empty((24, h, w, 3), dtype=np.uint8)
    for t in range(24):
        fr = bg.copy()
        _draw_textured_torso(fr, 280.0, 240.0, tw=160, th=220, seed=101)
        if 10 <= t <= 16:
            # Draw moving red block inside TRUE chest at (280, 240)
            bx = 220 + (t - 10) * 14
            cv2.rectangle(fr, (bx, 200), (bx + 44, 280), (220, 40, 40), -1)
        frames_drift[t] = fr

    orig_dis_create = cv2.DISOpticalFlow_create

    class _BiasedDIS:
        def __init__(self, inner):
            self._inner = inner

        def setPatchStride(self, v):
            return self._inner.setPatchStride(v)

        def calc(self, a, b, out):
            fl = self._inner.calc(a, b, out)
            fl = fl.copy()
            fl[..., 0] += 8.0  # induce ~+180px cumulative raw DIS drift if uncorrected!
            return fl

    monkeypatch.setattr(cv2, "DISOpticalFlow_create", lambda preset: _BiasedDIS(orig_dis_create(preset)))
    tr_dr = tracker.analyze_video_track(
        frames_drift, fps=24.0, roi_mode="manual", view_angle="front",
        manual_chest_x=280.0 / w, manual_chest_y=240.0 / h, manual_px_per_mm=0.80,
    )
    monkeypatch.setattr(cv2, "DISOpticalFlow_create", orig_dis_create)
    # Must still register true occlusion near x=280 (not shifted +150px off-chest!)
    assert float(np.max(tr_dr.shots[0].occ_coverage[10:17])) > 0.02


def test_r1_stepped_cache_invalidation_partial_fade_departing_occ_and_post_interp_noise():
    """P1: active-frame cache invalidation, w_track partial fade scaling, departing occ=0 diff, 400mL bra post-interp noise, and translation-only 29.97fps."""
    n, h, w = 48, 384, 480
    bg = _make_textured_bg(h, w, seed=83)
    frames = np.empty((n, h, w, 3), dtype=np.uint8)
    last_phase = 0.0
    for t in range(n):
        fr = bg.copy()
        if t % 2 == 0:
            last_phase = 2.0 * math.pi * 2.0 * t / 24.0
        _draw_anime_cel_character(fr, 240.0, 210.0, pose_phase=last_phase)
        frames[t] = fr

    # 1) Cache invalidation on gated/zero-motion active frame + partial fade scaling (w_track=0.20 / 0.01)!
    tr = tracker.analyze_video_track(
        frames, fps=24.0, roi_mode="manual", view_angle="front",
        manual_chest_x=240.0 / w, manual_chest_y=210.0 / h, manual_px_per_mm=0.80,
    )
    s = tr.shots[0]
    assert s.cadence_mode == "stepped_foreground"
    # Build synthetic stepped mask at active peak: f=8 active (normal), f=9 hold (w=0.20), f=10 active (hard_zero), f=11 hold (must NOT replay f=8!)
    s.fg_hold_mask = np.zeros(n, dtype=bool)
    s.fg_hold_mask[9] = True
    s.fg_hold_mask[11] = True
    s.drive_y_m = 0.028 * np.sin(2.0 * math.pi * 2.0 * np.arange(n) / 24.0)
    s.drive_x_m = np.zeros(n)
    s.w_track = np.ones(n, dtype=np.float32)
    s.w_track[9] = 0.20
    s.w_track[10] = 0.0
    s.w_track[11] = 0.0
    s.occ_coverage = np.zeros(n, dtype=np.float32)
    tr.occ_patches = None
    tr.occlusion_mask = np.zeros((n, h, w), dtype=np.uint8)

    wr = warp.warp_video_self_refine(
        frames, fps=24.0, volume_ml=743.54, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr, roi_mode="manual", warp_mode="additive", compact_output=True, render_debug=True,
    )
    assert wr.applied is True
    sdy = wr.telemetry["signed_dy_series_px"]
    # f=9 is a hold with w_track=0.20 (7-frame Hanning smooth right before hard-zero f=10 yields ~0.71x of f=8)
    assert abs(sdy[8]) > 1.0, f"Expected active motion at f=8, got sdy[8]={sdy[8]}"
    assert abs(sdy[9]) < 0.78 * abs(sdy[8]), f"Expected partial fade scaling at f=9, got sdy[8]={sdy[8]}, sdy[9]={sdy[9]}"
    # f=10 active is hard-zero, so f=11 hold MUST NOT replay f=8/f=9!
    assert abs(sdy[10]) == 0.0 and abs(sdy[11]) == 0.0
    assert np.array_equal(wr.images_rgb[11], frames[11])

    # 2) Departing internal occlusion on hold frame leaves 0 stale diff vs unobstructed control!
    tr_clean = tracker.analyze_video_track(
        frames, fps=24.0, roi_mode="manual", view_angle="front",
        manual_chest_x=240.0 / w, manual_chest_y=210.0 / h, manual_px_per_mm=0.80,
    )
    tr_clean.occlusion_mask = np.zeros((n, h, w), dtype=np.uint8)
    tr_clean.occ_patches = None
    tr_clean.shots[0].fg_hold_mask = np.zeros(n, dtype=bool)
    tr_clean.shots[0].fg_hold_mask[11] = True
    tr_clean.shots[0].drive_y_m = 0.025 * np.sin(2.0 * math.pi * 2.0 * np.arange(n) / 24.0)
    tr_clean.shots[0].occ_coverage = np.zeros(n, dtype=np.float32)
    tr_clean.shots[0].occ_coverage[10] = 0.25  # match w_occ curve so we isolate departed spatial mask pixels strictly!

    tr_dep = tracker.analyze_video_track(
        frames, fps=24.0, roi_mode="manual", view_angle="front",
        manual_chest_x=240.0 / w, manual_chest_y=210.0 / h, manual_px_per_mm=0.80,
    )
    occ_dep = np.zeros((n, h, w), dtype=np.uint8)
    occ_dep[10, 175:265, 195:285] = 255  # occluder present on active f=10, DEPARTS on hold f=11!
    tr_dep.occlusion_mask = occ_dep
    tr_dep.occ_patches = None
    tr_dep.shots[0].fg_hold_mask = np.zeros(n, dtype=bool)
    tr_dep.shots[0].fg_hold_mask[11] = True
    tr_dep.shots[0].drive_y_m = tr_clean.shots[0].drive_y_m.copy()
    tr_dep.shots[0].occ_coverage = np.zeros(n, dtype=np.float32)
    tr_dep.shots[0].occ_coverage[10] = 0.25

    wr_clean = warp.warp_video_self_refine(
        frames, fps=24.0, volume_ml=743.54, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_clean, roi_mode="manual", warp_mode="additive", compact_output=True,
    )
    wr_dep = warp.warp_video_self_refine(
        frames, fps=24.0, volume_ml=743.54, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_dep, roi_mode="manual", warp_mode="additive", compact_output=True,
    )
    assert np.array_equal(wr_dep.images_rgb[11], wr_clean.images_rgb[11])

    # 3) Translation-only 2s stepped drawing @ 29.97 fps with exact pose detects stepped_foreground cleanly!
    nt = 32
    fps_t = 29.97
    tr_frames = np.empty((nt, h, w, 3), dtype=np.uint8)
    tr_poses = []
    cur_cy = 210.0
    for t in range(nt):
        fr = bg.copy()
        if t % 2 == 0:
            cur_cy = 210.0 + 18.0 * math.sin(2.0 * math.pi * 2.0 * t / fps_t)
        _draw_anime_cel_character(fr, 240.0, cur_cy, pose_phase=0.0)
        tr_frames[t] = fr
        tr_poses.append(_make_pose_frame(240.0, cur_cy, w, h))
    tr_tr = tracker.analyze_video_track(tr_frames, fps=fps_t, pose_keypoints=tr_poses, camera_stabilize=True)
    assert tr_tr.shots[0].cadence_mode == "stepped_foreground"
    assert int(tr_tr.shots[0].fg_hold_mask.sum()) >= 12
    # Post-interp tracker_noise_px stays small so 400 mL bra applies cleanly!
    wr_bra = warp.warp_video_self_refine(
        tr_frames, fps=fps_t, volume_ml=400.0, condition="bra",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_tr, warp_mode="additive", compact_output=True,
    )
    assert wr_bra.applied is True, f"Expected 400mL bra to apply on 2s stepped clip, got {wr_bra.reason}"


def test_r1_corroborated_camera_jump_and_periodic_sway_preserved_under_pan():
    """P1/P2: coherent global 16-20px camera jump is NOT clamped, and 2Hz 6px horizontal sway survives 6-7px/f pan (>=75%)."""
    n, h, w = 48, 288, 448
    bg_big = _make_textured_bg(h, w, extra_w=n * 8 + 120, seed=97)

    # 1) Static scene with coherent +18 px global camera translation at frame 15 -> residual < 0.5 px!
    frames_jmp = np.empty((n, h, w, 3), dtype=np.uint8)
    poses_jmp = []
    for t in range(n):
        pan = 0 if t < 15 else 18
        fr = bg_big[:, 40 + pan : 40 + pan + w].copy()
        cx = 224.0 - pan
        _draw_textured_torso(fr, cx, 150.0, tw=130, th=180, seed=5)
        frames_jmp[t] = fr
        poses_jmp.append(_make_pose_frame(cx, 150.0, w, h, side=True))
    tr_jmp = tracker.analyze_video_track(frames_jmp, fps=24.0, pose_keypoints=poses_jmp, camera_stabilize=True)
    sj = tr_jmp.shots[0]
    assert sj.camera_comp_method == "ransac_similarity"
    res_x_px = sj.drive_x_m * 1000.0 * sj.px_per_mm
    assert float(np.max(np.abs(res_x_px))) < 0.5 or float(np.ptp(res_x_px)) < 1.5
    wr_jmp = warp.warp_video_self_refine(
        frames_jmp, fps=24.0, volume_ml=400.0, condition="bra",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_jmp, warp_mode="residual", compact_output=True,
    )
    assert wr_jmp.applied is False

    # 2) Genuine 2 Hz 6 px p2p horizontal sway riding on top of a constant 6 px/frame tracking pan retains >= 75%!
    frames_sway = np.empty((n, h, w, 3), dtype=np.uint8)
    poses_sway = []
    for t in range(n):
        pan = 6 * t
        fr = bg_big[:, pan : pan + w].copy()
        cx = 224.0 + 3.0 * math.sin(2.0 * math.pi * 2.0 * t / 24.0)  # 6.0 px p2p @ 2 Hz!
        cy = 150.0
        _draw_textured_torso(fr, cx, cy, tw=130, th=180, seed=5)
        frames_sway[t] = fr
        poses_sway.append(_make_pose_frame(cx, cy, w, h, side=True))
    tr_sway = tracker.analyze_video_track(frames_sway, fps=24.0, pose_keypoints=poses_sway, camera_stabilize=True)
    dx_px = tr_sway.shots[0].drive_x_m * 1000.0 * tr_sway.shots[0].px_per_mm
    p2p_mid = float(np.ptp(dx_px[6:-6]))
    assert p2p_mid >= 4.5, f"Periodic 2Hz 6px sway over-attenuated under pan: p2p={p2p_mid:.2f}px < 4.5px"


def test_r2_equidistant_hog_gap_bridge_no_identity_collapse(monkeypatch):
    """R2 P0 (Astra+Devin): equidistant midpoint HOG (x=275) between Haar 240 & 310 is discarded so identities NEVER collapse."""
    n, h, w = 64, 544, 640
    clip = np.repeat(_make_textured_bg(h, w, seed=67)[None, ...], n, axis=0)
    monkeypatch.setattr(tracker, "_detect_anime_face_shot", lambda *a, **k: ([], 1))

    def _haar_two_gap(*a, view_hint="auto", **k):
        assert view_hint == "auto"
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(n)]
        for fi in (0, 63):
            for fx_c in (240.0, 310.0):
                fw = fh = 52.0
                fx, fy = fx_c - 0.5 * fw, 120.0
                ppm = fh / 185.0
                obs[fi].append(
                    tracker._PersonObs(
                        frame_idx=fi,
                        bbox=(fx - 0.8 * fw, fy - 0.2 * fh, fx + 1.8 * fw, fy + 3.2 * fh),
                        torso_xy=(fx_c, fy + 2.42 * fh),
                        anchor_type="thorax_midline",
                        px_per_mm=ppm,
                        yaw_rad=0.0,
                        confidence=0.80,
                        method="opencv_haar",
                        face_box=(fx, fy, fw, fh),
                        native_view="front",
                        native_px_per_mm=ppm,
                    )
                )
        return obs, 63

    def _hog_midpoint_275(*a, view_hint="auto", **k):
        assert view_hint == "auto"
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(n)]
        for fi in (16, 32, 48):
            obs[fi].append(
                tracker._PersonObs(
                    frame_idx=fi,
                    bbox=(235.0, 60.0, 315.0, 440.0),
                    torso_xy=(275.0, 245.8),
                    anchor_type="thorax_midline",
                    px_per_mm=0.20,
                    yaw_rad=0.0,
                    confidence=0.80,
                    method="opencv_hog",
                    native_view="front",
                    native_px_per_mm=0.20,
                )
            )
        return obs, 16

    monkeypatch.setattr(tracker, "_detect_haar_shot", _haar_two_gap)
    monkeypatch.setattr(tracker, "_detect_hog_people_shot", _hog_midpoint_275)

    for va in ("auto", "front", "side_left", "side_right"):
        shift = 0.65 * 52.0 if va == "side_left" else (-0.65 * 52.0 if va == "side_right" else 0.0)
        r0 = tracker.analyze_video_track(clip, fps=24.0, view_angle=va, target_track=0)
        r1 = tracker.analyze_video_track(clip, fps=24.0, view_angle=va, target_track=1)
        ra = tracker.analyze_video_track(clip, fps=24.0, view_angle=va, analyze_all_people=True)
        # Wait: HOG cross-check must keep 2 tracks (midpoint 275 covers at most 1 or is extra; check Haar tracks 0 & 1 stay distinct!)
        x0 = float(r0.shots[0].anchor_x_px[32])
        x1 = float(r1.shots[0].anchor_x_px[32])
        assert abs(x0 - (240.0 + shift)) < 6.0, f"va={va}: Track 0 claimed midpoint: {x0:.1f}"
        assert abs(x1 - (310.0 + shift)) < 6.0, f"va={va}: Track 1 claimed midpoint: {x1:.1f}"
        assert abs(x1 - x0) > 60.0
        st0_a, st1_a = ra.shots[0].sub_tracks[0], ra.shots[0].sub_tracks[1]
        assert abs(float(st0_a.anchor_x_px[32]) - (240.0 + shift)) < 6.0
        assert abs(float(st1_a.anchor_x_px[32]) - (310.0 + shift)) < 6.0


def test_r2_manual_repeating_pattern_exemption_no_bypass(monkeypatch):
    """R2 P0/P1 (Astra+Devin): repeating-pattern exemption NEVER bypasses loss on colored checker occluder or post-gap fabric."""
    monkeypatch.setattr(tracker, "_detect_haar_shot", lambda *a, **k: ([], 1))
    monkeypatch.setattr(tracker, "_detect_anime_face_shot", lambda *a, **k: ([], 1))
    n, h, w = 48, 480, 560
    bg = _make_textured_bg(h, w, seed=73)

    # 1) Devin repro: 48f checker torso with 3 unique f=0 markers replaced at f=10 by differently-colored checker moving +1 px/f
    def _draw_checker(canvas, cx, cy, col_a, col_b, with_markers=False):
        x0, y0, tw, th = int(round(cx - 80)), int(round(cy - 110)), 160, 220
        tile = 20
        for yy in range(0, th, tile):
            for xx in range(0, tw, tile):
                col = col_a if ((yy // tile) + (xx // tile)) % 2 == 0 else col_b
                cv2.rectangle(canvas, (x0 + xx, y0 + yy), (x0 + min(tw, xx + tile), y0 + min(th, yy + tile)), col, -1)
        if with_markers:
            cv2.circle(canvas, (x0 + 36, y0 + 48), 11, (250, 240, 40), -1)
            cv2.rectangle(canvas, (x0 + 110, y0 + 40), (x0 + 132, y0 + 62), (40, 220, 250), -1)
            cv2.circle(canvas, (x0 + 80, y0 + 110), 12, (255, 255, 255), -1)

    frames_devin = np.empty((n, h, w, 3), dtype=np.uint8)
    for t in range(n):
        fr = bg.copy()
        if t < 10:
            _draw_checker(fr, 280.0, 240.0, (220, 140, 160), (150, 70, 95), with_markers=True)
        else:
            # Differently colored checker occluder moving right at 1 px/frame!
            _draw_checker(fr, 280.0 + float(t - 10), 240.0, (40, 110, 200), (20, 50, 115), with_markers=False)
        frames_devin[t] = fr

    orig_reg = tracker._register_manual_ref_patches
    tr_d = tracker.analyze_video_track(
        frames_devin, fps=24.0, roi_mode="manual", view_angle="front",
        manual_chest_x=280.0 / w, manual_chest_y=240.0 / h, manual_px_per_mm=0.80,
    )
    sd = tr_d.shots[0]
    assert sd.manual_tracking_lost_frames > 0
    assert float(sd.w_track[-1]) == 0.0

    # Force mock med_ncc=1.0, inliers=0 on f>=10 to prove even 1.0 gray NCC with different RGB colors latches loss!
    calls_d = {"n": 0}

    def _reg_devin_mock(fg, bank, px, py, ppm, **kw):
        calls_d["n"] += 1
        if calls_d["n"] >= 2:
            return (False, 0.0, 0.0, 1.0, 1.0, 0, 0.0, kw.get("cur_scale", 1.0))
        return orig_reg(fg, bank, px, py, ppm, **kw)

    monkeypatch.setattr(tracker, "_register_manual_ref_patches", _reg_devin_mock)
    tr_dm = tracker.analyze_video_track(
        frames_devin, fps=24.0, roi_mode="manual", view_angle="front",
        manual_chest_x=280.0 / w, manual_chest_y=240.0 / h, manual_px_per_mm=0.80,
    )
    assert tr_dm.shots[0].manual_tracking_lost_frames > 0
    assert float(tr_dm.shots[0].w_track[-1]) == 0.0
    wr_dm = warp.warp_video_self_refine(
        frames_devin, fps=24.0, volume_ml=600.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_dm, roi_mode="manual", warp_mode="additive", compact_output=True,
    )
    for zf in np.flatnonzero(tr_dm.shots[0].w_track <= 1e-6):
        assert np.array_equal(wr_dm.images_rgb[int(zf)], frames_devin[int(zf)])

    # 2) Astra repro: 6-frame disappearance followed by moving/oscillating repeating fabric (med_ncc=0.937 rejected)
    frames_astra = np.empty((n, h, w, 3), dtype=np.uint8)
    for t in range(n):
        fr = bg.copy()
        if t < 6:
            _draw_checker(fr, 280.0, 240.0, (210, 130, 150), (140, 60, 85), with_markers=False)
        elif t < 12:
            cv2.rectangle(fr, (160, 90), (400, 390), (35, 65, 45), -1)  # 6-frame disappearance!
        else:
            ox = 280.0 + 18.0 * math.sin(2.0 * math.pi * (t - 12) / 12.0)
            _draw_checker(fr, ox, 240.0, (210, 130, 150), (140, 60, 85), with_markers=False)
        frames_astra[t] = fr

    call_t = {"idx": 0}

    def _reg_astra_mock(fg, bank, px, py, ppm, **kw):
        call_t["idx"] += 1
        if call_t["idx"] == 1:
            return (False, 0.0, 0.0, 0.20, 0.15, 0, 0.0, kw.get("cur_scale", 1.0))
        return (False, 0.0, 0.0, 0.95, 0.937, 0, 0.01, kw.get("cur_scale", 1.0))

    monkeypatch.setattr(tracker, "_register_manual_ref_patches", _reg_astra_mock)
    tr_a = tracker.analyze_video_track(
        frames_astra, fps=24.0, roi_mode="manual", view_angle="front",
        manual_chest_x=280.0 / w, manual_chest_y=240.0 / h, manual_px_per_mm=0.80,
    )
    assert tr_a.shots[0].manual_tracking_lost_frames > 0
    assert float(tr_a.shots[0].w_track[-1]) == 0.0
    monkeypatch.setattr(tracker, "_register_manual_ref_patches", orig_reg)


def test_r2_stepped_zero_active_drawing_keeps_held_frames_zero():
    """R2 P1 (Astra+Devin): zero-motion active drawings stay zero across ALL following held frames (never fall through!)."""
    from natupy_comfy.physics import MOVING_CONTROL_POINTS, simulate_from_activity

    n, h, w = 24, 384, 480
    bg = _make_textured_bg(h, w, seed=89)
    frames = np.empty((n, h, w, 3), dtype=np.uint8)
    last_phase = 0.0
    for t in range(n):
        fr = bg.copy()
        if t % 3 == 0:
            last_phase = 2.0 * math.pi * 2.0 * t / 24.0
        _draw_anime_cel_character(fr, 240.0, 210.0, pose_phase=last_phase)
        frames[t] = fr

    tr = tracker.analyze_video_track(
        frames, fps=24.0, roi_mode="manual", view_angle="front",
        manual_chest_x=240.0 / w, manual_chest_y=210.0 / h, manual_px_per_mm=0.80,
    )
    s = tr.shots[0]
    assert s.cadence_mode == "stepped_foreground"
    # Force clean 3s hold mask: active at 0,3,6,9,12,15,18,21; hold on all others
    s.fg_hold_mask = np.array([(t % 3 != 0) for t in range(n)], dtype=bool)
    s.occ_coverage = np.zeros(n, dtype=np.float32)
    tr.occlusion_mask = np.zeros((n, h, w), dtype=np.uint8)
    tr.occ_patches = None

    sim = simulate_from_activity(
        volume_ml=743.54, condition="none", activity="jump_rope", frames=n, fps=24.0, confirm_adult_character=True
    )
    # Zero displacement on ALL 8 active drawings, huge +16mm displacement on ALL 16 held frames!
    z_disp = {k: (0.0, 0.0, 0.0) for k in MOVING_CONTROL_POINTS}
    nz_disp = {k: (0.0, 0.016, 0.0) for k in MOVING_CONTROL_POINTS}
    sim.displacements_L = [dict(z_disp) if (t % 3 == 0) else dict(nz_disp) for t in range(n)]
    sim.displacements_R = [dict(z_disp) if (t % 3 == 0) else dict(nz_disp) for t in range(n)]

    res = warp.warp_video_self_refine(
        frames, fps=24.0, volume_ml=743.54, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr, motion_override=sim, roi_mode="manual", warp_mode="additive", compact_output=True,
    )
    assert res.applied is False or int(np.max(np.abs(res.images_rgb.astype(np.int16) - frames.astype(np.int16)))) == 0
    assert np.array_equal(res.images_rgb, frames)


def test_r2_stepped_actual_strength_and_occ_parity():
    """R2 P1 (Neon+Devin): active drawings solve at actual wf_cur & occ (exact Stage-2 profile_tear, strength & occ parity)."""
    from natupy_comfy.physics import MOVING_CONTROL_POINTS, simulate_from_activity

    n, h, w = 24, 384, 480
    # Split high-contrast side silhouette background so profile_tear triggers cleanly at >14 px forward N3 shift
    bg = np.full((h, w, 3), (20, 40, 210), dtype=np.uint8)
    frames = np.empty((n, h, w, 3), dtype=np.uint8)
    for t in range(n):
        fr = bg.copy()
        cv2.rectangle(fr, (140, 80), (260, 320), (235, 195, 175), -1)
        frames[t] = fr

    def _make_pair(disp_px: float, ppm: float = 0.80):
        dx_m = (disp_px / ppm) * 0.001
        d_map = {k: (0.0, 0.0, dx_m) for k in MOVING_CONTROL_POINTS}
        sim = simulate_from_activity(
            volume_ml=743.54, condition="none", activity="jump_rope", frames=n, fps=24.0, confirm_adult_character=True
        )
        sim.displacements_L = [dict(d_map) for _ in range(n)]
        sim.displacements_R = [dict(d_map) for _ in range(n)]

        tr_c = tracker.analyze_video_track(
            frames, fps=24.0, roi_mode="manual", view_angle="side_right",
            manual_chest_x=260.0 / w, manual_chest_y=190.0 / h, manual_px_per_mm=ppm,
        )
        tr_s = tracker.analyze_video_track(
            frames, fps=24.0, roi_mode="manual", view_angle="side_right",
            manual_chest_x=260.0 / w, manual_chest_y=190.0 / h, manual_px_per_mm=ppm,
        )
        tr_c.shots[0].cadence_mode = "continuous"
        tr_c.shots[0].fg_hold_mask = np.zeros(n, dtype=bool)
        tr_s.shots[0].cadence_mode = "stepped_foreground"
        tr_s.shots[0].fg_hold_mask = np.array([(t % 2 == 1) for t in range(n)], dtype=bool)
        return tr_c, tr_s, sim

    # 1) 16 px * 0.10 = 1.6 px (< 14 px) -> profile_tear=False, needs_stage2=False (matching continuous!)
    tr_c1, tr_s1, sim1 = _make_pair(16.0)
    wc1 = warp.warp_video_self_refine(
        frames, fps=24.0, volume_ml=743.54, condition="none", warp_strength=0.10,
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_c1, motion_override=sim1, roi_mode="manual", warp_mode="additive", compact_output=True,
    )
    ws1 = warp.warp_video_self_refine(
        frames, fps=24.0, volume_ml=743.54, condition="none", warp_strength=0.10,
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_s1, motion_override=sim1, roi_mode="manual", warp_mode="additive", compact_output=True,
    )
    assert wc1.telemetry.get("profile_tear", False) is False
    assert ws1.telemetry.get("profile_tear", False) is False
    assert ws1.needs_stage2 is False

    # 2) 12 px * 1.50 = 18.0 px (> 14 px) -> profile_tear=True, needs_stage2=True (matching continuous!)
    tr_c2, tr_s2, sim2 = _make_pair(12.0)
    wc2 = warp.warp_video_self_refine(
        frames, fps=24.0, volume_ml=743.54, condition="none", warp_strength=1.50,
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_c2, motion_override=sim2, roi_mode="manual", warp_mode="additive", compact_output=True,
    )
    ws2 = warp.warp_video_self_refine(
        frames, fps=24.0, volume_ml=743.54, condition="none", warp_strength=1.50,
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_s2, motion_override=sim2, roi_mode="manual", warp_mode="additive", compact_output=True,
    )
    assert wc2.telemetry["profile_tear"] is True and wc2.needs_stage2 is True
    assert ws2.telemetry["profile_tear"] is True and ws2.needs_stage2 is True

    # 3) Amplitude & det_j_clamped parity at warp_strength=0.25 (zero double-damping!)
    tr_c3, tr_s3, sim3 = _make_pair(32.0)
    wc3 = warp.warp_video_self_refine(
        frames, fps=24.0, volume_ml=743.54, condition="none", warp_strength=0.25,
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_c3, motion_override=sim3, roi_mode="manual", warp_mode="additive", compact_output=True,
    )
    ws3 = warp.warp_video_self_refine(
        frames, fps=24.0, volume_ml=743.54, condition="none", warp_strength=0.25,
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_s3, motion_override=sim3, roi_mode="manual", warp_mode="additive", compact_output=True,
    )
    assert wc3.telemetry["det_j_clamped"] is False
    assert ws3.telemetry["det_j_clamped"] is False
    assert ws3.needs_stage2 is False
    assert abs(ws3.telemetry["effective_disp_px"] - wc3.telemetry["effective_disp_px"]) < 0.05

    # 4) Occluded stepped parity: active drawing passes actual occ into coarse smoothing so min_det_j matches continuous!
    occ_m = np.zeros((n, h, w), dtype=np.uint8)
    occ_m[:, 140:230, 210:290] = 255
    tr_c4, tr_s4, sim4 = _make_pair(28.0)
    tr_c4.occlusion_mask = occ_m
    tr_s4.occlusion_mask = occ_m
    tr_c4.occ_patches = None
    tr_s4.occ_patches = None
    wc4 = warp.warp_video_self_refine(
        frames, fps=24.0, volume_ml=743.54, condition="none", warp_strength=1.0,
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_c4, motion_override=sim4, roi_mode="manual", warp_mode="additive", compact_output=True,
    )
    ws4 = warp.warp_video_self_refine(
        frames, fps=24.0, volume_ml=743.54, condition="none", warp_strength=1.0,
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_s4, motion_override=sim4, roi_mode="manual", warp_mode="additive", compact_output=True,
    )
    assert abs(ws4.telemetry["min_det_j"] - wc4.telemetry["min_det_j"]) < 0.01
    assert ws4.telemetry["det_j_clamped"] == wc4.telemetry["det_j_clamped"]


def test_r3_stepped_deadband_ignores_discarded_held_deltas():
    """R3 P1 (Astra+Devin): Stage A deadband & max_disp_px ignore discarded held-frame simulation deltas."""
    from natupy_comfy.physics import MOVING_CONTROL_POINTS, simulate_from_activity

    n, h, w = 24, 384, 480
    bg = _make_textured_bg(h, w, seed=97)
    frames = np.empty((n, h, w, 3), dtype=np.uint8)
    last_phase = 0.0
    for t in range(n):
        fr = bg.copy()
        if t % 3 == 0:
            last_phase = 2.0 * math.pi * 2.0 * t / 24.0
        _draw_anime_cel_character(fr, 240.0, 210.0, pose_phase=last_phase)
        frames[t] = fr

    tr = tracker.analyze_video_track(
        frames, fps=24.0, roi_mode="manual", view_angle="front",
        manual_chest_x=240.0 / w, manual_chest_y=210.0 / h, manual_px_per_mm=0.80,
    )
    s = tr.shots[0]
    assert s.cadence_mode == "stepped_foreground"
    s.fg_hold_mask = np.array([(t % 3 != 0) for t in range(n)], dtype=bool)
    s.occ_coverage = np.zeros(n, dtype=np.float32)
    tr.occlusion_mask = np.zeros((n, h, w), dtype=np.uint8)
    tr.occ_patches = None

    # 1) Zero active (0 mm) + huge discarded hold (18 mm) -> applied=False, max_disp_px=0.0, 0 changed pixels
    sim_z = simulate_from_activity(
        volume_ml=743.54, condition="none", activity="jump_rope", frames=n, fps=24.0, confirm_adult_character=True
    )
    d0 = {k: (0.0, 0.0, 0.0) for k in MOVING_CONTROL_POINTS}
    d18 = {k: (0.0, 0.018, 0.0) for k in MOVING_CONTROL_POINTS}
    sim_z.displacements_L = [dict(d0) if (t % 3 == 0) else dict(d18) for t in range(n)]
    sim_z.displacements_R = [dict(d0) if (t % 3 == 0) else dict(d18) for t in range(n)]

    res_z = warp.warp_video_self_refine(
        frames, fps=24.0, volume_ml=743.54, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr, motion_override=sim_z, roi_mode="manual", warp_mode="additive", compact_output=True,
    )
    assert res_z.applied is False
    assert float(res_z.telemetry["shots"][0]["max_disp_px"]) == 0.0
    assert np.array_equal(res_z.images_rgb, frames)

    # 2) Sub-deadband active (0.5 mm -> ~0.40 px < deadband >= 0.625 px) + above-deadband discarded hold (1.2 mm -> ~0.96 px)
    #    must skip identically to the frozen-hold control with 0 changed pixels!
    sim_sub = simulate_from_activity(
        volume_ml=743.54, condition="none", activity="jump_rope", frames=n, fps=24.0, confirm_adult_character=True
    )
    d_sub = {k: (0.0, 0.0005, 0.0) for k in MOVING_CONTROL_POINTS}
    d_hold = {k: (0.0, 0.0012, 0.0) for k in MOVING_CONTROL_POINTS}
    sim_sub.displacements_L = [dict(d_sub) if (t % 3 == 0) else dict(d_hold) for t in range(n)]
    sim_sub.displacements_R = [dict(d_sub) if (t % 3 == 0) else dict(d_hold) for t in range(n)]

    sim_frozen = simulate_from_activity(
        volume_ml=743.54, condition="none", activity="jump_rope", frames=n, fps=24.0, confirm_adult_character=True
    )
    sim_frozen.displacements_L = [dict(d_sub) for _ in range(n)]
    sim_frozen.displacements_R = [dict(d_sub) for _ in range(n)]

    res_sub = warp.warp_video_self_refine(
        frames, fps=24.0, volume_ml=743.54, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr, motion_override=sim_sub, roi_mode="manual", warp_mode="additive", compact_output=True,
    )
    res_frz = warp.warp_video_self_refine(
        frames, fps=24.0, volume_ml=743.54, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr, motion_override=sim_frozen, roi_mode="manual", warp_mode="additive", compact_output=True,
    )
    assert res_sub.applied is False
    assert res_frz.applied is False
    assert "SKIPPED_STATIC_DEADBAND" in res_sub.telemetry["reason"]
    assert float(res_sub.telemetry["shots"][0]["max_disp_px"]) == float(res_frz.telemetry["shots"][0]["max_disp_px"])
    assert np.array_equal(res_sub.images_rgb, frames)
