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

    # Held foreground frames reuse exact local deformation deltas when unoccluded (allow <=0.35px for GrabCut panning-edge jitter)
    sdy = res.telemetry["signed_dy_series_px"]
    hold_idxs = [int(i) for i in np.flatnonzero(s.fg_hold_mask)]
    assert len(hold_idxs) > 0
    unocc_holds = [hi for hi in hold_idxs if float(s.occ_coverage[hi]) < 0.01 and float(s.occ_coverage[hi - 1]) < 0.01]
    assert len(unocc_holds) > 0
    same_dy_holds = sum(1 for hi in unocc_holds if abs(sdy[hi] - sdy[hi - 1]) <= 0.35)
    assert same_dy_holds == len(unocc_holds), f"Expected exact held dY reuse on unoccluded holds, got {same_dy_holds}/{len(unocc_holds)}"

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
