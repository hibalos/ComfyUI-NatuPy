"""Comprehensive v0.2 consensus & adversarial P0/P1 regression tests."""

from __future__ import annotations

import http.server
import json
import math
import os
import pathlib
import socket
import threading
import time

import cv2
import numpy as np
import pytest

from natupy_comfy.advisor import (
    AdvisorResult,
    apply_monotonic_advice,
    is_loopback_url,
    neutral_advice,
    query_semantic_advisor,
)
from natupy_comfy.composite import composite_stage2_frames
from natupy_comfy.physics import _import_natupy, simulate_dual_from_thorax_drives, simulate_from_activity
from natupy_comfy.tracker import analyze_video_track, detect_shot_cuts
from natupy_comfy.warp import (
    compute_pixel_det_j_min,
    group_latent_mask_temporal,
    warp_still_image_canvas,
    warp_video_self_refine,
)
from nodes import NODE_CLASS_MAPPINGS


def _pose_dict_18(
    w: int,
    h: int,
    people_pts: list[dict[int, tuple[float, float, float]]],
) -> dict:
    people = []
    for pts in people_pts:
        kp = [0.0] * (18 * 3)
        for idx, (x, y, c) in pts.items():
            kp[3 * idx : 3 * idx + 3] = [float(x), float(y), float(c)]
        people.append({"pose_keypoints_2d": kp})
    return {"canvas_width": w, "canvas_height": h, "people": people}


def _draw_side_avatar(
    canvas: np.ndarray,
    cx: float,
    cy_neck: float,
    *,
    facing: str = "right",
    bust_color: tuple[int, int, int] = (235, 235, 240),
    draw_stripes: bool = True,
) -> None:
    s = 1 if facing == "right" else -1
    ix, iy = int(round(cx)), int(round(cy_neck))
    cv2.circle(canvas, (ix + s * 6, iy - 42), 30, (218, 178, 152), -1)
    cv2.circle(canvas, (ix - s * 10, iy - 48), 24, (35, 28, 25), -1)
    cv2.rectangle(canvas, (ix - 38, iy), (ix + 38, iy + 185), (38, 48, 98), -1)
    cv2.line(canvas, (ix - 34, iy + 18), (ix + 34, iy + 18), (220, 225, 235), 3)
    cv2.circle(canvas, (ix, iy + 32), 7, (210, 190, 90), -1)
    bx = ix + s * 38
    by = iy + 62
    cv2.ellipse(canvas, (bx, by), (26, 34), 0, 0, 360, bust_color, -1)
    if draw_stripes:
        for dy_l in (-16, -5, 6, 16):
            cv2.line(canvas, (bx - 20, by + dy_l), (bx + 20, by + dy_l), (45, 70, 145), 2)
        cv2.circle(canvas, (bx, by), 5, (215, 40, 60), -1)


def _draw_front_avatar(canvas: np.ndarray, cx: float, cy_neck: float) -> None:
    ix, iy = int(round(cx)), int(round(cy_neck))
    cv2.circle(canvas, (ix, iy - 42), 30, (218, 178, 152), -1)
    cv2.rectangle(canvas, (ix - 66, iy), (ix + 66, iy + 185), (42, 54, 102), -1)
    cv2.line(canvas, (ix - 58, iy + 18), (ix + 58, iy + 18), (225, 225, 235), 3)
    for sx in (-38, 38):
        cv2.ellipse(canvas, (ix + sx, iy + 66), (26, 30), 0, 0, 360, (238, 238, 245), -1)
        cv2.circle(canvas, (ix + sx, iy + 66), 6, (210, 60, 80), -1)
        cv2.line(canvas, (ix + sx - 18, iy + 56), (ix + sx + 18, iy + 56), (45, 70, 150), 2)
        cv2.line(canvas, (ix + sx - 18, iy + 76), (ix + sx + 18, iy + 76), (45, 70, 150), 2)


# ---------------------------------------------------------------------------
# Gate 2: Static subject with 2 px synthetic jitter -> bit-identical passthrough
# ---------------------------------------------------------------------------
def test_gate2_static_subject_with_2px_jitter_passes_through_bit_identically():
    rng = np.random.default_rng(42)
    b, h, w = 32, 320, 384
    frames = np.zeros((b, h, w, 3), dtype=np.float32)
    poses = []
    for f in range(b):
        canvas = np.full((h, w, 3), (185, 175, 160), dtype=np.uint8)
        jx = float(rng.uniform(-2.0, 2.0))
        jy = float(rng.uniform(-2.0, 2.0))
        _draw_side_avatar(canvas, 170.0 + jx, 125.0 + jy, facing="right")
        frames[f] = canvas.astype(np.float32) / 255.0
        poses.append(
            _pose_dict_18(
                w,
                h,
                [{0: (195 + jx, 83 + jy, 0.9), 1: (170 + jx, 125 + jy, 0.9), 2: (166 + jx, 130 + jy, 0.85), 5: (174 + jx, 130 + jy, 0.85), 8: (168 + jx, 290 + jy, 0.85), 11: (172 + jx, 290 + jy, 0.85)}],
            )
        )

    res = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=400.0,
        condition="bra",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints=poses,
    )
    assert res.applied is False
    assert res.needs_stage2 is False
    assert np.array_equal(res.images_rgb, frames)


# ---------------------------------------------------------------------------
# Gate 3: Travelling subject (78 px horizontal translation) -> ROI error < 3 px
# ---------------------------------------------------------------------------
def test_gate3_travelling_subject_78px_placement_error_below_3px():
    b, h, w = 25, 320, 448
    travel_xs = np.linspace(140.0, 218.0, b)
    frames = np.zeros((b, h, w, 3), dtype=np.float32)
    for f in range(b):
        canvas = np.full((h, w, 3), (180, 172, 160), dtype=np.uint8)
        _draw_side_avatar(canvas, float(travel_xs[f]), 125.0, facing="right")
        frames[f] = canvas.astype(np.float32) / 255.0

    pose_f0 = _pose_dict_18(
        w,
        h,
        [{0: (165.0, 83.0, 0.9), 1: (140.0, 125.0, 0.9), 2: (136.0, 130.0, 0.85), 5: (144.0, 130.0, 0.85), 8: (138.0, 290.0, 0.85), 11: (142.0, 290.0, 0.85)}],
    )
    tr = analyze_video_track(frames, fps=24.0, pose_keypoints=pose_f0)
    assert tr.has_eligible_subject is True
    err_px = np.abs(tr.shots[0].anchor_x_px - travel_xs)
    assert float(np.max(err_px)) < 3.0


# ---------------------------------------------------------------------------
# Gate 4: Side-view pure fore-aft surge -> rendered dZ correlates > +0.90 with direct NatuPy
# ---------------------------------------------------------------------------
def test_gate4_side_view_fore_aft_surge_rendered_dz_correlates_above_090():
    natupy = _import_natupy()
    b, h, w = 48, 320, 448
    fps = 24.0
    t = np.arange(b) / fps
    surge_px = 14.0 * np.sin(2.0 * math.pi * 1.6 * t)

    frames = np.zeros((b, h, w, 3), dtype=np.float32)
    poses = []
    for f in range(b):
        canvas = np.full((h, w, 3), (185, 178, 165), dtype=np.uint8)
        cx = 190.0 + float(surge_px[f])
        _draw_side_avatar(canvas, cx, 125.0, facing="right")
        frames[f] = canvas.astype(np.float32) / 255.0
        poses.append(
            _pose_dict_18(
                w,
                h,
                [{0: (cx + 25.0, 83.0, 0.9), 1: (cx, 125.0, 0.9), 2: (cx - 4.0, 130.0, 0.85), 5: (cx + 4.0, 130.0, 0.85), 8: (cx - 2.0, 290.0, 0.85), 11: (cx + 2.0, 290.0, 0.85)}],
            )
        )

    res = warp_video_self_refine(
        frames,
        fps=fps,
        volume_ml=400.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints=poses,
        warp_mode="additive",
        camera_stabilize=False,
        chest_tilt_deg=0.0,
    )
    assert res.applied is True
    assert res.telemetry["shots"][0]["active_sides_f0"] == ["R"]

    rendered_dz_px = np.zeros(b, dtype=np.float64)
    xs_grid = np.arange(w, dtype=np.float64)[None, :]
    for f in range(b):
        in_r = frames[f, :, :, 0] - frames[f, :, :, 1]
        out_r = res.images_rgb[f, :, :, 0] - res.images_rgb[f, :, :, 1]
        w_in = np.clip(in_r - 0.30, 0.0, 1.0)
        w_out = np.clip(out_r - 0.30, 0.0, 1.0)
        xin = float(np.sum(w_in * xs_grid) / np.sum(w_in))
        xout = float(np.sum(w_out * xs_grid) / np.sum(w_out))
        rendered_dz_px[f] = xout - xin

    ppm = res.telemetry["px_per_mm"]
    sim_fps = 120
    warmup_s = 2.0
    total_s = warmup_s + (b - 1) / fps
    n_sim = int(round(total_s * sim_fps)) + 1
    t_sim = np.linspace(0.0, total_s, n_sim)
    amp_m = (14.0 / ppm) * 0.001
    z_ref = amp_m * np.sin(2.0 * math.pi * 1.6 * (t_sim - warmup_s))
    eye3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    drives = natupy.drive_from_poses([(0.0, 0.0, float(z)) for z in z_ref], [eye3] * n_sim, fps=sim_fps)
    m_ref = natupy.SwayModel(400.0, "none", adult=True, side="R")
    out_ref = [m_ref.step(1.0 / sim_fps, d)["N3"][2] for d in drives]
    ref_idx = [min(n_sim - 1, int(round((warmup_s + f / fps) * sim_fps))) for f in range(b)]
    direct_dz = np.array([out_ref[i] for i in ref_idx], dtype=np.float64)

    r = float(np.corrcoef(rendered_dz_px[8:], direct_dz[8:])[0, 1])
    assert r > 0.90, f"Rendered side-view dZ correlation must be > +0.90, got r={r:.3f}"


# ---------------------------------------------------------------------------
# Gate 5: Front-view lateral sway -> L & R breasts sway parallel (r > 0.95)
# ---------------------------------------------------------------------------
def test_gate5_front_view_lateral_sway_rendered_L_and_R_parallel():
    b, h, w = 48, 320, 448
    fps = 24.0
    t = np.arange(b) / fps
    lat_px = 14.0 * np.sin(2.0 * math.pi * 1.8 * t)

    frames = np.zeros((b, h, w, 3), dtype=np.float32)
    poses = []
    for f in range(b):
        canvas = np.full((h, w, 3), (185, 178, 165), dtype=np.uint8)
        cx = 224.0 + float(lat_px[f])
        _draw_front_avatar(canvas, cx, 125.0)
        frames[f] = canvas.astype(np.float32) / 255.0
        poses.append(
            _pose_dict_18(
                w,
                h,
                [{0: (cx, 83.0, 0.9), 1: (cx, 125.0, 0.9), 2: (cx - 62.0, 130.0, 0.9), 5: (cx + 62.0, 130.0, 0.9), 8: (cx - 42.0, 290.0, 0.85), 11: (cx + 42.0, 290.0, 0.85)}],
            )
        )

    res = warp_video_self_refine(
        frames,
        fps=fps,
        volume_ml=400.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints=poses,
        warp_mode="additive",
        camera_stabilize=False,
    )
    assert res.applied is True
    assert res.telemetry["shots"][0]["active_sides_f0"] == ["L", "R"]

    dx_L_rendered = np.zeros(b, dtype=np.float64)
    dx_R_rendered = np.zeros(b, dtype=np.float64)
    for f in range(b):
        cx = int(round(224.0 + float(lat_px[f])))
        in_r = frames[f, :, :, 0] - frames[f, :, :, 2]
        out_r = res.images_rgb[f, :, :, 0] - res.images_rgb[f, :, :, 2]
        xr_in = float(np.mean(np.nonzero(in_r[:, :cx] > 0.35)[1]))
        xr_out = float(np.mean(np.nonzero(out_r[:, :cx] > 0.35)[1]))
        xl_in = float(np.mean(np.nonzero(in_r[:, cx:] > 0.35)[1])) + cx
        xl_out = float(np.mean(np.nonzero(out_r[:, cx:] > 0.35)[1])) + cx
        dx_R_rendered[f] = xr_out - xr_in
        dx_L_rendered[f] = xl_out - xl_in

    r_lr = float(np.corrcoef(dx_L_rendered[8:], dx_R_rendered[8:])[0, 1])
    assert r_lr > 0.95


# ---------------------------------------------------------------------------
# Gate 6: Scene cut -> zero displacement bleed across cut, fresh SwayModel per shot
# ---------------------------------------------------------------------------
def test_gate6_scene_cut_isolates_shots_with_zero_cross_cut_bleed():
    h, w = 256, 320
    n1, n2 = 16, 16
    b = n1 + n2
    frames = np.zeros((b, h, w, 3), dtype=np.float32)
    poses = []

    for f in range(n1):
        canvas = np.full((h, w, 3), (230, 195, 130), dtype=np.uint8)
        dy = int(round(12.0 * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))))
        _draw_side_avatar(canvas, 140.0, 95.0 + dy, facing="right")
        frames[f] = canvas.astype(np.float32) / 255.0
        poses.append(
            _pose_dict_18(
                w,
                h,
                [{0: (162, 55 + dy, 0.9), 1: (140, 95 + dy, 0.9), 2: (136, 100 + dy, 0.8), 5: (144, 100 + dy, 0.8), 8: (138, 240 + dy, 0.8), 11: (142, 240 + dy, 0.8)}],
            )
        )

    for f in range(n2):
        canvas = np.full((h, w, 3), (25, 40, 110), dtype=np.uint8)
        _draw_side_avatar(canvas, 170.0, 95.0, facing="left")
        frames[n1 + f] = canvas.astype(np.float32) / 255.0
        poses.append(
            _pose_dict_18(
                w,
                h,
                [{0: (148, 55, 0.9), 1: (170, 95, 0.9), 2: (166, 100, 0.8), 5: (174, 100, 0.8), 8: (168, 240, 0.8), 11: (172, 240, 0.8)}],
            )
        )

    cuts = detect_shot_cuts(np.clip(frames * 255.0, 0, 255).astype(np.uint8))
    assert cuts == [(0, n1), (n1, b)]

    res = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=534.21,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints=poses,
        warp_mode="additive",
    )
    assert res.applied is True
    assert len(res.telemetry["shots"]) == 2
    assert res.telemetry["shots"][0]["applied"] is True
    assert res.telemetry["shots"][1]["applied"] is False
    assert np.array_equal(res.images_rgb[n1:], frames[n1:])
    assert float(res.bust_mask[n1:].max()) == 0.0


# ---------------------------------------------------------------------------
# Gate 7 + External Matte Integrity (NO black pixels, NO soft-rim darkening!)
# ---------------------------------------------------------------------------
def test_gate7_occlusion_preserves_occluder_pixels_both_paths_and_external_matte_integrity():
    b, h, w = 24, 320, 384
    frames = np.zeros((b, h, w, 3), dtype=np.float32)
    ext_occ = np.zeros((b, h, w), dtype=np.float32)
    poses_capsule = []
    poses_clean = []

    for f in range(b):
        canvas = np.full((h, w, 3), (185, 175, 160), dtype=np.uint8)
        dy = int(round(12.0 * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))))
        _draw_side_avatar(canvas, 170.0, 125.0 + dy, facing="right")
        ax0 = 194 + int(round(4.0 * math.sin(f * 0.5)))
        cv2.rectangle(canvas, (ax0, 198 + dy), (ax0 + 16, 240 + dy), (30, 220, 60), -1)
        ext_occ[f, 198 + dy : 240 + dy, ax0 : ax0 + 16] = 1.0
        frames[f] = canvas.astype(np.float32) / 255.0

        base_kp = {
            0: (195, 83 + dy, 0.9),
            1: (170, 125 + dy, 0.9),
            2: (166, 130 + dy, 0.85),
            5: (174, 130 + dy, 0.85),
            8: (168, 290 + dy, 0.85),
            11: (172, 290 + dy, 0.85),
        }
        poses_clean.append(_pose_dict_18(w, h, [base_kp]))
        cap_kp = dict(base_kp)
        cap_kp[3] = (ax0 + 8, 210 + dy, 0.9)
        cap_kp[4] = (ax0 + 8, 242 + dy, 0.9)
        poses_capsule.append(_pose_dict_18(w, h, [cap_kp]))

    # Path A: External occlusion matte -> Normalized Convolution + paste original occluder back
    r_ext = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=534.21,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints=poses_clean,
        occlusion_mask=ext_occ,
        warp_mode="additive",
    )
    assert r_ext.applied is True
    occ_bool = ext_occ >= 0.99
    assert np.array_equal(r_ext.images_rgb[occ_bool], frames[occ_bool])
    assert float(r_ext.bust_mask[occ_bool].max()) < 0.01
    assert float(r_ext.latent_mask[occ_bool].mean()) > 0.70

    # Path B: Built-in forearm capsule zero-displacement (and check true pixel-level det J >= 0.20!)
    r_cap = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=400.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints=poses_capsule,
        warp_mode="additive",
        capture_pixel_fields=True,
    )
    assert r_cap.applied is True
    assert r_cap.pixel_warp_fields is not None and len(r_cap.pixel_warp_fields) > 0
    for dx_px, dy_px in r_cap.pixel_warp_fields:
        assert compute_pixel_det_j_min(dx_px, dy_px) >= 0.20
    cap_core = np.zeros_like(ext_occ, dtype=bool)
    for f in range(b):
        dy = int(round(12.0 * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))))
        ax0 = 194 + int(round(4.0 * math.sin(f * 0.5)))
        cap_core[f, 210 + dy : 238 + dy, ax0 + 2 : ax0 + 14] = True
    assert np.allclose(r_cap.images_rgb[cap_core], frames[cap_core], atol=1e-5)

    # External matte integrity: constant RGB=0.6 frame + hard & soft external mattes -> ZERO black pixels / darkening!
    const_frames = np.full((16, 256, 320, 3), 0.60, dtype=np.float32)
    sim_const = simulate_from_activity(400.0, "none", "jump_rope", frames=16, fps=24.0, confirm_adult_character=True)
    hard_matte = np.zeros((16, 256, 320), dtype=np.float32)
    hard_matte[:, 120:175, 165:185] = 1.0
    # Soft matte with feathered 0..1 gradient rim extending outside bust_mask too
    soft_matte = np.zeros((16, 256, 320), dtype=np.float32)
    for f in range(16):
        soft_matte[f] = cv2.GaussianBlur(hard_matte[f], (15, 15), 4.0)

    for matte_name, matte in (("hard", hard_matte), ("soft", soft_matte)):
        r_const = warp_video_self_refine(
            const_frames,
            fps=24.0,
            volume_ml=400.0,
            condition="none",
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            motion_override=sim_const,
            roi_mode="manual",
            view_angle="side_right",
            manual_chest_x=0.56,
            manual_chest_y=0.58,
            occlusion_mask=matte,
            warp_mode="additive",
        )
        assert r_const.applied is True
        min_val = float(np.min(r_const.images_rgb))
        max_val = float(np.max(r_const.images_rgb))
        assert min_val >= 0.59, f"External {matte_name} matte created black/dark pixel: min={min_val:.4f}"
        assert max_val <= 0.61, f"External {matte_name} matte overshot constant 0.6: max={max_val:.4f}"


# ---------------------------------------------------------------------------
# Gate 8: Multi-person fail-closed across ALL tiers (including nearby same-frame, manual+pose, Haar 2-face)
# ---------------------------------------------------------------------------
def test_gate8_multi_person_fail_closed_all_tiers(monkeypatch):
    b, h, w = 16, 320, 480
    frames = np.zeros((b, h, w, 3), dtype=np.float32)
    poses = []
    poses_nearby = []
    for f in range(b):
        canvas = np.full((h, w, 3), (185, 178, 165), dtype=np.uint8)
        dy = int(round(12.0 * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))))
        _draw_side_avatar(canvas, 130.0, 125.0 + dy, facing="right")
        _draw_side_avatar(canvas, 340.0, 125.0 + dy, facing="left")
        frames[f] = canvas.astype(np.float32) / 255.0
        p0 = {0: (155, 83 + dy, 0.9), 1: (130, 125 + dy, 0.9), 2: (126, 130 + dy, 0.8), 5: (134, 130 + dy, 0.8), 8: (128, 290 + dy, 0.8), 11: (132, 290 + dy, 0.8)}
        p1 = {0: (315, 83 + dy, 0.9), 1: (340, 125 + dy, 0.9), 2: (336, 130 + dy, 0.8), 5: (344, 130 + dy, 0.8), 8: (338, 290 + dy, 0.8), 11: (342, 290 + dy, 0.8)}
        poses.append(_pose_dict_18(w, h, [p0, p1]))
        # Two VERY nearby people in the SAME frame (only 45 px apart < 0.25*480=120 px!)
        p_near = {0: (195, 83 + dy, 0.9), 1: (175, 125 + dy, 0.9), 2: (171, 130 + dy, 0.8), 5: (179, 130 + dy, 0.8), 8: (173, 290 + dy, 0.8), 11: (177, 290 + dy, 0.8)}
        poses_nearby.append(_pose_dict_18(w, h, [p0, p_near]))

    # 1. Standard 2-person fail-closed
    r_fail = warp_video_self_refine(
        frames, fps=24.0, volume_ml=400.0, condition="none", confirm_adult_character=True, confirm_generated_or_cg=True, pose_keypoints=poses, target_track=-1
    )
    assert r_fail.applied is False
    assert "SKIPPED_MULTI_PERSON_NO_TARGET" in r_fail.reason

    # 2. Two NEARBY people in the same frame MUST NEVER merge into 1 track -> fail closed!
    r_near = warp_video_self_refine(
        frames, fps=24.0, volume_ml=400.0, condition="none", confirm_adult_character=True, confirm_generated_or_cg=True, pose_keypoints=poses_nearby, target_track=-1
    )
    assert r_near.applied is False
    assert "SKIPPED_MULTI_PERSON_NO_TARGET" in r_near.reason

    # 3. Manual ROI + 2-person pose MUST still fail closed without target_track!
    r_man = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=400.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        roi_mode="manual",
        pose_keypoints=poses,
        target_track=-1,
    )
    assert r_man.applied is False
    assert "SKIPPED_MULTI_PERSON_NO_TARGET" in r_man.reason

    # 4. Haar 2-face detection on even a SINGLE sampled frame MUST fail closed!
    class _FakeCascade:
        def __init__(self, path):
            self.is_front = "frontal" in str(path)

        def detectMultiScale(self, gray, *args, **kwargs):
            if self.is_front:
                return np.array([[120, 55, 52, 52], [310, 50, 52, 52]], dtype=np.int32)
            return np.empty((0, 4), dtype=np.int32)

    import natupy_comfy.tracker as tracker_mod

    monkeypatch.setattr(tracker_mod, "_find_haarcascade_dir", lambda: pathlib.Path("/tmp"))
    monkeypatch.setattr(cv2, "CascadeClassifier", _FakeCascade, raising=False)
    tr_haar = analyze_video_track(frames, fps=24.0, view_angle="side_right", target_track=-1)
    assert tr_haar.has_eligible_subject is False
    assert "SKIPPED_MULTI_PERSON_NO_TARGET" in tr_haar.reason

    # 5. Explicit target_track=1 selects the right-side person (facing left -> side="L")!
    r_ok = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=400.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints=poses,
        target_track=1,
        warp_mode="additive",
    )
    assert r_ok.applied is True
    assert r_ok.telemetry["shots"][0]["active_sides_f0"] == ["L"]


# ---------------------------------------------------------------------------
# Gate 9: Independent TRUE PIXEL-LEVEL 4-Corner det J >= 0.20 on final (dx_roi, dy_roi) fields!
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "volume_ml,cond,view,softness,damping,strength,with_diag_arm",
    [
        (743.54, "none", "side_right", 1.0, 1.0, 1.0, False),
        (743.54, "none", "front", 1.0, 1.0, 1.0, False),
        (984.55, "bra", "side_right", 1.8, 0.5, 1.5, False),
        (984.55, "none", "side_right", 1.8, 0.5, 1.5, False),
        (400.0, "none", "side_right", 1.0, 1.0, 1.0, True),
    ],
)
def test_gate9_true_pixel_level_det_j_verified_independently(
    volume_ml: float, cond: str, view: str, softness: float, damping: float, strength: float, with_diag_arm: bool
):
    b, h, w = 24, 320, 384
    frames = np.zeros((b, h, w, 3), dtype=np.float32)
    poses = []
    for f in range(b):
        canvas = np.full((h, w, 3), (185, 178, 165), dtype=np.uint8)
        dy = int(round(18.0 * math.sin(2.0 * math.pi * 2.2 * (f / 24.0))))
        if view == "front":
            _draw_front_avatar(canvas, 192.0, 125.0 + dy)
            kp = {0: (192, 83 + dy, 0.9), 1: (192, 125 + dy, 0.9), 2: (132, 130 + dy, 0.9), 5: (252, 130 + dy, 0.9), 8: (152, 290 + dy, 0.85), 11: (232, 290 + dy, 0.85)}
        else:
            _draw_side_avatar(canvas, 170.0, 125.0 + dy, facing="right")
            kp = {0: (195, 83 + dy, 0.9), 1: (170, 125 + dy, 0.9), 2: (166, 130 + dy, 0.85), 5: (174, 130 + dy, 0.85), 8: (168, 290 + dy, 0.85), 11: (172, 290 + dy, 0.85)}
            if with_diag_arm:
                # Partial diagonal rough forearm capsule crossing lower bust edge (~15% coverage, active warp!)
                kp[3] = (182, 224 + dy, 0.9)
                kp[4] = (232, 206 + dy, 0.9)
        frames[f] = canvas.astype(np.float32) / 255.0
        poses.append(_pose_dict_18(w, h, [kp]))

    res = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=volume_ml,
        condition=cond,
        softness=softness,
        damping=damping,
        warp_strength=strength,
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints=poses,
        warp_mode="additive",
        capture_pixel_fields=True,
    )
    assert res.applied is True
    assert res.pixel_warp_fields is not None and len(res.pixel_warp_fields) > 0
    # Independently verify ALL 4 bilinear cell corners on EVERY warped frame's FINAL pixel-resolution field!
    min_independent = 1.0
    for dx_px, dy_px in res.pixel_warp_fields:
        dx64 = dx_px.astype(np.float64)
        dy64 = dy_px.astype(np.float64)
        dx_f = np.diff(dx64, axis=1)
        dy_f = np.diff(dy64, axis=1)
        dx_y = np.diff(dx64, axis=0)
        dy_y = np.diff(dy64, axis=0)
        # Corner 1: TL (top edge x-diff, left edge y-diff)
        det_tl = (1.0 - dx_f[:-1, :]) * (1.0 - dy_y[:, :-1]) - dx_y[:, :-1] * dy_f[:-1, :]
        # Corner 2: TR (top edge x-diff, right edge y-diff)
        det_tr = (1.0 - dx_f[:-1, :]) * (1.0 - dy_y[:, 1:]) - dx_y[:, 1:] * dy_f[:-1, :]
        # Corner 3: BL (bottom edge x-diff, left edge y-diff)
        det_bl = (1.0 - dx_f[1:, :]) * (1.0 - dy_y[:, :-1]) - dx_y[:, :-1] * dy_f[1:, :]
        # Corner 4: BR (bottom edge x-diff, right edge y-diff)
        det_br = (1.0 - dx_f[1:, :]) * (1.0 - dy_y[:, 1:]) - dx_y[:, 1:] * dy_f[1:, :]
        min_independent = min(
            min_independent,
            float(np.min(det_tl)),
            float(np.min(det_tr)),
            float(np.min(det_bl)),
            float(np.min(det_br)),
        )
    assert min_independent >= 0.20, f"Pixel-level 4-corner det J violated: {min_independent:.4f}"
    assert res.telemetry["min_det_j"] >= 0.20
    if res.telemetry["det_j_clamped"]:
        assert res.needs_stage2 is True


# ---------------------------------------------------------------------------
# Gate 10: Lazy 3-state scheduler + boundary color match + shorter Stage-2 tail safety
# ---------------------------------------------------------------------------
def test_gate10_composite_stage2_3state_lazy_color_match_and_tail_safety():
    node = NODE_CLASS_MAPPINGS["NatuPyCompositeStage2"]()
    b, h, w = 6, 128, 128
    base = np.full((b, h, w, 3), [0.35, 0.45, 0.60], dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = 0.08 * np.sin(xx / 9.0) + 0.06 * np.cos(yy / 11.0)
    for t in range(b):
        base[t] = np.clip(base[t] + grad[..., None] + 0.02 * t, 0.0, 1.0)

    mask = np.zeros((b, h, w), dtype=np.float32)
    r = np.hypot((xx - 64.0) / 24.0, (yy - 64.0) / 24.0)
    mask[:, :, :] = np.clip(1.0 - (r - 0.7) / 0.3, 0.0, 1.0)

    # 3-State ComfyUI lazy protocol check!
    # State 1: needs_stage2=False -> []
    assert node.check_lazy_status(base, mask, needs_stage2=False, stage2_images=None) == []
    # State 2: needs_stage2=True + DISCONNECTED (stage2_images omitted -> sentinel!) -> [] (no NodeInputError!)
    assert node.check_lazy_status(base, mask, needs_stage2=True) == []
    out_disconn, used_disconn = node.composite(base, mask, needs_stage2=True)
    assert used_disconn is False and out_disconn is base
    # State 3: needs_stage2=True + LINKED pending (stage2_images=None) -> ["stage2_images"]!
    assert node.check_lazy_status(base, mask, needs_stage2=True, stage2_images=None) == ["stage2_images"]
    assert node.check_lazy_status(base, mask, needs_stage2=True, stage2_images=base) == []

    # Color match eliminates 3D VAE shift while keeping background bit-identical
    stage2_shifted = np.clip(base * np.array([1.08, 0.94, 1.05], dtype=np.float32) + np.array([0.07, -0.05, 0.04], dtype=np.float32), 0.0, 1.0)
    out_matched, used_s2 = node.composite(base, mask, needs_stage2=True, stage2_images=stage2_shifted, color_match=True)
    out_matched_np = out_matched.detach().cpu().numpy() if hasattr(out_matched, "detach") else np.asarray(out_matched, dtype=np.float32)
    out_unmatched = composite_stage2_frames(base, stage2_shifted, mask, color_match=False)
    assert used_s2 is True
    assert np.array_equal(out_matched_np[mask == 0.0], base[mask == 0.0])
    fg = mask > 0.9
    assert float(np.mean(np.abs(out_matched_np[fg] - base[fg]))) < float(np.mean(np.abs(out_unmatched[fg] - base[fg]))) * 0.25

    # Shorter Stage-2 tail safety: frames b_s2..b-1 MUST remain exact original base tail (NOT frozen last frame!)
    short_s2 = np.zeros((4, h, w, 3), dtype=np.float32)  # distinct dark Stage-2 for frames 0..3 only
    out_short = composite_stage2_frames(base, short_s2, mask, color_match=False)
    assert np.array_equal(out_short[4:], base[4:])
    assert not np.array_equal(out_short[:4], base[:4])

    # Large spatial mismatch raises ValueError cleanly
    with pytest.raises(ValueError, match="spatial shape"):
        composite_stage2_frames(base, np.zeros((b, 64, 64, 3), dtype=np.float32), mask)


# ---------------------------------------------------------------------------
# Gate 11: Authentic d1-2B /v1/systemone contract, veto preservation, redirect block, socket-free IS_CHANGED
# ---------------------------------------------------------------------------
def test_gate11_semantic_advisor_authentic_systemone_veto_preservation_and_redirect_block(monkeypatch):
    frames = np.full((6, 128, 128, 3), 0.5, dtype=np.float32)
    received_reqs: list[tuple[str, dict[str, str], dict]] = []
    mode_state = {"mode": "systemone_ok"}

    class _MockAdvisorHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            payload = json.loads(raw) if raw else {}
            received_reqs.append((self.path, {k.lower(): v for k, v in self.headers.items()}, payload))

            m = mode_state["mode"]
            if m == "redirect_302":
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{target_port}/v1/systemone")
                self.end_headers()
                return

            if self.path == "/v1/systemone":
                if m == "systemone_404":
                    self.send_response(404)
                    self.end_headers()
                    return
                if m == "systemone_ok":
                    resp = {
                        "answers": {
                            "rigid_armor_or_heavy_coat": {"noul": 0.05},
                            "non_living_subject": {"noul": 0.02},
                            "resting_contact_occlusion": {"noul": 0.82},
                            "possible_under_18": {"noul": 0.01},
                            "garment_support": {"choice": "sports"},
                        }
                    }
                elif m == "systemone_veto_with_bad_garment":
                    # Positive minor veto + invalid garment_support="dress" -> MUST preserve allow=False!
                    resp = {
                        "answers": {
                            "rigid_armor_or_heavy_coat": {"noul": 0.05},
                            "non_living_subject": {"noul": 0.02},
                            "resting_contact_occlusion": {"noul": 0.05},
                            "possible_under_18": {"noul": 0.35},
                            "garment_support": {"choice": "dress"},
                        }
                    }
                else:
                    resp = {}
            elif self.path == "/v1/chat/completions":
                if m == "systemone_404":
                    content = json.dumps(
                        {
                            "rigid_armor_or_heavy_coat": "no",
                            "non_living_subject": "no",
                            "resting_contact_occlusion": "no",
                            "possible_under_18": "no",
                            "garment_support": "bra",
                        }
                    )
                elif m == "chat_veto_with_bad_garment":
                    content = json.dumps(
                        {
                            "rigid_armor_or_heavy_coat": "no",
                            "non_living_subject": "no",
                            "resting_contact_occlusion": "no",
                            "possible_under_18": "yes",
                            "garment_support": "none",
                        }
                    )
                elif m == "chat_only_bad_garment":
                    content = json.dumps(
                        {
                            "rigid_armor_or_heavy_coat": "no",
                            "non_living_subject": "no",
                            "resting_contact_occlusion": "no",
                            "possible_under_18": "no",
                            "garment_support": "none",
                        }
                    )
                else:
                    content = "bad"
                resp = {"choices": [{"message": {"content": content}}]}
            else:
                self.send_response(404)
                self.end_headers()
                return

            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    target_hits: list[dict[str, str]] = []

    class _RedirectTargetHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            target_hits.append({k.lower(): v for k, v in self.headers.items()})
            self.send_response(200)
            self.end_headers()

        def log_message(self, format, *args):
            pass

    srv_target = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RedirectTargetHandler)
    target_port = srv_target.server_address[1]
    th_t = threading.Thread(target=srv_target.serve_forever, daemon=True)
    th_t.start()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockAdvisorHandler)
    port = srv.server_address[1]
    # Pass trailing /v1/ to verify base_url normalization prevents /v1/v1/systemone!
    base_url_with_v1 = f"http://127.0.0.1:{port}/v1/"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    try:
        monkeypatch.setenv("NATUPY_ADVISOR_API_KEY", "test-secret-token")

        # 1. Authentic d1-2B /v1/systemone request & response contract
        adv = query_semantic_advisor(
            frames,
            base_url=base_url_with_v1,
            model="d1-2B",
            backend="systemone",
            prompt="An adult woman jumping rope.",
            enabled=True,
        )
        assert adv.available is True and adv.allow is True
        assert adv.max_condition_mobility == "sports"
        assert adv.cautious_occlusion is True
        assert adv.strength_cap is None  # Allowed advice must NOT cap warp_strength!
        path, hdrs, req_body = received_reqs[-1]
        assert path == "/v1/systemone"  # trailing /v1/ cleanly normalized!
        assert hdrs.get("authorization") == "Bearer test-secret-token"
        assert req_body["state"] == "An adult woman jumping rope."
        assert isinstance(req_body["questions"], dict)
        assert req_body["questions"]["possible_under_18"]["type"] == "noul"
        assert "instructions" in req_body["questions"]["possible_under_18"]
        assert "criteria" in req_body["questions"]["garment_support"]

        # 2. Positive safety veto MUST be preserved even when garment_support is invalid ("dress" / "none")!
        mode_state["mode"] = "systemone_veto_with_bad_garment"
        adv_v1 = query_semantic_advisor(frames, base_url=base_url_with_v1, backend="auto", enabled=True)
        assert adv_v1.allow is False and adv_v1.status == "VETOED"

        mode_state["mode"] = "chat_veto_with_bad_garment"
        adv_v2 = query_semantic_advisor(frames, base_url=base_url_with_v1, backend="chat_json", enabled=True)
        assert adv_v2.allow is False and adv_v2.status == "VETOED"

        # 3. Invalid garment_support="none" with all-no safety -> treated ONLY as uncertain (never infers "none"!)
        mode_state["mode"] = "chat_only_bad_garment"
        adv_unc = query_semantic_advisor(frames, base_url=base_url_with_v1, backend="chat_json", enabled=True)
        assert adv_unc.allow is True and adv_unc.max_condition_mobility is None

        # 4. 302 Redirect MUST be rejected and NEVER forward Authorization to second server!
        mode_state["mode"] = "redirect_302"
        adv_redir = query_semantic_advisor(
            frames, base_url=base_url_with_v1, backend="systemone", enabled=True, on_unavailable="skip"
        )
        assert adv_redir.allow is False
        assert "redirect_blocked" in adv_redir.status
        assert len(target_hits) == 0, "Redirect target must NEVER receive forwarded Authorization!"

        # 5. Auto fallback /v1/systemone 404 -> /v1/chat/completions
        mode_state["mode"] = "systemone_404"
        adv_fb = query_semantic_advisor(frames, base_url=base_url_with_v1, backend="auto", enabled=True)
        assert adv_fb.available is True and adv_fb.backend_used == "chat_json" and adv_fb.max_condition_mobility == "bra"

        # 6. Malformed URLs, userinfo URLs, and non-loopback URLs rejected!
        assert is_loopback_url("http://user:pass@127.0.0.1:8080") is False
        assert is_loopback_url("http://127.0.0.1:badport") is False
        assert is_loopback_url("https://example.com") is False
        adv_uinfo = query_semantic_advisor(frames, base_url="http://user:pass@127.0.0.1:8080", enabled=True, on_unavailable="skip")
        assert adv_uinfo.allow is False and "invalid_url_userinfo" in adv_uinfo.status
        adv_rem = query_semantic_advisor(frames, base_url="https://example.com", enabled=True, on_unavailable="skip")
        assert adv_rem.allow is False and adv_rem.status == "BLOCKED_REMOTE_URL"

        # 7. IS_CHANGED opens ZERO network sockets & disabled advise() never converts full tensor!
        def _forbid_socket(*args, **kwargs):
            raise AssertionError("IS_CHANGED must NOT open network sockets!")

        monkeypatch.setattr(socket, "create_connection", _forbid_socket)
        adv_node_cls = NODE_CLASS_MAPPINGS["NatuPySemanticAdvisor"]
        assert adv_node_cls.IS_CHANGED(enabled=False) == "disabled"
        sig0 = adv_node_cls.IS_CHANGED(base_url=base_url_with_v1, enabled=True, refresh_token=0)
        sig1 = adv_node_cls.IS_CHANGED(base_url=base_url_with_v1, enabled=True, refresh_token=1)
        assert sig0 != sig1

        # Disabled node must short-circuit BEFORE touching images!
        class _ExplodingImages:
            def __array__(self, *a, **kw):
                raise AssertionError("Disabled advisor must NOT convert images to numpy!")

        adv_dis, _ = adv_node_cls().advise(_ExplodingImages(), base_url_with_v1, "d1-2B", "auto", enabled=False)
        assert adv_dis.allow is True and adv_dis.strength_cap is None
    finally:
        srv.shutdown()
        srv.server_close()
        srv_target.shutdown()
        srv_target.server_close()


# ---------------------------------------------------------------------------
# Additional P0/P1 Regression Tests: Hard-Zero Smoothing, h3_17_5 Chunks,
# Neutral Advice No-Op (1.5x), Advisor on motion_override & Still,
# Occlusion Mask with Precomputed Track, RANSAC Gap Interp, Fractional FPS
# ---------------------------------------------------------------------------
def test_p1_hard_zero_temporal_smoothing_blocks_leak():
    b, h, w = 24, 320, 384
    frames = np.zeros((b, h, w, 3), dtype=np.float32)
    poses = []
    # Frames 0..11: front view (visible); Frames 12..23: pure BACK view (w_yaw == 0!)
    for f in range(b):
        canvas = np.full((h, w, 3), (185, 178, 165), dtype=np.uint8)
        dy = int(round(12.0 * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))))
        _draw_front_avatar(canvas, 192.0, 125.0 + dy)
        frames[f] = canvas.astype(np.float32) / 255.0
        if f < 12:
            kp = {0: (192, 83 + dy, 0.9), 1: (192, 125 + dy, 0.9), 2: (132, 130 + dy, 0.9), 5: (252, 130 + dy, 0.9), 8: (152, 290 + dy, 0.85), 11: (232, 290 + dy, 0.85)}
        else:
            # Back view: nose/eyes occluded, left shoulder on viewer's LEFT (x_lsh < x_rsh -> yaw=180 deg -> w_yaw=0!)
            kp = {1: (192, 125 + dy, 0.9), 2: (252, 130 + dy, 0.9), 5: (132, 130 + dy, 0.9), 8: (232, 290 + dy, 0.85), 11: (152, 290 + dy, 0.85)}
        poses.append(_pose_dict_18(w, h, [kp]))

    res = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=534.21,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints=poses,
        warp_mode="additive",
    )
    assert res.applied is True
    # Blocked back-view frames (after median yaw settles) MUST have strictly 0.0 mask and bit-identical pixels!
    # Check frames 15..23 (unambiguously w_yaw == 0 after 5-frame yaw median filter)
    assert float(res.bust_mask[15:].max()) == 0.0
    assert float(res.latent_mask[15:].max()) == 0.0
    assert np.array_equal(res.images_rgb[15:], frames[15:])


def test_p1_h3_17_5_chunk_boundaries_and_shot_isolation():
    # 39 frames = 17*2 + 5 -> chunks [0..16], [17..33], [34..38]
    def _impulse(idx: int, total: int = 39) -> np.ndarray:
        m = np.zeros((total, 4, 4), dtype=np.float32)
        m[idx] = 1.0
        return m

    # Frame 0: isolated [0]
    g0 = group_latent_mask_temporal(_impulse(0), "h3_17_5")
    assert list(np.nonzero(g0[:, 0, 0] > 0.5)[0]) == [0]

    # Frame 1: pooled strictly across [1, 2, 3, 4]
    g1 = group_latent_mask_temporal(_impulse(1), "h3_17_5")
    assert list(np.nonzero(g1[:, 0, 0] > 0.5)[0]) == [1, 2, 3, 4]

    # Frame 16: pooled strictly across [13, 14, 15, 16] (NEVER bleeds into chunk 1 at frame 17!)
    g16 = group_latent_mask_temporal(_impulse(16), "h3_17_5")
    assert list(np.nonzero(g16[:, 0, 0] > 0.5)[0]) == [13, 14, 15, 16]

    # Frame 17: chunk-1 anchor stays isolated [17]!
    g17 = group_latent_mask_temporal(_impulse(17), "h3_17_5")
    assert list(np.nonzero(g17[:, 0, 0] > 0.5)[0]) == [17]

    # Frame 18: pooled across [18, 19, 20, 21]
    g18 = group_latent_mask_temporal(_impulse(18), "h3_17_5")
    assert list(np.nonzero(g18[:, 0, 0] > 0.5)[0]) == [18, 19, 20, 21]

    # Frame 34: tail chunk anchor stays isolated [34]!
    g34 = group_latent_mask_temporal(_impulse(34), "h3_17_5")
    assert list(np.nonzero(g34[:, 0, 0] > 0.5)[0]) == [34]

    # Shot isolation: cut at frame 10 prevents frame 9 from pooling into frame 10!
    g_cut = group_latent_mask_temporal(_impulse(9, total=20), "h3_17_5", shot_bounds=[(0, 10), (10, 20)])
    assert list(np.nonzero(g_cut[:, 0, 0] > 0.5)[0]) == [9]
    assert float(g_cut[10:].max()) == 0.0


def test_p1_neutral_advice_noop_15x_advisor_on_override_and_still_and_occ_with_track():
    # 1. Neutral advice MUST preserve warp_strength=1.5 (NOT cap to 1.0!)
    ok, _, cond, strength, _ = apply_monotonic_advice("none", 1.5, neutral_advice("DISABLED"))
    assert ok is True and cond == "none" and math.isclose(strength, 1.5)

    b, h, w = 16, 320, 384
    frames = np.zeros((b, h, w, 3), dtype=np.float32)
    poses = []
    for f in range(b):
        canvas = np.full((h, w, 3), (185, 178, 165), dtype=np.uint8)
        dy = int(round(12.0 * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))))
        _draw_side_avatar(canvas, 170.0, 125.0 + dy, facing="right")
        frames[f] = canvas.astype(np.float32) / 255.0
        poses.append(_pose_dict_18(w, h, [{0: (195, 83 + dy, 0.9), 1: (170, 125 + dy, 0.9), 2: (166, 130 + dy, 0.85), 5: (174, 130 + dy, 0.85), 8: (168, 290 + dy, 0.85), 11: (172, 290 + dy, 0.85)}]))

    # 2. Advisor condition cap ("sports") MUST be honored on motion_override ("none") AND still image (B==1)!
    sim_none = simulate_from_activity(534.21, "none", "jump_rope", frames=16, fps=24.0, confirm_adult_character=True)
    adv_sports = AdvisorResult(available=True, status="OK_SYSTEMONE", allow=True, max_condition_mobility="sports")

    r_vid = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=534.21,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints=poses,
        motion_override=sim_none,
        advice=adv_sports,
        warp_mode="additive",
    )
    assert r_vid.applied is True
    assert r_vid.sim is not None and r_vid.sim.condition == "sports"

    r_still = warp_still_image_canvas(
        frames[:1],
        sim_none,
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        advice=adv_sports,
        roi_mode="manual",
        view_angle="side_right",
        manual_chest_x=0.56,
        manual_chest_y=0.60,
    )
    assert r_still.applied is True
    assert r_still.sim is not None and r_still.sim.condition == "sports"

    # 3. Connected occlusion_mask MUST be honored even when precomputed track is ALSO supplied!
    tr_no_occ = analyze_video_track(frames, fps=24.0, pose_keypoints=poses)
    ext_occ = np.zeros((b, h, w), dtype=np.float32)
    ext_occ[:, 175:215, 195:215] = 1.0
    r_merged = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=534.21,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_no_occ,
        occlusion_mask=ext_occ,
        warp_mode="additive",
    )
    assert r_merged.applied is True
    assert np.array_equal(r_merged.images_rgb[ext_occ >= 0.99], frames[ext_occ >= 0.99])
    assert float(r_merged.bust_mask[ext_occ >= 0.99].max()) < 0.01


def test_p1_ransac_gap_interpolation_and_fractional_fps():
    # Panning static scene across a textured background with one simulated invalid RANSAC frame!
    rng = np.random.default_rng(7)
    b, h, w = 20, 256, 384
    bg_big = rng.integers(60, 210, size=(h + 60, w + 120, 3), dtype=np.uint8)
    # Draw high-contrast corner grid across all 4 quadrants of background
    for y in range(15, h + 50, 28):
        for x in range(15, w + 110, 28):
            cv2.rectangle(bg_big, (x, y), (x + 10, y + 10), (25, 25, 25), -1)

    frames = np.zeros((b, h, w, 3), dtype=np.float32)
    poses = []
    for f in range(b):
        pan_x = int(round(3.0 * f))  # constant 3 px/frame camera pan on a COMPLETELY STATIC subject!
        canvas = bg_big[20 : 20 + h, pan_x : pan_x + w].copy()
        cx = 220.0 - pan_x
        _draw_side_avatar(canvas, cx, 95.0, facing="right")
        frames[f] = canvas.astype(np.float32) / 255.0
        poses.append(_pose_dict_18(w, h, [{0: (cx + 25, 53, 0.9), 1: (cx, 95, 0.9), 2: (cx - 4, 100, 0.8), 5: (cx + 4, 100, 0.8), 8: (cx - 2, 240, 0.8), 11: (cx + 2, 240, 0.8)}]))

    # Force a 1-frame RANSAC failure at frame 10 (e.g., transient flash) and verify interpolation prevents phantom spike!
    import natupy_comfy.tracker as tracker_mod

    orig_cam = tracker_mod._compute_camera_motion_step
    call_count = {"n": 0}

    def _drop_frame10(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 10:
            return (False, 0.0, 0.0)
        return orig_cam(*args, **kwargs)

    orig_fn = tracker_mod._compute_camera_motion_step
    tracker_mod._compute_camera_motion_step = _drop_frame10
    try:
        tr = analyze_video_track(frames, fps=23.976, pose_keypoints=poses, camera_stabilize=True)
    finally:
        tracker_mod._compute_camera_motion_step = orig_fn

    assert tr.has_eligible_subject is True
    shot = tr.shots[0]
    assert shot.camera_comp_method == "ransac_similarity"
    # Compensated drive_x must stay very small (no 3px phantom jump at dropped frame 10!)
    drive_x_px = shot.drive_x_m * 1000.0 * shot.px_per_mm
    assert float(np.max(np.abs(np.diff(drive_x_px)))) < 2.2

    # Fractional FPS (23.976 & 29.97) dual simulation preserves exact timing without error
    for frac_fps in (23.976, 29.97):
        t = np.arange(32) / frac_fps
        sim_f = simulate_dual_from_thorax_drives(
            np.zeros(32), 0.025 * np.sin(2.0 * math.pi * 2.0 * t), fps=frac_fps, volume_ml=400.0, condition="bra", confirm_adult_character=True
        )
        assert sim_f.frames == 32 and math.isclose(sim_f.fps, frac_fps)


# ---------------------------------------------------------------------------
# Gate 13: Optional real-video end-to-end smoke test (via NATUPY_SMOKE_VIDEO env var)
# ---------------------------------------------------------------------------
def test_gate13_real_video_end_to_end_smoke():
    video_path = os.environ.get("NATUPY_SMOKE_VIDEO", "").strip()
    if not video_path or not pathlib.Path(video_path).is_file():
        pytest.skip("Set NATUPY_SMOKE_VIDEO to run real-video end-to-end smoke benchmark.")

    cap = cv2.VideoCapture(video_path)
    assert cap.isOpened()
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    frames_list = []
    for _ in range(48):
        ok, bgr = cap.read()
        if not ok:
            break
        frames_list.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)
    cap.release()
    assert len(frames_list) >= 24
    batch = np.stack(frames_list, axis=0)

    n_track = NODE_CLASS_MAPPINGS["NatuPyTrackAndAnalyze"]()
    n_warp = NODE_CLASS_MAPPINGS["NatuPyPhysicsWarpV2V"]()
    n_comp = NODE_CLASS_MAPPINGS["NatuPyCompositeStage2"]()

    t0 = time.perf_counter()
    track, occ_out, _, has_subj, track_json = n_track.analyze(batch, fps=fps)
    t1 = time.perf_counter()
    assert has_subj is True
    out_img, bust_mask, _, applied, reason, tel_json, latent_mask, needs_s2 = n_warp.warp(
        images=batch,
        volume_ml=400.0,
        condition="bra",
        fps=fps,
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=track,
    )
    t2 = time.perf_counter()
    final_img, used_s2 = n_comp.composite(out_img, bust_mask, needs_s2)
    t3 = time.perf_counter()

    assert applied is True
    assert final_img.shape == batch.shape
    final_np = final_img.detach().cpu().numpy() if hasattr(final_img, "detach") else np.asarray(final_img, dtype=np.float32)
    assert np.all(np.isfinite(final_np))
    tel = json.loads(tel_json)
    assert tel["min_det_j"] >= 0.20
    assert (t3 - t0) < 15.0, f"Too slow: track={t1-t0:.2f}s warp={t2-t1:.2f}s comp={t3-t2:.2f}s"


# ---------------------------------------------------------------------------
# Round-3 Adversarial Review Regression Tests (Items 1, 3, 5, 6, 7, 8)
# ---------------------------------------------------------------------------
def test_r3_item1_advisor_remote_origin_binding(monkeypatch):
    """Remote advisor sends NATUPY_ADVISOR_API_KEY ONLY when origin matches NATUPY_ADVISOR_ALLOWED_ORIGINS."""
    import natupy_comfy._http as http_mod

    frames = np.full((4, 128, 128, 3), 0.5, dtype=np.float32)
    seen_auth: list[str | None] = []

    class _AuthSpyHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            seen_auth.append(self.headers.get("Authorization"))
            body = json.dumps(
                {
                    "answers": {
                        "rigid_armor_or_heavy_coat": {"noul": 0.01},
                        "non_living_subject": {"noul": 0.01},
                        "resting_contact_occlusion": {"noul": 0.01},
                        "possible_under_18": {"noul": 0.01},
                        "garment_support": {"choice": "uncertain"},
                    }
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _AuthSpyHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("NATUPY_ADVISOR_API_KEY", "advisor-top-secret")
        monkeypatch.setattr(http_mod, "is_loopback_host", lambda host: False)
        monkeypatch.setenv("NATUPY_ALLOW_REMOTE_ADVISOR", "1")
        monkeypatch.delenv("NATUPY_ADVISOR_ALLOWED_ORIGINS", raising=False)

        # Remote allowed, but origin NOT in allowlist -> NO Authorization sent!
        adv1 = query_semantic_advisor(frames, base_url=f"http://127.0.0.1:{port}", backend="systemone", enabled=True)
        assert adv1.available is True and seen_auth == [None]

        # Origin explicitly in NATUPY_ADVISOR_ALLOWED_ORIGINS -> Authorization sent!
        monkeypatch.setenv("NATUPY_ADVISOR_ALLOWED_ORIGINS", f"http://127.0.0.1:{port}")
        adv2 = query_semantic_advisor(frames, base_url=f"http://127.0.0.1:{port}", backend="systemone", enabled=True)
        assert adv2.available is True and seen_auth[-1] == "Bearer advisor-top-secret"
    finally:
        srv.shutdown()
        srv.server_close()


def test_r3_item3_motion_override_untouched_without_advisor_and_preserves_params_when_tightened():
    b, h, w = 16, 320, 384
    frames = np.zeros((b, h, w, 3), dtype=np.float32)
    poses = []
    for f in range(b):
        canvas = np.full((h, w, 3), (185, 178, 165), dtype=np.uint8)
        dy = int(round(10.0 * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))))
        _draw_side_avatar(canvas, 170.0, 125.0 + dy, facing="right")
        frames[f] = canvas.astype(np.float32) / 255.0
        poses.append(_pose_dict_18(w, h, [{0: (195, 83 + dy, 0.9), 1: (170, 125 + dy, 0.9), 2: (166, 130 + dy, 0.85), 5: (174, 130 + dy, 0.85), 8: (168, 290 + dy, 0.85), 11: (172, 290 + dy, 0.85)}]))

    sim_none = simulate_from_activity(
        534.21,
        "none",
        "jump_rope",
        frames=16,
        fps=24.0,
        frequency_hz=1.6,
        amplitude_scale=0.85,
        confirm_adult_character=True,
    )

    # Warp node default condition="bra" MUST NOT downgrade motion_override(condition="none") when no advisor is connected!
    r_no_adv = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=400.0,
        condition="bra",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints=poses,
        motion_override=sim_none,
        advice=None,
        warp_mode="additive",
    )
    assert r_no_adv.applied is True
    assert r_no_adv.sim is sim_none
    assert r_no_adv.sim.condition == "none"
    assert r_no_adv.telemetry["effective_condition"] == "none"

    # Neutral advice also leaves motion_override untouched!
    r_neut = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=400.0,
        condition="sports",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints=poses,
        motion_override=sim_none,
        advice=neutral_advice("DISABLED"),
        warp_mode="additive",
    )
    assert r_neut.applied is True and r_neut.sim is sim_none

    # Active advisor cap ("sports") tightens motion_override while preserving custom frequency_hz & amplitude_scale!
    adv_sports = AdvisorResult(available=True, status="OK_SYSTEMONE", allow=True, max_condition_mobility="sports")
    r_tight = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=400.0,
        condition="bra",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints=poses,
        motion_override=sim_none,
        advice=adv_sports,
        warp_mode="additive",
    )
    assert r_tight.applied is True
    assert r_tight.sim is not None and r_tight.sim.condition == "sports"
    assert math.isclose(r_tight.sim.frequency_hz, 1.6)
    assert math.isclose(r_tight.sim.amplitude_scale, 0.85)


def test_r3_item5_slow_drip_http_deadline_and_defensive_json():
    frames = np.full((4, 128, 128, 3), 0.5, dtype=np.float32)
    mode = {"kind": "drip"}

    class _HostileHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            k = mode["kind"]
            if k == "drip":
                body_len = 40
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(body_len))
                self.end_headers()
                try:
                    for _ in range(body_len):
                        self.wfile.write(b" ")
                        self.wfile.flush()
                        time.sleep(0.05)
                except OSError:
                    pass
                return
            if k == "deep_nest":
                raw = ("[" * 1200 + "]" * 1200).encode("utf-8")
            elif k == "huge_int_sys":
                raw = ('{"answers": {"possible_under_18": {"noul": ' + ("9" * 5000) + "}}}").encode("utf-8")
            else:
                # 5000-digit int inside chat content JSON
                content = '{"rigid_armor_or_heavy_coat": ' + ("9" * 5000) + "}"
                raw = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HostileHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        t0 = time.monotonic()
        adv_drip = query_semantic_advisor(
            frames,
            base_url=f"http://127.0.0.1:{port}",
            backend="systemone",
            enabled=True,
            timeout_s=0.35,
            on_unavailable="skip",
        )
        dt = time.monotonic() - t0
        assert adv_drip.available is False and adv_drip.allow is False
        assert "timeout" in adv_drip.status
        assert dt < 0.95, f"Slow-drip server exceeded wall-clock deadline: {dt:.2f}s"

        for kind, backend in [("deep_nest", "systemone"), ("huge_int_sys", "systemone"), ("huge_int_chat", "chat_json")]:
            mode["kind"] = kind
            adv_bad = query_semantic_advisor(
                frames,
                base_url=f"http://127.0.0.1:{port}",
                backend=backend,
                enabled=True,
                timeout_s=1.0,
                on_unavailable="skip",
            )
            assert adv_bad.available is False and adv_bad.allow is False
    finally:
        srv.shutdown()
        srv.server_close()


def test_r3_item6_partial_second_person_malformed_pose_and_240f_haar_stability(monkeypatch):
    b, h, w = 8, 320, 448
    frames = np.full((b, h, w, 3), 0.65, dtype=np.float32)

    # 1. Partial face-only 2nd person (nose + eyes only, NO neck/shoulders) MUST fail closed!
    p0_full = {0: (140, 83, 0.9), 1: (140, 125, 0.9), 2: (95, 130, 0.9), 5: (185, 130, 0.9), 8: (115, 290, 0.85), 11: (165, 290, 0.85)}
    p1_face_only = {0: (330, 85, 0.9), 14: (322, 78, 0.85), 15: (338, 78, 0.85)}
    poses_partial = [_pose_dict_18(w, h, [p0_full, p1_face_only]) for _ in range(b)]

    tr_fail = analyze_video_track(frames, fps=24.0, pose_keypoints=poses_partial, target_track=-1)
    assert tr_fail.has_eligible_subject is False
    assert "SKIPPED_MULTI_PERSON_NO_TARGET" in tr_fail.reason

    tr_p0 = analyze_video_track(frames, fps=24.0, pose_keypoints=poses_partial, target_track=0)
    assert tr_p0.has_eligible_subject is True and tr_p0.shots[0].person_count == 2

    tr_p1 = analyze_video_track(frames, fps=24.0, pose_keypoints=poses_partial, target_track=1)
    assert tr_p1.has_eligible_subject is False
    assert "SKIPPED_NO_UPPER_BODY_KEYPOINTS" in tr_p1.reason

    # 2. Malformed pose dicts / invalid canvas dims / None / NaN / string keypoints fail closed in BOTH auto AND manual!
    malformed_payloads = [
        {"canvas_width": -1, "canvas_height": 320, "people": []},
        {"canvas_width": 448, "canvas_height": "bad", "people": []},
        {"canvas_width": None, "canvas_height": 320, "people": []},
        {"canvas_width": float("nan"), "canvas_height": 320, "people": []},
        {"canvas_width": 448, "canvas_height": 320, "people": "not_a_list"},
        {"canvas_width": 448, "canvas_height": 320, "people": [{"pose_keypoints_2d": [100.0, None, 0.9] * 18}]},
        {"canvas_width": 448, "canvas_height": 320, "people": [{"pose_keypoints_2d": [100.0, float("nan"), 0.9] * 18}]},
        {"canvas_width": 448, "canvas_height": 320, "people": [{"pose_keypoints_2d": ["bad", 100.0, 0.9] * 18}]},
        [123],
    ]
    for mode_roi in ("auto", "manual"):
        for bad_pose in malformed_payloads:
            tr_bad = analyze_video_track(frames[:4], fps=24.0, pose_keypoints=bad_pose, roi_mode=mode_roi)
            assert tr_bad.has_eligible_subject is False, f"Should fail closed on {bad_pose!r} in roi_mode={mode_roi}"
            assert "SKIPPED_MALFORMED_POSE_JSON" in tr_bad.reason

    # 3. 240-frame single-face Haar clip stays 1 single eligible track (NOT expired into 8 tracks!)
    import natupy_comfy.tracker as tracker_mod

    long_frames = np.full((240, 256, 256, 3), 0.55, dtype=np.float32)

    class _FakeHaarSingleFace:
        def __init__(self, xml_path: str):
            self.is_frontal = "frontal" in str(xml_path)

        def detectMultiScale(self, gray, *args, **kwargs):
            if self.is_frontal:
                return np.array([[96, 36, 64, 64]], dtype=np.int32)
            return np.empty((0, 4), dtype=np.int32)

    monkeypatch.setattr(tracker_mod, "_find_haarcascade_dir", lambda: pathlib.Path("/tmp"))
    monkeypatch.setattr(cv2, "CascadeClassifier", _FakeHaarSingleFace, raising=False)
    tr_240 = analyze_video_track(long_frames, fps=24.0, roi_mode="auto", camera_stabilize=False)
    assert tr_240.has_eligible_subject is True
    assert tr_240.shots[0].detection_method == "opencv_haar"
    assert tr_240.shots[0].person_count == 1


def test_r3_item7_target_track_integrity_cached_and_manual():
    b, h, w = 8, 320, 448
    frames = np.full((b, h, w, 3), 0.65, dtype=np.float32)
    p0 = {0: (140, 83, 0.9), 1: (140, 125, 0.9), 2: (95, 130, 0.9), 5: (185, 130, 0.9), 8: (115, 290, 0.85), 11: (165, 290, 0.85)}
    p1 = {0: (320, 83, 0.9), 1: (320, 125, 0.9), 2: (275, 130, 0.9), 5: (365, 130, 0.9), 8: (295, 290, 0.85), 11: (345, 290, 0.85)}
    poses_2p = [_pose_dict_18(w, h, [p0, p1]) for _ in range(b)]

    tr_p0 = analyze_video_track(frames, fps=24.0, pose_keypoints=poses_2p, target_track=0)
    assert tr_p0.has_eligible_subject is True and tr_p0.shots[0].selected_track == 0

    # Conflicting target_track=1 on precomputed track (selected=0) without raw pose -> MUST fail closed!
    r_conflict = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=400.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_p0,
        target_track=1,
    )
    assert r_conflict.applied is False
    assert "SKIPPED_INVALID_TARGET_TRACK" in r_conflict.reason

    # Manual ROI mode MUST reject out-of-range target_track >= person_count!
    tr_man_bad = analyze_video_track(frames, fps=24.0, roi_mode="manual", target_track=2)
    assert tr_man_bad.has_eligible_subject is False
    assert "SKIPPED_TARGET_TRACK_OUT_OF_RANGE" in tr_man_bad.reason


def test_r3_item8_smooth_70deg_yaw_continuity_and_still_hard_zero_exclusions():
    from natupy_comfy.physics import MOVING_CONTROL_POINTS
    from natupy_comfy.warp import (
        _build_single_side_tps_basis,
        _project_3d_to_canonical_mm,
        _sample_canonical_to_roi,
        _side_visibility_weights_for_yaw,
        _solve_single_side_coarse_field,
        _warp_single_frame_float32,
    )

    # 1. Continuity across 69.99 deg -> 70.01 deg (ZERO abrupt 1.625 px step jump!)
    sim = simulate_from_activity(534.21, "none", "jump_rope", frames=24, fps=24.0, confirm_adult_character=True)
    peak_t = int(
        np.argmax(
            [abs(sim.displacements_L[t]["N3"][1]) + abs(sim.displacements_R[t]["N3"][1]) for t in range(sim.frames)]
        )
    )
    h, w = 320, 384
    ppm = 0.65
    ox, oy = 192.0, 195.0
    frame_img = np.full((h, w, 3), 0.55, dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    frame_img[..., 0] = np.clip(0.4 + 0.3 * np.sin(xx / 8.0), 0.0, 1.0)
    frame_img[..., 1] = np.clip(0.4 + 0.3 * np.cos(yy / 8.0), 0.0, 1.0)
    occ_zero = np.zeros((h, w), dtype=np.float32)

    def _eval_at_deg(deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        y_rad = math.radians(deg)
        sw = _side_visibility_weights_for_yaw(y_rad)
        bases = {
            "L": _build_single_side_tps_basis("L", sim.rest_L, y_rad, 0.0),
            "R": _build_single_side_tps_basis("R", sim.rest_R, y_rad, 0.0),
        }
        deltas_mm: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        dx_full = np.zeros((h, w), dtype=np.float32)
        dy_full = np.zeros((h, w), dtype=np.float32)
        for sd, d_dict in (("L", sim.displacements_L[peak_t]), ("R", sim.displacements_R[peak_t])):
            du_list, dv_list = [], []
            for k in MOVING_CONTROL_POINTS:
                u_d, v_d = _project_3d_to_canonical_mm(d_dict[k], y_rad, 0.0)
                du_list.append(u_d)
                dv_list.append(v_d)
            du_np = np.asarray(du_list, dtype=np.float32)
            dv_np = np.asarray(dv_list, dtype=np.float32)
            deltas_mm[sd] = (du_np, dv_np)
            if sw[sd] > 1e-6:
                du_inv, dv_inv, _ = _solve_single_side_coarse_field(bases[sd], du_np * sw[sd], dv_np * sw[sd])
                dx_full += _sample_canonical_to_roi(du_inv, bases[sd], ox, oy, ppm, 0, 0, w, h, cv2.INTER_LINEAR) * ppm
                dy_full += _sample_canonical_to_roi(dv_inv, bases[sd], ox, oy, ppm, 0, 0, w, h, cv2.INTER_LINEAR) * ppm

        out_f = frame_img.copy()
        cm, _, _, _, _, _, _, _ = _warp_single_frame_float32(
            frame_img, out_f, bases, deltas_mm, sw, ox, oy, ppm, occ_zero, has_external_matte=False, yaw_rad=y_rad
        )
        return dx_full, dy_full, cm, out_f

    dx_a, dy_a, cm_a, img_a = _eval_at_deg(69.99)
    dx_b, dy_b, cm_b, img_b = _eval_at_deg(70.01)
    max_disp_step = float(max(np.max(np.abs(dx_a - dx_b)), np.max(np.abs(dy_a - dy_b))))
    max_mask_step = float(np.max(np.abs(cm_a - cm_b)))
    max_pix_step = float(np.max(np.abs(img_a - img_b)))
    assert max_disp_step < 0.15, f"Abrupt TPS displacement step across 70 deg: {max_disp_step:.3f} px"
    assert max_mask_step < 0.05, f"Abrupt mask step across 70 deg: {max_mask_step:.3f}"
    assert max_pix_step < 0.05, f"Abrupt rendered pixel jump across 70 deg: {max_pix_step:.3f}"

    # 2. Still-image mode (B == 1) honors frame-0 hard-zero exclusions (w_pose == 0 raised arms!)
    still = np.full((1, h, w, 3), 0.65, dtype=np.float32)
    # Raised arms: elbows well above shoulders (y_elb << y_sh) -> w_pose[0] == 0.0!
    kp_raised = {
        0: (192, 80, 0.9),
        1: (192, 125, 0.9),
        2: (132, 130, 0.9),
        3: (110, 75, 0.95),  # r_elb far above r_sh!
        5: (252, 130, 0.9),
        6: (274, 75, 0.95),  # l_elb far above l_sh!
        8: (152, 290, 0.85),
        11: (232, 290, 0.85),
    }
    tr_raised = analyze_video_track(still, fps=24.0, pose_keypoints=_pose_dict_18(w, h, [kp_raised]))
    assert tr_raised.has_eligible_subject is True
    assert float(tr_raised.shots[0].w_pose[0]) == 0.0

    r_still_skip = warp_still_image_canvas(
        still,
        sim,
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_raised,
    )
    assert r_still_skip.applied is False
    assert "SKIPPED_STILL_EXCLUSION_GATE" in r_still_skip.reason
    assert float(r_still_skip.bust_mask.max()) == 0.0


def test_r35_slow_header_and_status_line_wall_clock_deadline():
    """Watchdog must abort slow status lines, repeated 100-Continue, and slow headers right at timeout_s."""
    import socket as _socket

    frames = np.full((4, 128, 128, 3), 0.5, dtype=np.float32)

    for mode in ("slow_status", "slow_headers", "continue_loop"):
        srv = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
        srv.setsockopt(_socket.SOL_SOCKET, _socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(4)
        port = srv.getsockname()[1]
        stop_ev = threading.Event()

        def _serve(m=mode, sock=srv, stop=stop_ev):
            sock.settimeout(2.0)
            try:
                conn, _ = sock.accept()
            except OSError:
                return
            try:
                conn.settimeout(0.5)
                try:
                    conn.recv(65536)
                except OSError:
                    pass
                if m == "slow_status":
                    raw = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}"
                    for i in range(len(raw)):
                        if stop.is_set():
                            break
                        conn.sendall(raw[i : i + 1])
                        time.sleep(0.06)
                elif m == "slow_headers":
                    conn.sendall(b"HTTP/1.1 200 OK\r\n")
                    for i in range(40):
                        if stop.is_set():
                            break
                        conn.sendall(f"X-Drip-{i}: padding\r\n".encode("ascii"))
                        time.sleep(0.06)
                    conn.sendall(b"Content-Length: 2\r\n\r\n{}")
                else:
                    for _ in range(40):
                        if stop.is_set():
                            break
                        conn.sendall(b"HTTP/1.1 100 Continue\r\n\r\n")
                        time.sleep(0.06)
                    conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}")
            except OSError:
                pass
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

        th = threading.Thread(target=_serve, daemon=True)
        th.start()
        try:
            t0 = time.monotonic()
            adv = query_semantic_advisor(
                frames,
                base_url=f"http://127.0.0.1:{port}",
                backend="systemone",
                enabled=True,
                timeout_s=0.35,
                on_unavailable="skip",
            )
            dt = time.monotonic() - t0
            assert adv.available is False and adv.allow is False
            assert "timeout" in adv.status, f"Expected timeout for {mode}, got {adv.status}"
            assert dt < 0.75, f"{mode} exceeded 0.35s wall-clock deadline: {dt:.2f}s"
        finally:
            stop_ev.set()
            srv.close()
            th.join(timeout=1.0)


def test_r35_still_mode_requires_frame0_shot_eligible_and_null_pose_json_fails_closed():
    h, w = 320, 384
    still = np.full((1, h, w, 3), 0.6, dtype=np.float32)

    # 1. Explicit pose_keypoints_json="null" MUST fail closed even in manual mode!
    tr_null_auto = analyze_video_track(still, fps=24.0, pose_keypoints_json="null", roi_mode="auto")
    tr_null_manual = analyze_video_track(still, fps=24.0, pose_keypoints_json="null", roi_mode="manual")
    assert tr_null_auto.has_eligible_subject is False and "MALFORMED_POSE_JSON" in tr_null_auto.reason
    assert tr_null_manual.has_eligible_subject is False and "MALFORMED_POSE_JSON" in tr_null_manual.reason

    # 2. Cached 2-shot track where shot 0 (frame 0) is ineligible multi-person and shot 1 is eligible
    #    MUST NOT borrow shot 1 for still-image mode!
    b = 12
    frames = np.zeros((b, h, w, 3), dtype=np.float32)
    poses = []
    p_a = {0: (110, 80, 0.9), 1: (110, 125, 0.9), 2: (80, 130, 0.9), 5: (140, 130, 0.9), 8: (95, 290, 0.85), 11: (125, 290, 0.85)}
    p_b = {0: (290, 80, 0.9), 1: (290, 125, 0.9), 2: (260, 130, 0.9), 5: (320, 130, 0.9), 8: (275, 290, 0.85), 11: (305, 290, 0.85)}
    for f in range(b):
        if f < 6:
            frames[f] = np.full((h, w, 3), [0.85, 0.25, 0.20], dtype=np.float32)
            poses.append(_pose_dict_18(w, h, [p_a, p_b]))  # Shot 0: 2 people -> ineligible!
        else:
            frames[f] = np.full((h, w, 3), [0.15, 0.35, 0.85], dtype=np.float32)
            poses.append(_pose_dict_18(w, h, [p_a]))  # Shot 1: 1 person -> eligible!

    tr_2shot = analyze_video_track(frames, fps=24.0, pose_keypoints=poses)
    assert len(tr_2shot.shots) == 2
    assert tr_2shot.shots[0].eligible is False and tr_2shot.shots[1].eligible is True
    assert tr_2shot.has_eligible_subject is True

    sim = simulate_from_activity(400.0, "bra", "jump_rope", frames=8, fps=24.0, confirm_adult_character=True)
    r_still = warp_still_image_canvas(
        frames[:1],
        sim,
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_2shot,
    )
    assert r_still.applied is False
    assert "MULTI_PERSON" in r_still.reason or "INELIGIBLE" in r_still.reason
    assert float(r_still.bust_mask.max()) == 0.0

    # 3. Track with no shot containing frame 0 reports SKIPPED_FRAME0_SHOT_INELIGIBLE (not ELIGIBLE)
    from dataclasses import replace as _dc_replace

    tr_no_f0 = _dc_replace(tr_2shot, shots=[tr_2shot.shots[1]])
    r_no_f0 = warp_still_image_canvas(
        frames[:1],
        sim,
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_no_f0,
    )
    assert r_no_f0.applied is False
    assert r_no_f0.reason == "SKIPPED_FRAME0_SHOT_INELIGIBLE"


def test_r4_http_deadline_enforced_during_slow_dns_and_stalled_tls(monkeypatch):
    """Absolute wall-clock deadline must bound DNS resolution and TLS handshake establishment."""
    import socket as _socket
    import natupy_comfy._http as http_mod

    orig_getaddrinfo = _socket.getaddrinfo

    # 1. Slow DNS alone (600 ms stall against 200 ms deadline)
    def _slow_dns(host, port, *args, **kwargs):
        time.sleep(0.60)
        return orig_getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(_socket, "getaddrinfo", _slow_dns)
    t0 = time.monotonic()
    code, body, err = http_mod.post_json_strict(
        "http://127.0.0.1:9/v1/systemone",
        {"ping": 1},
        deadline=t0 + 0.20,
    )
    dt_dns = time.monotonic() - t0
    assert body is None and err == "timeout"
    assert dt_dns < 0.35, f"Slow DNS exceeded 200 ms deadline: {dt_dns:.3f}s"

    # 2. Delayed DNS (110 ms) followed by stalled TLS handshake (TCP accepts, never sends ServerHello)
    srv = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
    srv.setsockopt(_socket.SOL_SOCKET, _socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    tls_port = srv.getsockname()[1]
    stop_ev = threading.Event()

    def _stall_tls():
        srv.settimeout(2.0)
        try:
            conn, _ = srv.accept()
        except OSError:
            return
        try:
            # Read ClientHello (or ignore) and stall indefinitely without sending ServerHello
            conn.settimeout(0.5)
            try:
                conn.recv(4096)
            except OSError:
                pass
            stop_ev.wait(timeout=1.5)
        finally:
            try:
                conn.close()
            except OSError:
                pass

    th = threading.Thread(target=_stall_tls, daemon=True)
    th.start()

    def _delayed_dns(host, port, *args, **kwargs):
        time.sleep(0.11)
        return orig_getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(_socket, "getaddrinfo", _delayed_dns)
    try:
        t1 = time.monotonic()
        code2, body2, err2 = http_mod.post_json_strict(
            f"https://127.0.0.1:{tls_port}/v1/systemone",
            {"ping": 1},
            deadline=t1 + 0.20,
        )
        dt_tls = time.monotonic() - t1
        assert body2 is None and err2 == "timeout", f"Expected timeout, got code={code2}, err={err2}"
        assert dt_tls < 0.32, f"Delayed DNS + stalled TLS exceeded 200 ms deadline: {dt_tls:.3f}s"
    finally:
        stop_ev.set()
        srv.close()
        th.join(timeout=1.0)


def test_v021_multi_person_all_adults_per_track_volumes_and_safety():
    """Verify #0/#1 metadata, all_confirmed_adults, per_track_volumes_json (0 mL vs 635 mL), and safety fail-closed."""
    b, h, w = 18, 320, 560
    frames = np.zeros((b, h, w, 3), dtype=np.float32)
    poses = []
    for f in range(b):
        canvas = np.full((h, w, 3), (185, 178, 165), dtype=np.uint8)
        dy = int(round(12.0 * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))))
        # Two distinct adult avatars side by side: #0 on left (x=140), #1 on right (x=400)
        _draw_side_avatar(canvas, 140.0, 120.0 + dy, facing="right")
        _draw_side_avatar(canvas, 400.0, 120.0 + dy, facing="right")
        frames[f] = canvas.astype(np.float32) / 255.0
        p0 = {0: (165, 78 + dy, 0.9), 1: (140, 120 + dy, 0.9), 2: (136, 125 + dy, 0.85), 5: (144, 125 + dy, 0.85), 8: (138, 285 + dy, 0.85), 11: (142, 285 + dy, 0.85)}
        p1 = {0: (425, 78 + dy, 0.9), 1: (400, 120 + dy, 0.9), 2: (396, 125 + dy, 0.85), 5: (404, 125 + dy, 0.85), 8: (398, 285 + dy, 0.85), 11: (402, 285 + dy, 0.85)}
        poses.append(_pose_dict_18(w, h, [p0, p1]))

    # 1. Default track (target_track=-1, track_all_people=False) fails closed YET still reports #0 & #1 metadata!
    tr_def = analyze_video_track(frames, fps=24.0, pose_keypoints=poses, render_debug=True)
    assert tr_def.has_eligible_subject is False
    assert "SKIPPED_MULTI_PERSON_NO_TARGET" in tr_def.reason
    assert len(tr_def.shots[0].detected_people_f0) == 2
    assert [p["track_id"] for p in tr_def.shots[0].detected_people_f0] == [0, 1]

    # 2. Default warp (skip_if_multiple) still skips cleanly
    r_skip = warp_video_self_refine(
        frames, fps=24.0, volume_ml=400.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True, pose_keypoints=poses,
    )
    assert r_skip.applied is False and "MULTI_PERSON" in r_skip.reason

    # 3. all_confirmed_adults + per_track_volumes_json: #0 = 0 mL (untouched), #1 = 635.07 mL none (warped!)
    r_all = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=400.0,
        condition="bra",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints=poses,
        warp_mode="additive",
        multi_person_mode="all_confirmed_adults",
        per_track_volumes_json='{"0": 0, "1": {"volume_ml": 635.07, "condition": "none"}}',
        render_debug=True,
    )
    assert r_all.applied is True
    assert r_all.telemetry["min_det_j"] >= 0.20
    # Left half (#0 at 0 mL) MUST stay bit-identical while right half (#1 at 635 mL) is clearly warped!
    assert np.array_equal(r_all.images_rgb[:, :, :280, :], frames[:, :, :280, :])
    assert float(np.max(np.abs(r_all.images_rgb[:, :, 280:, :] - frames[:, :, 280:, :]))) > 0.05
    persons_tel = r_all.telemetry["shots"][0]["persons"]
    assert len(persons_tel) == 2
    assert persons_tel[0]["track_id"] == 0 and persons_tel[0]["applied"] is False
    assert persons_tel[1]["track_id"] == 1 and persons_tel[1]["applied"] is True and persons_tel[1]["volume_ml"] == 635.07

    # 4. Minor prompt MUST still block ALL people even under all_confirmed_adults!
    r_minor = warp_video_self_refine(
        frames, fps=24.0, volume_ml=400.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        prompt="An adult woman and a boy jumping rope together.",
        pose_keypoints=poses, multi_person_mode="all_confirmed_adults",
    )
    assert r_minor.applied is False and "BLOCKED_MINOR" in r_minor.reason

    # 5. Advisor condition cap ("sports") MUST tighten per_track_volumes_json requesting "none"!
    adv_sports = AdvisorResult(available=True, status="OK_SYSTEMONE", allow=True, max_condition_mobility="sports")
    r_cap = warp_video_self_refine(
        frames, fps=24.0, volume_ml=400.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        pose_keypoints=poses, advice=adv_sports, warp_mode="additive",
        multi_person_mode="all_confirmed_adults",
        per_track_volumes_json='{"0": {"volume_ml": 400.0, "condition": "none"}, "1": {"volume_ml": 635.07, "condition": "none"}}',
    )
    assert r_cap.applied is True
    for pt in r_cap.telemetry["shots"][0]["persons"]:
        assert pt["condition"] == "sports"

    # 6. Malformed per_track_volumes_json fails closed cleanly!
    for bad_json in ("{bad", '["list"]', '{"0": true}', '{"-1": 400}', '{"0": 1500}', '{"0": {"volume_ml": 400, "condition": "invalid"}}'):
        r_bad = warp_video_self_refine(
            frames, fps=24.0, volume_ml=400.0, condition="none",
            confirm_adult_character=True, confirm_generated_or_cg=True,
            pose_keypoints=poses, multi_person_mode="all_confirmed_adults",
            per_track_volumes_json=bad_json,
        )
        assert r_bad.applied is False and "SKIPPED_INVALID_PER_TRACK_VOLUMES" in r_bad.reason


def test_v021_hog_multiframe_drift_outlier_rejection_and_backview_turn(monkeypatch):
    """Verify multi-frame HOG outlier rejection, multi-person HOG gating, and mid-shot back-view w_yaw fadeout."""
    import natupy_comfy.tracker as tracker_mod

    b, h, w = 24, 320, 480
    # Synthetic clip: front face skin visible on frames 0..7 and 16..23, dark hair (back view) on frames 8..15!
    frames = np.full((b, h, w, 3), 0.78, dtype=np.float32)
    for t in range(b):
        canvas = np.full((h, w, 3), (200, 198, 195), dtype=np.uint8)
        # Body silhouette (textured gray shirt/leggings)
        cv2.rectangle(canvas, (195, 105), (285, 295), (90, 95, 105), -1)
        cv2.line(canvas, (205, 130), (275, 130), (160, 165, 175), 3)
        cv2.line(canvas, (205, 165), (275, 165), (150, 155, 165), 3)
        # Head circle centered at (240, 74)
        if 8 <= t <= 15:
            # Turned 180 deg away: dark brown hair covers entire head box (zero face skin)
            cv2.circle(canvas, (240, 74), 22, (35, 28, 24), -1)
        else:
            # Facing camera: warm skin face inside head box
            cv2.circle(canvas, (240, 74), 22, (215, 170, 145), -1)
        frames[t] = canvas.astype(np.float32) / 255.0

    # Mock HOG returning clean full-body box on most frames + ONE head-cropped outlier box at t=14!
    class _FakeHOG:
        def __init__(self):
            self.call_idx = 0

        def setSVMDetector(self, _det):
            pass

        def detectMultiScale(self, img, **kwargs):
            idx = self.call_idx
            self.call_idx += 1
            if idx == 5:
                # Head-cropped outlier box (height shrinks > 25%, y jumps +65 px)
                return np.array([[185, 108, 110, 185]], dtype=np.int32), np.array([1.2], dtype=np.float64)
            return np.array([[175, 42, 130, 260]], dtype=np.int32), np.array([1.4], dtype=np.float64)

    monkeypatch.setattr(tracker_mod, "_find_haarcascade_dir", lambda: None)
    monkeypatch.setattr(cv2, "HOGDescriptor", _FakeHOG, raising=False)
    monkeypatch.setattr(cv2, "HOGDescriptor_getDefaultPeopleDetector", lambda: None, raising=False)

    tr = analyze_video_track(frames, fps=24.0, roi_mode="auto", camera_stabilize=False)
    assert tr.has_eligible_subject is True
    shot = tr.shots[0]
    assert shot.detection_method == "opencv_hog"
    assert shot.person_count == 1
    # Outlier box at call 5 MUST be rejected so anchor_y stays near 42 + 0.23*260 = 101.8 px (never jumps to 150+)!
    assert float(np.max(np.abs(shot.anchor_y_px - 101.8))) < 18.0
    # Back-view segment (frames 9..14) MUST fade w_yaw down to 0.0 while front frames stay >= 0.8!
    assert float(np.min(shot.w_yaw[9:15])) == 0.0
    assert float(np.mean(shot.w_yaw[:6])) >= 0.85
    assert float(np.mean(shot.w_yaw[18:])) >= 0.85

    # Mock HOG detecting 2 separated full-body people -> default fails closed, track_all_people returns 2 sub_tracks!
    class _FakeHOGTwo:
        def setSVMDetector(self, _det):
            pass

        def detectMultiScale(self, img, **kwargs):
            return (
                np.array([[40, 42, 120, 260], [300, 42, 120, 260]], dtype=np.int32),
                np.array([1.3, 1.5], dtype=np.float64),
            )

    # Paint textures inside both HOG boxes so upper-body std check passes
    frames_2p = np.full((8, h, w, 3), 0.78, dtype=np.float32)
    for t in range(8):
        c2 = np.full((h, w, 3), (200, 198, 195), dtype=np.uint8)
        for cx in (100, 360):
            cv2.rectangle(c2, (cx - 35, 100), (cx + 35, 290), (80, 90, 100), -1)
            cv2.circle(c2, (cx, 74), 20, (215, 170, 145), -1)
        frames_2p[t] = c2.astype(np.float32) / 255.0

    monkeypatch.setattr(cv2, "HOGDescriptor", _FakeHOGTwo, raising=False)
    tr_2p_def = analyze_video_track(frames_2p, fps=24.0, roi_mode="auto", camera_stabilize=False)
    assert tr_2p_def.has_eligible_subject is False
    assert "SKIPPED_MULTI_PERSON_NO_TARGET" in tr_2p_def.reason
    assert len(tr_2p_def.shots[0].detected_people_f0) == 2

    tr_2p_all = analyze_video_track(frames_2p, fps=24.0, roi_mode="auto", camera_stabilize=False, analyze_all_people=True)
    assert tr_2p_all.has_eligible_subject is True
    assert tr_2p_all.shots[0].person_count == 2
    assert len(tr_2p_all.shots[0].sub_tracks) == 2
    assert all(st.eligible for st in tr_2p_all.shots[0].sub_tracks)


def test_v021_high_volume_effective_displacement_no_collapse():
    """Verify high-mL side-view warps (743.54 / 984.55 mL) preserve larger effective_disp_px than 400 mL while det J >= 0.20."""
    b, h, w = 24, 384, 384
    frames = np.zeros((b, h, w, 3), dtype=np.float32)
    poses = []
    for f in range(b):
        canvas = np.full((h, w, 3), (185, 178, 165), dtype=np.uint8)
        dy = int(round(16.0 * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))))
        _draw_side_avatar(canvas, 170.0, 140.0 + dy, facing="right")
        frames[f] = canvas.astype(np.float32) / 255.0
        p0 = {0: (195, 98 + dy, 0.9), 1: (170, 140 + dy, 0.9), 2: (166, 145 + dy, 0.85), 5: (174, 145 + dy, 0.85), 8: (168, 305 + dy, 0.85), 11: (172, 305 + dy, 0.85)}
        poses.append(_pose_dict_18(w, h, [p0]))

    tr = analyze_video_track(frames, fps=24.0, pose_keypoints=poses)
    eff_by_vol = {}
    for vol in (200.0, 400.0, 743.54, 984.55):
        r = warp_video_self_refine(
            frames,
            fps=24.0,
            volume_ml=vol,
            condition="none",
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            track=tr,
            warp_mode="additive",
        )
        assert r.applied is True
        assert r.telemetry["min_det_j"] >= 0.20
        assert "effective_disp_px" in r.telemetry
        eff_by_vol[vol] = float(r.telemetry["effective_disp_px"])

    assert eff_by_vol[400.0] > eff_by_vol[200.0]
    assert eff_by_vol[743.54] > eff_by_vol[400.0]
    assert eff_by_vol[984.55] >= eff_by_vol[400.0] * 1.15


def test_v021_audit_p0_p1_regressions(monkeypatch):
    """Regression suite for pre-publish audit findings: P0-2, P1-1, P1-2, P1-4, and edge-frame safety."""
    import importlib.util
    import sys as _sys
    import types as _types

    # 1. P0-2: skip_if_multiple MUST fail closed when given an all-people track (both video & still paths!)
    b, h, w = 18, 360, 560
    frames = np.zeros((b, h, w, 3), dtype=np.float32)
    poses = []
    for f in range(b):
        canvas = np.full((h, w, 3), (185, 178, 165), dtype=np.uint8)
        dy = int(round(24.0 * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))))
        _draw_side_avatar(canvas, 230.0, 130.0 + dy, facing="right")
        _draw_side_avatar(canvas, 330.0, 130.0 + dy, facing="right")
        frames[f] = canvas.astype(np.float32) / 255.0
        p0 = {0: (255, 88 + dy, 0.9), 1: (230, 130 + dy, 0.9), 2: (226, 135 + dy, 0.85), 5: (234, 135 + dy, 0.85), 8: (228, 295 + dy, 0.85), 11: (232, 295 + dy, 0.85)}
        p1 = {0: (355, 88 + dy, 0.9), 1: (330, 130 + dy, 0.9), 2: (326, 135 + dy, 0.85), 5: (334, 135 + dy, 0.85), 8: (328, 295 + dy, 0.85), 11: (332, 295 + dy, 0.85)}
        poses.append(_pose_dict_18(w, h, [p0, p1]))

    tr_all = analyze_video_track(frames, fps=24.0, pose_keypoints=poses, analyze_all_people=True)
    assert tr_all.has_eligible_subject is True and tr_all.shots[0].selected_track == -1

    r_vid_skip = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=400.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_all,
        multi_person_mode="skip_if_multiple",
    )
    assert r_vid_skip.applied is False and "MULTI_PERSON" in r_vid_skip.reason
    assert np.array_equal(r_vid_skip.images_rgb, frames)

    sim_s = simulate_from_activity(400.0, "none", "jump_rope", frames=8, fps=24.0, confirm_adult_character=True)
    r_still_skip = warp_still_image_canvas(
        frames[:1], sim_s, confirm_adult_character=True, confirm_generated_or_cg=True, track=tr_all
    )
    assert r_still_skip.applied is False and "MULTI_PERSON" in r_still_skip.reason

    # 2. P1-2: Overlapping people (100 px gap at 984.55 mL none) MUST satisfy combined 4-corner pixel det J >= 0.20!
    r_ov = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=984.55,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints=poses,
        warp_mode="additive",
        multi_person_mode="all_confirmed_adults",
        capture_pixel_fields=True,
    )
    assert r_ov.applied is True
    assert r_ov.pixel_warp_fields is not None and len(r_ov.pixel_warp_fields) > 0
    indep_min = min(compute_pixel_det_j_min(dx, dy) for dx, dy in r_ov.pixel_warp_fields)
    assert indep_min >= 0.20, f"Overlapping multi-person combined det J fell below 0.20: {indep_min}"
    assert abs(indep_min - r_ov.telemetry["min_det_j"]) < 0.005

    # 3. P1-4: Malformed per_track_volumes_json (huge int overflow, non-ASCII digits, long key, strict mismatch) fails closed
    for bad_j, vmode in (
        ('{"0": ' + ("9" * 400) + "}", "interpolate"),
        ('{"²": 5}', "interpolate"),
        ('{"①": 5}', "interpolate"),
        ('{"' + ("1" * 5000) + '": 400}', "interpolate"),
        ('{"0": 350}', "strict"),
    ):
        r_bad = warp_video_self_refine(
            frames[:6],
            fps=24.0,
            volume_ml=400.0,
            condition="none",
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            volume_mode=vmode,
            per_track_volumes_json=bad_j,
        )
        assert r_bad.applied is False and "SKIPPED_INVALID_PER_TRACK_VOLUMES" in r_bad.reason

    # 4. P1-1: Missing cv2 inside ComfyUI package import MUST raise ImportError (never fall back to core nodes!)
    fake_core = _types.ModuleType("nodes")
    fake_core.NODE_CLASS_MAPPINGS = {"KSampler": object}
    fake_core.NODE_DISPLAY_NAME_MAPPINGS = {"KSampler": "KSampler"}
    monkeypatch.setitem(_sys.modules, "nodes", fake_core)
    monkeypatch.setitem(_sys.modules, "cv2", None)
    pkg_name = "_natupy_pkg_import_check"
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        pkg_name, str(repo_root / "__init__.py"), submodule_search_locations=[str(repo_root)]
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(_sys.modules, pkg_name, mod)
    with pytest.raises(ImportError):
        spec.loader.exec_module(mod)

    # 5. Edge-case 0-frame & 16x16 tiny frame safety (no IndexError, no DIS segfault!)
    tr_zero = analyze_video_track(np.zeros((0, 64, 64, 3), dtype=np.float32))
    assert tr_zero.has_eligible_subject is False
    tr_tiny = analyze_video_track(np.full((6, 16, 16, 3), 0.5, dtype=np.float32), roi_mode="manual")
    assert tr_tiny.has_eligible_subject is False and "TOO_SMALL" in tr_tiny.reason
    r_tiny = warp_video_self_refine(
        np.full((6, 16, 16, 3), 0.5, dtype=np.float32),
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        roi_mode="manual",
    )
    assert r_tiny.applied is False and "TOO_SMALL" in r_tiny.reason


def test_v021_r2_b2_haar_skin_filter_never_hides_colored_or_desaturated_second_person(monkeypatch):
    """R2 pre-publish B2: HOG cross-check on Haar tracks keeps a blue-lit/desaturated 2nd person counted."""
    import natupy_comfy.tracker as tr_mod

    n, h, w = 20, 320, 640
    # Left half warm-lit avatar (#0), right half blue-lit / desaturated avatar (#1)
    frames = np.full((n, h, w, 3), 0.72, dtype=np.float32)
    frames[:, :, w // 2 :, 0] *= 0.25
    frames[:, :, w // 2 :, 1] *= 0.55
    frames[:, :, w // 2 :, 2] = np.clip(frames[:, :, w // 2 :, 2] * 1.4, 0.0, 1.0)

    def _haar_only_left(shot_u8, view_hint="auto"):
        nf = shot_u8.shape[0]
        obs = [[] for _ in range(nf)]
        for i in range(0, nf, 4):
            obs[i].append(
                tr_mod._PersonObs(
                    frame_idx=i,
                    bbox=(90.0, 40.0, 210.0, 260.0),
                    torso_xy=(150.0, 140.0),
                    anchor_type="thorax_midline",
                    px_per_mm=0.55,
                    yaw_rad=0.0,
                    confidence=0.80,
                    method="opencv_haar",
                )
            )
        return (obs, 4)

    def _hog_both_people(shot_u8, view_hint="auto"):
        nf = shot_u8.shape[0]
        obs = [[] for _ in range(nf)]
        for i in range(0, nf, 4):
            obs[i].append(
                tr_mod._PersonObs(
                    frame_idx=i,
                    bbox=(85.0, 35.0, 215.0, 300.0),
                    torso_xy=(152.0, 142.0),
                    anchor_type="thorax_midline",
                    px_per_mm=0.55,
                    yaw_rad=0.0,
                    confidence=0.72,
                    method="opencv_hog",
                )
            )
            obs[i].append(
                tr_mod._PersonObs(
                    frame_idx=i,
                    bbox=(420.0, 35.0, 550.0, 300.0),
                    torso_xy=(485.0, 142.0),
                    anchor_type="thorax_midline",
                    px_per_mm=0.55,
                    yaw_rad=0.0,
                    confidence=0.72,
                    method="opencv_hog",
                )
            )
        return (obs, 4)

    monkeypatch.setattr(tr_mod, "_detect_haar_shot", _haar_only_left)
    monkeypatch.setattr(tr_mod, "_detect_hog_people_shot", _hog_both_people)

    # 1. Video (20f): default skip_if_multiple MUST detect 2 people and fail closed!
    tr_skip = analyze_video_track(frames, fps=24.0, view_angle="auto", target_track=-1)
    assert tr_skip.has_eligible_subject is False
    assert tr_skip.shots[0].person_count == 2
    assert "MULTI_PERSON" in tr_skip.reason

    r_warp = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=400.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        multi_person_mode="skip_if_multiple",
    )
    assert r_warp.applied is False and "MULTI_PERSON" in r_warp.reason
    assert np.array_equal(r_warp.images_rgb, frames)

    # 2. Still image (1f): still detects 2 people and fails closed!
    tr_still = analyze_video_track(frames[:1], fps=24.0, view_angle="auto", target_track=-1)
    assert tr_still.has_eligible_subject is False and tr_still.shots[0].person_count == 2

    # 3. Single-frame stray HOG false positive on a 20f single-person clip MUST NOT cause false multi-person!
    def _hog_left_plus_1f_noise(shot_u8, view_hint="auto"):
        nf = shot_u8.shape[0]
        obs = [[] for _ in range(nf)]
        for i in range(0, nf, 4):
            obs[i].append(
                tr_mod._PersonObs(
                    frame_idx=i,
                    bbox=(85.0, 35.0, 215.0, 300.0),
                    torso_xy=(152.0, 142.0),
                    anchor_type="thorax_midline",
                    px_per_mm=0.55,
                    yaw_rad=0.0,
                    confidence=0.72,
                    method="opencv_hog",
                )
            )
        obs[8].append(
            tr_mod._PersonObs(
                frame_idx=8,
                bbox=(440.0, 40.0, 520.0, 260.0),
                torso_xy=(480.0, 140.0),
                anchor_type="thorax_midline",
                px_per_mm=0.50,
                yaw_rad=0.0,
                confidence=0.55,
                method="opencv_hog",
            )
        )
        return (obs, 4)

    monkeypatch.setattr(tr_mod, "_detect_hog_people_shot", _hog_left_plus_1f_noise)
    tr_single = analyze_video_track(frames, fps=24.0, view_angle="auto", target_track=-1)
    assert tr_single.has_eligible_subject is True and tr_single.shots[0].person_count == 1

    # 4. R3 B2: Two close shoulder-to-shoulder HOG people BOTH inside ONE Haar track's distance threshold
    # (1-to-1 per-frame matching MUST NOT allow one Haar track to absorb both co-occurring HOG adults!)
    def _hog_two_close_inside_threshold(shot_u8, view_hint="auto"):
        nf = shot_u8.shape[0]
        obs = [[] for _ in range(nf)]
        for i in range(0, nf, 4):
            # Person #0 at x=152 (dist=2 px from Haar x=150), Person #1 at x=228 (dist=78 px <= 0.14*640=89.6 px!)
            obs[i].append(
                tr_mod._PersonObs(
                    frame_idx=i,
                    bbox=(95.0, 35.0, 210.0, 300.0),
                    torso_xy=(152.0, 142.0),
                    anchor_type="thorax_midline",
                    px_per_mm=0.55,
                    yaw_rad=0.0,
                    confidence=0.72,
                    method="opencv_hog",
                )
            )
            obs[i].append(
                tr_mod._PersonObs(
                    frame_idx=i,
                    bbox=(172.0, 35.0, 285.0, 300.0),
                    torso_xy=(228.0, 142.0),
                    anchor_type="thorax_midline",
                    px_per_mm=0.55,
                    yaw_rad=0.0,
                    confidence=0.72,
                    method="opencv_hog",
                )
            )
        return (obs, 4)

    monkeypatch.setattr(tr_mod, "_detect_hog_people_shot", _hog_two_close_inside_threshold)
    tr_close = analyze_video_track(frames, fps=24.0, view_angle="auto", target_track=-1)
    assert tr_close.has_eligible_subject is False
    assert tr_close.shots[0].person_count == 2
    assert "MULTI_PERSON" in tr_close.reason

    r_close = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=400.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        multi_person_mode="skip_if_multiple",
    )
    assert r_close.applied is False and "MULTI_PERSON" in r_close.reason
    assert np.array_equal(r_close.images_rgb, frames)

    # Still frame (1f) with two close HOG people inside one Haar threshold also fails closed!
    tr_close_1f = analyze_video_track(frames[:1], fps=24.0, view_angle="auto", target_track=-1)
    assert tr_close_1f.has_eligible_subject is False and tr_close_1f.shots[0].person_count == 2
