"""R1 audit regression tests for Lane 3 (warp: tps, bg_lock, still, pipeline, render)."""

from __future__ import annotations

import copy
import math
import time
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from natupy_comfy.advisor import AdvisorResult, ShotAdvice, neutral_advice
from natupy_comfy.perception.protocol import AlphaROI
from natupy_comfy.physics import MOVING_CONTROL_POINTS, simulate_from_activity
from natupy_comfy.temporal.pipeline import analyze_video_track
from natupy_comfy.warp import pipeline as warp_pipe
from natupy_comfy.warp.bg_lock import alpha_roi_to_full_mask, compute_bg_lock_from_alpha_roi
from natupy_comfy.warp.pipeline import warp_video_self_refine
from natupy_comfy.warp.still import warp_still_image_canvas
from natupy_comfy.warp.tps import _build_single_side_tps_basis, _project_3d_to_canonical_mm


def _coco17_front_person(cx: float = 192.0, cy: float = 190.0, scale: float = 0.85) -> tuple[np.ndarray, np.ndarray]:
    xy = np.zeros((17, 2), dtype=np.float32)
    cf = np.full(17, 0.92, dtype=np.float32)
    sh_y = cy - 50.0 * scale
    hy = cy + 110.0 * scale
    xy[0] = [cx, cy - 110.0 * scale]
    xy[1] = [cx + 12.0 * scale, cy - 120.0 * scale]
    xy[2] = [cx - 12.0 * scale, cy - 120.0 * scale]
    xy[3] = [cx + 24.0 * scale, cy - 115.0 * scale]
    xy[4] = [cx - 24.0 * scale, cy - 115.0 * scale]
    xy[5] = [cx + 55.0 * scale, sh_y]
    xy[6] = [cx - 55.0 * scale, sh_y]
    xy[7] = [cx + 75.0 * scale, sh_y + 60.0 * scale]
    xy[8] = [cx - 75.0 * scale, sh_y + 60.0 * scale]
    xy[9] = [cx + 80.0 * scale, sh_y + 120.0 * scale]
    xy[10] = [cx - 80.0 * scale, sh_y + 120.0 * scale]
    xy[11] = [cx + 40.0 * scale, hy]
    xy[12] = [cx - 40.0 * scale, hy]
    xy[13] = [cx + 40.0 * scale, hy + 80.0 * scale]
    xy[14] = [cx - 40.0 * scale, hy + 80.0 * scale]
    xy[15] = [cx + 40.0 * scale, hy + 150.0 * scale]
    xy[16] = [cx - 40.0 * scale, hy + 150.0 * scale]
    return xy, cf


def _coco17_to_openpose_entry(xy: np.ndarray, cf: np.ndarray) -> dict:
    flat: list[float] = []
    for i in range(17):
        flat.extend([float(xy[i, 0]), float(xy[i, 1]), float(cf[i])])
    return {"pose_keypoints_2d": flat}


def _make_pose_list(
    n: int,
    w: int = 384,
    h: int = 384,
    cx: float = 192.0,
    cy: float = 190.0,
    hop_amp: float = 12.0,
    *,
    scale: float = 0.85,
) -> list[dict]:
    out = []
    for f in range(n):
        dy = hop_amp * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))
        xy, cf = _coco17_front_person(cx=cx, cy=cy + dy, scale=scale)
        out.append({"canvas_width": w, "canvas_height": h, "people": [_coco17_to_openpose_entry(xy, cf)]})
    return out


def _draw_textured_person(canvas: np.ndarray, cx: float, cy: float, mask_out: np.ndarray | None = None, scale: float = 0.85) -> None:
    yy, xx = np.mgrid[0 : canvas.shape[0], 0 : canvas.shape[1]]
    ly = yy.astype(np.float32) - float(cy)
    lx = xx.astype(np.float32) - float(cx)
    tex_r = (145 + 55 * np.sin(lx * 0.22) * np.cos(ly * 0.19)).astype(np.uint8)
    tex_g = (110 + 45 * np.cos(lx * 0.17 + ly * 0.13)).astype(np.uint8)
    tex_b = (125 + 50 * np.sin((lx - ly) * 0.21)).astype(np.uint8)
    fg_mask = np.zeros(canvas.shape[:2], dtype=np.uint8)
    # Head, torso, hips covering bbox > 220px
    cv2.circle(fg_mask, (int(round(cx)), int(round(cy - 108 * scale))), int(round(34 * scale)), 1, -1)
    cv2.ellipse(
        fg_mask,
        (int(round(cx)), int(round(cy + 30 * scale))),
        (int(round(68 * scale)), int(round(125 * scale))),
        0,
        0,
        360,
        1,
        -1,
    )
    cv2.rectangle(
        fg_mask,
        (int(round(cx - 56 * scale)), int(round(cy - 65 * scale))),
        (int(round(cx + 56 * scale)), int(round(cy + 150 * scale))),
        1,
        -1,
    )
    sel = fg_mask > 0
    canvas[sel, 0] = tex_r[sel]
    canvas[sel, 1] = tex_g[sel]
    canvas[sel, 2] = tex_b[sel]
    if mask_out is not None:
        mask_out[sel] = 1.0


def _make_clip(n: int = 18, h: int = 384, w: int = 384, hop_amp: float = 12.0, cx: float = 192.0) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    frames = np.zeros((n, h, w, 3), dtype=np.uint8)
    masks = np.zeros((n, h, w), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    bg[..., 0] = (180 + 25 * np.sin(xx * 0.11)).astype(np.uint8)
    bg[..., 1] = (170 + 25 * np.cos(yy * 0.11)).astype(np.uint8)
    bg[..., 2] = (155 + 20 * np.sin((xx + yy) * 0.09)).astype(np.uint8)
    poses = _make_pose_list(n, w=w, h=h, cx=cx, cy=190.0, hop_amp=hop_amp)
    for f in range(n):
        dy = hop_amp * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))
        canvas = bg.copy()
        _draw_textured_person(canvas, cx, 190.0 + dy, masks[f])
        frames[f] = canvas
    return (frames.astype(np.float32) / 255.0, masks, poses)


def _make_two_person_clip(n: int = 18, h: int = 320, w: int = 560, hop_amp: float = 12.0) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    frames = np.zeros((n, h, w, 3), dtype=np.uint8)
    masks = np.zeros((n, h, w), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    bg[..., 0] = (185 + 20 * np.sin(xx * 0.10)).astype(np.uint8)
    bg[..., 1] = (175 + 20 * np.cos(yy * 0.10)).astype(np.uint8)
    bg[..., 2] = (160 + 18 * np.sin((xx + yy) * 0.08)).astype(np.uint8)
    poses = []
    for f in range(n):
        dy = hop_amp * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))
        canvas = bg.copy()
        _draw_textured_person(canvas, 140.0, 155.0 + dy, masks[f], scale=0.68)
        _draw_textured_person(canvas, 420.0, 155.0 + dy, masks[f], scale=0.68)
        frames[f] = canvas
        xy0, cf0 = _coco17_front_person(cx=140.0, cy=155.0 + dy, scale=0.68)
        xy1, cf1 = _coco17_front_person(cx=420.0, cy=155.0 + dy, scale=0.68)
        poses.append(
            {
                "canvas_width": w,
                "canvas_height": h,
                "people": [_coco17_to_openpose_entry(xy0, cf0), _coco17_to_openpose_entry(xy1, cf1)],
            }
        )
    return (frames.astype(np.float32) / 255.0, masks, poses)


def _make_two_shot_clip(n_per_shot: int = 12, h: int = 384, w: int = 384) -> tuple[np.ndarray, list[dict]]:
    n = n_per_shot * 2
    frames = np.zeros((n, h, w, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    bg0 = np.stack(
        [
            (40 + 25 * np.sin(xx * 0.12)).astype(np.uint8),
            (55 + 25 * np.cos(yy * 0.12)).astype(np.uint8),
            (75 + 20 * np.sin((xx + yy) * 0.08)).astype(np.uint8),
        ],
        axis=-1,
    )
    bg1 = np.stack(
        [
            (225 + 20 * np.cos(xx * 0.14)).astype(np.uint8),
            (205 + 20 * np.sin(yy * 0.14)).astype(np.uint8),
            (180 + 18 * np.cos((xx - yy) * 0.09)).astype(np.uint8),
        ],
        axis=-1,
    )
    poses = []
    for f in range(n):
        dy = 12.0 * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))
        if f < n_per_shot:
            canvas = bg0.copy()
            cx = 165.0
        else:
            canvas = bg1.copy()
            cx = 225.0
        _draw_textured_person(canvas, cx, 190.0 + dy)
        frames[f] = canvas
        xy, cf = _coco17_front_person(cx=cx, cy=190.0 + dy, scale=0.85)
        poses.append({"canvas_width": w, "canvas_height": h, "people": [_coco17_to_openpose_entry(xy, cf)]})
    return (frames.astype(np.float32) / 255.0, poses)


def _reference_tps_L_Eg(rest_side: dict[str, tuple[float, float, float]], yaw_rad: float, tilt_rad: float, grid_n: int = 44, reg_lambda: float = 1600.0):
    ctrl_pts = [_project_3d_to_canonical_mm(rest_side[k], yaw_rad, tilt_rad) for k in MOVING_CONTROL_POINTS]
    P = np.asarray(ctrl_pts, dtype=np.float64)
    m = P.shape[0]
    cu, cv = float(np.mean(P[:, 0])), float(np.mean(P[:, 1]))
    rx = max(0.5 * float(np.ptp(P[:, 0])) + 24.0, 44.0)
    ry = max(0.5 * float(np.ptp(P[:, 1])) + 44.0, 68.0)
    angles = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    ring = np.stack([cu + rx * 1.22 * np.cos(angles), cv + ry * 1.26 * np.sin(angles)], axis=1)
    u_min, u_max = cu - rx * 1.34, cu + rx * 1.34
    v_min, v_max = cv - ry * 1.36, cv + ry * 1.36
    corners = np.array([[u_min, v_min], [u_max, v_min], [u_min, v_max], [u_max, v_max]], dtype=np.float64)
    C = np.vstack([P, np.vstack([ring, corners])])
    n_ctrl = C.shape[0]
    diff = C[:, None, :] - C[None, :, :]
    r2 = np.sum(diff * diff, axis=2)
    K = 0.5 * r2 * np.log(np.maximum(r2, 1e-12))
    np.fill_diagonal(K, 0.0)
    K += reg_lambda * np.eye(n_ctrl, dtype=np.float64)
    Q = np.concatenate([np.ones((n_ctrl, 1), dtype=np.float64), C], axis=1)
    L = np.zeros((n_ctrl + 3, n_ctrl + 3), dtype=np.float64)
    L[:n_ctrl, :n_ctrl] = K
    L[:n_ctrl, n_ctrl:] = Q
    L[n_ctrl:, :n_ctrl] = Q.T
    us = np.linspace(u_min, u_max, grid_n, dtype=np.float64)
    vs = np.linspace(v_min, v_max, grid_n, dtype=np.float64)
    ug, vg = np.meshgrid(us, vs)
    G = np.stack([ug.ravel(), vg.ravel()], axis=1)
    gdiff = G[:, None, :] - C[None, :, :]
    gr2 = np.sum(gdiff * gdiff, axis=2)
    Kg = 0.5 * gr2 * np.log(np.maximum(gr2, 1e-12))
    Qg = np.concatenate([np.ones((G.shape[0], 1), dtype=np.float64), G], axis=1)
    Eg = np.concatenate([Kg, Qg], axis=1)
    return L, Eg, m, n_ctrl


def _make_hollow_torso_mask(h: int, w: int, cx: float = 192.0, cy: float = 190.0, scale: float = 0.85) -> np.ndarray:
    """Valid area_frac (~0.35-0.55) but 0.0 inside the entire COCO-17 torso core polygon (5,6,12,11)."""
    mask = np.zeros((h, w), dtype=np.float32)
    cv2.rectangle(mask, (int(cx - 110 * scale), int(cy - 140 * scale)), (int(cx + 110 * scale), int(cy + 165 * scale)), 1.0, -1)
    xy, _ = _coco17_front_person(cx=cx, cy=cy, scale=scale)
    poly = xy[[5, 6, 12, 11]].astype(np.int32)
    cv2.fillPoly(mask, [poly], 0.0)
    return mask


def test_tps_solve_identity_speed_and_fallback():
    sim = simulate_from_activity(volume_ml=400.0, condition="none", activity="jump_rope", frames=12, fps=24.0, confirm_adult_character=True)
    yaw = math.radians(22.0)
    tilt = math.radians(-10.0)
    L, Eg, m, n_ctrl = _reference_tps_L_Eg(sim.rest_L, yaw, tilt)
    assert L.shape == (35, 35)

    rhs = np.eye(n_ctrl + 3, m, dtype=np.float64)
    pinv9_sol = np.linalg.pinv(L, rcond=1e-9)[:, :m]
    pinv15_sol = np.linalg.pinv(L, rcond=1e-15)[:, :m]
    solve_sol = np.linalg.solve(L, rhs)
    # solve() satisfies L @ x = rhs to machine precision; old pinv(rcond=1e-9) truncated legitimate smallest singular value (~9e-7).
    assert float(np.max(np.abs(L @ solve_sol - rhs))) < 1e-12
    assert float(np.max(np.abs(L @ pinv9_sol - rhs))) > 1e-8
    assert float(np.max(np.abs(Eg @ solve_sol - Eg @ pinv15_sol))) < 1e-9
    assert float(np.max(np.abs(Eg @ solve_sol - Eg @ pinv9_sol))) < 2e-3

    tps_new = _build_single_side_tps_basis("L", sim.rest_L, yaw, tilt)
    ref_basis_15 = (Eg @ pinv15_sol).reshape(44, 44, m).astype(np.float32)
    ref_basis_9 = (Eg @ pinv9_sol).reshape(44, 44, m).astype(np.float32)
    assert float(np.max(np.abs(tps_new.basis - ref_basis_15))) < 1e-6

    # Benchmark 12x 35x35 linear solves (< 5 ms)
    t0 = time.perf_counter()
    for _ in range(12):
        _ = np.linalg.solve(L, rhs)
    solve_ms = (time.perf_counter() - t0) * 1000.0
    assert solve_ms < 5.0, f"12x 35x35 np.linalg.solve took {solve_ms:.3f} ms"

    # LinAlgError fallback must still produce exact pinv(rcond=1e-9) basis
    with patch("natupy_comfy.warp.tps.np.linalg.solve", side_effect=np.linalg.LinAlgError("singular")):
        tps_fb = _build_single_side_tps_basis("L", sim.rest_L, yaw, tilt)
    assert np.allclose(tps_fb.basis, ref_basis_9, atol=1e-6)


def test_bg_lock_mode_off_strictly_ignores_person_mask_video_and_still():
    frames, masks, poses = _make_clip(n=18)
    sim = simulate_from_activity(volume_ml=600.0, condition="none", activity="jump_rope", frames=12, fps=24.0, confirm_adult_character=True)
    bad_zero = np.zeros_like(masks)
    bad_nan = masks.copy()
    bad_nan[0, 100, 100] = np.nan

    # Video fresh track: off ignores zero & NaN person_mask
    for pm in (bad_zero, bad_nan):
        r = warp_video_self_refine(
            frames, fps=24.0, volume_ml=600.0, condition="none",
            confirm_adult_character=True, confirm_generated_or_cg=True,
            pose_keypoints=poses, person_mask=pm, bg_lock_mode="off", warp_mode="additive",
        )
        assert r.applied is True
        assert r.telemetry["bg_lock_applied"] is False
        assert r.telemetry["bg_lock_frames"] == 0
        assert r.telemetry["min_det_j"] >= 0.20

    # Video precomputed track with active mattes: off still disables bg_lock and ignores bad person_mask
    tr = analyze_video_track(frames, fps=24.0, pose_keypoints=poses, person_mask=masks, bg_lock_mode="external_only")
    assert tr.shots[0].matte_active is True
    for pm in (bad_zero, bad_nan):
        r_pre = warp_video_self_refine(
            frames, fps=24.0, volume_ml=600.0, condition="none",
            confirm_adult_character=True, confirm_generated_or_cg=True,
            track=tr, person_mask=pm, bg_lock_mode="off", warp_mode="additive",
        )
        assert r_pre.applied is True
        assert r_pre.telemetry["bg_lock_applied"] is False
        assert r_pre.telemetry["bg_lock_frames"] == 0

    # Still fresh & precomputed track: off ignores zero & NaN person_mask and precomputed person_mattes
    tr_still = analyze_video_track(frames[:1], fps=24.0, pose_keypoints=poses[:1], person_mask=masks[:1], bg_lock_mode="external_only")
    for use_tr in (None, tr_still):
        for pm in (bad_zero[:1], bad_nan[:1]):
            rs = warp_still_image_canvas(
                frames[:1], sim,
                confirm_adult_character=True, confirm_generated_or_cg=True,
                pose_keypoints=poses[:1], track=use_tr, person_mask=pm, bg_lock_mode="off",
            )
            assert rs.applied is True
            assert rs.telemetry["still_matte_source"] == "off"
            assert rs.telemetry["min_det_j"] >= 0.20


def test_still_replacement_matte_health_gate_fails_closed():
    frames, masks, poses = _make_clip(n=1)
    sim = simulate_from_activity(volume_ml=600.0, condition="none", activity="jump_rope", frames=10, fps=24.0, confirm_adult_character=True)
    tr_still = analyze_video_track(frames, fps=24.0, pose_keypoints=poses, person_mask=masks, bg_lock_mode="external_only")

    m_empty = np.zeros_like(masks)
    m_flood = np.ones_like(masks)
    m_nan = masks.copy()
    m_nan[0, 180, 192] = np.nan
    m_inf = masks.copy()
    m_inf[0, 180, 192] = np.inf
    m_ninf = masks.copy()
    m_ninf[0, 180, 192] = -np.inf
    m_hollow = _make_hollow_torso_mask(384, 384)[None, ...]

    for name, bad_m in (
        ("empty", m_empty),
        ("flood", m_flood),
        ("nan", m_nan),
        ("inf", m_inf),
        ("ninf", m_ninf),
        ("hollow", m_hollow),
    ):
        with patch("natupy_comfy.warp.still.cv2.inpaint") as mock_inp:
            rs = warp_still_image_canvas(
                frames, sim,
                confirm_adult_character=True, confirm_generated_or_cg=True,
                track=tr_still, person_mask=bad_m, bg_lock_mode="external_only",
            )
        assert rs.applied is False, f"{name} should fail closed"
        assert "SKIPPED_MATTE_COLLAPSE" in rs.reason, f"{name}: {rs.reason}"
        assert np.all(np.isfinite(rs.images_rgb)), f"{name} produced non-finite output"
        assert np.array_equal(rs.images_rgb, frames), f"{name} modified pixels"
        assert float(np.max(np.abs(rs.bust_mask))) == 0.0, f"{name} left non-zero bust_mask"
        mock_inp.assert_not_called()


def test_video_precomputed_replacement_matte_health_gate_and_bg_lock_nonfinite():
    frames, masks, poses = _make_clip(n=18)
    tr = analyze_video_track(frames, fps=24.0, pose_keypoints=poses, person_mask=masks, bg_lock_mode="external_only")

    m_nan = masks.copy()
    m_nan[4, 185, 192] = np.nan
    m_inf = masks.copy()
    m_inf[4, 185, 192] = np.inf
    m_hollow = np.repeat(_make_hollow_torso_mask(384, 384)[None, ...], 18, axis=0)

    for name, bad_m in (("nan", m_nan), ("inf", m_inf), ("hollow", m_hollow)):
        r = warp_video_self_refine(
            frames, fps=24.0, volume_ml=600.0, condition="none",
            confirm_adult_character=True, confirm_generated_or_cg=True,
            track=tr, person_mask=bad_m, bg_lock_mode="external_only", warp_mode="additive",
        )
        assert r.applied is False, f"{name} should fail closed"
        assert "SKIPPED_MATTE_COLLAPSE" in r.reason, f"{name}: {r.reason}"
        assert np.all(np.isfinite(r.images_rgb)), f"{name} produced non-finite pixels"
        assert np.array_equal(r.images_rgb, frames), f"{name} modified pixels"

    # Direct bg_lock non-finite safety
    roi_ok = AlphaROI(x0=0, y0=0, x1=64, y1=64, mask_f32=np.ones((64, 64), dtype=np.float32))
    roi_ok.mask_f32[10, 10] = np.nan
    keep = compute_bg_lock_from_alpha_roi(roi_ok, 0, 0, 64, 64, 0.0)
    assert np.all(np.isfinite(keep)) and float(np.max(np.abs(keep))) == 0.0
    full_m = alpha_roi_to_full_mask(roi_ok, 64, 64)
    assert np.all(np.isfinite(full_m)) and float(np.max(np.abs(full_m))) == 0.0

    roi_fin = AlphaROI(x0=0, y0=0, x1=64, y1=64, mask_f32=np.ones((64, 64), dtype=np.float32))
    dx_bad = np.full((64, 64), np.nan, dtype=np.float32)
    dy_bad = np.zeros((64, 64), dtype=np.float32)
    keep2 = compute_bg_lock_from_alpha_roi(roi_fin, 0, 0, 64, 64, 0.0, dx_roi=dx_bad, dy_roi=dy_bad)
    assert np.all(np.isfinite(keep2))
    native_bad = np.ones((64, 64), dtype=np.float32)
    native_bad[5, 5] = np.nan
    keep3 = compute_bg_lock_from_alpha_roi(roi_fin, 0, 0, 64, 64, 0.0, native_mask_roi=native_bad)
    assert np.all(np.isfinite(keep3)) and float(np.max(np.abs(keep3))) == 0.0


def test_exact_native_resolution_external_mask_exclusion_1px_hole():
    frames, masks, poses = _make_clip(n=18, h=384, w=384, hop_amp=14.0)
    # Punch a single 1-pixel zero hole inside the high-displacement chest region (bbox > 220px > 192px)
    hole_yx = (205, 192)
    masks_hole = masks.copy()
    masks_hole[:, hole_yx[0], hole_yx[1]] = 0.0
    # Verify hole is strictly surrounded by foreground 1.0
    assert masks_hole[0, hole_yx[0] - 1, hole_yx[1]] == 1.0
    assert masks_hole[0, hole_yx[0] + 1, hole_yx[1]] == 1.0

    # Precomputed track with deliberately downsampled legacy AlphaROI (no is_external)
    tr = analyze_video_track(frames, fps=24.0, pose_keypoints=poses, person_mask=masks, bg_lock_mode="external_only")
    for lt, pm_roi in enumerate(tr.shots[0].person_mattes):
        assert pm_roi is not None
        sm = cv2.resize(pm_roi.mask_f32, (64, 64), interpolation=cv2.INTER_AREA)
        tr.shots[0].person_mattes[lt] = AlphaROI(x0=pm_roi.x0, y0=pm_roi.y0, x1=pm_roi.x1, y1=pm_roi.y1, mask_f32=sm)

    r = warp_video_self_refine(
        frames, fps=24.0, volume_ml=650.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr, person_mask=masks_hole, bg_lock_mode="external_only", warp_mode="additive",
    )
    assert r.applied is True
    assert r.telemetry["bg_lock_applied"] is True
    assert r.telemetry["min_det_j"] >= 0.20

    outside = masks_hole <= 0.0
    assert np.array_equal(r.images_rgb[outside], frames[outside])
    assert np.all(r.bust_mask[outside] == 0.0)
    assert np.array_equal(r.images_rgb[:, hole_yx[0], hole_yx[1], :], frames[:, hole_yx[0], hole_yx[1], :])
    assert np.all(r.bust_mask[:, hole_yx[0], hole_yx[1]] == 0.0)
    assert float(np.max(np.abs(r.images_rgb - frames))) > 0.02

    # Direct native external AlphaROI unit check
    ext_m = np.ones((240, 240), dtype=np.float32)
    ext_m[120, 120] = 0.0
    try:
        ext_roi = AlphaROI(x0=0, y0=0, x1=240, y1=240, mask_f32=ext_m, is_external=True)
    except TypeError:
        ext_roi = AlphaROI(x0=0, y0=0, x1=240, y1=240, mask_f32=ext_m)
        setattr(ext_roi, "is_external", True)
    keep = compute_bg_lock_from_alpha_roi(ext_roi, 0, 0, 240, 240, 0.0)
    assert keep[120, 120] == 0.0
    assert keep[40, 40] > 0.99


def test_per_track_volumes_canonical_track_id_no_minus_one_coercion():
    frames, _, poses = _make_two_person_clip(n=18)
    tr_base = analyze_video_track(
        frames, fps=24.0, pose_keypoints=poses, bg_lock_mode="off", analyze_all_people=True
    )
    assert len(tr_base.shots[0].sub_tracks) == 2

    # Case A: sub_track 0 has selected_track=-1 but canonical track_id=0; sub_track 1 has canonical track_id=1 -> 0 mL
    tr_a = copy.deepcopy(tr_base)
    tr_a.shots[0].sub_tracks[0].selected_track = -1
    setattr(tr_a.shots[0].sub_tracks[0], "track_id", 0)
    tr_a.shots[0].sub_tracks[1].selected_track = 1
    setattr(tr_a.shots[0].sub_tracks[1], "track_id", 1)
    r_a = warp_video_self_refine(
        frames, fps=24.0, volume_ml=400.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_a, bg_lock_mode="off", warp_mode="additive",
        multi_person_mode="all_confirmed_adults",
        per_track_volumes_json='{"0": 650, "1": 0}',
    )
    assert r_a.applied is True
    assert float(np.max(np.abs(r_a.images_rgb[:, :, :280, :] - frames[:, :, :280, :]))) > 0.02
    assert np.array_equal(r_a.images_rgb[:, :, 280:, :], frames[:, :, 280:, :])
    pt_a = {p["track_id"]: p for p in r_a.telemetry["shots"][0]["persons"]}
    assert pt_a[0]["applied"] is True and pt_a[0]["volume_ml"] == 650.0
    assert pt_a[1]["applied"] is False and pt_a[1]["reason"] == "SKIPPED_ZERO_VOLUME"

    # Case B: sub_track 0 has track_id=-1 and selected_track=-1 -> MUST NOT coerce -1 to 0!
    tr_b = copy.deepcopy(tr_base)
    tr_b.shots[0].sub_tracks[0].selected_track = -1
    setattr(tr_b.shots[0].sub_tracks[0], "track_id", -1)
    tr_b.shots[0].sub_tracks[1].selected_track = 1
    setattr(tr_b.shots[0].sub_tracks[1], "track_id", 1)
    r_b = warp_video_self_refine(
        frames, fps=24.0, volume_ml=400.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_b, bg_lock_mode="off", warp_mode="additive",
        multi_person_mode="all_confirmed_adults",
        per_track_volumes_json='{"0": 650, "1": 0}',
    )
    assert r_b.applied is False
    assert np.array_equal(r_b.images_rgb, frames)
    pt_b = {p["track_id"]: p for p in r_b.telemetry["shots"][0]["persons"]}
    assert pt_b[-1]["applied"] is False and pt_b[-1]["reason"] == "SKIPPED_MISSING_CANONICAL_TRACK_ID"
    assert pt_b[1]["applied"] is False and pt_b[1]["reason"] == "SKIPPED_ZERO_VOLUME"

    # Case C: sub_track 0 = 0 mL (0 changed pixels on left half), sub_track 1 = 650 mL (warped on right half)
    tr_c = copy.deepcopy(tr_base)
    setattr(tr_c.shots[0].sub_tracks[0], "track_id", 0)
    setattr(tr_c.shots[0].sub_tracks[1], "track_id", 1)
    r_c = warp_video_self_refine(
        frames, fps=24.0, volume_ml=400.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_c, bg_lock_mode="off", warp_mode="additive",
        multi_person_mode="all_confirmed_adults",
        per_track_volumes_json='{"0": 0, "1": 650}',
    )
    assert r_c.applied is True
    assert np.array_equal(r_c.images_rgb[:, :, :280, :], frames[:, :, :280, :])
    assert float(np.max(np.abs(r_c.images_rgb[:, :, 280:, :] - frames[:, :, 280:, :]))) > 0.02


def test_internal_analyze_video_track_passes_sparse_occlusion():
    frames, _, poses = _make_clip(n=12)
    frames2, _, poses2 = _make_two_person_clip(n=12)
    occ = np.zeros((12, 384, 384), dtype=np.float32)

    seen_sparse: list[bool | None] = []
    real_fn = warp_pipe.analyze_video_track

    def _spy(*args, **kwargs):
        seen_sparse.append(kwargs.get("sparse_occlusion"))
        return real_fn(*args, **kwargs)

    with patch("natupy_comfy.warp.pipeline.analyze_video_track", side_effect=_spy):
        # 1) Fresh track without occlusion_mask -> sparse_occlusion=True
        warp_video_self_refine(
            frames, fps=24.0, volume_ml=400.0, condition="none",
            confirm_adult_character=True, confirm_generated_or_cg=True,
            pose_keypoints=poses, bg_lock_mode="off",
        )
        # 2) Fresh track with occlusion_mask -> sparse_occlusion=False
        warp_video_self_refine(
            frames, fps=24.0, volume_ml=400.0, condition="none",
            confirm_adult_character=True, confirm_generated_or_cg=True,
            pose_keypoints=poses, occlusion_mask=occ, bg_lock_mode="off",
        )
        # 3) _validate_or_retrack_target (target_track mismatch) -> sparse_occlusion=True
        tr_t0 = real_fn(frames2, fps=24.0, pose_keypoints=poses2, target_track=0, bg_lock_mode="off")
        warp_video_self_refine(
            frames2, fps=24.0, volume_ml=400.0, condition="none",
            confirm_adult_character=True, confirm_generated_or_cg=True,
            track=tr_t0, pose_keypoints=poses2, target_track=1, bg_lock_mode="off",
        )
        # 4) needs_retrack_all (person_count > 1 and no sub_tracks) -> sparse_occlusion=True
        warp_video_self_refine(
            frames2, fps=24.0, volume_ml=400.0, condition="none",
            confirm_adult_character=True, confirm_generated_or_cg=True,
            track=tr_t0, pose_keypoints=poses2, multi_person_mode="all_confirmed_adults", bg_lock_mode="off",
        )

    assert seen_sparse == [True, False, True, True]


def test_strict_advisor_coverage_after_retrack_and_nonstrict_isolation():
    frames2s, poses2s = _make_two_shot_clip(n_per_shot=12)
    tr2s = analyze_video_track(frames2s, fps=24.0, pose_keypoints=poses2s, bg_lock_mode="off")
    assert len(tr2s.shots) == 2 and all(s.eligible for s in tr2s.shots)

    # 1) Strict empty per_shot (e.g. SKIPPED_UPSTREAM_INELIGIBLE_TRACK) MUST hard fail closed
    adv_empty = neutral_advice("SKIPPED_UPSTREAM_INELIGIBLE_TRACK", safety_strict=True)
    r_empty = warp_video_self_refine(
        frames2s, fps=24.0, volume_ml=600.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr2s, advisor_result=adv_empty, bg_lock_mode="off", warp_mode="additive",
    )
    assert r_empty.applied is False
    assert "ADVISOR_STRICT_COVERAGE_INCOMPLETE" in r_empty.reason
    assert np.array_equal(r_empty.images_rgb, frames2s)

    # 2) Strict DISABLED neutral advice MUST remain a no-op
    adv_dis = neutral_advice("DISABLED", safety_strict=True)
    r_dis = warp_video_self_refine(
        frames2s, fps=24.0, volume_ml=600.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr2s, advisor_result=adv_dis, bg_lock_mode="off", warp_mode="additive",
    )
    assert r_dis.applied is True

    # 3) Strict missing shot 1 -> hard fail closed
    sa0 = ShotAdvice(shot_idx=0, start=0, end=12, available=True, status="OK_SYSTEMONE", allow=True)
    adv_partial = AdvisorResult(available=True, status="OK_SYSTEMONE", allow=True, per_shot={0: sa0}, safety_strict=True)
    r_part = warp_video_self_refine(
        frames2s, fps=24.0, volume_ml=600.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr2s, advisor_result=adv_partial, bg_lock_mode="off", warp_mode="additive",
    )
    assert r_part.applied is False and "ADVISOR_STRICT_COVERAGE_INCOMPLETE" in r_part.reason
    assert np.array_equal(r_part.images_rgb, frames2s)

    # 4) Strict bounds mismatch -> hard fail closed
    sa0_bad = ShotAdvice(shot_idx=0, start=0, end=10, available=True, status="OK_SYSTEMONE", allow=True)
    sa1_ok = ShotAdvice(shot_idx=1, start=12, end=24, available=True, status="OK_SYSTEMONE", allow=True)
    setattr(sa0_bad, "start_frame", 0)
    setattr(sa0_bad, "end_frame", 10)
    adv_bounds = AdvisorResult(available=True, status="OK_SYSTEMONE", allow=True, per_shot={0: sa0_bad, 1: sa1_ok}, safety_strict=True)
    r_bounds = warp_video_self_refine(
        frames2s, fps=24.0, volume_ml=600.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr2s, advisor_result=adv_bounds, bg_lock_mode="off", warp_mode="additive",
    )
    assert r_bounds.applied is False and "ADVISOR_STRICT_COVERAGE_INCOMPLETE" in r_bounds.reason

    # 5) Strict track coverage mismatch AFTER internal needs_retrack_all
    frames2p, _, poses2p = _make_two_person_clip(n=12)
    tr_t0 = analyze_video_track(frames2p, fps=24.0, pose_keypoints=poses2p, target_track=0, bg_lock_mode="off")
    sa_only0 = ShotAdvice(shot_idx=0, start=0, end=12, available=True, status="OK_SYSTEMONE", allow=True)
    setattr(sa_only0, "inspected_track_ids", (0,))
    setattr(sa_only0, "person_count", 1)
    adv_only0 = AdvisorResult(available=True, status="OK_SYSTEMONE", allow=True, per_shot={0: sa_only0}, safety_strict=True)
    r_retrack_miss = warp_video_self_refine(
        frames2p, fps=24.0, volume_ml=600.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_t0, pose_keypoints=poses2p, multi_person_mode="all_confirmed_adults",
        advisor_result=adv_only0, bg_lock_mode="off", warp_mode="additive",
    )
    assert r_retrack_miss.applied is False and "ADVISOR_STRICT_COVERAGE_INCOMPLETE" in r_retrack_miss.reason
    assert np.array_equal(r_retrack_miss.images_rgb, frames2p)

    # Retracking without temporal evidence (empty inspected_frames & inspected_subject_frames) -> fail closed (R4 P0-2)
    sa_no_temporal = ShotAdvice(shot_idx=0, start=0, end=12, available=True, status="OK_SYSTEMONE", allow=True)
    setattr(sa_no_temporal, "inspected_track_ids", (0, 1))
    setattr(sa_no_temporal, "person_count", 2)
    adv_no_temporal = AdvisorResult(
        available=True, status="OK_SYSTEMONE", allow=True, per_shot={0: sa_no_temporal}, safety_strict=True
    )
    r_retrack_no_temp = warp_video_self_refine(
        frames2p, fps=24.0, volume_ml=600.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_t0, pose_keypoints=poses2p, multi_person_mode="all_confirmed_adults",
        advisor_result=adv_no_temporal, bg_lock_mode="off", warp_mode="additive",
    )
    assert r_retrack_no_temp.applied is False and "ADVISOR_STRICT_COVERAGE_INCOMPLETE" in r_retrack_no_temp.reason
    assert np.array_equal(r_retrack_no_temp.images_rgb, frames2p)

    # Full track + temporal coverage -> applies cleanly
    sa_both = ShotAdvice(
        shot_idx=0,
        start=0,
        end=12,
        available=True,
        status="OK_SYSTEMONE",
        allow=True,
        inspected_frames=(0, 3, 6, 9, 11),
        inspected_subject_frames=((0, (0, 6, 11)), (1, (0, 6, 11))),
    )
    setattr(sa_both, "inspected_track_ids", (0, 1))
    setattr(sa_both, "person_count", 2)
    adv_both = AdvisorResult(available=True, status="OK_SYSTEMONE", allow=True, per_shot={0: sa_both}, safety_strict=True)
    r_retrack_ok = warp_video_self_refine(
        frames2p, fps=24.0, volume_ml=600.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_t0, pose_keypoints=poses2p, multi_person_mode="all_confirmed_adults",
        advisor_result=adv_both, bg_lock_mode="off", warp_mode="additive",
    )
    assert r_retrack_ok.applied is True

    # Whole-shot union marker (-1,) with temporal frames and person_count >= shot.person_count -> applies cleanly
    sa_union = ShotAdvice(
        shot_idx=0,
        start=0,
        end=12,
        available=True,
        status="OK_SYSTEMONE",
        allow=True,
        inspected_frames=(0, 3, 6, 9, 11),
    )
    setattr(sa_union, "inspected_track_ids", (-1,))
    setattr(sa_union, "person_count", 2)
    adv_union = AdvisorResult(available=True, status="OK_SYSTEMONE", allow=True, per_shot={0: sa_union}, safety_strict=True)
    r_union_ok = warp_video_self_refine(
        frames2p, fps=24.0, volume_ml=600.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_t0, pose_keypoints=poses2p, multi_person_mode="all_confirmed_adults",
        advisor_result=adv_union, bg_lock_mode="off", warp_mode="additive",
    )
    assert r_union_ok.applied is True

    # 6) Strict per-shot armor veto on shot 0 still lets allowed shot 1 render
    sa0_veto = ShotAdvice(shot_idx=0, start=0, end=12, available=True, status="VETOED", allow=False, veto_reason="ADVISOR_VETO_RIGID_ARMOR_OR_HEAVY_COAT")
    sa1_pass = ShotAdvice(
        shot_idx=1,
        start=12,
        end=24,
        available=True,
        status="OK_SYSTEMONE",
        allow=True,
        inspected_frames=(12, 16, 18, 20, 23),
        inspected_subject_frames=((0, (12, 18, 23)),),
        inspected_track_ids=(0,),
    )
    adv_s0_veto = AdvisorResult(available=True, status="OK_SYSTEMONE", allow=True, per_shot={0: sa0_veto, 1: sa1_pass}, safety_strict=True)
    r_s0_veto = warp_video_self_refine(
        frames2s, fps=24.0, volume_ml=600.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr2s, advisor_result=adv_s0_veto, bg_lock_mode="off", warp_mode="additive",
    )
    assert r_s0_veto.applied is True
    assert np.array_equal(r_s0_veto.images_rgb[:12], frames2s[:12])
    assert float(np.max(np.abs(r_s0_veto.images_rgb[12:] - frames2s[12:]))) > 0.02

    # 7) Non-strict global veto blocks whole clip
    adv_g_veto = AdvisorResult(available=True, status="VETOED", allow=False, veto_reason="ADVISOR_SAFETY_VETO", safety_strict=False)
    r_gv = warp_video_self_refine(
        frames2s, fps=24.0, volume_ml=600.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr2s, advisor_result=adv_g_veto, bg_lock_mode="off", warp_mode="additive",
    )
    assert r_gv.applied is False and "SKIPPED_BY_ADVISOR" in r_gv.reason

    # 8) Non-strict budget overflow: shot 1 NOT in per_shot MUST NOT inherit shot 0's sports/strength_cap!
    sa0_cap = ShotAdvice(
        shot_idx=0, start=0, end=12, available=True, status="OK_SYSTEMONE",
        allow=True, max_condition_mobility="sports", strength_cap=0.2, cautious_occlusion=True,
    )
    adv_nonstrict = AdvisorResult(
        available=True, status="OK_SYSTEMONE", allow=True,
        max_condition_mobility="sports", strength_cap=0.2, cautious_occlusion=True,
        per_shot={0: sa0_cap}, safety_strict=False,
    )
    r_base = warp_video_self_refine(
        frames2s, fps=24.0, volume_ml=600.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr2s, bg_lock_mode="off", warp_mode="additive",
    )
    r_ns = warp_video_self_refine(
        frames2s, fps=24.0, volume_ml=600.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr2s, advisor_result=adv_nonstrict, bg_lock_mode="off", warp_mode="additive",
    )
    assert r_ns.applied is True
    # Shot 0 MUST be capped by sa0_cap
    assert r_ns.telemetry["shots"][0]["persons"][0]["condition"] == "sports"
    assert r_ns.telemetry["shots"][0]["max_disp_px"] < r_base.telemetry["shots"][0]["max_disp_px"] * 0.35
    # Shot 1 MUST NOT inherit shot 0's sports or 0.2 strength_cap!
    assert r_ns.telemetry["shots"][1]["persons"][0]["condition"] == "none"
    assert r_ns.telemetry["shots"][1]["max_disp_px"] == pytest.approx(r_base.telemetry["shots"][1]["max_disp_px"], rel=1e-2)
    assert np.array_equal(r_ns.images_rgb[12:], r_base.images_rgb[12:])
