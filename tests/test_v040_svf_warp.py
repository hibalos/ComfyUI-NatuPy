"""Comprehensive ComfyUI-NatuPy v0.4.0 acceptance test suite.

Covers all Opus + Astra + Carbon v0.4.0 criteria:
1. Continuous yaw sweep (±100 deg, 0.1 deg & 1 deg steps) + end-to-end turning clip (`unified_3d_svf`, zero pop).
2. Rendered N3 monotonicity (100..984.55 mL at 0 & 90 deg), low-amp gain (1.0 ± 0.12 at 0/45/90 deg),
   condition ordering (sports < bra < bikini < none at 0 & 90 deg), softness & damping ordering.
3. Anatomical ribcage bounds (collar & frontal/posterior sleeve < 1.0 mm) + AST/source static iron-rule audit.
4. Exact zero-motion identity & SVF diffeomorphism invariants (φ⁻¹(φ(x)) ≈ x, monotonic soft-knee up to 10x).
5. Synthetic checkerboard directional strain & latent_mask coverage, Tier-1 moving-camera ShotCleanPlate,
   Tier-2 eroded pull-push plate, and still-canvas I2V unity with 1-px exclusion holes.
6. Real O1_side end-to-end acceptance (volumes, conditions, far wall, outside_mask==0, float64 detJ>=0.20,
   smooth convex upper contour on f=10 & f=81, zero PyTorch, fast pure-CPU SVF latency).
"""

from __future__ import annotations

import ast
import math
import os
import re
import sys
import time
from dataclasses import replace as dc_replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from natupy_comfy import cli, tracker, warp
from natupy_comfy.perception.protocol import AlphaROI, FramePerception, PersonPerception
from natupy_comfy.physics import MOVING_CONTROL_POINTS, simulate_from_activity
from natupy_comfy.warp.bg_lock import alpha_roi_to_full_mask
from natupy_comfy.warp.clean_plate import (
    ShotCleanPlate,
    build_eroded_pull_push_plate,
    build_shot_clean_plate,
    resolve_clean_plate_roi,
)
from natupy_comfy.warp.jacobian import compute_pixel_det_j_min
from natupy_comfy.warp.render import _finalize_and_remap_roi, _sample_svf_field_to_roi
from natupy_comfy.warp.still import warp_still_image_canvas
from natupy_comfy.warp.surface3d import (
    Surface3DGeometryCache,
    _get_canonical_grid,
    build_3d_svf_field,
)
from natupy_comfy.warp.svf import SVFMetrics, integrate_svf
from natupy_comfy.warp.tps import (
    _project_n3_apex_xy,
    _side_visibility_weights_for_yaw,
    compute_frontal_x_scale,
    evaluate_rendered_n3_lobes,
    get_canonical_rest,
    project_primary_n3_lobe_xy,
    select_primary_n3_side,
    solve_rendered_n3_displacement,
)

SMOKE_VIDEO = os.environ.get("NATUPY_SMOKE_VIDEO", "").strip()
HAS_REAL_O1 = bool(SMOKE_VIDEO and Path(SMOKE_VIDEO).is_file())
REPO_ROOT = Path(__file__).resolve().parent.parent
WARP_PKG_DIR = REPO_ROOT / "natupy_comfy" / "warp"


def _disp_m_to_mm(disp_m: dict[str, tuple[float, float, float]]) -> dict[str, tuple[float, float, float]]:
    return {
        k: (float(disp_m[k][0]) * 1000.0, float(disp_m[k][1]) * 1000.0, float(disp_m[k][2]) * 1000.0)
        for k in MOVING_CONTROL_POINTS
    }


def _const_disp_mm(dx: float, dy: float, dz: float) -> dict[str, tuple[float, float, float]]:
    return {k: (float(dx), float(dy), float(dz)) for k in MOVING_CONTROL_POINTS}


def _make_coco17_pose(
    cx: float,
    cy: float,
    *,
    scale: float = 0.85,
    yaw_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    xy = np.zeros((17, 2), dtype=np.float32)
    cf = np.full(17, 0.92, dtype=np.float32)
    c_yaw = max(0.18, abs(math.cos(math.radians(yaw_deg))))
    s_yaw = math.sin(math.radians(yaw_deg))
    sh_y = cy - 55.0 * scale
    hy = cy + 125.0 * scale
    sh_half = 62.0 * scale * c_yaw
    hip_half = 42.0 * scale * c_yaw
    nose_dx = 26.0 * scale * s_yaw
    xy[0] = [cx + nose_dx, sh_y - 75.0 * scale]
    xy[1] = [cx + nose_dx + 10.0 * scale * c_yaw, sh_y - 84.0 * scale]
    xy[2] = [cx + nose_dx - 10.0 * scale * c_yaw, sh_y - 84.0 * scale]
    xy[3] = [cx + 22.0 * scale * c_yaw, sh_y - 78.0 * scale]
    xy[4] = [cx - 22.0 * scale * c_yaw, sh_y - 78.0 * scale]
    xy[5] = [cx + sh_half, sh_y]
    xy[6] = [cx - sh_half, sh_y]
    xy[7] = [cx + sh_half + 20.0 * scale * c_yaw, sh_y + 70.0 * scale]
    xy[8] = [cx - sh_half - 20.0 * scale * c_yaw, sh_y + 70.0 * scale]
    xy[9] = [cx + sh_half + 26.0 * scale * c_yaw, sh_y + 135.0 * scale]
    xy[10] = [cx - sh_half - 26.0 * scale * c_yaw, sh_y + 135.0 * scale]
    xy[11] = [cx + hip_half, hy]
    xy[12] = [cx - hip_half, hy]
    xy[13] = [cx + hip_half, hy + 80.0 * scale]
    xy[14] = [cx - hip_half, hy + 80.0 * scale]
    xy[15] = [cx + hip_half, hy + 150.0 * scale]
    xy[16] = [cx - hip_half, hy + 150.0 * scale]
    return xy, cf


def _pose_to_openpose(xy: np.ndarray, cf: np.ndarray, w: int, h: int) -> dict:
    flat: list[float] = []
    for i in range(17):
        flat.extend([float(xy[i, 0]), float(xy[i, 1]), float(cf[i])])
    return {"canvas_width": w, "canvas_height": h, "people": [{"pose_keypoints_2d": flat}]}


def _make_textured_person_clip(
    n: int = 24,
    h: int = 384,
    w: int = 384,
    *,
    hop_amp: float = 16.0,
    yaw_deg_series: np.ndarray | None = None,
    checkerboard: bool = False,
    seed: int = 404,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    if checkerboard:
        bg = np.full((h, w, 3), (32, 46, 72), dtype=np.uint8)
    else:
        bg = np.stack(
            [
                np.clip(120 + 28 * np.sin(xx * 0.09) + rng.integers(-6, 7, size=(h, w)), 40, 220).astype(np.uint8),
                np.clip(135 + 24 * np.cos(yy * 0.09) + rng.integers(-6, 7, size=(h, w)), 40, 220).astype(np.uint8),
                np.clip(150 + 22 * np.sin((xx + yy) * 0.07) + rng.integers(-6, 7, size=(h, w)), 40, 220).astype(np.uint8),
            ],
            axis=-1,
        )

    frames = np.empty((n, h, w, 3), dtype=np.uint8)
    masks = np.zeros((n, h, w), dtype=np.float32)
    poses: list[dict] = []
    yaws = np.zeros(n, dtype=np.float64) if yaw_deg_series is None else np.asarray(yaw_deg_series, dtype=np.float64)

    for f in range(n):
        dy = hop_amp * math.sin(2.0 * math.pi * 2.0 * (f / 24.0)) if hop_amp > 0.0 else 0.0
        cx, cy = w * 0.5, h * 0.5 + dy
        y_deg = float(yaws[f])
        xy, cf = _make_coco17_pose(cx, cy, scale=0.85, yaw_deg=y_deg)
        poses.append(_pose_to_openpose(xy, cf, w, h))

        fr = bg.copy()
        fg = np.zeros((h, w), dtype=np.uint8)
        rx_torso = int(round(64.0 * max(0.55, abs(math.cos(math.radians(y_deg))))))
        cv2.circle(fg, (int(round(cx)), int(round(cy - 105))), 28, 1, -1)
        cv2.ellipse(fg, (int(round(cx)), int(round(cy + 20))), (rx_torso, 118), 0, 0, 360, 1, -1)
        # Forward bust silhouette protrusion smoothly scaled by |sin(yaw)|
        s_y = math.sin(math.radians(y_deg))
        if abs(s_y) > 0.05:
            bx = int(round(cx + s_y * 74.0))
            by = int(round(cy - 10.0))
            cv2.ellipse(fg, (bx, by), (36, 20), 0, 0, 360, 1, -1)

        m = fg > 0
        if checkerboard:
            tile = (((xx - int(round(cx))) // 8) + ((yy - int(round(cy))) // 8)) & 1
            fr[m] = np.where(
                tile[m, None] == 0,
                np.array([235, 225, 210], dtype=np.uint8),
                np.array([45, 75, 165], dtype=np.uint8),
            )
        else:
            tex = np.clip(145 + 55 * np.sin((xx - cx) * 0.22) * np.cos((yy - cy) * 0.22), 35, 240).astype(np.uint8)
            fr[m] = np.stack([tex[m], np.clip(tex[m] // 2 + 35, 0, 255).astype(np.uint8), tex[m]], axis=-1)
        frames[f] = fr
        masks[f] = fg.astype(np.float32)

    return frames, masks, poses


def _mark_internal_mattes(tr: tracker.TrackAnalysisResult) -> None:
    """Mark track AlphaROIs as internal (non-external) so auto bg_lock exercises unified_3d_svf."""
    for s in tr.shots:
        if s.person_mattes:
            s.person_mattes = [
                dc_replace(m, is_external=False) if m is not None else None for m in s.person_mattes
            ]
        s.matte_active = True


# =============================================================================
# Test 1 — Continuous Yaw Sweep (±100 deg, 0.1 deg & 1 deg steps) + Turning Clip
# =============================================================================


def test_v040_continuous_yaw_sweep_zero_discontinuity():
    """Verify build_3d_svf_field is C1-smooth across ±100 deg with max Δfield / 0.1 deg <= 0.50 mm."""
    sim_bra = simulate_from_activity(534.21, "bra", "jump_rope", frames=24, fps=24.0, confirm_adult_character=True)
    sim_bik = simulate_from_activity(534.21, "bikini", "jump_rope", frames=24, fps=24.0, confirm_adult_character=True)

    def _peak_disp(sim_obj):
        pt = int(
            np.argmax(
                [
                    abs(sim_obj.displacements_L[t]["N3"][1]) + abs(sim_obj.displacements_R[t]["N3"][1])
                    for t in range(sim_obj.frames)
                ]
            )
        )
        return (_disp_m_to_mm(sim_obj.displacements_L[pt]), _disp_m_to_mm(sim_obj.displacements_R[pt]))

    bra_L, bra_R = _peak_disp(sim_bra)
    bik_L, bik_R = _peak_disp(sim_bik)
    vert20 = _const_disp_mm(0.0, 20.0, 0.0)

    cases = (
        ("534_bra", bra_L, bra_R),
        ("534_bikini", bik_L, bik_R),
        ("20mm_vert", vert20, vert20),
    )

    # 1) Full ±100 deg 1-degree sweep (201 angles) for every standard amplitude
    for name, dL, dR in cases:
        prev = None
        max_step_1deg = 0.0
        for deg in range(-100, 101, 1):
            res = build_3d_svf_field(dL, dR, math.radians(float(deg)), 0.0, compute_latent=False)
            assert np.all(np.isfinite(res.du_inv_mm)) and np.all(np.isfinite(res.dv_inv_mm))
            assert res.svf_metrics.min_det_j >= 0.25, f"{name} detJ collapsed at {deg} deg: {res.svf_metrics.min_det_j}"
            if prev is not None:
                step = float(
                    np.max(np.hypot(res.du_inv_mm - prev.du_inv_mm, res.dv_inv_mm - prev.dv_inv_mm))
                )
                max_step_1deg = max(max_step_1deg, step)
            prev = res
        assert max_step_1deg <= 5.0, f"{name}: 1-deg yaw step {max_step_1deg:.3f} mm exceeds 5.0 mm"

    # 2) Fine 0.1-degree seam checks across all legacy discontinuities (±45, ±48, ±60, ±70, ±90 deg)
    seam_pairs = (
        (44.9, 45.0),
        (-45.0, -44.9),
        (47.9, 48.0),
        (-48.0, -47.9),
        (59.9, 60.0),
        (-60.0, -59.9),
        (69.9, 70.0),
        (-70.0, -69.9),
        (89.9, 90.0),
        (-90.0, -89.9),
    )
    for name, dL, dR in cases:
        for a_deg, b_deg in seam_pairs:
            ra = build_3d_svf_field(dL, dR, math.radians(a_deg), 0.0, compute_latent=False)
            rb = build_3d_svf_field(dL, dR, math.radians(b_deg), 0.0, compute_latent=False)
            step_mm = float(np.max(np.hypot(ra.du_inv_mm - rb.du_inv_mm, ra.dv_inv_mm - rb.dv_inv_mm)))
            sup_step = float(np.max(np.abs(ra.support_coarse - rb.support_coarse)))
            vis_step = max(
                abs(ra.side_vis_3d["L"] - rb.side_vis_3d["L"]),
                abs(ra.side_vis_3d["R"] - rb.side_vis_3d["R"]),
            )
            assert step_mm <= 0.50, f"{name} seam {a_deg}->{b_deg} deg jumped {step_mm:.4f} mm (> 0.50 mm)"
            assert sup_step <= 0.05, f"{name} support jumped {sup_step:.4f} across {a_deg}->{b_deg} deg"
            assert vis_step <= 0.02, f"{name} vis_3d jumped {vis_step:.4f} across {a_deg}->{b_deg} deg"

    # 3) Dense 0.1-degree continuous sweep spanning [44.0..48.5] and [69.0..71.0] for 20 mm vertical
    for start_d, end_d in ((44.0, 48.5), (69.0, 71.0)):
        degs = np.round(np.arange(start_d, end_d + 1e-9, 0.1), 2)
        prev = None
        for d_val in degs:
            cur = build_3d_svf_field(vert20, vert20, math.radians(float(d_val)), 0.0, compute_latent=False)
            if prev is not None:
                step_mm = float(np.max(np.hypot(cur.du_inv_mm - prev.du_inv_mm, cur.dv_inv_mm - prev.dv_inv_mm)))
                assert step_mm <= 0.50, f"Dense 0.1-deg step at {d_val} deg jumped {step_mm:.4f} mm"
            prev = cur


def test_v040_end_to_end_turning_clip_unified_3d_svf_zero_pop():
    """End-to-end warp_video_self_refine across 0 -> 45 -> 70 -> 90 deg uses unified_3d_svf with ZERO pop."""
    n, h, w = 31, 384, 384
    yaw_degs = np.linspace(0.0, 90.0, n)  # 3 deg/frame: cleanly sweeps across 45, 48, 60, 70, 90 deg
    frames, masks, poses = _make_textured_person_clip(
        n=n, h=h, w=w, hop_amp=0.0, yaw_deg_series=yaw_degs, seed=71
    )
    tr = tracker.analyze_video_track(
        frames,
        fps=24.0,
        pose_keypoints=poses,
        person_mask=masks,
        bg_lock_mode="external_only",
    )
    assert tr.has_eligible_subject is True
    _mark_internal_mattes(tr)
    sh = tr.shots[0]
    sh.yaw_rad = np.deg2rad(yaw_degs).astype(np.float32)
    sh.w_yaw = np.ones(n, dtype=np.float32)
    sh.w_track = np.ones(n, dtype=np.float32)
    sh.w_pose = np.ones(n, dtype=np.float32)
    sh.w_visible = np.ones(n, dtype=np.float32)
    sh.is_quasi_static_occ = np.zeros(n, dtype=bool)
    sh.tracker_noise_px = 0.05

    # Steady 18 mm vertical displacement so any 45/70-deg strategy or field seam manifests immediately as a pop
    sim = simulate_from_activity(534.21, "none", "jump_rope", frames=n, fps=24.0, confirm_adult_character=True)
    steady_m = {k: (0.0, 0.018, 0.0) for k in MOVING_CONTROL_POINTS}
    sim.displacements_L = [dict(steady_m) for _ in range(n)]
    sim.displacements_R = [dict(steady_m) for _ in range(n)]

    r = warp.warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=534.21,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr,
        motion_override=sim,
        bg_lock_mode="auto",
        warp_mode="additive",
        compact_output=True,
        capture_pixel_fields=True,
    )
    assert r.applied is True
    assert r.telemetry["warp_engine"] == "svf_3d_v040"
    assert r.telemetry["bg_lock_strategy"] == "unified_3d_svf"
    assert r.telemetry["profile_tear"] is False
    assert r.telemetry["min_det_j"] >= 0.20
    assert r.pixel_warp_fields is not None and len(r.pixel_warp_fields) == n

    for dx, dy in r.pixel_warp_fields:
        assert compute_pixel_det_j_min(dx.astype(np.float64), dy.astype(np.float64)) >= 0.20

    eff_series = np.asarray(r.telemetry["frame_effective_disp_px"], dtype=np.float64)
    assert eff_series.shape == (n,)
    assert float(eff_series.min()) > 3.0, f"Expected active warp across entire turn, got min={eff_series.min():.2f}"

    # Verify zero frame-to-frame effective displacement pop across 0 -> 45 -> 70 -> 90 deg
    eff_diffs = np.abs(np.diff(eff_series))
    assert float(eff_diffs.max()) < 1.5, f"Pop in frame_effective_disp_px during yaw turn: max Δ={eff_diffs.max():.3f} px"
    # Specifically inspect neighborhoods around 45 deg (f=14..16) and 70 deg (f=22..25)
    assert float(eff_diffs[13:17].max()) < 0.75, f"45-deg seam pop: {eff_diffs[13:17]}"
    assert float(eff_diffs[21:26].max()) < 0.75, f"70-deg seam pop: {eff_diffs[21:26]}"

    # Rendered pixel frame-to-frame delta should stay smooth with no abrupt jump across 45/70 deg
    pix_deltas = np.array(
        [
            float(np.mean(np.abs(r.images_rgb[t].astype(np.float32) - r.images_rgb[t - 1].astype(np.float32))))
            for t in range(1, n)
        ]
    )
    med_delta = max(float(np.median(pix_deltas)), 0.25)
    assert float(pix_deltas[13:17].max()) < med_delta * 3.0 + 1.5, f"Rendered pop near 45 deg: {pix_deltas[13:17]}"
    assert float(pix_deltas[21:26].max()) < med_delta * 3.0 + 1.5, f"Rendered pop near 70 deg: {pix_deltas[21:26]}"


# =============================================================================
# Test 2 — Rendered N3 Monotonicity, Low-Amp Gain, Conditions, Softness, Damping
# =============================================================================


def test_v040_rendered_n3_monotonicity_low_amp_gain_and_physics_ordering():
    """Verify monotonic 100..984.55 mL sweep (0 & 90 deg), low-amp N3 gain (1.0±0.12), conditions, softness & damping."""
    rest_L, rest_R = get_canonical_rest()
    vols = (100.0, 200.0, 300.0, 400.0, 534.21, 743.54, 984.55)
    ppm = 0.80

    # 1) Direct SVF rendered N3 monotonicity across 100..984.55 mL at 0 deg and 90 deg (no plateau!)
    for deg in (0.0, 90.0):
        yr = math.radians(deg)
        sw = _side_visibility_weights_for_yaw(yr)
        n3_rendered = []
        for vol in vols:
            sim = simulate_from_activity(vol, "none", "jump_rope", frames=24, fps=24.0, confirm_adult_character=True)
            pt = int(np.argmax([abs(sim.displacements_L[t]["N3"][1]) for t in range(sim.frames)]))
            svf_res = build_3d_svf_field(
                _disp_m_to_mm(sim.displacements_L[pt]),
                _disp_m_to_mm(sim.displacements_R[pt]),
                yr,
                0.0,
            )
            samp = _sample_svf_field_to_roi(svf_res, 250.0, 250.0, ppm, 500, 500)
            assert samp is not None
            x0, y0, x1, y1, dx, dy, _, _ = samp
            _, _, _, dy_n3, ok = evaluate_rendered_n3_lobes(
                250.0, 250.0, rest_L, rest_R, sw, yr, 0.0, ppm, x0, y0, x1, y1, dx, dy
            )
            assert ok is True, f"N3 solver failed at deg={deg}, vol={vol}"
            n3_rendered.append(abs(float(dy_n3)))
        for i in range(len(vols) - 1):
            assert n3_rendered[i] < n3_rendered[i + 1], (
                f"Non-monotonic N3 sweep at {deg} deg: {list(zip(vols, n3_rendered))}"
            )

    # 2) Low-amplitude N3 gain within 1.0 ± 0.12 across 0 deg, 45 deg, and 90 deg (on camera-facing 3D lobe)
    for deg in (0.0, 45.0, 90.0):
        yr = math.radians(deg)
        for amp_mm in (6.0, 8.0, -6.0):
            d = _const_disp_mm(0.0, amp_mm, 0.0)
            svf_res = build_3d_svf_field(d, d, yr, 0.0)
            samp = _sample_svf_field_to_roi(svf_res, 250.0, 250.0, ppm, 500, 500)
            assert samp is not None
            x0, y0, x1, y1, dx, dy, _, _ = samp
            _, _, _, dy_n3, ok = evaluate_rendered_n3_lobes(
                250.0, 250.0, rest_L, rest_R, svf_res.side_vis_3d, yr, 0.0, ppm, x0, y0, x1, y1, dx, dy
            )
            assert ok is True
            exp_dy_px = -amp_mm * ppm  # thorax +y is up -> image -v is up
            gain = dy_n3 / exp_dy_px
            assert 0.88 <= gain <= 1.12, (
                f"Low-amp N3 gain out of [0.88, 1.12] at deg={deg}, amp={amp_mm}mm: gain={gain:.4f}"
            )

    # 3) End-to-end warp_video_self_refine: volume sweep, condition ordering at BOTH 0 & 90 deg, softness & damping
    frames, masks, poses = _make_textured_person_clip(n=24, h=384, w=384, hop_amp=16.0, seed=108)
    tr_front = tracker.analyze_video_track(
        frames, fps=24.0, pose_keypoints=poses, person_mask=masks, bg_lock_mode="external_only"
    )
    assert tr_front.has_eligible_subject is True
    _mark_internal_mattes(tr_front)
    tr_front.shots[0].tracker_noise_px = 0.05

    for view_name, view_override in (("0deg", "front"), ("90deg", "side_right")):
        vol_effs: list[float] = []
        vol_n3s: list[float] = []
        for vol in vols:
            r = warp.warp_video_self_refine(
                frames,
                fps=24.0,
                volume_ml=vol,
                condition="none",
                confirm_adult_character=True,
                confirm_generated_or_cg=True,
                track=tr_front,
                view_angle=view_override,
                bg_lock_mode="auto",
                warp_mode="additive",
                compact_output=True,
            )
            assert r.applied is True, f"Failed to apply at view={view_name}, vol={vol}: {r.reason}"
            assert r.telemetry["warp_engine"] == "svf_3d_v040"
            assert r.telemetry["bg_lock_strategy"] == "unified_3d_svf"
            assert r.telemetry["min_det_j"] >= 0.20
            vol_effs.append(float(r.telemetry["effective_disp_px"]))
            n3_vals = [
                abs(float(v))
                for v, ok in zip(r.telemetry["rendered_n3_dy_series_px"], r.telemetry["apex_valid_mask"])
                if ok
            ]
            assert len(n3_vals) >= 8
            vol_n3s.append(max(n3_vals))

        for i in range(len(vols) - 1):
            assert vol_effs[i] < vol_effs[i + 1], f"Non-monotonic eff at {view_name}: {list(zip(vols, vol_effs))}"
            assert vol_n3s[i] < vol_n3s[i + 1], f"Non-monotonic N3 at {view_name}: {list(zip(vols, vol_n3s))}"

        # Condition ordering: sports < bra < bikini < none
        cond_eff: dict[str, float] = {}
        for cond in ("sports", "bra", "bikini", "none"):
            rc = warp.warp_video_self_refine(
                frames,
                fps=24.0,
                volume_ml=743.54,
                condition=cond,
                confirm_adult_character=True,
                confirm_generated_or_cg=True,
                track=tr_front,
                view_angle=view_override,
                bg_lock_mode="auto",
                warp_mode="additive",
                compact_output=True,
            )
            assert rc.applied is True and rc.telemetry["min_det_j"] >= 0.20
            cond_eff[cond] = float(rc.telemetry["effective_disp_px"])
        assert (
            cond_eff["sports"] < cond_eff["bra"] < cond_eff["bikini"] < cond_eff["none"]
        ), f"Condition order broken at {view_name}: {cond_eff}"

    # Softness ordering: 1.0 < 1.5 < 2.0
    soft_eff: list[float] = []
    for soft in (1.0, 1.5, 2.0):
        rs = warp.warp_video_self_refine(
            frames,
            fps=24.0,
            volume_ml=534.21,
            condition="bra",
            softness=soft,
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            track=tr_front,
            bg_lock_mode="auto",
            warp_mode="additive",
            compact_output=True,
        )
        assert rs.applied is True and rs.telemetry["min_det_j"] >= 0.20
        soft_eff.append(float(rs.telemetry["effective_disp_px"]))
    assert soft_eff[0] < soft_eff[1] < soft_eff[2], f"Softness ordering broken: {soft_eff}"

    # Damping ordering: 1.0 < 0.6 < 0.35 (lower damping => larger sway amplitude)
    damp_eff: list[float] = []
    for damp in (1.0, 0.6, 0.35):
        rd = warp.warp_video_self_refine(
            frames,
            fps=24.0,
            volume_ml=534.21,
            condition="bra",
            damping=damp,
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            track=tr_front,
            bg_lock_mode="auto",
            warp_mode="additive",
            compact_output=True,
        )
        assert rd.applied is True and rd.telemetry["min_det_j"] >= 0.20
        damp_eff.append(float(rd.telemetry["effective_disp_px"]))
    assert damp_eff[0] < damp_eff[1] < damp_eff[2], f"Damping ordering broken: {damp_eff}"


# =============================================================================
# Test 3 — Anatomical Ribcage Bounds + AST/Source Static Iron-Rule Audit
# =============================================================================


def test_v040_anatomical_ribcage_bounds():
    """Collar (v <= -114 mm) and frontal/posterior sleeves MUST stay < 1.0 mm at 0, 45, and 90 deg."""
    ug, vg, _, _, _ = _get_canonical_grid(56)
    sim = simulate_from_activity(534.21, "none", "jump_rope", frames=24, fps=24.0, confirm_adult_character=True)
    peak_t = int(np.argmax([abs(sim.displacements_L[t]["N3"][1]) for t in range(sim.frames)]))
    sim_L = _disp_m_to_mm(sim.displacements_L[peak_t])
    sim_R = _disp_m_to_mm(sim.displacements_R[peak_t])
    vert25 = _const_disp_mm(0.0, 25.0, 0.0)

    for label, dL, dR in (("25mm_vert", vert25, vert25), ("534_none_peak", sim_L, sim_R)):
        for deg in (0.0, 45.0, 90.0, -45.0, -90.0):
            res = build_3d_svf_field(dL, dR, math.radians(deg), 0.0, grid_n=56)
            mag = np.hypot(res.du_inv_mm, res.dv_inv_mm)

            # Collar / clavicle bound (v <= -114 mm) at ALL yaws
            collar_max = float(mag[vg <= -114.0].max())
            assert collar_max < 1.0, f"{label} deg={deg}: collar displacement {collar_max:.3f} mm >= 1.0 mm"

            # Frontal lateral sleeve bound at 0 deg (|u| >= 165 mm)
            if abs(deg) < 1.0:
                front_slv_max = float(mag[np.abs(ug) >= 165.0].max())
                assert front_slv_max < 1.0, f"{label} deg=0: frontal sleeve {front_slv_max:.3f} mm >= 1.0 mm"

            # Posterior sleeve / back-of-ribcage bound at 45 & 90 deg
            if deg >= 40.0:
                post_slv_max = float(mag[ug <= -40.0].max())
                assert post_slv_max < 1.0, f"{label} deg={deg}: posterior sleeve {post_slv_max:.3f} mm >= 1.0 mm"
            elif deg <= -40.0:
                post_slv_max = float(mag[ug >= 40.0].max())
                assert post_slv_max < 1.0, f"{label} deg={deg}: posterior sleeve {post_slv_max:.3f} mm >= 1.0 mm"

            # Inferior waist/abdomen bound well below IMF (v >= 115 mm)
            waist_max = float(mag[vg >= 115.0].max())
            assert waist_max < 1.0, f"{label} deg={deg}: lower waist displacement {waist_max:.3f} mm >= 1.0 mm"


def test_v040_static_iron_rule_ast_and_source_audit():
    """AST + source scan of natupy_comfy/warp/ enforces zero legacy tokens, zero PyTorch, and zero yaw thresholds."""
    banned_tokens = (
        "INPAINT_TELEA",
        "cv2.inpaint",
        "_build_anatomical_pin_coarse",
        "collar_pin",
        "slv_pin",
        "_solve_single_side_coarse_field",
        "_build_single_side_tps_basis",
        "_build_joint_lr_tps_basis",
        "_SingleSideTPSBasis",
        "is_sil_part",
        "silhouette_plate",
        "torch",
    )

    py_files = sorted(WARP_PKG_DIR.rglob("*.py"))
    assert len(py_files) >= 8, f"Expected warp package python files in {WARP_PKG_DIR}"

    for py_file in py_files:
        src = py_file.read_text(encoding="utf-8")
        for tok in banned_tokens:
            assert tok not in src, f"Forbidden legacy token {tok!r} found in {py_file}"

        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("torch"), f"Forbidden torch import in {py_file}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("torch"), f"Forbidden torch import in {py_file}"

    # Zero yaw-threshold switches (45/48/50/60/70 deg or 0.55 cos-yaw) across EVERY natupy_comfy/warp/*.py module (including tps.py)
    yaw_audited_paths = sorted(py_files)
    assert any(p.name == "tps.py" for p in yaw_audited_paths), "tps.py must be audited alongside all warp/*.py modules"
    forbidden_cmp_specs = (
        (ast.GtE, 45.0),
        (ast.Lt, 45.0),
        (ast.Lt, 48.0),
        (ast.GtE, 50.0),
        (ast.Lt, 50.0),
        (ast.GtE, 60.0),
        (ast.GtE, 70.0),
    )
    forbidden_yaw_vals = (45.0, 48.0, 50.0, 60.0, 70.0, 0.55)
    forbidden_rad_vals = tuple(math.radians(d) for d in (45.0, 48.0, 50.0, 60.0, 70.0))
    regex_yaw_thresh = re.compile(r"(?:>=\s*45|(?<!<)<\s*45|(?<!<)<\s*48|>=\s*50|(?<!<)<\s*50|>=\s*60|>=\s*70)\b")

    def _const_num(node: ast.AST) -> float | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = _const_num(node.operand)
            return (-v if isinstance(node.op, ast.USub) else v) if v is not None else None
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "radians":
            if len(node.args) == 1:
                v = _const_num(node.args[0])
                return v
        return None

    def _node_mentions_yaw(node: ast.AST) -> bool:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and ("yaw" in sub.id.lower() or sub.id.lower() == "deg"):
                return True
            if isinstance(sub, ast.Attribute) and "yaw" in sub.attr.lower():
                return True
        return False

    for fpath in yaw_audited_paths:
        fname = fpath.name
        assert fpath.is_file(), f"Missing warp module {fpath}"
        src = fpath.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(fpath))

        # AST inspection of all Compare nodes and smoothstep/smootherstep yaw ramps
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                operands = [node.left, *node.comparators]
                mentions_yaw = any(_node_mentions_yaw(opnd) for opnd in operands)
                for op, right in zip(node.ops, node.comparators):
                    val = _const_num(right)
                    if val is None:
                        continue
                    for f_op_cls, f_val in forbidden_cmp_specs:
                        if isinstance(op, f_op_cls) and abs(abs(val) - f_val) < 1e-6:
                            pytest.fail(
                                f"Forbidden yaw-threshold comparison ({f_op_cls.__name__} {f_val}) "
                                f"at {fname}:{node.lineno}"
                            )
                    if mentions_yaw:
                        if any(abs(abs(val) - d) < 1e-3 for d in forbidden_yaw_vals) or any(
                            abs(abs(val) - rv) < 1e-3 for rv in forbidden_rad_vals
                        ):
                            pytest.fail(f"Forbidden yaw angle threshold ({val}) at {fname}:{node.lineno}")
            elif isinstance(node, ast.Call):
                fn_name = (
                    node.func.id
                    if isinstance(node.func, ast.Name)
                    else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
                )
                if fn_name in ("_smoothstep", "_smootherstep") and len(node.args) >= 3:
                    if _node_mentions_yaw(node.args[0]):
                        for arg_i in (node.args[1], node.args[2]):
                            val = _const_num(arg_i)
                            if val is not None and (
                                any(abs(abs(val) - d) < 1e-3 for d in forbidden_yaw_vals)
                                or any(abs(abs(val) - rv) < 1e-3 for rv in forbidden_rad_vals)
                            ):
                                pytest.fail(f"Forbidden yaw smoothstep threshold ({val}) at {fname}:{node.lineno}")

        # Source regex check on non-comment code lines
        for lineno, line in enumerate(src.splitlines(), start=1):
            code_part = line.split("#", 1)[0]
            assert not regex_yaw_thresh.search(code_part), (
                f"Forbidden yaw threshold token in {fname}:{lineno}: {code_part.strip()}"
            )


# =============================================================================
# Test 4 — Exact Zero-Motion Identity & Diffeomorphism Invariants
# =============================================================================


def test_v040_zero_motion_exact_identity():
    """Zero displacement produces exact 0.0 field, unit SVFMetrics, and bit-identical 0/255 frames."""
    z_disp = _const_disp_mm(0.0, 0.0, 0.0)
    for deg in (0.0, 45.0, 90.0):
        for dL, dR in ((z_disp, z_disp), (None, None)):
            res = build_3d_svf_field(dL, dR, math.radians(deg), 0.0)
            assert float(np.max(np.abs(res.du_inv_mm))) == 0.0
            assert float(np.max(np.abs(res.dv_inv_mm))) == 0.0
            m = res.svf_metrics
            assert m == SVFMetrics()
            assert m.min_det_j == 1.0 and m.max_det_j == 1.0
            assert m.min_singular_value == 1.0 and m.max_singular_value == 1.0
            assert m.peak_strain_ratio == 1.0 and m.svf_scale == 1.0
            assert m.strain_clamped is False and m.d_over_l_ratio == 0.0

    # Zero velocity to integrate_svf
    vz = np.zeros((40, 40), dtype=np.float32)
    du0, dv0, ldj0, sr0, m0 = integrate_svf(vz, vz, 8.0, 6.0)
    assert float(np.max(np.abs(du0))) == 0.0 and float(np.max(np.abs(dv0))) == 0.0
    assert float(np.max(np.abs(ldj0))) == 0.0 and np.all(sr0 == 1.0)
    assert m0 == SVFMetrics()

    # Zero field to _finalize_and_remap_roi -> bit-identical uint8 and float32
    rng = np.random.default_rng(19)
    img_u8 = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    out_u8 = img_u8.copy()
    z_roi = np.zeros((64, 64), dtype=np.float32)
    ones_roi = np.ones((64, 64), dtype=np.float32)
    _finalize_and_remap_roi(
        img_u8, out_u8, 32, 32, 96, 96, z_roi, z_roi, ones_roi, ones_roi, None, has_external_matte=False
    )
    assert np.array_equal(out_u8, img_u8)

    # End-to-end warp_video_self_refine with volume_ml=0.0 AND zero motion_override -> 0/255 diff
    frames, masks, poses = _make_textured_person_clip(n=12, h=384, w=384, hop_amp=12.0, seed=19)
    tr = tracker.analyze_video_track(
        frames, fps=24.0, pose_keypoints=poses, person_mask=masks, bg_lock_mode="external_only"
    )
    r_v0 = warp.warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=0.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr,
        bg_lock_mode="external_only",
        warp_mode="additive",
        compact_output=True,
    )
    assert r_v0.applied is False
    assert np.array_equal(r_v0.images_rgb, frames)

    sim_z = simulate_from_activity(534.21, "none", "jump_rope", frames=12, fps=24.0, confirm_adult_character=True)
    sim_z.displacements_L = [dict(z_disp) for _ in range(12)]
    sim_z.displacements_R = [dict(z_disp) for _ in range(12)]
    r_mz = warp.warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=534.21,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr,
        motion_override=sim_z,
        bg_lock_mode="external_only",
        warp_mode="additive",
        compact_output=True,
    )
    assert r_mz.applied is False
    assert int(np.max(np.abs(r_mz.images_rgb.astype(np.int16) - frames.astype(np.int16)))) == 0


def test_v040_svf_forward_inverse_consistency_and_monotonic_soft_knee():
    """Verify φ⁻¹(φ(x)) ≈ x and strictly monotonic strain soft-knee up to 10x extreme inputs with min_det_j >= 0.25."""
    ug, vg, taper, step_u, step_v = _get_canonical_grid(56)
    gh, gw = ug.shape

    # 1) Smooth Gaussian-localized velocity field: forward φ = exp(+v), inverse φ⁻¹ = exp(-v)
    env = np.exp(-((ug - 30.0) ** 2 / (2.0 * 52.0 ** 2) + (vg + 10.0) ** 2 / (2.0 * 44.0 ** 2))) * taper
    vx = (10.0 * env).astype(np.float32)
    vy = (-24.0 * env).astype(np.float32)

    du_fwd, dv_fwd, _, _, m_fwd = integrate_svf(vx, vy, step_u, step_v, direction=+1.0, n_steps=6)
    du_inv, dv_inv, _, _, m_inv = integrate_svf(vx, vy, step_u, step_v, direction=-1.0, n_steps=6)
    assert m_fwd.min_det_j >= 0.25 and m_inv.min_det_j >= 0.25

    # Forward φ(x) = x + (du_fwd, dv_fwd); inverse φ⁻¹(y) = y - (du_inv, dv_inv)
    gx, gy = np.meshgrid(np.arange(gw, dtype=np.float32), np.arange(gh, dtype=np.float32))
    phi_u = ug.astype(np.float32) + du_fwd
    phi_v = vg.astype(np.float32) + dv_fwd
    map_x_fwd = gx + du_fwd / np.float32(step_u)
    map_y_fwd = gy + dv_fwd / np.float32(step_v)
    inv_at_phi_u = cv2.remap(du_inv, map_x_fwd, map_y_fwd, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    inv_at_phi_v = cv2.remap(dv_inv, map_x_fwd, map_y_fwd, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    err_inv_fwd = np.hypot((phi_u - inv_at_phi_u) - ug.astype(np.float32), (phi_v - inv_at_phi_v) - vg.astype(np.float32))

    # Reverse composition φ(φ⁻¹(x)) ≈ x
    inv_u = ug.astype(np.float32) - du_inv
    inv_v = vg.astype(np.float32) - dv_inv
    map_x_inv = gx - du_inv / np.float32(step_u)
    map_y_inv = gy - dv_inv / np.float32(step_v)
    fwd_at_inv_u = cv2.remap(du_fwd, map_x_inv, map_y_inv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    fwd_at_inv_v = cv2.remap(dv_fwd, map_x_inv, map_y_inv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    err_fwd_inv = np.hypot((inv_u + fwd_at_inv_u) - ug.astype(np.float32), (inv_v + fwd_at_inv_v) - vg.astype(np.float32))

    assert float(err_inv_fwd.max()) < 0.75, f"φ⁻¹(φ(x)) max round-trip error {err_inv_fwd.max():.3f} mm"
    assert float(err_inv_fwd.mean()) < 0.05, f"φ⁻¹(φ(x)) mean round-trip error {err_inv_fwd.mean():.4f} mm"
    assert float(err_fwd_inv.max()) < 0.75, f"φ(φ⁻¹(x)) max round-trip error {err_fwd_inv.max():.3f} mm"

    # 2) Strictly monotonic strain soft-knee up to 10x extreme inputs with min_det_j >= 0.25
    scales = (0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0)
    peaks_svf: list[float] = []
    clamped_flags: list[bool] = []
    for sc in scales:
        du_s, dv_s, _, _, ms = integrate_svf(vx * np.float32(sc), vy * np.float32(sc), step_u, step_v, direction=-1.0)
        assert np.all(np.isfinite(du_s)) and np.all(np.isfinite(dv_s))
        assert ms.min_det_j >= 0.25, f"SVF min_det_j={ms.min_det_j:.4f} < 0.25 at scale={sc}x"
        peaks_svf.append(float(np.max(np.hypot(du_s, dv_s))))
        clamped_flags.append(bool(ms.strain_clamped))
    for i in range(len(scales) - 1):
        assert peaks_svf[i] < peaks_svf[i + 1], f"Non-monotonic SVF soft-knee: {list(zip(scales, peaks_svf))}"
    assert clamped_flags[-1] is True, "Expected SVF strain soft-knee to engage at 10x extreme input"

    # Same 10x extreme monotonicity & min_det_j >= 0.25 check through build_3d_svf_field at 0 and 90 deg
    for deg in (0.0, 90.0):
        yr = math.radians(deg)
        peaks_3d: list[float] = []
        for mult in (0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0):
            d_ext = _const_disp_mm(0.0, 25.0 * mult, 0.0)
            r3 = build_3d_svf_field(d_ext, d_ext, yr, 0.0)
            assert r3.svf_metrics.min_det_j >= 0.25, f"3D SVF detJ={r3.svf_metrics.min_det_j:.4f} < 0.25 at {mult}x"
            peaks_3d.append(float(np.max(np.hypot(r3.du_inv_mm, r3.dv_inv_mm))))
        for i in range(len(peaks_3d) - 1):
            assert peaks_3d[i] < peaks_3d[i + 1], f"Non-monotonic 3D SVF at {deg} deg: {peaks_3d}"


# =============================================================================
# Test 5 — Checkerboard Strain, Clean-Plate Tier 1 & Tier 2, Still-Canvas Unity
# =============================================================================


def test_v040_checkerboard_directional_strain_and_latent_mask_coverage():
    """Checkerboard warp reports honest SVF strain metrics and latent_mask covers FG ∪ vacated ∪ high-strain."""
    n, h, w = 16, 384, 384
    frames, masks, poses = _make_textured_person_clip(
        n=n, h=h, w=w, hop_amp=14.0, yaw_deg_series=np.full(n, 85.0), checkerboard=True, seed=55
    )
    tr = tracker.analyze_video_track(
        frames, fps=24.0, pose_keypoints=poses, person_mask=masks, bg_lock_mode="external_only"
    )
    assert tr.has_eligible_subject is True
    _mark_internal_mattes(tr)
    sh = tr.shots[0]
    sh.yaw_rad = np.full(n, math.radians(85.0), dtype=np.float32)
    sh.w_yaw = np.ones(n, dtype=np.float32)
    sh.tracker_noise_px = 0.05

    # Strong vertical displacement (55 mm) so disocclusion strip and high-strain band are clearly separated
    sim = simulate_from_activity(743.54, "none", "jump_rope", frames=n, fps=24.0, confirm_adult_character=True)
    d_up = {k: (0.0, 0.055, 0.0) for k in MOVING_CONTROL_POINTS}
    sim.displacements_L = [dict(d_up) for _ in range(n)]
    sim.displacements_R = [dict(d_up) for _ in range(n)]

    r = warp.warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=743.54,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr,
        motion_override=sim,
        bg_lock_mode="auto",
        warp_mode="additive",
        compact_output=False,
        capture_pixel_fields=True,
    )
    assert r.applied is True
    tel = r.telemetry
    assert tel["warp_engine"] == "svf_3d_v040"
    assert tel["bg_lock_strategy"] == "unified_3d_svf"
    assert tel["min_det_j"] >= 0.20
    assert tel["peak_strain_ratio"] > 1.5
    assert 0.0 < tel["min_singular_value"] < 1.0 < tel["max_singular_value"]
    assert tel["d_over_l_ratio"] > 0.15

    # Verify latent_mask covers (1) deformed foreground, (2) vacated disocclusion strip, (3) high-strain zone
    fi = n // 2
    lm_f = r.latent_mask[fi]
    a0 = masks[fi]
    dx_f, dy_f = r.pixel_warp_fields[fi]
    # Reconstruct warped alpha a1 from the captured pixel ROI field on the full frame?
    # Note: captured pixel fields are ROI-sized; verify directly via build_3d_svf_field + _sample_svf_field_to_roi!
    assert dx_f.size > 0 and dy_f.size > 0
    ppm = float(sh.px_per_mm)
    ox, oy = float(sh.anchor_x_px[fi]), float(sh.anchor_y_px[fi])
    svf_res = build_3d_svf_field(_disp_m_to_mm(d_up), _disp_m_to_mm(d_up), float(sh.yaw_rad[fi]), 0.0, compute_latent=True)
    samp = _sample_svf_field_to_roi(svf_res, ox, oy, ppm, h, w, compute_latent_mask=True)
    assert samp is not None
    x0, y0, x1, y1, dx_roi, dy_roi, sup_roi, _ = samp
    map_x = np.clip(np.arange(x0, x1, dtype=np.float32)[None, :] - dx_roi, 0.0, float(w - 1))
    map_y = np.clip(np.arange(y0, y1, dtype=np.float32)[:, None] - dy_roi, 0.0, float(h - 1))
    a1_roi = cv2.remap(a0, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    a0_roi = a0[y0:y1, x0:x1]
    lm_roi = lm_f[y0:y1, x0:x1]
    moved_roi = np.hypot(dx_roi, dy_roi) > 2.0

    # (a) Deformed foreground coverage
    deformed_fg = (a1_roi > 0.5) & (sup_roi > 0.3) & moved_roi
    assert int(deformed_fg.sum()) > 100
    assert float(np.mean(lm_roi[deformed_fg] > 0.5)) > 0.95

    # (b) Vacated disocclusion strip coverage
    vacated_strip = (a0_roi > 0.5) & (a1_roi < 0.2) & moved_roi
    assert int(vacated_strip.sum()) > 50, "Expected non-empty vacated disocclusion strip on moved silhouette"
    assert float(np.mean(lm_roi[vacated_strip] > 0.5)) > 0.95

    # (c) High-strain zone coverage (strain_ratio > 1.90 projected onto ROI)
    sr_roi = cv2.resize(svf_res.strain_ratio_coarse, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    high_strain = sr_roi > 1.90
    assert int(high_strain.sum()) > 50, "Expected non-empty high-strain zone on 55 mm checkerboard warp"
    assert float(np.mean(lm_roi[high_strain] > 0.5)) > 0.90


def test_v040_clean_plate_tier1_moving_camera_and_tier2_eroded_pull_push():
    """Tier-1 moving-camera ShotCleanPlate & Tier-2 eroded pull-push recover textured BG with ZERO red bleed."""
    # --- Tier 1: Moving-camera textured world + moving bright-red foreground silhouette ---
    n, h, w = 24, 240, 320
    pad_x, pad_y = 80, 48
    wh, ww = h + 2 * pad_y, w + 2 * pad_x
    wy, wx = np.mgrid[0:wh, 0:ww].astype(np.float32)
    world_f32 = np.stack(
        [
            0.22 + 0.14 * np.sin(wx * 0.09) * np.cos(wy * 0.07),
            0.48 + 0.18 * np.cos(wx * 0.06 + wy * 0.08),
            0.64 + 0.16 * np.sin((wx - wy) * 0.07),
        ],
        axis=-1,
    ).astype(np.float32)
    # Crisp vertical/horizontal textured grid stripes in world coordinates
    world_f32[(wx.astype(np.int32) % 24) < 3, 1] = 0.85
    world_f32[(wy.astype(np.int32) % 24) < 3, 2] = 0.92
    world_u8 = np.clip(np.rint(world_f32 * 255.0), 0, 255).astype(np.uint8)

    # Camera pan: image point x_lt = x_ref + cam_cum_dx[lt] => world sample x_w = pad_x + x_lt - cam_cum_dx[lt]
    cam_dx = np.linspace(0.0, -34.5, n, dtype=np.float32)
    cam_dy = np.linspace(0.0, 11.5, n, dtype=np.float32)

    frames = np.empty((n, h, w, 3), dtype=np.uint8)
    gt_bgs = np.empty((n, h, w, 3), dtype=np.float32)
    mattes: list[AlphaROI] = []
    gx_img, gy_img = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    for lt in range(n):
        map_x = gx_img + np.float32(pad_x) - cam_dx[lt]
        map_y = gy_img + np.float32(pad_y) - cam_dy[lt]
        bg_lt = cv2.remap(world_u8, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        gt_bgs[lt] = bg_lt.astype(np.float32) / 255.0

        fr = bg_lt.copy()
        cx_fg = int(round(68.0 + 8.0 * lt))
        cy_fg = 120
        m_full = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(m_full, (cx_fg, cy_fg), (24, 42), 0, 0, 360, 1.0, -1)
        fr[m_full > 0.5] = (255, 0, 0)  # Saturated red foreground!
        frames[lt] = fr

        x0, y0 = max(0, cx_fg - 36), max(0, cy_fg - 56)
        x1, y1 = min(w, cx_fg + 36), min(h, cy_fg + 56)
        mattes.append(AlphaROI(x0=x0, y0=y0, x1=x1, y1=y1, mask_f32=m_full[y0:y1, x0:x1].copy(), is_external=False))

    plate = build_shot_clean_plate(
        frames,
        mattes,
        cam_cum_dx=cam_dx,
        cam_cum_dy=cam_dy,
        sample_stride=1,
        dilate_px=9,
    )
    assert plate is not None

    # Sample at mid-shot frame lt=12 directly over the moving red silhouette
    lt_chk = 12
    cx_chk = int(round(68.0 + 8.0 * lt_chk))
    rx0, ry0, rx1, ry1 = cx_chk - 28, 74, cx_chk + 28, 166
    bg_rec, valid_rec = plate.sample_for_frame(lt_chk, rx0, ry0, rx1, ry1)
    assert float(valid_rec.mean()) > 0.90, f"Expected >90% Tier-1 clean-plate validity, got {valid_rec.mean():.3f}"

    gt_roi = gt_bgs[lt_chk, ry0:ry1, rx0:rx1]
    err_valid = np.abs(bg_rec[valid_rec] - gt_roi[valid_rec])
    assert float(err_valid.mean()) < 0.025, f"Tier-1 clean plate mean RGB error too high: {err_valid.mean():.4f}"
    assert float(err_valid.max()) < 0.08, f"Tier-1 clean plate max RGB error too high: {err_valid.max():.4f}"
    # Zero bright-red foreground bleed (world red <= 0.37)
    assert float(bg_rec[valid_rec, 0].max()) < 0.45, f"Red foreground bleed into Tier-1 plate: {bg_rec[valid_rec, 0].max():.3f}"

    # --- Tier 2: Single-frame build_eroded_pull_push_plate with soft-feathered red foreground ---
    h2, w2 = 160, 160
    y2, x2 = np.mgrid[0:h2, 0:w2].astype(np.float32)
    bg2 = np.stack(
        [
            0.12 + 0.05 * (x2 / float(w2)),
            0.46 + 0.08 * (y2 / float(h2)),
            0.76 - 0.06 * (x2 / float(w2)),
        ],
        axis=-1,
    ).astype(np.float32)
    alpha_hard = np.zeros((h2, w2), dtype=np.float32)
    cv2.ellipse(alpha_hard, (80, 80), (28, 36), 0, 0, 360, 1.0, -1)
    alpha_soft = cv2.GaussianBlur(alpha_hard, (7, 7), 1.5)
    red_fg = np.zeros_like(bg2)
    red_fg[..., 0] = 1.0
    src2 = red_fg * alpha_soft[..., None] + bg2 * (1.0 - alpha_soft[..., None])

    bg_t2, conf_t2 = build_eroded_pull_push_plate(src2, alpha_soft, erode_ksize=5, levels=4)
    assert np.all(np.isfinite(bg_t2)) and np.all(np.isfinite(conf_t2))
    assert float(bg_t2.min()) >= 0.0 and float(bg_t2.max()) <= 1.0

    hole = alpha_hard > 0.5
    assert float(bg_t2[hole, 0].max()) < 0.22, f"Red foreground leaked into Tier-2 plate: {bg_t2[hole, 0].max():.3f}"
    assert float(np.mean(np.abs(bg_t2[hole] - bg2[hole]))) < 0.04
    assert float(conf_t2[alpha_soft < 0.01].max()) > 0.99
    assert float(conf_t2[80, 80]) < 0.5


def test_v040_still_canvas_i2v_unity_and_exact_exclusion():
    """warp_still_image_canvas runs unified svf_3d_v040 and preserves outside_mask==0 & 1-px holes for thorax_scale 0.0 & 0.72."""
    frames, masks, poses = _make_textured_person_clip(n=1, h=384, w=384, hop_amp=0.0, seed=303)
    ref_f32 = frames.astype(np.float32) / 255.0
    sim = simulate_from_activity(743.54, "none", "jump_rope", frames=12, fps=24.0, confirm_adult_character=True)

    # 1) Unified internal auto mode -> warp_engine == svf_3d_v040 & bg_lock_strategy == unified_3d_svf
    tr_uni = tracker.analyze_video_track(
        frames, fps=24.0, pose_keypoints=poses, person_mask=masks, bg_lock_mode="external_only"
    )
    _mark_internal_mattes(tr_uni)
    for th_sc in (0.0, 0.72):
        r_uni = warp_still_image_canvas(
            ref_f32,
            sim,
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            track=tr_uni,
            bg_lock_mode="auto",
            thorax_scale=th_sc,
        )
        assert r_uni.applied is True
        assert r_uni.telemetry["warp_engine"] == "svf_3d_v040"
        assert r_uni.telemetry["bg_lock_strategy"] == "unified_3d_svf"
        assert r_uni.telemetry["min_det_j"] >= 0.20
        assert r_uni.telemetry["peak_strain_ratio"] > 1.0
        assert r_uni.telemetry["d_over_l_ratio"] > 0.0
        for f in range(r_uni.images_rgb.shape[0]):
            outside = r_uni.bust_mask[f] <= 1e-6
            assert int(outside.sum()) > 1000
            assert float(np.max(np.abs(r_uni.images_rgb[f] - ref_f32[0])[outside])) == 0.0

    # 2) External mask with 1-px exclusion hole inside the bust for thorax_scale 0.0 and 0.72
    hole_y, hole_x = 192, 192
    masks_hole = masks.copy()
    assert masks_hole[0, hole_y, hole_x] > 0.5
    masks_hole[0, hole_y, hole_x] = 0.0
    bg_ext = masks_hole[0] <= 0.0

    for mode in ("external_only", "auto"):
        for th_sc in (0.0, 0.72):
            r_ext = warp_still_image_canvas(
                ref_f32,
                sim,
                confirm_adult_character=True,
                confirm_generated_or_cg=True,
                pose_keypoints=poses,
                person_mask=masks_hole,
                bg_lock_mode=mode,
                thorax_scale=th_sc,
            )
            assert r_ext.applied is True
            assert r_ext.telemetry["warp_engine"] == "svf_3d_v040"
            assert r_ext.telemetry["min_det_j"] >= 0.20
            for f in range(r_ext.images_rgb.shape[0]):
                outside = r_ext.bust_mask[f] <= 1e-6
                assert float(np.max(np.abs(r_ext.images_rgb[f] - ref_f32[0])[outside])) == 0.0
                assert float(np.max(np.abs(r_ext.images_rgb[f] - ref_f32[0])[bg_ext])) == 0.0
                assert float(r_ext.bust_mask[f, hole_y, hole_x]) == 0.0
                assert float(r_ext.latent_mask[f, hole_y, hole_x]) == 0.0


# =============================================================================
# Test 6 — Real O1_side End-to-End Acceptance (skipped only if env unset)
# =============================================================================


@pytest.mark.skipif(not HAS_REAL_O1, reason="NATUPY_SMOKE_VIDEO (O1_side) not set")
def test_v040_real_o1_side_end_to_end_acceptance():
    """Real O1_side acceptance: volumes, conditions, svf_3d_v040 + unified_3d_svf, far wall 0/255,
    outside_mask==0, float64 detJ>=0.20, smooth bust contour on f=10,39,79,81,123, occ_cov<0.05 on f=39,79,123,
    zero PyTorch, fast CPU SVF."""
    cap = cv2.VideoCapture(SMOKE_VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    fs = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        fs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    arr = np.stack(fs, axis=0)
    assert arr.shape[0] >= 124, f"Expected >= 124 frames in O1_side to cover f=10,39,79,81,123, got {arr.shape[0]}"

    tr = tracker.analyze_video_track(arr, fps=fps, compact_output=True)
    assert tr.has_eligible_subject is True
    sh0 = tr.shots[0]
    for fi_occ in (39, 79, 123):
        occ_v = float(sh0.occ_coverage[fi_occ])
        assert occ_v < 0.05, f"False-positive DIS occlusion on O1_side f={fi_occ}: occ_cov={occ_v:.4f}"

    eff_by_vol: dict[float, float] = {}
    n3_f10_by_vol: dict[float, float] = {}
    r743_none = None
    warp_dt_743 = 0.0

    for vol in (534.21, 743.54, 984.55):
        t0 = time.perf_counter()
        r = warp.warp_video_self_refine(
            arr,
            fps=fps,
            volume_ml=vol,
            condition="none",
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            track=tr,
            warp_mode="additive",
            compact_output=True,
            capture_pixel_fields=True,
        )
        dt_s = time.perf_counter() - t0
        assert r.applied is True
        assert r.telemetry["warp_engine"] == "svf_3d_v040"
        assert r.telemetry["bg_lock_strategy"] == "unified_3d_svf"
        assert r.telemetry["profile_tear"] is False
        assert r.telemetry["zero_field_fallback_frames"] == 0
        assert r.telemetry["min_det_j"] >= 0.20

        # Exact float64 4-corner Jacobian invariant on every captured pixel field
        assert r.pixel_warp_fields is not None and len(r.pixel_warp_fields) > 0
        for dx, dy in r.pixel_warp_fields:
            assert compute_pixel_det_j_min(dx.astype(np.float64), dy.astype(np.float64)) >= 0.20

        # Bit-exact outside bust_mask AND untouched far wall (x >= 590)
        assert int(np.max(np.abs(r.images_rgb.astype(np.int16) - arr.astype(np.int16))[r.bust_mask == 0])) == 0
        assert int(np.max(np.abs(r.images_rgb[:, :, 590:].astype(np.int16) - arr[:, :, 590:].astype(np.int16)))) == 0

        eff_by_vol[vol] = float(r.telemetry["effective_disp_px"])
        n3_f10_by_vol[vol] = abs(float(r.telemetry["rendered_n3_dy_series_px"][10]))
        if vol == 743.54:
            r743_none = r
            warp_dt_743 = dt_s

    assert eff_by_vol[534.21] < eff_by_vol[743.54] < eff_by_vol[984.55], f"Non-monotonic O1 eff: {eff_by_vol}"
    assert n3_f10_by_vol[534.21] < n3_f10_by_vol[743.54] < n3_f10_by_vol[984.55], (
        f"Non-monotonic O1 f10 N3 dY: {n3_f10_by_vol}"
    )
    assert n3_f10_by_vol[743.54] >= 25.0, f"Expected strong f10 N3 dY >= 25 px at 743.54 mL, got {n3_f10_by_vol[743.54]:.2f}"

    # Smooth bust contour check on f=10, 39, 79, 81, 123 (ZERO concavity pinch, beak spike, or shark-fin step jump!)
    assert r743_none is not None
    contour_specs = (
        (10, 6.0, -3.0),
        (39, 12.0, -3.0),
        (79, 8.0, -3.0),
        (81, 4.0, -3.0),
        (123, 12.0, -5.0),
    )
    for fi, min_lift, min_d1_bound in contour_specs:
        orig_f = arr[fi]
        out_f = r743_none.images_rgb[fi]
        wall_ref = orig_f[200:350, 620:720].mean(axis=(0, 1))

        def _extract_contour(img: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
            dist = np.linalg.norm(img.astype(np.float32) - wall_ref[None, None, :], axis=2)
            jm = (dist > 40.0) & (img[:, :, 0] < 110)
            xs_list = []
            for y in range(240, 420):
                hits = np.where(jm[y, 350:620])[0]
                xs_list.append(350 + int(hits[-1]) if len(hits) else 350)
            xs_arr = np.asarray(xs_list, dtype=np.float64)
            mx = float(xs_arr.max())
            mean_apex_y = 240.0 + float(np.mean([i for i, v in enumerate(xs_arr) if v >= mx - 2.0]))
            apex_i = int(np.argmax(xs_arr))
            upper_seg = xs_arr[max(0, apex_i - 55) : apex_i + 1]
            full_seg = xs_arr[max(0, apex_i - 55) : min(len(xs_arr), apex_i + 35)]
            return (mean_apex_y, upper_seg, full_seg)

        orig_apex_y, _, _ = _extract_contour(orig_f)
        out_apex_y, upper, full_bust = _extract_contour(out_f)
        lift_px = float(orig_apex_y - out_apex_y)
        assert lift_px >= min_lift, f"f={fi}: expected real upward bust lift >= {min_lift} px, got {lift_px:+.1f} px"
        assert len(upper) >= 35

        d1 = np.diff(upper)
        d2 = np.diff(upper, 2)
        assert float(d1.min()) >= min_d1_bound, (
            f"f={fi}: sharp upper-contour concavity pinch detected (min d1={d1.min():.1f})"
        )
        assert float(d1.max()) <= 6.0, f"f={fi}: sharp upper-contour beak spike detected (max d1={d1.max():.1f})"
        assert float(np.max(np.abs(d2))) <= 6.0, f"f={fi}: jagged upper-contour curvature (max |d2|={np.max(np.abs(d2)):.1f})"

        # Full upper-to-lower bust contour must also have zero shark-fin step jump
        d1_full = np.diff(full_bust)
        d2_full = np.diff(full_bust, 2)
        assert float(np.max(np.abs(d1_full))) <= 6.0, (
            f"f={fi}: shark-fin step jump in bust contour (max |d1|={np.max(np.abs(d1_full)):.1f})"
        )
        assert float(np.max(np.abs(d2_full))) <= 6.0, (
            f"f={fi}: sharp curvature discontinuity in bust contour (max |d2|={np.max(np.abs(d2_full)):.1f})"
        )

    # Condition ordering on real O1_side: sports < bra < bikini < none
    c_eff: dict[str, float] = {"none": eff_by_vol[743.54]}
    for cond in ("sports", "bra", "bikini"):
        rc = warp.warp_video_self_refine(
            arr,
            fps=fps,
            volume_ml=743.54,
            condition=cond,
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            track=tr,
            warp_mode="additive",
            compact_output=True,
        )
        assert rc.applied is True
        assert rc.telemetry["warp_engine"] == "svf_3d_v040"
        assert rc.telemetry["bg_lock_strategy"] == "unified_3d_svf"
        assert rc.telemetry["min_det_j"] >= 0.20
        c_eff[cond] = float(rc.telemetry["effective_disp_px"])
    assert c_eff["sports"] < c_eff["bra"] < c_eff["bikini"] < c_eff["none"], f"O1 condition order broken: {c_eff}"

    # Fast pure-CPU SVF latency check (both end-to-end warp/frame and cached build_3d_svf_field microbench)
    ms_per_frame = (warp_dt_743 / float(arr.shape[0])) * 1000.0
    assert ms_per_frame < 250.0, f"O1_side pure-CPU warp too slow: {ms_per_frame:.2f} ms/frame"

    svf_cache = Surface3DGeometryCache()
    d_bench = _const_disp_mm(0.0, 22.0, 4.0)
    _ = build_3d_svf_field(d_bench, d_bench, math.radians(82.0), 0.0, cache=svf_cache)
    t_svf0 = time.perf_counter()
    for _ in range(50):
        _ = build_3d_svf_field(d_bench, d_bench, math.radians(82.0), 0.0, cache=svf_cache)
    svf_ms = ((time.perf_counter() - t_svf0) / 50.0) * 1000.0
    assert svf_ms < 15.0, f"Cached pure-CPU build_3d_svf_field too slow: {svf_ms:.2f} ms/frame"

    # Zero PyTorch anywhere in process
    assert "torch" not in sys.modules


# =============================================================================
# Test 7 — R2 Audit Regression Suite (Astra + Opus + User Shark-Fin Findings)
# =============================================================================


def _cell_four_corner_det_j_f64(dx_f64: np.ndarray, dy_f64: np.ndarray) -> np.ndarray:
    """Return (H-1, W-1, 4) float64 4-corner Jacobian determinants for backward map (x - dx, y - dy)."""
    mx = np.arange(dx_f64.shape[1], dtype=np.float64)[None, :] - dx_f64
    my = np.arange(dx_f64.shape[0], dtype=np.float64)[:, None] - dy_f64
    dx_t = mx[:-1, 1:] - mx[:-1, :-1]
    dy_t = my[:-1, 1:] - my[:-1, :-1]
    dx_b = mx[1:, 1:] - mx[1:, :-1]
    dy_b = my[1:, 1:] - my[1:, :-1]
    dx_l = mx[1:, :-1] - mx[:-1, :-1]
    dy_l = my[1:, :-1] - my[:-1, :-1]
    dx_r = mx[1:, 1:] - mx[:-1, 1:]
    dy_r = my[1:, 1:] - my[:-1, 1:]
    return np.stack(
        [
            dx_t * dy_l - dy_t * dx_l,
            dx_t * dy_r - dy_t * dx_r,
            dx_b * dy_l - dy_b * dx_l,
            dx_b * dy_r - dy_b * dx_r,
        ],
        axis=-1,
    )


def test_v040_r2_border_clipped_remap_det_j_invariant():
    """Astra P0-1: Border-clipped remap preserves float64 4-corner detJ >= 0.20 with 0 collapsed cells on all 4 borders."""
    h, w, ppm = 360, 400, 0.8
    rng = np.random.default_rng(2026)
    img_u8 = rng.integers(20, 235, size=(h, w, 3), dtype=np.uint8)

    border_cases = (
        ("top_exact_repro", 200.0, 75.0, _const_disp_mm(0.0, -25.0, 0.0)),
        ("bottom_border", 200.0, float(h - 75), _const_disp_mm(0.0, 25.0, 0.0)),
        ("left_border", 75.0, 180.0, _const_disp_mm(25.0, 0.0, 0.0)),
        ("right_border", float(w - 75), 180.0, _const_disp_mm(-25.0, 0.0, 0.0)),
        ("top_left_corner", 75.0, 75.0, _const_disp_mm(25.0, -25.0, 0.0)),
    )

    for label, ox, oy, disp in border_cases:
        svf_res = build_3d_svf_field(disp, disp, 0.0, 0.0)
        samp = _sample_svf_field_to_roi(svf_res, ox, oy, ppm, h, w)
        assert samp is not None, f"{label}: failed to sample SVF field"
        x0, y0, x1, y1, dx_raw, dy_raw, sup_roi, lm_roi = samp

        # Confirm exact repro actually touches the frame boundary before border guard
        if label == "top_exact_repro":
            assert y0 == 0 and float(np.max(dy_raw)) > 10.0

        out_u8 = img_u8.copy()
        zero_fb: list[bool] = []
        _, _, _, _, _, min_det_j_px, eff_disp_px, captured = _finalize_and_remap_roi(
            img_u8,
            out_u8,
            x0,
            y0,
            x1,
            y1,
            dx_raw.copy(),
            dy_raw.copy(),
            sup_roi.copy(),
            lm_roi.copy(),
            None,
            has_external_matte=False,
            capture_field=True,
            zero_fallback_out=zero_fb,
        )
        assert captured is not None
        eff_dx, eff_dy = captured
        assert not zero_fb, f"{label}: unexpected zero-field fallback"
        assert eff_disp_px > 2.0, f"{label}: border guard crushed displacement to {eff_disp_px:.3f} px"
        assert min_det_j_px >= 0.20, f"{label}: reported min_det_j_px={min_det_j_px:.4f} < 0.20"

        # Reconstruct exact clipped (map_x, map_y) used by cv2.remap and verify float64 4-corner Jacobian invariant
        max_shift = int(math.ceil(max(eff_disp_px, 2.0))) + 4
        sx0, sy0 = max(0, x0 - max_shift), max(0, y0 - max_shift)
        sx1, sy1 = min(w, x1 + max_shift), min(h, y1 + max_shift)
        x_local = np.arange(x0 - sx0, x1 - sx0, dtype=np.float32)[None, :]
        y_local = np.arange(y0 - sy0, y1 - sy0, dtype=np.float32)[:, None]
        map_x = np.clip(x_local - eff_dx, np.float32(0.0), np.float32(sx1 - sx0 - 1))
        map_y = np.clip(y_local - eff_dy, np.float32(0.0), np.float32(sy1 - sy0 - 1))
        clip_dx64 = x_local.astype(np.float64) - map_x.astype(np.float64)
        clip_dy64 = y_local.astype(np.float64) - map_y.astype(np.float64)

        det_min_f64 = compute_pixel_det_j_min(clip_dx64, clip_dy64)
        assert det_min_f64 >= 0.20, f"{label}: clipped remap float64 detJ={det_min_f64:.4f} < 0.20"
        corners = _cell_four_corner_det_j_f64(clip_dx64, clip_dy64)
        collapsed_cells = int(np.sum(np.any(corners < 0.20, axis=-1)))
        assert collapsed_cells == 0, f"{label}: {collapsed_cells} collapsed/folded cells (min={corners.min():.4f})"


def test_v040_r2_auto_occlusion_no_shark_fin_and_static_bg_dis_gate():
    """User P0 Shark-Fin + False DIS Blobs: smooth contour with 0/255 occluded region (auto),
    clean hard alpha-over (external), and 0 false-positive DIS blobs on jumping person vs textured wall."""
    # --- Part A: Half-occluded moving silhouette ---
    h, w = 240, 240
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg = np.stack(
        [
            np.clip(38 + 10 * np.sin(xx * 0.11), 15, 70).astype(np.uint8),
            np.clip(52 + 10 * np.cos(yy * 0.11), 20, 85).astype(np.uint8),
            np.clip(78 + 12 * np.sin((xx + yy) * 0.08), 35, 110).astype(np.uint8),
        ],
        axis=-1,
    )
    sil_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(sil_u8, (88, 124), (72, 62), 0, 0, 360, 255, -1)
    alpha_full = cv2.GaussianBlur(sil_u8.astype(np.float32) / 255.0, (5, 5), 1.0)
    fg_tex = np.stack(
        [
            np.clip(215 + 15 * np.sin(xx * 0.15), 180, 245).astype(np.uint8),
            np.clip(185 + 15 * np.cos(yy * 0.15), 150, 220).astype(np.uint8),
            np.clip(210 + 12 * np.sin((xx - yy) * 0.12), 180, 240).astype(np.uint8),
        ],
        axis=-1,
    )
    img_auto = np.clip(
        np.rint(fg_tex.astype(np.float32) * alpha_full[..., None] + bg.astype(np.float32) * (1.0 - alpha_full[..., None])),
        0,
        255,
    ).astype(np.uint8)

    # Smooth upward displacement concentrated over silhouette
    x0, y0, x1, y1 = 16, 20, 220, 220
    rh, rw = y1 - y0, x1 - x0
    ry, rx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    sup_roi = np.exp(-(((rx - 108.0) / 72.0) ** 2 + ((ry - 120.0) / 68.0) ** 2)).astype(np.float32)
    dx_roi = np.zeros((rh, rw), dtype=np.float32)
    dy_roi = (-18.0 * sup_roi).astype(np.float32)
    lm_roi = (sup_roi > 0.25).astype(np.float32)

    # Occlusion covering lower half of the moving silhouette (y >= 124)
    occ_full = np.zeros((h, w), dtype=np.float32)
    occ_full[124:, :] = 1.0

    # 1) has_external_matte=False (auto occlusion): smooth ramp, ZERO shark-fin jump, exact 0/255 inside occ
    out_auto = img_auto.copy()
    _finalize_and_remap_roi(
        img_auto,
        out_auto,
        x0,
        y0,
        x1,
        y1,
        dx_roi.copy(),
        dy_roi.copy(),
        sup_roi.copy(),
        lm_roi.copy(),
        occ_full,
        has_external_matte=False,
        compositor_alpha_full=alpha_full,
    )
    assert int(np.max(np.abs(out_auto.astype(np.int16) - img_auto.astype(np.int16))[occ_full > 0.35])) == 0
    # Upper unoccluded region must actually warp visibly
    assert int(np.max(np.abs(out_auto[50:105].astype(np.int16) - img_auto[50:105].astype(np.int16)))) > 60

    def _right_contour(img: np.ndarray, y_lo: int = 75, y_hi: int = 165) -> np.ndarray:
        fg_det = img[:, :, 0].astype(np.int16) > 130
        xs_c = []
        for y in range(y_lo, y_hi):
            hits = np.where(fg_det[y, 60:210])[0]
            xs_c.append(60 + int(hits[-1]) if len(hits) else 60)
        return np.asarray(xs_c, dtype=np.float64)

    c_auto = _right_contour(out_auto, 80, 155)
    d1_auto = np.abs(np.diff(c_auto))
    d2_auto = np.abs(np.diff(c_auto, 2))
    assert float(d1_auto.max()) <= 4.0, f"Shark-fin contour step in auto occlusion: max |d1|={d1_auto.max():.1f}"
    assert float(d2_auto.max()) <= 4.0, f"Shark-fin curvature jump in auto occlusion: max |d2|={d2_auto.max():.1f}"

    # 2) has_external_matte=True: hard alpha-over preserves opaque green occluder bar cleanly right up to boundary
    img_ext = img_auto.copy()
    occ_bar = np.zeros((h, w), dtype=np.float32)
    occ_bar[118:150, 95:195] = 1.0
    img_ext[occ_bar > 0.5] = (18, 225, 42)  # Distinct saturated green foreground occluder
    out_ext = img_ext.copy()
    _finalize_and_remap_roi(
        img_ext,
        out_ext,
        x0,
        y0,
        x1,
        y1,
        dx_roi.copy(),
        dy_roi.copy(),
        sup_roi.copy(),
        lm_roi.copy(),
        occ_bar,
        has_external_matte=True,
        compositor_alpha_full=alpha_full,
    )
    # Exact 0/255 inside external occluder
    assert int(np.max(np.abs(out_ext.astype(np.int16) - img_ext.astype(np.int16))[occ_bar > 0.5])) == 0
    # Immediately below the occluder bar (y=151..164, where upward warp samples unoccluded pixels below),
    # warp stays active right up to the hard edge (no wide auto-occlusion distance-ramp pullback!)
    below_diff = int(
        np.max(np.abs(out_ext[151:164, 100:170].astype(np.int16) - img_ext[151:164, 100:170].astype(np.int16)))
    )
    assert below_diff > 40, f"External hard alpha-over over-suppressed warp near occluder edge: diff={below_diff}"
    # Zero saturated green occluder bleed into shifted unoccluded silhouette above bar
    above_zone = out_ext[90:117, 95:195]
    green_dom = (above_zone[:, :, 1].astype(np.int16) - np.maximum(above_zone[:, :, 0], above_zone[:, :, 2]).astype(np.int16))
    assert int(green_dom.max()) < 25, f"Green occluder bled into shifted silhouette: max green dominance={green_dom.max()}"

    # --- Part B: Vertically jumping person (±24 px) against stationary textured wall -> 0 false DIS blobs ---
    n_j, hj, wj = 18, 384, 384
    yy_j, xx_j = np.mgrid[0:hj, 0:wj]
    # High-contrast stationary checkerboard wall (stresses DIS flow discontinuity against moving silhouette)
    tile_w = (((xx_j // 16) + (yy_j // 16)) & 1).astype(np.uint8)
    wall = np.where(
        tile_w[..., None] == 0,
        np.array([210, 195, 175], dtype=np.uint8),
        np.array([62, 74, 96], dtype=np.uint8),
    )

    for yaw_deg in (85.0, 0.0):
        frames_j = np.empty((n_j, hj, wj, 3), dtype=np.uint8)
        masks_j = np.zeros((n_j, hj, wj), dtype=np.float32)
        poses_j: list[dict] = []
        for f in range(n_j):
            dy_j = 24.0 * math.sin(2.0 * math.pi * 2.0 * (f / float(n_j)))
            cx_j, cy_j = wj * 0.5, hj * 0.5 + dy_j
            xy_j, cf_j = _make_coco17_pose(cx_j, cy_j, scale=0.85, yaw_deg=yaw_deg)
            # Zero elbow/wrist confidence so pose capsules are disabled -> cleanly isolates DIS outlier gate!
            cf_j[7:11] = 0.0
            poses_j.append(_pose_to_openpose(xy_j, cf_j, wj, hj))

            fr = wall.copy()
            fg_m = np.zeros((hj, wj), dtype=np.uint8)
            if yaw_deg > 45.0:
                cv2.circle(fg_m, (int(round(cx_j + 15.0)), int(round(cy_j - 105.0))), 28, 1, -1)
                cv2.ellipse(fg_m, (int(round(cx_j + 5.0)), int(round(cy_j + 15.0))), (48, 120), 0, 0, 360, 1, -1)
                cv2.ellipse(fg_m, (int(round(cx_j + 52.0)), int(round(cy_j - 12.0))), (32, 24), 0, 0, 360, 1, -1)
            else:
                cv2.circle(fg_m, (int(round(cx_j)), int(round(cy_j - 105.0))), 28, 1, -1)
                cv2.ellipse(fg_m, (int(round(cx_j)), int(round(cy_j + 15.0))), (64, 120), 0, 0, 360, 1, -1)
            # Solid dark jumper silhouette (realistic low-texture clothing against textured wall)
            fr[fg_m > 0] = (32, 38, 62)
            frames_j[f] = fr
            masks_j[f] = fg_m.astype(np.float32)

        tr_j = tracker.analyze_video_track(
            frames_j,
            fps=24.0,
            pose_keypoints=poses_j,
            person_mask=masks_j,
            bg_lock_mode="external_only",
        )
        assert tr_j.has_eligible_subject is True
        sh_j = tr_j.shots[0]
        assert float(sh_j.occ_coverage.max()) == 0.0, (
            f"yaw={yaw_deg}: false-positive DIS occlusion on stationary wall/front bust: max occ_cov={sh_j.occ_coverage.max():.4f}"
        )
        if tr_j.occ_patches is not None:
            assert all(p is None for p in tr_j.occ_patches), f"yaw={yaw_deg}: unexpected DIS occlusion patches"
        elif tr_j.occlusion_mask is not None and tr_j.occlusion_mask.size > 0:
            assert float(tr_j.occlusion_mask.max()) == 0.0, f"yaw={yaw_deg}: unexpected DIS occlusion mask pixels"


def test_v040_r2_far_lobe_50_to_65_deg_and_tilt_visibility():
    """Opus P1-1: Far-lobe N3 displacement remains smoothly positive across 45..65 deg yaw and -20 deg tilt."""
    rest_L, rest_R = get_canonical_rest()
    d10 = _const_disp_mm(0.0, 10.0, 0.0)
    ppm = 0.80

    def _far_lobe_disp_mm(yaw_deg: float, tilt_deg: float) -> float:
        yr = math.radians(yaw_deg)
        tr = math.radians(tilt_deg)
        svf_res = build_3d_svf_field(d10, d10, yr, tr)
        samp = _sample_svf_field_to_roi(svf_res, 250.0, 250.0, ppm, 500, 500)
        assert samp is not None
        x0, y0, x1, y1, dx, dy, _, _ = samp
        far_sd = "L" if yaw_deg >= 0.0 else "R"
        far_sw = {"L": 1.0, "R": 0.0} if far_sd == "L" else {"L": 0.0, "R": 1.0}
        ax, ay = _project_n3_apex_xy(250.0, 250.0, rest_L, rest_R, far_sw, yr, tr, ppm)
        _, dy_n3, ok = solve_rendered_n3_displacement(ax, ay, x0, y0, x1, y1, dx, dy)
        assert ok is True, f"Far-lobe N3 solver failed at yaw={yaw_deg}, tilt={tilt_deg}"
        return float(-dy_n3 / ppm)

    for sign in (+1.0, -1.0):
        vals: dict[float, float] = {}
        for deg in (45.0, 50.0, 55.0, 60.0, 65.0):
            vals[deg] = _far_lobe_disp_mm(sign * deg, 0.0)
            assert vals[deg] > 0.0, f"Far lobe frozen at yaw={sign * deg}"

        assert vals[45.0] > 8.5, f"sign={sign}: 45 deg far lobe {vals[45.0]:.3f} mm <= 8.5 mm"
        assert vals[50.0] > 8.5, f"sign={sign}: 50 deg far lobe {vals[50.0]:.3f} mm <= 8.5 mm"
        assert vals[55.0] > 8.5, f"sign={sign}: 55 deg far lobe {vals[55.0]:.3f} mm <= 8.5 mm"
        assert vals[60.0] > 7.0, f"sign={sign}: 60 deg far lobe {vals[60.0]:.3f} mm <= 7.0 mm"
        assert vals[65.0] > 2.5, f"sign={sign}: 65 deg far lobe {vals[65.0]:.3f} mm <= 2.5 mm"
        assert vals[45.0] >= vals[50.0] - 0.1 and vals[50.0] >= vals[55.0] - 0.1
        assert vals[55.0] > vals[60.0] > vals[65.0]

        tilt_val = _far_lobe_disp_mm(sign * 45.0, -20.0)
        assert tilt_val > 8.5, f"sign={sign}: 45 deg / tilt=-20 deg far lobe {tilt_val:.3f} mm <= 8.5 mm"


def test_v040_r2_x_scale_continuity_and_primary_n3_stepped_hold_parity():
    """Astra P1-3 & P1-4: Smooth x_scale across 55..58 deg, +50 deg N3 gain in [0.88, 1.12],
    zero apex jump across 50.3->50.4 deg, and stepped-hold REF parity vs cli._prepare_guide_context (0 mL)."""
    from types import SimpleNamespace

    # 1) compute_frontal_x_scale sweep across 55.0..58.0 deg (0.1 deg steps, esp. 56.6 -> 56.7 deg)
    ppm = 0.80
    sh_half_mm = 132.0  # Narrower shoulders so frontal x_scale ~ 0.77 instead of 1.0
    vert20 = _const_disp_mm(0.0, 20.0, 0.0)
    degs_xs = np.round(np.arange(55.0, 58.0 + 1e-9, 0.1), 2)
    prev_xs: float | None = None
    prev_field = None
    for d_val in degs_xs:
        yr = math.radians(float(d_val))
        sh_half_px = sh_half_mm * abs(math.cos(yr)) * ppm
        pose_f = {"l_sh": (200.0 + sh_half_px, 140.0, 0.95), "r_sh": (200.0 - sh_half_px, 140.0, 0.95)}
        stub_shot = SimpleNamespace(
            detection_method="onnx_cpu",
            px_per_mm=ppm,
            length=6,
            yaw_rad=np.full(6, yr, dtype=np.float32),
            pose_per_frame=[pose_f] * 6,
        )
        xs = compute_frontal_x_scale(stub_shot)
        assert 0.72 <= xs <= 1.0
        cur_field = build_3d_svf_field(vert20, vert20, yr, 0.0, x_scale=xs, compute_latent=False)
        if prev_xs is not None and prev_field is not None:
            d_xs = abs(xs - prev_xs)
            f_jump = float(
                np.max(np.hypot(cur_field.du_inv_mm - prev_field.du_inv_mm, cur_field.dv_inv_mm - prev_field.dv_inv_mm))
            )
            assert d_xs < 0.005, f"x_scale jumped {d_xs:.5f} at {d_val} deg"
            assert f_jump <= 0.40, f"x_scale-induced field jump {f_jump:.4f} mm (> 0.40 mm) at {d_val} deg"
        prev_xs = xs
        prev_field = cur_field

    # 2) Direct project_primary_n3_lobe_xy continuity across 45..55 deg (esp. 50.3 -> 50.4 deg)
    rest_L, rest_R = get_canonical_rest()
    prev_ap: tuple[float, float] | None = None
    for d_val in np.round(np.arange(45.0, 55.0 + 1e-9, 0.1), 2):
        yr = math.radians(float(d_val))
        sw = _side_visibility_weights_for_yaw(yr)
        ax, ay = project_primary_n3_lobe_xy(200.0, 200.0, rest_L, rest_R, sw, yr, 0.0, ppm, x_scale=0.88)
        if prev_ap is not None:
            step_px = math.hypot(ax - prev_ap[0], ay - prev_ap[1])
            assert step_px < 2.0, f"Primary N3 apex jumped {step_px:.2f} px at {d_val} deg"
        prev_ap = (ax, ay)

    # 3) End-to-end production N3 gain at +50 deg in [0.88, 1.12] & smooth apex across 50.3 -> 50.4 deg
    n_p = 10
    yaw_series_p = np.array([49.8, 50.0, 50.1, 50.2, 50.3, 50.4, 50.5, 50.6, 50.8, 51.0], dtype=np.float64)
    frames_p, masks_p, poses_p = _make_textured_person_clip(
        n=n_p, h=384, w=384, hop_amp=0.0, yaw_deg_series=yaw_series_p, seed=142
    )
    tr_p = tracker.analyze_video_track(
        frames_p, fps=24.0, pose_keypoints=poses_p, person_mask=masks_p, bg_lock_mode="external_only"
    )
    assert tr_p.has_eligible_subject is True
    _mark_internal_mattes(tr_p)
    sh_p = tr_p.shots[0]
    sh_p.yaw_rad = np.deg2rad(yaw_series_p).astype(np.float32)
    sh_p.w_yaw = np.ones(n_p, dtype=np.float32)
    sh_p.w_track = np.ones(n_p, dtype=np.float32)
    sh_p.w_pose = np.ones(n_p, dtype=np.float32)
    sh_p.w_visible = np.ones(n_p, dtype=np.float32)
    sh_p.is_quasi_static_occ = np.zeros(n_p, dtype=bool)
    sh_p.tracker_noise_px = 0.05

    sim_p = simulate_from_activity(534.21, "none", "jump_rope", frames=n_p, fps=24.0, confirm_adult_character=True)
    d10_m = {k: (0.0, 0.010, 0.0) for k in MOVING_CONTROL_POINTS}
    sim_p.displacements_L = [dict(d10_m) for _ in range(n_p)]
    sim_p.displacements_R = [dict(d10_m) for _ in range(n_p)]

    r_p = warp.warp_video_self_refine(
        frames_p,
        fps=24.0,
        volume_ml=534.21,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_p,
        motion_override=sim_p,
        bg_lock_mode="auto",
        warp_mode="additive",
        compact_output=True,
    )
    assert r_p.applied is True
    exp_dy_50 = -10.0 * float(sh_p.px_per_mm)
    idx_50 = 1  # exact +50.0 deg
    assert bool(r_p.telemetry["apex_valid_mask"][idx_50]) is True
    gain_50 = float(r_p.telemetry["rendered_n3_dy_series_px"][idx_50]) / exp_dy_50
    assert 0.88 <= gain_50 <= 1.12, f"Production N3 gain at +50 deg out of [0.88, 1.12]: {gain_50:.4f}"

    ap_x = np.asarray(r_p.telemetry["apex_x_series_px"], dtype=np.float64)
    ap_y = np.asarray(r_p.telemetry["apex_y_series_px"], dtype=np.float64)
    step_503_504 = math.hypot(float(ap_x[5] - ap_x[4]), float(ap_y[5] - ap_y[4]))
    assert step_503_504 < 2.0, f"50.3->50.4 deg apex jump {step_503_504:.2f} px (>= 2.0 px)"

    # 4) Stepped-hold REF drift vs cli._prepare_guide_context 0 mL < 0.5 px
    n_h = 12
    yaw_hold = np.linspace(38.0, 62.0, n_h)
    frames_h, masks_h, poses_h = _make_textured_person_clip(
        n=n_h, h=384, w=384, hop_amp=0.0, yaw_deg_series=yaw_hold, seed=143
    )
    tr_h = tracker.analyze_video_track(
        frames_h, fps=24.0, pose_keypoints=poses_h, person_mask=masks_h, bg_lock_mode="external_only"
    )
    assert tr_h.has_eligible_subject is True
    _mark_internal_mattes(tr_h)
    sh_h = tr_h.shots[0]
    sh_h.yaw_rad = np.deg2rad(yaw_hold).astype(np.float32)
    sh_h.cadence_mode = "stepped_foreground"
    sh_h.fg_hold_mask = np.array([(i % 2) == 1 for i in range(n_h)], dtype=bool)
    sh_h.w_yaw = np.ones(n_h, dtype=np.float32)
    sh_h.w_track = np.ones(n_h, dtype=np.float32)
    sh_h.w_pose = np.ones(n_h, dtype=np.float32)
    sh_h.w_visible = np.ones(n_h, dtype=np.float32)
    sh_h.is_quasi_static_occ = np.zeros(n_h, dtype=bool)
    sh_h.tracker_noise_px = 0.05

    sim_h = simulate_from_activity(534.21, "none", "jump_rope", frames=n_h, fps=24.0, confirm_adult_character=True)
    sim_h.displacements_L = [dict(d10_m) for _ in range(n_h)]
    sim_h.displacements_R = [dict(d10_m) for _ in range(n_h)]

    r_act = warp.warp_video_self_refine(
        frames_h,
        fps=24.0,
        volume_ml=534.21,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_h,
        motion_override=sim_h,
        bg_lock_mode="auto",
        warp_mode="additive",
        compact_output=True,
    )
    r_z0 = warp.warp_video_self_refine(
        frames_h,
        fps=24.0,
        volume_ml=0.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_h,
        bg_lock_mode="auto",
        warp_mode="additive",
        compact_output=True,
    )
    assert r_act.applied is True and r_z0.applied is False
    ctx_act = cli._prepare_guide_context(frames_h, r_act, tr_h, volume_ml=534.21, condition="none", fps=24.0)
    ctx_z0 = cli._prepare_guide_context(frames_h, r_z0, tr_h, volume_ml=0.0, condition="none", fps=24.0)
    valid_both = ctx_act["apex_valid"] & ctx_z0["apex_valid"]
    assert int(valid_both.sum()) == n_h
    ref_drift = np.hypot(ctx_act["anchor_x"] - ctx_z0["anchor_x"], ctx_act["anchor_y"] - ctx_z0["anchor_y"])
    assert float(ref_drift.max()) < 0.5, f"Stepped-hold REF drift vs 0 mL = {ref_drift.max():.3f} px (>= 0.5 px)"


def test_v040_r2_uniform_fractional_alpha_no_false_disocclusion():
    """Astra P2: Uniform fractional alpha=0.5 translated by 1 px reports unobserved_disocc_frac == 0.0."""
    h, w = 128, 128
    rng = np.random.default_rng(77)
    img_u8 = rng.integers(30, 225, size=(h, w, 3), dtype=np.uint8)
    alpha_half = np.full((h, w), 0.5, dtype=np.float32)
    x0, y0, x1, y1 = 32, 32, 96, 96
    rh, rw = y1 - y0, x1 - x0
    ones_roi = np.ones((rh, rw), dtype=np.float32)

    for dx_val, dy_val in ((1.0, 0.0), (0.0, -1.0)):
        out_u8 = img_u8.copy()
        unobs: list[float] = []
        _finalize_and_remap_roi(
            img_u8,
            out_u8,
            x0,
            y0,
            x1,
            y1,
            np.full((rh, rw), dx_val, dtype=np.float32),
            np.full((rh, rw), dy_val, dtype=np.float32),
            ones_roi.copy(),
            ones_roi.copy(),
            None,
            has_external_matte=False,
            compositor_alpha_full=alpha_half,
            shot_clean_plate=None,
            unobserved_disocc_out=unobs,
        )
        assert unobs == [0.0], f"Uniform alpha=0.5 shift ({dx_val},{dy_val}) falsely flagged disocclusion: {unobs}"

    # Contrast: genuinely vacated opaque edge with shot_clean_plate=None still reports unobserved_disocc_frac == 1.0
    alpha_edge = np.zeros((h, w), dtype=np.float32)
    alpha_edge[:, :64] = 1.0
    out_edge = img_u8.copy()
    unobs_edge: list[float] = []
    _finalize_and_remap_roi(
        img_u8,
        out_edge,
        x0,
        y0,
        x1,
        y1,
        np.full((rh, rw), -6.0, dtype=np.float32),
        np.zeros((rh, rw), dtype=np.float32),
        ones_roi.copy(),
        ones_roi.copy(),
        None,
        has_external_matte=False,
        compositor_alpha_full=alpha_edge,
        shot_clean_plate=None,
        unobserved_disocc_out=unobs_edge,
    )
    assert unobs_edge == [1.0], f"Real vacated silhouette edge should report 1.0 unobserved disocclusion, got {unobs_edge}"


def test_v040_r2_tier1_clean_plate_cam_known_pan_fade_bystander_and_collapsed_frames(
    monkeypatch: pytest.MonkeyPatch,
):
    """Opus P1-2 + Astra P1-5 + Astra P2: cam_motion_known gate, panning union canvas,
    60% linear fade + flicker rejection, and collapsed-matte/bystander exclusion in pipeline.py."""
    from natupy_comfy.warp import pipeline as warp_pipeline

    # --- 1) ShotTrack.cam_motion_known == False when camera_stabilize=False -> skips Tier-1 in pipeline.py ---
    frames_c, masks_c, poses_c = _make_textured_person_clip(n=10, h=384, w=384, hop_amp=14.0, seed=501)
    tr_nostab = tracker.analyze_video_track(
        frames_c,
        fps=24.0,
        pose_keypoints=poses_c,
        person_mask=masks_c,
        bg_lock_mode="external_only",
        camera_stabilize=False,
    )
    assert tr_nostab.has_eligible_subject is True
    assert tr_nostab.shots[0].cam_motion_known is False
    assert tr_nostab.to_summary_dict()["shots"][0]["cam_motion_known"] is False
    _mark_internal_mattes(tr_nostab)
    tr_nostab.shots[0].tracker_noise_px = 0.05

    t1_calls: list[int] = []
    real_build_t1 = warp_pipeline.build_shot_clean_plate

    def _spy_build_t1(*args, **kwargs):
        t1_calls.append(1)
        return real_build_t1(*args, **kwargs)

    monkeypatch.setattr(warp_pipeline, "build_shot_clean_plate", _spy_build_t1)
    r_nostab = warp.warp_video_self_refine(
        frames_c,
        fps=24.0,
        volume_ml=534.21,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_nostab,
        bg_lock_mode="auto",
        warp_mode="additive",
        compact_output=True,
    )
    assert r_nostab.applied is True
    assert len(t1_calls) == 0, "Tier-1 build_shot_clean_plate must be skipped when cam_motion_known is False"

    # --- 2) Panning [0, 24, 48] union canvas recovers frame 2 exterior pixel x=32 (max_err < 2/255) ---
    hp, wp = 120, 160
    cam_dx = np.array([0.0, 24.0, 48.0], dtype=np.float32)
    cam_dy = np.zeros(3, dtype=np.float32)
    # World coordinates cover x_ref in [-64 .. wp+32] via offset ox_w = 64
    ox_w = 64
    wy, wx = np.mgrid[0:hp, 0 : (wp + 96)].astype(np.float32)
    world_p = np.stack(
        [
            np.clip(np.rint(55.0 + 160.0 * (0.5 + 0.5 * np.sin(wx * 0.13 + wy * 0.05))), 0, 255).astype(np.uint8),
            np.clip(np.rint(65.0 + 150.0 * (0.5 + 0.5 * np.cos(wx * 0.09 - wy * 0.07))), 0, 255).astype(np.uint8),
            np.clip(np.rint(85.0 + 140.0 * (0.5 + 0.5 * np.sin((wx + wy) * 0.08))), 0, 255).astype(np.uint8),
        ],
        axis=-1,
    )
    frames_pan = np.empty((3, hp, wp, 3), dtype=np.uint8)
    gt_pan = np.empty((3, hp, wp, 3), dtype=np.float32)
    mattes_pan: list[np.ndarray] = []
    for lt in range(3):
        shift_i = int(cam_dx[lt])
        # x_ref = x_lt - shift_i => world idx = x_ref + ox_w = x_lt + (ox_w - shift_i)
        bg_lt = world_p[:, ox_w - shift_i : ox_w - shift_i + wp].copy()
        gt_pan[lt] = bg_lt.astype(np.float32) / 255.0
        m_lt = np.zeros((hp, wp), dtype=np.float32)
        if lt < 2:
            m_lt[35:85, 95:130] = 1.0  # Far away from x=8 (which corresponds to x_ref=-16 -> frame 2 x=32)
        else:
            m_lt[35:85, 18:52] = 1.0  # Covers x=32 in frame 2!
        fr_lt = bg_lt.copy()
        fr_lt[m_lt > 0.5] = (255, 0, 0)
        frames_pan[lt] = fr_lt
        mattes_pan.append(m_lt)

    plate_pan = build_shot_clean_plate(
        frames_pan, mattes_pan, cam_cum_dx=cam_dx, cam_cum_dy=cam_dy, sample_stride=1, dilate_px=3
    )
    assert plate_pan is not None
    assert plate_pan.ref_x0 < 0, f"Expected union canvas extending to negative x_ref, got ref_x0={plate_pan.ref_x0}"
    bg_p2, val_p2 = plate_pan.sample_for_frame(2, 24, 45, 44, 75)
    # x=32 is local column 32 - 24 = 8
    assert bool(val_p2[:, 8].all()), "Frame 2 exterior pixel x=32 was not marked valid in panning union canvas"
    err_x32 = float(np.max(np.abs(bg_p2[:, 8] - gt_pan[2, 45:75, 32])))
    assert err_x32 < (2.0 / 255.0), f"Frame 2 x=32 recovery max error {err_x32 * 255.0:.2f}/255 (>= 2/255)"

    # --- 3) 60% linear lighting fade MAE < 10/255 + high-variance flickering pixel valid_frac == 0 ---
    nf, hf, wf = 10, 128, 128
    yf, xf = np.mgrid[0:hf, 0:wf].astype(np.float32)
    base_bg = np.stack(
        [
            0.35 + 0.20 * np.sin(xf * 0.10) * np.cos(yf * 0.08),
            0.55 + 0.18 * np.cos(xf * 0.07 + yf * 0.09),
            0.70 + 0.15 * np.sin((xf - yf) * 0.08),
        ],
        axis=-1,
    ).astype(np.float32)
    frames_fade = np.empty((nf, hf, wf, 3), dtype=np.uint8)
    gt_fade = np.empty((nf, hf, wf, 3), dtype=np.float32)
    mattes_fade: list[np.ndarray] = []
    for lt in range(nf):
        gain_lt = 1.0 - 0.60 * (float(lt) / float(nf - 1))  # 1.0 -> 0.40 (60% linear fade)
        bg_lt_f = np.clip(base_bg * np.float32(gain_lt), 0.0, 1.0)
        gt_fade[lt] = bg_lt_f
        fr_lt = np.clip(np.rint(bg_lt_f * 255.0), 0, 255).astype(np.uint8)
        m_lt = np.zeros((hf, wf), dtype=np.float32)
        cx_m = int(round(28 + lt * 7.5))
        cv2.ellipse(m_lt, (cx_m, 64), (16, 26), 0, 0, 360, 1.0, -1)
        fr_lt[m_lt > 0.5] = (255, 0, 0)
        frames_fade[lt] = fr_lt
        mattes_fade.append(m_lt)

    plate_fade = build_shot_clean_plate(frames_fade, mattes_fade, sample_stride=1, dilate_px=5)
    assert plate_fade is not None
    vac_last = mattes_fade[-1] > 0.5
    src_last_f32 = frames_fade[-1].astype(np.float32) / 255.0
    bg_fade_rec, unobs_fade = resolve_clean_plate_roi(
        src_last_f32,
        mattes_fade[-1],
        shot_plate=plate_fade,
        lt=nf - 1,
        x0=0,
        y0=0,
        x1=wf,
        y1=hf,
        vacated_mask=vac_last,
    )
    assert unobs_fade == 0.0, f"Expected full Tier-1 coverage on 60% fade, got unobs={unobs_fade}"
    fade_mae = float(np.mean(np.abs(bg_fade_rec[vac_last] - gt_fade[-1][vac_last])))
    assert fade_mae < (10.0 / 255.0), f"60% fade Tier-1 MAE {fade_mae * 255.0:.2f}/255 (>= 10/255)"

    # High-variance flickering patch in stable scene -> invalidated cleanly (valid_frac == 0.0)
    frames_flk = np.empty((nf, hf, wf, 3), dtype=np.uint8)
    mattes_flk: list[np.ndarray] = []
    for lt in range(nf):
        fr_f = np.clip(np.rint(base_bg * 255.0), 0, 255).astype(np.uint8)
        fr_f[20:40, 20:40] = (240, 240, 240) if (lt % 2 == 0) else (15, 15, 15)
        m_f = np.zeros((hf, wf), dtype=np.float32)
        m_f[85:115, 85:115] = 1.0
        frames_flk[lt] = fr_f
        mattes_flk.append(m_f)
    plate_flk = build_shot_clean_plate(
        frames_flk, mattes_flk, roi_xyxy=(0, 0, wf, hf), sample_stride=1, dilate_px=3
    )
    assert plate_flk is not None
    _, valid_flk = plate_flk.sample_for_frame(0, 22, 22, 38, 38)
    assert float(valid_flk.mean()) == 0.0, f"Flickering patch was not invalidated: valid_frac={valid_flk.mean():.3f}"

    # --- 4) Collapsed-matte bright-red FG & multi-person bystanders excluded cleanly from Tier-1 in pipeline.py ---
    frames_m, masks_m, poses_m = _make_textured_person_clip(n=10, h=384, w=384, hop_amp=14.0, seed=509)
    # Use a cool blue-green background so any red/magenta bleed (> 0.70 R) stands out unmistakably
    bg_cool = np.full((384, 384, 3), (36, 118, 152), dtype=np.uint8)
    for fi in range(10):
        frames_m[fi][masks_m[fi] < 0.5] = bg_cool[masks_m[fi] < 0.5]

    # Case 4a: Collapsed matte on frame 3 painted bright red (255, 0, 0)
    frames_col = frames_m.copy()
    frames_col[3][masks_m[3] > 0.5] = (255, 0, 0)
    tr_col = tracker.analyze_video_track(
        frames_col,
        fps=24.0,
        pose_keypoints=poses_m,
        person_mask=masks_m,
        bg_lock_mode="external_only",
        camera_stabilize=True,
    )
    assert tr_col.has_eligible_subject is True
    _mark_internal_mattes(tr_col)
    sh_col = tr_col.shots[0]
    sh_col.cam_motion_known = True
    sh_col.cam_cum_dx = np.zeros(10, dtype=np.float32)
    sh_col.cam_cum_dy = np.zeros(10, dtype=np.float32)
    sh_col.tracker_noise_px = 0.05
    sh_col.matte_collapse_flags[3] = True
    # Also replace frame 3 matte with an empty collapsed ROI so both flag & health checks trigger
    sh_col.person_mattes[3] = AlphaROI(x0=180, y0=180, x1=196, y1=196, mask_f32=np.zeros((16, 16), dtype=np.float32), is_external=False)

    captured_plates: list[tuple[ShotCleanPlate | None, list[bool] | None]] = []

    def _record_t1(*args, **kwargs):
        pl = real_build_t1(*args, **kwargs)
        captured_plates.append((pl, kwargs.get("valid_frames")))
        return pl

    monkeypatch.setattr(warp_pipeline, "build_shot_clean_plate", _record_t1)
    r_col = warp.warp_video_self_refine(
        frames_col,
        fps=24.0,
        volume_ml=534.21,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_col,
        bg_lock_mode="auto",
        warp_mode="additive",
        compact_output=True,
    )
    assert r_col.applied is True
    assert len(captured_plates) == 1
    pl_col, vf_col = captured_plates[0]
    assert pl_col is not None and vf_col is not None
    assert vf_col[3] is False, "Collapsed-matte frame 3 must be marked invalid for Tier-1 clean plate"
    assert float(pl_col.bg_rgb_f32[pl_col.valid_mask, 0].max()) < 0.35, (
        f"Bright-red collapsed-matte foreground leaked into Tier-1 plate: max R={pl_col.bg_rgb_f32[pl_col.valid_mask, 0].max():.3f}"
    )

    # Case 4b: Multi-person bystander sub_track painted bright magenta (255, 0, 255) passing through primary ROI
    frames_by = frames_m.copy()
    tr_by = tracker.analyze_video_track(
        frames_by,
        fps=24.0,
        pose_keypoints=poses_m,
        person_mask=masks_m,
        bg_lock_mode="external_only",
        camera_stabilize=True,
    )
    assert tr_by.has_eligible_subject is True
    _mark_internal_mattes(tr_by)
    sh_by = tr_by.shots[0]
    sh_by.cam_motion_known = True
    sh_by.cam_cum_dx = np.zeros(10, dtype=np.float32)
    sh_by.cam_cum_dy = np.zeros(10, dtype=np.float32)
    sh_by.tracker_noise_px = 0.05
    sh_by.selected_track = 0

    # Build primary sub_track (tid=0) and bystander sub_track (tid=1) walking across x=255..305 inside primary ROI
    primary_sub = dc_replace(sh_by, selected_track=0, sub_tracks=[])
    by_mattes: list[AlphaROI] = []
    by_poses: list[dict] = []
    for lt in range(10):
        bx_c = 276 if (lt % 2 == 0) else 340
        by_c = 192
        m_b = np.zeros((384, 384), dtype=np.float32)
        cv2.ellipse(m_b, (bx_c, by_c), (22, 65), 0, 0, 360, 1.0, -1)
        frames_by[lt][m_b > 0.5] = (255, 0, 255)
        x0_b, y0_b = max(0, bx_c - 30), max(0, by_c - 75)
        x1_b, y1_b = min(384, bx_c + 30), min(384, by_c + 75)
        by_mattes.append(AlphaROI(x0=x0_b, y0=y0_b, x1=x1_b, y1=y1_b, mask_f32=m_b[y0_b:y1_b, x0_b:x1_b].copy(), is_external=False))
        by_poses.append(
            {
                "l_sh": (float(bx_c + 12), float(by_c - 35), 0.9),
                "r_sh": (float(bx_c - 12), float(by_c - 35), 0.9),
                "l_hip": (float(bx_c + 10), float(by_c + 30), 0.9),
                "r_hip": (float(bx_c - 10), float(by_c + 30), 0.9),
            }
        )
    bystander_sub = dc_replace(
        sh_by,
        selected_track=1,
        sub_tracks=[],
        person_mattes=by_mattes,
        pose_per_frame=by_poses,
        matte_collapse_flags=np.zeros(10, dtype=bool),
        w_track=np.ones(10, dtype=np.float32),
    )
    sh_by.sub_tracks = [primary_sub, bystander_sub]
    sh_by.person_count = 2

    captured_plates.clear()
    r_by = warp.warp_video_self_refine(
        frames_by,
        fps=24.0,
        volume_ml=534.21,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_by,
        target_track=0,
        bg_lock_mode="auto",
        warp_mode="additive",
        compact_output=True,
    )
    assert r_by.applied is True
    assert len(captured_plates) == 1
    pl_by, _ = captured_plates[0]
    assert pl_by is not None
    # Sample where bystander stood (x=256..296, y=140..240): must recover cool blue-green BG with ZERO magenta bleed!
    bg_by_rec, val_by_rec = pl_by.sample_for_frame(0, 256, 140, 296, 240)
    assert bool(val_by_rec.any()), "Expected valid Tier-1 background at bystander corridor"
    assert float(bg_by_rec[val_by_rec, 0].max()) < 0.35, (
        f"Bystander magenta leaked into Tier-1 plate: max R={bg_by_rec[val_by_rec, 0].max():.3f}"
    )


def test_v040_r2_video_latent_mask_external_hole_exclusion_all_modes_and_strides():
    """Astra P1-1: 1-px hole person_mask[:, 192, 214]=0 stays exact 0 in latent_mask across all bg_lock modes,
    compact_output=True/False, cached external AlphaROI, and all 4 VAE strides; bg_lock_mode='off' ignores mask."""
    n, h, w = 10, 384, 384
    frames, masks, poses = _make_textured_person_clip(n=n, h=h, w=w, hop_amp=16.0, seed=611)
    hole_y, hole_x = 192, 214
    assert bool((masks[:, hole_y, hole_x] > 0.5).all()), "Hole coordinate must lie inside foreground chest"

    masks_hole = masks.copy()
    masks_hole[:, hole_y, hole_x] = 0.0
    # Also punch a single-frame hole to verify post-temporal-grouping exclusion across VAE strides!
    masks_hole[3, 192, 210] = 0.0

    # Baseline: bg_lock_mode="off" MUST ignore person_mask (proving (192, 214) is inside active latent_mask!)
    tr_off = tracker.analyze_video_track(
        frames, fps=24.0, pose_keypoints=poses, person_mask=masks_hole, bg_lock_mode="external_only"
    )
    assert tr_off.has_eligible_subject is True
    tr_off.shots[0].tracker_noise_px = 0.05

    sim = simulate_from_activity(743.54, "none", "jump_rope", frames=n, fps=24.0, confirm_adult_character=True)
    d25_m = {k: (0.0, 0.025, 0.0) for k in MOVING_CONTROL_POINTS}
    sim.displacements_L = [dict(d25_m) for _ in range(n)]
    sim.displacements_R = [dict(d25_m) for _ in range(n)]

    r_off = warp.warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=743.54,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_off,
        motion_override=sim,
        person_mask=masks_hole,
        bg_lock_mode="off",
        warp_mode="additive",
        compact_output=False,
    )
    assert r_off.applied is True
    assert float(r_off.latent_mask[:, hole_y, hole_x].max()) > 0.0, (
        "bg_lock_mode='off' must ignore person_mask and produce active latent_mask at (192, 214)"
    )

    strides = ("pixel_1x", "wan_4x", "ltx_8x", "h3_17_5")
    modes = ("auto", "external_only", "strict_interior")

    # 1) Direct person_mask across all modes, all 4 VAE strides, and compact_output=True/False
    for mode in modes:
        for stride in strides:
            for compact in (True, False):
                r = warp.warp_video_self_refine(
                    frames,
                    fps=24.0,
                    volume_ml=743.54,
                    condition="none",
                    confirm_adult_character=True,
                    confirm_generated_or_cg=True,
                    track=tr_off,
                    motion_override=sim,
                    person_mask=masks_hole,
                    bg_lock_mode=mode,
                    video_vae_stride=stride,
                    warp_mode="additive",
                    compact_output=compact,
                )
                assert r.applied is True, f"Direct mask failed: mode={mode}, stride={stride}, compact={compact}"
                assert float(r.latent_mask.max()) > 0.0
                assert float(r.latent_mask[:, hole_y, hole_x].max()) == 0.0, (
                    f"1-px hole leaked into latent_mask (direct): mode={mode}, stride={stride}, compact={compact}"
                )
                assert float(r.latent_mask[3, 192, 210]) == 0.0, (
                    f"Single-frame hole leaked across temporal grouping (direct): mode={mode}, stride={stride}"
                )
                assert float(r.bust_mask[:, hole_y, hole_x].max()) == 0.0

    # 2) Cached external AlphaROI (person_mask=None, track holds external AlphaROIs with is_external=True)
    assert all(m is not None and m.is_external for m in tr_off.shots[0].person_mattes)
    for mode in modes:
        for stride in strides:
            for compact in (True, False):
                r_c = warp.warp_video_self_refine(
                    frames,
                    fps=24.0,
                    volume_ml=743.54,
                    condition="none",
                    confirm_adult_character=True,
                    confirm_generated_or_cg=True,
                    track=tr_off,
                    motion_override=sim,
                    person_mask=None,
                    bg_lock_mode=mode,
                    video_vae_stride=stride,
                    warp_mode="additive",
                    compact_output=compact,
                )
                assert r_c.applied is True, f"Cached ext failed: mode={mode}, stride={stride}, compact={compact}"
                assert float(r_c.latent_mask.max()) > 0.0
                assert float(r_c.latent_mask[:, hole_y, hole_x].max()) == 0.0, (
                    f"1-px hole leaked into latent_mask (cached AlphaROI): mode={mode}, stride={stride}, compact={compact}"
                )
                assert float(r_c.latent_mask[3, 192, 210]) == 0.0, (
                    f"Single-frame hole leaked across temporal grouping (cached AlphaROI): mode={mode}, stride={stride}"
                )


def test_v040_r2_still_strict_interior_zero_shift_continuity_and_zero_motion_stage2():
    """Astra P1-2 + Opus P2 + Astra P2: still.py strict_interior BG lock across VAE strides,
    thorax_scale=0.0 vs 1e-6 continuity (< 0.05/255), and zero-motion applied=False/needs_stage2=False."""
    frames, masks, poses = _make_textured_person_clip(n=1, h=384, w=384, hop_amp=0.0, seed=712)
    ref_f32 = frames.astype(np.float32) / 255.0
    sim = simulate_from_activity(743.54, "none", "jump_rope", frames=12, fps=24.0, confirm_adult_character=True)

    tr_int = tracker.analyze_video_track(
        frames, fps=24.0, pose_keypoints=poses, person_mask=masks, bg_lock_mode="external_only"
    )
    assert tr_int.has_eligible_subject is True
    _mark_internal_mattes(tr_int)
    matte0 = tr_int.shots[0].person_mattes[0]
    assert matte0 is not None
    fg_bin = (alpha_roi_to_full_mask(matte0, 384, 384) >= 0.5).astype(np.float32)
    orig_bg = fg_bin <= 0.01
    assert int(orig_bg.sum()) > 10000

    # 1) bg_lock_mode="strict_interior" with thorax_scale=0.72 across all 4 VAE strides
    for stride in ("pixel_1x", "wan_4x", "ltx_8x", "h3_17_5"):
        r_si = warp_still_image_canvas(
            ref_f32,
            sim,
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            track=tr_int,
            bg_lock_mode="strict_interior",
            thorax_scale=0.72,
            video_vae_stride=stride,
        )
        assert r_si.applied is True
        assert r_si.telemetry["bg_lock_strategy"] == "strict_interior"
        assert float(r_si.bust_mask.max()) > 0.5
        for f in range(r_si.images_rgb.shape[0]):
            assert float(np.max(np.abs(r_si.images_rgb[f] - ref_f32[0])[orig_bg])) == 0.0, (
                f"strict_interior modified original BG at stride={stride}, f={f}"
            )
            assert float(r_si.bust_mask[f][orig_bg].max()) == 0.0
            assert float(r_si.latent_mask[f][orig_bg].max()) == 0.0

    # 2) thorax_scale=0.0 vs 1e-6 continuity (< 0.05/255, zero 45/255 edge pop!)
    r_ts0 = warp_still_image_canvas(
        ref_f32,
        sim,
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_int,
        bg_lock_mode="auto",
        thorax_scale=0.0,
    )
    r_ts_eps = warp_still_image_canvas(
        ref_f32,
        sim,
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_int,
        bg_lock_mode="auto",
        thorax_scale=1e-6,
    )
    assert r_ts0.applied is True and r_ts_eps.applied is True
    max_pop = float(np.max(np.abs(r_ts0.images_rgb - r_ts_eps.images_rgb)))
    assert max_pop < (0.05 / 255.0), f"Zero-shift discontinuity pop: {max_pop * 255.0:.3f}/255 (>= 0.05/255)"

    # 3) warp_strength=0.0, thorax_scale=0.0 -> applied=False, needs_stage2=False, exact 0 diff, empty masks
    r_zero = warp_still_image_canvas(
        ref_f32,
        sim,
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_int,
        bg_lock_mode="auto",
        warp_strength=0.0,
        thorax_scale=0.0,
    )
    assert r_zero.applied is False
    assert r_zero.needs_stage2 is False
    assert r_zero.telemetry["applied"] is False
    assert r_zero.telemetry["needs_stage2"] is False
    assert "SKIPPED_ZERO_MOTION" in r_zero.reason
    assert float(np.max(np.abs(r_zero.images_rgb - ref_f32[0][None, ...]))) == 0.0
    assert float(r_zero.bust_mask.max()) == 0.0
    assert float(r_zero.latent_mask.max()) == 0.0


# =============================================================================
# Test 8 — R3 Audit Regression Suite (Astra + Opus Polish Gate)
# =============================================================================


def test_v040_r3_unconditional_float32_remap_det_j_invariant(monkeypatch: pytest.MonkeyPatch):
    """Astra P0-1: Exact float32 (map_x, map_y) passed to cv2.remap satisfies float64 4-corner detJ >= 0.20
    and matches reported min_det_j_px within 1e-6."""
    h, w, ppm = 360, 400, 0.8
    ox, oy = 303.0, 334.0
    yaw_rad = 0.1227319547076105
    disp = _const_disp_mm(-1.7617680118352617, 1.2740284204483032, 0.0)

    svf_res = build_3d_svf_field(disp, disp, yaw_rad, 0.0)
    samp = _sample_svf_field_to_roi(svf_res, ox, oy, ppm, h, w)
    assert samp is not None
    x0, y0, x1, y1, dx_raw, dy_raw, sup_roi, lm_roi = samp

    rng = np.random.default_rng(301)
    img_u8 = rng.integers(20, 235, size=(h, w, 3), dtype=np.uint8)
    out_u8 = img_u8.copy()

    captured_maps: list[tuple[np.ndarray, np.ndarray]] = []
    real_remap = cv2.remap

    def _spy_remap(src: np.ndarray, map1: np.ndarray, map2: np.ndarray, *args, **kwargs):
        captured_maps.append((map1.copy(), map2.copy()))
        return real_remap(src, map1, map2, *args, **kwargs)

    monkeypatch.setattr(cv2, "remap", _spy_remap)

    zero_fb: list[bool] = []
    _, _, clamped, _, _, reported_min_det_j, eff_disp_px, _ = _finalize_and_remap_roi(
        img_u8,
        out_u8,
        x0,
        y0,
        x1,
        y1,
        dx_raw.copy(),
        dy_raw.copy(),
        sup_roi.copy(),
        lm_roi.copy(),
        None,
        has_external_matte=False,
        zero_fallback_out=zero_fb,
    )
    assert len(captured_maps) >= 1, "Expected cv2.remap to be called inside _finalize_and_remap_roi"
    assert clamped is True, "Astra P0-1 repro should engage float32 remap Jacobian guard"
    assert not zero_fb, "Unexpected zero-field fallback on Astra P0-1 repro"
    assert eff_disp_px > 0.5
    assert reported_min_det_j >= 0.20

    for map_x, map_y in captured_maps:
        assert map_x.dtype == np.float32 and map_y.dtype == np.float32
        rh, rw = map_x.shape[:2]
        eff_dx64 = np.arange(rw, dtype=np.float64)[None, :] - map_x.astype(np.float64)
        eff_dy64 = np.arange(rh, dtype=np.float64)[:, None] - map_y.astype(np.float64)
        actual_min_det_j = compute_pixel_det_j_min(eff_dx64, eff_dy64)
        assert actual_min_det_j >= 0.20, (
            f"Captured float32 cv2.remap map violated detJ >= 0.20: actual={actual_min_det_j:.6f}"
        )
        assert abs(reported_min_det_j - actual_min_det_j) < 1e-6, (
            f"Reported min_det_j ({reported_min_det_j:.8f}) drifted from actual cv2.remap detJ ({actual_min_det_j:.8f})"
        )
        corners = _cell_four_corner_det_j_f64(eff_dx64, eff_dy64)
        assert int(np.sum(np.any(corners < 0.20, axis=-1))) == 0


def test_v040_r3_still_strict_interior_alpha_lt_050_boundary():
    """Astra P1-1: still.py strict_interior locks ALL orig_alpha < 0.50 (0/255 diff, 0 bust/latent mask)
    for thorax_scale 0.0 & 0.72 across all 4 VAE strides on synthetic soft-gradient AND real O1_side f=10."""
    strides = ("pixel_1x", "wan_4x", "ltx_8x", "h3_17_5")

    def _verify_strict_interior(
        ref_f32: np.ndarray,
        tr_obj: tracker.TrackAnalysisResult,
        sim_obj: Any,
        label: str,
    ) -> None:
        h_s, w_s = ref_f32.shape[1], ref_f32.shape[2]
        matte0 = tr_obj.shots[0].person_mattes[0]
        assert matte0 is not None and not bool(matte0.is_external)
        orig_alpha = alpha_roi_to_full_mask(matte0, h_s, w_s)
        lt050 = orig_alpha < np.float32(0.50)
        fringe = (orig_alpha > np.float32(0.01)) & lt050
        ge050 = orig_alpha >= np.float32(0.50)
        assert int(fringe.sum()) > 100, f"{label}: expected soft-gradient fringe in (0.01, 0.50)"
        assert int(ge050.sum()) > 500

        for th_sc in (0.0, 0.72):
            for stride in strides:
                r = warp_still_image_canvas(
                    ref_f32,
                    sim_obj,
                    confirm_adult_character=True,
                    confirm_generated_or_cg=True,
                    track=tr_obj,
                    bg_lock_mode="strict_interior",
                    thorax_scale=th_sc,
                    video_vae_stride=stride,
                )
                assert r.applied is True, f"{label} th={th_sc} stride={stride}: {r.reason}"
                assert r.telemetry["bg_lock_strategy"] == "strict_interior"
                max_diff_lt050 = float(np.max(np.abs(r.images_rgb - ref_f32)[:, lt050]))
                max_bm_lt050 = float(r.bust_mask[:, lt050].max())
                max_lm_lt050 = float(r.latent_mask[:, lt050].max())
                assert max_diff_lt050 == 0.0, (
                    f"{label} th={th_sc} stride={stride}: orig_alpha < 0.50 changed by {max_diff_lt050 * 255.0:.3f}/255"
                )
                assert max_bm_lt050 == 0.0, f"{label} th={th_sc} stride={stride}: bust_mask leaked into alpha < 0.50"
                assert max_lm_lt050 == 0.0, f"{label} th={th_sc} stride={stride}: latent_mask leaked into alpha < 0.50"

                # Interior (orig_alpha >= 0.50) MUST actively deform
                max_diff_in = float(np.max(np.abs(r.images_rgb - ref_f32)[:, ge050]))
                assert max_diff_in > 0.05, (
                    f"{label} th={th_sc} stride={stride}: interior did not deform (max_diff={max_diff_in:.4f})"
                )
                assert float(r.bust_mask[:, ge050].max()) > 0.5
                assert float(r.latent_mask[:, ge050].max()) > 0.1

    # 1) Always-run synthetic soft-gradient matte (alpha in [0, 1] wide smooth ramp)
    frames_syn, masks_syn, poses_syn = _make_textured_person_clip(n=1, h=384, w=384, hop_amp=0.0, seed=311)
    ref_syn = frames_syn.astype(np.float32) / 255.0
    tr_syn = tracker.analyze_video_track(
        frames_syn, fps=24.0, pose_keypoints=poses_syn, person_mask=masks_syn, bg_lock_mode="external_only"
    )
    assert tr_syn.has_eligible_subject is True
    soft_alpha = cv2.GaussianBlur(masks_syn[0].astype(np.float32), (31, 31), 7.0)
    tr_syn.shots[0].person_mattes = [
        AlphaROI(x0=0, y0=0, x1=384, y1=384, mask_f32=soft_alpha, is_external=False)
    ]
    tr_syn.shots[0].matte_active = True
    sim_syn = simulate_from_activity(743.54, "none", "jump_rope", frames=12, fps=24.0, confirm_adult_character=True)
    _verify_strict_interior(ref_syn, tr_syn, sim_syn, "synthetic_soft_gradient")

    # 2) Real O1_side frame 10 (743.54 mL, none, jump_rope, 12 frames) when NATUPY_SMOKE_VIDEO is set
    if HAS_REAL_O1:
        cap = cv2.VideoCapture(SMOKE_VIDEO)
        fps_o1 = cap.get(cv2.CAP_PROP_FPS) or 24.0
        bgr10 = None
        for _ in range(11):
            ok, bgr_cur = cap.read()
            if not ok:
                break
            bgr10 = bgr_cur
        cap.release()
        assert bgr10 is not None
        f10_rgb = cv2.cvtColor(bgr10, cv2.COLOR_BGR2RGB)
        ref_o1 = f10_rgb[None, ...].astype(np.float32) / 255.0
        tr_o1 = tracker.analyze_video_track(f10_rgb[None, ...], fps=fps_o1, bg_lock_mode="strict_interior")
        assert tr_o1.has_eligible_subject is True
        sim_o1 = simulate_from_activity(
            743.54, "none", "jump_rope", frames=12, fps=fps_o1, confirm_adult_character=True
        )
        _verify_strict_interior(ref_o1, tr_o1, sim_o1, "real_O1_f10")


def test_v040_r3_targeted_multi_person_bystander_tier1_exclusion_via_real_tracker(
    monkeypatch: pytest.MonkeyPatch,
):
    """Astra P1-2 + Opus P1: Real analyze_video_track + warp_video_self_refine excludes stationary &
    walking/dropout bystanders under target_track=0 (analyze_all_people False & True) and fails closed on legacy ShotTrack."""
    from natupy_comfy.warp import pipeline as warp_pipeline

    class _SynthTwoPersonBackend:
        def __init__(self, frame_perceptions: list[FramePerception]) -> None:
            self._fps = frame_perceptions

        def perceive_shot(
            self,
            frames_u8_rgb: np.ndarray,
            *,
            run_segmentation: bool = True,
            external_person_mask: np.ndarray | None = None,
        ) -> list[FramePerception]:
            return self._fps[: int(frames_u8_rgb.shape[0])]

        def close(self) -> None:
            return None

    def _build_person_perception(
        cx: float,
        cy: float,
        h_im: int,
        w_im: int,
        *,
        scale: float,
    ) -> tuple[PersonPerception, np.ndarray]:
        xy, cf = _make_coco17_pose(cx, cy, scale=scale, yaw_deg=0.0)
        bx0 = max(0.0, cx - 58.0 * scale)
        by0 = max(0.0, cy - 135.0 * scale)
        bx1 = min(float(w_im), cx + 58.0 * scale)
        by1 = min(float(h_im), cy + 165.0 * scale)
        x0 = max(0, int(round(bx0)) - 12)
        y0 = max(0, int(round(by0)) - 12)
        x1 = min(w_im, int(round(bx1)) + 12)
        y1 = min(h_im, int(round(by1)) + 12)
        m = np.zeros((h_im, w_im), dtype=np.float32)
        cv2.circle(m, (int(round(cx)), int(round(cy - 105.0 * scale))), int(round(24.0 * scale)), 1.0, -1)
        cv2.ellipse(
            m,
            (int(round(cx)), int(round(cy + 18.0 * scale))),
            (int(round(52.0 * scale)), int(round(115.0 * scale))),
            0,
            0,
            360,
            1.0,
            -1,
        )
        roi = AlphaROI(x0=x0, y0=y0, x1=x1, y1=y1, mask_f32=m[y0:y1, x0:x1].copy(), is_external=False)
        return (
            PersonPerception(
                bbox_xyxy=(bx0, by0, bx1, by1),
                det_score=0.95,
                kpts_xy=xy,
                kpts_conf=cf,
                person_matte=roi,
                source="onnx_yolox_rtmpose",
            ),
            m,
        )

    real_build_t1 = warp_pipeline.build_shot_clean_plate
    captured_t1: list[tuple[ShotCleanPlate | None, list[Any], list[bool] | None]] = []

    def _spy_build_t1(frames_s, mattes_s, *args, **kwargs):
        pl = real_build_t1(frames_s, mattes_s, *args, **kwargs)
        captured_t1.append((pl, list(mattes_s), kwargs.get("valid_frames")))
        return pl

    monkeypatch.setattr(warp_pipeline, "build_shot_clean_plate", _spy_build_t1)

    # Shared textured cool blue-green world (R <= 0.30 everywhere -> any magenta (1, 0, 1) leak stands out immediately)
    def _make_cool_world(h_w: int, w_w: int) -> np.ndarray:
        wy, wx = np.mgrid[0:h_w, 0:w_w].astype(np.float32)
        world = np.stack(
            [
                np.clip(40 + 25 * np.sin(wx * 0.13) * np.cos(wy * 0.09), 15, 75).astype(np.uint8),
                np.clip(145 + 35 * np.cos(wx * 0.08 + wy * 0.11), 95, 195).astype(np.uint8),
                np.clip(165 + 35 * np.sin((wx - wy) * 0.09), 115, 215).astype(np.uint8),
            ],
            axis=-1,
        )
        world[(wx.astype(np.int32) % 32) < 3, 1] = 220
        world[(wy.astype(np.int32) % 32) < 3, 2] = 235
        return world

    # --- Sub-test A (Astra repro): stationary magenta (1, 0, 1) bystander, moving camera, target_track=0 ---
    n_a, h_a, w_a = 10, 384, 512
    pad_a = 80
    world_a = _make_cool_world(h_a, w_a + 2 * pad_a)
    cam_dx_gt = np.array([-3.0 * t for t in range(n_a)], dtype=np.float32)
    gx_a, gy_a = np.meshgrid(np.arange(w_a, dtype=np.float32), np.arange(h_a, dtype=np.float32))
    by_world_x0 = 285.0
    frames_a = np.empty((n_a, h_a, w_a, 3), dtype=np.uint8)
    fps_a: list[FramePerception] = []
    for t in range(n_a):
        bg_t = cv2.remap(
            world_a, gx_a + np.float32(pad_a) - cam_dx_gt[t], gy_a, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        fr = bg_t.copy()
        t_cx = 165.0 + 0.5 * float(cam_dx_gt[t])
        t_cy = 192.0 + 16.0 * math.sin(2.0 * math.pi * 2.0 * (t / 24.0))
        p0, m0 = _build_person_perception(t_cx, t_cy, h_a, w_a, scale=0.80)
        b_cx = by_world_x0 + float(cam_dx_gt[t])
        p1, m1 = _build_person_perception(b_cx, 192.0, h_a, w_a, scale=0.80)
        fr[m0 > 0.5] = (60, 110, 180)
        fr[m1 > 0.5] = (255, 0, 255)
        frames_a[t] = fr
        fps_a.append(FramePerception(frame_idx=t, people=[p0, p1]))

    for all_p in (False, True):
        tr_a = tracker.analyze_video_track(
            frames_a,
            fps=24.0,
            target_track=0,
            analyze_all_people=all_p,
            bg_lock_mode="auto",
            camera_stabilize=True,
            perception_backend=_SynthTwoPersonBackend(fps_a),
        )
        assert tr_a.has_eligible_subject is True
        sh_a = tr_a.shots[0]
        assert sh_a.person_count == 2
        assert sh_a.cam_motion_known is True
        assert abs(float(sh_a.cam_cum_dx[-1])) > 10.0
        assert len(sh_a.all_people_boxes_by_frame) == n_a

        captured_t1.clear()
        r_a = warp.warp_video_self_refine(
            frames_a,
            fps=24.0,
            volume_ml=743.54,
            condition="none",
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            track=tr_a,
            target_track=0,
            bg_lock_mode="auto",
            warp_mode="additive",
            compact_output=True,
        )
        assert r_a.applied is True
        assert len(captured_t1) == 1
        pl_a, _, _ = captured_t1[0]
        assert pl_a is not None and bool(pl_a.valid_mask.any())
        _, val_by_a = pl_a.sample_for_frame(0, int(by_world_x0) - 24, 132, int(by_world_x0) + 24, 252)
        assert int(val_by_a.sum()) == 0, (
            f"Sub-test A (all_p={all_p}): stationary bystander had {int(val_by_a.sum())} valid Tier-1 pixels"
        )
        assert float(pl_a.bg_rgb_f32[pl_a.valid_mask, 0].max()) < 0.35, (
            f"Sub-test A (all_p={all_p}): magenta contamination in Tier-1 plate"
        )

    # --- Sub-test B (Opus repro): walking bystander (+5 px/frame + 1-frame dropout) 155-175 px ahead ---
    n_b, h_b, w_b = 12, 448, 576
    world_b = _make_cool_world(h_b, w_b)
    frames_b = np.empty((n_b, h_b, w_b, 3), dtype=np.uint8)
    fps_b: list[FramePerception] = []
    t_cx_b = 160.0
    dropout_t = 2  # Bystander is 165 px ahead (155..175 px window) on dropout frame!
    for t in range(n_b):
        fr = world_b.copy()
        t_cy = 224.0 + 18.0 * math.sin(2.0 * math.pi * 2.0 * (t / 24.0))
        p0, m0 = _build_person_perception(t_cx_b, t_cy, h_b, w_b, scale=1.50)
        b_cx = t_cx_b + 155.0 + 5.0 * float(t)
        p1, m1 = _build_person_perception(b_cx, 224.0, h_b, w_b, scale=0.80)
        fr[m0 > 0.5] = (60, 110, 180)
        fr[m1 > 0.5] = (255, 0, 255)
        frames_b[t] = fr
        fps_b.append(FramePerception(frame_idx=t, people=[p0] if t == dropout_t else [p0, p1]))

    bx_drop = int(round(t_cx_b + 155.0 + 5.0 * float(dropout_t)))
    for all_p in (False, True):
        tr_b = tracker.analyze_video_track(
            frames_b,
            fps=24.0,
            target_track=0,
            analyze_all_people=all_p,
            bg_lock_mode="auto",
            camera_stabilize=True,
            perception_backend=_SynthTwoPersonBackend(fps_b),
        )
        assert tr_b.has_eligible_subject is True
        sh_b = tr_b.shots[0]
        assert sh_b.person_count == 2
        # Confirm 1-frame detector dropout at t=2 was gap-bridged in all_people_boxes_by_frame
        drop_cids = {entry[0] for entry in sh_b.all_people_boxes_by_frame.get(dropout_t, ())}
        assert {0, 1}.issubset(drop_cids), f"Sub-test B (all_p={all_p}): dropout t={dropout_t} not bridged: {drop_cids}"

        captured_t1.clear()
        r_b = warp.warp_video_self_refine(
            frames_b,
            fps=24.0,
            volume_ml=743.54,
            condition="none",
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            track=tr_b,
            target_track=0,
            bg_lock_mode="auto",
            warp_mode="additive",
            compact_output=True,
        )
        assert r_b.applied is True
        assert len(captured_t1) == 1
        pl_b, _, _ = captured_t1[0]
        assert pl_b is not None and bool(pl_b.valid_mask.any())
        # Verify the walking bystander at dropout frame actually lies inside the Tier-1 ROI (non-vacuous!)
        assert pl_b.ref_x0 < bx_drop - 10 and bx_drop + 10 < pl_b.ref_x1, (
            f"Bystander x={bx_drop} outside Tier-1 ROI ({pl_b.ref_x0}, {pl_b.ref_x1})"
        )
        magenta_leaked = int(
            np.sum(pl_b.valid_mask & (pl_b.bg_rgb_f32[..., 0] > 0.45) & (pl_b.bg_rgb_f32[..., 1] < 0.30))
        )
        assert magenta_leaked == 0, f"Sub-test B (all_p={all_p}): {magenta_leaked} leaked bystander pixels in Tier-1"
        assert float(pl_b.bg_rgb_f32[pl_b.valid_mask, 0].max()) < 0.35

    # --- Sub-test C (Fail-closed legacy): person_count=2, empty sub_tracks, empty all_people_boxes_by_frame ---
    frames_c, masks_c, poses_c = _make_textured_person_clip(n=10, h=384, w=384, hop_amp=16.0, seed=319)
    tr_leg = tracker.analyze_video_track(
        frames_c,
        fps=24.0,
        pose_keypoints=poses_c,
        person_mask=masks_c,
        bg_lock_mode="external_only",
        camera_stabilize=True,
    )
    assert tr_leg.has_eligible_subject is True
    _mark_internal_mattes(tr_leg)
    sh_leg = tr_leg.shots[0]
    sh_leg.cam_motion_known = True
    sh_leg.cam_cum_dx = np.zeros(10, dtype=np.float32)
    sh_leg.cam_cum_dy = np.zeros(10, dtype=np.float32)
    sh_leg.tracker_noise_px = 0.05
    sh_leg.person_count = 2
    sh_leg.selected_track = 0
    sh_leg.sub_tracks = []
    sh_leg.all_people_boxes_by_frame = {}

    captured_t1.clear()
    r_leg = warp.warp_video_self_refine(
        frames_c,
        fps=24.0,
        volume_ml=743.54,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_leg,
        target_track=0,
        bg_lock_mode="auto",
        warp_mode="additive",
        compact_output=True,
    )
    assert r_leg.applied is True
    assert len(captured_t1) == 0, "Legacy multi-person ShotTrack without sub_tracks/boxes must skip Tier-1 fail-closed"

    # --- Sub-test D (Astra R3 P1 + Opus R3 P3): long interior (4f: 5..8) & leading (3f: 0..2) dropouts ---
    n_d, h_d, w_d = 16, 384, 512
    pad_d = 96
    world_d = _make_cool_world(h_d, w_d + 2 * pad_d)
    cam_dx_d = np.array([-2.0 * t for t in range(n_d)], dtype=np.float32)
    gx_d, gy_d = np.meshgrid(np.arange(w_d, dtype=np.float32), np.arange(h_d, dtype=np.float32))
    by_world_xd = 285.0
    frames_d = np.empty((n_d, h_d, w_d, 3), dtype=np.uint8)
    p0_list_d: list[Any] = []
    p1_list_d: list[Any] = []
    for t in range(n_d):
        bg_t = cv2.remap(
            world_d, gx_d + np.float32(pad_d) - cam_dx_d[t], gy_d, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        fr = bg_t.copy()
        t_cx = 165.0 + 0.5 * float(cam_dx_d[t])
        t_cy = 192.0 + 16.0 * math.sin(2.0 * math.pi * 2.0 * (t / 24.0))
        p0, m0 = _build_person_perception(t_cx, t_cy, h_d, w_d, scale=0.80)
        b_cx = by_world_xd + float(cam_dx_d[t])
        p1, m1 = _build_person_perception(b_cx, 192.0, h_d, w_d, scale=0.80)
        fr[m0 > 0.5] = (60, 110, 180)
        fr[m1 > 0.5] = (255, 0, 255)
        frames_d[t] = fr
        p0_list_d.append(p0)
        p1_list_d.append(p1)

    for drop_name, drop_frames in (("interior_4f_5_8", {5, 6, 7, 8}), ("leading_3f_0_2", {0, 1, 2})):
        fps_d = [
            FramePerception(frame_idx=t, people=[p0_list_d[t]] if t in drop_frames else [p0_list_d[t], p1_list_d[t]])
            for t in range(n_d)
        ]
        for all_p in (False, True):
            tr_d = tracker.analyze_video_track(
                frames_d,
                fps=24.0,
                target_track=0,
                analyze_all_people=all_p,
                bg_lock_mode="auto",
                camera_stabilize=True,
                perception_backend=_SynthTwoPersonBackend(fps_d),
            )
            assert tr_d.has_eligible_subject is True
            sh_d = tr_d.shots[0]
            assert sh_d.person_count == 2
            assert sh_d.cam_motion_known is True

            captured_t1.clear()
            r_d = warp.warp_video_self_refine(
                frames_d,
                fps=24.0,
                volume_ml=743.54,
                condition="none",
                confirm_adult_character=True,
                confirm_generated_or_cg=True,
                track=tr_d,
                target_track=0,
                bg_lock_mode="auto",
                warp_mode="additive",
                compact_output=True,
            )
            assert r_d.applied is True
            assert len(captured_t1) == 1
            pl_d, _, _ = captured_t1[0]
            assert pl_d is not None and bool(pl_d.valid_mask.any())
            _, val_by_d = pl_d.sample_for_frame(0, int(by_world_xd) - 24, 132, int(by_world_xd) + 24, 252)
            assert int(val_by_d.sum()) == 0, (
                f"Sub-test D ({drop_name}, all_p={all_p}): {int(val_by_d.sum())} valid bystander pixels leaked"
            )
            magenta_d = int(
                np.sum(pl_d.valid_mask & (pl_d.bg_rgb_f32[..., 0] > 0.45) & (pl_d.bg_rgb_f32[..., 1] < 0.30))
            )
            assert magenta_d == 0, (
                f"Sub-test D ({drop_name}, all_p={all_p}): {magenta_d} magenta pixels leaked into Tier-1"
            )

    # --- Sub-test E (Astra R4 P1): all_confirmed_adults (target_track=-1, analyze_all_people=True) with
    #     bystander lacking torso keypoints (zero keypoint conf -> aggregate shell shares primary matte!) ---
    p1_nkp_list_d = [
        PersonPerception(
            bbox_xyxy=p.bbox_xyxy,
            det_score=p.det_score,
            kpts_xy=p.kpts_xy.copy(),
            kpts_conf=np.zeros_like(p.kpts_conf),
            person_matte=p.person_matte,
            source=p.source,
        )
        for p in p1_list_d
    ]
    for drop_name, drop_frames in (
        ("complete", set()),
        ("interior_5_8", {5, 6, 7, 8}),
        ("leading_0_2", {0, 1, 2}),
        ("trailing_13_15", {13, 14, 15}),
    ):
        fps_e = [
            FramePerception(frame_idx=t, people=[p0_list_d[t]] if t in drop_frames else [p0_list_d[t], p1_nkp_list_d[t]])
            for t in range(n_d)
        ]
        tr_e = tracker.analyze_video_track(
            frames_d,
            fps=24.0,
            target_track=-1,
            analyze_all_people=True,
            bg_lock_mode="auto",
            camera_stabilize=True,
            perception_backend=_SynthTwoPersonBackend(fps_e),
        )
        assert tr_e.has_eligible_subject is True
        sh_e = tr_e.shots[0]
        assert sh_e.person_count == 2
        assert sh_e.selected_track == -1
        assert sh_e.cam_motion_known is True

        captured_t1.clear()
        r_e = warp.warp_video_self_refine(
            frames_d,
            fps=24.0,
            volume_ml=743.54,
            condition="none",
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            track=tr_e,
            target_track=-1,
            multi_person_mode="all_confirmed_adults",
            bg_lock_mode="auto",
            warp_mode="additive",
            compact_output=True,
        )
        assert r_e.applied is True
        assert len(captured_t1) == 1
        pl_e, _, _ = captured_t1[0]
        assert pl_e is not None and bool(pl_e.valid_mask.any())
        _, val_by_e = pl_e.sample_for_frame(0, int(by_world_xd) - 24, 132, int(by_world_xd) + 24, 252)
        assert int(val_by_e.sum()) == 0, (
            f"Sub-test E ({drop_name}, all_confirmed_adults): {int(val_by_e.sum())} valid bystander pixels leaked"
        )
        magenta_e = int(
            np.sum(pl_e.valid_mask & (pl_e.bg_rgb_f32[..., 0] > 0.45) & (pl_e.bg_rgb_f32[..., 1] < 0.30))
        )
        assert magenta_e == 0, (
            f"Sub-test E ({drop_name}, all_confirmed_adults): {magenta_e} magenta pixels leaked into Tier-1"
        )


def test_v040_r3_primary_n3_lobe_3d_depth_hysteresis_no_frontal_flip():
    """Opus P2-1: Pure 3D depth hysteresis prevents frontal L<->R chatter flips, preserves 0.00 px REF parity vs
    cli.py 0 mL across frontal jitter & +6..+9 deg margin oscillation, and keeps +50 deg R-lobe gain/continuity."""
    rest_L, rest_R = get_canonical_rest()

    # 1) Direct sequence 0.0 -> +0.1 -> -0.1 -> +3.0 -> -3.0 deg: 0 flips, stays "L", continuous apex_x ~383 px
    pref: str | None = None
    sides: list[str] = []
    apex_xs: list[float] = []
    for deg in (0.0, 0.1, -0.1, 3.0, -3.0):
        yr = math.radians(deg)
        sw = _side_visibility_weights_for_yaw(yr)
        pref = select_primary_n3_side(rest_L, rest_R, sw, yr, preferred_side=pref)
        ax, _ = project_primary_n3_lobe_xy(300.0, 240.0, rest_L, rest_R, sw, yr, 0.0, 0.8, preferred_side=pref)
        sides.append(pref)
        apex_xs.append(float(ax))
    assert sides == ["L", "L", "L", "L", "L"], f"Unexpected frontal lobe flip: {sides}"
    assert all(375.0 <= ax <= 392.0 for ax in apex_xs), f"apex_x drifted away from ~383 px: {apex_xs}"
    assert abs(apex_xs[0] - 383.24) < 1.0
    assert float(np.max(np.abs(np.diff(apex_xs)))) < 12.0

    # 2) 24 frames of frontal ±1 px pose jitter + 24 frames hovering across 25 mm depth margin (+6..+9 deg)
    n_f = 24
    d10_m = {k: (0.0, 0.010, 0.0) for k in MOVING_CONTROL_POINTS}
    sim_24 = simulate_from_activity(534.21, "none", "jump_rope", frames=n_f, fps=24.0, confirm_adult_character=True)
    sim_24.displacements_L = [dict(d10_m) for _ in range(n_f)]
    sim_24.displacements_R = [dict(d10_m) for _ in range(n_f)]

    # 2a) Frontal ±1 px pose jitter
    rng = np.random.default_rng(321)
    frames_fj, masks_fj, poses_fj = _make_textured_person_clip(n=n_f, h=384, w=384, hop_amp=0.0, seed=321)
    for fi in range(n_f):
        kp = poses_fj[fi]["people"][0]["pose_keypoints_2d"]
        # Perturb nose & shoulder x by ±1 px to induce small frontal yaw sign jitter around 0 deg
        kp[0] += float(rng.choice([-1.0, 1.0]))
        kp[5 * 3] += float(rng.choice([-1.0, 1.0]))
        kp[6 * 3] += float(rng.choice([-1.0, 1.0]))
    tr_fj = tracker.analyze_video_track(
        frames_fj, fps=24.0, pose_keypoints=poses_fj, person_mask=masks_fj, bg_lock_mode="external_only"
    )
    assert tr_fj.has_eligible_subject is True
    _mark_internal_mattes(tr_fj)
    sh_fj = tr_fj.shots[0]
    sh_fj.w_yaw = np.ones(n_f, dtype=np.float32)
    sh_fj.w_track = np.ones(n_f, dtype=np.float32)
    sh_fj.w_pose = np.ones(n_f, dtype=np.float32)
    sh_fj.w_visible = np.ones(n_f, dtype=np.float32)
    sh_fj.tracker_noise_px = 0.05

    r_fj_act = warp.warp_video_self_refine(
        frames_fj,
        fps=24.0,
        volume_ml=534.21,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_fj,
        motion_override=sim_24,
        bg_lock_mode="auto",
        warp_mode="additive",
        compact_output=True,
    )
    r_fj_z0 = warp.warp_video_self_refine(
        frames_fj,
        fps=24.0,
        volume_ml=0.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_fj,
        bg_lock_mode="auto",
        warp_mode="additive",
        compact_output=True,
    )
    assert r_fj_act.applied is True and r_fj_z0.applied is False
    apx_fj = np.asarray(r_fj_act.telemetry["apex_x_series_px"], dtype=np.float64)
    assert float(np.max(np.abs(np.diff(apx_fj)))) < 5.0, f"Frontal ±1 px jitter caused lobe flip: {apx_fj}"
    ctx_fj_act = cli._prepare_guide_context(frames_fj, r_fj_act, tr_fj, volume_ml=534.21, condition="none", fps=24.0)
    ctx_fj_z0 = cli._prepare_guide_context(frames_fj, r_fj_z0, tr_fj, volume_ml=0.0, condition="none", fps=24.0)
    drift_fj = np.hypot(ctx_fj_act["anchor_x"] - ctx_fj_z0["anchor_x"], ctx_fj_act["anchor_y"] - ctx_fj_z0["anchor_y"])
    assert float(drift_fj.max()) == 0.0, f"Frontal jitter REF drift vs cli 0 mL: {drift_fj.max():.6f} px"

    # 2b) 24 frames hovering oscillation across the 25 mm depth margin (+6..+9 deg)
    yaws_hov = np.array([9.0 if (i % 2 == 0) else 6.0 for i in range(n_f)], dtype=np.float64)
    frames_hov, masks_hov, poses_hov = _make_textured_person_clip(
        n=n_f, h=384, w=384, hop_amp=0.0, yaw_deg_series=yaws_hov, seed=322
    )
    tr_hov = tracker.analyze_video_track(
        frames_hov, fps=24.0, pose_keypoints=poses_hov, person_mask=masks_hov, bg_lock_mode="external_only"
    )
    assert tr_hov.has_eligible_subject is True
    _mark_internal_mattes(tr_hov)
    sh_hov = tr_hov.shots[0]
    sh_hov.yaw_rad = np.deg2rad(yaws_hov).astype(np.float32)
    sh_hov.w_yaw = np.ones(n_f, dtype=np.float32)
    sh_hov.w_track = np.ones(n_f, dtype=np.float32)
    sh_hov.w_pose = np.ones(n_f, dtype=np.float32)
    sh_hov.w_visible = np.ones(n_f, dtype=np.float32)
    sh_hov.tracker_noise_px = 0.05

    r_hov_act = warp.warp_video_self_refine(
        frames_hov,
        fps=24.0,
        volume_ml=534.21,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_hov,
        motion_override=sim_24,
        bg_lock_mode="auto",
        warp_mode="additive",
        compact_output=True,
    )
    r_hov_z0 = warp.warp_video_self_refine(
        frames_hov,
        fps=24.0,
        volume_ml=0.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_hov,
        bg_lock_mode="auto",
        warp_mode="additive",
        compact_output=True,
    )
    assert r_hov_act.applied is True and r_hov_z0.applied is False
    apx_hov = np.asarray(r_hov_act.telemetry["apex_x_series_px"], dtype=np.float64)
    assert float(np.max(np.abs(np.diff(apx_hov)))) < 5.0, (
        f"+6..+9 deg margin oscillation caused chatter flip: max step={np.max(np.abs(np.diff(apx_hov))):.2f} px"
    )
    ctx_hov_act = cli._prepare_guide_context(
        frames_hov, r_hov_act, tr_hov, volume_ml=534.21, condition="none", fps=24.0
    )
    ctx_hov_z0 = cli._prepare_guide_context(frames_hov, r_hov_z0, tr_hov, volume_ml=0.0, condition="none", fps=24.0)
    drift_hov = np.hypot(
        ctx_hov_act["anchor_x"] - ctx_hov_z0["anchor_x"], ctx_hov_act["anchor_y"] - ctx_hov_z0["anchor_y"]
    )
    assert float(drift_hov.max()) == 0.0, f"+6..+9 deg oscillation REF drift vs cli 0 mL: {drift_hov.max():.6f} px"

    # 3) +50 deg still picks "R", gain in [0.95, 1.05], and 50.3 -> 50.4 deg step < 0.5 px
    yr50 = math.radians(50.0)
    assert select_primary_n3_side(rest_L, rest_R, _side_visibility_weights_for_yaw(yr50), yr50) == "R"
    n_p50 = 6
    yaws_50 = np.array([50.0, 50.1, 50.2, 50.3, 50.4, 50.5], dtype=np.float64)
    frames_50, masks_50, poses_50 = _make_textured_person_clip(
        n=n_p50, h=384, w=384, hop_amp=0.0, yaw_deg_series=yaws_50, seed=323
    )
    tr_50 = tracker.analyze_video_track(
        frames_50, fps=24.0, pose_keypoints=poses_50, person_mask=masks_50, bg_lock_mode="external_only"
    )
    assert tr_50.has_eligible_subject is True
    _mark_internal_mattes(tr_50)
    sh_50 = tr_50.shots[0]
    sh_50.yaw_rad = np.deg2rad(yaws_50).astype(np.float32)
    sh_50.w_yaw = np.ones(n_p50, dtype=np.float32)
    sh_50.w_track = np.ones(n_p50, dtype=np.float32)
    sh_50.w_pose = np.ones(n_p50, dtype=np.float32)
    sh_50.w_visible = np.ones(n_p50, dtype=np.float32)
    sh_50.tracker_noise_px = 0.05
    sim_50 = simulate_from_activity(534.21, "none", "jump_rope", frames=n_p50, fps=24.0, confirm_adult_character=True)
    sim_50.displacements_L = [dict(d10_m) for _ in range(n_p50)]
    sim_50.displacements_R = [dict(d10_m) for _ in range(n_p50)]
    r_50 = warp.warp_video_self_refine(
        frames_50,
        fps=24.0,
        volume_ml=534.21,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_50,
        motion_override=sim_50,
        bg_lock_mode="auto",
        warp_mode="additive",
        compact_output=True,
    )
    assert r_50.applied is True
    gain_50 = float(r_50.telemetry["rendered_n3_dy_series_px"][0]) / (-10.0 * float(sh_50.px_per_mm))
    assert 0.95 <= gain_50 <= 1.05, f"+50 deg N3 gain out of [0.95, 1.05]: {gain_50:.4f}"
    apx_50 = np.asarray(r_50.telemetry["apex_x_series_px"], dtype=np.float64)
    apy_50 = np.asarray(r_50.telemetry["apex_y_series_px"], dtype=np.float64)
    step_503_504 = math.hypot(float(apx_50[4] - apx_50[3]), float(apy_50[4] - apy_50[3]))
    assert step_503_504 < 0.5, f"50.3->50.4 deg apex step {step_503_504:.4f} px (>= 0.5 px)"


def test_v040_r3_smooth_low_texture_occluder_detection_and_static_wall_rejection():
    """Opus P2-2: Smooth uniform low-texture bar crossing chest at ~9 px/frame with zero arm keypoints
    is detected across contrast=12, contrast=90, and hopping (±16 px), while jumping solid dark person
    against stationary wall still produces 0 false positives."""
    n, h, w = 13, 384, 384
    yy, xx = np.mgrid[0:h, 0:w]
    wall = np.stack(
        [
            np.clip(115 + 24 * np.sin(xx * 0.11), 40, 210).astype(np.uint8),
            np.clip(128 + 20 * np.cos(yy * 0.11), 40, 210).astype(np.uint8),
            np.clip(140 + 22 * np.sin((xx + yy) * 0.08), 40, 210).astype(np.uint8),
        ],
        axis=-1,
    )

    def _run_bar_probe(contrast: int | None, hop_amp: float) -> int:
        frames = np.empty((n, h, w, 3), dtype=np.uint8)
        masks = np.zeros((n, h, w), dtype=np.float32)
        poses: list[dict] = []
        for f in range(n):
            dy = hop_amp * math.sin(2.0 * math.pi * 2.0 * (f / 24.0)) if hop_amp > 0.0 else 0.0
            cx, cy = w * 0.5, h * 0.5 + dy
            xy, cf = _make_coco17_pose(cx, cy, scale=0.85, yaw_deg=0.0)
            cf[7:11] = 0.0  # ZERO arm keypoints -> isolates DIS outlier detector
            poses.append(_pose_to_openpose(xy, cf, w, h))

            fr = wall.copy()
            fg = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(fg, (int(round(cx)), int(round(cy - 105.0))), 28, 1, -1)
            cv2.ellipse(fg, (int(round(cx)), int(round(cy + 20.0))), (64, 118), 0, 0, 360, 1, -1)
            # Uniform mid-gray chest interior (90, 90, 90) with realistic neckline & waistband boundaries
            fr[fg > 0] = (90, 90, 90)
            fr[(fg > 0) & (yy < int(round(cy - 40.0)))] = (205, 170, 150)
            fr[(fg > 0) & (yy > int(round(cy + 44.0)))] = (40, 45, 65)

            if contrast is not None:
                bc = 90 + contrast
                bx = int(round(192.0 - 54.0 + 9.0 * float(f)))
                by = 192
                cv2.rectangle(fr, (bx - 10, by - 25), (bx + 10, by + 25), (bc, bc, bc), -1)
            frames[f] = fr
            masks[f] = fg.astype(np.float32)

        tr = tracker.analyze_video_track(
            frames, fps=24.0, pose_keypoints=poses, person_mask=masks, bg_lock_mode="external_only"
        )
        assert tr.has_eligible_subject is True
        return int(np.sum(tr.shots[0].occ_coverage > 0.0))

    det_c12 = _run_bar_probe(contrast=12, hop_amp=0.0)
    det_c90 = _run_bar_probe(contrast=90, hop_amp=0.0)
    det_c90_hop = _run_bar_probe(contrast=90, hop_amp=16.0)
    det_no_bar_hop = _run_bar_probe(contrast=None, hop_amp=16.0)

    assert det_c12 >= 8, f"Contrast 12 smooth bar detected on only {det_c12}/13 frames (expected >= 8)"
    assert det_c90 >= 8, f"Contrast 90 smooth bar detected on only {det_c90}/13 frames (expected >= 8)"
    assert det_c90_hop >= 6, f"Contrast 90 hopping smooth bar detected on only {det_c90_hop}/13 frames (expected >= 6)"
    assert det_no_bar_hop == 0, f"Unoccluded hopping probe produced {det_no_bar_hop} false positives"

    # Jumping solid dark person against high-contrast stationary checkerboard wall -> 0 false positives!
    tile_w = (((xx // 16) + (yy // 16)) & 1).astype(np.uint8)
    chk_wall = np.where(
        tile_w[..., None] == 0,
        np.array([210, 195, 175], dtype=np.uint8),
        np.array([62, 74, 96], dtype=np.uint8),
    )
    frames_dark = np.empty((n, h, w, 3), dtype=np.uint8)
    masks_dark = np.zeros((n, h, w), dtype=np.float32)
    poses_dark: list[dict] = []
    for f in range(n):
        dy = 24.0 * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))
        cx, cy = w * 0.5, h * 0.5 + dy
        xy, cf = _make_coco17_pose(cx, cy, scale=0.85, yaw_deg=85.0)
        cf[7:11] = 0.0
        poses_dark.append(_pose_to_openpose(xy, cf, w, h))
        fr = chk_wall.copy()
        fg = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(fg, (int(round(cx + 15.0)), int(round(cy - 105.0))), 28, 1, -1)
        cv2.ellipse(fg, (int(round(cx + 5.0)), int(round(cy + 15.0))), (48, 120), 0, 0, 360, 1, -1)
        cv2.ellipse(fg, (int(round(cx + 52.0)), int(round(cy - 12.0))), (32, 24), 0, 0, 360, 1, -1)
        fr[fg > 0] = (32, 38, 62)
        frames_dark[f] = fr
        masks_dark[f] = fg.astype(np.float32)

    tr_dark = tracker.analyze_video_track(
        frames_dark, fps=24.0, pose_keypoints=poses_dark, person_mask=masks_dark, bg_lock_mode="external_only"
    )
    assert tr_dark.has_eligible_subject is True
    assert float(tr_dark.shots[0].occ_coverage.max()) == 0.0
    assert float(tr_dark.occlusion_mask.max()) == 0.0


def test_v040_r3_tier1_pan_default_sample_stride_recovers_all_frames():
    """Astra P2-1: 3-frame [0, 24, 48] pan recovery with DEFAULT sample_stride recovers 30/30 valid pixels
    at frame 1 (x=8) and frame 2 (x=32) with RGB error < 2/255."""
    hp, wp = 120, 160
    cam_dx = np.array([0.0, 24.0, 48.0], dtype=np.float32)
    cam_dy = np.zeros(3, dtype=np.float32)
    ox_w = 64
    wy, wx = np.mgrid[0:hp, 0 : (wp + 96)].astype(np.float32)
    world_p = np.stack(
        [
            np.clip(np.rint(55.0 + 160.0 * (0.5 + 0.5 * np.sin(wx * 0.13 + wy * 0.05))), 0, 255).astype(np.uint8),
            np.clip(np.rint(65.0 + 150.0 * (0.5 + 0.5 * np.cos(wx * 0.09 - wy * 0.07))), 0, 255).astype(np.uint8),
            np.clip(np.rint(85.0 + 140.0 * (0.5 + 0.5 * np.sin((wx + wy) * 0.08))), 0, 255).astype(np.uint8),
        ],
        axis=-1,
    )
    frames_pan = np.empty((3, hp, wp, 3), dtype=np.uint8)
    gt_pan = np.empty((3, hp, wp, 3), dtype=np.float32)
    mattes_pan: list[np.ndarray] = []
    for lt in range(3):
        shift_i = int(cam_dx[lt])
        bg_lt = world_p[:, ox_w - shift_i : ox_w - shift_i + wp].copy()
        gt_pan[lt] = bg_lt.astype(np.float32) / 255.0
        m_lt = np.zeros((hp, wp), dtype=np.float32)
        if lt < 2:
            m_lt[35:85, 95:130] = 1.0  # Leaves x=8 in frame 1 unmasked (x_ref = -16)
        else:
            m_lt[35:85, 18:52] = 1.0  # Occludes x=32 in frame 2 (x_ref = -16)
        fr_lt = bg_lt.copy()
        fr_lt[m_lt > 0.5] = (255, 0, 0)
        frames_pan[lt] = fr_lt
        mattes_pan.append(m_lt)

    # IMPORTANT: Do NOT pass sample_stride=1 — explicitly exercise DEFAULT sample_stride!
    plate = build_shot_clean_plate(
        frames_pan,
        mattes_pan,
        cam_cum_dx=cam_dx,
        cam_cum_dy=cam_dy,
        dilate_px=3,
    )
    assert plate is not None

    # Frame 1 at x=8 (local column 8 in [0..20), rows 45..75 -> 30 pixels)
    bg_f1, val_f1 = plate.sample_for_frame(1, 0, 45, 20, 75)
    assert int(val_f1[:, 8].sum()) == 30, f"Expected 30/30 valid pixels at frame 1 x=8, got {int(val_f1[:, 8].sum())}/30"
    err_f1 = float(np.max(np.abs(bg_f1[:, 8] - gt_pan[1, 45:75, 8])))
    assert err_f1 < (2.0 / 255.0), f"Frame 1 x=8 max RGB error {err_f1 * 255.0:.2f}/255 (>= 2/255)"

    # Frame 2 at x=32 (local column 8 in [24..44), rows 45..75 -> 30 pixels)
    bg_f2, val_f2 = plate.sample_for_frame(2, 24, 45, 44, 75)
    assert int(val_f2[:, 8].sum()) == 30, f"Expected 30/30 valid pixels at frame 2 x=32, got {int(val_f2[:, 8].sum())}/30"
    err_f2 = float(np.max(np.abs(bg_f2[:, 8] - gt_pan[2, 45:75, 32])))
    assert err_f2 < (2.0 / 255.0), f"Frame 2 x=32 max RGB error {err_f2 * 255.0:.2f}/255 (>= 2/255)"
