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

from natupy_comfy import tracker, warp
from natupy_comfy.perception.protocol import AlphaROI
from natupy_comfy.physics import MOVING_CONTROL_POINTS, simulate_from_activity
from natupy_comfy.warp.clean_plate import (
    build_eroded_pull_push_plate,
    build_shot_clean_plate,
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
    _side_visibility_weights_for_yaw,
    evaluate_rendered_n3_lobes,
    get_canonical_rest,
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
    sh.is_quasi_static = np.zeros(n, dtype=bool)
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

    # Zero yaw-threshold comparisons (>= 45, < 45, < 48, >= 60, >= 70) in core warp modules
    yaw_audited_files = (
        "surface3d.py",
        "svf.py",
        "clean_plate.py",
        "render.py",
        "bg_lock.py",
        "pipeline.py",
        "still.py",
    )
    forbidden_cmp_specs = (
        (ast.GtE, 45.0),
        (ast.Lt, 45.0),
        (ast.Lt, 48.0),
        (ast.GtE, 60.0),
        (ast.GtE, 70.0),
    )
    forbidden_rad_vals = tuple(math.radians(d) for d in (45.0, 48.0, 60.0, 70.0))
    regex_yaw_thresh = re.compile(r"(?:>=\s*45|(?<!<)<\s*45|(?<!<)<\s*48|>=\s*60|>=\s*70)\b")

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
            if isinstance(sub, ast.Name) and "yaw" in sub.id.lower():
                return True
            if isinstance(sub, ast.Attribute) and "yaw" in sub.attr.lower():
                return True
        return False

    for fname in yaw_audited_files:
        fpath = WARP_PKG_DIR / fname
        assert fpath.is_file(), f"Missing warp module {fpath}"
        src = fpath.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(fpath))

        # AST inspection of all Compare nodes
        for node in ast.walk(tree):
            if not isinstance(node, ast.Compare):
                continue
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
                    if any(abs(abs(val) - d) < 1e-3 for d in (45.0, 48.0, 60.0, 70.0)) or any(
                        abs(abs(val) - rv) < 1e-3 for rv in forbidden_rad_vals
                    ):
                        pytest.fail(f"Forbidden yaw angle threshold ({val}) at {fname}:{node.lineno}")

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
    outside_mask==0, float64 detJ>=0.20, smooth convex upper contour on f=10 & f=81, zero PyTorch, fast CPU SVF."""
    cap = cv2.VideoCapture(SMOKE_VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    fs = []
    for _ in range(90):
        ok, bgr = cap.read()
        if not ok:
            break
        fs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    arr = np.stack(fs, axis=0)
    assert arr.shape[0] >= 82, f"Expected >= 82 frames in O1_side to cover f=10 and f=81, got {arr.shape[0]}"

    tr = tracker.analyze_video_track(arr, fps=fps, compact_output=True)
    assert tr.has_eligible_subject is True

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

    # Smooth convex upper contour check on f=10 and f=81 (ZERO sharp concavity or beak spike!)
    assert r743_none is not None
    for fi, min_lift in ((10, 12.0), (81, 12.0)):
        orig_f = arr[fi]
        out_f = r743_none.images_rgb[fi]
        wall_ref = orig_f[200:350, 620:720].mean(axis=(0, 1))

        def _extract_contour(img: np.ndarray) -> tuple[float, np.ndarray]:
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
            return (mean_apex_y, xs_arr[max(0, apex_i - 55) : apex_i + 1])

        orig_apex_y, _ = _extract_contour(orig_f)
        out_apex_y, upper = _extract_contour(out_f)
        lift_px = float(orig_apex_y - out_apex_y)
        assert lift_px >= min_lift, f"f={fi}: expected real upward bust lift >= {min_lift} px, got {lift_px:+.1f} px"
        assert len(upper) >= 35

        d1 = np.diff(upper)
        d2 = np.diff(upper, 2)
        assert float(d1.min()) >= -3.0, f"f={fi}: sharp upper-contour concavity pinch detected (min d1={d1.min():.1f})"
        assert float(d1.max()) <= 6.0, f"f={fi}: sharp upper-contour beak spike detected (max d1={d1.max():.1f})"
        assert float(np.max(np.abs(d2))) <= 6.0, f"f={fi}: jagged upper-contour curvature (max |d2|={np.max(np.abs(d2)):.1f})"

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
