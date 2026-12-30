"""Unit tests for natupy_comfy.physics (dual-side L+R, world->thorax yaw rotation, soft-knee limiter)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from natupy_comfy.physics import (
    ACTIVITIES,
    GRAVITY,
    OFFICIAL_VOLUMES_ML,
    _import_natupy,
    render_motion_plot,
    resolve_volume_weights,
    rotate_world_drive_to_thorax,
    simulate_dual_from_thorax_drives,
    simulate_from_activity,
    simulate_from_thorax_track,
    soft_knee_limit_drive_vec,
)


def test_adult_confirmation_required():
    with pytest.raises(ValueError, match="adult"):
        simulate_from_activity(400.0, "bra", "jump_rope", frames=24, confirm_adult_character=False)


def test_volume_resolution_modes():
    w_exact, is_exact = resolve_volume_weights(400.0, "strict")
    assert is_exact is True
    assert w_exact == [(400.0, 1.0)]

    with pytest.raises(ValueError):
        resolve_volume_weights(350.0, "strict")

    w_near, is_exact_near = resolve_volume_weights(360.0, "nearest")
    assert is_exact_near is False
    assert w_near == [(400.0, 1.0)]

    w_interp, is_exact_interp = resolve_volume_weights(350.0, "interpolate")
    assert is_exact_interp is False
    assert len(w_interp) == 2
    assert w_interp[0][0] == 300.0 and w_interp[1][0] == 400.0
    assert math.isclose(w_interp[0][1], 0.5, abs_tol=1e-6)
    assert math.isclose(w_interp[1][1], 0.5, abs_tol=1e-6)

    w_zero, is_exact_zero = resolve_volume_weights(0.0, "interpolate")
    assert is_exact_zero is False and w_zero == []

    w_sub, is_exact_sub = resolve_volume_weights(50.0, "interpolate")
    assert is_exact_sub is False and len(w_sub) == 1
    assert w_sub[0][0] == 100.0 and math.isclose(w_sub[0][1], 0.5, abs_tol=1e-6)

    with pytest.raises(ValueError):
        resolve_volume_weights(0.0, "strict")
    with pytest.raises(ValueError):
        resolve_volume_weights(50.0, "strict")
    with pytest.raises(ValueError):
        resolve_volume_weights(-5.0)
    with pytest.raises(ValueError):
        resolve_volume_weights(1200.0)


def test_zero_and_sub100_volume_simulation_monotonic():
    s0 = simulate_from_activity(0.0, "none", "jump_rope", frames=36, confirm_adult_character=True)
    s50 = simulate_from_activity(50.0, "none", "jump_rope", frames=36, confirm_adult_character=True)
    s100 = simulate_from_activity(100.0, "none", "jump_rope", frames=36, confirm_adult_character=True)
    assert s0.metrics["n3_dy_p2p_mm"] == 0.0
    assert s0.exact_fem_bucket is False and s50.exact_fem_bucket is False and s100.exact_fem_bucket is True
    # Sub-100 rest geometry must stay at anatomical 100 mL coordinates (NOT collapsed to origin!)
    assert math.isclose(s50.rest_L["N3"][2], s100.rest_L["N3"][2], rel_tol=1e-6)
    assert math.isclose(s50.metrics["n3_dy_p2p_mm"], 0.5 * s100.metrics["n3_dy_p2p_mm"], abs_tol=0.05)


def test_monotonic_volume_and_condition_response():
    s_sports = simulate_from_activity(400.0, "sports", "jump_rope", frames=48, confirm_adult_character=True)
    s_bra = simulate_from_activity(400.0, "bra", "jump_rope", frames=48, confirm_adult_character=True)
    s_none = simulate_from_activity(400.0, "none", "jump_rope", frames=48, confirm_adult_character=True)
    assert s_sports.metrics["n3_dy_p2p_mm"] < s_bra.metrics["n3_dy_p2p_mm"] < s_none.metrics["n3_dy_p2p_mm"]

    s_300 = simulate_from_activity(300.0, "none", "jump_rope", frames=48, confirm_adult_character=True)
    s_350 = simulate_from_activity(350.0, "none", "jump_rope", frames=48, confirm_adult_character=True)
    s_400 = simulate_from_activity(400.0, "none", "jump_rope", frames=48, confirm_adult_character=True)
    assert s_350.exact_fem_bucket is False
    assert s_300.metrics["n3_dy_p2p_mm"] < s_350.metrics["n3_dy_p2p_mm"] < s_400.metrics["n3_dy_p2p_mm"]


@pytest.mark.parametrize("activity", ACTIVITIES)
def test_all_activities_simulate_cleanly_dual_side(activity: str):
    sim = simulate_from_activity(400.0, "bra", activity, frames=36, fps=24.0, confirm_adult_character=True)
    assert sim.frames == 36
    assert len(sim.displacements) == 36
    assert len(sim.displacements_L) == 36
    assert len(sim.displacements_R) == 36
    assert sim.rest_L["N3"][0] > 0 and sim.rest_R["N3"][0] < 0
    assert sim.rest is sim.rest_L
    parsed = json.loads(sim.to_metrics_json())
    assert parsed["activity"] == activity
    assert parsed["dual_side"] is True
    assert math.isfinite(parsed["n3_dy_p2p_mm"])


def test_soft_knee_limiter_linear_at_2g_and_no_global_clip_crush():
    # At 2.0G (< 0.8 * 3.2G = 2.56G): MUST be exact identity (zero tanh attenuation!)
    fx, fy, fz = soft_knee_limit_drive_vec(0.0, -2.0 * GRAVITY, 0.0, max_accel_g=3.2, knee_ratio=0.8)
    assert math.isclose(fy, -2.0 * GRAVITY, rel_tol=1e-9, abs_tol=1e-9)

    # Huge 15G spike: smoothly limited strictly below 3.2G
    fx_s, fy_s, fz_s = soft_knee_limit_drive_vec(0.0, -15.0 * GRAVITY, 0.0, max_accel_g=3.2, knee_ratio=0.8)
    mag_g = math.sqrt(fx_s**2 + fy_s**2 + fz_s**2) / GRAVITY
    assert 2.56 < mag_g < 3.2001

    # Single-frame outlier spike in track must NOT crush normal amplitude elsewhere in clip
    fps = 24.0
    n = 60
    t = np.arange(n) / fps
    ty_clean = 0.025 * np.sin(2.0 * math.pi * 2.0 * t)
    ty_spike = ty_clean.copy()
    ty_spike[10] += 0.25  # huge 250 mm 1-frame spike
    s_clean = simulate_dual_from_thorax_drives(np.zeros(n), ty_clean, fps=fps, volume_ml=400.0, condition="none", confirm_adult_character=True, smooth_window=0)
    s_spike = simulate_dual_from_thorax_drives(np.zeros(n), ty_spike, fps=fps, volume_ml=400.0, condition="none", confirm_adult_character=True, smooth_window=0)
    # Tail frames (35..58) must retain > 85% of clean amplitude (no global clip crush!)
    dy_clean_tail = np.ptp([d["N3"][1] for d in s_clean.displacements_L[35:]])
    dy_spike_tail = np.ptp([d["N3"][1] for d in s_spike.displacements_L[35:]])
    assert dy_spike_tail / max(dy_clean_tail, 1e-6) > 0.85


def test_side_view_fore_aft_rotation_correlates_positively_with_direct_natupy():
    """P0 fix check: side-view horizontal surge projects into drive[2], matching direct NatuPy dZ (r > +0.90)."""
    natupy = _import_natupy()
    fps = 24.0
    n = 64
    t = np.arange(n) / fps
    surge_m = 0.035 * np.sin(2.0 * math.pi * 1.6 * t)

    # Direct NatuPy reference along +z (thorax forward)
    sim_fps = 120
    warmup_s = 1.0
    total_s = warmup_s + (n - 1) / fps
    n_sim = int(round(total_s * sim_fps)) + 1
    t_sim = np.linspace(0.0, total_s, n_sim)
    z_ref = np.where(t_sim >= warmup_s, 0.035 * np.sin(2.0 * math.pi * 1.6 * (t_sim - warmup_s)), 0.0)
    eye3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    drives_ref = natupy.drive_from_poses([(0.0, 0.0, float(z)) for z in z_ref], [eye3] * n_sim, fps=sim_fps)
    m_ref = natupy.SwayModel(400.0, "none", adult=True, side="R")
    dt = 1.0 / sim_fps
    out_ref = [m_ref.step(dt, d)["N3"][2] for d in drives_ref]
    ref_idx = [min(n_sim - 1, int(round((warmup_s + f / fps) * sim_fps))) for f in range(n)]
    dz_direct = np.array([out_ref[i] for i in ref_idx], dtype=np.float64)

    # side_right (yaw = +pi/2): forward surge is +X_world
    sim_sr = simulate_dual_from_thorax_drives(
        thorax_x_m=surge_m,
        thorax_y_m=np.zeros(n),
        yaw_rad=math.pi * 0.5,
        fps=fps,
        volume_ml=400.0,
        condition="none",
        confirm_adult_character=True,
        side="R",
        smooth_window=0,
    )
    dz_sr = np.array([d["N3"][2] for d in sim_sr.displacements_R], dtype=np.float64)
    r_sr = float(np.corrcoef(dz_direct[12:], dz_sr[12:])[0, 1])
    assert r_sr > 0.95, f"side_right fore-aft correlation failed: r={r_sr:.3f}"

    # side_left (yaw = -pi/2): forward surge is -X_world
    sim_sl = simulate_dual_from_thorax_drives(
        thorax_x_m=-surge_m,
        thorax_y_m=np.zeros(n),
        yaw_rad=-math.pi * 0.5,
        fps=fps,
        volume_ml=400.0,
        condition="none",
        confirm_adult_character=True,
        side="L",
        smooth_window=0,
    )
    dz_sl = np.array([d["N3"][2] for d in sim_sl.displacements_L], dtype=np.float64)
    r_sl = float(np.corrcoef(dz_direct[12:], dz_sl[12:])[0, 1])
    assert r_sl > 0.95, f"side_left fore-aft correlation failed: r={r_sl:.3f}"


def test_front_view_lateral_sway_dual_L_and_R_parallel():
    """P0 fix check: front-view lateral sway moves L and R breasts in parallel (r > +0.95), NOT opposite mirror!"""
    fps = 24.0
    n = 60
    t = np.arange(n) / fps
    lat_m = 0.035 * np.sin(2.0 * math.pi * 1.8 * t)
    sim = simulate_dual_from_thorax_drives(
        thorax_x_m=lat_m,
        thorax_y_m=np.zeros(n),
        yaw_rad=0.0,
        fps=fps,
        volume_ml=400.0,
        condition="none",
        confirm_adult_character=True,
    )
    dx_L = np.array([d["N3"][0] for d in sim.displacements_L], dtype=np.float64)
    dx_R = np.array([d["N3"][0] for d in sim.displacements_R], dtype=np.float64)
    r_lr = float(np.corrcoef(dx_L[8:], dx_R[8:])[0, 1])
    assert r_lr > 0.95, f"Front lateral sway L vs R must be parallel, got r={r_lr:.3f}"


def test_simulate_from_thorax_track_and_plot():
    fps = 24.0
    n = 48
    t = np.arange(n) / fps
    tx = np.zeros(n)
    ty = 0.03 * np.sin(2.0 * math.pi * 2.0 * t)
    sim = simulate_from_thorax_track(tx, ty, fps=fps, volume_ml=450.0, condition="none", confirm_adult_character=True)
    assert sim.frames == n
    assert sim.sim_fps >= 60
    assert sim.metrics["n3_dy_p2p_mm"] > 10.0
    assert sim.metrics["effective_g_max"] <= 3.2
    assert abs(sim.displacements[0]["N3"][1] * 1000.0) < 40.0

    plot = render_motion_plot(sim, width=960, height=540)
    assert plot.shape == (540, 960, 3)
    assert plot.dtype == np.uint8
    assert float(np.std(plot)) > 15.0
