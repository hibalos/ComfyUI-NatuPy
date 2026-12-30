"""Unit tests for natupy_comfy.physics."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from natupy_comfy.physics import (
    ACTIVITIES,
    OFFICIAL_VOLUMES_ML,
    render_motion_plot,
    resolve_volume_weights,
    simulate_from_activity,
    simulate_from_thorax_track,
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

    with pytest.raises(ValueError):
        resolve_volume_weights(50.0)
    with pytest.raises(ValueError):
        resolve_volume_weights(1200.0)


def test_monotonic_volume_and_condition_response():
    # Jump rope 400mL standard: sports < bra < none
    s_sports = simulate_from_activity(400.0, "sports", "jump_rope", frames=48, confirm_adult_character=True)
    s_bra = simulate_from_activity(400.0, "bra", "jump_rope", frames=48, confirm_adult_character=True)
    s_none = simulate_from_activity(400.0, "none", "jump_rope", frames=48, confirm_adult_character=True)
    assert s_sports.metrics["n3_dy_p2p_mm"] < s_bra.metrics["n3_dy_p2p_mm"] < s_none.metrics["n3_dy_p2p_mm"]

    # Interpolated arbitrary mL lies strictly between bracketing official buckets
    s_300 = simulate_from_activity(300.0, "none", "jump_rope", frames=48, confirm_adult_character=True)
    s_350 = simulate_from_activity(350.0, "none", "jump_rope", frames=48, confirm_adult_character=True)
    s_400 = simulate_from_activity(400.0, "none", "jump_rope", frames=48, confirm_adult_character=True)
    assert s_350.exact_fem_bucket is False
    assert s_300.metrics["n3_dy_p2p_mm"] < s_350.metrics["n3_dy_p2p_mm"] < s_400.metrics["n3_dy_p2p_mm"]


@pytest.mark.parametrize("activity", ACTIVITIES)
def test_all_activities_simulate_cleanly(activity: str):
    sim = simulate_from_activity(400.0, "bra", activity, frames=36, fps=24.0, confirm_adult_character=True)
    assert sim.frames == 36
    assert len(sim.displacements) == 36
    parsed = json.loads(sim.to_metrics_json())
    assert parsed["activity"] == activity
    assert math.isfinite(parsed["n3_dy_p2p_mm"])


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
    # C1/C2 smooth warmup ramp + G limiter must prevent frame-0 acceleration blowout
    assert sim.metrics["effective_g_max"] <= 3.0
    assert abs(sim.displacements[0]["N3"][1] * 1000.0) < 40.0

    plot = render_motion_plot(sim, width=960, height=540)
    assert plot.shape == (540, 960, 3)
    assert plot.dtype == np.uint8
    assert float(np.std(plot)) > 15.0
