"""Regression tests for NatuPy v0.2.0 parity, pose-drive validation, and extreme-input guards."""

from __future__ import annotations

import math

import numpy as np
import pytest

from natupy_comfy.physics import (
    CONDITIONS,
    GRAVITY,
    OFFICIAL_VOLUMES_ML,
    _drive_from_poses_fast,
    _fast_step_natupy_model,
    _get_natupy_arrays,
    _import_natupy,
    _is_canonical_drive_from_poses,
    _is_canonical_natupy_sway_class,
    _step_arrays_batch,
    simulate_dual_from_thorax_drives,
)


def _rot_y(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_x(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_z(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _sample_drives_and_arms(n: int = 24, fps: float = 120.0) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(n, dtype=np.float64) / fps
    drives = np.zeros((n, 9), dtype=np.float64)
    drives[:, 0] = 2.4 * np.sin(2.0 * math.pi * 2.5 * t)
    drives[:, 1] = -GRAVITY + 6.5 * np.sin(2.0 * math.pi * 3.1 * t + 0.3)
    drives[:, 2] = 1.8 * np.cos(2.0 * math.pi * 2.0 * t)
    drives[:, 3] = 0.45 * np.sin(2.0 * math.pi * 1.7 * t)
    drives[:, 4] = 1.15 * np.cos(2.0 * math.pi * 2.2 * t)
    drives[:, 5] = -0.35 * np.sin(2.0 * math.pi * 1.3 * t)
    drives[:, 6] = 3.2 * np.cos(2.0 * math.pi * 1.7 * t)
    drives[:, 7] = -8.0 * np.sin(2.0 * math.pi * 2.2 * t)
    drives[:, 8] = 2.1 * np.cos(2.0 * math.pi * 1.3 * t)
    arms = 0.6 * np.sin(2.0 * math.pi * 2.0 * t + 0.2)
    return drives, arms


def test_canonical_natupy_v020_detection_and_all_36_tables():
    natupy = _import_natupy()
    assert _is_canonical_natupy_sway_class(natupy) is True
    assert _is_canonical_drive_from_poses(natupy) is True
    assert hasattr(natupy.SwayModel, "bake")
    assert tuple(natupy.VOLUMES_ML) == OFFICIAL_VOLUMES_ML
    assert set(natupy.CONDITIONS) == set(CONDITIONS)
    for vol in OFFICIAL_VOLUMES_ML:
        for cond in CONDITIONS:
            m = natupy.SwayModel(vol, cond, adult=True)
            assert len(m.rest) == len(natupy.POINTS)


def test_fast_stepper_72_official_pairs_parity_against_upstream_bake():
    """All 9 official volumes x 4 conditions x 2 sides (72 pairs) match upstream SwayModel.bake() to <1e-13 m."""
    natupy = _import_natupy()
    fps = 120.0
    dt = 1.0 / fps
    n = 20
    drives_arr, arms_arr = _sample_drives_and_arms(n=n, fps=fps)
    drives_list = drives_arr.tolist()
    arms_list = arms_arr.tolist()
    points = tuple(natupy.POINTS)
    sample_idx = list(range(n))

    max_err_all = 0.0
    checked_pairs = 0
    for vol in OFFICIAL_VOLUMES_ML:
        for cond in CONDITIONS:
            for side in ("L", "R"):
                m = natupy.SwayModel(vol, cond, adult=True, side=side, softness=1.0, damping=1.0)
                ref_bake = m.bake(drives_list, fps, arms=arms_list)
                fast_out = _fast_step_natupy_model(m, dt, drives_arr, arms_arr, sample_idx, points)
                assert len(fast_out) == len(ref_bake) == n
                for fr_ref, fr_fast in zip(ref_bake, fast_out):
                    for pt in points:
                        for c_i in range(3):
                            err = abs(fr_ref[pt][c_i] - fr_fast[pt][c_i])
                            if err > max_err_all:
                                max_err_all = err
                checked_pairs += 1

    assert checked_pairs == 72
    assert max_err_all < 1e-13, f"Max parity error across 72 official pairs was {max_err_all:.3e} m"


@pytest.mark.parametrize(
    ("vol", "cond", "side", "softness", "damping"),
    [
        (100.0, "none", "L", 1.5, 0.5),
        (200.0, "bra", "R", 1.8, 0.5),
        (300.0, "sports", "L", 1.6, 0.35),
        (400.0, "bra", "R", 1.4, 0.30),
        (743.54, "bikini", "L", 2.0, 0.25),
        (984.55, "none", "R", 1.7, 0.40),
    ],
)
def test_fast_stepper_tuned_damping_parity_against_upstream_bake(
    vol: float, cond: str, side: str, softness: float, damping: float
):
    """Tuned cases outside the (vol <= 200 & damping < 0.5) stabilization regime match bake() to <1e-13 m."""
    natupy = _import_natupy()
    fps = 120.0
    dt = 1.0 / fps
    n = 24
    drives_arr, arms_arr = _sample_drives_and_arms(n=n, fps=fps)
    points = tuple(natupy.POINTS)
    m = natupy.SwayModel(vol, cond, adult=True, side=side, softness=softness, damping=damping)
    ref_bake = m.bake(drives_arr.tolist(), fps, arms=arms_arr.tolist())
    fast_out = _fast_step_natupy_model(m, dt, drives_arr, arms_arr, list(range(n)), points)
    max_err = max(
        abs(fr_ref[pt][c_i] - fr_fast[pt][c_i])
        for fr_ref, fr_fast in zip(ref_bake, fast_out)
        for pt in points
        for c_i in range(3)
    )
    assert max_err < 1e-13, f"Parity error for ({vol}, {cond}, {side}, {softness}, {damping}): {max_err:.3e}"


@pytest.mark.parametrize(("vol", "cond"), [(100.0, "none"), (200.0, "bra")])
def test_low_volume_underdamped_intentional_substep_stabilization(vol: float, cond: str, monkeypatch):
    """For vol <= 200 mL and damping < 0.5, fast stepper uses h <= 0.001s for stiff-strap stability."""
    natupy = _import_natupy()
    fps = 120.0
    dt = 1.0 / fps
    n = 36
    drives_arr, arms_arr = _sample_drives_and_arms(n=n, fps=fps)
    points = tuple(natupy.POINTS)
    softness, damping = 1.5, 0.25

    m_fast = natupy.SwayModel(vol, cond, adult=True, side="L", softness=softness, damping=damping)
    fast_out = _fast_step_natupy_model(m_fast, dt, drives_arr, arms_arr, list(range(n)), points)
    ref_bake_2ms = m_fast.bake(drives_arr.tolist(), fps, arms=arms_arr.tolist())

    # Exact parity against upstream stepped at max_step = 0.001s (h <= 0.001s)
    monkeypatch.setattr(natupy.model, "_MAX_STEP", 0.001)
    m_1ms = natupy.SwayModel(vol, cond, adult=True, side="L", softness=softness, damping=damping)
    ref_bake_1ms = m_1ms.bake(drives_arr.tolist(), fps, arms=arms_arr.tolist())

    err_1ms = max(
        abs(fr_ref[pt][c_i] - fr_fast[pt][c_i])
        for fr_ref, fr_fast in zip(ref_bake_1ms, fast_out)
        for pt in points
        for c_i in range(3)
    )
    assert err_1ms < 1e-13, f"Expected <1e-13 parity with 0.001s substep reference, got {err_1ms:.3e}"

    diff_2ms = max(
        abs(fr_ref[pt][c_i] - fr_fast[pt][c_i])
        for fr_ref, fr_fast in zip(ref_bake_2ms, fast_out)
        for pt in points
        for c_i in range(3)
    )
    assert diff_2ms > 1e-12, "Expected intentional h <= 0.001s refinement to differ from 0.002s bake()"
    assert diff_2ms < 5e-3, f"Stabilized low-volume underdamped path diverged unexpectedly: {diff_2ms:.3e} m"


@pytest.mark.parametrize("n", [3, 4, 5, 12, 120])
def test_drive_from_poses_fast_matches_upstream_v020(n: int):
    """_drive_from_poses_fast matches natupy.drive_from_poses(..., loop=False) across n=3,4,5,12,120."""
    natupy = _import_natupy()
    fps = 60.0
    t = np.arange(n, dtype=np.float64) / fps
    positions = np.column_stack(
        [
            0.03 * np.sin(2.0 * math.pi * 1.4 * t + 0.1) + 0.005 * t * t,
            0.04 * np.cos(2.0 * math.pi * 2.1 * t) - 0.01 * t,
            0.02 * np.sin(2.0 * math.pi * 0.9 * t + 0.7),
        ]
    )
    rotations = np.stack(
        [_rot_y(0.35 * math.sin(2.0 * math.pi * 1.1 * ti)) @ _rot_x(0.15 * ti) @ _rot_z(0.1 * math.cos(ti)) for ti in t],
        axis=0,
    )
    ref = np.asarray(
        natupy.drive_from_poses(positions.tolist(), rotations.tolist(), fps=fps, loop=False),
        dtype=np.float64,
    )
    fast = _drive_from_poses_fast(positions, rotations, fps=fps)
    assert fast.shape == (n, 9)
    max_err = float(np.max(np.abs(ref - fast)))
    assert max_err < 1e-11, f"n={n}: max abs diff vs upstream drive_from_poses was {max_err:.3e}"


def test_drive_from_poses_fast_rejects_invalid_inputs_without_warnings():
    """Verify invalid fps, shapes, NaN/Inf, reflection/non-orthonormal matrices, and 180-deg jumps raise ValueError."""
    n = 5
    pos = np.zeros((n, 3), dtype=np.float64)
    rot = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3)).copy()

    # Invalid fps values
    for bad_fps in (0.0, -24.0, math.inf, -math.inf, math.nan, 1e-200, 1e200, True):
        with pytest.raises(ValueError):
            _drive_from_poses_fast(pos, rot, fps=bad_fps)  # type: ignore[arg-type]

    # Too few frames / mismatched lengths / wrong shapes
    with pytest.raises(ValueError):
        _drive_from_poses_fast(pos[:2], rot[:2], fps=24.0)
    with pytest.raises(ValueError):
        _drive_from_poses_fast(pos, rot[:4], fps=24.0)
    with pytest.raises(ValueError):
        _drive_from_poses_fast(np.zeros((n, 2)), rot, fps=24.0)
    with pytest.raises(ValueError):
        _drive_from_poses_fast(pos, np.zeros((n, 3, 2)), fps=24.0)

    # Non-finite positions / rotations
    pos_nan = pos.copy()
    pos_nan[2, 1] = math.nan
    with pytest.raises(ValueError):
        _drive_from_poses_fast(pos_nan, rot, fps=24.0)

    pos_inf = pos.copy()
    pos_inf[1, 0] = math.inf
    with pytest.raises(ValueError):
        _drive_from_poses_fast(pos_inf, rot, fps=24.0)

    rot_nan = rot.copy()
    rot_nan[1, 0, 0] = math.nan
    with pytest.raises(ValueError):
        _drive_from_poses_fast(pos, rot_nan, fps=24.0)

    # Reflection matrix (left-handed, det = -1)
    rot_ref = rot.copy()
    rot_ref[2] = np.diag([-1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        _drive_from_poses_fast(pos, rot_ref, fps=24.0)

    # Scaled / non-orthonormal / huge matrices
    rot_scaled = rot.copy()
    rot_scaled[1] = 1.05 * np.eye(3)
    with pytest.raises(ValueError):
        _drive_from_poses_fast(pos, rot_scaled, fps=24.0)

    rot_sheared = rot.copy()
    rot_sheared[1, 0, 1] = 0.05
    with pytest.raises(ValueError):
        _drive_from_poses_fast(pos, rot_sheared, fps=24.0)

    rot_huge = rot.copy()
    rot_huge[0] = 1e200 * np.eye(3)
    with pytest.raises(ValueError):
        _drive_from_poses_fast(pos, rot_huge, fps=24.0)

    # 180-degree ambiguous rotation (exact and within 1e-12 rad)
    rot_180 = rot.copy()
    rot_180[2] = np.diag([-1.0, 1.0, -1.0])
    with pytest.raises(ValueError, match="180-degree"):
        _drive_from_poses_fast(pos, rot_180, fps=24.0)

    rot_near_180 = rot.copy()
    rot_near_180[2] = _rot_y(math.pi - 5e-13)
    with pytest.raises(ValueError, match="180-degree"):
        _drive_from_poses_fast(pos, rot_near_180, fps=24.0)

    # Finite positions that overflow acceleration when divided by h^2
    pos_huge = pos.copy()
    pos_huge[2, 0] = 1e305
    with pytest.raises(ValueError):
        _drive_from_poses_fast(pos_huge, rot, fps=1e4)


def test_step_arrays_batch_rejects_extreme_inputs_and_max_substeps():
    """Verify _step_arrays_batch rejects huge drives, dynamics blowup, 400_bra overflow, and dt > max_substeps."""
    natupy = _import_natupy()
    points = tuple(natupy.POINTS)
    m = natupy.SwayModel(400.0, "bra", adult=True, side="L")
    arrs = _get_natupy_arrays(m, points)
    n = 12
    dt = 1.0 / 120.0
    base_drives = np.zeros((n, 9), dtype=np.float64)
    base_drives[:, 1] = -GRAVITY
    arms = np.zeros(n, dtype=np.float64)
    s_idx = list(range(n))

    # 1) Squared-norm overflow in translational, yaw_rate, and yaw_accel components
    for col in (0, 1, 4, 7):
        d_huge = base_drives.copy()
        d_huge[3, col] = 1e200
        with pytest.raises(ValueError):
            _step_arrays_batch(arrs, 400.0, 1.0, 1.0, ("L", "R"), dt, d_huge, arms, s_idx)

    # 2) Finite drive squared-norm but rotational dynamics blowup (yaw_rate = 1e10)
    d_spin = base_drives.copy()
    d_spin[:, 4] = 1e10
    with pytest.raises(ValueError):
        _step_arrays_batch(arrs, 400.0, 1.0, 1.0, ("L", "R"), dt, d_spin, arms, s_idx)

    # 3) Finite drive squared-norm in 400_bra triggering quartic energy gate overflow (including on skipped frames)
    d_r4_over = base_drives.copy()
    d_r4_over[:, 0] = 1e80
    with pytest.raises(ValueError):
        _step_arrays_batch(arrs, 400.0, 1.0, 1.0, ("L",), dt, d_r4_over, arms, s_idx)

    d_r4_skip = np.zeros((5, 9), dtype=np.float64)
    d_r4_skip[:, 1] = -GRAVITY
    d_r4_skip[1, 0] = 1e78
    with pytest.raises(ValueError):
        _step_arrays_batch(arrs, 400.0, 1.0, 1.0, ("L",), 0.5, d_r4_skip, np.zeros(5), [0, 4])

    # 4) Defensive max_substeps cap (respecting effective substep size, including 0.001s stabilization)
    with pytest.raises(ValueError, match="max_substeps"):
        _step_arrays_batch(arrs, 400.0, 1.0, 1.0, ("L",), 2.5, base_drives, arms, s_idx)
    with pytest.raises(ValueError, match="max_substeps"):
        _step_arrays_batch(arrs, 400.0, 1.0, 1.0, ("L",), 0.5, base_drives, arms, s_idx, max_substeps=100)
    with pytest.raises(ValueError, match="max_substeps"):
        _step_arrays_batch(arrs, 100.0, 1.0, 0.25, ("L",), 0.002, base_drives, arms, s_idx, max_substeps=1)
    with pytest.raises(ValueError, match="max_substeps"):
        _step_arrays_batch(arrs, 400.0, 1.0, 1.0, ("L",), 1e308, base_drives, arms, s_idx)
    for bad_max in (0, -5, True):
        with pytest.raises(ValueError, match="max_substeps"):
            _step_arrays_batch(
                arrs, 400.0, 1.0, 1.0, ("L",), dt, base_drives, arms, s_idx, max_substeps=bad_max  # type: ignore[arg-type]
            )

    # 5) float16 inputs must upcast to float64 before squared-norm check (no false overflow)
    d_f16 = np.zeros((2, 9), dtype=np.float16)
    d_f16[:, 1] = np.float16(-GRAVITY)
    d_f16[:, 7] = np.float16(300.0)
    out_f16 = _step_arrays_batch(arrs, 400.0, 1.0, 1.0, ("L",), dt, d_f16, np.zeros(2, dtype=np.float16), [0, 1])
    assert out_f16.shape == (1, 2, len(points), 3) and np.all(np.isfinite(out_f16))

    # 6) Invalid sample_indices & empty-steps validation before early return
    with pytest.raises(ValueError):
        _step_arrays_batch(arrs, 400.0, 1.0, 1.0, ("L",), dt, np.zeros((0, 9)), np.zeros(0), [0])
    with pytest.raises(ValueError):
        _step_arrays_batch(arrs, 400.0, 1.0, 1.0, ("L",), -1.0, base_drives, arms, [])
    with pytest.raises(ValueError):
        _step_arrays_batch(arrs, 400.0, 1.0, 1.0, ("L",), dt, base_drives, arms, [0.5])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        _step_arrays_batch(arrs, 400.0, 1.0, 1.0, ("L",), dt, base_drives, arms, [math.nan])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        _step_arrays_batch(arrs, 400.0, 1.0, 1.0, ("L",), dt, base_drives, arms, [-1])
    with pytest.raises(ValueError):
        _step_arrays_batch(arrs, 400.0, 1.0, 1.0, ("L",), dt, base_drives, arms, [n])


def test_step_arrays_batch_numpy_solve_fallback_without_fast_solve1(monkeypatch):
    """Ensure NumPy 2.x np.linalg.solve fallback works identically when _FAST_SOLVE1 is unavailable."""
    import natupy_comfy.physics as phys

    natupy = _import_natupy()
    points = tuple(natupy.POINTS)
    m = natupy.SwayModel(400.0, "bra", adult=True, side="L")
    arrs = _get_natupy_arrays(m, points)
    drives_arr, arms_arr = _sample_drives_and_arms(n=12, fps=120.0)
    dt = 1.0 / 120.0
    s_idx = list(range(12))

    # Compare both non-rotational and rotational paths with _FAST_SOLVE1 enabled vs None
    drives_norot = drives_arr.copy()
    drives_norot[:, 3:] = 0.0
    ref_norot = _step_arrays_batch(arrs, 400.0, 1.0, 1.0, ("L", "R"), dt, drives_norot, arms_arr, s_idx)
    ref_rot = _step_arrays_batch(arrs, 400.0, 1.0, 1.0, ("L", "R"), dt, drives_arr, arms_arr, s_idx)

    monkeypatch.setattr(phys, "_FAST_SOLVE1", None)
    fb_norot = _step_arrays_batch(arrs, 400.0, 1.0, 1.0, ("L", "R"), dt, drives_norot, arms_arr, s_idx)
    fb_rot = _step_arrays_batch(arrs, 400.0, 1.0, 1.0, ("L", "R"), dt, drives_arr, arms_arr, s_idx)

    assert float(np.max(np.abs(ref_norot - fb_norot))) < 1e-14
    assert float(np.max(np.abs(ref_rot - fb_rot))) < 1e-14


def test_simulate_dual_from_thorax_drives_rejects_extreme_yaw_drives():
    """Extreme yaw_rate / yaw_accel passed through simulate_dual_from_thorax_drives must raise ValueError cleanly."""
    n = 16
    tx = np.zeros(n, dtype=np.float64)
    ty = np.zeros(n, dtype=np.float64)

    for bad_yr in (1e200, 1e10):
        with pytest.raises(ValueError):
            simulate_dual_from_thorax_drives(
                tx,
                ty,
                fps=24.0,
                volume_ml=400.0,
                condition="bra",
                confirm_adult_character=True,
                yaw_rate=np.full(n, bad_yr, dtype=np.float64),
                smooth_window=0,
                preroll_s=0.0,
            )

    for bad_ya in (1e200, 1e153):
        with pytest.raises(ValueError):
            simulate_dual_from_thorax_drives(
                tx,
                ty,
                fps=24.0,
                volume_ml=400.0,
                condition="bra",
                confirm_adult_character=True,
                yaw_accel=np.full(n, bad_ya, dtype=np.float64),
                smooth_window=0,
                preroll_s=0.0,
            )
