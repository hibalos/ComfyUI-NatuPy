"""NatuPy dual-side simulation engine wrapper, mL interpolation, world->thorax yaw rotation, soft-knee limiter, and OpenCV plot."""

from __future__ import annotations

import json
import math
import os
import sys
import threading
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_banded
from scipy.signal import butter, lfilter, savgol_filter, sosfiltfilt

GRAVITY: float = 9.80665

OFFICIAL_VOLUMES_ML: tuple[float, ...] = (
    100.0,
    200.0,
    300.0,
    400.0,
    534.21,
    635.07,
    743.54,
    859.93,
    984.55,
)
MIN_VOLUME_ML: float = 0.0
MIN_OFFICIAL_VOLUME_ML: float = OFFICIAL_VOLUMES_ML[0]
MAX_VOLUME_ML: float = OFFICIAL_VOLUMES_ML[-1]
CONDITIONS: tuple[str, ...] = ("bra", "none", "sports", "bikini")
ACTIVITIES: tuple[str, ...] = (
    "jump_rope",
    "run",
    "jog",
    "walk",
    "dance",
    "idle_breathe",
)
MOVING_CONTROL_POINTS: tuple[str, ...] = (
    "T2",
    "U2",
    "U3",
    "U4",
    "M2",
    "M3",
    "M4",
    "N2",
    "N3",
    "N4",
    "B2",
    "B3",
)

_ACTIVITY_DEFAULT_HZ: dict[str, float] = {
    "jump_rope": 2.0,
    "run": 2.8,
    "jog": 2.4,
    "walk": 1.85,
    "dance": 2.1,
    "idle_breathe": 0.25,
}


def _capture_canonical_sway(natupy_mod: Any) -> None:
    """Capture the authentic unmodified natupy.model.SwayModel class, unbound step, and drive_from_poses once."""
    global _CANONICAL_SWAY_CLS, _CANONICAL_SWAY_STEP, _CANONICAL_DRIVE_FROM_POSES
    if _CANONICAL_SWAY_CLS is None:
        model_mod = getattr(natupy_mod, "model", None)
        orig_cls = getattr(model_mod, "SwayModel", None) if model_mod is not None else None
        step_fn = getattr(orig_cls, "step", None) if orig_cls is not None else None
        if (
            orig_cls is not None
            and getattr(orig_cls, "__module__", None) == "natupy.model"
            and getattr(orig_cls, "__name__", None) == "SwayModel"
            and getattr(step_fn, "__module__", None) == "natupy.model"
            and getattr(step_fn, "__qualname__", None) == "SwayModel.step"
        ):
            _CANONICAL_SWAY_CLS = orig_cls
            _CANONICAL_SWAY_STEP = step_fn
    if _CANONICAL_DRIVE_FROM_POSES is None:
        drive_mod = getattr(natupy_mod, "drive", None)
        orig_dfp = getattr(drive_mod, "drive_from_poses", None) if drive_mod is not None else None
        if (
            orig_dfp is not None
            and getattr(orig_dfp, "__module__", None) == "natupy.drive"
            and getattr(orig_dfp, "__name__", None) == "drive_from_poses"
        ):
            _CANONICAL_DRIVE_FROM_POSES = orig_dfp


def _import_natupy():
    """Import natupy, honoring optional NATUPY_SRC env var for local development."""
    try:
        import natupy  # type: ignore

        _capture_canonical_sway(natupy)
        return natupy
    except ImportError:
        src = os.environ.get("NATUPY_SRC", "").strip()
        if src and os.path.isdir(src) and src not in sys.path:
            sys.path.insert(0, src)
            try:
                import natupy  # type: ignore

                _capture_canonical_sway(natupy)
                return natupy
            except ImportError:
                pass
        raise ImportError(
            "NatuPy is not installed. Install it via:\n"
            "  pip install git+https://github.com/mino-minomushi/NatuPy.git@631e85f1375da1ba3989e86978b3cffb07093d74"
        ) from None


def resolve_volume_weights(
    volume_ml: float,
    volume_mode: str = "interpolate",
) -> tuple[list[tuple[float, float]], bool]:
    """Resolve an arbitrary volume_ml in [0.0, 984.55] to official NatuPy buckets.

    - 0.0 mL (interpolate/nearest): returns ([], False) -> exact zero displacement.
    - 0 < volume_ml < 100 mL (interpolate): scales the 100 mL FEM bucket linearly by volume_ml / 100.0.
    - 100.0..984.55 mL: exact or linear interpolation between adjacent official NatuPy FEM buckets.
    - strict mode: requires one of the 9 exact official FEM buckets (100.0..984.55 mL).

    Returns ([(bucket_ml, weight), ...], is_exact_fem_bucket).
    """
    v = float(volume_ml)
    if not math.isfinite(v) or v < MIN_VOLUME_ML - 1e-6 or v > MAX_VOLUME_ML + 1e-6:
        raise ValueError(
            f"volume_ml must be between {MIN_VOLUME_ML:g} and {MAX_VOLUME_ML:g} mL (got {volume_ml!r})."
        )
    v = max(MIN_VOLUME_ML, min(MAX_VOLUME_ML, v))

    for official in OFFICIAL_VOLUMES_ML:
        if abs(v - official) <= 1e-3:
            return [(official, 1.0)], True

    if volume_mode == "strict":
        raise ValueError(
            f"volume_ml={v:g} is not one of the 9 exact NatuPy buckets {OFFICIAL_VOLUMES_ML}. "
            "Use volume_mode='interpolate' or 'nearest' for arbitrary mL values."
        )

    if volume_mode == "nearest":
        if v < 0.5 * MIN_OFFICIAL_VOLUME_ML:
            return [], False
        nearest = min(OFFICIAL_VOLUMES_ML, key=lambda x: abs(x - v))
        return [(nearest, 1.0)], False

    if volume_mode != "interpolate":
        raise ValueError(f"Unknown volume_mode={volume_mode!r}; expected 'interpolate', 'nearest', or 'strict'.")

    if v <= 1e-6:
        return [], False
    if v < MIN_OFFICIAL_VOLUME_ML:
        return [(MIN_OFFICIAL_VOLUME_ML, v / MIN_OFFICIAL_VOLUME_ML)], False

    for lo, hi in zip(OFFICIAL_VOLUMES_ML[:-1], OFFICIAL_VOLUMES_ML[1:]):
        if lo <= v <= hi:
            t = (v - lo) / (hi - lo)
            return [(lo, 1.0 - t), (hi, t)], False

    return [(OFFICIAL_VOLUMES_ML[-1], 1.0)], False


def _yaw_matrix(theta_rad: float) -> tuple[tuple[float, float, float], ...]:
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    return (
        (c, 0.0, s),
        (0.0, 1.0, 0.0),
        (-s, 0.0, c),
    )


def soft_knee_limit_drive_vec(
    fx: float,
    fy: float,
    fz: float,
    max_accel_g: float = 3.2,
    knee_ratio: float = 0.8,
) -> tuple[float, float, float]:
    """C2-smooth soft-knee isotropic limiter on specific-force vector drive[0:3].

    Linear (exact identity) up to `knee_ratio * max_a` (2.56G for max_a=3.2G),
    smoothly saturating via tanh knee above toward `max_a = max_accel_g * GRAVITY`.
    Never attenuates normal 1-2.5G motion and never globally crushes an entire clip
    because of a single outlier spike.
    """
    max_a = max(0.5, float(max_accel_g)) * GRAVITY
    knee = max(0.1, min(0.98, float(knee_ratio))) * max_a
    headroom = max_a - knee
    r = math.sqrt(fx * fx + fy * fy + fz * fz)
    if r <= knee or headroom <= 1e-9:
        return (fx, fy, fz)
    r_lim = knee + headroom * math.tanh((r - knee) / headroom)
    scale = r_lim / r
    return (fx * scale, fy * scale, fz * scale)


def rotate_world_drive_to_thorax(
    fx_w: float,
    fy_w: float,
    fz_w: float,
    yaw_rad: float,
) -> tuple[float, float, float]:
    """Rotate world-frame specific force (X=screen right, Y=up, Z=toward camera) into 3D thorax frame via R(yaw)^T.

    Thorax frame matches NatuPy: x=body left, y=up, z=body forward.
    At yaw=0 (front): thorax frame == world frame.
    At yaw=+pi/2 (side_right, facing screen right): +X_world maps to +z_thorax (fore-aft).
    At yaw=-pi/2 (side_left, facing screen left): -X_world maps to +z_thorax (fore-aft).
    """
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    fx_b = fx_w * c - fz_w * s
    fy_b = fy_w
    fz_b = fx_w * s + fz_w * c
    return (fx_b, fy_b, fz_b)


def build_activity_trajectory(
    activity: str,
    frames: int,
    fps: float,
    sim_fps: int = 120,
    warmup_s: float = 2.0,
    frequency_hz: float = 0.0,
    amplitude_scale: float = 1.0,
) -> tuple[list[tuple[float, float, float]], list[tuple[tuple[float, float, float], ...]], list[float], list[int]]:
    """Build smooth synthetic thorax trajectory (positions m, 3x3 rotations, arm swing, output sample indices)."""
    if activity not in ACTIVITIES:
        raise ValueError(f"Unsupported activity={activity!r}; expected one of {ACTIVITIES}.")
    fps_f = float(fps)
    if frames < 3 or not (math.isfinite(fps_f) and fps_f > 0.0):
        raise ValueError(f"frames must be >= 3 and fps must be finite and > 0 (got frames={frames}, fps={fps}).")
    sim_fps = max(60, int(sim_fps), int(math.ceil(fps_f)))
    pos_arr, rot_arr, arms_arr, sample_indices = _build_activity_arrays(
        activity=activity,
        frames=frames,
        fps=fps_f,
        sim_fps=sim_fps,
        warmup_s=warmup_s,
        frequency_hz=frequency_hz,
        amplitude_scale=amplitude_scale,
    )
    positions = [(float(p[0]), float(p[1]), float(p[2])) for p in pos_arr.tolist()]
    rotations = [
        (
            (float(r[0][0]), float(r[0][1]), float(r[0][2])),
            (float(r[1][0]), float(r[1][1]), float(r[1][2])),
            (float(r[2][0]), float(r[2][1]), float(r[2][2])),
        )
        for r in rot_arr.tolist()
    ]
    arms = [float(a) for a in arms_arr.tolist()]
    return positions, rotations, arms, sample_indices


def _build_activity_arrays(
    activity: str,
    frames: int,
    fps: float,
    sim_fps: int = 120,
    warmup_s: float = 2.0,
    frequency_hz: float = 0.0,
    amplitude_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Vectorized NumPy synthetic thorax trajectory matching build_activity_trajectory bit-for-bit."""
    if activity not in ACTIVITIES:
        raise ValueError(f"Unsupported activity={activity!r}; expected one of {ACTIVITIES}.")
    fps_f = float(fps)
    if frames < 3 or not (math.isfinite(fps_f) and fps_f > 0.0):
        raise ValueError(f"frames must be >= 3 and fps must be finite and > 0 (got frames={frames}, fps={fps}).")
    sim_fps = max(60, int(sim_fps), int(math.ceil(fps_f)))
    freq = float(frequency_hz) if frequency_hz > 0 else _ACTIVITY_DEFAULT_HZ[activity]
    scale = max(0.05, float(amplitude_scale))

    duration_s = (frames - 1) / fps_f
    total_s = warmup_s + duration_s + 0.25
    n_sim = max(int(math.ceil(total_s * sim_fps)) + 1, 16)

    t = np.arange(n_sim, dtype=np.float64) / float(sim_fps)
    phi = (2.0 * math.pi * freq) * t

    pos = np.zeros((n_sim, 3), dtype=np.float64)
    rot = np.broadcast_to(np.eye(3, dtype=np.float64), (n_sim, 3, 3)).copy()
    arms = np.zeros(n_sim, dtype=np.float64)

    yaw_deg = 0.0
    if activity == "jump_rope":
        # Verified 2 Hz jump-rope profile: ~69.1 mm p2p, 0.36G..2.47G at scale=1.0
        pos[:, 1] = 0.032 * scale * (-np.cos(phi) - 0.28 * np.cos(2.0 * phi) - 0.08 * np.cos(3.0 * phi))
    elif activity == "run":
        pos[:, 1] = 0.024 * scale * (-np.cos(phi) - 0.22 * np.cos(2.0 * phi))
        s_half = np.sin(0.5 * phi)
        pos[:, 0] = 0.007 * scale * s_half
        yaw_deg = 4.5 * scale
        arms = np.clip(0.72 * scale * s_half, -1.0, 1.0)
    elif activity == "jog":
        pos[:, 1] = 0.0175 * scale * (-np.cos(phi) - 0.18 * np.cos(2.0 * phi))
        s_half = np.sin(0.5 * phi)
        pos[:, 0] = 0.005 * scale * s_half
        yaw_deg = 3.0 * scale
        arms = np.clip(0.48 * scale * s_half, -1.0, 1.0)
    elif activity == "walk":
        pos[:, 1] = 0.0105 * scale * (-np.cos(phi) - 0.10 * np.cos(2.0 * phi))
        s_half = np.sin(0.5 * phi)
        pos[:, 0] = 0.006 * scale * s_half
        yaw_deg = 2.5 * scale
        arms = np.clip(0.28 * scale * s_half, -1.0, 1.0)
    elif activity == "dance":
        pos[:, 1] = 0.018 * scale * (-np.cos(phi) - 0.15 * np.cos(2.0 * phi))
        s_half = np.sin(0.5 * phi)
        pos[:, 0] = 0.014 * scale * s_half
        yaw_deg = 7.0 * scale
        arms = np.clip(0.35 * scale * np.sin(phi), -1.0, 1.0)
    elif activity == "idle_breathe":
        pos[:, 1] = 0.0025 * scale * np.sin(phi)

    if yaw_deg != 0.0:
        theta = math.radians(yaw_deg) * np.sin(0.5 * phi)
        c = np.cos(theta)
        s = np.sin(theta)
        rot[:, 0, 0] = c
        rot[:, 0, 2] = s
        rot[:, 2, 0] = -s
        rot[:, 2, 2] = c

    sample_indices = [
        min(n_sim - 1, int(round((warmup_s + f / fps_f) * sim_fps)))
        for f in range(frames)
    ]
    return pos, rot, arms, sample_indices


def _drive_from_poses_fast(
    positions: np.ndarray | list[tuple[float, float, float]],
    rotations: np.ndarray | list[tuple[tuple[float, float, float], ...]],
    fps: float,
) -> np.ndarray:
    """Vectorized NumPy/SciPy equivalent of natupy.drive.drive_from_poses(..., loop=False) (<5e-14 parity)."""
    try:
        P = np.asarray(positions, dtype=np.float64)
        R = np.asarray(rotations, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("positions and rotations must be numeric arrays with shapes (n, 3) and (n, 3, 3)") from exc
    if P.ndim != 2 or P.shape[1] != 3:
        raise ValueError("positions must have shape (n, 3) with three coordinates per frame")
    if R.ndim != 3 or R.shape[1:] != (3, 3):
        raise ValueError("rotations must have shape (n, 3, 3) with 3x3 matrices per frame")
    n = int(P.shape[0])
    if int(R.shape[0]) != n or n < 3:
        raise ValueError("need at least 3 frames and as many rotations as positions")
    if isinstance(fps, bool):
        raise ValueError("fps must be finite and positive")
    try:
        fps_f = float(fps)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("fps must be finite and positive") from exc
    if not math.isfinite(fps_f) or fps_f <= 0.0:
        raise ValueError("fps must be finite and positive")
    try:
        h = 1.0 / fps_f
        h2 = h * h
    except OverflowError as exc:
        raise ValueError("fps is outside the numeric range for computing acceleration") from exc
    if not (0.0 < h2 < math.inf):
        raise ValueError("fps is outside the numeric range for computing acceleration")
    inv_h2 = 6.0 / h2
    if not math.isfinite(inv_h2):
        raise ValueError("fps is outside the numeric range for computing acceleration")
    if not np.all(np.isfinite(P)):
        raise ValueError("positions must contain only finite coordinates")
    if not np.all(np.isfinite(R)):
        raise ValueError("rotations must contain only finite entries")
    # Vectorized right-handed orthonormal check (matching upstream tolerance 0.002).
    # Pre-check entry bound so R^T @ R cannot overflow float64 on huge adversarial matrices.
    if np.any(np.abs(R) > 1.002):
        raise ValueError("rotations must be finite right-handed orthonormal 3x3 matrices")
    gram = np.einsum("nki,nkj->nij", R, R)
    diag_err = np.abs(gram[:, (0, 1, 2), (0, 1, 2)] - 1.0)
    off_err = np.abs(gram[:, (0, 0, 1), (1, 2, 2)])
    c0, c1, c2 = R[:, :, 0], R[:, :, 1], R[:, :, 2]
    det = (
        (c0[:, 1] * c1[:, 2] - c0[:, 2] * c1[:, 1]) * c2[:, 0]
        + (c0[:, 2] * c1[:, 0] - c0[:, 0] * c1[:, 2]) * c2[:, 1]
        + (c0[:, 0] * c1[:, 1] - c0[:, 1] * c1[:, 0]) * c2[:, 2]
    )
    if np.any(diag_err > 0.002) or np.any(off_err > 0.002) or np.any(det <= 0.0):
        raise ValueError("rotations must be finite right-handed orthonormal 3x3 matrices")

    m = n - 2
    acc = np.empty((n, 3), dtype=np.float64)
    ab = np.ones((3, m), dtype=np.float64)
    ab[1, :] = 4.0
    # Non-loop endpoint spline boundary conditions (s[0] = s[1], s[-1] = s[-2]);
    # when n == 3 (m == 1), both increments hit ab[1, 0], yielding 6.0.
    ab[1, 0] += 1.0
    ab[1, -1] += 1.0
    ab[0, 0] = 0.0
    ab[2, -1] = 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        rhs = inv_h2 * (P[2:] - 2.0 * P[1:-1] + P[:-2])
    if not np.all(np.isfinite(rhs)):
        raise ValueError("non-finite acceleration; check position units and fps")
    s_mid = solve_banded((1, 1), ab, rhs, overwrite_ab=True, overwrite_b=True, check_finite=False)
    acc[1:-1] = s_mid
    acc[0] = s_mid[0]
    acc[-1] = s_mid[-1]

    # Relative rotations R[i]^T @ R[i+1]
    rel = np.einsum("nki,nkj->nij", R[:-1], R[1:])
    ax0 = rel[:, 2, 1] - rel[:, 1, 2]
    ax1 = rel[:, 0, 2] - rel[:, 2, 0]
    ax2 = rel[:, 1, 0] - rel[:, 0, 1]
    sine = 0.5 * np.sqrt(ax0 * ax0 + ax1 * ax1 + ax2 * ax2)
    cos_a = 0.5 * (rel[:, 0, 0] + rel[:, 1, 1] + rel[:, 2, 2] - 1.0)
    angle = np.arctan2(sine, cos_a)
    ambig = (math.pi - angle) <= 1e-12
    if np.any(ambig):
        idx = int(np.flatnonzero(ambig)[0])
        raise ValueError(
            f"ambiguous 180-degree rotation between frames {idx} and {idx + 1}. Add an intermediate pose."
        )
    small = angle < 1e-6
    denom = np.where(small, 1.0, 2.0 * sine)
    with np.errstate(over="ignore", invalid="ignore"):
        k = np.where(small, 0.5, angle / denom) / h
        turn = np.column_stack([k * ax0, k * ax1, k * ax2])

        omega = np.empty((n, 3), dtype=np.float64)
        omega[0] = turn[0]
        omega[1:-1] = 0.5 * (turn[:-1] + turn[1:])
        omega[-1] = turn[-1]

        alpha = np.empty((n, 3), dtype=np.float64)
        da = (turn[1:] - turn[:-1]) / h
        alpha[1:-1] = da
        alpha[0] = da[0]
        alpha[-1] = da[-1]

        world = -acc
        world[:, 1] -= GRAVITY
        body_f = np.einsum("nji,nj->ni", R, world)
        out = np.concatenate([body_f, omega, alpha], axis=1)
    if not np.all(np.isfinite(out)):
        raise ValueError("non-finite drive; check position units and fps")
    return out


@dataclass
class MotionSimulationResult:
    """Dual-side container passed between NatuPy ComfyUI nodes (NATUPY_MOTION type).

    Always simulates BOTH side='L' and side='R' independently; `.rest` and `.displacements`
    remain backward-compatible aliases pointing to the requested primary `side`.
    """

    volume_ml: float
    condition: str
    side: str
    softness: float
    damping: float
    fps: float
    sim_fps: int
    frames: int
    activity: str
    exact_fem_bucket: bool
    bucket_weights: list[tuple[float, float]]
    fem_standard_tuning: bool
    rest: dict[str, tuple[float, float, float]]
    thorax_x_mm: np.ndarray
    thorax_y_mm: np.ndarray
    displacements: list[dict[str, tuple[float, float, float]]]
    metrics: dict[str, Any] = field(default_factory=dict)
    rest_L: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    rest_R: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    displacements_L: list[dict[str, tuple[float, float, float]]] = field(default_factory=list)
    displacements_R: list[dict[str, tuple[float, float, float]]] = field(default_factory=list)
    thorax_z_mm: np.ndarray | None = None
    frequency_hz: float = 0.0
    amplitude_scale: float = 1.0

    def __post_init__(self) -> None:
        if not self.rest_L and self.side == "L":
            self.rest_L = self.rest
        if not self.rest_R and self.side == "R":
            self.rest_R = self.rest
        if not self.displacements_L and self.side == "L":
            self.displacements_L = self.displacements
        if not self.displacements_R and self.side == "R":
            self.displacements_R = self.displacements
        if self.thorax_z_mm is None:
            self.thorax_z_mm = np.zeros(self.frames, dtype=np.float64)

    def to_metrics_json(self) -> str:
        return json.dumps(self.metrics, indent=2, ensure_ascii=False)

    def summary_text(self) -> str:
        m = self.metrics
        bucket_note = "exact FEM bucket" if self.exact_fem_bucket else f"interpolated {self.bucket_weights}"
        tune_note = (
            "FEM-standard (1.0/1.0)"
            if self.fem_standard_tuning
            else f"visual-tuning (s={self.softness:.2f}, d={self.damping:.2f})"
        )
        lines = [
            f"NatuPy {self.volume_ml:g} mL | cond={self.condition} | activity={self.activity} | {self.frames}f @ {self.fps:g}fps (sim {self.sim_fps}Hz)",
            f"Model: {bucket_note} | {tune_note} | dual L+R",
            f"Thorax p2p: {m['thorax_y_p2p_mm']:.1f} mm ({m['effective_g_min']:.2f}G..{m['effective_g_max']:.2f}G)",
            f"N3 dY p2p: {m['n3_dy_p2p_mm']:.1f} mm (down {m['n3_dy_down_mm']:.1f} / up {m['n3_dy_up_mm']:.1f}, ratio {m['n3_down_up_ratio']:.2f}x) | dZ p2p: {m['n3_dz_p2p_mm']:.1f} mm",
            f"B3/U3 ratio: {m['b3_over_u3_ratio']:.2f}x (B3={m['b3_dy_p2p_mm']:.1f} mm, U3={m['u3_dy_p2p_mm']:.1f} mm) | lag: {m['phase_lag_ms']:+.1f} ms",
        ]
        if self.condition == "sports":
            lines.append("Note: NatuPy README notes 'sports' tends to under-predict sway during vigorous running.")
        return "\n".join(lines)


# Backward/clarity alias
DualSwayResult = MotionSimulationResult


def _compute_metrics(
    volume_ml: float,
    condition: str,
    softness: float,
    damping: float,
    fps: float,
    sim_fps: int,
    activity: str,
    exact_fem_bucket: bool,
    bucket_weights: list[tuple[float, float]],
    thorax_y_mm: np.ndarray,
    displacements: list[dict[str, tuple[float, float, float]]],
    drives_sampled: list[list[float]] | np.ndarray,
    *,
    disp_arr: np.ndarray | None = None,
    points: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    if disp_arr is not None and points is not None:
        i_n3 = points.index("N3")
        i_u3 = points.index("U3")
        i_b3 = points.index("B3")
        n3_dx = disp_arr[:, i_n3, 0] * 1000.0
        n3_dy = disp_arr[:, i_n3, 1] * 1000.0
        n3_dz = disp_arr[:, i_n3, 2] * 1000.0
        u3_dy = disp_arr[:, i_u3, 1] * 1000.0
        b3_dy = disp_arr[:, i_b3, 1] * 1000.0
        n_frames = int(disp_arr.shape[0])
    else:
        n3_dx = np.array([d["N3"][0] * 1000.0 for d in displacements], dtype=np.float64)
        n3_dy = np.array([d["N3"][1] * 1000.0 for d in displacements], dtype=np.float64)
        n3_dz = np.array([d["N3"][2] * 1000.0 for d in displacements], dtype=np.float64)
        u3_dy = np.array([d["U3"][1] * 1000.0 for d in displacements], dtype=np.float64)
        b3_dy = np.array([d["B3"][1] * 1000.0 for d in displacements], dtype=np.float64)
        n_frames = len(displacements)

    n3_p2p = float(np.ptp(n3_dy))
    n3_down = float(max(0.0, -np.min(n3_dy)))
    n3_up = float(max(0.0, np.max(n3_dy)))
    down_up_ratio = round(n3_down / max(n3_up, 1e-6), 3) if n3_p2p > 1e-4 else 1.0

    u3_p2p = float(np.ptp(u3_dy))
    b3_p2p = float(np.ptp(b3_dy))
    b3_u3_ratio = round(b3_p2p / max(u3_p2p, 1e-6), 3) if u3_p2p > 1e-4 else 1.0

    if isinstance(drives_sampled, np.ndarray):
        f3 = drives_sampled[:, :3]
        eff_g = np.sqrt(np.sum(f3 * f3, axis=1)) / GRAVITY
    else:
        eff_g = np.array(
            [math.sqrt(dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]) / GRAVITY for dr in drives_sampled],
            dtype=np.float64,
        )

    # Estimate phase lag of N3 downward displacement behind thorax downward displacement
    th_down = -(thorax_y_mm - np.mean(thorax_y_mm))
    b_down = -(n3_dy - np.mean(n3_dy))
    lag_ms = 0.0
    lag_r = 0.0
    if np.std(th_down) > 1e-4 and np.std(b_down) > 1e-4 and len(th_down) >= 6:
        max_lag = max(1, min(len(th_down) // 3, int(round(0.25 * fps))))
        corrs: dict[int, float] = {}
        best_r = -2.0
        best_l = 0
        for lag in range(-max_lag, max_lag + 1):
            if lag >= 0:
                a = th_down[: len(th_down) - lag]
                b = b_down[lag:]
            else:
                a = th_down[-lag:]
                b = b_down[: len(b_down) + lag]
            if len(a) < 4 or np.std(a) < 1e-6 or np.std(b) < 1e-6:
                continue
            r = float(np.corrcoef(a, b)[0, 1])
            corrs[lag] = r
            if r > best_r:
                best_r = r
                best_l = lag
        sub_l = float(best_l)
        if (best_l - 1) in corrs and (best_l + 1) in corrs:
            r_m, r_0, r_p = corrs[best_l - 1], corrs[best_l], corrs[best_l + 1]
            denom = r_m - 2.0 * r_0 + r_p
            if abs(denom) > 1e-9:
                delta = 0.5 * (r_m - r_p) / denom
                if abs(delta) <= 0.75:
                    sub_l += delta
        lag_ms = round(sub_l / float(fps) * 1000.0, 1)
        lag_r = round(best_r, 3)

    return {
        "volume_ml": round(float(volume_ml), 2),
        "condition": condition,
        "activity": activity,
        "fps": float(fps),
        "sim_fps": int(sim_fps),
        "frames": n_frames,
        "softness": round(float(softness), 3),
        "damping": round(float(damping), 3),
        "dual_side": True,
        "exact_fem_bucket": bool(exact_fem_bucket),
        "bucket_weights": [[round(b, 2), round(w, 4)] for b, w in bucket_weights],
        "fem_standard_tuning": bool(abs(softness - 1.0) < 1e-6 and abs(damping - 1.0) < 1e-6),
        "thorax_y_p2p_mm": round(float(np.ptp(thorax_y_mm)), 2),
        "effective_g_min": round(float(np.min(eff_g)), 3),
        "effective_g_max": round(float(np.max(eff_g)), 3),
        "n3_dx_p2p_mm": round(float(np.ptp(n3_dx)), 2),
        "n3_dy_p2p_mm": round(n3_p2p, 2),
        "n3_dy_down_mm": round(n3_down, 2),
        "n3_dy_up_mm": round(n3_up, 2),
        "n3_down_up_ratio": down_up_ratio,
        "n3_dz_p2p_mm": round(float(np.ptp(n3_dz)), 2),
        "u3_dy_p2p_mm": round(u3_p2p, 2),
        "b3_dy_p2p_mm": round(b3_p2p, 2),
        "b3_over_u3_ratio": b3_u3_ratio,
        "phase_lag_ms": lag_ms,
        "phase_lag_xcorr": lag_r,
        "disclaimer": (
            "NatuPy is fitted to adult FEM simulations (not human measurements); "
            "not for medical judgment or garment performance claims."
        ),
    }


def _lag_vec(u: np.ndarray, dt: float, tau: float) -> np.ndarray:
    """Exact vectorized first-order lag matching natupy.model._lag(y, u0, u1, dt, tau) with y[0] = u[0]."""
    q = dt / tau
    e = math.exp(-q)
    m = -math.expm1(-q) / q
    b = np.array([1.0 - m, m - e], dtype=np.float64)
    a = np.array([1.0, -e], dtype=np.float64)
    zi = (m * u[0:1]).copy()
    out, _ = lfilter(b, a, u, axis=0, zi=zi)
    return out


# Active feature indices in the 49-element _History vector when rotation (and optionally arm) are zero.
_HIST_NO_ROT_ARM_COLS: tuple[int, ...] = (0, 1, 2, 6, 7, 8, 42, 43, 44, 45)
_HIST_NO_ROT_ARM_IDX196: np.ndarray = np.array(
    [bank * 49 + col for bank in range(4) for col in _HIST_NO_ROT_ARM_COLS],
    dtype=np.intp,
)
_HIST_NO_ROT_WITH_ARM_COLS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 42, 43, 44, 45, 46, 47)
_HIST_NO_ROT_WITH_ARM_IDX196: np.ndarray = np.array(
    [bank * 49 + col for bank in range(4) for col in _HIST_NO_ROT_WITH_ARM_COLS],
    dtype=np.intp,
)
_YS_IDX_57: np.ndarray = np.arange(1, 57, 3, dtype=np.intp)

_NATUPY_ARRAY_CACHE_LOCK = threading.Lock()
_NATUPY_ARRAY_CACHE: dict[tuple[float, str, int, tuple[str, ...]], dict[str, Any]] = {}
_INTERP_ARRAY_CACHE: dict[tuple[float, str, tuple[str, ...]], dict[str, Any]] = {}
_FAST_SOLVE1 = getattr(getattr(np.linalg, "_umath_linalg", None), "solve1", None)
_CANONICAL_SWAY_CLS: Any = None
_CANONICAL_SWAY_STEP: Any = None
_CANONICAL_DRIVE_FROM_POSES: Any = None


def _build_natupy_arrays_from_coeff(
    c: dict[str, Any],
    points: tuple[str, ...],
    *,
    is_ref: bool,
    r4_weight: float = 1.0,
) -> dict[str, Any]:
    """Convert raw NatuPy coefficient dict into contiguous float64 NumPy matrices for fast stepping."""
    dyn_c = c["dynamics"]
    straps = dyn_c["straps"]
    r_pts = c["readout"]["points"]
    pt_weights = tuple(np.asarray(r_pts[k]["weights"], dtype=np.float64) for k in points)
    pt_limits = tuple(float(r_pts[k]["limit"]) for k in points)
    W_read_all = np.ascontiguousarray(np.vstack(pt_weights), dtype=np.float64)
    cap_read_all = np.asarray(pt_limits, dtype=np.float64)
    rest_L_arr = np.asarray([r_pts[k]["rest"] for k in points], dtype=np.float64)

    W_hist = np.ascontiguousarray(c["history"]["weights"], dtype=np.float64)
    W_hist_T = np.ascontiguousarray(W_hist.T)
    W_hist_no_rot_arm_T = np.ascontiguousarray(W_hist[:, _HIST_NO_ROT_ARM_IDX196].T)
    W_hist_no_rot_with_arm_T = np.ascontiguousarray(W_hist[:, _HIST_NO_ROT_WITH_ARM_IDX196].T)

    force = np.ascontiguousarray(dyn_c["force"], dtype=np.float64)
    spin = np.ascontiguousarray(dyn_c["spin"], dtype=np.float64)
    spin_sq = np.ascontiguousarray(dyn_c["spin_squared"], dtype=np.float64)

    arrs: dict[str, Any] = {
        "center": np.asarray(dyn_c["center"], dtype=np.float64),
        "force": force,
        "force_T": np.ascontiguousarray(force.T),
        "spin": spin,
        "spin_T": np.ascontiguousarray(spin.T),
        "spin_sq": spin_sq,
        "spin_sq_T": np.ascontiguousarray(spin_sq.T),
        "arm_v": np.asarray(dyn_c["arm"], dtype=np.float64),
        "corner": float(dyn_c["corner"]),
        "stiffness_raw": np.ascontiguousarray(dyn_c["stiffness"], dtype=np.float64),
        "damping_raw": np.ascontiguousarray(dyn_c["damping"], dtype=np.float64),
        "stop_r": float(dyn_c["stop"]["radius"]),
        "stop_k": float(dyn_c["stop"]["stiffness"]),
        "S_dir_raw": np.ascontiguousarray([s["direction"] for s in straps], dtype=np.float64),
        "S_slack": np.asarray([s["slack"] for s in straps], dtype=np.float64),
        "S_damp_raw": np.asarray([s["damping"] for s in straps], dtype=np.float64),
        "W_hist": W_hist,
        "W_hist_T": W_hist_T,
        "W_hist_no_rot_arm_T": W_hist_no_rot_arm_T,
        "W_hist_no_rot_with_arm_T": W_hist_no_rot_with_arm_T,
        "cap_mm": float(c["history"]["cap_mm"]),
        "bend_lim": float(c["readout"]["bend_limit"]),
        "pt_weights": pt_weights,
        "pt_limits": pt_limits,
        "W_read_all": W_read_all,
        "W_read_all_T": np.ascontiguousarray(W_read_all.T),
        "cap_read_all": cap_read_all,
        "rest_L_arr": rest_L_arr,
        "is_ref": bool(is_ref),
        "r4_weight": float(r4_weight),
    }
    if "readout400" in c and r4_weight > 0.0:
        r4 = c["readout400"]
        arrs["r4"] = {
            "taus": tuple(float(t) for t in r4["memory"]["tau"]),
            "level": float(r4["memory"]["level"]),
            "arm_weight": float(r4["memory"]["arm_weight"]),
            "W_mem_T": np.ascontiguousarray(np.asarray(r4["memory_weights"], dtype=np.float64).T),
            "W_st_T": np.ascontiguousarray(np.asarray(r4["state_weights"], dtype=np.float64).T),
            "vertical": np.asarray(r4["vertical"], dtype=np.float64),
            "vertical_level": float(r4["vertical_level"]),
            "soften": float(r4["vertical_soften"]),
        }
    else:
        arrs["r4"] = None
    return arrs


def _get_natupy_arrays_from_coeff(
    volume_ml: float,
    condition: str,
    c: dict[str, Any],
    points: tuple[str, ...],
) -> dict[str, Any]:
    """Thread-safe cache lookup/extraction of float64 NumPy matrices for a coefficient dict."""
    pts_key = tuple(points)
    key = (float(volume_ml), str(condition), id(c), pts_key)
    with _NATUPY_ARRAY_CACHE_LOCK:
        cached = _NATUPY_ARRAY_CACHE.get(key)
    if cached is not None:
        return cached

    arrs = _build_natupy_arrays_from_coeff(
        c,
        pts_key,
        is_ref=(float(volume_ml) == 743.54),
        r4_weight=1.0 if "readout400" in c else 0.0,
    )
    with _NATUPY_ARRAY_CACHE_LOCK:
        if len(_NATUPY_ARRAY_CACHE) >= 128:
            _NATUPY_ARRAY_CACHE.clear()
        _NATUPY_ARRAY_CACHE[key] = arrs
    return arrs


def _get_natupy_arrays(m: Any, points: tuple[str, ...]) -> dict[str, Any]:
    """Extract and cache float64 NumPy matrices for an unmodified natupy.SwayModel coefficient dict."""
    return _get_natupy_arrays_from_coeff(float(m.volume_ml), str(m.condition), m._c, tuple(points))


def _log_spd_interp(A0: np.ndarray, A1: np.ndarray, t: float, eps: float = 1e-12) -> np.ndarray:
    """Log-Euclidean SPD geodesic interpolation: exp((1 - t) * log(A0) + t * log(A1))."""
    S0 = 0.5 * (A0 + A0.T)
    S1 = 0.5 * (A1 + A1.T)
    e0, V0 = np.linalg.eigh(S0)
    e1, V1 = np.linalg.eigh(S1)
    log0 = (V0 * np.log(np.maximum(e0, eps))) @ V0.T
    log1 = (V1 * np.log(np.maximum(e1, eps))) @ V1.T
    logM = (1.0 - t) * log0 + t * log1
    em, Vm = np.linalg.eigh(0.5 * (logM + logM.T))
    M = (Vm * np.exp(em)) @ Vm.T
    return np.ascontiguousarray(0.5 * (M + M.T), dtype=np.float64)


def _cbrt_interp_t(volume_ml: float, lo_ml: float, hi_ml: float) -> float:
    """Characteristic-length interpolation parameter t in V^(1/3) space."""
    lo_cbrt = float(lo_ml) ** (1.0 / 3.0)
    hi_cbrt = float(hi_ml) ** (1.0 / 3.0)
    return max(0.0, min(1.0, (float(volume_ml) ** (1.0 / 3.0) - lo_cbrt) / max(hi_cbrt - lo_cbrt, 1e-12)))


def _get_interpolated_natupy_arrays(
    natupy_mod: Any,
    volume_ml: float,
    lo_ml: float,
    hi_ml: float,
    condition: str,
    points: tuple[str, ...],
) -> dict[str, Any]:
    """Build and cache V^(1/3) log-SPD interpolated NatuPy parameters between adjacent official buckets.

    Eliminates dual-frequency beating from output-blending two oscillators while preserving:
    - SPD stiffness K and damping C via log-Euclidean geodesic interpolation
    - Consistent dimensionless strap slack/corner scaling and log-magnitude strap stiffness
    - Zero-padded 21->31 readout weights on intervals touching 743.54 mL
    - Smoothly weighted 400_bra readout400 fade on intervals touching 400.0 mL
    """
    pts_key = tuple(points)
    v_f = float(volume_ml)
    cache_key = (round(v_f, 6), str(condition), pts_key)
    with _NATUPY_ARRAY_CACHE_LOCK:
        cached = _INTERP_ARRAY_CACHE.get(cache_key)
    if cached is not None:
        return cached

    c0 = natupy_mod.model._load(float(lo_ml), condition)
    c1 = natupy_mod.model._load(float(hi_ml), condition)
    a0 = _get_natupy_arrays_from_coeff(lo_ml, condition, c0, pts_key)
    a1 = _get_natupy_arrays_from_coeff(hi_ml, condition, c1, pts_key)

    # Characteristic-length interpolation parameter t in V^(1/3) space
    t = _cbrt_interp_t(v_f, lo_ml, hi_ml)
    omt = 1.0 - t

    K_interp = _log_spd_interp(a0["stiffness_raw"], a1["stiffness_raw"], t)
    D_interp = _log_spd_interp(a0["damping_raw"], a1["damping_raw"], t)

    # Straps: log-linear corner, consistent slack/corner ratio, log-magnitude direction, log-linear positive damping
    corner0, corner1 = a0["corner"], a1["corner"]
    corner = math.exp(omt * math.log(max(corner0, 1e-12)) + t * math.log(max(corner1, 1e-12)))
    S0_dir, S1_dir = a0["S_dir_raw"], a1["S_dir_raw"]
    n0 = np.linalg.norm(S0_dir, axis=1, keepdims=True)
    n1 = np.linalg.norm(S1_dir, axis=1, keepdims=True)
    u0 = S0_dir / np.maximum(n0, 1e-12)
    u1 = S1_dir / np.maximum(n1, 1e-12)
    u_mix = omt * u0 + t * u1
    un = np.linalg.norm(u_mix, axis=1, keepdims=True)
    u_mix = np.where(un > 1e-12, u_mix / np.maximum(un, 1e-12), u0)
    mag = np.where(
        (n0 > 1e-12) & (n1 > 1e-12),
        np.exp(omt * np.log(np.maximum(n0, 1e-12)) + t * np.log(np.maximum(n1, 1e-12))),
        omt * n0 + t * n1,
    )
    S_dir_raw = np.ascontiguousarray(u_mix * mag, dtype=np.float64)
    S_slack = np.ascontiguousarray(
        corner * (omt * (a0["S_slack"] / max(corner0, 1e-12)) + t * (a1["S_slack"] / max(corner1, 1e-12))),
        dtype=np.float64,
    )
    sd0, sd1 = a0["S_damp_raw"], a1["S_damp_raw"]
    S_damp_raw = np.ascontiguousarray(
        np.where(
            (sd0 > 1e-12) & (sd1 > 1e-12),
            np.exp(omt * np.log(np.maximum(sd0, 1e-12)) + t * np.log(np.maximum(sd1, 1e-12))),
            omt * sd0 + t * sd1,
        ),
        dtype=np.float64,
    )

    # Readout weights: pad 743.54's 21-column matrix with 10 trailing zeros to align with 31-column neighbors
    W0 = a0["W_read_all"]
    W1 = a1["W_read_all"]
    if W0.shape[1] == 21:
        W0 = np.pad(W0, ((0, 0), (0, 10)), mode="constant")
    if W1.shape[1] == 21:
        W1 = np.pad(W1, ((0, 0), (0, 10)), mode="constant")
    W_read_all = np.ascontiguousarray(omt * W0 + t * W1, dtype=np.float64)
    cap_read_all = np.ascontiguousarray(omt * a0["cap_read_all"] + t * a1["cap_read_all"], dtype=np.float64)
    rest_L_arr = np.ascontiguousarray(omt * a0["rest_L_arr"] + t * a1["rest_L_arr"], dtype=np.float64)

    W_hist = np.ascontiguousarray(omt * a0["W_hist"] + t * a1["W_hist"], dtype=np.float64)
    force = np.ascontiguousarray(omt * a0["force"] + t * a1["force"], dtype=np.float64)
    spin = np.ascontiguousarray(omt * a0["spin"] + t * a1["spin"], dtype=np.float64)
    spin_sq = np.ascontiguousarray(omt * a0["spin_sq"] + t * a1["spin_sq"], dtype=np.float64)

    # Smoothly fade 400_bra readout400 on intervals touching 400.0 mL
    r4 = None
    r4_weight = 0.0
    if a0["r4"] is not None:
        r4 = a0["r4"]
        r4_weight = omt
    elif a1["r4"] is not None:
        r4 = a1["r4"]
        r4_weight = t

    arrs: dict[str, Any] = {
        "center": omt * a0["center"] + t * a1["center"],
        "force": force,
        "force_T": np.ascontiguousarray(force.T),
        "spin": spin,
        "spin_T": np.ascontiguousarray(spin.T),
        "spin_sq": spin_sq,
        "spin_sq_T": np.ascontiguousarray(spin_sq.T),
        "arm_v": omt * a0["arm_v"] + t * a1["arm_v"],
        "corner": corner,
        "stiffness_raw": K_interp,
        "damping_raw": D_interp,
        "stop_r": omt * a0["stop_r"] + t * a1["stop_r"],
        "stop_k": omt * a0["stop_k"] + t * a1["stop_k"],
        "S_dir_raw": S_dir_raw,
        "S_slack": S_slack,
        "S_damp_raw": S_damp_raw,
        "W_hist": W_hist,
        "W_hist_T": np.ascontiguousarray(W_hist.T),
        "W_hist_no_rot_arm_T": np.ascontiguousarray(W_hist[:, _HIST_NO_ROT_ARM_IDX196].T),
        "W_hist_no_rot_with_arm_T": np.ascontiguousarray(W_hist[:, _HIST_NO_ROT_WITH_ARM_IDX196].T),
        "cap_mm": omt * a0["cap_mm"] + t * a1["cap_mm"],
        "bend_lim": omt * a0["bend_lim"] + t * a1["bend_lim"],
        "pt_weights": tuple(W_read_all[3 * i : 3 * i + 3] for i in range(len(pts_key))),
        "pt_limits": tuple(float(v) for v in cap_read_all.tolist()),
        "W_read_all": W_read_all,
        "W_read_all_T": np.ascontiguousarray(W_read_all.T),
        "cap_read_all": cap_read_all,
        "rest_L_arr": rest_L_arr,
        "is_ref": False,
        "r4": r4,
        "r4_weight": r4_weight,
    }
    with _NATUPY_ARRAY_CACHE_LOCK:
        if len(_INTERP_ARRAY_CACHE) >= 64:
            _INTERP_ARRAY_CACHE.clear()
        _INTERP_ARRAY_CACHE[cache_key] = arrs
    return arrs


def _is_canonical_natupy_sway_class(natupy_mod: Any) -> bool:
    """Return True only when natupy.SwayModel is the unmodified canonical natupy.model.SwayModel."""
    model_mod = getattr(natupy_mod, "model", None)
    if model_mod is None:
        return False
    orig_cls = getattr(model_mod, "SwayModel", None)
    sway_cls = getattr(natupy_mod, "SwayModel", None)
    if orig_cls is None or sway_cls is None:
        return False
    _capture_canonical_sway(natupy_mod)
    if _CANONICAL_SWAY_CLS is None or _CANONICAL_SWAY_STEP is None:
        return False
    if sway_cls is not _CANONICAL_SWAY_CLS or orig_cls is not _CANONICAL_SWAY_CLS:
        return False
    if getattr(_CANONICAL_SWAY_CLS, "step", None) is not _CANONICAL_SWAY_STEP:
        return False
    if (
        getattr(model_mod, "_MAX_STEP", None) != 0.002
        or getattr(model_mod, "_DOF", None) != 5
        or getattr(model_mod, "_REFERENCE_ML", None) != 743.54
    ):
        return False
    return True


def _is_canonical_drive_from_poses(natupy_mod: Any) -> bool:
    """Return True only when natupy.drive_from_poses is unmodified."""
    _capture_canonical_sway(natupy_mod)
    if _CANONICAL_DRIVE_FROM_POSES is None:
        return False
    drive_mod = getattr(natupy_mod, "drive", None)
    return (
        getattr(natupy_mod, "drive_from_poses", None) is _CANONICAL_DRIVE_FROM_POSES
        and getattr(drive_mod, "drive_from_poses", None) is _CANONICAL_DRIVE_FROM_POSES
    )


def _can_use_fast_natupy_step(natupy_mod: Any, m: Any) -> bool:
    """Return True only when m is an unmodified canonical natupy.model.SwayModel matching the verified v0.2.0 (631e85f1375da1ba3989e86978b3cffb07093d74) schema."""
    if not _is_canonical_natupy_sway_class(natupy_mod):
        return False
    if type(m) is not _CANONICAL_SWAY_CLS:
        return False
    if getattr(type(m), "step", None) is not _CANONICAL_SWAY_STEP:
        return False
    if "step" in getattr(m, "__dict__", {}):
        return False
    c = getattr(m, "_c", None)
    if not isinstance(c, dict):
        return False
    return all(k in c for k in ("dynamics", "readout", "history"))


def _sat_arr(val: np.ndarray) -> np.ndarray:
    return val / np.sqrt(1.0 + val * val)


def _step_arrays_batch(
    arrs: dict[str, Any],
    volume_ml: float,
    softness: float,
    damping: float,
    sides: tuple[str, ...],
    dt: float,
    drives_arr: np.ndarray,
    arms_arr: np.ndarray,
    sample_indices: list[int] | np.ndarray,
    *,
    max_substeps: int = 1000,
) -> np.ndarray:
    """Batched (B, 5) NumPy/SciPy exact stepper for one or both sides ('L', 'R').

    Returns float64 array of shape (B, len(sample_indices), n_points, 3) in metres.
    Preserves <1e-14 parity with upstream natupy.SwayModel.step on exact official buckets,
    and clamps substep h <= 0.001s for stiff low-volume underdamped cases (volume <= 200 mL, damping < 0.5).
    """
    try:
        drives_f = np.asarray(drives_arr, dtype=np.float64)
        arms_f = np.asarray(arms_arr, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("step() needs numeric drives_arr and arms_arr") from exc
    if drives_f.ndim != 2 or drives_f.shape[1] != 9:
        raise ValueError("step() needs dt > 0 and nine finite drive values")
    n_steps = int(drives_f.shape[0])
    B = len(sides)
    n_pts = int(arrs["rest_L_arr"].shape[0])
    if arms_f.ndim != 1 or int(arms_f.shape[0]) != n_steps:
        raise ValueError(f"arms_arr length ({arms_f.shape}) must match drives_arr length ({n_steps})")
    if isinstance(max_substeps, bool) or not isinstance(max_substeps, (int, np.integer)) or int(max_substeps) < 1:
        raise ValueError("max_substeps must be a positive integer")
    max_substeps_i = int(max_substeps)
    if isinstance(dt, bool):
        raise ValueError("step() needs dt > 0 and nine finite drive values")
    try:
        dt_f = float(dt)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("step() needs dt > 0 and nine finite drive values") from exc
    if not (dt_f > 0.0) or not math.isfinite(dt_f):
        raise ValueError("step() needs dt > 0 and nine finite drive values")
    softness_f = float(softness)
    damping_f = float(damping)
    # Clamp substep h <= 0.001s when volume <= 200 mL and damping < 0.5 to prevent stiff strap divergence
    max_step = 0.001 if (float(volume_ml) <= 200.0 and damping_f < 0.5) else 0.002
    if dt_f / max_step - 1e-9 > max_substeps_i:
        raise ValueError(
            f"dt exceeds max_substeps={max_substeps_i}. Check seconds, "
            "reset at a cut, or increase max_substeps for an intentional long interval."
        )
    s_raw = np.asarray(sample_indices)
    if s_raw.ndim != 1:
        raise ValueError(f"sample_indices must be 1D (got shape {s_raw.shape})")
    m_cnt = int(s_raw.shape[0])
    if m_cnt > 0:
        if not np.issubdtype(s_raw.dtype, np.integer):
            raise ValueError(f"sample_indices must contain integer indices (got dtype {s_raw.dtype})")
        s_idx = s_raw.astype(np.intp, copy=False)
        if n_steps == 0 or int(np.min(s_idx)) < 0 or int(np.max(s_idx)) >= n_steps:
            raise ValueError(f"sample_indices out of bounds for {n_steps} steps")
    else:
        s_idx = np.empty(0, dtype=np.intp)
    if n_steps == 0 or m_cnt == 0 or B == 0:
        return np.zeros((B, m_cnt, n_pts, 3), dtype=np.float64)
    if not (np.all(np.isfinite(drives_f)) and np.all(np.isfinite(arms_f))):
        raise ValueError("step() needs dt > 0 and nine finite drive values")
    if np.any(np.abs(arms_f) > 1.00001):
        raise ValueError("arm must be within -1 to 1")
    with np.errstate(over="ignore"):
        drive_sq_norm = np.einsum("ni,ni->n", drives_f, drives_f)
    if not np.all(np.isfinite(drive_sq_norm)):
        raise ValueError("numerical failure: drive magnitude overflow; check drive units (m, s, rad)")
    dt = dt_f
    drives_arr = drives_f
    arms_arr = arms_f

    D_b = np.empty((n_steps, B, 9), dtype=np.float64)
    P_b = np.empty((n_steps, B), dtype=np.float64)
    signs = np.empty(B, dtype=np.float64)
    for bi, side_name in enumerate(sides):
        if side_name == "R":
            signs[bi] = -1.0
            d_r = drives_arr.copy()
            d_r[:, [0, 4, 5, 7, 8]] *= -1.0
            D_b[:, bi, :] = d_r
            P_b[:, bi] = -arms_arr
        else:
            signs[bi] = 1.0
            D_b[:, bi, :] = drives_arr
            P_b[:, bi] = arms_arr

    inv_sqrt_s = 1.0 / math.sqrt(softness_f)
    center = arrs["center"]
    force = arrs["force"]
    force_T = arrs["force_T"]
    spin_T = arrs["spin_T"]
    spin_sq_T = arrs["spin_sq_T"]
    arm_v = arrs["arm_v"]
    corner = arrs["corner"]
    corner2 = corner * corner
    stiff_T = np.ascontiguousarray((arrs["stiffness_raw"] / softness_f).T)
    damp_mat = arrs["damping_raw"] * damping_f
    stop_r = arrs["stop_r"]
    stop_r2 = stop_r * stop_r
    stop_k = arrs["stop_k"]

    S_dir = np.ascontiguousarray(arrs["S_dir_raw"] * inv_sqrt_s)
    S_dir_T = np.ascontiguousarray(S_dir.T)
    n_straps = int(S_dir.shape[0])
    S_slack = arrs["S_slack"]
    S_damp = arrs["S_damp_raw"] * damping_f
    S_preload = 0.5 * (-S_slack + np.sqrt(S_slack * S_slack + corner2))

    n_sub = max(1, math.ceil(dt / max_step - 1e-9))
    h = dt / n_sub
    h_stop_k = h * stop_k

    # Algebraic folding outside the inner substep loop (exact <1e-16 parity)
    S_preload_force = S_preload @ S_dir
    S_outer_half = np.ascontiguousarray(
        0.5 * (S_dir[:, :, None] * S_dir[:, None, :]).reshape(n_straps, 25) * (h * S_damp)[:, None]
    )
    eye5_hd_base = np.ascontiguousarray((np.eye(5, dtype=np.float64) + h * damp_mat).reshape(25) + S_outer_half.sum(axis=0))
    h_K = np.ascontiguousarray(h * stiff_T)
    h_S_half = np.ascontiguousarray(0.5 * h * S_dir)
    Z_proj = np.ascontiguousarray(np.hstack([h_K, S_dir_T]))

    has_rot = bool(np.any(drives_arr[:, 3:] != 0.0))
    has_arm = bool(np.any(arms_arr != 0.0))

    Z_all = np.zeros((n_steps, B, 5), dtype=np.float64)
    V_all = np.zeros((n_steps, B, 5), dtype=np.float64)

    with np.errstate(over="ignore", invalid="ignore"):
        if n_steps > 1:
            qs = ((np.arange(n_sub, dtype=np.float64) + 0.5) / n_sub)[None, :, None, None]
            D0 = D_b[:-1, None, :, :]
            D_sub = (D0 + (D_b[1:, None, :, :] - D0) * qs).reshape(-1, B, 9)
            P0 = P_b[:-1, None, :]
            P_sub = (P0 + (P_b[1:, None, :] - P0) * qs[..., 0]).reshape(-1, B)

            z = np.zeros((B, 5), dtype=np.float64)
            v = np.zeros((B, 5), dtype=np.float64)
            zf = z.ravel()
            solve5 = _FAST_SOLVE1 if _FAST_SOLVE1 is not None else np.linalg.solve

            z_out = np.empty((B, 5 + n_straps), dtype=np.float64)
            hkz = z_out[:, :5]
            stretch = z_out[:, 5:]
            hyp = np.empty((B, n_straps), dtype=np.float64)
            tens2 = np.empty((B, n_straps), dtype=np.float64)
            ratio = np.empty((B, n_straps), dtype=np.float64)
            M_flat = np.empty((B, 25), dtype=np.float64)
            M = M_flat.reshape(B, 5, 5)
            rhs = np.empty((B, 5), dtype=np.float64)
            tmp5 = np.empty((B, 5), dtype=np.float64)

            matmul = np.matmul
            sqrt_fn = np.sqrt
            add_fn = np.add
            sub_fn = np.subtract
            mul_fn = np.multiply
            div_fn = np.divide
            dot_fn = np.dot

            if not has_rot:
                U_sub = D_sub[..., :3].copy()
                U_sub[..., 1] += GRAVITY
                F_ext = U_sub @ force_T + S_preload_force
                if has_arm:
                    F_ext += P_sub[..., None] * arm_v
                h_F_steps = np.ascontiguousarray(h * F_ext).reshape(n_steps - 1, n_sub, B, 5)
                if not np.all(np.isfinite(h_F_steps)):
                    raise ValueError("numerical failure: non-finite driving forces")

                use_solve1_out = _FAST_SOLVE1 is not None
                for t_i in range(1, n_steps):
                    for hf in h_F_steps[t_i - 1]:
                        matmul(z, Z_proj, out=z_out)
                        sub_fn(stretch, S_slack, out=stretch)
                        mul_fn(stretch, stretch, out=hyp)
                        add_fn(hyp, corner2, out=hyp)
                        sqrt_fn(hyp, out=hyp)
                        add_fn(stretch, hyp, out=tens2)
                        div_fn(stretch, hyp, out=ratio)
                        matmul(ratio, S_outer_half, out=M_flat)
                        add_fn(M_flat, eye5_hd_base, out=M_flat)
                        add_fn(v, hf, out=rhs)
                        sub_fn(rhs, hkz, out=rhs)
                        matmul(tens2, h_S_half, out=tmp5)
                        sub_fn(rhs, tmp5, out=rhs)
                        if dot_fn(zf, zf) > stop_r2:
                            sz2 = np.einsum("bi,bi->b", z, z)
                            over = sz2 > stop_r2
                            if over.any():
                                sz = np.sqrt(sz2[over])
                                rhs[over] -= (h_stop_k * (sz - stop_r) / sz)[:, None] * z[over]
                        try:
                            if use_solve1_out:
                                solve5(M, rhs, out=v)
                            else:
                                v = solve5(M, rhs[..., None])[..., 0]
                        except np.linalg.LinAlgError as exc:
                            raise ValueError("numerical failure: singular dynamics matrix") from exc
                        mul_fn(v, h, out=tmp5)
                        add_fn(z, tmp5, out=z)
                    Z_all[t_i] = z
                    V_all[t_i] = v
            else:
                # Vectorize all state-independent rotational forces outside the substep loop
                f_sub = D_sub[..., :3]
                w_sub = D_sub[..., 3:6]
                a_sub = D_sub[..., 6:9]
                c0, c1, c2 = float(center[0]), float(center[1]), float(center[2])
                wx, wy, wz = w_sub[..., 0], w_sub[..., 1], w_sub[..., 2]
                ax, ay, az = a_sub[..., 0], a_sub[..., 1], a_sub[..., 2]
                wxc0 = wy * c2 - wz * c1
                wxc1 = wz * c0 - wx * c2
                wxc2 = wx * c1 - wy * c0
                U0 = np.stack(
                    [
                        f_sub[..., 0] - (ay * c2 - az * c1) - (wy * wxc2 - wz * wxc1),
                        f_sub[..., 1] - (az * c0 - ax * c2) - (wz * wxc0 - wx * wxc2) + GRAVITY,
                        f_sub[..., 2] - (ax * c1 - ay * c0) - (wx * wxc1 - wy * wxc0),
                    ],
                    axis=-1,
                )
                ww = np.stack([wx * wx, wy * wy, wz * wz, wx * wy, wy * wz, wx * wz], axis=-1)
                F_ext = ww @ spin_sq_T + U0 @ force_T + a_sub @ spin_T + S_preload_force
                if has_arm:
                    F_ext += P_sub[..., None] * arm_v
                h_F_steps = np.ascontiguousarray(h * F_ext).reshape(n_steps - 1, n_sub, B, 5)
                if not np.all(np.isfinite(h_F_steps)):
                    raise ValueError("numerical failure: non-finite rotational driving forces")

                m_total = int(D_sub.shape[0])
                if m_total * B <= 100000:
                    # Precompute exact 5x5 rotational stiffness/Coriolis operators outside the loop
                    w2 = wx * wx + wy * wy + wz * wz
                    Az_T = np.empty((m_total, B, 3, 3), dtype=np.float64)
                    Az_T[..., 0, 0] = w2 - wx * wx
                    Az_T[..., 1, 0] = az - wx * wy
                    Az_T[..., 2, 0] = -ay - wx * wz
                    Az_T[..., 0, 1] = -az - wy * wx
                    Az_T[..., 1, 1] = w2 - wy * wy
                    Az_T[..., 2, 1] = ax - wy * wz
                    Az_T[..., 0, 2] = ay - wz * wx
                    Az_T[..., 1, 2] = -ax - wz * wy
                    Az_T[..., 2, 2] = w2 - wz * wz

                    Av_T = np.zeros((m_total, B, 3, 3), dtype=np.float64)
                    Av_T[..., 1, 0] = 2.0 * wz
                    Av_T[..., 2, 0] = -2.0 * wy
                    Av_T[..., 0, 1] = -2.0 * wz
                    Av_T[..., 2, 1] = 2.0 * wx
                    Av_T[..., 0, 2] = 2.0 * wy
                    Av_T[..., 1, 2] = -2.0 * wx

                    h_Kz_steps = h * (stiff_T - (force @ Az_T) @ force_T)
                    h_Cv_steps = h * ((force @ Av_T) @ force_T)
                    # Unified (B, 10) state [z, v] collapses -h*Kz*z + h*Cv*v into ONE in-place matmul!
                    h_Kzv_steps = np.ascontiguousarray(
                        np.concatenate([-h_Kz_steps, h_Cv_steps], axis=-2)
                    ).reshape(n_steps - 1, n_sub, B, 10, 5)
                    if not np.all(np.isfinite(h_Kzv_steps)):
                        raise ValueError("numerical failure: non-finite rotational dynamics operator")
                    zv = np.zeros((B, 10), dtype=np.float64)
                    z_r = zv[:, :5]
                    v_r = zv[:, 5:]
                    zv_3d = zv[:, None, :]
                    z_r_row = z_r[:, None, :]
                    z_r_col = z_r[:, :, None]
                    sz2_3d = np.empty((B, 1, 1), dtype=np.float64)
                    sz2_v = sz2_3d[:, 0, 0]
                    tmp_3d = tmp5[:, None, :]
                    stretch_rot = np.empty((B, n_straps), dtype=np.float64)
                    use_solve1_out = _FAST_SOLVE1 is not None
                    for t_i in range(1, n_steps):
                        hf_chunk = h_F_steps[t_i - 1]
                        hkzv_chunk = h_Kzv_steps[t_i - 1]
                        for s_i in range(n_sub):
                            add_fn(v_r, hf_chunk[s_i], out=rhs)
                            matmul(zv_3d, hkzv_chunk[s_i], out=tmp_3d)
                            add_fn(rhs, tmp5, out=rhs)
                            matmul(z_r, S_dir_T, out=stretch_rot)
                            sub_fn(stretch_rot, S_slack, out=stretch_rot)
                            mul_fn(stretch_rot, stretch_rot, out=hyp)
                            add_fn(hyp, corner2, out=hyp)
                            sqrt_fn(hyp, out=hyp)
                            add_fn(stretch_rot, hyp, out=tens2)
                            div_fn(stretch_rot, hyp, out=ratio)
                            matmul(ratio, S_outer_half, out=M_flat)
                            add_fn(M_flat, eye5_hd_base, out=M_flat)
                            matmul(tens2, h_S_half, out=tmp5)
                            sub_fn(rhs, tmp5, out=rhs)
                            matmul(z_r_row, z_r_col, out=sz2_3d)
                            if sz2_v[0] > stop_r2 or (B > 1 and (sz2_v[1] > stop_r2 or (B > 2 and bool(np.any(sz2_v > stop_r2))))):
                                over = sz2_v > stop_r2
                                sz = np.sqrt(sz2_v[over])
                                rhs[over] -= (h_stop_k * (sz - stop_r) / sz)[:, None] * z_r[over]
                            try:
                                if use_solve1_out:
                                    solve5(M, rhs, out=v_r)
                                else:
                                    v_r[:] = solve5(M, rhs[..., None])[..., 0]
                            except np.linalg.LinAlgError as exc:
                                raise ValueError("numerical failure: singular dynamics matrix") from exc
                            mul_fn(v_r, h, out=tmp5)
                            add_fn(z_r, tmp5, out=z_r)
                        Z_all[t_i] = z_r
                        V_all[t_i] = v_r
                else:
                    # Memory-bounded fallback for very long rotational clips using scalar 3-vec cross products
                    h_force_T = np.ascontiguousarray(h * force_T)
                    use_solve1_out = _FAST_SOLVE1 is not None
                    idx_sub = 0
                    for t_i in range(1, n_steps):
                        for hf in h_F_steps[t_i - 1]:
                            matmul(z, Z_proj, out=z_out)
                            dz = z @ force
                            dv = v @ force
                            wxi, wyi, wzi = wx[idx_sub], wy[idx_sub], wz[idx_sub]
                            axi, ayi, azi = ax[idx_sub], ay[idx_sub], az[idx_sub]
                            idx_sub += 1
                            dz0, dz1, dz2 = dz[:, 0], dz[:, 1], dz[:, 2]
                            dv0, dv1, dv2 = dv[:, 0], dv[:, 1], dv[:, 2]
                            wxd0 = wyi * dz2 - wzi * dz1
                            wxd1 = wzi * dz0 - wxi * dz2
                            wxd2 = wxi * dz1 - wyi * dz0
                            du = np.column_stack(
                                [
                                    -(ayi * dz2 - azi * dz1) - (wyi * wxd2 - wzi * wxd1) - 2.0 * (wyi * dv2 - wzi * dv1),
                                    -(azi * dz0 - axi * dz2) - (wzi * wxd0 - wxi * wxd2) - 2.0 * (wzi * dv0 - wxi * dv2),
                                    -(axi * dz1 - ayi * dz0) - (wxi * wxd1 - wyi * wxd0) - 2.0 * (wxi * dv1 - wyi * dv0),
                                ]
                            )
                            sub_fn(stretch, S_slack, out=stretch)
                            mul_fn(stretch, stretch, out=hyp)
                            add_fn(hyp, corner2, out=hyp)
                            sqrt_fn(hyp, out=hyp)
                            add_fn(stretch, hyp, out=tens2)
                            div_fn(stretch, hyp, out=ratio)
                            matmul(ratio, S_outer_half, out=M_flat)
                            add_fn(M_flat, eye5_hd_base, out=M_flat)
                            add_fn(v, hf, out=rhs)
                            add_fn(rhs, du @ h_force_T, out=rhs)
                            sub_fn(rhs, hkz, out=rhs)
                            matmul(tens2, h_S_half, out=tmp5)
                            sub_fn(rhs, tmp5, out=rhs)
                            if dot_fn(zf, zf) > stop_r2:
                                sz2 = np.einsum("bi,bi->b", z, z)
                                over = sz2 > stop_r2
                                if over.any():
                                    sz = np.sqrt(sz2[over])
                                    rhs[over] -= (h_stop_k * (sz - stop_r) / sz)[:, None] * z[over]
                            try:
                                if use_solve1_out:
                                    solve5(M, rhs, out=v)
                                else:
                                    v = solve5(M, rhs[..., None])[..., 0]
                            except np.linalg.LinAlgError as exc:
                                raise ValueError("numerical failure: singular dynamics matrix") from exc
                            mul_fn(v, h, out=tmp5)
                            add_fn(z, tmp5, out=z)
                        Z_all[t_i] = z
                        V_all[t_i] = v

            if not (np.all(np.isfinite(Z_all)) and np.all(np.isfinite(V_all))):
                raise ValueError("numerical failure: non-finite dynamics state")

        is_ref = bool(arrs["is_ref"])
        Force_all: np.ndarray | None = None
        if not is_ref:
            if not has_rot:
                f_rest = D_b[..., :3].copy()
                f_rest[..., 1] += GRAVITY
            else:
                w_all = D_b[..., 3:6]
                a_all = D_b[..., 6:9]
                c0, c1, c2 = float(center[0]), float(center[1]), float(center[2])
                wx, wy, wz = w_all[..., 0], w_all[..., 1], w_all[..., 2]
                ax, ay, az = a_all[..., 0], a_all[..., 1], a_all[..., 2]
                wxc0 = wy * c2 - wz * c1
                wxc1 = wz * c0 - wx * c2
                wxc2 = wx * c1 - wy * c0
                f_rest = np.stack(
                    [
                        D_b[..., 0] - (ay * c2 - az * c1) - (wy * wxc2 - wz * wxc1),
                        D_b[..., 1] - (az * c0 - ax * c2) - (wz * wxc0 - wx * wxc2) + GRAVITY,
                        D_b[..., 2] - (ax * c1 - ay * c0) - (wx * wxc1 - wy * wxc0),
                    ],
                    axis=-1,
                )
            if not np.all(np.isfinite(f_rest)):
                raise ValueError("numerical failure: non-finite rest force")
            q_f = dt / 0.015
            e_f = math.exp(-q_f)
            m_f = -math.expm1(-q_f) / q_f
            b_f = np.array([1.0 - m_f, m_f - e_f], dtype=np.float64)
            a_f = np.array([1.0, -e_f], dtype=np.float64)
            f_flat = f_rest.reshape(n_steps, B * 3)
            zi_f = (-(1.0 - m_f) * f_flat[0:1]).copy()
            Force_flat, _ = lfilter(b_f, a_f, f_flat, axis=0, zi=zi_f)
            Force_flat[0] = 0.0
            Force_all = Force_flat.reshape(n_steps, B, 3)
            if not np.all(np.isfinite(Force_all)):
                raise ValueError("numerical failure: non-finite filtered rest force")

        # _History lag filtering: slice only active columns when rotation (and optionally arm) are absent
        a_h = _sat_arr(D_b[..., 0] / 5.0)
        b_h = _sat_arr((D_b[..., 1] + GRAVITY) / 5.0)
        c_h = _sat_arr(D_b[..., 2] / 5.0)
        if not has_rot and not has_arm:
            F_hist = np.stack(
                [
                    a_h,
                    b_h,
                    c_h,
                    b_h * np.abs(b_h),
                    a_h * a_h,
                    c_h * c_h,
                    b_h * b_h,
                    b_h * c_h,
                    a_h * c_h,
                    a_h * b_h,
                ],
                axis=-1,
            )  # (n_steps, B, 10)
            W_hist_T_use = arrs["W_hist_no_rot_arm_T"]
        elif not has_rot:
            p_h = P_b
            F_hist = np.stack(
                [
                    a_h,
                    b_h,
                    c_h,
                    p_h,
                    p_h * np.abs(p_h),
                    p_h * p_h,
                    b_h * np.abs(b_h),
                    a_h * a_h,
                    c_h * c_h,
                    b_h * p_h,
                    b_h * b_h,
                    b_h * c_h,
                    a_h * c_h,
                    a_h * b_h,
                    p_h * a_h,
                    p_h * c_h,
                ],
                axis=-1,
            )  # (n_steps, B, 16)
            W_hist_T_use = arrs["W_hist_no_rot_with_arm_T"]
        else:
            p_h = P_b
            u_h = _sat_arr(D_b[..., 3] / 2.5)
            v_h = _sat_arr(D_b[..., 4] / 2.5)
            w_h = _sat_arr(D_b[..., 5] / 2.5)
            x_h = _sat_arr(D_b[..., 6] / 25.0)
            y_h = _sat_arr(D_b[..., 7] / 25.0)
            z_h = _sat_arr(D_b[..., 8] / 25.0)
            F_hist = np.stack(
                [
                    a_h, b_h, c_h, p_h, p_h * np.abs(p_h), p_h * p_h, b_h * np.abs(b_h), a_h * a_h, c_h * c_h, b_h * p_h,
                    u_h, v_h, w_h, x_h, y_h, z_h,
                    v_h * v_h, v_h * w_h, u_h * v_h, u_h * u_h, w_h * w_h, y_h * y_h, y_h * v_h, v_h * p_h, y_h * p_h, u_h * p_h, w_h * p_h,
                    v_h * a_h, v_h * b_h, v_h * c_h, y_h * a_h, y_h * b_h, y_h * c_h, np.abs(v_h) * v_h, np.abs(y_h) * y_h, y_h * z_h, v_h * z_h, y_h * w_h, x_h * v_h,
                    v_h * v_h * v_h, v_h * v_h * y_h, y_h * y_h * v_h, b_h * b_h, b_h * c_h, a_h * c_h, a_h * b_h, p_h * a_h, p_h * c_h, p_h * y_h * y_h,
                ],
                axis=-1,
            )  # (n_steps, B, 49)
            W_hist_T_use = arrs["W_hist_T"]

        n_hfeat = int(F_hist.shape[2])
        F_hflat = F_hist.reshape(n_steps, B * n_hfeat)
        s0 = _lag_vec(F_hflat, dt, 0.018)[s_idx].reshape(m_cnt, B, n_hfeat)
        s1 = _lag_vec(F_hflat, dt, 0.075)[s_idx].reshape(m_cnt, B, n_hfeat)
        s2 = _lag_vec(F_hflat, dt, 0.24)[s_idx].reshape(m_cnt, B, n_hfeat)
        t0 = _lag_vec(F_hflat, dt, 0.030)
        t1 = _lag_vec(t0, dt, 0.030)
        t2 = _lag_vec(t1, dt, 0.030)[s_idx].reshape(m_cnt, B, n_hfeat)

        # Shape (B, m_cnt, 4 * n_hfeat)
        H_samp = np.concatenate([s0, s1, s2, t2], axis=2).transpose(1, 0, 2)
        cap_mm = arrs["cap_mm"]
        hist_add = 0.001 * np.clip(H_samp @ W_hist_T_use, -cap_mm, cap_mm)  # (B, m_cnt, 57)

        # Vectorized single-GEMM readout across all 19 points
        # Validate squared readout denominators across ALL steps so skipped frames cannot hide overflow
        bend_lim = arrs["bend_lim"]
        if not np.all(np.isfinite((Z_all / bend_lim) ** 2)):
            raise ValueError("numerical failure: non-finite readout state")
        Z_s = Z_all[s_idx].transpose(1, 0, 2)  # (B, m_cnt, 5)
        P_s = P_b[s_idx].T  # (B, m_cnt)
        bent_sq = (Z_s / bend_lim) ** 2
        bent = Z_s / np.sqrt(1.0 + bent_sq)
        quad_cols = [bent[..., i] * bent[..., j] for i in range(5) for j in range(i, 5)]
        if is_ref:
            F_read = np.concatenate([Z_s, P_s[..., None], np.stack(quad_cols, axis=-1)], axis=-1)
        else:
            assert Force_all is not None
            if not (np.all(np.isfinite((V_all / 0.9) ** 2)) and np.all(np.isfinite((Force_all / 23.0) ** 2))):
                raise ValueError("numerical failure: non-finite readout velocity/force")
            V_s = V_all[s_idx].transpose(1, 0, 2)
            Force_s = Force_all[s_idx].transpose(1, 0, 2)
            v_sq = (V_s / 0.9) ** 2
            f_sq = (Force_s / 23.0) ** 2
            F_read = np.concatenate(
                [
                    Z_s,
                    P_s[..., None],
                    np.stack(quad_cols, axis=-1),
                    (P_s * np.abs(P_s))[..., None],
                    (P_s * P_s)[..., None],
                    V_s / np.sqrt(1.0 + v_sq),
                    Force_s / np.sqrt(1.0 + f_sq),
                ],
                axis=-1,
            )

        out = F_read @ arrs["W_read_all_T"]  # (B, m_cnt, 3 * n_pts)
        out_3d = out.reshape(B, m_cnt, n_pts, 3)
        sz2_out = np.sum(out_3d * out_3d, axis=-1)  # (B, m_cnt, n_pts)
        if not np.all(np.isfinite(sz2_out)):
            raise ValueError("numerical failure: non-finite readout displacement")
        sz = np.sqrt(sz2_out)
        cap_all = arrs["cap_read_all"]  # (n_pts,)
        over = sz > cap_all[None, None, :]
        if np.any(over):
            cap_b = np.broadcast_to(cap_all[None, None, :], sz.shape)[over]
            sz_o = sz[over]
            scale_o = (cap_b + 0.5 * cap_b * (1.0 - np.exp(-(sz_o - cap_b) / (0.5 * cap_b)))) / sz_o
            out_3d[over] *= scale_o[:, None]
        out = out_3d.reshape(B, m_cnt, 3 * n_pts)

        r4 = arrs["r4"]
        r4_w = float(arrs.get("r4_weight", 1.0))
        if r4 is not None and r4_w > 0.0:
            X4 = np.stack(
                [
                    P_b,
                    D_b[..., 0],
                    D_b[..., 1] + GRAVITY,
                    D_b[..., 2],
                    D_b[..., 6] * 0.1,
                    D_b[..., 7] * 0.1,
                    D_b[..., 8] * 0.1,
                ],
                axis=-1,
            )  # (n_steps, B, 7)
            E_raw = np.sum(X4[..., 1:] ** 2, axis=-1) + r4["arm_weight"] * (P_b * P_b)  # (n_steps, B)
            if not np.all(np.isfinite(E_raw)):
                raise ValueError("numerical failure: non-finite 400_bra energy")
            Q_all = _lag_vec(E_raw, dt, 0.13)  # (n_steps, B)
            if not (
                np.all(np.isfinite((np.maximum(0.0, Q_all) / (r4["vertical_level"] ** 2)) ** 2))
                and np.all(np.isfinite((Q_all / 16.0) ** 2))
            ):
                raise ValueError("numerical failure: non-finite 400_bra gate")
            if not (np.all(np.isfinite((Z_all / 0.009) ** 2)) and np.all(np.isfinite((V_all / 0.28) ** 2))):
                raise ValueError("numerical failure: non-finite 400_bra state")
            Q_s = Q_all[s_idx].T  # (B, m_cnt)
            taus = r4["taus"]
            X4_flat = X4.reshape(n_steps, B * 7)
            L0 = _lag_vec(X4_flat, dt, taus[0])[s_idx].reshape(m_cnt, B, 7).transpose(1, 0, 2)
            L1 = _lag_vec(X4_flat, dt, taus[1])[s_idx].reshape(m_cnt, B, 7).transpose(1, 0, 2)
            L2 = _lag_vec(X4_flat, dt, taus[2])[s_idx].reshape(m_cnt, B, 7).transpose(1, 0, 2)
            q_pos = np.maximum(0.0, Q_s)
            gate = 1.0 / (1.0 + q_pos / (r4["level"] ** 2))
            arm4 = np.stack([L0[..., 0], L1[..., 0], L2[..., 0], P_s - L0[..., 0]], axis=-1)
            f_mem = np.concatenate(
                [
                    arm4,
                    (L0[..., 0] * np.abs(L0[..., 0]))[..., None],
                    (L1[..., 0] * np.abs(L1[..., 0]))[..., None],
                    (L2[..., 0] * np.abs(L2[..., 0]))[..., None],
                    (L0[..., 0] ** 2)[..., None],
                    (L1[..., 0] ** 2)[..., None],
                    (L2[..., 0] ** 2)[..., None],
                    gate[..., None] * arm4,
                    (gate * 0.1)[..., None] * L0[..., 1:],
                    (gate * 0.1)[..., None] * L1[..., 1:],
                ],
                axis=-1,
            )
            xyz_base = out.copy()
            out_r4 = xyz_base + 0.001 * (f_mem @ r4["W_mem_T"])

            v_ratio_sq = (q_pos / (r4["vertical_level"] ** 2)) ** 2
            q_soft_sq = (Q_s / 16.0) ** 2
            wt_v = 1.0 / (1.0 + v_ratio_sq)
            out_r4[..., _YS_IDX_57] += wt_v[..., None] * (
                (1.0 + r4["vertical"][None, None, :]) * xyz_base[..., _YS_IDX_57] - out_r4[..., _YS_IDX_57]
            )

            V_s_r4 = V_all[s_idx].transpose(1, 0, 2)
            z_r4 = Z_s / 0.009
            v_r4 = V_s_r4 / 0.28
            z_r4_sq = z_r4 * z_r4
            v_r4_sq = v_r4 * v_r4
            f_st = np.concatenate(
                [
                    z_r4 / np.sqrt(1.0 + z_r4_sq),
                    v_r4 / np.sqrt(1.0 + v_r4_sq),
                    P_s[..., None],
                    L0[..., 0:1],
                    L1[..., 0:1],
                    L2[..., 0:1],
                    (np.abs(P_s) * P_s)[..., None],
                    (P_s * P_s)[..., None],
                    0.1 * L0[..., 1:],
                    0.1 * L1[..., 1:],
                ],
                axis=-1,
            )
            out_r4 = out_r4 + 0.001 * (f_st @ r4["W_st_T"])
            ratio_r4 = 1.0 - r4["soften"] / (1.0 + q_soft_sq)
            out_r4[..., _YS_IDX_57] *= ratio_r4[..., None]

            if r4_w >= 1.0 - 1e-12:
                out = out_r4
            else:
                out = xyz_base + r4_w * (out_r4 - xyz_base)

        out += hist_add
        out_pts = out.reshape(B, m_cnt, n_pts, 3)
        for bi in range(B):
            if signs[bi] < 0.0:
                out_pts[bi, :, :, 0] *= -1.0
    if not np.all(np.isfinite(out_pts)):
        raise ValueError("numerical failure: non-finite displacement output")
    return out_pts


def _array_to_point_dicts(
    arr: np.ndarray,
    points: tuple[str, ...],
) -> list[dict[str, tuple[float, float, float]]]:
    """Convert (frames, n_pts, 3) float64 array into list[{pt: (x, y, z)}] once at output boundary."""
    raw = arr.tolist()
    n_pts = len(points)
    return [{points[i]: (fr[i][0], fr[i][1], fr[i][2]) for i in range(n_pts)} for fr in raw]


def _rest_array_to_dict(
    rest_L_arr: np.ndarray,
    points: tuple[str, ...],
    sign: float = 1.0,
) -> dict[str, tuple[float, float, float]]:
    """Convert (n_pts, 3) rest array into {pt: (sign*x, y, z)}."""
    raw = rest_L_arr.tolist()
    if sign < 0.0:
        return {points[i]: (-raw[i][0], raw[i][1], raw[i][2]) for i in range(len(points))}
    return {points[i]: (raw[i][0], raw[i][1], raw[i][2]) for i in range(len(points))}


def _fast_step_natupy_model(
    m: Any,
    dt: float,
    drives_arr: np.ndarray,
    arms_arr: np.ndarray,
    sample_indices: list[int],
    points: tuple[str, ...],
) -> list[dict[str, tuple[float, float, float]]]:
    """Vectorized NumPy/SciPy exact stepper for natupy.SwayModel (<1e-14 m vs m.step())."""
    pts = tuple(points)
    arrs = _get_natupy_arrays(m, pts)
    out = _step_arrays_batch(
        arrs=arrs,
        volume_ml=float(m.volume_ml),
        softness=float(m.softness),
        damping=float(m.damping),
        sides=(str(m.side),),
        dt=dt,
        drives_arr=drives_arr,
        arms_arr=arms_arr,
        sample_indices=sample_indices,
        max_substeps=int(getattr(m, "max_substeps", 1000)),
    )
    if out.shape[1] == 0:
        return []
    return _array_to_point_dicts(out[0], pts)


def _step_dual_from_drives(
    drives: list[list[float]] | np.ndarray,
    positions: list[tuple[float, float, float]] | np.ndarray,
    arms: list[float] | np.ndarray,
    sample_indices: list[int],
    volume_ml: float,
    condition: str,
    *,
    confirm_adult_character: bool,
    side: str = "L",
    softness: float = 1.0,
    damping: float = 1.0,
    volume_mode: str = "interpolate",
    fps: float = 24.0,
    sim_fps: float = 120.0,
    activity: str = "custom",
) -> MotionSimulationResult:
    """Step BOTH side='L' and side='R' NatuPy SwayModels from precomputed 9-element thorax drives."""
    natupy = _import_natupy()
    if confirm_adult_character is not True:
        raise natupy.NotAdultError(
            "confirm_adult_character must be True (NatuPy is for adult bodies only)."
        )
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS} (got {condition!r}).")
    if side not in ("L", "R"):
        raise ValueError(f"side must be 'L' or 'R' (got {side!r}).")
    softness = float(softness)
    damping = float(damping)
    if not (1.0 <= softness <= 2.0):
        raise ValueError(f"softness must be within 1.0..2.0 (got {softness!r}).")
    if not (0.25 <= damping <= 1.0):
        raise ValueError(f"damping must be within 0.25..1.0 (got {damping!r}).")

    bucket_weights, is_exact = resolve_volume_weights(volume_ml, volume_mode=volume_mode)
    reported_bucket_weights = bucket_weights
    # Preserve exact float dt for fractional FPS clips (e.g., 23.976 / 29.97 fps)
    dt = 1.0 / float(sim_fps)
    sim_fps_int = int(round(float(sim_fps)))
    points = tuple(natupy.POINTS)

    drives_arr = np.asarray(drives, dtype=np.float64)
    arms_arr = np.asarray(arms, dtype=np.float64)
    if drives_arr.ndim == 2 and (arms_arr.ndim != 1 or int(arms_arr.shape[0]) != int(drives_arr.shape[0])):
        raise ValueError(f"arms length ({arms_arr.shape}) must match drives length ({drives_arr.shape[0]})")
    is_symmetric_lr = bool(
        drives_arr.ndim == 2
        and drives_arr.shape[1] == 9
        and not np.any(drives_arr[:, [0, 4, 5, 7, 8]])
        and not np.any(arms_arr)
    )
    s_idx = np.asarray(sample_indices, dtype=np.intp)
    n_out = int(s_idx.shape[0])
    n_pts = len(points)
    use_canonical_fast = _is_canonical_natupy_sway_class(natupy)

    disp_arr_L: np.ndarray | None = None
    disp_arr_R: np.ndarray | None = None

    if use_canonical_fast:
        # Direct cached NatuPy array path: zero throwaway SwayModel instantiation, batched (B, 5) L+R,
        # and V^(1/3) log-SPD single-oscillator coefficient interpolation between official buckets.
        if not bucket_weights:
            c100 = natupy.model._load(MIN_OFFICIAL_VOLUME_ML, condition)
            arrs_100 = _get_natupy_arrays_from_coeff(MIN_OFFICIAL_VOLUME_ML, condition, c100, points)
            rest_L_arr = arrs_100["rest_L_arr"]
            disp_arr_L = np.zeros((n_out, n_pts, 3), dtype=np.float64)
            disp_arr_R = np.zeros((n_out, n_pts, 3), dtype=np.float64)
        else:
            scale_out = 1.0
            if len(bucket_weights) == 1:
                b_ml, w_scale = bucket_weights[0]
                c_b = natupy.model._load(float(b_ml), condition)
                arrs_run = _get_natupy_arrays_from_coeff(b_ml, condition, c_b, points)
                sim_vol = float(b_ml)
                scale_out = float(w_scale)
            else:
                lo_ml = bucket_weights[0][0]
                hi_ml = bucket_weights[1][0]
                t_cbrt = _cbrt_interp_t(float(volume_ml), lo_ml, hi_ml)
                reported_bucket_weights = [(lo_ml, 1.0 - t_cbrt), (hi_ml, t_cbrt)]
                arrs_run = _get_interpolated_natupy_arrays(natupy, float(volume_ml), lo_ml, hi_ml, condition, points)
                sim_vol = float(volume_ml)

            rest_L_arr = arrs_run["rest_L_arr"]
            if is_symmetric_lr:
                out_b = _step_arrays_batch(
                    arrs=arrs_run,
                    volume_ml=sim_vol,
                    softness=softness,
                    damping=damping,
                    sides=("L",),
                    dt=dt,
                    drives_arr=drives_arr,
                    arms_arr=arms_arr,
                    sample_indices=s_idx,
                )
                disp_arr_L = out_b[0]
                if abs(scale_out - 1.0) > 1e-12:
                    disp_arr_L = disp_arr_L * scale_out
                disp_arr_R = disp_arr_L.copy()
                disp_arr_R[:, :, 0] *= -1.0
            else:
                out_b = _step_arrays_batch(
                    arrs=arrs_run,
                    volume_ml=sim_vol,
                    softness=softness,
                    damping=damping,
                    sides=("L", "R"),
                    dt=dt,
                    drives_arr=drives_arr,
                    arms_arr=arms_arr,
                    sample_indices=s_idx,
                )
                if abs(scale_out - 1.0) > 1e-12:
                    out_b = out_b * scale_out
                disp_arr_L = out_b[0]
                disp_arr_R = out_b[1]

        rest_L = _rest_array_to_dict(rest_L_arr, points, sign=1.0)
        rest_R = _rest_array_to_dict(rest_L_arr, points, sign=-1.0)
        disps_L = _array_to_point_dicts(disp_arr_L, points)
        disps_R = _array_to_point_dicts(disp_arr_R, points)
    else:
        # Fallback path when natupy.SwayModel has been subclassed or monkeypatched
        drives_list = drives if isinstance(drives, list) else drives_arr.tolist()
        arms_list = arms if isinstance(arms, list) else arms_arr.tolist()

        def _run_one_side_fallback(side_name: str):
            if not bucket_weights:
                m0 = natupy.SwayModel(
                    MIN_OFFICIAL_VOLUME_ML,
                    condition,
                    adult=True,
                    side=side_name,
                    softness=softness,
                    damping=damping,
                )
                rest_zero = {pt: (float(m0.rest[pt][0]), float(m0.rest[pt][1]), float(m0.rest[pt][2])) for pt in points}
                zero_frame = {pt: (0.0, 0.0, 0.0) for pt in points}
                return rest_zero, [dict(zero_frame) for _ in sample_indices]

            models = [
                (
                    natupy.SwayModel(
                        b_ml,
                        condition,
                        adult=True,
                        side=side_name,
                        softness=softness,
                        damping=damping,
                    ),
                    weight,
                )
                for b_ml, weight in bucket_weights
            ]
            w_rest_sum = max(sum(w for _, w in models), 1e-9)
            rest_blended: dict[str, tuple[float, float, float]] = {}
            for pt in points:
                rx = sum((w / w_rest_sum) * m.rest[pt][0] for m, w in models)
                ry = sum((w / w_rest_sum) * m.rest[pt][1] for m, w in models)
                rz = sum((w / w_rest_sum) * m.rest[pt][2] for m, w in models)
                rest_blended[pt] = (rx, ry, rz)

            per_model_sampled: list[list[dict[str, tuple[float, float, float]]]] = []
            for m, _ in models:
                if _can_use_fast_natupy_step(natupy, m):
                    per_model_sampled.append(_fast_step_natupy_model(m, dt, drives_arr, arms_arr, sample_indices, points))
                else:
                    full_sim = [m.step(dt, d, arm=a) for d, a in zip(drives_list, arms_list)]
                    per_model_sampled.append([full_sim[i_s] for i_s in sample_indices])

            if len(models) == 1 and abs(models[0][1] - 1.0) <= 1e-12:
                return rest_blended, per_model_sampled[0]

            disps: list[dict[str, tuple[float, float, float]]] = []
            for f_i in range(len(sample_indices)):
                blended_frame: dict[str, tuple[float, float, float]] = {}
                for pt in points:
                    dx = sum(w * sim_list[f_i][pt][0] for sim_list, (_, w) in zip(per_model_sampled, models))
                    dy = sum(w * sim_list[f_i][pt][1] for sim_list, (_, w) in zip(per_model_sampled, models))
                    dz = sum(w * sim_list[f_i][pt][2] for sim_list, (_, w) in zip(per_model_sampled, models))
                    blended_frame[pt] = (dx, dy, dz)
                disps.append(blended_frame)
            return rest_blended, disps

        rest_L, disps_L = _run_one_side_fallback("L")
        rest_R, disps_R = _run_one_side_fallback("R")

    rest_primary = rest_L if side == "L" else rest_R
    disps_primary = disps_L if side == "L" else disps_R
    disp_arr_primary = disp_arr_L if side == "L" else disp_arr_R

    if isinstance(positions, np.ndarray):
        pos_s = positions[s_idx]
        thorax_x_mm = pos_s[:, 0] * 1000.0
        thorax_y_mm = pos_s[:, 1] * 1000.0
        thorax_z_mm = pos_s[:, 2] * 1000.0
    else:
        thorax_x_mm = np.array([positions[i_s][0] * 1000.0 for i_s in sample_indices], dtype=np.float64)
        thorax_y_mm = np.array([positions[i_s][1] * 1000.0 for i_s in sample_indices], dtype=np.float64)
        thorax_z_mm = np.array([positions[i_s][2] * 1000.0 for i_s in sample_indices], dtype=np.float64)
    drives_sampled_arr = drives_arr[s_idx]

    metrics = _compute_metrics(
        volume_ml=volume_ml,
        condition=condition,
        softness=softness,
        damping=damping,
        fps=fps,
        sim_fps=sim_fps_int,
        activity=activity,
        exact_fem_bucket=is_exact,
        bucket_weights=reported_bucket_weights,
        thorax_y_mm=thorax_y_mm,
        displacements=disps_primary,
        drives_sampled=drives_sampled_arr,
        disp_arr=disp_arr_primary,
        points=points,
    )

    return MotionSimulationResult(
        volume_ml=float(volume_ml),
        condition=condition,
        side=side,
        softness=softness,
        damping=damping,
        fps=float(fps),
        sim_fps=sim_fps_int,
        frames=len(sample_indices),
        activity=activity,
        exact_fem_bucket=is_exact,
        bucket_weights=reported_bucket_weights,
        fem_standard_tuning=bool(abs(softness - 1.0) < 1e-6 and abs(damping - 1.0) < 1e-6),
        rest=rest_primary,
        thorax_x_mm=thorax_x_mm,
        thorax_y_mm=thorax_y_mm,
        displacements=disps_primary,
        metrics=metrics,
        rest_L=rest_L,
        rest_R=rest_R,
        displacements_L=disps_L,
        displacements_R=disps_R,
        thorax_z_mm=thorax_z_mm,
    )


def _run_natupy_drives(
    positions: list[tuple[float, float, float]] | np.ndarray,
    rotations: list[tuple[tuple[float, float, float], ...]] | np.ndarray,
    arms: list[float] | np.ndarray,
    sample_indices: list[int],
    volume_ml: float,
    condition: str,
    *,
    confirm_adult_character: bool,
    side: str = "L",
    softness: float = 1.0,
    damping: float = 1.0,
    volume_mode: str = "interpolate",
    fps: float = 24.0,
    sim_fps: int = 120,
    activity: str = "custom",
) -> MotionSimulationResult:
    natupy = _import_natupy()
    if _is_canonical_drive_from_poses(natupy):
        drives: list[list[float]] | np.ndarray = _drive_from_poses_fast(positions, rotations, fps=sim_fps)
    else:
        pos_l = positions if isinstance(positions, list) else [(p[0], p[1], p[2]) for p in positions.tolist()]
        rot_l = (
            rotations
            if isinstance(rotations, list)
            else [((r[0][0], r[0][1], r[0][2]), (r[1][0], r[1][1], r[1][2]), (r[2][0], r[2][1], r[2][2])) for r in rotations.tolist()]
        )
        drives = natupy.drive_from_poses(pos_l, rot_l, fps=sim_fps, loop=False)
    return _step_dual_from_drives(
        drives=drives,
        positions=positions,
        arms=arms,
        sample_indices=sample_indices,
        volume_ml=volume_ml,
        condition=condition,
        confirm_adult_character=confirm_adult_character,
        side=side,
        softness=softness,
        damping=damping,
        volume_mode=volume_mode,
        fps=fps,
        sim_fps=sim_fps,
        activity=activity,
    )


def simulate_from_activity(
    volume_ml: float,
    condition: str = "bra",
    activity: str = "jump_rope",
    frames: int = 124,
    fps: float = 24.0,
    *,
    confirm_adult_character: bool = False,
    side: str = "L",
    softness: float = 1.0,
    damping: float = 1.0,
    volume_mode: str = "interpolate",
    sim_fps: int = 120,
    frequency_hz: float = 0.0,
    amplitude_scale: float = 1.0,
) -> MotionSimulationResult:
    """Run dual-side NatuPy physics on a synthetic periodic activity trajectory."""
    fps_f = float(fps)
    if not (math.isfinite(fps_f) and fps_f > 0.0):
        raise ValueError(f"fps must be finite and > 0 (got {fps!r}).")
    eff_sim_fps = max(60, int(sim_fps), int(math.ceil(fps_f)))
    pos_arr, rot_arr, arms_arr, sample_indices = _build_activity_arrays(
        activity=activity,
        frames=frames,
        fps=fps_f,
        sim_fps=eff_sim_fps,
        warmup_s=2.0,
        frequency_hz=frequency_hz,
        amplitude_scale=amplitude_scale,
    )
    res = _run_natupy_drives(
        positions=pos_arr,
        rotations=rot_arr,
        arms=arms_arr,
        sample_indices=sample_indices,
        volume_ml=volume_ml,
        condition=condition,
        confirm_adult_character=confirm_adult_character,
        side=side,
        softness=softness,
        damping=damping,
        volume_mode=volume_mode,
        fps=fps_f,
        sim_fps=eff_sim_fps,
        activity=activity,
    )
    res.frequency_hz = float(frequency_hz)
    res.amplitude_scale = float(amplitude_scale)
    return res


def _c1_preroll_pad(arr: np.ndarray, pad_frames: int, fps: float = 24.0) -> np.ndarray:
    """Physics-clean pre-roll padding before frame 0.

    - Non-periodic / constant-velocity / accelerating / chirp clips: pure linear tangent
      `arr[0] - v0 * dt_back` using the exact 3-point quadratic endpoint derivative at k=0
      (`v0 = -1.5 * y[0] + 2.0 * y[1] - 0.5 * y[2]` for `n >= 3`, else `y[1] - y[0]`),
      producing exact zero pre-roll acceleration (0.000 mm phantom bounce on constant velocity
      and C1 slope continuity at t=0 without midpoint-lag velocity kinks).
    - Steady periodic clips (detrended normalized FFT autocorrelation peak r > 0.65 over the
      opening window, non-stationary opening window, harmonic fit R^2 > 0.75, and t=0 value /
      slope / opening-RMS agreement): damped harmonic back-extrapolation with smooth quintic
      envelope ramp from rest into full steady-state phase at frame 0. Delayed-start and
      faded-in periodic clips fail the opening-window gates and fall back cleanly to the
      linear tangent.
    """
    arr_f = np.asarray(arr, dtype=np.float64)
    n = len(arr_f)
    if pad_frames <= 0 or n == 0:
        return arr_f.copy()
    if n < 2:
        return np.concatenate([np.full(pad_frames, float(arr_f[0]), dtype=np.float64), arr_f])

    # Exact endpoint derivative at index 0 (exact on both linear ramps and quadratic accelerations)
    if n >= 3:
        v0 = float(-1.5 * arr_f[0] + 2.0 * arr_f[1] - 0.5 * arr_f[2])
    else:
        v0 = float(arr_f[1] - arr_f[0])

    dt_back = np.arange(pad_frames, 0, -1, dtype=np.float64)

    # Autocorrelation-gated (r > 0.65) damped harmonic back-extrapolation for steady periodic clips.
    # Startup periodicity only depends on the opening few seconds; cap prefix & lag to the physical
    # periodic range and compute O(M log M) zero-padded FFT autocorrelation instead of O(N^2) correlate.
    if n >= 12:
        fps_eff = float(fps) if (math.isfinite(float(fps)) and float(fps) > 0.0) else 24.0
        n_win = min(n, max(64, int(round(6.0 * fps_eff))))
        arr_win = arr_f[:n_win]
        ks = np.arange(n_win, dtype=np.float64)
        k_mean = 0.5 * (n_win - 1)
        dk_all = ks - k_mean
        denom_all = float(np.dot(dk_all, dk_all))
        y_mean = float(np.mean(arr_win))
        slope_lin = float(np.dot(dk_all, arr_win - y_mean) / denom_all) if denom_all > 0.0 else 0.0
        intercept_lin = y_mean - slope_lin * k_mean
        detr = arr_win - (intercept_lin + slope_lin * ks)
        std_detr = float(np.std(detr))
        if std_detr > 1e-4:
            x = detr - float(np.mean(detr))
            phys_max_lag = max(8, int(round(2.5 * fps_eff)))
            max_lag = min(n_win - 6, int(0.65 * n_win), phys_max_lag)
            min_lag = 4
            if max_lag > min_lag + 1:
                n_fft = 1 << (2 * n_win - 1).bit_length()
                F = np.fft.rfft(x, n=n_fft)
                ac = np.fft.irfft(F.real * F.real + F.imag * F.imag, n=n_fft)[: max_lag + 1]
                cs = np.concatenate([[0.0], np.cumsum(x * x)])
                lags_arr = np.arange(max_lag + 1, dtype=np.intp)
                e_ab = cs[n_win - lags_arr] * (cs[n_win] - cs[lags_arr])
                denom_r = np.sqrt(np.maximum(e_ab, 0.0))
                r = np.where(denom_r > 1e-12, ac / np.maximum(denom_r, 1e-12), 0.0)
                zc = np.nonzero(r <= 0.0)[0]
                if len(zc) > 0:
                    start_lag = max(min_lag, int(zc[0]) + 1)
                    best_lag = -1
                    for lag in range(start_lag, max_lag):
                        if r[lag] > 0.65 and r[lag] >= r[lag - 1] and r[lag] >= r[lag + 1]:
                            best_lag = lag
                            break
                    if best_lag > 0:
                        p_f = float(best_lag)
                        if best_lag - 1 >= 1 and best_lag + 1 <= max_lag:
                            rm, r0, rp = float(r[best_lag - 1]), float(r[best_lag]), float(r[best_lag + 1])
                            d_par = rm - 2.0 * r0 + rp
                            if abs(d_par) > 1e-9:
                                delta = 0.5 * (rm - rp) / d_par
                                if abs(delta) <= 0.5:
                                    p_f += delta
                        omega = 2.0 * math.pi / p_f
                        # Guard 1: reject harmonic back-extrapolation when the opening window is
                        # effectively stationary (e.g. rest followed by delayed/faded-in periodic motion).
                        k_open = max(3, min(n_win, n // 4, int(round(0.15 * fps_eff)) + 1))
                        amp_p2p = float(np.ptp(arr_win))
                        amp_half = 0.5 * amp_p2p
                        max_open_dev = float(np.max(np.abs(arr_f[:k_open] - arr_f[0])))
                        opening_active = (
                            amp_p2p > 1e-9
                            and (
                                max_open_dev >= 0.08 * amp_p2p
                                or abs(v0) >= 0.15 * omega * amp_half
                            )
                        )
                        if opening_active:
                            n_harm = 3 if (p_f >= 9.0 and n_win >= 16) else (2 if p_f >= 6.0 else 1)
                            n_fit = min(n_win, max(int(round(2.5 * p_f)), 12))
                            k_fit = np.arange(n_fit, dtype=np.float64)
                            cols = [np.ones(n_fit, dtype=np.float64), k_fit]
                            for h_i in range(1, n_harm + 1):
                                cols.append(np.cos(h_i * omega * k_fit))
                                cols.append(np.sin(h_i * omega * k_fit))
                            A_fit = np.column_stack(cols)
                            coef, _, _, _ = np.linalg.lstsq(A_fit, arr_win[:n_fit], rcond=None)
                            pred_fit = A_fit @ coef
                            ss_res = float(np.sum((arr_win[:n_fit] - pred_fit) ** 2))
                            ss_tot = float(np.sum((arr_win[:n_fit] - float(np.mean(arr_win[:n_fit]))) ** 2))
                            r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
                            if r2 > 0.75:
                                k_pre = -dt_back
                                harm_pre = np.zeros(pad_frames, dtype=np.float64)
                                harm_0 = 0.0
                                v_fit_0 = float(coef[1])
                                for h_i in range(1, n_harm + 1):
                                    a_h = float(coef[2 + 2 * (h_i - 1)])
                                    b_h = float(coef[3 + 2 * (h_i - 1)])
                                    harm_pre += a_h * np.cos(h_i * omega * k_pre) + b_h * np.sin(h_i * omega * k_pre)
                                    harm_0 += a_h
                                    v_fit_0 += h_i * omega * b_h
                                c0_err = float(arr_f[0]) - (float(coef[0]) + harm_0)
                                # Guard 2: require endpoint value, opening-window fit RMS, and t=0
                                # slope agreement (analytical or matched 3-point stencil on pred_fit)
                                # so delayed/faded-in oscillations never inject a false startup impulse.
                                v_fit_fd0 = float(-1.5 * pred_fit[0] + 2.0 * pred_fit[1] - 0.5 * pred_fit[2])
                                v_tol = max(0.25 * omega * amp_half, 0.35 * abs(v0))
                                k_rms = min(k_open, n_fit)
                                rms_open = float(np.sqrt(np.mean((arr_win[:k_rms] - pred_fit[:k_rms]) ** 2)))
                                if (
                                    abs(c0_err) <= 0.5 * std_detr
                                    and min(abs(v_fit_0 - v0), abs(v_fit_fd0 - v0)) <= v_tol
                                    and rms_open <= 0.22 * amp_half
                                ):
                                    u = np.clip(np.linspace(0.0, 2.0, pad_frames, dtype=np.float64), 0.0, 1.0)
                                    env = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
                                    pre = float(coef[0]) + float(coef[1]) * k_pre + c0_err + env * harm_pre
                                    return np.concatenate([pre, arr_f])

    # Pure linear tangent (exact zero acceleration everywhere in preroll)
    pre = float(arr_f[0]) - v0 * dt_back
    return np.concatenate([pre, arr_f])


def _smooth_track_xyz(
    xyz: np.ndarray,
    fps: float,
    smooth_window: int,
) -> np.ndarray:
    """FPS-aware zero-phase low-pass smoothing with endpoint-line detrending (exact on constant velocity).

    - `smooth_window <= 1`: disabled (returns xyz unchanged).
    - Sufficient length (`n >= 14`): zero-phase Butterworth (`sosfiltfilt`) at `f_c = min(6.5, 0.42 * fps)` Hz
      applied to endpoint-detrended residual so linear ramps pass with 0.00 mm distortion.
    - Short clips (`5 <= n < 14`): FPS-scaled cubic Savitzky-Golay fallback.
    """
    win = int(smooth_window)
    n = int(xyz.shape[0])
    if win <= 1 or n < 5:
        return xyz

    f_c = min(6.5, 0.42 * float(fps))
    if n >= 14:
        order = 4 if n >= 18 else 3
        sos = butter(order, f_c, btype="low", fs=float(fps), output="sos")
        t_frac = np.linspace(0.0, 1.0, n, dtype=np.float64)[:, None]
        line = xyz[0:1] + (xyz[-1:] - xyz[0:1]) * t_frac
        return sosfiltfilt(sos, xyz - line, axis=0) + line

    w_scaled = max(5, int(round(float(win) * float(fps) / 24.0)))
    if w_scaled % 2 == 0:
        w_scaled += 1
    w_scaled = min(w_scaled, n if n % 2 == 1 else n - 1)
    if w_scaled >= 5:
        poly = min(3, w_scaled - 2)
        return savgol_filter(xyz, window_length=w_scaled, polyorder=poly, axis=0)
    return xyz


def _soft_clamp_tilt_rad(angle: np.ndarray, max_deg: float = 45.0, knee_ratio: float = 0.8) -> np.ndarray:
    """C2-smooth soft-knee clamp on pitch/roll tilt angles (exact identity up to knee, bounded inside +-max_deg)."""
    lim = math.radians(max_deg)
    knee = knee_ratio * lim
    headroom = lim - knee
    abs_a = np.abs(angle)
    over = abs_a > knee
    if not np.any(over) or headroom <= 1e-12:
        return angle
    out = angle.copy()
    ao = abs_a[over]
    out[over] = np.sign(angle[over]) * (knee + headroom * np.tanh((ao - knee) / headroom))
    return out


def _as_optional_1d_finite(val: float | np.ndarray | None, n: int, name: str) -> np.ndarray | None:
    if val is None:
        return None
    if np.ndim(val) == 0:
        v = float(val)
        if not math.isfinite(v):
            raise ValueError(f"{name} must be finite (got {val!r}).")
        return np.full(n, v, dtype=np.float64)
    arr = np.asarray(val, dtype=np.float64).ravel().copy()
    if len(arr) != n:
        raise ValueError(f"{name} length mismatch (expected {n}, got {len(arr)}).")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


def _pad_ramp_from_rest(arr: np.ndarray, pad_frames: int) -> np.ndarray:
    """Smoothly ramp an auxiliary drive signal (omega_y / alpha_y / arm) from 0 into arr[0] during preroll."""
    if pad_frames <= 0:
        return arr
    v0 = float(arr[0])
    if v0 == 0.0:
        return np.concatenate([np.zeros(pad_frames, dtype=np.float64), arr])
    u = np.clip(np.linspace(0.0, 2.0, pad_frames, dtype=np.float64), 0.0, 1.0)
    ramp = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
    return np.concatenate([v0 * ramp, arr])


def simulate_dual_from_thorax_drives(
    thorax_x_m: np.ndarray,
    thorax_y_m: np.ndarray,
    fps: float,
    volume_ml: float,
    condition: str = "bra",
    *,
    thorax_z_m: np.ndarray | None = None,
    yaw_rad: np.ndarray | float = 0.0,
    confirm_adult_character: bool = False,
    side: str = "L",
    softness: float = 1.0,
    damping: float = 1.0,
    volume_mode: str = "interpolate",
    sim_fps: int = 120,
    smooth_window: int = 7,
    max_accel_g: float = 3.2,
    preroll_s: float = 1.0,
    pitch_rad: float | np.ndarray = 0.0,
    roll_rad: float | np.ndarray | None = None,
    yaw_rate: np.ndarray | None = None,
    yaw_accel: np.ndarray | None = None,
    arm_swing: np.ndarray | None = None,
) -> MotionSimulationResult:
    """Simulate BOTH side='L' and side='R' from a per-shot 3D world thorax trajectory (tx, ty, tz) + orientation/drives.

    - World frame: +X = screen right, +Y = screen up, +Z = toward camera (metres).
    - Validates finite inputs (fps > 0, preroll_s >= 0, max_accel_g > 0, finite trajectories/angles)
      and enforces `sim_fps >= max(60, ceil(fps))` so high-FPS clips never undersample.
    - Unwraps `yaw_rad` before preroll padding/interpolation so +-pi wraparound never creates a fake impulse.
    - Applies FPS-aware zero-phase Butterworth low-pass smoothing (`f_c = min(6.5, 0.42 * fps)` Hz,
      endpoint-detrended for exact constant-velocity preservation; FPS-scaled SavGol fallback for short clips;
      disabled when `smooth_window <= 1`).
    - Prepends a linear-tangent (or autocorrelation-gated `r > 0.65` damped harmonic for steady periodic clips)
      pre-roll, evaluates world acceleration directly via `CubicSpline(..., bc_type="not-a-knot").derivative(2)`,
      rotates into the 3D thorax frame via `R(yaw, pitch, roll)^T` with smoothly clamped (`+-45 deg`) dynamic
      gravity tilt delta `(R(0, pitch, roll)^T - I) g_w`, applies a vectorized C2 soft-knee limiter on
      `drive[0:3]`, and optionally injects `yaw_rate` (`omega_y`), `yaw_accel` (`alpha_y`), and `arm_swing`.
    """
    fps_f = float(fps)
    if not (math.isfinite(fps_f) and fps_f > 0.0):
        raise ValueError(f"fps must be finite and > 0 (got {fps!r}).")
    preroll_f = float(preroll_s)
    if not (math.isfinite(preroll_f) and preroll_f >= 0.0):
        raise ValueError(f"preroll_s must be finite and >= 0 (got {preroll_s!r}).")
    max_accel_f = float(max_accel_g)
    if not (math.isfinite(max_accel_f) and max_accel_f > 0.0):
        raise ValueError(f"max_accel_g must be finite and > 0 (got {max_accel_g!r}).")

    tx = np.asarray(thorax_x_m, dtype=np.float64).ravel().copy()
    ty = np.asarray(thorax_y_m, dtype=np.float64).ravel().copy()
    n = len(ty)
    if n < 3 or len(tx) != n:
        raise ValueError(f"Thorax track needs >= 3 matching frames (got {len(tx)}, {len(ty)}).")
    if not (np.all(np.isfinite(tx)) and np.all(np.isfinite(ty))):
        raise ValueError("thorax_x_m and thorax_y_m must contain only finite values.")

    if thorax_z_m is None:
        tz = np.zeros(n, dtype=np.float64)
    else:
        tz = np.asarray(thorax_z_m, dtype=np.float64).ravel().copy()
        if len(tz) != n:
            raise ValueError(f"thorax_z_m length mismatch (expected {n}, got {len(tz)}).")
        if not np.all(np.isfinite(tz)):
            raise ValueError("thorax_z_m must contain only finite values.")

    if np.ndim(yaw_rad) == 0:
        yaw_scalar = float(yaw_rad)
        if not math.isfinite(yaw_scalar):
            raise ValueError(f"yaw_rad must be finite (got {yaw_rad!r}).")
        yaw_arr = np.full(n, yaw_scalar, dtype=np.float64)
    else:
        yaw_arr = np.asarray(yaw_rad, dtype=np.float64).ravel().copy()
        if len(yaw_arr) != n:
            raise ValueError(f"yaw_rad length mismatch (expected {n}, got {len(yaw_arr)}).")
        if not np.all(np.isfinite(yaw_arr)):
            raise ValueError("yaw_rad must contain only finite values.")
        yaw_arr = np.unwrap(yaw_arr)

    pitch_arr = _as_optional_1d_finite(pitch_rad, n, "pitch_rad")
    roll_arr = _as_optional_1d_finite(roll_rad, n, "roll_rad")
    yaw_rate_arr = _as_optional_1d_finite(yaw_rate, n, "yaw_rate")
    yaw_accel_arr = _as_optional_1d_finite(yaw_accel, n, "yaw_accel")
    arm_arr_in = _as_optional_1d_finite(arm_swing, n, "arm_swing")

    has_pitch = pitch_arr is not None and bool(np.any(pitch_arr != 0.0))
    has_roll = roll_arr is not None and bool(np.any(roll_arr != 0.0))
    has_tilt = has_pitch or has_roll
    if has_pitch and pitch_arr is not None:
        pitch_arr = _soft_clamp_tilt_rad(np.unwrap(pitch_arr), max_deg=45.0)
    if has_roll and roll_arr is not None:
        roll_arr = _soft_clamp_tilt_rad(np.unwrap(roll_arr), max_deg=45.0)

    eff_sim_fps_target = max(60, int(sim_fps), int(math.ceil(fps_f)))

    # FPS-aware zero-phase low-pass smoothing before second-derivative acceleration
    xyz = np.column_stack([tx, ty, tz])
    xyz = _smooth_track_xyz(xyz, fps_f, smooth_window)
    tx, ty, tz = xyz[:, 0], xyz[:, 1], xyz[:, 2]

    # Physics-clean linear-tangent / autocorrelation-gated harmonic pre-roll
    pad_frames = 0 if preroll_f == 0.0 else max(6, int(round(max(0.25, preroll_f) * fps_f)))
    tx_pad = _c1_preroll_pad(tx, pad_frames, fps=fps_f)
    ty_pad = _c1_preroll_pad(ty, pad_frames, fps=fps_f)
    tz_pad = _c1_preroll_pad(tz, pad_frames, fps=fps_f)
    yaw_pad = np.concatenate([np.full(pad_frames, yaw_arr[0], dtype=np.float64), yaw_arr])

    t_in = np.arange(len(ty_pad), dtype=np.float64) / fps_f
    total_s = float(t_in[-1])
    n_sim = max(int(math.ceil(total_s * eff_sim_fps_target)) + 1, 16)
    t_sim = np.linspace(0.0, total_s, n_sim)

    xyz_pad = np.column_stack([tx_pad, ty_pad, tz_pad])
    cs_xyz = CubicSpline(t_in, xyz_pad, axis=0, bc_type="not-a-knot")
    pos_sim = cs_xyz(t_sim)
    acc_sim = cs_xyz.derivative(2)(t_sim)
    syaw = np.interp(t_sim, t_in, yaw_pad)

    # Exact dt corresponding to linspace(0, total_s, n_sim)
    eff_sim_fps = (n_sim - 1) / max(total_s, 1e-6)

    # Vectorized world -> thorax rotation (+ optional pitch/roll tilt gravity coupling)
    c_y = np.cos(syaw)
    s_y = np.sin(syaw)
    if not has_tilt:
        fx_w = -acc_sim[:, 0]
        fy_w = -acc_sim[:, 1] - GRAVITY
        fz_w = -acc_sim[:, 2]
        fx_b = fx_w * c_y - fz_w * s_y
        fy_b = fy_w
        fz_b = fx_w * s_y + fz_w * c_y
    else:
        if has_pitch and pitch_arr is not None:
            pitch_pad = np.concatenate([np.full(pad_frames, pitch_arr[0], dtype=np.float64), pitch_arr])
            spitch = _soft_clamp_tilt_rad(np.interp(t_sim, t_in, pitch_pad), max_deg=45.0)
        else:
            spitch = np.zeros(n_sim, dtype=np.float64)
        if has_roll and roll_arr is not None:
            roll_pad = np.concatenate([np.full(pad_frames, roll_arr[0], dtype=np.float64), roll_arr])
            sroll = _soft_clamp_tilt_rad(np.interp(t_sim, t_in, roll_pad), max_deg=45.0)
        else:
            sroll = np.zeros(n_sim, dtype=np.float64)

        # Rotate dynamic acceleration -a_w by R(yaw, pitch, roll)^T = R_z(roll)^T R_x(pitch)^T R_y(yaw)^T
        fd_x = -acc_sim[:, 0]
        fd_y = -acc_sim[:, 1]
        fd_z = -acc_sim[:, 2]
        x1 = fd_x * c_y - fd_z * s_y
        y1 = fd_y
        z1 = fd_x * s_y + fd_z * c_y

        c_p, s_p = np.cos(spitch), np.sin(spitch)
        x2 = x1
        y2 = y1 * c_p + z1 * s_p
        z2 = -y1 * s_p + z1 * c_p

        c_r, s_r = np.cos(sroll), np.sin(sroll)
        fx_dyn_b = x2 * c_r + y2 * s_r
        fy_dyn_b = -x2 * s_r + y2 * c_r
        fz_dyn_b = z2

        # Add gravity + dynamic gravity tilt delta: g_w + (R(0, pitch, roll)^T - I) g_w = R(0, pitch, roll)^T g_w
        fx_b = fx_dyn_b - GRAVITY * c_p * s_r
        fy_b = fy_dyn_b - GRAVITY * c_p * c_r
        fz_b = fz_dyn_b + GRAVITY * s_p

    # Vectorized C2 soft-knee limiter on specific force drive[0:3]
    max_a = max(0.5, max_accel_f) * GRAVITY
    knee = 0.8 * max_a
    headroom = max_a - knee
    r_mag = np.sqrt(fx_b * fx_b + fy_b * fy_b + fz_b * fz_b)
    if headroom > 1e-9:
        over = r_mag > knee
        if np.any(over):
            ro = r_mag[over]
            scale_lim = (knee + headroom * np.tanh((ro - knee) / headroom)) / ro
            fx_b = fx_b.copy()
            fy_b = fy_b.copy()
            fz_b = fz_b.copy()
            fx_b[over] *= scale_lim
            fy_b[over] *= scale_lim
            fz_b[over] *= scale_lim

    drives_body = np.zeros((n_sim, 9), dtype=np.float64)
    drives_body[:, 0] = fx_b
    drives_body[:, 1] = fy_b
    drives_body[:, 2] = fz_b

    if yaw_rate_arr is not None and np.any(yaw_rate_arr != 0.0):
        yr_pad = _pad_ramp_from_rest(yaw_rate_arr, pad_frames)
        drives_body[:, 4] = np.interp(t_sim, t_in, yr_pad)

    if yaw_accel_arr is not None and np.any(yaw_accel_arr != 0.0):
        ya_pad = _pad_ramp_from_rest(yaw_accel_arr, pad_frames)
        drives_body[:, 7] = np.interp(t_sim, t_in, ya_pad)

    if arm_arr_in is not None and np.any(arm_arr_in != 0.0):
        arm_clamped = np.clip(arm_arr_in, -1.0, 1.0)
        arm_pad = _pad_ramp_from_rest(arm_clamped, pad_frames)
        arms_sim = np.clip(np.interp(t_sim, t_in, arm_pad), -1.0, 1.0)
    else:
        arms_sim = np.zeros(n_sim, dtype=np.float64)

    t_start = pad_frames / fps_f
    sample_indices = [
        min(n_sim - 1, int(round((t_start + f / fps_f) * (n_sim - 1) / max(total_s, 1e-6))))
        for f in range(n)
    ]

    return _step_dual_from_drives(
        drives=drives_body,
        positions=pos_sim,
        arms=arms_sim,
        sample_indices=sample_indices,
        volume_ml=volume_ml,
        condition=condition,
        confirm_adult_character=confirm_adult_character,
        side=side,
        softness=softness,
        damping=damping,
        volume_mode=volume_mode,
        fps=fps_f,
        sim_fps=eff_sim_fps,
        activity="tracked_video",
    )


def simulate_from_thorax_track(
    thorax_x_m: np.ndarray,
    thorax_y_m: np.ndarray,
    fps: float,
    volume_ml: float,
    condition: str = "bra",
    *,
    confirm_adult_character: bool = False,
    side: str = "L",
    softness: float = 1.0,
    damping: float = 1.0,
    volume_mode: str = "interpolate",
    sim_fps: int = 120,
    smooth_window: int = 7,
    max_accel_g: float = 3.2,
    yaw_rad: np.ndarray | float = 0.0,
) -> MotionSimulationResult:
    """Backward-compatible wrapper around simulate_dual_from_thorax_drives()."""
    return simulate_dual_from_thorax_drives(
        thorax_x_m=thorax_x_m,
        thorax_y_m=thorax_y_m,
        fps=fps,
        volume_ml=volume_ml,
        condition=condition,
        yaw_rad=yaw_rad,
        confirm_adult_character=confirm_adult_character,
        side=side,
        softness=softness,
        damping=damping,
        volume_mode=volume_mode,
        sim_fps=sim_fps,
        smooth_window=smooth_window,
        max_accel_g=max_accel_g,
    )


def render_motion_plot(sim: MotionSimulationResult, width: int = 960, height: int = 540) -> np.ndarray:
    """Render a clean 3-panel OpenCV RGB waveform diagnostic image (H, W, 3) uint8."""
    img = np.full((height, width, 3), (20, 22, 28), dtype=np.uint8)
    m = sim.metrics

    bucket_tag = "FEM bucket" if sim.exact_fem_bucket else "interp"
    tune_tag = "std 1.0/1.0" if sim.fem_standard_tuning else f"s={sim.softness:.2f} d={sim.damping:.2f}"
    title = f"NatuPy Motion: {sim.volume_ml:g} mL ({bucket_tag}) | {sim.condition} | {sim.activity} | {tune_tag}"
    sub = (
        f"Thorax p2p={m['thorax_y_p2p_mm']:.1f}mm ({m['effective_g_min']:.2f}..{m['effective_g_max']:.2f}G)  |  "
        f"N3 dY={m['n3_dy_p2p_mm']:.1f}mm (dn {m['n3_dy_down_mm']:.1f} / up {m['n3_dy_up_mm']:.1f})  |  "
        f"B3/U3={m['b3_over_u3_ratio']:.2f}x  |  dZ={m['n3_dz_p2p_mm']:.1f}mm  |  lag={m['phase_lag_ms']:+.1f}ms"
    )
    cv2.putText(img, title, (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (242, 245, 250), 2, cv2.LINE_AA)
    cv2.putText(img, sub, (18, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (175, 188, 208), 1, cv2.LINE_AA)

    n = sim.frames
    t_arr = np.arange(n, dtype=np.float64) / max(sim.fps, 1e-6)
    n3_dy = np.array([d["N3"][1] * 1000.0 for d in sim.displacements], dtype=np.float64)
    u3_dy = np.array([d["U3"][1] * 1000.0 for d in sim.displacements], dtype=np.float64)
    b3_dy = np.array([d["B3"][1] * 1000.0 for d in sim.displacements], dtype=np.float64)
    n3_dz = np.array([d["N3"][2] * 1000.0 for d in sim.displacements], dtype=np.float64)

    panels = [
        ("1. Thorax Y (mm, + = Up)", [(sim.thorax_y_mm - np.mean(sim.thorax_y_mm), (95, 185, 255), "Thorax Y")]),
        (
            "2. Relative Vertical dY (mm, + = Up, - = Downward Overshoot)",
            [
                (n3_dy, (255, 195, 65), "N3 (Tip)"),
                (b3_dy, (255, 105, 120), "B3 (Lower)"),
                (u3_dy, (110, 225, 155), "U3 (Upper)"),
            ],
        ),
        ("3. Relative Forward dZ (mm, + = Forward)", [(n3_dz, (190, 140, 255), "N3 dZ")]),
    ]

    top_y = 68
    ftr_h = 26
    gap = 12
    panel_h = (height - top_y - ftr_h - gap * 2) // 3
    px0, px1 = 68, width - 22

    for idx, (ptitle, series_list) in enumerate(panels):
        py0 = top_y + idx * (panel_h + gap)
        py1 = py0 + panel_h
        cv2.rectangle(img, (px0, py0), (px1, py1), (28, 32, 42), -1)
        cv2.rectangle(img, (px0, py0), (px1, py1), (55, 62, 78), 1)
        cv2.putText(img, ptitle, (px0 + 8, py0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (225, 232, 242), 1, cv2.LINE_AA)

        all_vals = np.concatenate([s[0] for s in series_list])
        vmin, vmax = float(np.min(all_vals)), float(np.max(all_vals))
        span = max(vmax - vmin, 2.0)
        lo, hi = vmin - 0.12 * span, vmax + 0.22 * span

        if lo <= 0.0 <= hi:
            zy = int(round(py1 - 8 - (0.0 - lo) / (hi - lo) * (panel_h - 32)))
            cv2.line(img, (px0 + 1, zy), (px1 - 1, zy), (75, 82, 98), 1)

        cv2.putText(img, f"{hi:+.0f}", (10, py0 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (150, 160, 178), 1, cv2.LINE_AA)
        cv2.putText(img, f"{lo:+.0f}", (10, py1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (150, 160, 178), 1, cv2.LINE_AA)

        lx = px1 - 10
        for _, col_rgb, lbl in reversed(series_list):
            (tw, _), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
            lx -= tw + 24
            cv2.line(img, (lx, py0 + 14), (lx + 14, py0 + 14), col_rgb, 2, cv2.LINE_AA)
            cv2.putText(img, lbl, (lx + 18, py0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 226, 236), 1, cv2.LINE_AA)

        for arr, col_rgb, _ in series_list:
            pts = []
            for k in range(n):
                x = px0 + 4 + int(round((k / max(n - 1, 1)) * (px1 - px0 - 8)))
                y = py1 - 8 - int(round((float(arr[k]) - lo) / (hi - lo) * (panel_h - 32)))
                pts.append([x, max(py0 + 22, min(py1 - 4, y))])
            cv2.polylines(img, [np.array(pts, dtype=np.int32).reshape(-1, 1, 2)], False, col_rgb, 2, cv2.LINE_AA)

    footer = (
        f"Duration: {t_arr[-1]:.2f}s ({n}f @ {sim.fps:g}fps)  |  "
        "NatuPy (MIT, adult bodies only, FEM surrogate - not human measurements or medical/garment claims)"
    )
    cv2.putText(img, footer, (18, height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (145, 155, 170), 1, cv2.LINE_AA)
    return img
