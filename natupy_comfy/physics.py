"""NatuPy dual-side simulation engine wrapper, mL interpolation, world->thorax yaw rotation, soft-knee limiter, and OpenCV plot."""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import lfilter, savgol_filter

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
    """Capture the authentic unmodified natupy.model.SwayModel class & unbound step once."""
    global _CANONICAL_SWAY_CLS, _CANONICAL_SWAY_STEP
    if _CANONICAL_SWAY_CLS is not None:
        return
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
            "  pip install git+https://github.com/mino-minomushi/NatuPy.git@dfc65a6"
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
    if frames < 3 or fps <= 0:
        raise ValueError(f"frames must be >= 3 and fps > 0 (got frames={frames}, fps={fps}).")
    sim_fps = max(60, int(sim_fps))
    freq = float(frequency_hz) if frequency_hz > 0 else _ACTIVITY_DEFAULT_HZ[activity]
    scale = max(0.05, float(amplitude_scale))

    duration_s = (frames - 1) / float(fps)
    total_s = warmup_s + duration_s + 0.25
    n_sim = max(int(math.ceil(total_s * sim_fps)) + 1, 16)
    eye3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

    positions: list[tuple[float, float, float]] = []
    rotations: list[tuple[tuple[float, float, float], ...]] = []
    arms: list[float] = []

    for i in range(n_sim):
        t = i / float(sim_fps)
        phi = 2.0 * math.pi * freq * t
        x = 0.0
        y = 0.0
        z = 0.0
        rot = eye3
        arm = 0.0

        if activity == "jump_rope":
            # Verified 2 Hz jump-rope profile: ~69.1 mm p2p, 0.36G..2.47G at scale=1.0
            y = 0.032 * scale * (-math.cos(phi) - 0.28 * math.cos(2.0 * phi) - 0.08 * math.cos(3.0 * phi))
        elif activity == "run":
            y = 0.024 * scale * (-math.cos(phi) - 0.22 * math.cos(2.0 * phi))
            x = 0.007 * scale * math.sin(0.5 * phi)
            rot = _yaw_matrix(math.radians(4.5 * scale) * math.sin(0.5 * phi))
            arm = max(-1.0, min(1.0, 0.72 * scale * math.sin(0.5 * phi)))
        elif activity == "jog":
            y = 0.0175 * scale * (-math.cos(phi) - 0.18 * math.cos(2.0 * phi))
            x = 0.005 * scale * math.sin(0.5 * phi)
            rot = _yaw_matrix(math.radians(3.0 * scale) * math.sin(0.5 * phi))
            arm = max(-1.0, min(1.0, 0.48 * scale * math.sin(0.5 * phi)))
        elif activity == "walk":
            y = 0.0105 * scale * (-math.cos(phi) - 0.10 * math.cos(2.0 * phi))
            x = 0.006 * scale * math.sin(0.5 * phi)
            rot = _yaw_matrix(math.radians(2.5 * scale) * math.sin(0.5 * phi))
            arm = max(-1.0, min(1.0, 0.28 * scale * math.sin(0.5 * phi)))
        elif activity == "dance":
            y = 0.018 * scale * (-math.cos(phi) - 0.15 * math.cos(2.0 * phi))
            x = 0.014 * scale * math.sin(0.5 * phi)
            rot = _yaw_matrix(math.radians(7.0 * scale) * math.sin(0.5 * phi))
            arm = max(-1.0, min(1.0, 0.35 * scale * math.sin(phi)))
        elif activity == "idle_breathe":
            y = 0.0025 * scale * math.sin(phi)

        positions.append((x, y, z))
        rotations.append(rot)
        arms.append(arm)

    sample_indices = [
        min(n_sim - 1, int(round((warmup_s + f / float(fps)) * sim_fps)))
        for f in range(frames)
    ]
    return positions, rotations, arms, sample_indices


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
    drives_sampled: list[list[float]],
) -> dict[str, Any]:
    n3_dx = np.array([d["N3"][0] * 1000.0 for d in displacements], dtype=np.float64)
    n3_dy = np.array([d["N3"][1] * 1000.0 for d in displacements], dtype=np.float64)
    n3_dz = np.array([d["N3"][2] * 1000.0 for d in displacements], dtype=np.float64)
    u3_dy = np.array([d["U3"][1] * 1000.0 for d in displacements], dtype=np.float64)
    b3_dy = np.array([d["B3"][1] * 1000.0 for d in displacements], dtype=np.float64)

    n3_p2p = float(np.ptp(n3_dy))
    n3_down = float(max(0.0, -np.min(n3_dy)))
    n3_up = float(max(0.0, np.max(n3_dy)))
    down_up_ratio = round(n3_down / max(n3_up, 1e-6), 3) if n3_p2p > 1e-4 else 1.0

    u3_p2p = float(np.ptp(u3_dy))
    b3_p2p = float(np.ptp(b3_dy))
    b3_u3_ratio = round(b3_p2p / max(u3_p2p, 1e-6), 3) if u3_p2p > 1e-4 else 1.0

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
        "frames": len(displacements),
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


_NATUPY_ARRAY_CACHE: dict[tuple[float, str, int], dict[str, Any]] = {}
_FAST_SOLVE1 = getattr(getattr(np.linalg, "_umath_linalg", None), "solve1", None)


def _get_natupy_arrays(m: Any, points: tuple[str, ...]) -> dict[str, Any]:
    """Extract and cache float64 NumPy matrices for an unmodified natupy.SwayModel coefficient dict."""
    c = m._c
    key = (float(m.volume_ml), str(m.condition), id(c))
    cached = _NATUPY_ARRAY_CACHE.get(key)
    if cached is not None:
        return cached

    dyn_c = c["dynamics"]
    straps = dyn_c["straps"]
    r_pts = c["readout"]["points"]
    pt_weights = tuple(np.asarray(r_pts[k]["weights"], dtype=np.float64) for k in points)
    pt_limits = tuple(float(r_pts[k]["limit"]) for k in points)

    arrs: dict[str, Any] = {
        "center": np.asarray(dyn_c["center"], dtype=np.float64),
        "force": np.asarray(dyn_c["force"], dtype=np.float64),
        "spin": np.asarray(dyn_c["spin"], dtype=np.float64),
        "spin_sq": np.asarray(dyn_c["spin_squared"], dtype=np.float64),
        "arm_v": np.asarray(dyn_c["arm"], dtype=np.float64),
        "corner": float(dyn_c["corner"]),
        "stiffness_raw": np.asarray(dyn_c["stiffness"], dtype=np.float64),
        "damping_raw": np.asarray(dyn_c["damping"], dtype=np.float64),
        "stop_r": float(dyn_c["stop"]["radius"]),
        "stop_k": float(dyn_c["stop"]["stiffness"]),
        "S_dir_raw": np.asarray([s["direction"] for s in straps], dtype=np.float64),
        "S_slack": np.asarray([s["slack"] for s in straps], dtype=np.float64),
        "S_damp_raw": np.asarray([s["damping"] for s in straps], dtype=np.float64),
        "W_hist": np.asarray(c["history"]["weights"], dtype=np.float64),
        "cap_mm": float(c["history"]["cap_mm"]),
        "bend_lim": float(c["readout"]["bend_limit"]),
        "pt_weights": pt_weights,
        "pt_limits": pt_limits,
    }
    if "readout400" in c:
        r4 = c["readout400"]
        arrs["r4"] = {
            "taus": tuple(float(t) for t in r4["memory"]["tau"]),
            "level": float(r4["memory"]["level"]),
            "arm_weight": float(r4["memory"]["arm_weight"]),
            "W_mem": np.asarray(r4["memory_weights"], dtype=np.float64),
            "W_st": np.asarray(r4["state_weights"], dtype=np.float64),
            "vertical": np.asarray(r4["vertical"], dtype=np.float64),
            "vertical_level": float(r4["vertical_level"]),
            "soften": float(r4["vertical_soften"]),
        }
    else:
        arrs["r4"] = None

    if len(_NATUPY_ARRAY_CACHE) >= 64:
        _NATUPY_ARRAY_CACHE.clear()
    _NATUPY_ARRAY_CACHE[key] = arrs
    return arrs


_CANONICAL_SWAY_CLS: Any = None
_CANONICAL_SWAY_STEP: Any = None


def _can_use_fast_natupy_step(natupy_mod: Any, m: Any) -> bool:
    """Return True only when m is an unmodified canonical natupy.model.SwayModel matching the verified dfc65a6 schema."""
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
    if type(m) is not _CANONICAL_SWAY_CLS:
        return False
    if getattr(type(m), "step", None) is not _CANONICAL_SWAY_STEP:
        return False
    if "step" in getattr(m, "__dict__", {}):
        return False
    if (
        getattr(model_mod, "_MAX_STEP", None) != 0.002
        or getattr(model_mod, "_DOF", None) != 5
        or getattr(model_mod, "_REFERENCE_ML", None) != 743.54
    ):
        return False
    c = getattr(m, "_c", None)
    if not isinstance(c, dict):
        return False
    return all(k in c for k in ("dynamics", "readout", "history"))


def _fast_step_natupy_model(
    m: Any,
    dt: float,
    drives_arr: np.ndarray,
    arms_arr: np.ndarray,
    sample_indices: list[int],
    points: tuple[str, ...],
) -> list[dict[str, tuple[float, float, float]]]:
    """Vectorized NumPy/SciPy exact stepper for natupy.SwayModel (<1e-15 m vs m.step(), ~7x faster)."""
    n_steps = int(drives_arr.shape[0])
    if arms_arr.ndim != 1 or int(arms_arr.shape[0]) != n_steps:
        raise ValueError(f"arms_arr length ({arms_arr.shape}) must match drives_arr length ({n_steps})")
    if n_steps == 0:
        return []
    if drives_arr.ndim != 2 or drives_arr.shape[1] != 9 or not (dt > 0.0) or not math.isfinite(dt):
        raise ValueError("step() needs dt > 0 and nine finite drive values")
    if not (np.all(np.isfinite(drives_arr)) and np.all(np.isfinite(arms_arr))):
        raise ValueError("step() needs dt > 0 and nine finite drive values")
    if np.any(np.abs(arms_arr) > 1.00001):
        raise ValueError("arm must be within -1 to 1")

    sign = 1.0 if m.side == "L" else -1.0
    if m.side == "R":
        D = drives_arr.copy()
        D[:, [0, 4, 5, 7, 8]] *= -1.0
        P = -arms_arr
    else:
        D = drives_arr
        P = arms_arr

    arrs = _get_natupy_arrays(m, points)
    softness = float(m.softness)
    damping = float(m.damping)
    inv_sqrt_s = 1.0 / math.sqrt(softness)
    center = arrs["center"]
    force = arrs["force"]
    spin = arrs["spin"]
    spin_sq = arrs["spin_sq"]
    arm_v = arrs["arm_v"]
    corner = arrs["corner"]
    corner2 = corner * corner
    stiff = arrs["stiffness_raw"] / softness
    damp_mat = arrs["damping_raw"] * damping
    stop_r = arrs["stop_r"]
    stop_k = arrs["stop_k"]

    S_dir = arrs["S_dir_raw"] * inv_sqrt_s
    S_dir_T = S_dir.T
    S_slack = arrs["S_slack"]
    S_damp = arrs["S_damp_raw"] * damping
    S_preload = 0.5 * (-S_slack + np.sqrt(S_slack * S_slack + corner2))

    n_sub = max(1, math.ceil(dt / 0.002 - 1e-9))
    h = dt / n_sub
    eye5_hd = np.eye(5, dtype=np.float64) + h * damp_mat
    S_hd_coef = h * S_damp

    has_rot = bool(np.any(D[:, 3:] != 0.0))

    Z_all = np.zeros((n_steps, 5), dtype=np.float64)
    V_all = np.zeros((n_steps, 5), dtype=np.float64)

    if n_steps > 1:
        qs = ((np.arange(n_sub, dtype=np.float64) + 0.5) / n_sub)[None, :, None]
        D0 = D[:-1, None, :]
        D_sub = (D0 + (D[1:, None, :] - D0) * qs).reshape(-1, 9)
        P0 = P[:-1, None]
        P_sub = (P0 + (P[1:, None] - P0) * qs[..., 0]).reshape(-1)

        z = np.zeros(5, dtype=np.float64)
        v = np.zeros(5, dtype=np.float64)
        solve5 = _FAST_SOLVE1 if _FAST_SOLVE1 is not None else np.linalg.solve

        if not has_rot:
            U_sub = D_sub[:, :3].copy()
            U_sub[:, 1] += GRAVITY
            F_ext = U_sub @ force.T + P_sub[:, None] * arm_v[None, :]
            idx_sub = 0
            for t in range(1, n_steps):
                for _ in range(n_sub):
                    g = F_ext[idx_sub] - stiff @ z
                    idx_sub += 1
                    stretch = S_dir @ z - S_slack
                    hyp = np.sqrt(stretch * stretch + corner2)
                    tension = 0.5 * (stretch + hyp) - S_preload
                    slope = 0.5 * (1.0 + stretch / hyp)
                    g -= S_dir_T @ tension
                    hd = S_hd_coef * slope
                    M = eye5_hd + (S_dir_T * hd) @ S_dir
                    size = math.sqrt(float(z @ z))
                    if size > stop_r:
                        g -= (stop_k * (size - stop_r) / size) * z
                    v = solve5(M, v + h * g)
                    z = z + h * v
                Z_all[t] = z
                V_all[t] = v
        else:
            idx_sub = 0
            for t in range(1, n_steps):
                for _ in range(n_sub):
                    dr = D_sub[idx_sub]
                    ar = float(P_sub[idx_sub])
                    idx_sub += 1
                    f_v = dr[:3]
                    w_v = dr[3:6]
                    a_v = dr[6:9]
                    r = center + z @ force
                    rv = v @ force
                    euler = np.cross(a_v, r)
                    centr = np.cross(w_v, np.cross(w_v, r))
                    cori = np.cross(w_v, rv)
                    u = f_v - euler - centr - 2.0 * cori
                    u[1] += GRAVITY
                    ww = np.array(
                        [
                            w_v[0] * w_v[0],
                            w_v[1] * w_v[1],
                            w_v[2] * w_v[2],
                            w_v[0] * w_v[1],
                            w_v[1] * w_v[2],
                            w_v[0] * w_v[2],
                        ],
                        dtype=np.float64,
                    )
                    g = arm_v * ar + spin_sq @ ww + force @ u + spin @ a_v - stiff @ z
                    stretch = S_dir @ z - S_slack
                    hyp = np.sqrt(stretch * stretch + corner2)
                    tension = 0.5 * (stretch + hyp) - S_preload
                    slope = 0.5 * (1.0 + stretch / hyp)
                    g -= S_dir_T @ tension
                    hd = S_hd_coef * slope
                    M = eye5_hd + (S_dir_T * hd) @ S_dir
                    size = math.sqrt(float(z @ z))
                    if size > stop_r:
                        g -= (stop_k * (size - stop_r) / size) * z
                    v = solve5(M, v + h * g)
                    z = z + h * v
                Z_all[t] = z
                V_all[t] = v

    is_ref = float(m.volume_ml) == 743.54
    Force_all: np.ndarray | None = None
    if not is_ref:
        if not has_rot:
            f_rest = D[:, :3].copy()
            f_rest[:, 1] += GRAVITY
        else:
            w_all = D[:, 3:6]
            a_all = D[:, 6:9]
            r_c = np.broadcast_to(center, (n_steps, 3))
            f_rest = D[:, :3] - np.cross(a_all, r_c) - np.cross(w_all, np.cross(w_all, r_c))
            f_rest[:, 1] += GRAVITY
        q_f = dt / 0.015
        e_f = math.exp(-q_f)
        m_f = -math.expm1(-q_f) / q_f
        b_f = np.array([1.0 - m_f, m_f - e_f], dtype=np.float64)
        a_f = np.array([1.0, -e_f], dtype=np.float64)
        zi_f = (-(1.0 - m_f) * f_rest[0:1]).copy()
        Force_all, _ = lfilter(b_f, a_f, f_rest, axis=0, zi=zi_f)
        Force_all[0] = 0.0

    def _sat(val: np.ndarray) -> np.ndarray:
        return val / np.sqrt(1.0 + val * val)

    a_h = _sat(D[:, 0] / 5.0)
    b_h = _sat((D[:, 1] + GRAVITY) / 5.0)
    c_h = _sat(D[:, 2] / 5.0)
    p_h = P
    u_h = _sat(D[:, 3] / 2.5)
    v_h = _sat(D[:, 4] / 2.5)
    w_h = _sat(D[:, 5] / 2.5)
    x_h = _sat(D[:, 6] / 25.0)
    y_h = _sat(D[:, 7] / 25.0)
    z_h = _sat(D[:, 8] / 25.0)
    F_hist = np.column_stack(
        [
            a_h, b_h, c_h, p_h, p_h * np.abs(p_h), p_h * p_h, b_h * np.abs(b_h), a_h * a_h, c_h * c_h, b_h * p_h,
            u_h, v_h, w_h, x_h, y_h, z_h,
            v_h * v_h, v_h * w_h, u_h * v_h, u_h * u_h, w_h * w_h, y_h * y_h, y_h * v_h, v_h * p_h, y_h * p_h, u_h * p_h, w_h * p_h,
            v_h * a_h, v_h * b_h, v_h * c_h, y_h * a_h, y_h * b_h, y_h * c_h, np.abs(v_h) * v_h, np.abs(y_h) * y_h, y_h * z_h, v_h * z_h, y_h * w_h, x_h * v_h,
            v_h * v_h * v_h, v_h * v_h * y_h, y_h * y_h * v_h, b_h * b_h, b_h * c_h, a_h * c_h, a_h * b_h, p_h * a_h, p_h * c_h, p_h * y_h * y_h,
        ]
    )

    s0 = _lag_vec(F_hist, dt, 0.018)
    s1 = _lag_vec(F_hist, dt, 0.075)
    s2 = _lag_vec(F_hist, dt, 0.24)
    t0 = _lag_vec(F_hist, dt, 0.030)
    t1 = _lag_vec(t0, dt, 0.030)
    t2 = _lag_vec(t1, dt, 0.030)

    s_idx = np.asarray(sample_indices, dtype=np.intp)
    H_samp = np.concatenate([s0[s_idx], s1[s_idx], s2[s_idx], t2[s_idx]], axis=1)
    cap_mm = arrs["cap_mm"]
    hist_add = 0.001 * np.clip(H_samp @ arrs["W_hist"].T, -cap_mm, cap_mm)

    Z_s = Z_all[s_idx]
    P_s = P[s_idx]
    bend_lim = arrs["bend_lim"]
    bent = Z_s / np.sqrt(1.0 + (Z_s / bend_lim) ** 2)
    quad_cols = [bent[:, i] * bent[:, j] for i in range(5) for j in range(i, 5)]
    if is_ref:
        F_read = np.column_stack([Z_s, P_s, *quad_cols])
    else:
        assert Force_all is not None
        V_s = V_all[s_idx]
        Force_s = Force_all[s_idx]
        F_read = np.column_stack(
            [
                Z_s,
                P_s,
                *quad_cols,
                P_s * np.abs(P_s),
                P_s * P_s,
                V_s / np.sqrt(1.0 + (V_s / 0.9) ** 2),
                Force_s / np.sqrt(1.0 + (Force_s / 23.0) ** 2),
            ]
        )

    m_cnt = len(s_idx)
    out = np.empty((m_cnt, 57), dtype=np.float64)
    for i_pt, (W_pt, cap_pt) in enumerate(zip(arrs["pt_weights"], arrs["pt_limits"])):
        d_pt = F_read @ W_pt.T
        sz = np.sqrt(np.sum(d_pt * d_pt, axis=1))
        over = sz > cap_pt
        if np.any(over):
            sz_o = sz[over]
            scale_o = (cap_pt + 0.5 * cap_pt * (1.0 - np.exp(-(sz_o - cap_pt) / (0.5 * cap_pt)))) / sz_o
            d_pt[over] *= scale_o[:, None]
        out[:, 3 * i_pt : 3 * i_pt + 3] = d_pt

    r4 = arrs["r4"]
    if r4 is not None:
        X4 = np.column_stack([P, D[:, 0], D[:, 1] + GRAVITY, D[:, 2], D[:, 6] * 0.1, D[:, 7] * 0.1, D[:, 8] * 0.1])
        E_raw = np.sum(X4[:, 1:] ** 2, axis=1) + r4["arm_weight"] * (P * P)
        Q_all = _lag_vec(E_raw[:, None], dt, 0.13)[:, 0]
        taus = r4["taus"]
        L0 = _lag_vec(X4, dt, taus[0])[s_idx]
        L1 = _lag_vec(X4, dt, taus[1])[s_idx]
        L2 = _lag_vec(X4, dt, taus[2])[s_idx]
        Q_s = Q_all[s_idx]
        q_pos = np.maximum(0.0, Q_s)
        gate = 1.0 / (1.0 + q_pos / (r4["level"] ** 2))
        arm4 = np.column_stack([L0[:, 0], L1[:, 0], L2[:, 0], P_s - L0[:, 0]])
        f_mem = np.column_stack(
            [
                arm4,
                L0[:, 0] * np.abs(L0[:, 0]),
                L1[:, 0] * np.abs(L1[:, 0]),
                L2[:, 0] * np.abs(L2[:, 0]),
                L0[:, 0] ** 2,
                L1[:, 0] ** 2,
                L2[:, 0] ** 2,
                gate[:, None] * arm4,
                (gate * 0.1)[:, None] * L0[:, 1:],
                (gate * 0.1)[:, None] * L1[:, 1:],
            ]
        )
        xyz_base = out.copy()
        out = xyz_base + 0.001 * (f_mem @ r4["W_mem"].T)

        wt_v = 1.0 / (1.0 + (q_pos / (r4["vertical_level"] ** 2)) ** 2)
        ys_idx = np.arange(1, 57, 3)
        out[:, ys_idx] += wt_v[:, None] * ((1.0 + r4["vertical"][None, :]) * xyz_base[:, ys_idx] - out[:, ys_idx])

        V_s = V_all[s_idx]
        f_st = np.column_stack(
            [
                _sat(Z_s / 0.009),
                _sat(V_s / 0.28),
                P_s,
                L0[:, 0],
                L1[:, 0],
                L2[:, 0],
                np.abs(P_s) * P_s,
                P_s * P_s,
                0.1 * L0[:, 1:],
                0.1 * L1[:, 1:],
            ]
        )
        out = out + 0.001 * (f_st @ r4["W_st"].T)
        ratio = 1.0 - r4["soften"] / (1.0 + (Q_s / 16.0) ** 2)
        out[:, ys_idx] *= ratio[:, None]

    out += hist_add
    if sign < 0.0:
        out[:, 0::3] *= -1.0

    return [{k: (row[3 * i], row[3 * i + 1], row[3 * i + 2]) for i, k in enumerate(points)} for row in out.tolist()]


def _step_dual_from_drives(
    drives: list[list[float]],
    positions: list[tuple[float, float, float]],
    arms: list[float],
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
    # Preserve exact float dt for fractional FPS clips (e.g., 23.976 / 29.97 fps)
    dt = 1.0 / float(sim_fps)
    sim_fps_int = int(round(float(sim_fps)))
    points = natupy.POINTS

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

    def _run_one_side(side_name: str):
        if not bucket_weights:
            # 0 mL: borrow 100 mL rest frame geometry for ROI anchoring, with exact 0.0 displacement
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
        # Normalize rest-geometry weights so sub-100 mL linear scaling preserves valid anatomical rest coordinates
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
                full_sim = [m.step(dt, d, arm=a) for d, a in zip(drives, arms)]
                per_model_sampled.append([full_sim[s_idx] for s_idx in sample_indices])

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

    rest_L, disps_L = _run_one_side("L")
    if is_symmetric_lr and _can_use_fast_natupy_step(
        natupy,
        natupy.SwayModel(
            bucket_weights[0][0] if bucket_weights else MIN_OFFICIAL_VOLUME_ML,
            condition,
            adult=True,
            side="R",
            softness=softness,
            damping=damping,
        ),
    ):
        rest_R = {pt: (-xyz[0], xyz[1], xyz[2]) for pt, xyz in rest_L.items()}
        disps_R = [{pt: (-xyz[0], xyz[1], xyz[2]) for pt, xyz in fr.items()} for fr in disps_L]
    else:
        rest_R, disps_R = _run_one_side("R")

    rest_primary = rest_L if side == "L" else rest_R
    disps_primary = disps_L if side == "L" else disps_R

    thorax_x_mm = np.array([positions[s_idx][0] * 1000.0 for s_idx in sample_indices], dtype=np.float64)
    thorax_y_mm = np.array([positions[s_idx][1] * 1000.0 for s_idx in sample_indices], dtype=np.float64)
    thorax_z_mm = np.array([positions[s_idx][2] * 1000.0 for s_idx in sample_indices], dtype=np.float64)
    drives_sampled = [drives[s_idx] for s_idx in sample_indices]

    metrics = _compute_metrics(
        volume_ml=volume_ml,
        condition=condition,
        softness=softness,
        damping=damping,
        fps=fps,
        sim_fps=sim_fps_int,
        activity=activity,
        exact_fem_bucket=is_exact,
        bucket_weights=bucket_weights,
        thorax_y_mm=thorax_y_mm,
        displacements=disps_primary,
        drives_sampled=drives_sampled,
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
        bucket_weights=bucket_weights,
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
    positions: list[tuple[float, float, float]],
    rotations: list[tuple[tuple[float, float, float], ...]],
    arms: list[float],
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
    drives = natupy.drive_from_poses(positions, rotations, fps=sim_fps, loop=False)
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
    positions, rotations, arms, sample_indices = build_activity_trajectory(
        activity=activity,
        frames=frames,
        fps=fps,
        sim_fps=sim_fps,
        warmup_s=2.0,
        frequency_hz=frequency_hz,
        amplitude_scale=amplitude_scale,
    )
    res = _run_natupy_drives(
        positions=positions,
        rotations=rotations,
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
        sim_fps=max(60, int(sim_fps)),
        activity=activity,
    )
    res.frequency_hz = float(frequency_hz)
    res.amplitude_scale = float(amplitude_scale)
    return res


def _c1_preroll_pad(arr: np.ndarray, pad_frames: int) -> np.ndarray:
    """C2-smooth warmup pre-roll from rest into frame 0 (damped linear tangent + quintic ramp).

    Matches position and initial velocity at t=0 with zero reflected curvature (a(0-) = 0),
    preventing fake reflected acceleration peaks from whipping the breast at frame 0.
    """
    n = len(arr)
    if n < 2 or pad_frames <= 0:
        return np.concatenate([np.full(max(0, pad_frames), arr[0], dtype=np.float64), arr])
    if n >= 3:
        v0 = -1.5 * float(arr[0]) + 2.0 * float(arr[1]) - 0.5 * float(arr[2])
    else:
        v0 = float(arr[1] - arr[0])
    dt_back = np.arange(pad_frames, 0, -1, dtype=np.float64)
    u = np.linspace(0.0, 1.0, pad_frames, dtype=np.float64)
    ramp = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
    tau = max(3.0, 0.35 * float(pad_frames))
    pre = float(arr[0]) - v0 * dt_back * np.exp(-0.5 * (dt_back / tau) ** 2) * ramp
    return np.concatenate([pre, arr])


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
) -> MotionSimulationResult:
    """Simulate BOTH side='L' and side='R' from a per-shot 3D world thorax trajectory (tx, ty, tz) + yaw(t).

    - World frame: +X = screen right, +Y = screen up, +Z = toward camera (metres).
    - Keeps omega_y = alpha_y = 0 (identity rotation in drive_from_poses), then rotates
      drive[0:3] from world into the 3D thorax frame via R(yaw)^T so horizontal motion in
      side profile (yaw ≈ +-90 deg) projects into fore-aft drive[2], NOT lateral drive[0].
    - Applies C2 soft-knee acceleration limiter on drive[0:3] (exact linear up to 0.8 * max_a,
      smoothly approaching max_a = 3.2G above; zero global clip crush).
    - Prepends a C1 odd-reflection + cosine-ramp 1.0s pre-roll per shot and preserves exact float dt
      for fractional FPS clips (e.g. 23.976 / 29.97).
    """
    natupy = _import_natupy()
    tx = np.asarray(thorax_x_m, dtype=np.float64).ravel().copy()
    ty = np.asarray(thorax_y_m, dtype=np.float64).ravel().copy()
    n = len(ty)
    if n < 3 or len(tx) != n:
        raise ValueError(f"Thorax track needs >= 3 matching frames (got {len(tx)}, {len(ty)}).")
    if thorax_z_m is None:
        tz = np.zeros(n, dtype=np.float64)
    else:
        tz = np.asarray(thorax_z_m, dtype=np.float64).ravel().copy()
        if len(tz) != n:
            raise ValueError(f"thorax_z_m length mismatch (expected {n}, got {len(tz)}).")

    if np.ndim(yaw_rad) == 0:
        yaw_arr = np.full(n, float(yaw_rad), dtype=np.float64)
    else:
        yaw_arr = np.asarray(yaw_rad, dtype=np.float64).ravel().copy()
        if len(yaw_arr) != n:
            raise ValueError(f"yaw_rad length mismatch (expected {n}, got {len(yaw_arr)}).")

    sim_fps = max(60, int(sim_fps))

    # Smooth tracked positions before second-derivative acceleration (cubic Savitzky-Golay preserves 2nd-derivative curvature)
    win = int(smooth_window)
    if win >= 5 and n >= win:
        if win % 2 == 0:
            win += 1
        win = min(win, n if n % 2 == 1 else n - 1)
        if win >= 5:
            poly = min(3, win - 2)
            tx = savgol_filter(tx, window_length=win, polyorder=poly)
            ty = savgol_filter(ty, window_length=win, polyorder=poly)
            tz = savgol_filter(tz, window_length=win, polyorder=poly)

    # C1 odd-reflection + cosine-ramp pre-roll per shot (default 1.0s)
    pad_frames = max(6, int(round(max(0.25, float(preroll_s)) * fps)))
    tx_pad = _c1_preroll_pad(tx, pad_frames)
    ty_pad = _c1_preroll_pad(ty, pad_frames)
    tz_pad = _c1_preroll_pad(tz, pad_frames)
    yaw_pad = np.concatenate([np.full(pad_frames, yaw_arr[0], dtype=np.float64), yaw_arr])

    t_in = np.arange(len(ty_pad), dtype=np.float64) / float(fps)
    total_s = t_in[-1]
    n_sim = max(int(math.ceil(total_s * sim_fps)) + 1, 16)
    t_sim = np.linspace(0.0, total_s, n_sim)

    sx = CubicSpline(t_in, tx_pad, bc_type="natural")(t_sim)
    sy = CubicSpline(t_in, ty_pad, bc_type="natural")(t_sim)
    sz = CubicSpline(t_in, tz_pad, bc_type="natural")(t_sim)
    syaw = np.interp(t_sim, t_in, yaw_pad)

    eye3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    positions = [(float(sx[i]), float(sy[i]), float(sz[i])) for i in range(n_sim)]
    rotations = [eye3] * n_sim  # v0.2 keeps omega_y = alpha_y = 0
    arms = [0.0] * n_sim

    # Exact dt corresponding to linspace(0, total_s, n_sim)
    eff_sim_fps = (n_sim - 1) / max(total_s, 1e-6)
    drives_world = natupy.drive_from_poses(positions, rotations, fps=eff_sim_fps, loop=False)

    # Rotate drive[0:3] into 3D thorax frame via R(yaw)^T and apply soft-knee limiter
    drives_body: list[list[float]] = []
    for i, dw in enumerate(drives_world):
        fx_b, fy_b, fz_b = rotate_world_drive_to_thorax(dw[0], dw[1], dw[2], float(syaw[i]))
        fx_l, fy_l, fz_l = soft_knee_limit_drive_vec(fx_b, fy_b, fz_b, max_accel_g=max_accel_g, knee_ratio=0.8)
        drives_body.append([fx_l, fy_l, fz_l, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    t_start = pad_frames / float(fps)
    sample_indices = [
        min(n_sim - 1, int(round((t_start + f / float(fps)) * (n_sim - 1) / max(total_s, 1e-6))))
        for f in range(n)
    ]

    return _step_dual_from_drives(
        drives=drives_body,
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
