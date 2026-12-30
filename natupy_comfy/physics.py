"""NatuPy simulation engine wrapper, mL interpolation, activity drivers, and OpenCV waveform plot."""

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
from scipy.signal import savgol_filter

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
MIN_VOLUME_ML: float = OFFICIAL_VOLUMES_ML[0]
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


def _import_natupy():
    """Import natupy, honoring optional NATUPY_SRC env var for local development."""
    try:
        import natupy  # type: ignore

        return natupy
    except ImportError:
        src = os.environ.get("NATUPY_SRC", "").strip()
        if src and os.path.isdir(src) and src not in sys.path:
            sys.path.insert(0, src)
            try:
                import natupy  # type: ignore

                return natupy
            except ImportError:
                pass
        raise ImportError(
            "NatuPy is not installed. Install it via:\n"
            "  pip install git+https://github.com/mino-minomushi/NatuPy.git"
        ) from None


def resolve_volume_weights(
    volume_ml: float,
    volume_mode: str = "interpolate",
) -> tuple[list[tuple[float, float]], bool]:
    """Resolve an arbitrary volume_ml in [100, 984.55] to official NatuPy buckets.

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
        nearest = min(OFFICIAL_VOLUMES_ML, key=lambda x: abs(x - v))
        return [(nearest, 1.0)], False

    if volume_mode != "interpolate":
        raise ValueError(f"Unknown volume_mode={volume_mode!r}; expected 'interpolate', 'nearest', or 'strict'.")

    # Find bracketing buckets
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
            # Stride cycle: vertical impact at 2x stride (freq Hz), lateral + arm swing at freq/2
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
    """Container passed between NatuPy ComfyUI nodes (NATUPY_MOTION type)."""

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

    def to_metrics_json(self) -> str:
        return json.dumps(self.metrics, indent=2, ensure_ascii=False)

    def summary_text(self) -> str:
        m = self.metrics
        bucket_note = "exact FEM bucket" if self.exact_fem_bucket else f"interpolated {self.bucket_weights}"
        tune_note = "FEM-standard (1.0/1.0)" if self.fem_standard_tuning else f"visual-tuning (s={self.softness:.2f}, d={self.damping:.2f})"
        lines = [
            f"NatuPy {self.volume_ml:g} mL | cond={self.condition} | activity={self.activity} | {self.frames}f @ {self.fps:g}fps (sim {self.sim_fps}Hz)",
            f"Model: {bucket_note} | {tune_note}",
            f"Thorax p2p: {m['thorax_y_p2p_mm']:.1f} mm ({m['effective_g_min']:.2f}G..{m['effective_g_max']:.2f}G)",
            f"N3 dY p2p: {m['n3_dy_p2p_mm']:.1f} mm (down {m['n3_dy_down_mm']:.1f} / up {m['n3_dy_up_mm']:.1f}, ratio {m['n3_down_up_ratio']:.2f}x) | dZ p2p: {m['n3_dz_p2p_mm']:.1f} mm",
            f"B3/U3 ratio: {m['b3_over_u3_ratio']:.2f}x (B3={m['b3_dy_p2p_mm']:.1f} mm, U3={m['u3_dy_p2p_mm']:.1f} mm) | lag: {m['phase_lag_ms']:+.1f} ms",
        ]
        if self.condition == "sports":
            lines.append("Note: NatuPy README notes 'sports' tends to under-predict sway during vigorous running.")
        return "\n".join(lines)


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

    eff_g = np.array([abs(dr[1]) / 9.80665 for dr in drives_sampled], dtype=np.float64)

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
        # Parabolic sub-frame refinement when neighbors exist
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
        "exact_fem_bucket": bool(exact_fem_bucket),
        "bucket_weights": [[round(b, 2), round(w, 4)] for b, w in bucket_weights],
        "fem_standard_tuning": bool(abs(softness - 1.0) < 1e-6 and abs(damping - 1.0) < 1e-6),
        "thorax_y_p2p_mm": round(float(np.ptp(thorax_y_mm)), 2),
        "effective_g_min": round(float(np.min(eff_g)), 3),
        "effective_g_max": round(float(np.max(eff_g)), 3),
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
    if confirm_adult_character is not True:
        raise natupy.NotAdultError(
            "confirm_adult_character must be True (NatuPy is for adult bodies only)."
        )
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS} (got {condition!r}).")
    softness = float(softness)
    damping = float(damping)
    if not (1.0 <= softness <= 2.0):
        raise ValueError(f"softness must be within 1.0..2.0 (got {softness!r}).")
    if not (0.25 <= damping <= 1.0):
        raise ValueError(f"damping must be within 0.25..1.0 (got {damping!r}).")

    bucket_weights, is_exact = resolve_volume_weights(volume_ml, volume_mode=volume_mode)
    drives = natupy.drive_from_poses(positions, rotations, fps=sim_fps, loop=False)

    dt = 1.0 / float(sim_fps)
    models = [
        (
            natupy.SwayModel(
                b_ml,
                condition,
                adult=True,
                side=side,
                softness=softness,
                damping=damping,
            ),
            weight,
        )
        for b_ml, weight in bucket_weights
    ]

    # Blend rest points across buckets
    points = natupy.POINTS
    rest_blended: dict[str, tuple[float, float, float]] = {}
    for pt in points:
        rx = sum(w * m.rest[pt][0] for m, w in models)
        ry = sum(w * m.rest[pt][1] for m, w in models)
        rz = sum(w * m.rest[pt][2] for m, w in models)
        rest_blended[pt] = (rx, ry, rz)

    # Step all bucket models together
    per_model_sim = [
        [m.step(dt, d, arm=a) for d, a in zip(drives, arms)]
        for m, _ in models
    ]

    displacements: list[dict[str, tuple[float, float, float]]] = []
    thorax_x_mm = np.zeros(len(sample_indices), dtype=np.float64)
    thorax_y_mm = np.zeros(len(sample_indices), dtype=np.float64)
    drives_sampled: list[list[float]] = []

    for out_i, s_idx in enumerate(sample_indices):
        thorax_x_mm[out_i] = positions[s_idx][0] * 1000.0
        thorax_y_mm[out_i] = positions[s_idx][1] * 1000.0
        drives_sampled.append(drives[s_idx])
        blended_frame: dict[str, tuple[float, float, float]] = {}
        for pt in points:
            dx = sum(w * sim_list[s_idx][pt][0] for sim_list, (_, w) in zip(per_model_sim, models))
            dy = sum(w * sim_list[s_idx][pt][1] for sim_list, (_, w) in zip(per_model_sim, models))
            dz = sum(w * sim_list[s_idx][pt][2] for sim_list, (_, w) in zip(per_model_sim, models))
            blended_frame[pt] = (dx, dy, dz)
        displacements.append(blended_frame)

    metrics = _compute_metrics(
        volume_ml=volume_ml,
        condition=condition,
        softness=softness,
        damping=damping,
        fps=fps,
        sim_fps=sim_fps,
        activity=activity,
        exact_fem_bucket=is_exact,
        bucket_weights=bucket_weights,
        thorax_y_mm=thorax_y_mm,
        displacements=displacements,
        drives_sampled=drives_sampled,
    )

    return MotionSimulationResult(
        volume_ml=float(volume_ml),
        condition=condition,
        side=side,
        softness=softness,
        damping=damping,
        fps=float(fps),
        sim_fps=int(sim_fps),
        frames=len(sample_indices),
        activity=activity,
        exact_fem_bucket=is_exact,
        bucket_weights=bucket_weights,
        fem_standard_tuning=bool(abs(softness - 1.0) < 1e-6 and abs(damping - 1.0) < 1e-6),
        rest=rest_blended,
        thorax_x_mm=thorax_x_mm,
        thorax_y_mm=thorax_y_mm,
        displacements=displacements,
        metrics=metrics,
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
    """Run NatuPy physics on a synthetic periodic activity trajectory."""
    positions, rotations, arms, sample_indices = build_activity_trajectory(
        activity=activity,
        frames=frames,
        fps=fps,
        sim_fps=sim_fps,
        warmup_s=2.0,
        frequency_hz=frequency_hz,
        amplitude_scale=amplitude_scale,
    )
    return _run_natupy_drives(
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
    max_accel_g: float = 2.8,
) -> MotionSimulationResult:
    """Run NatuPy physics driven directly by a tracked video thorax trajectory (metres, y up)."""
    tx = np.asarray(thorax_x_m, dtype=np.float64).ravel()
    ty = np.asarray(thorax_y_m, dtype=np.float64).ravel()
    n = len(ty)
    if n < 3 or len(tx) != n:
        raise ValueError(f"Thorax track needs >= 3 matching frames (got {len(tx)}, {len(ty)}).")

    sim_fps = max(60, int(sim_fps))
    # Smooth tracked positions before second-derivative acceleration (per NatuPy README)
    win = int(smooth_window)
    if win >= 5 and n >= win:
        if win % 2 == 0:
            win += 1
        win = min(win, n if n % 2 == 1 else n - 1)
        if win >= 5:
            tx = savgol_filter(tx, window_length=win, polyorder=2)
            ty = savgol_filter(ty, window_length=win, polyorder=2)

    # C1/C2-smooth warmup ramp from rest into frame 0 (avoids velocity-cusp acceleration spikes at f=0)
    pad_frames = max(6, int(round(1.0 * fps)))
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, pad_frames)))
    # Odd reflection smoothly tapered from stationary origin so position AND slope match at f=0
    ref_n = min(n - 1, pad_frames)
    if ref_n >= 2:
        rx_raw = 2.0 * tx[0] - tx[ref_n:0:-1]
        ry_raw = 2.0 * ty[0] - ty[ref_n:0:-1]
        if len(rx_raw) < pad_frames:
            extra = pad_frames - len(rx_raw)
            rx_raw = np.concatenate([np.full(extra, rx_raw[0]), rx_raw])
            ry_raw = np.concatenate([np.full(extra, ry_raw[0]), ry_raw])
        tx_pad = np.concatenate([tx[0] + ramp * (rx_raw - tx[0]), tx])
        ty_pad = np.concatenate([ty[0] + ramp * (ry_raw - ty[0]), ty])
    else:
        tx_pad = np.concatenate([np.full(pad_frames, tx[0]), tx])
        ty_pad = np.concatenate([np.full(pad_frames, ty[0]), ty])

    t_in = np.arange(len(ty_pad), dtype=np.float64) / float(fps)

    # Upsample to >=60 Hz using cubic spline
    total_s = t_in[-1]
    n_sim = max(int(math.ceil(total_s * sim_fps)) + 1, 16)
    t_sim = np.linspace(0.0, total_s, n_sim)
    cs_x = CubicSpline(t_in, tx_pad, bc_type="natural")
    cs_y = CubicSpline(t_in, ty_pad, bc_type="natural")
    sx = cs_x(t_sim)
    sy = cs_y(t_sim)

    # Guard against tracking noise spikes exceeding NatuPy's validated physical impact envelope
    dt = total_s / max(n_sim - 1, 1)
    max_a = max(0.5, float(max_accel_g)) * 9.80665
    if n_sim >= 5 and dt > 0:
        ay = np.gradient(np.gradient(sy, dt), dt)
        peak_a = float(np.max(np.abs(ay)))
        if peak_a > max_a:
            scale_down = max_a / peak_a
            sy = float(np.mean(sy)) + (sy - float(np.mean(sy))) * scale_down
        ax = np.gradient(np.gradient(sx, dt), dt)
        peak_ax = float(np.max(np.abs(ax)))
        if peak_ax > max_a:
            sx = float(np.mean(sx)) + (sx - float(np.mean(sx))) * (max_a / peak_ax)

    eye3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    positions = [(float(sx[i]), float(sy[i]), 0.0) for i in range(n_sim)]
    rotations = [eye3] * n_sim
    arms = [0.0] * n_sim

    t_start = pad_frames / float(fps)
    sample_indices = [
        min(n_sim - 1, int(round((t_start + f / float(fps)) * (n_sim - 1) / max(total_s, 1e-6))))
        for f in range(n)
    ]

    return _run_natupy_drives(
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
        sim_fps=sim_fps,
        activity="tracked_video",
    )


def render_motion_plot(sim: MotionSimulationResult, width: int = 960, height: int = 540) -> np.ndarray:
    """Render a clean 3-panel OpenCV RGB waveform diagnostic image (H, W, 3) uint8."""
    img = np.full((height, width, 3), (20, 22, 28), dtype=np.uint8)
    m = sim.metrics

    # Header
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

        # Zero line
        if lo <= 0.0 <= hi:
            zy = int(round(py1 - 8 - (0.0 - lo) / (hi - lo) * (panel_h - 32)))
            cv2.line(img, (px0 + 1, zy), (px1 - 1, zy), (75, 82, 98), 1)

        # Y axis min/max labels
        cv2.putText(img, f"{hi:+.0f}", (10, py0 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (150, 160, 178), 1, cv2.LINE_AA)
        cv2.putText(img, f"{lo:+.0f}", (10, py1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (150, 160, 178), 1, cv2.LINE_AA)

        # Legend
        lx = px1 - 10
        for _, col_rgb, lbl in reversed(series_list):
            (tw, _), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
            lx -= tw + 24
            cv2.line(img, (lx, py0 + 14), (lx + 14, py0 + 14), col_rgb, 2, cv2.LINE_AA)
            cv2.putText(img, lbl, (lx + 18, py0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 226, 236), 1, cv2.LINE_AA)

        # Plot curves (note: img is RGB so pass RGB directly!)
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
