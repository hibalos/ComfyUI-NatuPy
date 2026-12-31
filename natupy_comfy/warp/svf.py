"""Diffeomorphic Stationary Velocity Field (SVF) integration via scaling-and-squaring and strain metrics."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import cv2
import numpy as np

_GRID_MESH_LOCK = threading.Lock()
_GRID_MESH_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
_GRID_MESH_CACHE_MAX = 32


@dataclass
class SVFMetrics:
    """Coarse-grid diffeomorphism and strain diagnostics for an integrated SVF field."""

    min_det_j: float = 1.0
    max_det_j: float = 1.0
    min_singular_value: float = 1.0
    max_singular_value: float = 1.0
    peak_strain_ratio: float = 1.0
    svf_scale: float = 1.0
    strain_clamped: bool = False
    d_over_l_ratio: float = 0.0


def _grad_step_2d(arr: np.ndarray, step_v: float, step_u: float) -> tuple[np.ndarray, np.ndarray]:
    """Central + 1-sided edge finite differences matching np.gradient(arr, step_v, step_u)."""
    a = np.asarray(arr, dtype=np.float64)
    gh, gw = a.shape[:2]
    gy = np.zeros((gh, gw), dtype=np.float64)
    gx = np.zeros((gh, gw), dtype=np.float64)
    if gh >= 2:
        inv_v = 1.0 / max(float(step_v), 1e-6)
        gy[0, :] = (a[1, :] - a[0, :]) * inv_v
        gy[-1, :] = (a[-1, :] - a[-2, :]) * inv_v
        if gh >= 3:
            gy[1:-1, :] = (a[2:, :] - a[:-2, :]) * (0.5 * inv_v)
    if gw >= 2:
        inv_u = 1.0 / max(float(step_u), 1e-6)
        gx[:, 0] = (a[:, 1] - a[:, 0]) * inv_u
        gx[:, -1] = (a[:, -1] - a[:, -2]) * inv_u
        if gw >= 3:
            gx[:, 1:-1] = (a[:, 2:] - a[:, :-2]) * (0.5 * inv_u)
    return (gy, gx)


def _get_grid_mesh(gh: int, gw: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cached float32 index meshgrid (gx, gy) for cv2.remap scaling-and-squaring."""
    key = (int(gh), int(gw))
    with _GRID_MESH_LOCK:
        cached = _GRID_MESH_CACHE.get(key)
        if cached is not None:
            return cached
        gx, gy = np.meshgrid(np.arange(gw, dtype=np.float32), np.arange(gh, dtype=np.float32))
        if len(_GRID_MESH_CACHE) >= _GRID_MESH_CACHE_MAX:
            _GRID_MESH_CACHE.clear()
        _GRID_MESH_CACHE[key] = (gx, gy)
        return (gx, gy)


def compute_field_strain_maps(
    du_mm: np.ndarray,
    dv_mm: np.ndarray,
    step_u: float,
    step_v: float,
    *,
    char_len_mm: float = 128.0,
) -> tuple[np.ndarray, np.ndarray, SVFMetrics]:
    """Compute per-cell |log det J|, directional strain ratio s_max / s_min, and summary SVFMetrics.

    Uses the inverse-remap Jacobian J = I - D(du, dv) corresponding to map(x) = x - disp(x).
    """
    du = np.asarray(du_mm, dtype=np.float64)
    dv = np.asarray(dv_mm, dtype=np.float64)
    gh, gw = du.shape[:2]
    if gh == 0 or gw == 0:
        return (
            np.zeros((gh, gw), dtype=np.float32),
            np.ones((gh, gw), dtype=np.float32),
            SVFMetrics(),
        )
    if not (np.isfinite(du).all() and np.isfinite(dv).all()):
        return (
            np.zeros((gh, gw), dtype=np.float32),
            np.ones((gh, gw), dtype=np.float32),
            SVFMetrics(),
        )

    ddu_dv, ddu_du = _grad_step_2d(du, step_v, step_u)
    ddv_dv, ddv_du = _grad_step_2d(dv, step_v, step_u)

    j00 = 1.0 - ddu_du
    j01 = -ddu_dv
    j10 = -ddv_du
    j11 = 1.0 - ddv_dv

    det_j = j00 * j11 - j01 * j10
    p1 = np.hypot(j00 + j11, j01 - j10)
    p2 = np.hypot(j00 - j11, j01 + j10)
    s_max = 0.5 * (p1 + p2)
    s_min = 0.5 * np.abs(p1 - p2)

    abs_log_det_j = np.abs(np.log(np.clip(det_j, 1e-4, 1e4))).astype(np.float32)
    strain_ratio_f64 = s_max / np.maximum(s_min, 1e-4)
    strain_ratio = strain_ratio_f64.astype(np.float32)

    max_disp_mm = float(np.max(np.hypot(du, dv)))
    d_over_l = max_disp_mm / max(float(char_len_mm), 1.0)

    metrics = SVFMetrics(
        min_det_j=float(np.min(det_j)),
        max_det_j=float(np.max(det_j)),
        min_singular_value=float(np.min(s_min)),
        max_singular_value=float(np.max(s_max)),
        peak_strain_ratio=float(np.max(strain_ratio_f64)),
        svf_scale=1.0,
        strain_clamped=False,
        d_over_l_ratio=d_over_l,
    )
    return (abs_log_det_j, strain_ratio, metrics)


def integrate_svf(
    vx_mm: np.ndarray,
    vy_mm: np.ndarray,
    step_u: float,
    step_v: float,
    *,
    direction: float = -1.0,
    n_steps: int = 6,
    grad_knee: float = 1.40,
    grad_ceil: float = 2.30,
    div_knee: float = 0.75,
    div_ceil: float = 1.24,
    char_len_mm: float = 128.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, SVFMetrics]:
    """Integrate a 2D stationary velocity field via scaling-and-squaring with C2 strain/divergence soft-knee.

    Sign convention matching cv2.remap (map_x = x - du_px, map_y = y - dv_px):
    - direction = -1.0 (phi^-1 = exp(-v)): u = exp(-v) - id, returns du = -u[..., 0], dv = -u[..., 1].
    - direction = +1.0 (phi    = exp(+v)): u = exp(+v) - id, returns du = +u[..., 0], dv = +u[..., 1].
    """
    vx_in = np.asarray(vx_mm, dtype=np.float64)
    vy_in = np.asarray(vy_mm, dtype=np.float64)
    gh, gw = vx_in.shape[:2]

    def _zero_result() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, SVFMetrics]:
        return (
            np.zeros((gh, gw), dtype=np.float32),
            np.zeros((gh, gw), dtype=np.float32),
            np.zeros((gh, gw), dtype=np.float32),
            np.ones((gh, gw), dtype=np.float32),
            SVFMetrics(),
        )

    if gh == 0 or gw == 0 or vx_in.shape != vy_in.shape:
        return _zero_result()
    dir_f = float(direction)
    if not (math.isfinite(dir_f) and abs(dir_f) >= 1e-12):
        return _zero_result()
    if not (np.isfinite(vx_in).all() and np.isfinite(vy_in).all()):
        return _zero_result()

    peak_v = max(float(np.max(np.abs(vx_in))), float(np.max(np.abs(vy_in))))
    if peak_v < 1e-7:
        return _zero_result()

    vx = vx_in.copy()
    vy = vy_in.copy()

    # Zero-border safety on outer 2 cells so scaling-and-squaring stays strictly inside the domain.
    if gh >= 4 and gw >= 4:
        vx[:2, :] = 0.0
        vx[-2:, :] = 0.0
        vx[:, :2] = 0.0
        vx[:, -2:] = 0.0
        vy[:2, :] = 0.0
        vy[-2:, :] = 0.0
        vy[:, :2] = 0.0
        vy[:, -2:] = 0.0
    else:
        vx[0, :] = 0.0
        vx[-1, :] = 0.0
        vx[:, 0] = 0.0
        vx[:, -1] = 0.0
        vy[0, :] = 0.0
        vy[-1, :] = 0.0
        vy[:, 0] = 0.0
        vy[:, -1] = 0.0

    peak_v_inner = max(float(np.max(np.abs(vx))), float(np.max(np.abs(vy))))
    if peak_v_inner < 1e-7:
        return _zero_result()

    # Pre-integration strictly-monotonic global C2 strain/divergence soft-knee limiter on Dv.
    dvx_dv, dvx_du = _grad_step_2d(vx, step_v, step_u)
    dvy_dv, dvy_du = _grad_step_2d(vy, step_v, step_u)
    p1 = np.hypot(dvx_du + dvy_dv, dvx_dv - dvy_du)
    p2 = np.hypot(dvx_du - dvy_dv, dvx_dv + dvy_du)
    abs_dir = abs(dir_f)
    sv_max = float(0.5 * np.max(p1 + p2)) * abs_dir
    max_abs_div = float(np.max(np.abs(dvx_du + dvy_dv))) * abs_dir

    r_g = sv_max / max(float(grad_knee), 1e-6)
    r_d = max_abs_div / max(float(div_knee), 1e-6)
    r_peak = max(r_g, r_d)
    if r_peak > 0.0:
        r_comb = r_peak * (((r_g / r_peak) ** 6 + (r_d / r_peak) ** 6) ** (1.0 / 6.0))
    else:
        r_comb = 0.0

    svf_scale = 1.0
    strain_clamped = False
    if r_comb > 1.0:
        ceil_r = min(
            float(grad_ceil) / max(float(grad_knee), 1e-6),
            float(div_ceil) / max(float(div_knee), 1e-6),
        )
        hr = max(ceil_r - 1.0, 1e-6)
        u_excess = r_comb - 1.0
        r_lim = 1.0 + hr * (u_excess / math.hypot(hr, u_excess))
        svf_scale = r_lim / r_comb
        vx *= svf_scale
        vy *= svf_scale
        strain_clamped = True

    # Scaling-and-squaring in float32 with 2-channel cv2.remap (OpenCV 4 & 5 compatible).
    n_sq = max(0, int(n_steps))
    dt = np.float32(dir_f / float(1 << n_sq))
    u_2ch = np.empty((gh, gw, 2), dtype=np.float32)
    u_2ch[..., 0] = vx.astype(np.float32) * dt
    u_2ch[..., 1] = vy.astype(np.float32) * dt

    if n_sq > 0:
        gx, gy = _get_grid_mesh(gh, gw)
        inv_su = np.float32(1.0 / max(float(step_u), 1e-6))
        inv_sv = np.float32(1.0 / max(float(step_v), 1e-6))
        map_x = np.empty((gh, gw), dtype=np.float32)
        map_y = np.empty((gh, gw), dtype=np.float32)
        for _ in range(n_sq):
            np.multiply(u_2ch[..., 0], inv_su, out=map_x)
            np.add(map_x, gx, out=map_x)
            np.multiply(u_2ch[..., 1], inv_sv, out=map_y)
            np.add(map_y, gy, out=map_y)
            warped = cv2.remap(
                u_2ch,
                map_x,
                map_y,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
            np.add(u_2ch, warped, out=u_2ch)

    if dir_f < 0.0:
        du_mm = (-u_2ch[..., 0]).copy()
        dv_mm = (-u_2ch[..., 1]).copy()
        abs_log_det_j, strain_ratio, metrics = compute_field_strain_maps(
            du_mm,
            dv_mm,
            step_u,
            step_v,
            char_len_mm=char_len_mm,
        )
    else:
        du_mm = u_2ch[..., 0].copy()
        dv_mm = u_2ch[..., 1].copy()
        abs_log_det_j, strain_ratio, metrics = compute_field_strain_maps(
            -du_mm,
            -dv_mm,
            step_u,
            step_v,
            char_len_mm=char_len_mm,
        )

    metrics.svf_scale = float(svf_scale)
    metrics.strain_clamped = bool(strain_clamped)
    return (du_mm, dv_mm, abs_log_det_j, strain_ratio, metrics)
