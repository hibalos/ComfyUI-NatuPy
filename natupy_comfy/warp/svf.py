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
    """Central + 1-sided edge finite differences in float32 matching np.gradient(arr, step_v, step_u)."""
    a = np.asarray(arr, dtype=np.float32)
    gh, gw = a.shape[:2]
    gy = np.zeros((gh, gw), dtype=np.float32)
    gx = np.zeros((gh, gw), dtype=np.float32)
    if gh >= 2:
        inv_v = np.float32(1.0 / max(float(step_v), 1e-6))
        gy[0, :] = (a[1, :] - a[0, :]) * inv_v
        gy[-1, :] = (a[-1, :] - a[-2, :]) * inv_v
        if gh >= 3:
            gy[1:-1, :] = (a[2:, :] - a[:-2, :]) * np.float32(0.5 * float(inv_v))
    if gw >= 2:
        inv_u = np.float32(1.0 / max(float(step_u), 1e-6))
        gx[:, 0] = (a[:, 1] - a[:, 0]) * inv_u
        gx[:, -1] = (a[:, -1] - a[:, -2]) * inv_u
        if gw >= 3:
            gx[:, 1:-1] = (a[:, 2:] - a[:, :-2]) * np.float32(0.5 * float(inv_u))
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


def _array_finite_f32(arr: np.ndarray) -> bool:
    if arr.size == 0:
        return True
    return math.isfinite(float(arr.min())) and math.isfinite(float(arr.max()))


def _blur_3x3_interior(arr: np.ndarray) -> np.ndarray:
    """Separable [1, 2, 1] x [1, 2, 1] / 16 smoothing on interior [1:-1, 1:-1] in float32."""
    horiz = arr[:, :-2] + np.float32(2.0) * arr[:, 1:-1] + arr[:, 2:]
    return (horiz[:-2, :] + np.float32(2.0) * horiz[1:-1, :] + horiz[2:, :]) * np.float32(1.0 / 16.0)


def compute_field_strain_maps(
    du_mm: np.ndarray,
    dv_mm: np.ndarray,
    step_u: float,
    step_v: float,
    *,
    char_len_mm: float = 128.0,
) -> tuple[np.ndarray, np.ndarray, SVFMetrics]:
    """Compute per-cell |log det J|, directional strain ratio s_max / s_min, and summary SVFMetrics in float32.

    Uses the inverse-remap Jacobian J = I - D(du, dv) corresponding to map(x) = x - disp(x).
    """
    du = np.asarray(du_mm, dtype=np.float32)
    dv = np.asarray(dv_mm, dtype=np.float32)
    gh, gw = du.shape[:2]
    if gh == 0 or gw == 0:
        return (
            np.zeros((gh, gw), dtype=np.float32),
            np.ones((gh, gw), dtype=np.float32),
            SVFMetrics(),
        )
    if not (_array_finite_f32(du) and _array_finite_f32(dv)):
        return (
            np.zeros((gh, gw), dtype=np.float32),
            np.ones((gh, gw), dtype=np.float32),
            SVFMetrics(),
        )

    ddu_dv, ddu_du = _grad_step_2d(du, step_v, step_u)
    ddv_dv, ddv_du = _grad_step_2d(dv, step_v, step_u)

    one = np.float32(1.0)
    j00 = one - ddu_du
    j01 = -ddu_dv
    j10 = -ddv_du
    j11 = one - ddv_dv

    det_j = j00 * j11 - j01 * j10
    p1 = np.hypot(j00 + j11, j01 - j10)
    p2 = np.hypot(j00 - j11, j01 + j10)
    half = np.float32(0.5)
    s_max = half * (p1 + p2)
    s_min = half * np.abs(p1 - p2)

    abs_log_det_j = np.abs(np.log(np.clip(det_j, np.float32(1e-4), np.float32(1e4)))).astype(np.float32, copy=False)
    strain_ratio = (s_max / np.maximum(s_min, np.float32(1e-4))).astype(np.float32, copy=False)

    max_disp_mm = float(math.sqrt(max(0.0, float(np.max(du * du + dv * dv)))))
    d_over_l = max_disp_mm / max(float(char_len_mm), 1.0)

    metrics = SVFMetrics(
        min_det_j=float(det_j.min()),
        max_det_j=float(det_j.max()),
        min_singular_value=float(s_min.min()),
        max_singular_value=float(s_max.max()),
        peak_strain_ratio=float(strain_ratio.max()),
        svf_scale=1.0,
        strain_clamped=False,
        d_over_l_ratio=d_over_l,
    )
    return (abs_log_det_j, strain_ratio, metrics)


def _apply_smooth_border_taper(vx: np.ndarray, vy: np.ndarray) -> None:
    """Apply smooth 2-cell border taper in-place (exact 0.0 on outermost row/col, smooth ramp inward)."""
    gh, gw = vx.shape[:2]
    vx[0, :] = np.float32(0.0)
    vx[-1, :] = np.float32(0.0)
    vx[:, 0] = np.float32(0.0)
    vx[:, -1] = np.float32(0.0)
    vy[0, :] = np.float32(0.0)
    vy[-1, :] = np.float32(0.0)
    vy[:, 0] = np.float32(0.0)
    vy[:, -1] = np.float32(0.0)
    if gh >= 4 and gw >= 4:
        w1 = np.float32(0.25)
        vx[1, :] *= w1
        vx[-2, :] *= w1
        vx[:, 1] *= w1
        vx[:, -2] *= w1
        vy[1, :] *= w1
        vy[-2, :] *= w1
        vy[:, 1] *= w1
        vy[:, -2] *= w1
    if gh >= 6 and gw >= 6:
        w2 = np.float32(0.75)
        vx[2, :] *= w2
        vx[-3, :] *= w2
        vx[:, 2] *= w2
        vx[:, -3] *= w2
        vy[2, :] *= w2
        vy[-3, :] *= w2
        vy[:, 2] *= w2
        vy[:, -3] *= w2


def integrate_svf(
    vx_mm: np.ndarray,
    vy_mm: np.ndarray,
    step_u: float,
    step_v: float,
    *,
    direction: float = -1.0,
    n_steps: int = 6,
    grad_knee: float = 1.45,
    grad_ceil: float = 2.45,
    div_knee: float = 0.80,
    div_ceil: float = 1.34,
    div_exp_knee: float = 1.15,
    div_exp_ceil: float = 1.85,
    char_len_mm: float = 128.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, SVFMetrics]:
    """Integrate a 2D stationary velocity field via float32 scaling-and-squaring with localized diffusion and C2 soft-knee.

    Sign convention matching cv2.remap (map_x = x - du_px, map_y = y - dv_px):
    - direction = -1.0 (phi^-1 = exp(-v)): u = exp(-v) - id, returns du = -u[..., 0], dv = -u[..., 1].
    - direction = +1.0 (phi    = exp(+v)): u = exp(+v) - id, returns du = +u[..., 0], dv = +u[..., 1].
    """
    vx_in = np.asarray(vx_mm, dtype=np.float32)
    vy_in = np.asarray(vy_mm, dtype=np.float32)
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
    if not (_array_finite_f32(vx_in) and _array_finite_f32(vy_in)):
        return _zero_result()

    peak_v = max(
        abs(float(vx_in.min())),
        abs(float(vx_in.max())),
        abs(float(vy_in.min())),
        abs(float(vy_in.max())),
    )
    if peak_v < 1e-7:
        return _zero_result()

    vx = vx_in.copy()
    vy = vy_in.copy()
    _apply_smooth_border_taper(vx, vy)

    peak_v_inner = max(
        abs(float(vx.min())),
        abs(float(vx.max())),
        abs(float(vy.min())),
        abs(float(vy.max())),
    )
    if peak_v_inner < 1e-7:
        return _zero_result()

    abs_dir_f32 = np.float32(abs(dir_f))
    dir_f32 = np.float32(dir_f)
    inv_grad_knee = np.float32(1.0 / max(float(grad_knee), 1e-6))
    inv_div_knee = np.float32(1.0 / max(float(div_knee), 1e-6))
    inv_div_exp_knee = np.float32(1.0 / max(float(div_exp_knee), 1e-6))
    zero_f32 = np.float32(0.0)
    half_f32 = np.float32(0.5)

    def _compute_strain_maps(
        cur_vx: np.ndarray, cur_vy: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        dvx_dv, dvx_du = _grad_step_2d(cur_vx, step_v, step_u)
        dvy_dv, dvy_du = _grad_step_2d(cur_vy, step_v, step_u)
        div = dvx_du + dvy_dv
        p1 = np.hypot(div, dvx_dv - dvy_du)
        p2 = np.hypot(dvx_du - dvy_dv, dvx_dv + dvy_du)
        sv_map = (half_f32 * (p1 + p2)) * abs_dir_f32
        # det(D exp(dir * v)) ≈ exp(dir * div): negative dir*div is compression, positive is expansion.
        div_signed = div * dir_f32
        div_comp = np.maximum(-div_signed, zero_f32)
        div_exp = np.maximum(div_signed, zero_f32)
        r_map = np.maximum(
            np.maximum(sv_map * inv_grad_knee, div_comp * inv_div_knee),
            div_exp * inv_div_exp_knee,
        )
        return (sv_map, div_comp, div_exp, r_map)

    sv_map, div_comp, div_exp, r_map = _compute_strain_maps(vx, vy)

    # Localized high-strain velocity diffusion BEFORE global soft-knee, strictly inside non-zero support.
    # Scaling r_map by max(r_max, 1.25) with onset 0.60 restricts diffusion strictly to cells where
    # r_map > 0.60 * max(r_max, 1.25) >= 0.75 (exact C1 onset at 0.75 when r_max <= 1.25) while
    # keeping the diffusion operator strictly homogeneous of degree 1 for r_max >= 1.25 (preserving 10x monotonicity).
    r_max_cur = float(r_map.max())
    if gh >= 4 and gw >= 4 and r_max_cur > 0.75:
        support_inner = (vx[1:-1, 1:-1] != zero_f32) | (vy[1:-1, 1:-1] != zero_f32)
        for _ in range(4):
            if r_max_cur <= 0.75:
                break
            inv_denom = np.float32(1.0 / max(r_max_cur, 1.25))
            r_eff = r_map[1:-1, 1:-1] * inv_denom
            t_d = np.clip((r_eff - np.float32(0.60)) * np.float32(1.0 / 0.30), zero_f32, np.float32(1.0))
            w_d = (t_d * t_d * (np.float32(3.0) - np.float32(2.0) * t_d)) * np.float32(0.42)
            w_d *= support_inner
            vx_b = _blur_3x3_interior(vx)
            vy_b = _blur_3x3_interior(vy)
            vx[1:-1, 1:-1] += w_d * (vx_b - vx[1:-1, 1:-1])
            vy[1:-1, 1:-1] += w_d * (vy_b - vy[1:-1, 1:-1])
            sv_map, div_comp, div_exp, r_map = _compute_strain_maps(vx, vy)
            r_max_cur = float(r_map.max())

    # Pre-integration strictly-monotonic global C2 asymmetric strain/divergence soft-knee limiter on Dv.
    r_g = float(sv_map.max()) / max(float(grad_knee), 1e-6)
    r_dc = float(div_comp.max()) / max(float(div_knee), 1e-6)
    r_de = float(div_exp.max()) / max(float(div_exp_knee), 1e-6)
    r_peak = max(r_g, r_dc, r_de)
    if r_peak > 0.0:
        r_comb = r_peak * (((r_g / r_peak) ** 6 + (r_dc / r_peak) ** 6 + (r_de / r_peak) ** 6) ** (1.0 / 6.0))
    else:
        r_comb = 0.0

    svf_scale = 1.0
    strain_clamped = False
    if r_comb > 1.0:
        ceil_r = min(
            float(grad_ceil) / max(float(grad_knee), 1e-6),
            float(div_ceil) / max(float(div_knee), 1e-6),
            float(div_exp_ceil) / max(float(div_exp_knee), 1e-6),
        )
        hr = max(ceil_r - 1.0, 1e-6)
        u_excess = r_comb - 1.0
        r_lim = 1.0 + hr * (u_excess / math.hypot(hr, u_excess))
        svf_scale = r_lim / r_comb
        svf_scale_f32 = np.float32(svf_scale)
        vx *= svf_scale_f32
        vy *= svf_scale_f32
        strain_clamped = True

    # Scaling-and-squaring in float32 with 2-channel cv2.remap (OpenCV 4 & 5 compatible).
    n_sq = max(0, int(n_steps))
    dt = np.float32(dir_f / float(1 << n_sq))
    u_2ch = np.empty((gh, gw, 2), dtype=np.float32)
    np.multiply(vx, dt, out=u_2ch[..., 0])
    np.multiply(vy, dt, out=u_2ch[..., 1])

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
