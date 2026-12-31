"""IEEE-754 + float64 4-corner pixel Jacobian verification and closed-form det J >= 0.20 clamper."""

from __future__ import annotations

import math

import numpy as np


def _fast_grad_1px(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact 1-pixel central + edge finite differences matching np.gradient(arr) without Python overhead."""
    gy = np.empty_like(arr)
    gy[1:-1, :] = 0.5 * (arr[2:, :] - arr[:-2, :])
    gy[0, :] = arr[1, :] - arr[0, :]
    gy[-1, :] = arr[-1, :] - arr[-2, :]
    gx = np.empty_like(arr)
    gx[:, 1:-1] = 0.5 * (arr[:, 2:] - arr[:, :-2])
    gx[:, 0] = arr[:, 1] - arr[:, 0]
    gx[:, -1] = arr[:, -1] - arr[:, -2]
    return (gy, gx)


def _fast_grad_step(arr: np.ndarray, step_v: float, step_u: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact regular-grid finite differences matching np.gradient(arr, step_v, step_u)."""
    inv_2v = 0.5 / step_v
    inv_v = 1.0 / step_v
    inv_2u = 0.5 / step_u
    inv_u = 1.0 / step_u
    gy = np.empty_like(arr)
    gy[1:-1, :] = (arr[2:, :] - arr[:-2, :]) * inv_2v
    gy[0, :] = (arr[1, :] - arr[0, :]) * inv_v
    gy[-1, :] = (arr[-1, :] - arr[-2, :]) * inv_v
    gx = np.empty_like(arr)
    gx[:, 1:-1] = (arr[:, 2:] - arr[:, :-2]) * inv_2u
    gx[:, 0] = (arr[:, 1] - arr[:, 0]) * inv_u
    gx[:, -1] = (arr[:, -1] - arr[:, -2]) * inv_u
    return (gy, gx)


def _finite_min(*vals: float) -> float:
    """NaN-safe minimum that propagates NaN/non-finite values instead of Python min() silently dropping them."""
    best = float("inf")
    for v in vals:
        if not math.isfinite(v):
            return float("nan")
        if v < best:
            best = v
    return best


def compute_pixel_det_j_min(dx_roi: np.ndarray, dy_roi: np.ndarray) -> float:
    """Compute true minimum Jacobian determinant across ALL 4 bilinear pixel-cell corners + central differences."""
    if dx_roi.size and dy_roi.size and not (np.isfinite(dx_roi).all() and np.isfinite(dy_roi).all()):
        return float("nan")
    h, w = dx_roi.shape[:2]
    if h < 3 or w < 3:
        return 1.0
    dtype = np.float64 if (dx_roi.dtype == np.float64 or dy_roi.dtype == np.float64) else np.float32
    dx = dx_roi.astype(dtype, copy=False)
    dy = dy_roi.astype(dtype, copy=False)

    ux_all = dx[:, 1:] - dx[:, :-1]
    uy_all = dx[1:, :] - dx[:-1, :]
    vx_all = dy[:, 1:] - dy[:, :-1]
    vy_all = dy[1:, :] - dy[:-1, :]

    one = dtype(1.0)
    om_x = one - ux_all
    om_y = one - vy_all
    buf = np.empty((h - 1, w - 1), dtype=dtype)
    prod = np.empty((h - 1, w - 1), dtype=dtype)

    def _corner_min(ox: np.ndarray, oy: np.ndarray, u_y: np.ndarray, v_x: np.ndarray) -> float:
        np.multiply(ox, oy, out=buf)
        np.multiply(u_y, v_x, out=prod)
        np.subtract(buf, prod, out=buf)
        if not np.isfinite(buf).all():
            return float("nan")
        return float(buf.min())

    m_4 = _finite_min(
        _corner_min(om_x[:-1, :], om_y[:, :-1], uy_all[:, :-1], vx_all[:-1, :]),
        _corner_min(om_x[:-1, :], om_y[:, 1:], uy_all[:, 1:], vx_all[:-1, :]),
        _corner_min(om_x[1:, :], om_y[:, :-1], uy_all[:, :-1], vx_all[1:, :]),
        _corner_min(om_x[1:, :], om_y[:, 1:], uy_all[:, 1:], vx_all[1:, :]),
    )

    ddx_dy_c, ddx_dx_c = _fast_grad_1px(dx)
    ddy_dy_c, ddy_dx_c = _fast_grad_1px(dy)
    np.subtract(one, ddx_dx_c, out=ddx_dx_c)
    np.subtract(one, ddy_dy_c, out=ddy_dy_c)
    np.multiply(ddx_dx_c, ddy_dy_c, out=ddx_dx_c)
    np.multiply(ddx_dy_c, ddy_dx_c, out=ddx_dy_c)
    np.subtract(ddx_dx_c, ddx_dy_c, out=ddx_dx_c)
    m_cen = float(ddx_dx_c.min()) if np.isfinite(ddx_dx_c).all() else float("nan")
    return _finite_min(m_4, m_cen)


def _clamp_pixel_det_j_roi(
    dx_roi: np.ndarray,
    dy_roi: np.ndarray,
    *,
    floor: float = 0.20,
    target: float = 0.205,
) -> tuple[np.ndarray, np.ndarray, bool, float]:
    """Single-pass 4-corner + central det J check with exact closed-form quadratic clamper & float32/64 verification."""
    if not (np.isfinite(dx_roi).all() and np.isfinite(dy_roi).all()):
        z = np.zeros(dx_roi.shape, dtype=np.float32)
        return (z, z.copy(), True, 1.0)
    h, w = dx_roi.shape[:2]
    if h < 3 or w < 3:
        return (dx_roi, dy_roi, False, 1.0)
    dx = dx_roi.astype(np.float32, copy=False)
    dy = dy_roi.astype(np.float32, copy=False)

    ux_all = dx[:, 1:] - dx[:, :-1]
    uy_all = dx[1:, :] - dx[:-1, :]
    vx_all = dy[:, 1:] - dy[:, :-1]
    vy_all = dy[1:, :] - dy[:-1, :]

    uy_l, uy_r = uy_all[:, :-1], uy_all[:, 1:]
    vx_t, vx_b = vx_all[:-1, :], vx_all[1:, :]
    uy_c, ux_c = _fast_grad_1px(dx)
    vy_c, vx_c = _fast_grad_1px(dy)

    one = np.float32(1.0)
    om_x = one - ux_all
    om_y = one - vy_all
    buf = np.empty((h - 1, w - 1), dtype=np.float32)
    prod = np.empty((h - 1, w - 1), dtype=np.float32)

    def _corner_min(ox: np.ndarray, oy: np.ndarray, u_y: np.ndarray, v_x: np.ndarray) -> float:
        np.multiply(ox, oy, out=buf)
        np.multiply(u_y, v_x, out=prod)
        np.subtract(buf, prod, out=buf)
        if not np.isfinite(buf).all():
            return float("nan")
        return float(buf.min())

    m_tl = _corner_min(om_x[:-1, :], om_y[:, :-1], uy_l, vx_t)
    m_tr = _corner_min(om_x[:-1, :], om_y[:, 1:], uy_r, vx_t)
    m_bl = _corner_min(om_x[1:, :], om_y[:, :-1], uy_l, vx_b)
    m_br = _corner_min(om_x[1:, :], om_y[:, 1:], uy_r, vx_b)

    buf_c = np.empty((h, w), dtype=np.float32)
    prod_c = np.empty((h, w), dtype=np.float32)
    np.subtract(one, ux_c, out=buf_c)
    np.subtract(one, vy_c, out=prod_c)
    np.multiply(buf_c, prod_c, out=buf_c)
    np.multiply(uy_c, vx_c, out=prod_c)
    np.subtract(buf_c, prod_c, out=buf_c)
    m_cen = float(buf_c.min()) if np.isfinite(buf_c).all() else float("nan")

    min_j = _finite_min(m_tl, m_tr, m_bl, m_br, m_cen)
    if math.isfinite(min_j) and min_j >= floor:
        max_abs_disp = max(float(np.max(np.abs(dx))), float(np.max(np.abs(dy))))
        err_bound = (128.0 * (2.0**-24)) * ((1.0 + max_abs_disp) ** 2) if max_abs_disp < 1e6 else float("inf")
        if math.isfinite(err_bound) and (min_j - err_bound) >= floor:
            return (dx_roi, dy_roi, False, min_j)
        min_j_64 = compute_pixel_det_j_min(dx.astype(np.float64), dy.astype(np.float64))
        if math.isfinite(min_j_64) and min_j_64 >= floor:
            return (dx_roi, dy_roi, False, _finite_min(min_j, min_j_64))

    c = 1.0 - float(target)
    s_best = 1.0
    dx64 = dx.astype(np.float64)
    dy64 = dy.astype(np.float64)
    ux64_all = dx64[:, 1:] - dx64[:, :-1]
    uy64_all = dx64[1:, :] - dx64[:-1, :]
    vx64_all = dy64[:, 1:] - dy64[:, :-1]
    vy64_all = dy64[1:, :] - dy64[:-1, :]
    uy64_c, ux64_c = _fast_grad_1px(dx64)
    vy64_c, vx64_c = _fast_grad_1px(dy64)
    stencils64 = (
        (ux64_all[:-1, :], uy64_all[:, :-1], vx64_all[:-1, :], vy64_all[:, :-1]),
        (ux64_all[:-1, :], uy64_all[:, 1:], vx64_all[:-1, :], vy64_all[:, 1:]),
        (ux64_all[1:, :], uy64_all[:, :-1], vx64_all[1:, :], vy64_all[:, :-1]),
        (ux64_all[1:, :], uy64_all[:, 1:], vx64_all[1:, :], vy64_all[:, 1:]),
        (ux64_c, uy64_c, vx64_c, vy64_c),
    )
    for ux, uy, vx, vy in stencils64:
        b_term = ux + vy
        a_term = ux * vy - uy * vx
        bad = (a_term - b_term + c < 0.0) | (
            (a_term > 0.0)
            & (b_term > 0.0)
            & (b_term < 2.0 * a_term)
            & (b_term * b_term > (4.0 * c) * a_term)
        )
        if np.any(bad):
            ab = a_term[bad]
            bb = b_term[bad]
            disc = np.maximum(0.0, bb * bb - 4.0 * ab * c)
            sq = np.sqrt(disc)
            pos_b = bb >= 0.0
            roots = np.empty_like(ab)
            roots[pos_b] = (2.0 * c) / (bb[pos_b] + sq[pos_b])
            roots[~pos_b] = (bb[~pos_b] - sq[~pos_b]) / (2.0 * ab[~pos_b])
            s_min = float(roots.min())
            if math.isfinite(s_min) and s_min < s_best:
                s_best = s_min

    s_scale = max(0.0, min(1.0, s_best * (1.0 - 1e-5)))
    dx_s = (dx * np.float32(s_scale)).astype(np.float32)
    dy_s = (dy * np.float32(s_scale)).astype(np.float32)

    min_j_after = _finite_min(
        compute_pixel_det_j_min(dx_s, dy_s),
        compute_pixel_det_j_min(dx_s.astype(np.float64), dy_s.astype(np.float64)),
    )
    for _ in range(16):
        if math.isfinite(min_j_after) and min_j_after >= floor:
            break
        s_scale *= 0.94
        dx_s = (dx * np.float32(s_scale)).astype(np.float32)
        dy_s = (dy * np.float32(s_scale)).astype(np.float32)
        min_j_after = _finite_min(
            compute_pixel_det_j_min(dx_s, dy_s),
            compute_pixel_det_j_min(dx_s.astype(np.float64), dy_s.astype(np.float64)),
        )
    if not (math.isfinite(min_j_after) and min_j_after >= floor):
        dx_s = np.zeros_like(dx)
        dy_s = np.zeros_like(dy)
        min_j_after = 1.0
    return (dx_s, dy_s, True, min_j_after)


def _min_inv_jacobian_coarse(du: np.ndarray, dv: np.ndarray, step_u: float, step_v: float) -> tuple[float, np.ndarray]:
    """Coarse-grid inverse Jacobian checking all 4 corners + central differences."""
    inv_u = 1.0 / max(step_u, 1e-6)
    inv_v = 1.0 / max(step_v, 1e-6)
    ddu_dv_c, ddu_du_c = _fast_grad_step(du, step_v, step_u)
    ddv_dv_c, ddv_du_c = _fast_grad_step(dv, step_v, step_u)
    det_c = (1.0 - ddu_du_c) * (1.0 - ddv_dv_c) - ddu_dv_c * ddv_du_c

    du_t = (du[:-1, 1:] - du[:-1, :-1]) * inv_u
    du_b = (du[1:, 1:] - du[1:, :-1]) * inv_u
    du_l = (du[1:, :-1] - du[:-1, :-1]) * inv_v
    du_r = (du[1:, 1:] - du[:-1, 1:]) * inv_v

    dv_t = (dv[:-1, 1:] - dv[:-1, :-1]) * inv_u
    dv_b = (dv[1:, 1:] - dv[1:, :-1]) * inv_u
    dv_l = (dv[1:, :-1] - dv[:-1, :-1]) * inv_v
    dv_r = (dv[1:, 1:] - dv[:-1, 1:]) * inv_v

    min_4 = min(
        float(np.min((1.0 - du_t) * (1.0 - dv_l) - du_l * dv_t)),
        float(np.min((1.0 - du_t) * (1.0 - dv_r) - du_r * dv_t)),
        float(np.min((1.0 - du_b) * (1.0 - dv_l) - du_l * dv_b)),
        float(np.min((1.0 - du_b) * (1.0 - dv_r) - du_r * dv_b)),
    )
    return (float(min(float(np.min(det_c)), min_4)), det_c)


def _min_fwd_jacobian_coarse(du: np.ndarray, dv: np.ndarray, step_u: float, step_v: float) -> float:
    ddu_dv, ddu_du = _fast_grad_step(du, step_v, step_u)
    ddv_dv, ddv_du = _fast_grad_step(dv, step_v, step_u)
    det_j = (1.0 + ddu_du) * (1.0 + ddv_dv) - ddu_dv * ddv_du
    return float(np.min(det_j))
