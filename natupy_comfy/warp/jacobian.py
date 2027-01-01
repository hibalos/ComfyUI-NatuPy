"""IEEE-754 + float64 4-corner pixel Jacobian verification and closed-form det J >= 0.20 clamper."""

from __future__ import annotations

import math

import cv2
import numpy as np

_ELLIPSE_5X5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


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


def _eval_det_j_min_with_peak(dx: np.ndarray, dy: np.ndarray) -> tuple[float, float]:
    """Fused finite check + 4-corner (+ central when h>=3 and w>=3) Jacobian minimum with buffer reuse."""
    if dx.size == 0 or dy.size == 0:
        return (1.0, 0.0)
    dx_min = float(dx.min())
    dx_max = float(dx.max())
    dy_min = float(dy.min())
    dy_max = float(dy.max())
    if not (
        math.isfinite(dx_min)
        and math.isfinite(dx_max)
        and math.isfinite(dy_min)
        and math.isfinite(dy_max)
    ):
        return (float("nan"), float("inf"))
    max_abs = max(abs(dx_min), abs(dx_max), abs(dy_min), abs(dy_max))
    h, w = dx.shape[:2]
    if h < 2 or w < 2:
        return (1.0, max_abs)

    dtype = dx.dtype
    one = dtype.type(1.0)
    safe_no_ovf = max_abs <= (1e15 if dtype == np.float32 else 1e140)

    # 1 - (dx[:, 1:] - dx[:, :-1]) == (dx[:, :-1] - dx[:, 1:]) + 1 (exact IEEE-754 sign flip)
    if safe_no_ovf:
        om_x = np.subtract(dx[:, :-1], dx[:, 1:])
        om_x += one
        om_y = np.subtract(dy[:-1, :], dy[1:, :])
        om_y += one
        uy_all = np.subtract(dx[1:, :], dx[:-1, :])
        vx_all = np.subtract(dy[:, 1:], dy[:, :-1])
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            om_x = np.subtract(dx[:, :-1], dx[:, 1:])
            om_x += one
            om_y = np.subtract(dy[:-1, :], dy[1:, :])
            om_y += one
            uy_all = np.subtract(dx[1:, :], dx[:-1, :])
            vx_all = np.subtract(dy[:, 1:], dy[:, :-1])

    buf = np.empty((h - 1, w - 1), dtype=dtype)
    prod = np.empty((h - 1, w - 1), dtype=dtype)

    def _corner_min(ox: np.ndarray, oy: np.ndarray, u_y: np.ndarray, v_x: np.ndarray) -> float:
        if safe_no_ovf:
            np.multiply(ox, oy, out=buf)
            np.multiply(u_y, v_x, out=prod)
            np.subtract(buf, prod, out=buf)
            bmin = float(buf.min())
            if not math.isfinite(bmin):
                return float("nan")
            return bmin
        with np.errstate(over="ignore", invalid="ignore"):
            np.multiply(ox, oy, out=buf)
            np.multiply(u_y, v_x, out=prod)
            np.subtract(buf, prod, out=buf)
        bmin = float(buf.min())
        if not (math.isfinite(bmin) and math.isfinite(float(buf.max()))):
            return float("nan")
        return bmin

    m_best = _finite_min(
        _corner_min(om_x[:-1, :], om_y[:, :-1], uy_all[:, :-1], vx_all[:-1, :]),
        _corner_min(om_x[:-1, :], om_y[:, 1:], uy_all[:, 1:], vx_all[:-1, :]),
        _corner_min(om_x[1:, :], om_y[:, :-1], uy_all[:, :-1], vx_all[1:, :]),
        _corner_min(om_x[1:, :], om_y[:, 1:], uy_all[:, 1:], vx_all[1:, :]),
    )
    if not math.isfinite(m_best):
        return (float("nan"), max_abs)

    if h >= 3 and w >= 3:
        half = dtype.type(0.5)
        buf_c = np.empty((h, w), dtype=dtype)
        tmp_a = np.empty((h, w), dtype=dtype)
        tmp_b = np.empty((h, w), dtype=dtype)

        def _eval_central_body(bc: np.ndarray, ta: np.ndarray, tb: np.ndarray) -> None:
            # bc = 1 - ddx/dx
            np.subtract(dx[:, :-2], dx[:, 2:], out=bc[:, 1:-1])
            bc[:, 1:-1] *= half
            np.subtract(dx[:, 0], dx[:, 1], out=bc[:, 0])
            np.subtract(dx[:, -2], dx[:, -1], out=bc[:, -1])
            bc += one

            # ta = 1 - ddy/dy
            np.subtract(dy[:-2, :], dy[2:, :], out=ta[1:-1, :])
            ta[1:-1, :] *= half
            np.subtract(dy[0, :], dy[1, :], out=ta[0, :])
            np.subtract(dy[-2, :], dy[-1, :], out=ta[-1, :])
            ta += one

            bc *= ta

            # ta = ddx/dy
            np.subtract(dx[2:, :], dx[:-2, :], out=ta[1:-1, :])
            ta[1:-1, :] *= half
            np.subtract(dx[1, :], dx[0, :], out=ta[0, :])
            np.subtract(dx[-1, :], dx[-2, :], out=ta[-1, :])

            # tb = ddy/dx
            np.subtract(dy[:, 2:], dy[:, :-2], out=tb[:, 1:-1])
            tb[:, 1:-1] *= half
            np.subtract(dy[:, 1], dy[:, 0], out=tb[:, 0])
            np.subtract(dy[:, -1], dy[:, -2], out=tb[:, -1])

            ta *= tb
            bc -= ta

        if safe_no_ovf:
            _eval_central_body(buf_c, tmp_a, tmp_b)
            m_cen = float(buf_c.min())
            if not math.isfinite(m_cen):
                return (float("nan"), max_abs)
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                _eval_central_body(buf_c, tmp_a, tmp_b)
            m_cen = float(buf_c.min())
            if not (math.isfinite(m_cen) and math.isfinite(float(buf_c.max()))):
                return (float("nan"), max_abs)
        m_best = _finite_min(m_best, m_cen)

    return (m_best, max_abs)


def compute_pixel_det_j_min(dx_roi: np.ndarray, dy_roi: np.ndarray) -> float:
    """Compute true minimum Jacobian determinant across ALL 4 bilinear pixel-cell corners (+ central when h>=3, w>=3)."""
    if dx_roi.size == 0 or dy_roi.size == 0:
        return 1.0
    dtype = np.float64 if (dx_roi.dtype == np.float64 or dy_roi.dtype == np.float64) else np.float32
    dx = np.asarray(dx_roi, dtype=dtype)
    dy = np.asarray(dy_roi, dtype=dtype)
    min_j, _ = _eval_det_j_min_with_peak(dx, dy)
    return min_j


def _eval_det_j_and_bad_px(
    dx: np.ndarray,
    dy: np.ndarray,
    chk_thr: np.float32,
) -> tuple[float, float, np.ndarray]:
    """Single-pass float32 4-corner + central det J min, max_abs_disp, and bad-pixel mask."""
    h, w = dx.shape[:2]
    dx_min = float(dx.min())
    dx_max = float(dx.max())
    dy_min = float(dy.min())
    dy_max = float(dy.max())
    if not (
        math.isfinite(dx_min)
        and math.isfinite(dx_max)
        and math.isfinite(dy_min)
        and math.isfinite(dy_max)
    ):
        return (float("nan"), float("inf"), np.ones((h, w), dtype=bool))
    max_abs = max(abs(dx_min), abs(dx_max), abs(dy_min), abs(dy_max))
    safe_no_ovf = max_abs <= 1e15
    one = np.float32(1.0)
    half = np.float32(0.5)

    if safe_no_ovf:
        om_x = np.subtract(dx[:, :-1], dx[:, 1:])
        om_x += one
        om_y = np.subtract(dy[:-1, :], dy[1:, :])
        om_y += one
        uy_all = np.subtract(dx[1:, :], dx[:-1, :])
        vx_all = np.subtract(dy[:, 1:], dy[:, :-1])
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            om_x = np.subtract(dx[:, :-1], dx[:, 1:])
            om_x += one
            om_y = np.subtract(dy[:-1, :], dy[1:, :])
            om_y += one
            uy_all = np.subtract(dx[1:, :], dx[:-1, :])
            vx_all = np.subtract(dy[:, 1:], dy[:, :-1])

    buf = np.empty((h - 1, w - 1), dtype=np.float32)
    prod = np.empty((h - 1, w - 1), dtype=np.float32)
    bad_cell = np.zeros((h - 1, w - 1), dtype=bool)
    m_best = float("inf")

    for ox, oy, u_y, v_x in (
        (om_x[:-1, :], om_y[:, :-1], uy_all[:, :-1], vx_all[:-1, :]),
        (om_x[:-1, :], om_y[:, 1:], uy_all[:, 1:], vx_all[:-1, :]),
        (om_x[1:, :], om_y[:, :-1], uy_all[:, :-1], vx_all[1:, :]),
        (om_x[1:, :], om_y[:, 1:], uy_all[:, 1:], vx_all[1:, :]),
    ):
        if safe_no_ovf:
            np.multiply(ox, oy, out=buf)
            np.multiply(u_y, v_x, out=prod)
            np.subtract(buf, prod, out=buf)
            bmin = float(buf.min())
            if not math.isfinite(bmin):
                return (float("nan"), max_abs, np.ones((h, w), dtype=bool))
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                np.multiply(ox, oy, out=buf)
                np.multiply(u_y, v_x, out=prod)
                np.subtract(buf, prod, out=buf)
            bmin = float(buf.min())
            if not (math.isfinite(bmin) and math.isfinite(float(buf.max()))):
                return (float("nan"), max_abs, np.ones((h, w), dtype=bool))
        if bmin < m_best:
            m_best = bmin
        if bmin < float(chk_thr):
            bad_cell |= buf < chk_thr

    buf_c = np.empty((h, w), dtype=np.float32)
    tmp_a = np.empty((h, w), dtype=np.float32)
    tmp_b = np.empty((h, w), dtype=np.float32)

    def _eval_cen_32(bc: np.ndarray, ta: np.ndarray, tb: np.ndarray) -> None:
        np.subtract(dx[:, :-2], dx[:, 2:], out=bc[:, 1:-1])
        bc[:, 1:-1] *= half
        np.subtract(dx[:, 0], dx[:, 1], out=bc[:, 0])
        np.subtract(dx[:, -2], dx[:, -1], out=bc[:, -1])
        bc += one

        np.subtract(dy[:-2, :], dy[2:, :], out=ta[1:-1, :])
        ta[1:-1, :] *= half
        np.subtract(dy[0, :], dy[1, :], out=ta[0, :])
        np.subtract(dy[-2, :], dy[-1, :], out=ta[-1, :])
        ta += one
        bc *= ta

        np.subtract(dx[2:, :], dx[:-2, :], out=ta[1:-1, :])
        ta[1:-1, :] *= half
        np.subtract(dx[1, :], dx[0, :], out=ta[0, :])
        np.subtract(dx[-1, :], dx[-2, :], out=ta[-1, :])

        np.subtract(dy[:, 2:], dy[:, :-2], out=tb[:, 1:-1])
        tb[:, 1:-1] *= half
        np.subtract(dy[:, 1], dy[:, 0], out=tb[:, 0])
        np.subtract(dy[:, -1], dy[:, -2], out=tb[:, -1])

        ta *= tb
        bc -= ta

    if safe_no_ovf:
        _eval_cen_32(buf_c, tmp_a, tmp_b)
        m_cen = float(buf_c.min())
        if not math.isfinite(m_cen):
            return (float("nan"), max_abs, np.ones((h, w), dtype=bool))
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            _eval_cen_32(buf_c, tmp_a, tmp_b)
        m_cen = float(buf_c.min())
        if not (math.isfinite(m_cen) and math.isfinite(float(buf_c.max()))):
            return (float("nan"), max_abs, np.ones((h, w), dtype=bool))
    if m_cen < m_best:
        m_best = m_cen

    bad_px = (buf_c < chk_thr) if m_cen < float(chk_thr) else np.zeros((h, w), dtype=bool)
    if bool(bad_cell.any()):
        bad_px[:-1, :-1] |= bad_cell
        bad_px[:-1, 1:] |= bad_cell
        bad_px[1:, :-1] |= bad_cell
        bad_px[1:, 1:] |= bad_cell
    return (m_best, max_abs, bad_px)


def _try_localized_border_damping(
    dx: np.ndarray,
    dy: np.ndarray,
    *,
    floor: float = 0.20,
    target: float = 0.205,
) -> tuple[np.ndarray, np.ndarray, bool, float]:
    """Damp localized det J violations (<= 12% of active ROI pixels) with up to 4 smooth passes."""
    h, w = dx.shape[:2]
    if h < 3 or w < 3:
        return (dx, dy, False, float("nan"))
    dx_min, dx_max = float(dx.min()), float(dx.max())
    dy_min, dy_max = float(dy.min()), float(dy.max())
    if not (
        math.isfinite(dx_min)
        and math.isfinite(dx_max)
        and math.isfinite(dy_min)
        and math.isfinite(dy_max)
        and max(abs(dx_min), abs(dx_max), abs(dy_min), abs(dy_max)) <= 1e15
    ):
        return (dx, dy, False, float("nan"))
    active_mask = (dx * dx + dy * dy) > np.float32(1e-6)
    active_cnt = int(active_mask.sum())
    if active_cnt == 0:
        return (dx, dy, False, float("nan"))

    orig_zero = (dx == np.float32(0.0)) & (dy == np.float32(0.0))
    dx_cur = dx.copy()
    dy_cur = dy.copy()
    one = np.float32(1.0)
    chk_thr = np.float32(target + 0.005)
    g_mins = (0.60, 0.48, 0.40, 0.35)
    ramps = (14.0, 15.0, 16.0, 18.0)

    min_j_32, max_abs_32, bad_px = _eval_det_j_and_bad_px(dx_cur, dy_cur, chk_thr)
    for p in range(4):
        bad_cnt = int(bad_px.sum())
        if bad_cnt == 0:
            break
        if p == 0 and (float(bad_cnt) / float(active_cnt)) > 0.12:
            return (dx, dy, False, float("nan"))

        bad_dil = cv2.dilate(bad_px.astype(np.uint8), _ELLIPSE_5X5)
        if not (bad_dil == 0).any():
            return (dx, dy, False, float("nan"))
        dist = cv2.distanceTransform((bad_dil == 0).astype(np.uint8), cv2.DIST_L2, 5)
        t = np.clip(dist * np.float32(1.0 / ramps[p]), np.float32(0.0), np.float32(1.0))
        s = t * t * (np.float32(3.0) - np.float32(2.0) * t)
        g_min = np.float32(g_mins[p])
        g = g_min + (one - g_min) * s
        band_w = (one - s) * np.float32(0.5)

        dx_loc = dx_cur * g
        dy_loc = dy_cur * g
        dx_sm = cv2.GaussianBlur(dx_loc, (0, 0), sigmaX=1.2, sigmaY=1.2)
        dy_sm = cv2.GaussianBlur(dy_loc, (0, 0), sigmaX=1.2, sigmaY=1.2)
        dx_cur = np.where(orig_zero, np.float32(0.0), dx_loc * (one - band_w) + dx_sm * band_w).astype(np.float32)
        dy_cur = np.where(orig_zero, np.float32(0.0), dy_loc * (one - band_w) + dy_sm * band_w).astype(np.float32)

        min_j_32, max_abs_32, bad_px = _eval_det_j_and_bad_px(dx_cur, dy_cur, chk_thr)
        if math.isfinite(min_j_32) and min_j_32 >= floor:
            err_bound = (128.0 * (2.0**-24)) * ((1.0 + max_abs_32) ** 2) if max_abs_32 < 1e6 else float("inf")
            if math.isfinite(err_bound) and (min_j_32 - err_bound) >= floor:
                return (dx_cur, dy_cur, True, min_j_32)
            min_j_64 = compute_pixel_det_j_min(dx_cur.astype(np.float64), dy_cur.astype(np.float64))
            if math.isfinite(min_j_64) and min_j_64 >= floor:
                return (dx_cur, dy_cur, True, _finite_min(min_j_32, min_j_64))

    return (dx, dy, False, float("nan"))


def _clamp_pixel_det_j_roi_with_status(
    dx_roi: np.ndarray,
    dy_roi: np.ndarray,
    *,
    floor: float = 0.20,
    target: float = 0.205,
) -> tuple[np.ndarray, np.ndarray, bool, float, bool]:
    """Single-pass 4-corner (+ central) det J check with localized border damping, quadratic s_best & bisection."""
    if dx_roi.size == 0 or dy_roi.size == 0:
        return (dx_roi, dy_roi, False, 1.0, False)
    is_f64_in = dx_roi.dtype == np.float64 or dy_roi.dtype == np.float64
    if is_f64_in:
        f32_max = float(np.finfo(np.float32).max)
        dmin_x, dmax_x = float(dx_roi.min()), float(dx_roi.max())
        dmin_y, dmax_y = float(dy_roi.min()), float(dy_roi.max())
        if not (
            math.isfinite(dmin_x)
            and math.isfinite(dmax_x)
            and math.isfinite(dmin_y)
            and math.isfinite(dmax_y)
            and max(abs(dmin_x), abs(dmax_x), abs(dmin_y), abs(dmax_y)) <= f32_max
        ):
            z = np.zeros(dx_roi.shape, dtype=np.float32)
            return (z, z.copy(), True, 1.0, True)
    dx = np.asarray(dx_roi, dtype=np.float32)
    dy = np.asarray(dy_roi, dtype=np.float32)
    min_j, max_abs_disp = _eval_det_j_min_with_peak(dx, dy)
    if not math.isfinite(max_abs_disp):
        z = np.zeros(dx_roi.shape, dtype=np.float32)
        return (z, z.copy(), True, 1.0, True)
    h, w = dx.shape[:2]
    if h < 2 or w < 2:
        return (dx_roi, dy_roi, False, 1.0, False)

    if math.isfinite(min_j) and min_j >= floor:
        if not is_f64_in:
            err_bound = (128.0 * (2.0**-24)) * ((1.0 + max_abs_disp) ** 2) if max_abs_disp < 1e6 else float("inf")
            if math.isfinite(err_bound) and (min_j - err_bound) >= floor:
                return (dx_roi, dy_roi, False, min_j, False)
            min_j_64 = compute_pixel_det_j_min(dx.astype(np.float64), dy.astype(np.float64))
            if math.isfinite(min_j_64) and min_j_64 >= floor:
                return (dx_roi, dy_roi, False, _finite_min(min_j, min_j_64), False)
        else:
            min_j_64 = compute_pixel_det_j_min(dx_roi.astype(np.float64), dy_roi.astype(np.float64))
            if math.isfinite(min_j_64) and min_j_64 >= floor:
                return (dx_roi, dy_roi, False, min_j_64, False)

    # Fast localized border damping BEFORE falling back to global s_best scaling
    if math.isfinite(min_j) and max_abs_disp <= 1e15 and h >= 3 and w >= 3:
        dx_loc, dy_loc, loc_ok, loc_min_j = _try_localized_border_damping(dx, dy, floor=floor, target=target)
        if loc_ok and math.isfinite(loc_min_j) and loc_min_j >= floor:
            return (dx_loc, dy_loc, True, loc_min_j, False)

    c = 1.0 - float(target)
    s_best = 1.0
    dx64 = dx.astype(np.float64)
    dy64 = dy.astype(np.float64)
    ux64_all = dx64[:, 1:] - dx64[:, :-1]
    uy64_all = dx64[1:, :] - dx64[:-1, :]
    vx64_all = dy64[:, 1:] - dy64[:, :-1]
    vy64_all = dy64[1:, :] - dy64[:-1, :]
    stencils64: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = [
        (ux64_all[:-1, :], uy64_all[:, :-1], vx64_all[:-1, :], vy64_all[:, :-1]),
        (ux64_all[:-1, :], uy64_all[:, 1:], vx64_all[:-1, :], vy64_all[:, 1:]),
        (ux64_all[1:, :], uy64_all[:, :-1], vx64_all[1:, :], vy64_all[:, :-1]),
        (ux64_all[1:, :], uy64_all[:, 1:], vx64_all[1:, :], vy64_all[:, 1:]),
    ]
    if h >= 3 and w >= 3:
        uy64_c, ux64_c = _fast_grad_1px(dx64)
        vy64_c, vx64_c = _fast_grad_1px(dy64)
        stencils64.append((ux64_c, uy64_c, vx64_c, vy64_c))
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

    s_cur = max(0.0, min(1.0, s_best * (1.0 - 1e-5)))
    dx_s = np.empty_like(dx)
    dy_s = np.empty_like(dy)

    def _eval_scaled(scale_val: float) -> float:
        sf = np.float32(scale_val)
        np.multiply(dx, sf, out=dx_s)
        np.multiply(dy, sf, out=dy_s)
        j32, _ = _eval_det_j_min_with_peak(dx_s, dy_s)
        if not (math.isfinite(j32) and j32 >= floor):
            return j32
        j64, _ = _eval_det_j_min_with_peak(dx_s.astype(np.float64), dy_s.astype(np.float64))
        return _finite_min(j32, j64)

    if s_cur > 1e-9:
        min_j_after = _eval_scaled(s_cur)
        if math.isfinite(min_j_after) and min_j_after >= floor:
            return (dx_s, dy_s, True, min_j_after, False)

        # Bisection on [0.0, s_cur] to recover the largest safe positive scale instead of abrupt zero pop.
        lo = 0.0
        hi = s_cur
        best_s = 0.0
        best_j = 1.0
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            if mid <= 1e-9:
                break
            j_mid = _eval_scaled(mid)
            if math.isfinite(j_mid) and j_mid >= floor:
                lo = mid
                best_s = mid
                best_j = j_mid
                if (hi - lo) <= 1e-3 * max(best_s, 1e-6):
                    break
            else:
                hi = mid

        if best_s > 0.0 and math.isfinite(best_j) and best_j >= floor:
            min_j_final = _eval_scaled(best_s)
            if math.isfinite(min_j_final) and min_j_final >= floor:
                return (dx_s, dy_s, True, min_j_final, False)

    dx_s.fill(np.float32(0.0))
    dy_s.fill(np.float32(0.0))
    return (dx_s, dy_s, True, 1.0, True)


def _clamp_pixel_det_j_roi(
    dx_roi: np.ndarray,
    dy_roi: np.ndarray,
    *,
    floor: float = 0.20,
    target: float = 0.205,
) -> tuple[np.ndarray, np.ndarray, bool, float]:
    """Single-pass 4-corner + central det J check with exact closed-form quadratic clamper & float32/64 verification."""
    dx_out, dy_out, clamped, min_j, _ = _clamp_pixel_det_j_roi_with_status(
        dx_roi, dy_roi, floor=floor, target=target
    )
    return (dx_out, dy_out, clamped, min_j)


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
    """Coarse-grid forward Jacobian checking all 4 corners + central differences."""
    inv_u = 1.0 / max(step_u, 1e-6)
    inv_v = 1.0 / max(step_v, 1e-6)
    ddu_dv_c, ddu_du_c = _fast_grad_step(du, step_v, step_u)
    ddv_dv_c, ddv_du_c = _fast_grad_step(dv, step_v, step_u)
    det_c = (1.0 + ddu_du_c) * (1.0 + ddv_dv_c) - ddu_dv_c * ddv_du_c

    du_t = (du[:-1, 1:] - du[:-1, :-1]) * inv_u
    du_b = (du[1:, 1:] - du[1:, :-1]) * inv_u
    du_l = (du[1:, :-1] - du[:-1, :-1]) * inv_v
    du_r = (du[1:, 1:] - du[:-1, 1:]) * inv_v

    dv_t = (dv[:-1, 1:] - dv[:-1, :-1]) * inv_u
    dv_b = (dv[1:, 1:] - dv[1:, :-1]) * inv_u
    dv_l = (dv[1:, :-1] - dv[:-1, :-1]) * inv_v
    dv_r = (dv[1:, 1:] - dv[:-1, 1:]) * inv_v

    min_4 = min(
        float(np.min((1.0 + du_t) * (1.0 + dv_l) - du_l * dv_t)),
        float(np.min((1.0 + du_t) * (1.0 + dv_r) - du_r * dv_t)),
        float(np.min((1.0 + du_b) * (1.0 + dv_l) - du_l * dv_b)),
        float(np.min((1.0 + du_b) * (1.0 + dv_r) - du_r * dv_b)),
    )
    return float(min(float(np.min(det_c)), min_4))
