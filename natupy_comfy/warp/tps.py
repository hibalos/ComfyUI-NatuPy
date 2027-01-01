"""Canonical rest geometry, 3D-to-canonical projection, thorax origin, and N3 apex compatibility helpers."""

from __future__ import annotations

import math
import threading
from typing import Any

import cv2
import numpy as np

from ..physics import MOVING_CONTROL_POINTS

_ELLIPSE_5X5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_ELLIPSE_7X7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
_ELLIPSE_9X9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
_ELLIPSE_CACHE_LOCK = threading.Lock()
_ELLIPSE_CACHE_MAX = 64
_ELLIPSE_CACHE: dict[int, np.ndarray] = {5: _ELLIPSE_5X5, 7: _ELLIPSE_7X7, 9: _ELLIPSE_9X9}
_CANONICAL_REST_LOCK = threading.Lock()
_CANONICAL_REST_CACHE: dict[str, dict[str, tuple[float, float, float]]] = {}
_CANONICAL_REST_19_CACHE: dict[str, dict[str, tuple[float, float, float]]] = {}
_CANONICAL_OUTWARD_NORMALS_CACHE_MAX = 64
_CANONICAL_OUTWARD_NORMALS_CACHE: dict[float, tuple[tuple[float, float, float], tuple[float, float, float]]] = {}


def _ensure_canonical_rest_19_locked() -> None:
    if "L" in _CANONICAL_REST_19_CACHE and "R" in _CANONICAL_REST_19_CACHE:
        return
    from ..physics import _import_natupy

    natupy = _import_natupy()
    model_mod = getattr(natupy, "model", None)
    points_19 = getattr(model_mod, "POINTS", None)
    for sd in ("L", "R"):
        m = natupy.SwayModel(534.21, "none", adult=True, side=sd, softness=1.0, damping=1.0)
        pts = tuple(points_19) if points_19 is not None else tuple(m.rest.keys())
        _CANONICAL_REST_19_CACHE[sd] = {
            pt: (float(m.rest[pt][0]), float(m.rest[pt][1]), float(m.rest[pt][2]))
            for pt in pts
        }


def get_canonical_rest_19() -> tuple[dict[str, tuple[float, float, float]], dict[str, tuple[float, float, float]]]:
    """Return cached 19-point canonical rest geometry in metres (534.21 mL, condition='none')."""
    with _CANONICAL_REST_LOCK:
        _ensure_canonical_rest_19_locked()
        return (dict(_CANONICAL_REST_19_CACHE["L"]), dict(_CANONICAL_REST_19_CACHE["R"]))


def get_canonical_rest() -> tuple[dict[str, tuple[float, float, float]], dict[str, tuple[float, float, float]]]:
    """Return cached volume- & condition-independent canonical rest geometry (534.21 mL, condition='none')."""
    with _CANONICAL_REST_LOCK:
        if "L" not in _CANONICAL_REST_CACHE or "R" not in _CANONICAL_REST_CACHE:
            _ensure_canonical_rest_19_locked()
            for sd in ("L", "R"):
                r19 = _CANONICAL_REST_19_CACHE[sd]
                _CANONICAL_REST_CACHE[sd] = {pt: r19[pt] for pt in MOVING_CONTROL_POINTS}
        return (dict(_CANONICAL_REST_CACHE["L"]), dict(_CANONICAL_REST_CACHE["R"]))


def _bilinear_sample_2d(arr: np.ndarray, lx: float, ly: float) -> float:
    h, w = arr.shape[:2]
    if h == 0 or w == 0:
        return 0.0
    cx = max(0.0, min(float(w - 1), lx))
    cy = max(0.0, min(float(h - 1), ly))
    x0 = int(math.floor(cx))
    y0 = int(math.floor(cy))
    x1 = min(w - 1, x0 + 1)
    y1 = min(h - 1, y0 + 1)
    fx = cx - x0
    fy = cy - y0
    v00 = float(arr[y0, x0])
    v10 = float(arr[y0, x1])
    v01 = float(arr[y1, x0])
    v11 = float(arr[y1, x1])
    return (v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy) + (v01 * (1.0 - fx) + v11 * fx) * fy


def solve_rendered_n3_displacement(
    ref_x: float,
    ref_y: float,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    dx_roi: np.ndarray,
    dy_roi: np.ndarray,
) -> tuple[float, float, bool]:
    """Solve q = ref + D_inv(q) via half-relaxed fixed-point steps with strict bounds & residual validation."""
    rh, rw = y1 - y0, x1 - x0
    if rh <= 0 or rw <= 0 or dx_roi.shape != (rh, rw) or dy_roi.shape != (rh, rw):
        return (0.0, 0.0, False)
    rx = float(ref_x) - float(x0)
    ry = float(ref_y) - float(y0)
    if not (0.0 <= rx <= float(rw - 1) and 0.0 <= ry <= float(rh - 1)):
        return (0.0, 0.0, False)
    max_x = float(rw - 1)
    max_y = float(rh - 1)
    qx, qy = rx, ry
    for _ in range(64):
        sx = max(0.0, min(max_x, qx))
        sy = max(0.0, min(max_y, qy))
        d_x = _bilinear_sample_2d(dx_roi, sx, sy)
        d_y = _bilinear_sample_2d(dy_roi, sx, sy)
        if not (math.isfinite(d_x) and math.isfinite(d_y)):
            return (0.0, 0.0, False)
        tx = rx + d_x
        ty = ry + d_y
        nx = 0.5 * qx + 0.5 * tx
        ny = 0.5 * qy + 0.5 * ty
        if max(abs(nx - qx), abs(ny - qy)) < 0.005:
            qx, qy = nx, ny
            break
        qx, qy = nx, ny
    if not (0.0 <= qx <= max_x and 0.0 <= qy <= max_y):
        return (0.0, 0.0, False)
    d_x_final = _bilinear_sample_2d(dx_roi, qx, qy)
    d_y_final = _bilinear_sample_2d(dy_roi, qx, qy)
    if not (math.isfinite(d_x_final) and math.isfinite(d_y_final)):
        return (0.0, 0.0, False)
    tx_final = rx + d_x_final
    ty_final = ry + d_y_final
    if not (0.0 <= tx_final <= max_x and 0.0 <= ty_final <= max_y):
        return (0.0, 0.0, False)
    if math.hypot(qx - tx_final, qy - ty_final) > 0.5:
        return (0.0, 0.0, False)
    dx_n3 = qx - rx
    dy_n3 = qy - ry
    return (dx_n3, dy_n3, math.isfinite(dx_n3) and math.isfinite(dy_n3))


def _get_canonical_outward_normals(
    x_scale: float = 1.0,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return cached unit 3D breast outward normals (e_out_L, e_out_R) from x_scale-matched ribcage chords."""
    xs_key = round(max(0.50, min(1.0, float(x_scale))), 4)
    with _CANONICAL_REST_LOCK:
        cached = _CANONICAL_OUTWARD_NORMALS_CACHE.get(xs_key)
        if cached is not None:
            return cached
        _ensure_canonical_rest_19_locked()
        e_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        normals: dict[str, tuple[float, float, float]] = {}
        for sd in ("L", "R"):
            r19 = _CANONICAL_REST_19_CACHE[sd]
            p_med = 0.5 * (np.asarray(r19["N1"], dtype=np.float64) + np.asarray(r19["M1"], dtype=np.float64))
            p_lat = 0.5 * (np.asarray(r19["N5"], dtype=np.float64) + np.asarray(r19["M5"], dtype=np.float64))
            chord = p_lat - p_med
            v_lat = np.array([chord[0] * xs_key, 0.0, chord[2]], dtype=np.float64)
            e_lat = v_lat / max(float(np.linalg.norm(v_lat)), 1e-6)
            e_out = np.cross(e_up, e_lat)
            if e_out[2] < 0.0:
                e_out = -e_out
            e_out = e_out / max(float(np.linalg.norm(e_out)), 1e-6)
            normals[sd] = (float(e_out[0]), float(e_out[1]), float(e_out[2]))
        res = (normals["L"], normals["R"])
        if len(_CANONICAL_OUTWARD_NORMALS_CACHE) >= _CANONICAL_OUTWARD_NORMALS_CACHE_MAX:
            del _CANONICAL_OUTWARD_NORMALS_CACHE[next(iter(_CANONICAL_OUTWARD_NORMALS_CACHE))]
        _CANONICAL_OUTWARD_NORMALS_CACHE[xs_key] = res
        return res


def compute_frontal_x_scale(shot: Any) -> float:
    """Compute subject-matched lateral breast half-width scale via smooth Bayesian frontal-weight shrinkage."""
    if shot is None or str(getattr(shot, "detection_method", "")) == "manual":
        return 1.0
    try:
        ppm = float(getattr(shot, "px_per_mm", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(ppm) or ppm <= 0.0:
        return 1.0
    pose_list = getattr(shot, "pose_per_frame", None)
    if pose_list is None:
        pose_list = ()
    yaw_arr = getattr(shot, "yaw_rad", None)
    if yaw_arr is None:
        yaw_arr = ()
    n_len = int(getattr(shot, "length", len(pose_list)) or 0)
    x_samples: list[float] = []
    w_samples: list[float] = []
    n_valid = 0
    for lt_s in range(min(n_len, len(pose_list), len(yaw_arr))):
        pd_s = pose_list[lt_s]
        if not pd_s:
            continue
        l_sh_s = pd_s.get("l_sh")
        r_sh_s = pd_s.get("r_sh")
        if not l_sh_s or not r_sh_s or len(l_sh_s) < 3 or len(r_sh_s) < 3:
            continue
        if float(l_sh_s[2]) < 0.35 or float(r_sh_s[2]) < 0.35:
            continue
        yaw_val = float(yaw_arr[lt_s])
        lx = float(l_sh_s[0])
        rx = float(r_sh_s[0])
        if not (math.isfinite(yaw_val) and math.isfinite(lx) and math.isfinite(rx)):
            continue
        n_valid += 1
        c_yaw = abs(math.cos(yaw_val))
        sh_w_mm = abs(lx - rx) / ppm
        w_sh = float(_smootherstep(sh_w_mm, 28.0, 52.0))
        w_i = (c_yaw * c_yaw) * w_sh
        if w_i <= 1e-12:
            continue
        raw_half_mm = (0.5 * sh_w_mm) / max(c_yaw, 1e-6)
        raw_x = float(np.clip((0.82 * raw_half_mm) / 140.9, 0.72, 1.0))
        x_samples.append(raw_x)
        w_samples.append(w_i)
    if n_valid == 0 or not x_samples:
        return 1.0
    xa = np.asarray(x_samples, dtype=np.float64)
    wa = np.asarray(w_samples, dtype=np.float64)
    w_sum = float(np.sum(wa))
    if w_sum <= 1e-12:
        return 1.0
    mu = float(np.sum(wa * xa) / w_sum)
    for _ in range(3):
        hw = wa / np.hypot(1.0, (xa - mu) / 0.04)
        hw_sum = float(np.sum(hw))
        if hw_sum <= 1e-12:
            break
        mu = float(np.sum(hw * xa) / hw_sum)
    w_avg = w_sum / float(n_valid)
    alpha = 1.0 - math.exp(-((w_avg / 0.28) ** 2))
    return float(np.clip(1.0 + alpha * (mu - 1.0), 0.72, 1.0))


def select_primary_n3_side(
    rest_L: dict[str, tuple[float, float, float]],
    rest_R: dict[str, tuple[float, float, float]],
    side_weights: dict[str, float],
    yaw_rad: float,
    *,
    x_scale: float = 1.0,
    tilt_rad: float = 0.0,
    depth_margin_m: float = 0.025,
    preferred_side: str | None = None,
) -> str:
    """Select the primary camera-facing N3 side using pure 3D projected depth hysteresis (metres)."""
    w_L = float(side_weights.get("L", 0.0))
    w_R = float(side_weights.get("R", 0.0))
    if w_L > 1e-6 and w_R <= 1e-6:
        return "L"
    if w_R > 1e-6 and w_L <= 1e-6:
        return "R"
    xs_c = max(0.50, min(1.0, float(x_scale)))
    sy = math.sin(float(yaw_rad))
    cy = math.cos(float(yaw_rad))
    st = math.sin(float(tilt_rad))
    ct = math.cos(float(tilt_rad))
    n3_L = rest_L["N3"]
    n3_R = rest_R["N3"]
    z_L = -sy * (float(n3_L[0]) * xs_c) + cy * (st * float(n3_L[1]) + ct * float(n3_L[2]))
    z_R = -sy * (float(n3_R[0]) * xs_c) + cy * (st * float(n3_R[1]) + ct * float(n3_R[2]))
    margin = max(0.0, float(depth_margin_m))
    if (z_R - z_L) > margin:
        return "R"
    if (z_L - z_R) > margin:
        return "L"
    if preferred_side in ("L", "R"):
        return preferred_side
    return "R" if w_R > w_L + 1e-6 else "L"


def project_primary_n3_lobe_xy(
    ox: float,
    oy: float,
    rest_L: dict[str, tuple[float, float, float]],
    rest_R: dict[str, tuple[float, float, float]],
    side_weights: dict[str, float],
    yaw_rad: float,
    tilt_rad: float,
    px_per_mm: float,
    *,
    x_scale: float = 1.0,
    preferred_side: str | None = None,
) -> tuple[float, float]:
    """Project the camera-facing primary N3 bust apex lobe from thorax origin (ox, oy) to pixel coordinates."""
    primary = select_primary_n3_side(
        rest_L,
        rest_R,
        side_weights,
        yaw_rad,
        x_scale=x_scale,
        tilt_rad=tilt_rad,
        preferred_side=preferred_side,
    )
    p_sw = {"L": 0.0, "R": 1.0} if primary == "R" else {"L": 1.0, "R": 0.0}
    return _project_n3_apex_xy(ox, oy, rest_L, rest_R, p_sw, yaw_rad, tilt_rad, px_per_mm, x_scale=x_scale)


def evaluate_rendered_n3_lobes(
    ox: float,
    oy: float,
    rest_L: dict[str, tuple[float, float, float]],
    rest_R: dict[str, tuple[float, float, float]],
    side_weights: dict[str, float],
    yaw_rad: float,
    tilt_rad: float,
    px_per_mm: float,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    dx_roi: np.ndarray,
    dy_roi: np.ndarray,
    *,
    x_scale: float = 1.0,
    preferred_side: str | None = None,
) -> tuple[float, float, float, float, bool]:
    """Evaluate actual rendered N3 apex (apex_x, apex_y, dx_n3, dy_n3, valid), picking lobe deterministically from 3D depth."""
    ax, ay = project_primary_n3_lobe_xy(
        ox,
        oy,
        rest_L,
        rest_R,
        side_weights,
        yaw_rad,
        tilt_rad,
        px_per_mm,
        x_scale=x_scale,
        preferred_side=preferred_side,
    )
    dx_n3, dy_n3, ok = solve_rendered_n3_displacement(ax, ay, x0, y0, x1, y1, dx_roi, dy_roi)
    return (ax, ay, dx_n3, dy_n3, ok)


def _get_ellipse_kernel(k_sz: int) -> np.ndarray:
    sz = max(1, int(k_sz))
    with _ELLIPSE_CACHE_LOCK:
        k = _ELLIPSE_CACHE.get(sz)
        if k is not None:
            return k
    k_new = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sz, sz))
    with _ELLIPSE_CACHE_LOCK:
        existing = _ELLIPSE_CACHE.get(sz)
        if existing is not None:
            return existing
        if len(_ELLIPSE_CACHE) >= _ELLIPSE_CACHE_MAX:
            for old_k in list(_ELLIPSE_CACHE.keys()):
                if old_k not in (5, 7, 9):
                    del _ELLIPSE_CACHE[old_k]
                    break
            else:
                _ELLIPSE_CACHE.clear()
        _ELLIPSE_CACHE[sz] = k_new
        return k_new


def _smoothstep(x: float | np.ndarray, edge0: float, edge1: float):
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _smootherstep(x: float | np.ndarray, edge0: float, edge1: float):
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _side_visibility_weights_for_yaw(
    yaw_rad: float,
    *,
    x_scale: float = 1.0,
    tilt_rad: float = 0.0,
) -> dict[str, float]:
    """Pure 3D outward-normal per-side visibility weights via R(yaw, tilt) (matching surface3d.py)."""
    y_f = float(yaw_rad)
    t_f = float(tilt_rad)
    cy = math.cos(y_f)
    sy = math.sin(y_f)
    ct = math.cos(t_f)
    st = math.sin(t_f)
    e_out_L, e_out_R = _get_canonical_outward_normals(x_scale=x_scale)
    n_out_w_L = -sy * e_out_L[0] + cy * (st * e_out_L[1] + ct * e_out_L[2])
    n_out_w_R = -sy * e_out_R[0] + cy * (st * e_out_R[1] + ct * e_out_R[2])
    w_L = float(_smootherstep(n_out_w_L, -0.34, 0.02))
    w_R = float(_smootherstep(n_out_w_R, -0.34, 0.02))
    return {"L": w_L, "R": w_R}


def _active_sides_for_weights(side_weights: dict[str, float]) -> tuple[str, ...]:
    sides = tuple(sd for sd in ("L", "R") if side_weights[sd] > 1e-6)
    return sides if sides else ("R",)


def _project_3d_to_canonical_mm(
    pt_m: tuple[float, float, float],
    yaw_rad: float,
    tilt_rad: float,
) -> tuple[float, float]:
    """Rotate 3D thorax-frame point (m) around midline (0,0,0) by yaw(t): u = x*cos(yaw) + z*sin(yaw), v = -y."""
    x, y, z = pt_m
    ct, st = math.cos(tilt_rad), math.sin(tilt_rad)
    z_t = z * ct + y * st
    y_t = -z * st + y * ct
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    u_mm = (x * cy + z_t * sy) * 1000.0
    v_mm = (-y_t) * 1000.0
    return (u_mm, v_mm)


def _project_n3_apex_xy(
    ox: float,
    oy: float,
    rest_L: dict[str, tuple[float, float, float]],
    rest_R: dict[str, tuple[float, float, float]],
    side_weights: dict[str, float],
    yaw_rad: float,
    tilt_rad: float,
    px_per_mm: float,
    *,
    x_scale: float = 1.0,
) -> tuple[float, float]:
    """Project the simulated N3 bust apex (or L/R apex midpoint) from thorax origin (ox, oy) to pixel coordinates."""
    xs_c = max(0.50, min(1.0, float(x_scale)))
    w_L, w_R = side_weights["L"], side_weights["R"]
    w_sum = max(w_L + w_R, 1e-6)
    n3l, n3r = rest_L["N3"], rest_R["N3"]
    ref_pt = (
        ((w_L * n3l[0] + w_R * n3r[0]) / w_sum) * xs_c,
        (w_L * n3l[1] + w_R * n3r[1]) / w_sum,
        (w_L * n3l[2] + w_R * n3r[2]) / w_sum,
    )
    u_ref, v_ref = _project_3d_to_canonical_mm(ref_pt, yaw_rad, tilt_rad)
    return (ox + u_ref * px_per_mm, oy + v_ref * px_per_mm)


def _signed_dy_from_roi(dx_roi: np.ndarray, dy_roi: np.ndarray, *, mag2: np.ndarray | None = None) -> float:
    """Compute dominant signed vertical warp displacement (px) inside a post-clamp ROI."""
    if dy_roi.size == 0:
        return 0.0
    m2 = (dx_roi * dx_roi + dy_roi * dy_roi) if mag2 is None else mag2
    active = m2 > np.float32(0.0625)
    vals = dy_roi[active] if active.any() else dy_roi.ravel()
    if vals.size == 0:
        return 0.0
    neg, pos = np.percentile(vals, (5.0, 95.0))
    pos_f, neg_f = float(pos), float(neg)
    return pos_f if abs(pos_f) >= abs(neg_f) else neg_f


def _thorax_origin_from_anchor(
    anchor_x: float,
    anchor_y: float,
    anchor_type: str,
    rest_L: dict[str, tuple[float, float, float]],
    rest_R: dict[str, tuple[float, float, float]],
    side_weights: dict[str, float],
    yaw_rad: float,
    tilt_rad: float,
    px_per_mm: float,
    *,
    x_scale: float = 1.0,
) -> tuple[float, float]:
    """Dynamically resolve 2D thorax midline origin from model.rest using 3D normal visibility weights."""
    if anchor_type == "thorax_midline":
        return (anchor_x, anchor_y)
    xs_c = max(0.50, min(1.0, float(x_scale)))
    w_L, w_R = side_weights["L"], side_weights["R"]
    w_sum = max(w_L + w_R, 1e-6)
    n3l, n3r = rest_L["N3"], rest_R["N3"]
    ref_pt = (
        ((w_L * n3l[0] + w_R * n3r[0]) / w_sum) * xs_c,
        (w_L * n3l[1] + w_R * n3r[1]) / w_sum,
        (w_L * n3l[2] + w_R * n3r[2]) / w_sum,
    )
    u_ref, v_ref = _project_3d_to_canonical_mm(ref_pt, yaw_rad, tilt_rad)
    return (anchor_x - u_ref * px_per_mm, anchor_y - v_ref * px_per_mm)
