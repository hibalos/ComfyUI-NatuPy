"""Canonical single-side TPS basis, 3D-to-canonical projection, thorax origin, and N3 apex helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..physics import MOVING_CONTROL_POINTS

_ELLIPSE_5X5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_ELLIPSE_7X7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
_ELLIPSE_9X9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
_ELLIPSE_CACHE: dict[int, np.ndarray] = {5: _ELLIPSE_5X5, 7: _ELLIPSE_7X7, 9: _ELLIPSE_9X9}


def _get_ellipse_kernel(k_sz: int) -> np.ndarray:
    k = _ELLIPSE_CACHE.get(k_sz)
    if k is None:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
        _ELLIPSE_CACHE[k_sz] = k
    return k


def _smoothstep(x: float | np.ndarray, edge0: float, edge1: float):
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _side_visibility_weights_for_yaw(yaw_rad: float) -> dict[str, float]:
    """C1-smooth per-side visibility weights across 50..70 deg yaw (ZERO jump at 70 deg!)."""
    deg = math.degrees(math.atan2(math.sin(yaw_rad), math.cos(yaw_rad)))
    w_L = float(1.0 - _smoothstep(deg, 50.0, 70.0))
    w_R = float(1.0 - _smoothstep(-deg, 50.0, 70.0))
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
) -> tuple[float, float]:
    """Dynamically resolve 2D thorax midline origin from model.rest (smooth across 50..70 deg yaw)."""
    if anchor_type == "thorax_midline":
        return (anchor_x, anchor_y)
    w_L, w_R = side_weights["L"], side_weights["R"]
    w_sum = max(w_L + w_R, 1e-6)
    n3l, n3r = rest_L["N3"], rest_R["N3"]
    ref_pt = (
        (w_L * n3l[0] + w_R * n3r[0]) / w_sum,
        (w_L * n3l[1] + w_R * n3r[1]) / w_sum,
        (w_L * n3l[2] + w_R * n3r[2]) / w_sum,
    )
    u_ref, v_ref = _project_3d_to_canonical_mm(ref_pt, yaw_rad, tilt_rad)
    return (anchor_x - u_ref * px_per_mm, anchor_y - v_ref * px_per_mm)


@dataclass
class _SingleSideTPSBasis:
    """Precomputed canonical 12-point TPS linear basis for ONE breast ('L' or 'R')."""

    side: str
    yaw_rad: float
    tilt_rad: float
    ctrl_rest_mm: np.ndarray  # (12, 2)
    u_min: float
    u_max: float
    v_min: float
    v_max: float
    step_u: float
    step_v: float
    gh: int
    gw: int
    basis: np.ndarray  # (gh, gw, 12) float32
    taper_coarse: np.ndarray  # (gh, gw) float32
    outer_rim_coarse: np.ndarray  # (gh, gw) float32
    chest_mask_coarse: np.ndarray  # (gh, gw) float32
    latent_core_coarse: np.ndarray  # (gh, gw) float32
    n3_idx: int
    x_scale: float = 1.0
    gi_x: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.float32))
    gi_y: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.float32))


def _build_single_side_tps_basis(
    side: str,
    rest_side: dict[str, tuple[float, float, float]],
    yaw_rad: float,
    tilt_rad: float,
    *,
    grid_n: int = 44,
    reg_lambda: float = 1600.0,
    x_scale: float = 1.0,
) -> _SingleSideTPSBasis:
    xs_c = max(0.50, min(1.0, float(x_scale)))
    ctrl_pts: list[tuple[float, float]] = []
    n3_idx = 0
    for j, k in enumerate(MOVING_CONTROL_POINTS):
        if k == "N3":
            n3_idx = j
        rx_m, ry_m, rz_m = rest_side[k]
        ctrl_pts.append(_project_3d_to_canonical_mm((rx_m * xs_c, ry_m, rz_m), yaw_rad, tilt_rad))

    P = np.asarray(ctrl_pts, dtype=np.float64)
    m = P.shape[0]
    cu, cv = float(np.mean(P[:, 0])), float(np.mean(P[:, 1]))
    rx = max(0.5 * float(np.ptp(P[:, 0])) + 24.0, 44.0)
    ry = max(0.5 * float(np.ptp(P[:, 1])) + 44.0, 68.0)

    angles = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    ring = np.stack([cu + rx * 1.22 * np.cos(angles), cv + ry * 1.26 * np.sin(angles)], axis=1)
    u_min, u_max = cu - rx * 1.34, cu + rx * 1.34
    v_min, v_max = cv - ry * 1.36, cv + ry * 1.36
    corners = np.array([[u_min, v_min], [u_max, v_min], [u_min, v_max], [u_max, v_max]], dtype=np.float64)
    A = np.vstack([ring, corners])

    C = np.vstack([P, A])
    n_ctrl = C.shape[0]

    diff = C[:, None, :] - C[None, :, :]
    r2 = np.sum(diff * diff, axis=2)
    K = 0.5 * r2 * np.log(np.maximum(r2, 1e-12))
    np.fill_diagonal(K, 0.0)
    K += reg_lambda * np.eye(n_ctrl, dtype=np.float64)

    Q = np.concatenate([np.ones((n_ctrl, 1), dtype=np.float64), C], axis=1)
    L = np.zeros((n_ctrl + 3, n_ctrl + 3), dtype=np.float64)
    L[:n_ctrl, :n_ctrl] = K
    L[:n_ctrl, n_ctrl:] = Q
    L[n_ctrl:, :n_ctrl] = Q.T
    rhs = np.eye(n_ctrl + 3, m, dtype=np.float64)
    try:
        L_sol = np.linalg.solve(L, rhs)
    except np.linalg.LinAlgError:
        L_sol = np.linalg.pinv(L, rcond=1e-9)[:, :m]

    gh = gw = int(grid_n)
    us = np.linspace(u_min, u_max, gw, dtype=np.float64)
    vs = np.linspace(v_min, v_max, gh, dtype=np.float64)
    step_u = float(us[1] - us[0])
    step_v = float(vs[1] - vs[0])
    ug, vg = np.meshgrid(us, vs)
    G = np.stack([ug.ravel(), vg.ravel()], axis=1)

    gdiff = G[:, None, :] - C[None, :, :]
    gr2 = np.sum(gdiff * gdiff, axis=2)
    Kg = 0.5 * gr2 * np.log(np.maximum(gr2, 1e-12))
    Qg = np.concatenate([np.ones((G.shape[0], 1), dtype=np.float64), G], axis=1)
    Eg = np.concatenate([Kg, Qg], axis=1)

    basis = (Eg @ L_sol).reshape(gh, gw, m).astype(np.float32)

    nd = np.hypot((ug - cu) / max(rx, 1.0), (vg - cv) / max(ry, 1.0))
    taper_coarse = (1.0 - _smoothstep(nd, 0.85, 1.24)).astype(np.float32)
    outer_rim_coarse = (1.0 - _smoothstep(nd, 1.12, 1.26)).astype(np.float32)
    chest_mask_coarse = (1.0 - _smoothstep(nd, 0.82, 1.26)).astype(np.float32)
    latent_core_coarse = (1.0 - _smoothstep(nd, 1.08, 1.32)).astype(np.float32)

    gi_x, gi_y = np.meshgrid(np.arange(gw, dtype=np.float32), np.arange(gh, dtype=np.float32))
    return _SingleSideTPSBasis(
        side=side,
        yaw_rad=yaw_rad,
        tilt_rad=tilt_rad,
        ctrl_rest_mm=P,
        u_min=u_min,
        u_max=u_max,
        v_min=v_min,
        v_max=v_max,
        step_u=step_u,
        step_v=step_v,
        gh=gh,
        gw=gw,
        basis=basis,
        taper_coarse=taper_coarse,
        outer_rim_coarse=outer_rim_coarse,
        chest_mask_coarse=chest_mask_coarse,
        latent_core_coarse=latent_core_coarse,
        n3_idx=n3_idx,
        x_scale=xs_c,
        gi_x=gi_x,
        gi_y=gi_y,
    )
