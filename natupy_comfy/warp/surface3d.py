"""3D anatomical chest-wall hinge-rotation + translation dome field generator with diffeomorphic SVF integration."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import numpy as np

from .svf import SVFMetrics, integrate_svf
from .tps import _smootherstep, _smoothstep, get_canonical_rest_19

_CANONICAL_U_MIN: float = -245.0
_CANONICAL_U_MAX: float = 245.0
_CANONICAL_V_MIN: float = -165.0
_CANONICAL_V_MAX: float = 165.0

_HINGE_L_MM: float = 118.0
_HINGE_BETA: float = 0.80
_HINGE_LOWER_OUT_SCALE: float = 0.32
_HINGE_UPPER_OUT_SCALE: float = 2.25
_FORE_AFT_DAMP: float = 0.40
_LAT_DAMP: float = 0.65
_SOFT_Z_TAU_MM: float = 38.0
_BELL_SAT_K: float = 0.45
_BELL_SAT_NORM: float = math.sqrt(1.0 + _BELL_SAT_K)

_FRAME_CACHE_LOCK = threading.Lock()
_FRAME_CACHE: dict[tuple[str, float], _BreastFrame3D] = {}

_CANONICAL_GRID_LOCK = threading.Lock()
_CANONICAL_GRID_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] = {}


def rotation_matrix_3d(yaw_rad: float, tilt_rad: float) -> np.ndarray:
    """Orthogonal 3x3 matrix mapping thorax (x=left, y=up, z=forward) -> camera (u=right, v=down, w=to-cam)."""
    cy = math.cos(float(yaw_rad))
    sy = math.sin(float(yaw_rad))
    ct = math.cos(float(tilt_rad))
    st = math.sin(float(tilt_rad))
    return np.array(
        [
            [cy, sy * st, sy * ct],
            [0.0, -ct, st],
            [-sy, cy * st, cy * ct],
        ],
        dtype=np.float32,
    )


@dataclass(frozen=True)
class _BreastFrame3D:
    side: str
    sgn: float
    x_scale: float
    e_lat: np.ndarray  # (3,) float64
    e_up: np.ndarray  # (3,) float64
    e_out: np.ndarray  # (3,) float64
    p_base: np.ndarray  # (3,) float64 mm
    p_n3: np.ndarray  # (3,) float64 mm
    c_3d: np.ndarray  # (3,) float64 mm
    Q0: np.ndarray  # (3, 3) float64 mm^2
    p_hinge: np.ndarray  # (3,) float64 mm


def _build_breast_frame_3d(side: str, x_scale: float = 1.0) -> _BreastFrame3D:
    """Build and cache the anatomical 3D local breast frame and ellipsoid covariance for one side."""
    sd = "L" if str(side).upper() == "L" else "R"
    xs = float(np.clip(float(x_scale), 0.50, 1.0))
    xs_key = round(xs, 4)
    key = (sd, xs_key)
    with _FRAME_CACHE_LOCK:
        cached = _FRAME_CACHE.get(key)
        if cached is not None:
            return cached

    rest19_L, rest19_R = get_canonical_rest_19()
    raw = rest19_L if sd == "L" else rest19_R
    c19 = {
        pt: np.array([xyz[0] * 1000.0 * xs_key, xyz[1] * 1000.0, xyz[2] * 1000.0], dtype=np.float64)
        for pt, xyz in raw.items()
    }

    p_med = 0.5 * (c19["N1"] + c19["M1"])
    p_lat = 0.5 * (c19["N5"] + c19["M5"])
    chord = p_lat - p_med
    v_lat = np.array([chord[0], 0.0, chord[2]], dtype=np.float64)
    v_lat_norm = float(np.linalg.norm(v_lat))
    e_lat = v_lat / max(v_lat_norm, 1e-6)
    e_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e_out = np.cross(e_up, e_lat)
    if e_out[2] < 0.0:
        e_out = -e_out
    e_out = e_out / max(float(np.linalg.norm(e_out)), 1e-6)

    B = np.column_stack([e_lat, e_up, e_out])
    p_base = 0.5 * (p_med + p_lat)
    p_n3 = c19["N3"]
    p_core = 0.45 * c19["N2"] + 0.55 * c19["N3"]
    c_3d = p_core + np.array([0.0, -6.5, 0.0], dtype=np.float64) - 8.0 * e_out

    half_lat = 0.5 * float(np.linalg.norm(chord))
    r_lat = half_lat * 1.04
    r_up = 112.0
    r_out = max(72.0, float(np.dot(p_n3 - p_base, e_out)) + 12.0)
    Q0 = B @ np.diag([r_lat * r_lat, r_up * r_up, r_out * r_out]) @ B.T
    p_hinge = p_n3 - _HINGE_L_MM * e_out

    frame = _BreastFrame3D(
        side=sd,
        sgn=1.0 if sd == "L" else -1.0,
        x_scale=xs_key,
        e_lat=e_lat,
        e_up=e_up,
        e_out=e_out,
        p_base=p_base,
        p_n3=p_n3,
        c_3d=c_3d,
        Q0=Q0,
        p_hinge=p_hinge,
    )
    with _FRAME_CACHE_LOCK:
        _FRAME_CACHE[key] = frame
    return frame


def _get_canonical_grid(grid_n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Return cached (ug, vg, border_taper, step_u, step_v) on the canonical thoracic domain."""
    n = max(8, int(grid_n))
    with _CANONICAL_GRID_LOCK:
        cached = _CANONICAL_GRID_CACHE.get(n)
        if cached is not None:
            return cached
        us = np.linspace(_CANONICAL_U_MIN, _CANONICAL_U_MAX, n, dtype=np.float64)
        vs = np.linspace(_CANONICAL_V_MIN, _CANONICAL_V_MAX, n, dtype=np.float64)
        step_u = float(us[1] - us[0])
        step_v = float(vs[1] - vs[0])
        ug, vg = np.meshgrid(us, vs)
        idx = np.minimum(np.arange(n, dtype=np.float64), np.arange(n - 1, -1, -1, dtype=np.float64))
        taper_1d = _smootherstep(idx, 1.0, 3.5)
        border_taper = np.outer(taper_1d, taper_1d)
        res = (ug, vg, border_taper, step_u, step_v)
        if len(_CANONICAL_GRID_CACHE) >= 16:
            _CANONICAL_GRID_CACHE.clear()
        _CANONICAL_GRID_CACHE[n] = res
        return res


@dataclass
class Surface3DFieldResult:
    """Coarse-grid inverse displacement field, dome support, strain diagnostics, and 3D visibility."""

    u_min: float
    u_max: float
    v_min: float
    v_max: float
    step_u: float
    step_v: float
    gh: int
    gw: int
    du_inv_mm: np.ndarray
    dv_inv_mm: np.ndarray
    support_coarse: np.ndarray
    latent_coarse: np.ndarray
    abs_log_det_j_coarse: np.ndarray
    strain_ratio_coarse: np.ndarray
    svf_metrics: SVFMetrics
    active_sides: tuple[str, ...]
    side_vis_3d: dict[str, float]


@dataclass(frozen=True)
class _ProjectedGridGeometry:
    """Static view-dependent 3D ellipsoid projection and pre-blended linear hinge basis for one pose."""

    yaw_rad: float
    tilt_rad: float
    x_scale: float
    grid_n: int
    step_u: float
    step_v: float
    e_lat_L: np.ndarray
    e_up_L: np.ndarray
    e_out_L: np.ndarray
    e_lat_R: np.ndarray
    e_up_R: np.ndarray
    e_out_R: np.ndarray
    e_lat_uv_L: np.ndarray
    e_out_uv_L: np.ndarray
    e_lat_uv_R: np.ndarray
    e_out_uv_R: np.ndarray
    alpha_L: np.ndarray  # (gh, gw) float32
    alpha_R: np.ndarray  # (gh, gw) float32
    hinge_x_L: np.ndarray  # (gh, gw) float32
    hinge_y_L: np.ndarray  # (gh, gw) float32
    hinge_x_R: np.ndarray  # (gh, gw) float32
    hinge_y_R: np.ndarray  # (gh, gw) float32
    support_coarse: np.ndarray  # (gh, gw) float32
    side_vis_3d: dict[str, float]
    active_sides: tuple[str, ...]


def _project_side_geometry(
    frame: _BreastFrame3D,
    M: np.ndarray,
    ug: np.ndarray,
    vg: np.ndarray,
    xs: float,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Analytically project one 3D anatomical breast ellipsoid and hinge lever arms onto the canonical grid."""
    Q_cam = M @ frame.Q0 @ M.T
    c_cam = M @ frame.c_3d
    q00 = float(Q_cam[0, 0])
    q01 = float(Q_cam[0, 1])
    q11 = float(Q_cam[1, 1])
    det_q = max(q00 * q11 - q01 * q01, 1e-9)
    inv_det = 1.0 / det_q
    qi00 = q11 * inv_det
    qi01 = -q01 * inv_det
    qi11 = q00 * inv_det

    qw0 = float(Q_cam[2, 0])
    qw1 = float(Q_cam[2, 1])
    kw0 = qw0 * qi00 + qw1 * qi01
    kw1 = qw0 * qi01 + qw1 * qi11

    du = ug - float(c_cam[0])
    dv = vg - float(c_cam[1])
    d_uv_sq = qi00 * (du * du) + (2.0 * qi01) * (du * dv) + qi11 * (dv * dv)
    d_uv = np.sqrt(np.maximum(d_uv_sq, 0.0))
    w_mid = float(c_cam[2]) + kw0 * du + kw1 * dv

    # Reconstruct 3D mid-plane point X_mid = (u, v, w_mid) @ M (orthogonal inverse of M @ X).
    X0 = ug * M[0, 0] + vg * M[1, 0] + w_mid * M[2, 0]
    X1 = ug * M[0, 1] + vg * M[1, 1] + w_mid * M[2, 1]
    X2 = ug * M[0, 2] + vg * M[1, 2] + w_mid * M[2, 2]

    e_out = frame.e_out
    p_base = frame.p_base
    out_from_base = (
        (X0 - p_base[0]) * e_out[0]
        + (X1 - p_base[1]) * e_out[1]
        + (X2 - p_base[2]) * e_out[2]
    )
    lat_coord = (frame.sgn / xs) * X0

    phi_dome = 1.0 - _smootherstep(d_uv, 0.0, 1.0)
    clav = 1.0 - _smootherstep(X1, 80.0, 120.0)
    imf = _smootherstep(X1, -94.0, -50.0)
    wall = _smootherstep(out_from_base, -40.0, 10.0)
    front = 1.0 - _smootherstep(out_from_base, 68.0, 92.0)
    med = _smootherstep(lat_coord, -8.0, 40.0)
    lat = 1.0 - _smootherstep(lat_coord, 122.0, 158.0)
    phi = phi_dome * clav * imf * wall * front * med * lat

    # Evaluate exact full phi_n3 and calibrated hinge lever arm L_n3 at X_mid(n3).
    n3_cam = M @ frame.p_n3
    du_n3 = float(n3_cam[0] - c_cam[0])
    dv_n3 = float(n3_cam[1] - c_cam[1])
    d_uv_n3 = math.sqrt(max(0.0, qi00 * du_n3 * du_n3 + 2.0 * qi01 * du_n3 * dv_n3 + qi11 * dv_n3 * dv_n3))
    w_mid_n3 = float(c_cam[2]) + kw0 * du_n3 + kw1 * dv_n3
    x_n3 = np.array([float(n3_cam[0]), float(n3_cam[1]), w_mid_n3], dtype=np.float64) @ M

    out_n3 = float(np.dot(x_n3 - p_base, e_out))
    lat_n3 = (frame.sgn / xs) * float(x_n3[0])
    phi_n3 = float(
        (1.0 - _smootherstep(d_uv_n3, 0.0, 1.0))
        * (1.0 - _smootherstep(float(x_n3[1]), 80.0, 120.0))
        * _smootherstep(float(x_n3[1]), -94.0, -50.0)
        * _smootherstep(out_n3, -40.0, 10.0)
        * (1.0 - _smootherstep(out_n3, 68.0, 92.0))
        * _smootherstep(lat_n3, -8.0, 40.0)
        * (1.0 - _smootherstep(lat_n3, 122.0, 158.0))
    )
    gain_n3 = 1.0 / max(phi_n3, 0.50)
    phi_scaled = phi * gain_n3
    phi_norm = (phi_scaled / np.sqrt(1.0 + _BELL_SAT_K * (phi_scaled * phi_scaled))) * _BELL_SAT_NORM

    p_hinge = frame.p_hinge
    L_n3 = float(np.clip(float(np.dot(x_n3 - p_hinge, e_out)), 60.0, 180.0))

    # Pure 3D back-face outward-normal visibility (zero yaw thresholds).
    # A protruding 3D breast hemisphere extends ~20 deg medially beyond the ribcage chord normal e_out,
    # so its true grazing horizon is n_out_w ≈ -0.34 (-sin 20 deg).
    n_out_w = float((M @ e_out)[2])
    vis_3d = float(_smootherstep(n_out_w, -0.34, 0.02))

    # Hinge kinematics lever arms (r_out, r_up) relative to p_hinge with smooth asymmetric upper/lower swing.
    r_out = (
        (X0 - p_hinge[0]) * e_out[0]
        + (X1 - p_hinge[1]) * e_out[1]
        + (X2 - p_hinge[2]) * e_out[2]
    )
    r_up = X1 - p_hinge[1]
    omega_per_cup = _HINGE_BETA / L_n3
    coeff_up = (1.0 - _HINGE_BETA) + omega_per_cup * np.clip(r_out, 0.25 * L_n3, 1.35 * L_n3)
    r_up_c = np.clip(r_up, -82.0, 82.0)
    w_up = 0.5 * (1.0 + np.tanh(r_up_c * (1.0 / 24.0)))
    out_gain = _HINGE_LOWER_OUT_SCALE * (1.0 - w_up) + _HINGE_UPPER_OUT_SCALE * w_up
    coeff_out_from_up = -omega_per_cup * r_up_c * out_gain

    M_uv = M[:2, :]
    e_lat_uv = M_uv @ frame.e_lat
    e_up_uv = M_uv @ frame.e_up
    e_out_uv = M_uv @ e_out
    hinge_u = coeff_up * e_up_uv[0] + coeff_out_from_up * e_out_uv[0]
    hinge_v = coeff_up * e_up_uv[1] + coeff_out_from_up * e_out_uv[1]

    return (phi_norm, w_mid, vis_3d, hinge_u, hinge_v, e_lat_uv, e_out_uv)


def _compute_projected_geometry(
    yaw_rad: float,
    tilt_rad: float,
    x_scale: float,
    grid_n: int,
) -> _ProjectedGridGeometry:
    """Compute exact continuous view-dependent 3D surface projection for (yaw_rad, tilt_rad, x_scale, grid_n)."""
    yaw_f = float(yaw_rad)
    tilt_f = float(tilt_rad)
    xs = float(np.clip(float(x_scale), 0.50, 1.0))
    n = max(8, int(grid_n))

    ug, vg, border_taper, step_u, step_v = _get_canonical_grid(n)
    M = rotation_matrix_3d(yaw_f, tilt_f).astype(np.float64)

    frame_L = _build_breast_frame_3d("L", xs)
    frame_R = _build_breast_frame_3d("R", xs)

    phi_L, w_mid_L, vis_L, hinge_u_L, hinge_v_L, e_lat_uv_L, e_out_uv_L = _project_side_geometry(
        frame_L, M, ug, vg, xs
    )
    phi_R, w_mid_R, vis_R, hinge_u_R, hinge_v_R, e_lat_uv_R, e_out_uv_R = _project_side_geometry(
        frame_R, M, ug, vg, xs
    )

    # Singularity-free C^inf soft-Z L/R blending.
    wL = phi_L * vis_L
    wR = phi_R * vis_R
    z_ref = 0.5 * (w_mid_L + w_mid_R)
    inv_tau = 1.0 / _SOFT_Z_TAU_MM
    sL = wL * np.exp(np.clip((w_mid_L - z_ref) * inv_tau, -20.0, 20.0))
    sR = wR * np.exp(np.clip((w_mid_R - z_ref) * inv_tau, -20.0, 20.0))

    union_phi = (1.0 - (1.0 - wL) * (1.0 - wR)) * border_taper
    denom = sL + sR + 1e-8
    alpha_L = (union_phi * (sL / denom)).astype(np.float32)
    alpha_R = (union_phi * (sR / denom)).astype(np.float32)

    hinge_x_L = (alpha_L * hinge_u_L).astype(np.float32)
    hinge_y_L = (alpha_L * hinge_v_L).astype(np.float32)
    hinge_x_R = (alpha_R * hinge_u_R).astype(np.float32)
    hinge_y_R = (alpha_R * hinge_v_R).astype(np.float32)
    support_coarse = np.clip(union_phi, 0.0, 1.0).astype(np.float32)

    side_vis_3d = {"L": float(vis_L), "R": float(vis_R)}
    active_sides = tuple(sd for sd in ("L", "R") if side_vis_3d[sd] > 1e-4)
    if not active_sides:
        active_sides = ("R",)

    return _ProjectedGridGeometry(
        yaw_rad=yaw_f,
        tilt_rad=tilt_f,
        x_scale=xs,
        grid_n=n,
        step_u=step_u,
        step_v=step_v,
        e_lat_L=frame_L.e_lat,
        e_up_L=frame_L.e_up,
        e_out_L=frame_L.e_out,
        e_lat_R=frame_R.e_lat,
        e_up_R=frame_R.e_up,
        e_out_R=frame_R.e_out,
        e_lat_uv_L=e_lat_uv_L,
        e_out_uv_L=e_out_uv_L,
        e_lat_uv_R=e_lat_uv_R,
        e_out_uv_R=e_out_uv_R,
        alpha_L=alpha_L,
        alpha_R=alpha_R,
        hinge_x_L=hinge_x_L,
        hinge_y_L=hinge_y_L,
        hinge_x_R=hinge_x_R,
        hinge_y_R=hinge_y_R,
        support_coarse=support_coarse,
        side_vis_3d=side_vis_3d,
        active_sides=active_sides,
    )


class Surface3DGeometryCache:
    """Exact-tolerance LRU cache for projected static 3D grid geometry (zero angle quantization)."""

    def __init__(self, max_entries: int = 16, tol: float = 1e-4) -> None:
        self._max_entries = max(1, int(max_entries))
        self._tol = float(tol)
        self._entries: list[_ProjectedGridGeometry] = []
        self._lock = threading.Lock()

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def get_or_build(
        self,
        yaw_rad: float,
        tilt_rad: float,
        x_scale: float,
        grid_n: int,
    ) -> _ProjectedGridGeometry:
        yaw_f = float(yaw_rad)
        tilt_f = float(tilt_rad)
        xs = float(np.clip(float(x_scale), 0.50, 1.0))
        n = max(8, int(grid_n))
        tol = self._tol

        with self._lock:
            for idx, entry in enumerate(self._entries):
                if (
                    entry.grid_n == n
                    and abs(entry.yaw_rad - yaw_f) <= tol
                    and abs(entry.tilt_rad - tilt_f) <= tol
                    and abs(entry.x_scale - xs) <= tol
                ):
                    if idx != 0:
                        self._entries.insert(0, self._entries.pop(idx))
                    return entry

        geom = _compute_projected_geometry(yaw_f, tilt_f, xs, n)
        with self._lock:
            self._entries.insert(0, geom)
            if len(self._entries) > self._max_entries:
                del self._entries[self._max_entries :]
        return geom


def _extract_core_disp_mm(
    disp_mm: dict[str, tuple[float, float, float] | np.ndarray] | None,
    scale: float,
) -> tuple[float, float, float]:
    """Extract coherent 3D core displacement d_core = (0.86*N3 + 0.07*M3 + 0.07*B3) * scale."""
    sc = float(scale)
    if not disp_mm or not math.isfinite(sc) or abs(sc) < 1e-12:
        return (0.0, 0.0, 0.0)
    n3 = disp_mm.get("N3")
    if n3 is None:
        n3_v = (0.0, 0.0, 0.0)
    else:
        n3_v = (float(n3[0]), float(n3[1]), float(n3[2]))
    m3 = disp_mm.get("M3")
    m3_v = n3_v if m3 is None else (float(m3[0]), float(m3[1]), float(m3[2]))
    b3 = disp_mm.get("B3")
    b3_v = n3_v if b3 is None else (float(b3[0]), float(b3[1]), float(b3[2]))

    dx = (0.86 * n3_v[0] + 0.07 * m3_v[0] + 0.07 * b3_v[0]) * sc
    dy = (0.86 * n3_v[1] + 0.07 * m3_v[1] + 0.07 * b3_v[1]) * sc
    dz = (0.86 * n3_v[2] + 0.07 * m3_v[2] + 0.07 * b3_v[2]) * sc
    if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
        return (0.0, 0.0, 0.0)
    return (dx, dy, dz)


def build_3d_svf_field(
    disp_L_mm: dict[str, tuple[float, float, float] | np.ndarray] | None,
    disp_R_mm: dict[str, tuple[float, float, float] | np.ndarray] | None,
    yaw_rad: float,
    tilt_rad: float,
    *,
    x_scale: float = 1.0,
    grid_n: int = 56,
    n_steps: int = 6,
    cache: Surface3DGeometryCache | None = None,
    compute_latent: bool = True,
    scale_L: float = 1.0,
    scale_R: float = 1.0,
) -> Surface3DFieldResult:
    """Build a diffeomorphic 2D inverse warp field from 3D thorax breast displacements via SVF integration."""
    geom = (
        cache.get_or_build(yaw_rad, tilt_rad, x_scale, grid_n)
        if cache is not None
        else _compute_projected_geometry(yaw_rad, tilt_rad, x_scale, grid_n)
    )
    gh = gw = geom.grid_n

    dL = _extract_core_disp_mm(disp_L_mm, scale_L)
    dR = _extract_core_disp_mm(disp_R_mm, scale_R)

    if (
        max(abs(dL[0]), abs(dL[1]), abs(dL[2]), abs(dR[0]), abs(dR[1]), abs(dR[2])) < 1e-7
    ):
        du_inv = np.zeros((gh, gw), dtype=np.float32)
        dv_inv = np.zeros((gh, gw), dtype=np.float32)
        abs_log_det_j = np.zeros((gh, gw), dtype=np.float32)
        strain_ratio = np.ones((gh, gw), dtype=np.float32)
        svf_metrics = SVFMetrics()
    else:
        c_lat_L = dL[0] * geom.e_lat_L[0] + dL[1] * geom.e_lat_L[1] + dL[2] * geom.e_lat_L[2]
        c_up_L = dL[0] * geom.e_up_L[0] + dL[1] * geom.e_up_L[1] + dL[2] * geom.e_up_L[2]
        c_out_L = dL[0] * geom.e_out_L[0] + dL[1] * geom.e_out_L[1] + dL[2] * geom.e_out_L[2]

        c_lat_R = dR[0] * geom.e_lat_R[0] + dR[1] * geom.e_lat_R[1] + dR[2] * geom.e_lat_R[2]
        c_up_R = dR[0] * geom.e_up_R[0] + dR[1] * geom.e_up_R[1] + dR[2] * geom.e_up_R[2]
        c_out_R = dR[0] * geom.e_out_R[0] + dR[1] * geom.e_out_R[1] + dR[2] * geom.e_out_R[2]

        kx_L = np.float32(
            c_lat_L * _LAT_DAMP * geom.e_lat_uv_L[0] + c_out_L * _FORE_AFT_DAMP * geom.e_out_uv_L[0]
        )
        ky_L = np.float32(
            c_lat_L * _LAT_DAMP * geom.e_lat_uv_L[1] + c_out_L * _FORE_AFT_DAMP * geom.e_out_uv_L[1]
        )
        kx_R = np.float32(
            c_lat_R * _LAT_DAMP * geom.e_lat_uv_R[0] + c_out_R * _FORE_AFT_DAMP * geom.e_out_uv_R[0]
        )
        ky_R = np.float32(
            c_lat_R * _LAT_DAMP * geom.e_lat_uv_R[1] + c_out_R * _FORE_AFT_DAMP * geom.e_out_uv_R[1]
        )
        cu_L = np.float32(c_up_L)
        cu_R = np.float32(c_up_R)

        vx = kx_L * geom.alpha_L + cu_L * geom.hinge_x_L + kx_R * geom.alpha_R + cu_R * geom.hinge_x_R
        vy = ky_L * geom.alpha_L + cu_L * geom.hinge_y_L + ky_R * geom.alpha_R + cu_R * geom.hinge_y_R

        du_inv, dv_inv, abs_log_det_j, strain_ratio, svf_metrics = integrate_svf(
            vx,
            vy,
            geom.step_u,
            geom.step_v,
            direction=-1.0,
            n_steps=n_steps,
            char_len_mm=_HINGE_L_MM,
        )

    support_coarse = geom.support_coarse.copy()
    if compute_latent:
        latent_coarse = np.maximum(
            np.maximum(
                _smoothstep(support_coarse, 0.04, 0.25),
                _smoothstep(abs_log_det_j, 0.25, 0.65),
            ),
            _smoothstep(strain_ratio, 1.60, 2.50),
        ).astype(np.float32)
    else:
        latent_coarse = np.empty((0, 0), dtype=np.float32)

    return Surface3DFieldResult(
        u_min=_CANONICAL_U_MIN,
        u_max=_CANONICAL_U_MAX,
        v_min=_CANONICAL_V_MIN,
        v_max=_CANONICAL_V_MAX,
        step_u=geom.step_u,
        step_v=geom.step_v,
        gh=gh,
        gw=gw,
        du_inv_mm=du_inv,
        dv_inv_mm=dv_inv,
        support_coarse=support_coarse,
        latent_coarse=latent_coarse,
        abs_log_det_j_coarse=abs_log_det_j,
        strain_ratio_coarse=strain_ratio,
        svf_metrics=svf_metrics,
        active_sides=geom.active_sides,
        side_vis_3d=dict(geom.side_vis_3d),
    )
