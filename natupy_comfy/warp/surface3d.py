"""3D anatomical chest-wall hinge-rotation + 3-zone FEM velocity dome field generator with diffeomorphic SVF integration."""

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
_CANONICAL_VOL_ML: float = 534.21

_HINGE_L_MM: float = 118.0
_HINGE_BETA: float = 0.80
_HINGE_LOWER_OUT_SCALE: float = 0.60
_HINGE_UPPER_OUT_SCALE: float = 0.20
_HINGE_SAG_LOWER_OUT_SCALE: float = 1.20
_HINGE_SAG_UPPER_OUT_SCALE: float = 0.20
_DOME_UP_OUT_CORR: float = -0.50
_FORE_AFT_DAMP: float = 0.85
_LAT_DAMP: float = 0.82
_LAT_SHEAR_GAIN: float = 0.22
_SOFT_Z_TAU_MM: float = 20.0
_PHI_CAP_KNEE: float = 0.94

_FRAME_CACHE_LOCK = threading.Lock()
_FRAME_CACHE_MAX = 64
_FRAME_CACHE: dict[tuple[str, float, float], _BreastFrame3D] = {}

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


def _normalize_volume_ml(volume_ml: float | None) -> float:
    if volume_ml is None:
        return _CANONICAL_VOL_ML
    vf = float(volume_ml)
    if not math.isfinite(vf) or vf <= 0.0:
        return _CANONICAL_VOL_ML
    return float(np.clip(vf, 100.0, 1200.0))


@dataclass(frozen=True)
class _BreastFrame3D:
    side: str
    sgn: float
    x_scale: float
    volume_ml: float
    e_lat: np.ndarray  # (3,) float64
    e_up: np.ndarray  # (3,) float64
    e_out: np.ndarray  # (3,) float64
    p_base: np.ndarray  # (3,) float64 mm
    p_n3: np.ndarray  # (3,) float64 mm
    c_3d: np.ndarray  # (3,) float64 mm
    Q0: np.ndarray  # (3, 3) float64 mm^2
    Q0_lo: np.ndarray  # (3, 3) float64 mm^2 (lower-pole IMF inward-curving covariance)
    p_hinge: np.ndarray  # (3,) float64 mm
    out_n3_mm: float
    imf_lo_mm: float
    imf_hi_mm: float


def _build_breast_frame_3d(
    side: str,
    x_scale: float = 1.0,
    volume_ml: float | None = None,
) -> _BreastFrame3D:
    """Build and cache the anatomical 3D local breast frame and volume-adaptive ellipsoid covariance."""
    sd = "L" if str(side).upper() == "L" else "R"
    xs = float(np.clip(float(x_scale), 0.50, 1.0))
    xs_key = round(xs, 4)
    vol_key = round(_normalize_volume_ml(volume_ml), 1)
    key = (sd, xs_key, vol_key)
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

    # Smooth cube-root volume scaling anchored at canonical 534.21 mL (clamped inside safe ribcage bounds).
    # Matches real NatuPy FEM rest geometry: ribcage width stays anchored (~116->120mm) so frontal coverage
    # never shrinks below canonical and never crowds fixed sleeve walls, while anterior protrusion (+z) and
    # lower-pole IMF transition depth widen smoothly with volume.
    s_v = (vol_key / _CANONICAL_VOL_ML) ** (1.0 / 3.0)
    s_v_hi = max(0.0, s_v - 1.0)
    lat_scale = float(np.clip(1.0 + 0.04 * s_v_hi, 1.0, 1.01))
    up_scale = float(np.clip(1.0 + 0.16 * s_v_hi, 1.0, 1.04))
    out_scale = float(np.clip(1.0 + 1.05 * (s_v - 1.0), 0.72, 1.25))
    imf_lo_mm = float(np.clip(-102.0 - 42.0 * s_v_hi, -111.5, -102.0))
    imf_hi_mm = -44.0

    B = np.column_stack([e_lat, e_up, e_out])
    p_base = 0.5 * (p_med + p_lat)
    p_n3_canon = c19["N3"]
    out_n3_canon = float(np.dot(p_n3_canon - p_base, e_out))
    out_n3_eff = out_n3_canon * out_scale
    delta_out = out_n3_eff - out_n3_canon
    delta_z = delta_out * float(e_out[2])

    # Keep N3 & ellipsoid center anchored in frontal (x, y) while protruding purely anteriorly (+z) with volume.
    # Place c_3d near the anatomical vertical midpoint between the upper chest slope (U3) and lower pole (B3),
    # slightly recessed along -e_out toward the breast volume centroid, and include negative (e_up, e_out)
    # covariance so the 3D ellipsoid tracks the inclined upper chest wall (+y slopes back along -e_out;
    # -y hangs forward along +e_out) uniformly across frontal, oblique, and side views.
    p_n3 = p_n3_canon + np.array([0.0, 0.0, delta_z], dtype=np.float64)
    p_core = 0.18 * c19["N2"] + 0.82 * p_n3_canon
    c_3d = p_core + np.array([0.0, 8.0, 0.25 * delta_z], dtype=np.float64) - 13.0 * e_out

    half_lat = 0.5 * float(np.linalg.norm(chord))
    r_lat = half_lat * 1.40 * lat_scale
    r_up = 190.0 * up_scale
    r_out = max(68.0, out_n3_eff + 38.0)
    cov_up_out = _DOME_UP_OUT_CORR * r_up * r_out
    Q_loc = np.array(
        [
            [r_lat * r_lat, 0.0, 0.0],
            [0.0, r_up * r_up, cov_up_out],
            [0.0, cov_up_out, r_out * r_out],
        ],
        dtype=np.float64,
    )
    Q0 = B @ Q_loc @ B.T
    # Anchor chest-wall hinge pivot on the canonical ribcage so larger protruding breasts have longer lever arm L_n3.
    p_hinge = p_n3_canon - _HINGE_L_MM * e_out
    # Pure sagittal (y, z) lower-pole IMF inward-curving covariance (preserves Q0's frontal (x, y)
    # covariance block for exact frontal L/R mirror symmetry, while curving the lower pole (-y)
    # inward back toward the inframammary fold rather than projecting forward into sub-IMF hands).
    Q0_lo = Q0.copy()
    Q0_lo[2, 2] = Q0[2, 2] * (0.78 * 0.78)
    Q0_lo[0, 2] = Q0[0, 2] * 0.78
    Q0_lo[2, 0] = Q0[2, 0] * 0.78
    cov_yz = 0.30 * math.sqrt(max(float(Q0_lo[1, 1] * Q0_lo[2, 2]), 1.0))
    Q0_lo[1, 2] = cov_yz
    Q0_lo[2, 1] = cov_yz

    frame = _BreastFrame3D(
        side=sd,
        sgn=1.0 if sd == "L" else -1.0,
        x_scale=xs_key,
        volume_ml=vol_key,
        e_lat=e_lat,
        e_up=e_up,
        e_out=e_out,
        p_base=p_base,
        p_n3=p_n3,
        c_3d=c_3d,
        Q0=Q0,
        Q0_lo=Q0_lo,
        p_hinge=p_hinge,
        out_n3_mm=out_n3_eff,
        imf_lo_mm=imf_lo_mm,
        imf_hi_mm=imf_hi_mm,
    )
    with _FRAME_CACHE_LOCK:
        if len(_FRAME_CACHE) >= _FRAME_CACHE_MAX and key not in _FRAME_CACHE:
            del _FRAME_CACHE[next(iter(_FRAME_CACHE))]
        _FRAME_CACHE[key] = frame
    return frame


def _smootherstep_f32(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Fast float32 C2 quintic smootherstep on canonical grid arrays."""
    inv = np.float32(1.0 / (hi - lo))
    t = np.clip((x - np.float32(lo)) * inv, np.float32(0.0), np.float32(1.0))
    return t * t * t * (np.float32(10.0) + t * (np.float32(-15.0) + np.float32(6.0) * t))


def _get_canonical_grid(grid_n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Return cached isotropic float32 (ug, vg, border_taper, step_u, step_v) on the canonical thoracic domain."""
    n = max(8, int(grid_n))
    with _CANONICAL_GRID_LOCK:
        cached = _CANONICAL_GRID_CACHE.get(n)
        if cached is not None:
            return cached
        u_span = _CANONICAL_U_MAX - _CANONICAL_U_MIN
        v_span = _CANONICAL_V_MAX - _CANONICAL_V_MIN
        gh = max(8, int(round(n * 0.92)))
        gw = max(8, int(round(1.0 + (gh - 1) * (u_span / v_span))))
        us = np.linspace(_CANONICAL_U_MIN, _CANONICAL_U_MAX, gw, dtype=np.float64)
        vs = np.linspace(_CANONICAL_V_MIN, _CANONICAL_V_MAX, gh, dtype=np.float64)
        step_u = float(us[1] - us[0])
        step_v = float(vs[1] - vs[0])
        ug, vg = np.meshgrid(us.astype(np.float32), vs.astype(np.float32))
        idx_v = np.minimum(np.arange(gh, dtype=np.float64), np.arange(gh - 1, -1, -1, dtype=np.float64))
        idx_u = np.minimum(np.arange(gw, dtype=np.float64), np.arange(gw - 1, -1, -1, dtype=np.float64))
        border_taper = np.outer(_smootherstep(idx_v, 1.0, 3.5), _smootherstep(idx_u, 1.0, 3.5)).astype(np.float32)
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
class _ProjectedSideBasis:
    """Pre-blended float32 3-zone + sign-asymmetric hinge basis grids for one breast side."""

    active: bool
    zone_u: np.ndarray  # (gh, gw) float32
    zone_m: np.ndarray  # (gh, gw) float32
    zone_b: np.ndarray  # (gh, gw) float32
    up_u: np.ndarray  # (gh, gw) float32
    up_m: np.ndarray  # (gh, gw) float32
    up_b: np.ndarray  # (gh, gw) float32
    hinge_out_lift: np.ndarray  # (gh, gw) float32
    hinge_out_sag: np.ndarray  # (gh, gw) float32
    shear_w: np.ndarray  # (gh, gw) float32


@dataclass(frozen=True)
class _ProjectedGridGeometry:
    """Static view-dependent 3D ellipsoid projection and pre-blended 3-zone hinge basis for one pose."""

    yaw_rad: float
    tilt_rad: float
    x_scale: float
    volume_ml: float
    grid_n: int
    gh: int
    gw: int
    step_u: float
    step_v: float
    e_lat_L: np.ndarray
    e_up_L: np.ndarray
    e_out_L: np.ndarray
    e_lat_R: np.ndarray
    e_up_R: np.ndarray
    e_out_R: np.ndarray
    e_lat_uv_L: np.ndarray
    e_up_uv_L: np.ndarray
    e_out_uv_L: np.ndarray
    e_lat_uv_R: np.ndarray
    e_up_uv_R: np.ndarray
    e_out_uv_R: np.ndarray
    basis_L: _ProjectedSideBasis
    basis_R: _ProjectedSideBasis
    support_coarse: np.ndarray  # (gh, gw) float32
    side_vis_3d: dict[str, float]
    active_sides: tuple[str, ...]


def _empty_side_basis(gh: int, gw: int) -> _ProjectedSideBasis:
    z = np.zeros((gh, gw), dtype=np.float32)
    return _ProjectedSideBasis(
        active=False,
        zone_u=z,
        zone_m=z,
        zone_b=z,
        up_u=z,
        up_m=z,
        up_b=z,
        hinge_out_lift=z,
        hinge_out_sag=z,
        shear_w=z,
    )


def _project_side_geometry(
    frame: _BreastFrame3D,
    M: np.ndarray,
    ug: np.ndarray,
    vg: np.ndarray,
    xs: float,
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    float,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Analytically project one 3D anatomical breast ellipsoid, 3-zone weights, and hinge lever arms."""
    e_out = frame.e_out
    M_uv = M[:2, :]
    e_lat_uv = M_uv @ frame.e_lat
    e_up_uv = M_uv @ frame.e_up
    e_out_uv = M_uv @ e_out

    # Pure 3D back-face outward-normal visibility (zero yaw thresholds).
    # Skip full grid ellipsoid evaluation whenever this side is strictly back-facing (vis_3d == 0.0).
    n_out_w = float((M @ e_out)[2])
    vis_3d = float(_smootherstep(n_out_w, -0.34, 0.02))
    if vis_3d <= 0.0:
        return (None, None, 0.0, None, None, None, None, None, None, None, e_lat_uv, e_up_uv, e_out_uv)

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
    q22 = float(Q_cam[2, 2])
    r_cam_z = math.sqrt(max(q22 - (qw0 * kw0 + qw1 * kw1), 0.0))

    du = ug - np.float32(c_cam[0])
    dv = vg - np.float32(c_cam[1])
    du2 = du * du
    dudv = du * dv
    dv2 = dv * dv
    d_uv_sq = np.float32(qi00) * du2 + np.float32(2.0 * qi01) * dudv + np.float32(qi11) * dv2
    d_uv = np.sqrt(np.maximum(d_uv_sq, np.float32(0.0)))
    w_mid = np.float32(c_cam[2]) + np.float32(kw0) * du + np.float32(kw1) * dv
    w_front = w_mid + np.sqrt(np.maximum(np.float32(1.0) - d_uv_sq, np.float32(0.0))) * np.float32(r_cam_z)

    # Project inward-curving lower-pole ellipsoid (same center c_cam) for smooth C2 teardrop blending.
    Q_cam_lo = M @ frame.Q0_lo @ M.T
    det_lo = max(float(Q_cam_lo[0, 0] * Q_cam_lo[1, 1] - Q_cam_lo[0, 1] * Q_cam_lo[0, 1]), 1e-9)
    inv_det_lo = 1.0 / det_lo
    qi00_lo = float(Q_cam_lo[1, 1]) * inv_det_lo
    qi01_lo = -float(Q_cam_lo[0, 1]) * inv_det_lo
    qi11_lo = float(Q_cam_lo[0, 0]) * inv_det_lo
    d_uv_lo = np.sqrt(
        np.maximum(
            np.float32(qi00_lo) * du2 + np.float32(2.0 * qi01_lo) * dudv + np.float32(qi11_lo) * dv2,
            np.float32(0.0),
        )
    )

    # Reconstruct 3D mid-plane point X_mid = (u, v, w_mid) @ M (orthogonal inverse of M @ X).
    X0 = ug * np.float32(M[0, 0]) + vg * np.float32(M[1, 0]) + w_mid * np.float32(M[2, 0])
    X1 = ug * np.float32(M[0, 1]) + vg * np.float32(M[1, 1]) + w_mid * np.float32(M[2, 1])
    X2 = ug * np.float32(M[0, 2]) + vg * np.float32(M[1, 2]) + w_mid * np.float32(M[2, 2])

    p_base = frame.p_base
    e_lat = frame.e_lat
    dx_b = X0 - np.float32(p_base[0])
    dy_b = X1 - np.float32(p_base[1])
    dz_b = X2 - np.float32(p_base[2])
    out_from_base = dx_b * np.float32(e_out[0]) + dy_b * np.float32(e_out[1]) + dz_b * np.float32(e_out[2])
    lat_from_base = dx_b * np.float32(e_lat[0]) + dy_b * np.float32(e_lat[1]) + dz_b * np.float32(e_lat[2])
    lat_coord = np.float32(frame.sgn / xs) * X0

    front_lo = frame.out_n3_mm + 24.0
    front_hi = frame.out_n3_mm + 64.0
    imf_lo = frame.imf_lo_mm
    imf_hi = frame.imf_hi_mm

    one32 = np.float32(1.0)
    w_upper_dome = _smootherstep_f32(X1, -48.0, 2.0)
    d_diff = d_uv - d_uv_lo
    d_uv_lo_tight = np.float32(0.5) * (d_uv + d_uv_lo + np.sqrt(d_diff * d_diff + np.float32(0.0025)))
    d_uv_eff = w_upper_dome * d_uv + (one32 - w_upper_dome) * d_uv_lo_tight
    phi_dome = one32 - _smootherstep_f32(d_uv_eff, 0.0, 1.0)
    clav = one32 - _smootherstep_f32(X1, 80.0, 120.0)
    imf = _smootherstep_f32(X1, imf_lo, imf_hi)
    wall = _smootherstep_f32(out_from_base, -40.0, 10.0)
    front = one32 - _smootherstep_f32(out_from_base, front_lo, front_hi)
    med = _smootherstep_f32(lat_coord, -8.0, 40.0)
    lat = one32 - _smootherstep_f32(lat_coord, 124.0, 164.0)
    # Curved lateral-axillary chest-wall taper along local e_lat so oblique views keep bilinear headroom past the sleeve.
    axilla = one32 - _smootherstep_f32(lat_from_base, 16.0, 30.5)
    phi = phi_dome * clav * imf * wall * front * med * lat * axilla

    # Evaluate exact full phi_n3 and calibrated hinge lever arm L_n3 at X_mid(n3) in float64.
    n3_cam = M @ frame.p_n3
    du_n3 = float(n3_cam[0] - c_cam[0])
    dv_n3 = float(n3_cam[1] - c_cam[1])
    d_uv_n3 = math.sqrt(max(0.0, qi00 * du_n3 * du_n3 + 2.0 * qi01 * du_n3 * dv_n3 + qi11 * dv_n3 * dv_n3))
    d_uv_n3_lo = math.sqrt(max(0.0, qi00_lo * du_n3 * du_n3 + 2.0 * qi01_lo * du_n3 * dv_n3 + qi11_lo * dv_n3 * dv_n3))
    w_mid_n3 = float(c_cam[2]) + kw0 * du_n3 + kw1 * dv_n3
    x_n3 = np.array([float(n3_cam[0]), float(n3_cam[1]), w_mid_n3], dtype=np.float64) @ M
    w_upper_n3 = float(_smootherstep(float(x_n3[1]), -48.0, 2.0))
    d_uv_n3_tight = 0.5 * (d_uv_n3 + d_uv_n3_lo + math.sqrt((d_uv_n3 - d_uv_n3_lo) ** 2 + 0.0025))
    d_uv_eff_n3 = w_upper_n3 * d_uv_n3 + (1.0 - w_upper_n3) * d_uv_n3_tight

    out_n3 = float(np.dot(x_n3 - p_base, e_out))
    lat_base_n3 = float(np.dot(x_n3 - p_base, e_lat))
    lat_n3 = (frame.sgn / xs) * float(x_n3[0])
    phi_n3 = float(
        (1.0 - _smootherstep(d_uv_eff_n3, 0.0, 1.0))
        * (1.0 - _smootherstep(float(x_n3[1]), 80.0, 120.0))
        * _smootherstep(float(x_n3[1]), imf_lo, imf_hi)
        * _smootherstep(out_n3, -40.0, 10.0)
        * (1.0 - _smootherstep(out_n3, front_lo, front_hi))
        * _smootherstep(lat_n3, -8.0, 40.0)
        * (1.0 - _smootherstep(lat_n3, 124.0, 164.0))
        * (1.0 - _smootherstep(lat_base_n3, 16.0, 30.5))
    )
    gain_n3 = np.float32(1.0 / max(phi_n3, 0.50))
    phi_scaled = phi * gain_n3

    # C2 smooth saturation strictly bounded in [0, 1]: exact identity <= _PHI_CAP_KNEE, zero IMF overshoot.
    m_cap = np.float32(1.0 - _PHI_CAP_KNEE)
    knee32 = np.float32(_PHI_CAP_KNEE)
    u_cap = np.maximum(phi_scaled - knee32, np.float32(0.0))
    phi_norm = np.where(
        phi_scaled > knee32,
        knee32 + m_cap * np.tanh(u_cap / m_cap),
        phi_scaled,
    )

    p_hinge = frame.p_hinge
    L_n3 = float(np.clip(float(np.dot(x_n3 - p_hinge, e_out)), 60.0, 180.0))

    # 3-zone smooth partition of unity across vertical offset from N3 (w_upper + w_mid + w_lower == 1.0).
    r_up_n3 = X1 - np.float32(frame.p_n3[1])
    w_upper = _smootherstep_f32(r_up_n3, 14.0, 62.0)
    w_lower = one32 - _smootherstep_f32(r_up_n3, -56.0, -12.0)
    w_mid_zone = np.maximum(np.float32(0.0), one32 - w_upper - w_lower)

    # Lateral shear coordinate (zero at N3, - toward N2 medial, + toward N4 lateral).
    r_lat_n3 = (
        (X0 - np.float32(frame.p_n3[0])) * np.float32(e_lat[0])
        + (X1 - np.float32(frame.p_n3[1])) * np.float32(e_lat[1])
        + (X2 - np.float32(frame.p_n3[2])) * np.float32(e_lat[2])
    )
    s_lat = np.float32(_LAT_SHEAR_GAIN) * np.tanh(r_lat_n3 * np.float32(1.0 / 48.0))

    # Hinge kinematics lever arms (r_out, r_up) with sign-asymmetric lift vs sag swing.
    r_out = (
        (X0 - np.float32(p_hinge[0])) * np.float32(e_out[0])
        + (X1 - np.float32(p_hinge[1])) * np.float32(e_out[1])
        + (X2 - np.float32(p_hinge[2])) * np.float32(e_out[2])
    )
    r_up = X1 - np.float32(p_hinge[1])
    omega_per_cup = np.float32(_HINGE_BETA / L_n3)
    coeff_up = np.float32(1.0 - _HINGE_BETA) + omega_per_cup * np.clip(
        r_out, np.float32(0.25 * L_n3), np.float32(1.35 * L_n3)
    )
    r_up_c = np.clip(r_up, np.float32(-82.0), np.float32(82.0))
    w_up = np.float32(0.5) * (one32 + np.tanh(r_up_c * np.float32(1.0 / 24.0)))
    out_gain_lift = np.float32(_HINGE_LOWER_OUT_SCALE) * (one32 - w_up) + np.float32(_HINGE_UPPER_OUT_SCALE) * w_up
    coeff_out_lift = -omega_per_cup * r_up_c * out_gain_lift
    out_gain_sag = np.float32(_HINGE_SAG_LOWER_OUT_SCALE) * (one32 - w_up) + np.float32(_HINGE_SAG_UPPER_OUT_SCALE) * w_up
    coeff_out_sag = omega_per_cup * r_up_c * out_gain_sag

    return (
        phi_norm,
        w_front,
        vis_3d,
        w_upper,
        w_mid_zone,
        w_lower,
        s_lat,
        coeff_up,
        coeff_out_lift,
        coeff_out_sag,
        e_lat_uv,
        e_up_uv,
        e_out_uv,
    )


def _build_side_basis(
    alpha: np.ndarray,
    w_upper: np.ndarray,
    w_mid_zone: np.ndarray,
    w_lower: np.ndarray,
    s_lat: np.ndarray,
    coeff_up: np.ndarray,
    coeff_out_lift: np.ndarray,
    coeff_out_sag: np.ndarray,
) -> _ProjectedSideBasis:
    zone_u = (alpha * w_upper).astype(np.float32)
    zone_m = (alpha * w_mid_zone).astype(np.float32)
    zone_b = (alpha * w_lower).astype(np.float32)
    cu_f32 = coeff_up.astype(np.float32)
    return _ProjectedSideBasis(
        active=True,
        zone_u=zone_u,
        zone_m=zone_m,
        zone_b=zone_b,
        up_u=(zone_u * cu_f32).astype(np.float32),
        up_m=(zone_m * cu_f32).astype(np.float32),
        up_b=(zone_b * cu_f32).astype(np.float32),
        hinge_out_lift=(alpha * coeff_out_lift).astype(np.float32),
        hinge_out_sag=(alpha * coeff_out_sag).astype(np.float32),
        shear_w=(alpha * s_lat).astype(np.float32),
    )


def _compute_projected_geometry(
    yaw_rad: float,
    tilt_rad: float,
    x_scale: float,
    grid_n: int,
    volume_ml: float | None = None,
) -> _ProjectedGridGeometry:
    """Compute exact continuous view-dependent 3D surface projection for (yaw_rad, tilt_rad, x_scale, grid_n, volume_ml)."""
    yaw_f = float(yaw_rad)
    tilt_f = float(tilt_rad)
    xs = float(np.clip(float(x_scale), 0.50, 1.0))
    vol_f = _normalize_volume_ml(volume_ml)
    n = max(8, int(grid_n))

    ug, vg, border_taper, step_u, step_v = _get_canonical_grid(n)
    gh, gw = ug.shape[:2]
    M = rotation_matrix_3d(yaw_f, tilt_f).astype(np.float64)

    frame_L = _build_breast_frame_3d("L", xs, vol_f)
    frame_R = _build_breast_frame_3d("R", xs, vol_f)

    (
        phi_L,
        w_front_L,
        vis_L,
        wu_L,
        wm_L,
        wb_L,
        slat_L,
        cup_L,
        clift_L,
        csag_L,
        e_lat_uv_L,
        e_up_uv_L,
        e_out_uv_L,
    ) = _project_side_geometry(frame_L, M, ug, vg, xs)
    (
        phi_R,
        w_front_R,
        vis_R,
        wu_R,
        wm_R,
        wb_R,
        slat_R,
        cup_R,
        clift_R,
        csag_R,
        e_lat_uv_R,
        e_up_uv_R,
        e_out_uv_R,
    ) = _project_side_geometry(frame_R, M, ug, vg, xs)

    has_L = vis_L > 0.0 and phi_L is not None
    has_R = vis_R > 0.0 and phi_R is not None

    if has_L and has_R:
        assert w_front_L is not None and w_front_R is not None
        one32 = np.float32(1.0)
        wL = phi_L * np.float32(vis_L)
        wR = phi_R * np.float32(vis_R)
        inv_tau = np.float32(1.0 / _SOFT_Z_TAU_MM)
        neg_big = np.float32(-1e9)
        w_eff_L = np.where(wL > np.float32(0.0), w_front_L, neg_big)
        w_eff_R = np.where(wR > np.float32(0.0), w_front_R, neg_big)
        z_max = np.maximum(w_eff_L, w_eff_R)
        sL = wL * np.exp(np.clip((w_front_L - z_max) * inv_tau, np.float32(-20.0), np.float32(0.0)))
        sR = wR * np.exp(np.clip((w_front_R - z_max) * inv_tau, np.float32(-20.0), np.float32(0.0)))
        union_phi = (one32 - (one32 - wL) * (one32 - wR)) * border_taper
        denom = sL + sR + np.float32(1e-8)
        alpha_L = union_phi * (sL / denom)
        alpha_R = union_phi * (sR / denom)
        assert wu_L is not None and wm_L is not None and wb_L is not None and slat_L is not None
        assert cup_L is not None and clift_L is not None and csag_L is not None
        assert wu_R is not None and wm_R is not None and wb_R is not None and slat_R is not None
        assert cup_R is not None and clift_R is not None and csag_R is not None
        basis_L = _build_side_basis(alpha_L, wu_L, wm_L, wb_L, slat_L, cup_L, clift_L, csag_L)
        basis_R = _build_side_basis(alpha_R, wu_R, wm_R, wb_R, slat_R, cup_R, clift_R, csag_R)
    elif has_L:
        union_phi = (phi_L * vis_L) * border_taper
        assert wu_L is not None and wm_L is not None and wb_L is not None and slat_L is not None
        assert cup_L is not None and clift_L is not None and csag_L is not None
        basis_L = _build_side_basis(union_phi, wu_L, wm_L, wb_L, slat_L, cup_L, clift_L, csag_L)
        basis_R = _empty_side_basis(gh, gw)
    elif has_R:
        union_phi = (phi_R * vis_R) * border_taper
        assert wu_R is not None and wm_R is not None and wb_R is not None and slat_R is not None
        assert cup_R is not None and clift_R is not None and csag_R is not None
        basis_L = _empty_side_basis(gh, gw)
        basis_R = _build_side_basis(union_phi, wu_R, wm_R, wb_R, slat_R, cup_R, clift_R, csag_R)
    else:
        union_phi = np.zeros((gh, gw), dtype=np.float64)
        basis_L = _empty_side_basis(gh, gw)
        basis_R = _empty_side_basis(gh, gw)

    support_coarse = np.clip(union_phi, 0.0, 1.0).astype(np.float32)

    side_vis_3d = {"L": float(vis_L), "R": float(vis_R)}
    active_sides = tuple(sd for sd in ("L", "R") if side_vis_3d[sd] > 1e-4)
    if not active_sides:
        active_sides = ("R",)

    return _ProjectedGridGeometry(
        yaw_rad=yaw_f,
        tilt_rad=tilt_f,
        x_scale=xs,
        volume_ml=vol_f,
        grid_n=n,
        gh=gh,
        gw=gw,
        step_u=step_u,
        step_v=step_v,
        e_lat_L=frame_L.e_lat,
        e_up_L=frame_L.e_up,
        e_out_L=frame_L.e_out,
        e_lat_R=frame_R.e_lat,
        e_up_R=frame_R.e_up,
        e_out_R=frame_R.e_out,
        e_lat_uv_L=e_lat_uv_L,
        e_up_uv_L=e_up_uv_L,
        e_out_uv_L=e_out_uv_L,
        e_lat_uv_R=e_lat_uv_R,
        e_up_uv_R=e_up_uv_R,
        e_out_uv_R=e_out_uv_R,
        basis_L=basis_L,
        basis_R=basis_R,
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
        volume_ml: float | None = None,
    ) -> _ProjectedGridGeometry:
        yaw_f = float(yaw_rad)
        tilt_f = float(tilt_rad)
        xs = float(np.clip(float(x_scale), 0.50, 1.0))
        vol_f = _normalize_volume_ml(volume_ml)
        n = max(8, int(grid_n))
        tol = self._tol

        with self._lock:
            for idx, entry in enumerate(self._entries):
                if (
                    entry.grid_n == n
                    and abs(entry.yaw_rad - yaw_f) <= tol
                    and abs(entry.tilt_rad - tilt_f) <= tol
                    and abs(entry.x_scale - xs) <= tol
                    and abs(entry.volume_ml - vol_f) <= 1e-3
                ):
                    if idx != 0:
                        self._entries.insert(0, self._entries.pop(idx))
                    return entry

        geom = _compute_projected_geometry(yaw_f, tilt_f, xs, n, volume_ml=vol_f)
        with self._lock:
            self._entries.insert(0, geom)
            if len(self._entries) > self._max_entries:
                del self._entries[self._max_entries :]
        return geom


def _extract_zone_disps_mm(
    disp_mm: dict[str, tuple[float, float, float] | np.ndarray] | None,
    scale: float,
) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
    float,
]:
    """Extract 3-zone (upper U3/M3, apex N3, lower B2/B3) + lateral shear (N4-N2, M4-M2) 3D displacements (mm)."""
    z3 = (0.0, 0.0, 0.0)
    sc = float(scale)
    if not disp_mm or not math.isfinite(sc) or abs(sc) < 1e-12:
        return (z3, z3, z3, z3, 0.0)

    def _pt(name: str, fallback: tuple[float, float, float]) -> tuple[float, float, float] | None:
        raw = disp_mm.get(name)
        if raw is None:
            return fallback
        vx, vy, vz = float(raw[0]), float(raw[1]), float(raw[2])
        if not (math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz)):
            return None
        return (vx, vy, vz)

    n3 = _pt("N3", z3)
    if n3 is None:
        return (z3, z3, z3, z3, 0.0)
    u3 = _pt("U3", n3)
    m3 = _pt("M3", n3)
    b2 = _pt("B2", n3)
    b3 = _pt("B3", n3)
    n2 = _pt("N2", n3)
    n4 = _pt("N4", n3)
    m2 = _pt("M2", n3)
    m4 = _pt("M4", n3)
    if u3 is None or m3 is None or b2 is None or b3 is None or n2 is None or n4 is None or m2 is None or m4 is None:
        return (z3, z3, z3, z3, 0.0)

    d_upper = (
        (0.45 * u3[0] + 0.55 * m3[0]) * sc,
        (0.3825 * u3[1] + 0.4675 * m3[1] + 0.15 * n3[1]) * sc,
        (0.45 * u3[2] + 0.55 * m3[2]) * sc,
    )
    d_mid = (n3[0] * sc, n3[1] * sc, n3[2] * sc)
    d_lower = (
        (0.35 * b2[0] + 0.65 * b3[0]) * sc,
        (0.076 * b2[1] + 0.304 * b3[1] + 0.62 * n3[1]) * sc,
        (0.35 * b2[2] + 0.65 * b3[2]) * sc,
    )
    d_shear = (
        0.25 * ((n4[0] - n2[0]) + (m4[0] - m2[0])) * sc,
        0.25 * ((n4[1] - n2[1]) + (m4[1] - m2[1])) * sc,
        0.25 * ((n4[2] - n2[2]) + (m4[2] - m2[2])) * sc,
    )
    peak = max(
        abs(d_upper[0]),
        abs(d_upper[1]),
        abs(d_upper[2]),
        abs(d_mid[0]),
        abs(d_mid[1]),
        abs(d_mid[2]),
        abs(d_lower[0]),
        abs(d_lower[1]),
        abs(d_lower[2]),
        abs(d_shear[0]),
        abs(d_shear[1]),
        abs(d_shear[2]),
    )
    if not math.isfinite(peak):
        return (z3, z3, z3, z3, 0.0)
    return (d_upper, d_mid, d_lower, d_shear, peak)


def _accumulate_side_velocity(
    vx: np.ndarray,
    vy: np.ndarray,
    basis: _ProjectedSideBasis,
    d_upper: tuple[float, float, float],
    d_mid: tuple[float, float, float],
    d_lower: tuple[float, float, float],
    d_shear: tuple[float, float, float],
    e_lat: np.ndarray,
    e_up: np.ndarray,
    e_out: np.ndarray,
    e_lat_uv: np.ndarray,
    e_up_uv: np.ndarray,
    e_out_uv: np.ndarray,
) -> None:
    """Accumulate 3-zone translation, sign-asymmetric hinge rotation, and lateral shear for one visible side."""
    el0, el1, el2 = float(e_lat[0]), float(e_lat[1]), float(e_lat[2])
    eu0, eu1, eu2 = float(e_up[0]), float(e_up[1]), float(e_up[2])
    eo0, eo1, eo2 = float(e_out[0]), float(e_out[1]), float(e_out[2])

    elu, elv = float(e_lat_uv[0]), float(e_lat_uv[1])
    euu, euv = float(e_up_uv[0]), float(e_up_uv[1])
    eou, eov = float(e_out_uv[0]), float(e_out_uv[1])

    def _proj(d: tuple[float, float, float]) -> tuple[float, float, float]:
        return (
            d[0] * el0 + d[1] * el1 + d[2] * el2,
            d[0] * eu0 + d[1] * eu1 + d[2] * eu2,
            d[0] * eo0 + d[1] * eo1 + d[2] * eo2,
        )

    u_lat, u_up, u_out = _proj(d_upper)
    m_lat, m_up, m_out = _proj(d_mid)
    b_lat, b_up, b_out = _proj(d_lower)
    s_lat, s_up, s_out = _proj(d_shear)

    kx_u = np.float32(u_lat * _LAT_DAMP * elu + u_out * _FORE_AFT_DAMP * eou)
    ky_u = np.float32(u_lat * _LAT_DAMP * elv + u_out * _FORE_AFT_DAMP * eov)
    kx_m = np.float32(m_lat * _LAT_DAMP * elu + m_out * _FORE_AFT_DAMP * eou)
    ky_m = np.float32(m_lat * _LAT_DAMP * elv + m_out * _FORE_AFT_DAMP * eov)
    kx_b = np.float32(b_lat * _LAT_DAMP * elu + b_out * _FORE_AFT_DAMP * eou)
    ky_b = np.float32(b_lat * _LAT_DAMP * elv + b_out * _FORE_AFT_DAMP * eov)

    # C^inf smooth sign blend for lift (m_up > 0) vs sag (m_up < 0) outward hinge swing (zero C1 kink at 0).
    s_sign = 0.5 * (1.0 + math.tanh(m_up * 0.25))
    k_lift = np.float32(m_up * s_sign)
    k_sag = np.float32(m_up * (1.0 - s_sign))
    out_swing = k_lift * basis.hinge_out_lift + k_sag * basis.hinge_out_sag

    up_mag = (
        np.float32(u_up) * basis.up_u
        + np.float32(m_up) * basis.up_m
        + np.float32(b_up) * basis.up_b
    )

    vx += kx_u * basis.zone_u + kx_m * basis.zone_m + kx_b * basis.zone_b
    vx += np.float32(euu) * up_mag + np.float32(eou) * out_swing
    vy += ky_u * basis.zone_u + ky_m * basis.zone_m + ky_b * basis.zone_b
    vy += np.float32(euv) * up_mag + np.float32(eov) * out_swing

    sh_x = s_lat * _LAT_DAMP * elu + s_up * euu + s_out * _FORE_AFT_DAMP * eou
    sh_y = s_lat * _LAT_DAMP * elv + s_up * euv + s_out * _FORE_AFT_DAMP * eov
    if abs(sh_x) > 1e-7:
        vx += np.float32(sh_x) * basis.shear_w
    if abs(sh_y) > 1e-7:
        vy += np.float32(sh_y) * basis.shear_w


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
    volume_ml: float | None = None,
) -> Surface3DFieldResult:
    """Build a diffeomorphic 2D inverse warp field from 3D thorax breast displacements via SVF integration."""
    if cache is not None:
        if volume_ml is None:
            geom = cache.get_or_build(yaw_rad, tilt_rad, x_scale, grid_n)
        else:
            try:
                geom = cache.get_or_build(yaw_rad, tilt_rad, x_scale, grid_n, volume_ml=volume_ml)
            except TypeError:
                geom = Surface3DGeometryCache.get_or_build(
                    cache, yaw_rad, tilt_rad, x_scale, grid_n, volume_ml=volume_ml
                )
    else:
        geom = _compute_projected_geometry(yaw_rad, tilt_rad, x_scale, grid_n, volume_ml=volume_ml)

    gh, gw = geom.gh, geom.gw

    uL, mL, bL, shL, peak_L = _extract_zone_disps_mm(disp_L_mm, scale_L)
    uR, mR, bR, shR, peak_R = _extract_zone_disps_mm(disp_R_mm, scale_R)

    active_L = geom.basis_L.active and peak_L >= 1e-7
    active_R = geom.basis_R.active and peak_R >= 1e-7

    if not (active_L or active_R):
        du_inv = np.zeros((gh, gw), dtype=np.float32)
        dv_inv = np.zeros((gh, gw), dtype=np.float32)
        abs_log_det_j = np.zeros((gh, gw), dtype=np.float32)
        strain_ratio = np.ones((gh, gw), dtype=np.float32)
        svf_metrics = SVFMetrics()
    else:
        vx = np.zeros((gh, gw), dtype=np.float32)
        vy = np.zeros((gh, gw), dtype=np.float32)
        if active_L:
            _accumulate_side_velocity(
                vx,
                vy,
                geom.basis_L,
                uL,
                mL,
                bL,
                shL,
                geom.e_lat_L,
                geom.e_up_L,
                geom.e_out_L,
                geom.e_lat_uv_L,
                geom.e_up_uv_L,
                geom.e_out_uv_L,
            )
        if active_R:
            _accumulate_side_velocity(
                vx,
                vy,
                geom.basis_R,
                uR,
                mR,
                bR,
                shR,
                geom.e_lat_R,
                geom.e_up_R,
                geom.e_out_R,
                geom.e_lat_uv_R,
                geom.e_up_uv_R,
                geom.e_out_uv_R,
            )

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
