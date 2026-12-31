"""Precomputed composable per-side canonical TPS physics warp engine (v0.2) with 4-corner pixel-level det J >= 0.20, hybrid occlusion, residual demodulation, and dual masks."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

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

from ._http import safe_json_loads
from .advisor import CONDITION_MOBILITY_RANK, AdvisorResult, apply_monotonic_advice
from .physics import (
    ACTIVITIES,
    CONDITIONS,
    MAX_VOLUME_ML,
    MIN_VOLUME_ML,
    MOVING_CONTROL_POINTS,
    OFFICIAL_VOLUMES_ML,
    MotionSimulationResult,
    simulate_dual_from_thorax_drives,
    simulate_from_activity,
)
from .prompt_gate import check_minor_guard
from .tracker import (
    ShotTrack,
    TrackAnalysisResult,
    analyze_video_track,
    compute_chest_occ_coverage_fast,
    compute_occ_metrics_for_shot,
    normalize_external_occlusion_mask,
)

VAE_STRIDES: tuple[str, ...] = ("pixel_1x", "wan_4x", "ltx_8x", "h3_17_5")
WARP_MODES: tuple[str, ...] = ("residual", "additive")
MULTI_PERSON_MODES: tuple[str, ...] = ("skip_if_multiple", "all_confirmed_adults")


def _parse_per_track_volumes_json(
    raw_json: str,
    default_condition: str,
    volume_mode: str = "interpolate",
) -> tuple[dict[int, tuple[float, str]] | None, str]:
    """Parse optional per-track mL/condition overrides defensively (fail-closed on malformed JSON)."""
    txt = (raw_json or "").strip()
    if not txt:
        return ({}, "")
    parsed = safe_json_loads(txt)
    if not isinstance(parsed, dict):
        return (None, "SKIPPED_INVALID_PER_TRACK_VOLUMES: expected JSON object mapping track_id -> volume_ml or {volume_ml, condition}.")
    out: dict[int, tuple[float, str]] = {}
    for k, v in parsed.items():
        if not isinstance(k, str) or not k.isascii() or not k.isdigit() or len(k) > 6:
            return (None, f"SKIPPED_INVALID_PER_TRACK_VOLUMES: invalid track key {k!r} (expected short ASCII non-negative integer string).")
        tid = int(k)
        if isinstance(v, bool):
            return (None, f"SKIPPED_INVALID_PER_TRACK_VOLUMES: boolean is not a valid volume for track {tid}.")
        if isinstance(v, (int, float)):
            try:
                vol = float(v)
            except (OverflowError, ValueError, TypeError):
                return (None, f"SKIPPED_INVALID_PER_TRACK_VOLUMES: numeric overflow/invalid volume for track {tid}.")
            cond = default_condition
        elif isinstance(v, dict):
            raw_v = v.get("volume_ml")
            if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
                return (None, f"SKIPPED_INVALID_PER_TRACK_VOLUMES: missing/invalid numeric volume_ml for track {tid}.")
            try:
                vol = float(raw_v)
            except (OverflowError, ValueError, TypeError):
                return (None, f"SKIPPED_INVALID_PER_TRACK_VOLUMES: numeric overflow/invalid volume_ml for track {tid}.")
            cond = str(v.get("condition", default_condition))
            if cond not in CONDITIONS:
                return (None, f"SKIPPED_INVALID_PER_TRACK_VOLUMES: invalid condition {cond!r} for track {tid}.")
        else:
            return (None, f"SKIPPED_INVALID_PER_TRACK_VOLUMES: invalid entry type for track {tid}.")
        if not math.isfinite(vol) or vol < MIN_VOLUME_ML - 1e-6 or vol > MAX_VOLUME_ML + 1e-6:
            return (None, f"SKIPPED_INVALID_PER_TRACK_VOLUMES: volume_ml={vol} out of [{MIN_VOLUME_ML:g}, {MAX_VOLUME_ML:g}] for track {tid}.")
        vol_c = max(MIN_VOLUME_ML, min(MAX_VOLUME_ML, vol))
        if volume_mode == "strict" and vol_c > 1e-6 and all(abs(vol_c - ov) > 1e-3 for ov in OFFICIAL_VOLUMES_ML):
            return (
                None,
                f"SKIPPED_INVALID_PER_TRACK_VOLUMES: volume_ml={vol_c} is not an official strict NatuPy bucket for track {tid}.",
            )
        out[tid] = (vol_c, cond)
    return (out, "")


def _smoothstep(x: float | np.ndarray, edge0: float, edge1: float):
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@dataclass
class SubjectDetection:
    """Backward-compatible single-shot geometry summary."""

    detected: bool
    method: str
    reason: str
    view_angle: str
    chest_xy: tuple[float, float]
    px_per_mm: float
    thorax_track_roi: tuple[int, int, int, int]
    chest_tilt_deg: float = -10.0
    confidence: float = 0.0


@dataclass
class WarpResult:
    """Output of video self-refine or still-image canvas warping."""

    images_rgb: np.ndarray  # (B, H, W, 3) float32 in [0, 1]
    bust_mask: np.ndarray  # (B, H, W) float32 in [0, 1] (1x composite_mask = chest * (1 - occ))
    debug_rgb: np.ndarray  # (B, H, W, 3) float32 in [0, 1]
    applied: bool
    reason: str
    telemetry: dict[str, Any]
    sim: MotionSimulationResult | None = None
    latent_mask: np.ndarray = field(default_factory=lambda: np.zeros((1, 1, 1), dtype=np.float32))
    needs_stage2: bool = False
    pixel_warp_fields: list[tuple[np.ndarray, np.ndarray]] | None = None

    def __post_init__(self) -> None:
        # Preserve explicitly disabled empty (0, 0, 0) sentinels (compute_latent_mask=False / return_bust_mask=False)!
        if self.latent_mask.size > 0 and self.bust_mask.size > 0 and self.latent_mask.shape != self.bust_mask.shape:
            self.latent_mask = np.zeros_like(self.bust_mask, dtype=np.float32)

    def to_telemetry_json(self) -> str:
        return json.dumps(self.telemetry, indent=2, ensure_ascii=False)


def detect_subject_and_chest(
    frames_u8_rgb: np.ndarray,
    *,
    roi_mode: str = "auto",
    view_angle: str = "auto",
    pose_keypoints_json: str = "",
    manual_chest_x: float = 0.56,
    manual_chest_y: float = 0.74,
    manual_px_per_mm: float = 0.0,
    chest_tilt_deg: float = -12.0,
) -> SubjectDetection:
    """Backward-compatible wrapper delegating to v0.2 tracker.analyze_video_track()."""
    arr_f32 = frames_u8_rgb.astype(np.float32) / 255.0
    tr = analyze_video_track(
        arr_f32,
        fps=24.0,
        pose_keypoints_json=pose_keypoints_json,
        roi_mode=roi_mode,
        view_angle=view_angle,
        camera_stabilize=False,
        manual_chest_x=manual_chest_x,
        manual_chest_y=manual_chest_y,
        manual_px_per_mm=manual_px_per_mm,
        chest_tilt_deg=chest_tilt_deg,
        render_debug=False,
    )
    if not tr.has_eligible_subject:
        h, w = frames_u8_rgb.shape[1:3]
        return SubjectDetection(
            detected=False,
            method=tr.shots[0].detection_method if tr.shots else "none",
            reason=tr.reason,
            view_angle="front" if view_angle == "auto" else view_angle,
            chest_xy=(w * 0.5, h * 0.65),
            px_per_mm=0.5,
            thorax_track_roi=(0, 0, w, h),
            chest_tilt_deg=float(chest_tilt_deg),
            confidence=0.0,
        )
    s0 = next(s for s in tr.shots if s.eligible)
    return SubjectDetection(
        detected=True,
        method=s0.detection_method,
        reason=s0.reason,
        view_angle=s0.view_angle,
        chest_xy=(float(s0.anchor_x_px[0]), float(s0.anchor_y_px[0])),
        px_per_mm=float(s0.px_per_mm),
        thorax_track_roi=s0.thorax_roi_f0,
        chest_tilt_deg=float(s0.chest_tilt_deg),
        confidence=float(s0.w_track[0]),
    )


def _side_visibility_weights_for_yaw(yaw_rad: float) -> dict[str, float]:
    """C1-smooth per-side visibility weights across 50..70 deg yaw (ZERO jump at 70 deg!).

    - yaw >= +70 deg (side_right): R=1.0, L=0.0
    - yaw <= -70 deg (side_left):  L=1.0, R=0.0
    - +50..+70 deg: R=1.0, L smoothly fades 1.0 -> 0.0
    - -70..-50 deg: L=1.0, R smoothly fades 1.0 -> 0.0
    - |yaw| <= 50 deg: L=1.0, R=1.0
    """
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
    active = m2 > np.float32(0.0625)  # 0.25^2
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
    """Dynamically resolve 2D thorax midline origin from model.rest (NEVER hardcode 106 mm!).

    Smoothly interpolates manual chest-apex reference between L/R midpoint and near-side N3
    using side_weights so there is ZERO discontinuity at 70 deg yaw!
    """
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
    """Precomputed canonical 12-point TPS linear basis for ONE breast ('L' or 'R').

    Composing independent per-side bases weighted by smooth side_weights(yaw) guarantees
    C1 continuity across 50..70 deg yaw (0.000 px jump at 69.99 -> 70.01 deg!).
    """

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
    outer_rim_coarse: np.ndarray  # (gh, gw) float32 (C^1 boundary zeroing without squaring interior taper)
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

    P = np.asarray(ctrl_pts, dtype=np.float64)  # (12, 2)
    m = P.shape[0]
    cu, cv = float(np.mean(P[:, 0])), float(np.mean(P[:, 1]))
    # Tight anatomical breast-mound TPS envelope (avoids pulling collarbone/neck, sleeves, or background)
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
    L_inv = np.linalg.pinv(L, rcond=1e-9)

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

    basis = (Eg @ L_inv[:, :m]).reshape(gh, gw, m).astype(np.float32)

    nd = np.hypot((ug - cu) / max(rx, 1.0), (vg - cv) / max(ry, 1.0))
    taper_coarse = (1.0 - _smoothstep(nd, 0.85, 1.24)).astype(np.float32)
    # End outer_rim_coarse at 1.26 to match chest_mask_coarse (guarantees outside_mask_max_diff == 0.0!)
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


def _skin_mask_ycrcb(rgb_u8: np.ndarray) -> np.ndarray:
    """Broad YCrCb skin-tone heuristic strictly for torso-interior chest/cleavage/bikini rescue."""
    ycrcb = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2YCrCb)
    y = ycrcb[..., 0]
    cr = ycrcb[..., 1]
    cb = ycrcb[..., 2]
    return (y >= 45) & (cr >= 133) & (cr <= 178) & (cb >= 77) & (cb <= 128)


def _measure_underbust_band(
    fg_small: np.ndarray,
    seed_x: int,
    cy_s: float,
    ppm_s: float,
) -> tuple[float, float] | None:
    """Measure median midline X and width (in small-crop coords) across the below-armpit underbust band."""
    sh, _ = fg_small.shape[:2]
    for dy0, dy1 in ((15.0, 75.0), (-20.0, 40.0)):
        yb0 = max(0, int(math.floor(cy_s + dy0 * ppm_s)))
        yb1 = min(sh, int(math.ceil(cy_s + dy1 * ppm_s)))
        if yb1 - yb0 < 3:
            continue
        row_mids: list[float] = []
        row_ws: list[float] = []
        for ry in range(yb0, yb1):
            xs = np.flatnonzero(fg_small[ry] > 0.5)
            if xs.size < 4:
                continue
            splits = np.flatnonzero(np.diff(xs) > 1) + 1
            runs = np.split(xs, splits)
            best_run = min(
                runs,
                key=lambda r: 0.0
                if (int(r[0]) <= seed_x <= int(r[-1]))
                else min(abs(int(r[0]) - seed_x), abs(int(r[-1]) - seed_x)),
            )
            if best_run.size < 4:
                continue
            row_mids.append(0.5 * (float(best_run[0]) + float(best_run[-1])))
            row_ws.append(float(best_run[-1] - best_run[0] + 1))
        if len(row_mids) >= 3:
            return (float(np.median(row_mids)), float(np.median(row_ws)))
    return None


def _estimate_torso_fg_roi(
    frame_u8: np.ndarray,
    ox: float,
    oy: float,
    ppm: float,
    yaw_rad: float,
    bgd_m: np.ndarray | None = None,
    fgd_m: np.ndarray | None = None,
) -> tuple[int, int, int, int, np.ndarray, float, float, np.ndarray, np.ndarray] | None:
    """Fast downscaled (<=112 px) warm-started GrabCut torso silhouette + underbust midline estimator.

    Returns (x0, y0, x1, y1, fg_small, mid_x, torso_w, bgd_m, fgd_m), or None when unsafe/degenerate.
    """
    h, w = frame_u8.shape[:2]
    if min(h, w) < 180 or not (math.isfinite(ox) and math.isfinite(oy) and math.isfinite(ppm)) or ppm <= 1e-4:
        return None

    x0 = max(0, int(math.floor(ox - 260.0 * ppm)))
    x1 = min(w, int(math.ceil(ox + 260.0 * ppm)))
    y0 = max(0, int(math.floor(oy - 200.0 * ppm)))
    y1 = min(h, int(math.ceil(oy + 200.0 * ppm)))
    cw, ch = x1 - x0, y1 - y0
    if cw < 32 or ch < 32:
        return None

    crop = frame_u8[y0:y1, x0:x1]
    scale = min(1.0, 112.0 / float(max(cw, ch)))
    sw = max(16, int(round(cw * scale)))
    sh = max(16, int(round(ch * scale)))
    small_rgb = cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else crop
    # Guard: skip low-saturation / synthetic monochrome frames (check tiny small_rgb first to avoid 2x full-ROI copies!)
    if int(cv2.absdiff(small_rgb[..., 0], small_rgb[..., 2]).max()) < 18:
        if scale >= 1.0 or int(cv2.absdiff(crop[..., 0], crop[..., 2]).max()) < 18:
            return None
    sx_s = sw / float(cw)
    sy_s = sh / float(ch)
    ppm_s = ppm * 0.5 * (sx_s + sy_s)

    cx_s = (ox - float(x0)) * sx_s
    cy_s = (oy - float(y0)) * sy_s

    sin_y = math.sin(yaw_rad)
    abs_yaw_deg = abs(math.degrees(math.atan2(sin_y, math.cos(yaw_rad))))
    is_side = abs_yaw_deg >= 50.0
    if is_side:
        fwd = 1.0 if sin_y >= 0.0 else -1.0
        torso_cx = cx_s + fwd * 30.0 * ppm_s
        torso_rx = max(130.0 * ppm_s, 10.0)
        core_cx = cx_s + fwd * 35.0 * ppm_s
        core_rx = max(35.0 * ppm_s, 4.0)
    else:
        torso_cx = cx_s
        torso_rx = max(155.0 * ppm_s, 10.0)
        core_cx = cx_s
        core_rx = max(36.0 * ppm_s, 4.0)

    xx = np.arange(sw, dtype=np.float32)[None, :]
    yy = np.arange(sh, dtype=np.float32)[:, None]
    gc_mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
    pr_fg = (np.abs(xx - torso_cx) <= torso_rx) & (yy >= cy_s - 135.0 * ppm_s)
    gc_mask[pr_fg] = cv2.GC_PR_FGD
    # Compact central hard GC_FGD seed so outer core_ring genuinely validates GrabCut independently
    sure_fg_rx = max(2.0, 0.45 * core_rx)
    sure_fg = (
        (np.abs(xx - core_cx) <= sure_fg_rx)
        & (yy >= cy_s - 25.0 * ppm_s)
        & (yy <= cy_s + 35.0 * ppm_s)
    )
    bg_dx = max(1.42 * torso_rx, 200.0 * ppm_s)
    sure_bg = np.broadcast_to(np.abs(xx - torso_cx) >= bg_dx, (sh, sw)).copy()
    above_waist = yy <= cy_s + 140.0 * ppm_s
    edge_w = max(2, int(round(0.04 * sw)))
    if x0 == 0:
        sure_bg |= (xx < edge_w) & above_waist
    if x1 == w:
        sure_bg |= (xx >= sw - edge_w) & above_waist
    gc_mask[sure_bg] = cv2.GC_BGD
    gc_mask[sure_fg] = cv2.GC_FGD

    # Guard: require meaningful color separation between core torso seed and outer border seed
    # Use hysteresis once warm-started so gray-on-gray shots do not chatter at 18.0
    use_warm = (
        bgd_m is not None
        and fgd_m is not None
        and bgd_m.shape == (1, 65)
        and fgd_m.shape == (1, 65)
        and bool(np.any(bgd_m))
        and bool(np.any(fgd_m))
    )
    core_px = small_rgb[sure_fg]
    bg_seed_mask = gc_mask == cv2.GC_BGD
    if not np.any(bg_seed_mask):
        bg_seed_mask = np.zeros((sh, sw), dtype=bool)
        bw = max(2, sw // 12)
        bg_seed_mask[:, :bw] = True
        bg_seed_mask[:, sw - bw :] = True
    bg_px = small_rgb[bg_seed_mask]
    if core_px.shape[0] < 8 or bg_px.shape[0] < 8:
        return None
    bg_pts = bg_px.astype(np.float32)
    med_fg = np.median(core_px.astype(np.float32), axis=0)
    med_bg = np.median(bg_pts, axis=0)
    min_sep = 12.0 if use_warm else 18.0
    diff_fg_bg = med_fg - med_bg
    if float(diff_fg_bg[0] * diff_fg_bg[0] + diff_fg_bg[1] * diff_fg_bg[1] + diff_fg_bg[2] * diff_fg_bg[2]) < min_sep * min_sep:
        return None

    small_bgr = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2BGR)
    try:
        if use_warm:
            bgd_next = bgd_m.copy()
            fgd_next = fgd_m.copy()
            cv2.grabCut(small_bgr, gc_mask, None, bgd_next, fgd_next, 1, cv2.GC_EVAL)
        else:
            bgd_next = np.zeros((1, 65), dtype=np.float64)
            fgd_next = np.zeros((1, 65), dtype=np.float64)
            cv2.grabCut(small_bgr, gc_mask, None, bgd_next, fgd_next, 2, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None

    fg_bin = ((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)).astype(np.uint8)
    raw_frac = float(fg_bin.mean())
    if raw_frac < 0.10 or raw_frac > 0.94:
        return None

    # Keep ONLY the connected component containing (core_cx, cy_s)
    n_labels, labels = cv2.connectedComponents(fg_bin, connectivity=4)
    if n_labels <= 1:
        return None
    seed_x = max(0, min(sw - 1, int(round(core_cx))))
    seed_y = max(0, min(sh - 1, int(round(cy_s))))
    keep_lbl = int(labels[seed_y, seed_x])
    if keep_lbl == 0:
        sf_labels = labels[sure_fg]
        nz = sf_labels[sf_labels > 0]
        if nz.size == 0:
            return None
        keep_lbl = int(np.argmax(np.bincount(nz)))
    torso_cc = (labels == keep_lbl).astype(np.uint8)

    # Narrow inner-chest skin rescue (cleavage/sternum/bikini transitions) gated against global,
    # nearest-side, and sampled border background colors so beige walls / warm bokeh never leak!
    interior_band = (
        (np.abs(xx - torso_cx) <= 0.65 * torso_rx)
        & (yy >= cy_s - 85.0 * ppm_s)
        & (yy <= cy_s + 95.0 * ppm_s)
        & (gc_mask != cv2.GC_BGD)
    )
    skin_cand = _skin_mask_ycrcb(small_rgb) & interior_band
    skin_interior: np.ndarray | None = None
    if np.any(skin_cand):
        cand_y0, cand_x0 = np.nonzero(skin_cand)
        cand_rgb0 = small_rgb[cand_y0, cand_x0].astype(np.float32)
        left_bg_mask = bg_seed_mask & (xx < torso_cx)
        right_bg_mask = bg_seed_mask & (xx >= torso_cx)
        left_med = np.median(small_rgb[left_bg_mask].astype(np.float32), axis=0) if np.any(left_bg_mask) else med_bg
        right_med = np.median(small_rgb[right_bg_mask].astype(np.float32), axis=0) if np.any(right_bg_mask) else med_bg

        dg = cand_rgb0 - med_bg[None, :]
        dist2_global = dg[:, 0] * dg[:, 0] + dg[:, 1] * dg[:, 1] + dg[:, 2] * dg[:, 2]
        side_med_c = np.where((cand_x0 < torso_cx)[:, None], left_med[None, :], right_med[None, :])
        ds = cand_rgb0 - side_med_c
        dist2_side = ds[:, 0] * ds[:, 0] + ds[:, 1] * ds[:, 1] + ds[:, 2] * ds[:, 2]
        bg_ok_idx = (dist2_global >= 676.0) & (dist2_side >= 676.0)  # 26.0^2

        cand_ys = cand_y0[bg_ok_idx]
        cand_xs = cand_x0[bg_ok_idx]
        if cand_ys.size > 0 and bg_pts.shape[0] > 0:
            pct_pts = np.percentile(bg_pts, [10, 25, 50, 75, 90], axis=0)
            step_b = max(1, bg_pts.shape[0] // 48)
            ref_pts = np.vstack([pct_pts, bg_pts[::step_b][:48]]).astype(np.float32)
            cand_rgb = cand_rgb0[bg_ok_idx]
            # Fast exact squared-distance matrix without (N, K, 3) broadcast tensor or sqrt
            c2 = np.sum(cand_rgb * cand_rgb, axis=1)
            r2 = np.sum(ref_pts * ref_pts, axis=1)
            d2_refs = c2[:, None] + r2[None, :] - 2.0 * (cand_rgb @ ref_pts.T)
            keep_c = np.min(d2_refs, axis=1) >= 576.0  # 24.0^2
            if np.any(keep_c):
                skin_interior = np.zeros((sh, sw), dtype=np.uint8)
                skin_interior[cand_ys[keep_c], cand_xs[keep_c]] = 1
        elif cand_ys.size > 0:
            skin_interior = np.zeros((sh, sw), dtype=np.uint8)
            skin_interior[cand_ys, cand_xs] = 1

    if skin_interior is not None:
        combined_u8 = torso_cc | skin_interior
        n_cl, c_labels = cv2.connectedComponents(combined_u8, connectivity=4)
        if n_cl > 1:
            t_lbls = c_labels[torso_cc > 0]
            t_nz = t_lbls[t_lbls > 0]
            if t_nz.size > 0:
                keep_c_lbl = int(np.argmax(np.bincount(t_nz)))
                torso_cc = (c_labels == keep_c_lbl).astype(np.uint8)

    # Morphological closing (5x5) + fill ALL interior holes so logos/stripes/patterns/cups stay solid
    torso_closed = cv2.morphologyEx(torso_cc, cv2.MORPH_CLOSE, _ELLIPSE_5X5)
    contours, _ = cv2.findContours(torso_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    fg_filled = np.zeros((sh, sw), dtype=np.uint8)
    cv2.drawContours(fg_filled, contours, -1, 1, thickness=-1)
    fg_small = fg_filled.astype(np.float32)

    # Core-integrity & area sanity gates evaluated on outer PR_FGD ring (excluding hard GC_FGD seed!)
    crop_fg_frac = float(fg_small.mean())
    if crop_fg_frac < 0.10 or crop_fg_frac > 0.94:
        return None
    core_box = (
        (np.abs(xx - core_cx) <= core_rx)
        & (yy >= cy_s - 45.0 * ppm_s)
        & (yy <= cy_s + 65.0 * ppm_s)
    )
    core_ring = core_box & (~sure_fg)
    core_check = core_ring if int(core_ring.sum()) >= 8 else core_box
    if not np.any(core_check):
        return None
    if float(fg_small[core_check].mean()) < 0.65:
        return None

    band = _measure_underbust_band(fg_small, seed_x, cy_s, ppm_s)
    if band is None:
        return None
    mid_x_s, torso_w_s = band
    mid_x = float(x0) + (mid_x_s + 0.5) / sx_s - 0.5
    torso_w = torso_w_s / sx_s

    return (x0, y0, x1, y1, fg_small, mid_x, torso_w, bgd_next, fgd_next)


def _compute_bg_lock_keep_roi(
    fg_small: np.ndarray,
    gc_x0: int,
    gc_y0: int,
    gc_x1: int,
    gc_y1: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    yaw_rad: float,
    *,
    dx_roi: np.ndarray | None = None,
    dy_roi: np.ndarray | None = None,
) -> np.ndarray:
    """Build smooth distance-transform foreground weight over TPS ROI [y0:y1, x0:x1] (0.0 strictly outside torso)."""
    rh, rw = y1 - y0, x1 - x0
    fg_roi = np.zeros((rh, rw), dtype=np.float32)
    ix0, iy0 = max(x0, gc_x0), max(y0, gc_y0)
    ix1, iy1 = min(x1, gc_x1), min(y1, gc_y1)
    if ix1 > ix0 and iy1 > iy0:
        sh_g, sw_g = fg_small.shape[:2]
        gc_w = float(max(gc_x1 - gc_x0, 1))
        gc_h = float(max(gc_y1 - gc_y0, 1))
        xs_g = ((np.arange(ix0, ix1, dtype=np.float32) - float(gc_x0) + 0.5) * (sw_g / gc_w)) - 0.5
        ys_g = ((np.arange(iy0, iy1, dtype=np.float32) - float(gc_y0) + 0.5) * (sh_g / gc_h)) - 0.5
        mx_g, my_g = np.meshgrid(xs_g, ys_g)
        fg_roi[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = cv2.remap(
            fg_small, mx_g, my_g, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )

    bg_bin_u8 = (fg_roi < 0.80).astype(np.uint8)
    px_step = max(float(gc_x1 - gc_x0) / max(float(fg_small.shape[1]), 1.0), float(gc_y1 - gc_y0) / max(float(fg_small.shape[0]), 1.0))
    yaw_deg = abs(math.degrees(math.atan2(math.sin(yaw_rad), math.cos(yaw_rad))))
    # Scale erosion radius to cover at least 1 downscaled GrabCut cell of edge quantization
    if yaw_deg >= 60.0:
        k_sz = max(5, min(9, 2 * int(math.ceil(px_step * 0.7)) + 1))
    else:
        k_sz = max(7, min(11, 2 * int(math.ceil(px_step)) + 1))
    bg_dil_u8 = cv2.dilate(bg_bin_u8, _get_ellipse_kernel(k_sz))
    dist = cv2.distanceTransform((bg_dil_u8 == 0).astype(np.uint8), cv2.DIST_L2, 5)
    if dx_roi is not None and dy_roi is not None and dx_roi.size and dy_roi.size:
        max_d = float(max(float(np.max(np.abs(dx_roi))), float(np.max(np.abs(dy_roi))), 1.0))
    else:
        max_d = 4.0
    ramp_px = float(np.clip(2.2 * max_d + 8.0, 14.0, 34.0))
    t = np.clip(dist * np.float32(1.0 / max(ramp_px, 1e-6)), np.float32(0.0), np.float32(1.0))
    return t * t * (np.float32(3.0) - np.float32(2.0) * t)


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
    """Compute true minimum Jacobian determinant across ALL 4 bilinear pixel-cell corners + central differences.

    Because det J of a bilinear map over each 1x1 cell [0,1]^2 is bilinear in (u, v), its exact
    continuous minimum over every pixel cell occurs at one of the 4 corners:
      1. TL: (dx_f, dy_f)  2. TR: (dx_f, dy_b)  3. BL: (dx_b, dy_f)  4. BR: (dx_b, dy_b)
    """
    if dx_roi.size and dy_roi.size and not (np.isfinite(dx_roi).all() and np.isfinite(dy_roi).all()):
        return float("nan")
    h, w = dx_roi.shape[:2]
    if h < 3 or w < 3:
        return 1.0
    dtype = np.float64 if (dx_roi.dtype == np.float64 or dy_roi.dtype == np.float64) else np.float32
    dx = dx_roi.astype(dtype, copy=False)
    dy = dy_roi.astype(dtype, copy=False)

    # Compute each forward difference ONCE and reuse zero-copy views across all 4 corners!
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

    # Compute 4 forward differences ONCE (zero-copy views for top/bot/left/right corners!)
    ux_all = dx[:, 1:] - dx[:, :-1]
    uy_all = dx[1:, :] - dx[:-1, :]
    vx_all = dy[:, 1:] - dy[:, :-1]
    vy_all = dy[1:, :] - dy[:-1, :]

    ux_t, ux_b = ux_all[:-1, :], ux_all[1:, :]
    uy_l, uy_r = uy_all[:, :-1], uy_all[:, 1:]
    vx_t, vx_b = vx_all[:-1, :], vx_all[1:, :]
    vy_l, vy_r = vy_all[:, :-1], vy_all[:, 1:]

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
        # Mathematically conservative IEEE-754 float32 rounding + cancellation error bound for
        # det(I - J) = (1 - ux)(1 - vy) - uy*vx on float32 displacements bounded by max_abs_disp:
        # worst-case total rounding error is < 40 * 2^-24 * (1 + M)^2; use 128 * 2^-24 * (1 + M)^2
        # (>3x safety margin) so normal physical warps stay on the fast path while any catastrophic
        # cancellation or subpixel floor-boundary field unconditionally verifies in float64.
        max_abs_disp = max(float(np.max(np.abs(dx))), float(np.max(np.abs(dy))))
        err_bound = (128.0 * (2.0**-24)) * ((1.0 + max_abs_disp) ** 2) if max_abs_disp < 1e6 else float("inf")
        if math.isfinite(err_bound) and (min_j - err_bound) >= floor:
            return (dx_roi, dy_roi, False, min_j)
        min_j_64 = compute_pixel_det_j_min(dx.astype(np.float64), dy.astype(np.float64))
        if math.isfinite(min_j_64) and min_j_64 >= floor:
            return (dx_roi, dy_roi, False, _finite_min(min_j, min_j_64))

    # Exact closed-form smallest positive root of det(s) = a*s^2 - b*s + 1 >= target over violating pixels
    # Evaluate quadratic coefficients in float64 so catastrophic cancellation (e.g. dx=128*(x+y)) never drops roots!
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

    # Unconditionally recompute actual post-scale det J in BOTH float32 and float64; iteratively shrink if rounding dips < floor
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


def _solve_single_side_coarse_field(
    tps: _SingleSideTPSBasis,
    deltas_u_mm: np.ndarray,
    deltas_v_mm: np.ndarray,
    occ_coarse_soft: np.ndarray | None = None,
    min_det_j_target: float = 0.22,
) -> tuple[np.ndarray, np.ndarray, bool]:
    du_fwd = np.tensordot(tps.basis, deltas_u_mm.astype(np.float32), axes=([2], [0])) * tps.taper_coarse
    dv_fwd = np.tensordot(tps.basis, deltas_v_mm.astype(np.float32), axes=([2], [0])) * tps.taper_coarse

    det_j_clamped = False

    min_jf = _min_fwd_jacobian_coarse(du_fwd, dv_fwd, tps.step_u, tps.step_v)
    if min_jf < 0.25:
        # Relax localized internal shear (e.g. near-coincident 3D->2D side-projected points at high mL)
        # via gentle Gaussian diffusion BEFORE falling back to global rescaling!
        for _ in range(4):
            if min_jf >= 0.25:
                break
            du_fwd = cv2.GaussianBlur(du_fwd, (0, 0), sigmaX=1.35, sigmaY=1.35) * tps.taper_coarse
            dv_fwd = cv2.GaussianBlur(dv_fwd, (0, 0), sigmaX=1.35, sigmaY=1.35) * tps.taper_coarse
            min_jf = _min_fwd_jacobian_coarse(du_fwd, dv_fwd, tps.step_u, tps.step_v)
        if min_jf < 0.25:
            det_j_clamped = True
            lo, hi = 0.0, 1.0
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                if _min_fwd_jacobian_coarse(du_fwd * mid, dv_fwd * mid, tps.step_u, tps.step_v) >= 0.26:
                    lo = mid
                else:
                    hi = mid
            du_fwd = (du_fwd * lo).astype(np.float32)
            dv_fwd = (dv_fwd * lo).astype(np.float32)

    gi_x = tps.gi_x if tps.gi_x.shape == (tps.gh, tps.gw) else np.meshgrid(np.arange(tps.gw, dtype=np.float32), np.arange(tps.gh, dtype=np.float32))[0]
    gi_y = tps.gi_y if tps.gi_y.shape == (tps.gh, tps.gw) else np.meshgrid(np.arange(tps.gw, dtype=np.float32), np.arange(tps.gh, dtype=np.float32))[1]
    fwd_2ch = np.stack((du_fwd, dv_fwd), axis=-1)
    inv_2ch = fwd_2ch
    inv_su = np.float32(1.0 / max(tps.step_u, 1e-6))
    inv_sv = np.float32(1.0 / max(tps.step_v, 1e-6))
    max_gx = np.float32(tps.gw - 1.0)
    max_gy = np.float32(tps.gh - 1.0)
    for _ in range(4):
        qx = np.clip(gi_x - inv_2ch[..., 0] * inv_su, np.float32(0.0), max_gx)
        qy = np.clip(gi_y - inv_2ch[..., 1] * inv_sv, np.float32(0.0), max_gy)
        inv_2ch = cv2.remap(fwd_2ch, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    du_inv = inv_2ch[..., 0] * tps.outer_rim_coarse
    dv_inv = inv_2ch[..., 1] * tps.outer_rim_coarse

    if occ_coarse_soft is not None:
        keep = np.clip(1.0 - occ_coarse_soft, 0.0, 1.0).astype(np.float32)
        du_inv *= keep
        dv_inv *= keep

    min_j, det_j = _min_inv_jacobian_coarse(du_inv, dv_inv, tps.step_u, tps.step_v)
    if min_j < min_det_j_target:
        for _ in range(4):
            if min_j >= min_det_j_target:
                break
            du_inv = cv2.GaussianBlur(du_inv, (0, 0), sigmaX=1.35, sigmaY=1.35) * tps.outer_rim_coarse
            dv_inv = cv2.GaussianBlur(dv_inv, (0, 0), sigmaX=1.35, sigmaY=1.35) * tps.outer_rim_coarse
            if occ_coarse_soft is not None:
                keep = np.clip(1.0 - occ_coarse_soft, 0.0, 1.0).astype(np.float32)
                du_inv *= keep
                dv_inv *= keep
            min_j, det_j = _min_inv_jacobian_coarse(du_inv, dv_inv, tps.step_u, tps.step_v)

        if min_j < min_det_j_target:
            det_j_clamped = True
            lo, hi = 0.0, 1.0
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                mj, _ = _min_inv_jacobian_coarse(du_inv * mid, dv_inv * mid, tps.step_u, tps.step_v)
                if mj >= min_det_j_target + 0.005:
                    lo = mid
                else:
                    hi = mid
            du_inv = (du_inv * lo).astype(np.float32)
            dv_inv = (dv_inv * lo).astype(np.float32)

    return (du_inv, dv_inv, det_j_clamped)


def _sample_canonical_to_roi(
    coarse_map: np.ndarray,
    tps: _SingleSideTPSBasis,
    origin_x: float,
    origin_y: float,
    px_per_mm: float,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    interp: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """Bilinearly sample canonical grid onto destination pixel window [y0:y1, x0:x1] (zero bicubic overshoot!)."""
    inv_ppm = 1.0 / max(px_per_mm, 1e-6)
    xs = np.arange(x0, x1, dtype=np.float32)
    ys = np.arange(y0, y1, dtype=np.float32)
    u_mm = (xs - float(origin_x)) * inv_ppm
    v_mm = (ys - float(origin_y)) * inv_ppm
    gx = ((u_mm - tps.u_min) / max(tps.u_max - tps.u_min, 1e-6)) * (tps.gw - 1)
    gy = ((v_mm - tps.v_min) / max(tps.v_max - tps.v_min, 1e-6)) * (tps.gh - 1)
    map_x, map_y = np.meshgrid(gx.astype(np.float32), gy.astype(np.float32))
    return cv2.remap(coarse_map.astype(np.float32), map_x, map_y, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)


def _compute_occlusion_weights_with_hysteresis(
    occ_coverage: np.ndarray,
    is_quasi_static: np.ndarray,
    *,
    has_external_matte: bool,
    cautious_occlusion: bool,
) -> np.ndarray:
    n = len(occ_coverage)
    w_occ = np.ones(n, dtype=np.float32)
    locked_zero = False
    for t in range(n):
        cov = float(occ_coverage[t])
        use_cautious = (not has_external_matte) or bool(is_quasi_static[t]) or cautious_occlusion
        lo, hi = (0.15, 0.35) if use_cautious else (0.35, 0.60)
        if locked_zero:
            if cov < (hi - 0.04):
                locked_zero = False
                w_occ[t] = float(1.0 - _smoothstep(cov, lo, hi))
            else:
                w_occ[t] = 0.0
        else:
            if cov >= hi:
                locked_zero = True
                w_occ[t] = 0.0
            else:
                w_occ[t] = float(1.0 - _smoothstep(cov, lo, hi))
    return w_occ


def _smooth_shot_weights_preserving_hard_zeros(w_raw: np.ndarray, hard_zero: np.ndarray) -> np.ndarray:
    """Smooth weights over ~6 frames ONLY within contiguous active runs; NEVER leak into hard-zero frames!"""
    n = len(w_raw)
    out = np.zeros(n, dtype=np.float32)
    active = (~hard_zero) & (w_raw > 1e-6)
    i = 0
    while i < n:
        if not active[i]:
            i += 1
            continue
        j = i
        while j < n and active[j]:
            j += 1
        seg = w_raw[i:j].astype(np.float32)
        seg_n = j - i
        if seg_n < 4:
            out[i:j] = seg
        else:
            k = min(7, seg_n if seg_n % 2 == 1 else seg_n - 1)
            if k < 3:
                out[i:j] = seg
            else:
                win = np.hanning(k + 2)[1:-1].astype(np.float32)
                win /= float(np.sum(win))
                pad = k // 2
                padded = np.pad(seg, pad, mode="edge")
                out[i:j] = np.convolve(padded, win, mode="valid").astype(np.float32)
        i = j
    out[hard_zero] = 0.0
    return out


def group_latent_mask_temporal(
    latent_mask: np.ndarray,
    video_vae_stride: str,
    shot_bounds: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Group generous near-binary latent_mask temporally by causal VAE stride strictly within each shot."""
    b = int(latent_mask.shape[0])
    if b <= 1 or video_vae_stride == "pixel_1x":
        return latent_mask

    bounds = shot_bounds if shot_bounds else [(0, b)]
    out = latent_mask.copy()

    for st, en in bounds:
        st_c = max(0, min(b, int(st)))
        en_c = max(st_c, min(b, int(en)))
        seg_n = en_c - st_c
        if seg_n <= 1:
            continue

        if video_vae_stride == "h3_17_5":
            chunk_start = 0
            while chunk_start < seg_n:
                chunk_end = min(seg_n, chunk_start + 17)
                t = chunk_start + 1
                while t < chunk_end:
                    t_end = min(chunk_end, t + 4)
                    grp_max = np.max(out[st_c + t : st_c + t_end], axis=0)
                    out[st_c + t : st_c + t_end] = grp_max[None, ...]
                    t = t_end
                chunk_start = chunk_end
        elif video_vae_stride in ("wan_4x", "ltx_8x"):
            stride = 4 if video_vae_stride == "wan_4x" else 8
            t = 1
            while t < seg_n:
                t_end = min(seg_n, t + stride)
                grp_max = np.max(out[st_c + t : st_c + t_end], axis=0)
                out[st_c + t : st_c + t_end] = grp_max[None, ...]
                t = t_end

    return out


def _build_generous_latent_mask_patch(
    latent_roi: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    h: int,
    w: int,
) -> tuple[int, int, int, int, np.ndarray] | None:
    """Dilate chest core mask by ~2 latent tokens inside a tight padded ROI, returning only the non-zero patch."""
    if latent_roi.size == 0 or float(latent_roi.max()) < 0.05:
        return None
    dil_r = max(16, int(round(0.025 * max(h, w))))
    pad = dil_r + 8
    px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
    px1, py1 = min(w, x1 + pad), min(h, y1 + pad)
    pw, ph = px1 - px0, py1 - py0
    if pw < 8 or ph < 8:
        return None
    patch = np.zeros((ph, pw), dtype=np.uint8)
    patch[y0 - py0 : y1 - py0, x0 - px0 : x1 - px0] = (latent_roi > 0.25).astype(np.uint8)
    ds = 4
    sw, sh = max(8, pw // ds), max(8, ph // ds)
    r_s = max(2, int(round(dil_r / float(ds))))
    small = cv2.resize(patch, (sw, sh), interpolation=cv2.INTER_AREA)
    k = _get_ellipse_kernel(2 * r_s + 1)
    dil_s = cv2.dilate((small > 0).astype(np.uint8), k).astype(np.float32)
    dil_s = cv2.GaussianBlur(dil_s, (5, 5), 1.0)
    up = cv2.resize(dil_s, (pw, ph), interpolation=cv2.INTER_LINEAR)
    return (px0, py0, px1, py1, np.clip(up * np.float32(1.35), np.float32(0.0), np.float32(1.0)))


def _build_generous_latent_mask_roi(
    latent_roi: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    h: int,
    w: int,
) -> np.ndarray:
    """Dilate chest core mask by ~2 latent tokens inside a tight padded ROI (~0.3 ms/f, NEVER cuts occluders!)."""
    out = np.zeros((h, w), dtype=np.float32)
    res = _build_generous_latent_mask_patch(latent_roi, x0, y0, x1, y1, h, w)
    if res is not None:
        px0, py0, px1, py1, up = res
        out[py0:py1, px0:px1] = up
    return out


def _extract_occ_roi(
    occ_frame: np.ndarray | None,
    occ_patch: tuple[int, int, int, int, np.ndarray] | None,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    *,
    occ_is_u8: bool,
) -> tuple[bool, np.ndarray | None]:
    """Slice float32 [0, 1] occlusion ROI over [y0:y1, x0:x1] from either a dense frame or a sparse patch."""
    if occ_patch is not None:
        px0, py0, px1, py1, p_arr = occ_patch
        ix0, iy0 = max(x0, px0), max(y0, py0)
        ix1, iy1 = min(x1, px1), min(y1, py1)
        if ix1 <= ix0 or iy1 <= iy0:
            return (False, None)
        sub_p = p_arr[iy0 - py0 : iy1 - py0, ix0 - px0 : ix1 - px0]
        if p_arr.dtype == np.uint8:
            if int(sub_p.max()) <= 2:
                return (False, None)
            roi = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
            roi[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = sub_p.astype(np.float32) * np.float32(1.0 / 255.0)
            return (True, roi)
        if float(sub_p.max()) <= 0.01:
            return (False, None)
        roi = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
        roi[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = sub_p
        return (True, roi)
    if occ_frame is None or occ_frame.size == 0:
        return (False, None)
    occ_raw = occ_frame[y0:y1, x0:x1]
    if occ_is_u8 and occ_raw.dtype == np.uint8:
        if int(occ_raw.max()) <= 2:
            return (False, None)
        return (True, occ_raw.astype(np.float32) * np.float32(1.0 / 255.0))
    if float(occ_raw.max()) <= 0.01:
        return (False, None)
    return (True, occ_raw)


def _check_profile_tear(
    frame_img: np.ndarray,
    side_bases: dict[str, _SingleSideTPSBasis],
    deltas_by_side_mm: dict[str, tuple[np.ndarray, np.ndarray]],
    origin_x: float,
    origin_y: float,
    px_per_mm: float,
    yaw_rad: float,
) -> bool:
    """Lightweight side-profile silhouette tear check evaluated strictly on the CURRENT frame & scaled deltas."""
    h, w = frame_img.shape[:2]
    yaw_deg = abs(math.degrees(math.atan2(math.sin(yaw_rad), math.cos(yaw_rad))))
    if yaw_deg >= 60.0:
        near_sd = "R" if math.sin(yaw_rad) >= 0 else "L"
        if near_sd in side_bases and near_sd in deltas_by_side_mm:
            tps_n = side_bases[near_sd]
            dx_n3_px = float(deltas_by_side_mm[near_sd][0][tps_n.n3_idx]) * float(px_per_mm)
            dir_sign = 1.0 if math.sin(yaw_rad) >= 0 else -1.0
            if dir_sign * dx_n3_px > 14.0:
                n3_px = int(round(origin_x + float(tps_n.ctrl_rest_mm[tps_n.n3_idx, 0]) * px_per_mm))
                n3_py = int(round(origin_y + float(tps_n.ctrl_rest_mm[tps_n.n3_idx, 1]) * px_per_mm))
                in_x = max(0, min(w - 1, int(round(n3_px - dir_sign * 16.0 * px_per_mm))))
                out_x = max(0, min(w - 1, int(round(n3_px + dir_sign * abs(dx_n3_px)))))
                py_c = max(0, min(h - 1, n3_py))
                p_out = frame_img[py_c, out_x].astype(np.float32)
                p_in = frame_img[py_c, in_x].astype(np.float32)
                if frame_img.dtype == np.uint8:
                    p_out *= np.float32(1.0 / 255.0)
                    p_in *= np.float32(1.0 / 255.0)
                if float(np.linalg.norm(p_out - p_in)) > 0.25:
                    return True
    return False


def _build_person_field_roi(
    frame_img: np.ndarray,
    side_bases: dict[str, _SingleSideTPSBasis],
    deltas_by_side_mm: dict[str, tuple[np.ndarray, np.ndarray]],
    side_weights: dict[str, float],
    origin_x: float,
    origin_y: float,
    px_per_mm: float,
    occ_frame: np.ndarray | None,
    *,
    has_external_matte: bool,
    yaw_rad: float,
    occ_is_u8: bool = False,
    occ_patch: tuple[int, int, int, int, np.ndarray] | None = None,
    compute_latent_mask: bool = True,
) -> tuple[int, int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, bool] | None:
    """Compute one person's ROI displacement field (dx_roi, dy_roi), masks, and damage flags before global det J + remap."""
    h, w = frame_img.shape[:2]
    active_sides = [sd for sd in ("L", "R") if side_weights.get(sd, 0.0) > 1e-6 and sd in side_bases]
    if not active_sides:
        return None

    u_min = min(side_bases[sd].u_min for sd in active_sides)
    u_max = max(side_bases[sd].u_max for sd in active_sides)
    v_min = min(side_bases[sd].v_min for sd in active_sides)
    v_max = max(side_bases[sd].v_max for sd in active_sides)

    x0 = max(0, int(math.floor(origin_x + u_min * px_per_mm)))
    x1 = min(w, int(math.ceil(origin_x + u_max * px_per_mm)))
    y0 = max(0, int(math.floor(origin_y + v_min * px_per_mm)))
    y1 = min(h, int(math.ceil(origin_y + v_max * px_per_mm)))

    if x1 - x0 < 8 or y1 - y0 < 8:
        return None

    rh, rw = y1 - y0, x1 - x0
    has_occ, occ_roi = _extract_occ_roi(occ_frame, occ_patch, x0, y0, x1, y1, occ_is_u8=occ_is_u8)

    occ_s_roi: np.ndarray | None = None
    if (not has_external_matte) and has_occ and occ_roi is not None:
        occ_d = cv2.dilate((occ_roi > 0.25).astype(np.uint8), _ELLIPSE_7X7).astype(np.float32)
        occ_s_roi = cv2.GaussianBlur(occ_d, (7, 7), 1.6)

    dx_roi = np.zeros((rh, rw), dtype=np.float32)
    dy_roi = np.zeros((rh, rw), dtype=np.float32)
    chest_roi = np.zeros((rh, rw), dtype=np.float32)
    latent_roi = np.zeros((rh, rw), dtype=np.float32) if compute_latent_mask else np.zeros((0, 0), dtype=np.float32)
    det_j_clamped = False

    inv_ppm = np.float32(1.0 / max(px_per_mm, 1e-6))
    ppm_f32 = np.float32(px_per_mm)
    xs_roi = np.arange(x0, x1, dtype=np.float32)
    ys_roi = np.arange(y0, y1, dtype=np.float32)
    u_mm_vec = (xs_roi - np.float32(origin_x)) * inv_ppm
    v_mm_vec = (ys_roi - np.float32(origin_y)) * inv_ppm

    for sd in active_sides:
        sw = float(side_weights[sd])
        sw_f32 = np.float32(sw)
        tps = side_bases[sd]
        du_s_mm, dv_s_mm = deltas_by_side_mm[sd]

        occ_coarse_soft: np.ndarray | None = None
        if occ_s_roi is not None:
            us = np.linspace(tps.u_min, tps.u_max, tps.gw, dtype=np.float32)
            vs = np.linspace(tps.v_min, tps.v_max, tps.gh, dtype=np.float32)
            mx, my = np.meshgrid(origin_x + us * px_per_mm - float(x0), origin_y + vs * px_per_mm - float(y0))
            occ_coarse_soft = cv2.remap(occ_s_roi, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

        du_inv_mm, dv_inv_mm, clamped_s = _solve_single_side_coarse_field(
            tps, du_s_mm * sw, dv_s_mm * sw, occ_coarse_soft=occ_coarse_soft, min_det_j_target=0.22
        )
        if clamped_s:
            det_j_clamped = True

        # Crop to the exact in-bounds sub-rect of this side (skips ~45% out-of-bounds zeros on frontal L/R pairs!)
        gx = (u_mm_vec - np.float32(tps.u_min)) * np.float32((tps.gw - 1) / max(tps.u_max - tps.u_min, 1e-6))
        gy = (v_mm_vec - np.float32(tps.v_min)) * np.float32((tps.gh - 1) / max(tps.v_max - tps.v_min, 1e-6))
        valid_x = np.flatnonzero((gx > np.float32(-1.0)) & (gx < np.float32(tps.gw)))
        valid_y = np.flatnonzero((gy > np.float32(-1.0)) & (gy < np.float32(tps.gh)))
        if valid_x.size == 0 or valid_y.size == 0:
            continue
        ix0, ix1 = int(valid_x[0]), int(valid_x[-1]) + 1
        iy0, iy1 = int(valid_y[0]), int(valid_y[-1]) + 1

        map_x, map_y = np.meshgrid(gx[ix0:ix1], gy[iy0:iy1])
        n_ch = 4 if compute_latent_mask else 3
        packed = np.empty((tps.gh, tps.gw, n_ch), dtype=np.float32)
        packed[..., 0] = du_inv_mm
        packed[..., 1] = dv_inv_mm
        packed[..., 2] = tps.chest_mask_coarse
        if compute_latent_mask:
            packed[..., 3] = tps.latent_core_coarse
        sampled = cv2.remap(packed, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

        dx_roi[iy0:iy1, ix0:ix1] += sampled[..., 0] * ppm_f32
        dy_roi[iy0:iy1, ix0:ix1] += sampled[..., 1] * ppm_f32
        cm_s = np.clip(sampled[..., 2], np.float32(0.0), np.float32(1.0)) * sw_f32
        np.maximum(chest_roi[iy0:iy1, ix0:ix1], cm_s, out=chest_roi[iy0:iy1, ix0:ix1])
        if compute_latent_mask:
            lm_s = np.clip(sampled[..., 3], np.float32(0.0), np.float32(1.0)) * sw_f32
            np.maximum(latent_roi[iy0:iy1, ix0:ix1], lm_s, out=latent_roi[iy0:iy1, ix0:ix1])

    profile_tear = _check_profile_tear(frame_img, side_bases, deltas_by_side_mm, origin_x, origin_y, px_per_mm, yaw_rad)

    return (x0, y0, x1, y1, dx_roi, dy_roi, chest_roi, latent_roi, det_j_clamped, profile_tear)


def _finalize_and_remap_roi(
    frame_img: np.ndarray,
    out_frame: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    dx_roi: np.ndarray,
    dy_roi: np.ndarray,
    chest_roi: np.ndarray,
    latent_roi: np.ndarray,
    occ_frame: np.ndarray | None,
    *,
    has_external_matte: bool,
    det_j_clamped: bool,
    profile_tear: bool,
    capture_field: bool = False,
    compute_latent_mask: bool = True,
    signed_dy_out: list[float] | None = None,
    occ_is_u8: bool = False,
    occ_patch: tuple[int, int, int, int, np.ndarray] | None = None,
    in_place_src: bool = False,
    comp_mask_dst: np.ndarray | None = None,
    latent_mask_dst: np.ndarray | None = None,
    return_full_masks: bool = True,
) -> tuple[np.ndarray, np.ndarray, bool, float, bool, float, float, tuple[np.ndarray, np.ndarray] | None]:
    """Enforce occlusion feather + strict 4-corner pixel det J >= 0.20 on a (single- or multi-person) ROI and remap once."""
    h, w = frame_img.shape[:2]
    rh, rw = y1 - y0, x1 - x0
    frame_is_u8 = frame_img.dtype == np.uint8
    out_is_u8 = out_frame.dtype == np.uint8

    has_occ, occ_roi = _extract_occ_roi(occ_frame, occ_patch, x0, y0, x1, y1, occ_is_u8=occ_is_u8)

    if (not has_external_matte) and has_occ and occ_roi is not None:
        occ_bin = (occ_roi > 0.35).astype(np.uint8)
        occ_exp = cv2.dilate(occ_bin, _ELLIPSE_9X9).astype(np.float32)
        max_d_roi = float(max(max(-float(dx_roi.min()), float(dx_roi.max())), max(-float(dy_roi.min()), float(dy_roi.max()))))
        sig = max(4.0, min(14.0, 0.55 * max_d_roi + 2.5))
        if sig > 5.0 and rh >= 32 and rw >= 32:
            sh, sw_d = max(8, rh // 2), max(8, rw // 2)
            small_occ = cv2.resize(occ_exp, (sw_d, sh), interpolation=cv2.INTER_AREA)
            sig_s = sig * 0.5
            ks_s = int(2 * math.ceil(2.5 * sig_s) + 1)
            blur_s = cv2.GaussianBlur(small_occ, (ks_s, ks_s), sig_s)
            occ_blur = cv2.resize(blur_s, (rw, rh), interpolation=cv2.INTER_LINEAR)
        else:
            ks = int(2 * math.ceil(2.5 * sig) + 1)
            occ_blur = cv2.GaussianBlur(occ_exp, (ks, ks), sig)
        occ_feathered = np.maximum(occ_bin.astype(np.float32), occ_blur)
        keep_px = np.clip(np.float32(1.0) - occ_feathered, np.float32(0.0), np.float32(1.0))
        dx_roi = dx_roi * keep_px
        dy_roi = dy_roi * keep_px

    # ---- TRUE 4-CORNER PIXEL-LEVEL det J >= 0.20 GUARANTEE RIGHT BEFORE cv2.remap! ----
    dx_roi, dy_roi, clamped_now, min_det_j_px = _clamp_pixel_det_j_roi(dx_roi, dy_roi, floor=0.20, target=0.205)
    if clamped_now:
        det_j_clamped = True

    if dx_roi.size:
        mag2 = dx_roi * dx_roi + dy_roi * dy_roi
        eff_disp_px = math.sqrt(float(mag2.max()))
    else:
        mag2 = None
        eff_disp_px = 0.0

    max_shift = int(math.ceil(max(eff_disp_px, 2.0))) + 4
    sx0, sy0 = max(0, x0 - max_shift), max(0, y0 - max_shift)
    sx1, sy1 = min(w, x1 + max_shift), min(h, y1 + max_shift)

    # In-place 1D-broadcast map build avoids temporary (rh, rw) float32 allocations
    map_x = np.empty((rh, rw), dtype=np.float32)
    np.subtract(np.arange(x0 - sx0, x1 - sx0, dtype=np.float32)[None, :], dx_roi, out=map_x)
    np.clip(map_x, np.float32(0.0), np.float32(sx1 - sx0 - 1), out=map_x)
    map_y = np.empty((rh, rw), dtype=np.float32)
    np.subtract(np.arange(y0 - sy0, y1 - sy0, dtype=np.float32)[:, None], dy_roi, out=map_y)
    np.clip(map_y, np.float32(0.0), np.float32(sy1 - sy0 - 1), out=map_y)

    cm_roi = chest_roi * np.clip(np.float32(1.0) - occ_roi, np.float32(0.0), np.float32(1.0)) if occ_roi is not None else chest_roi
    hole_frac = 0.0

    if frame_is_u8 and out_is_u8 and not (has_external_matte and has_occ):
        # Fast direct uint8 ROI remap + AVX2 cv2.copyTo (zero fancy-index scatter copies!)
        src_view_u8 = frame_img[sy0:sy1, sx0:sx1]
        src_crop_u8 = (
            np.ascontiguousarray(src_view_u8)
            if (not frame_img.flags.c_contiguous)
            else (src_view_u8.copy() if in_place_src else src_view_u8)
        )
        warped_u8 = cv2.remap(src_crop_u8, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        cm_roi_u8 = np.clip(np.rint(cm_roi * np.float32(255.0)), np.float32(0.0), np.float32(255.0)).astype(np.uint8)
        moved = (mag2 > np.float32(1e-8)) if mag2 is not None else np.zeros((rh, rw), dtype=bool)
        write_mask = (cm_roi_u8 > 0) & moved
        if write_mask.any():
            out_roi_view = out_frame[y0:y1, x0:x1]
            if out_frame.flags.c_contiguous and out_roi_view.strides[-1] == 1:
                cv2.copyTo(warped_u8, write_mask.view(np.uint8), out_roi_view)
            else:
                out_roi_view[write_mask] = warped_u8[write_mask]
        if comp_mask_dst is not None:
            np.maximum(comp_mask_dst[y0:y1, x0:x1], cm_roi_u8, out=comp_mask_dst[y0:y1, x0:x1])
    else:
        if frame_is_u8:
            src_crop = np.ascontiguousarray(frame_img[sy0:sy1, sx0:sx1]).astype(np.float32) * np.float32(1.0 / 255.0)
            orig_roi = src_crop[y0 - sy0 : y1 - sy0, x0 - sx0 : x1 - sx0]
        else:
            src_view_f = frame_img[sy0:sy1, sx0:sx1]
            src_crop = (
                np.ascontiguousarray(src_view_f)
                if (not frame_img.flags.c_contiguous)
                else (src_view_f.copy() if in_place_src else src_view_f)
            )
            orig_roi = src_crop[y0 - sy0 : y1 - sy0, x0 - sx0 : x1 - sx0]

        if has_external_matte and has_occ and occ_roi is not None:
            _, occ_src = _extract_occ_roi(occ_frame, occ_patch, sx0, sy0, sx1, sy1, occ_is_u8=occ_is_u8)
            if occ_src is None:
                occ_src = np.zeros((sy1 - sy0, sx1 - sx0), dtype=np.float32)
            alpha_dil = cv2.dilate((occ_src > 0.25).astype(np.uint8), _ELLIPSE_5X5).astype(np.float32)
            w_bg = np.clip(np.float32(1.0) - alpha_dil, np.float32(0.0), np.float32(1.0))

            weighted_img = src_crop * w_bg[..., None]
            num_roi = cv2.remap(weighted_img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            den_roi = cv2.remap(w_bg, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

            valid_den = den_roi >= 0.05
            warped_clean = np.where(
                valid_den[..., None],
                np.clip(num_roi / np.maximum(den_roi[..., None], np.float32(0.05)), np.float32(0.0), np.float32(1.0)),
                orig_roi,
            )

            moved_sig = (np.abs(dx_roi) >= 0.1) | (np.abs(dy_roi) >= 0.1)
            interior_holes = (~valid_den) & (chest_roi > 0.20) & (occ_roi < 0.99) & moved_sig
            chest_area = max(float((chest_roi > 0.20).sum()), 1.0)
            hole_frac = float(interior_holes.sum()) / chest_area
            if int(interior_holes.sum()) > 0:
                roi_u8 = np.clip(np.round(warped_clean * 255.0), 0, 255).astype(np.uint8)
                hole_u8 = (interior_holes.astype(np.uint8)) * 255
                inp_u8 = cv2.inpaint(roi_u8, hole_u8, 3, cv2.INPAINT_TELEA)
                inp_f32 = inp_u8.astype(np.float32) * np.float32(1.0 / 255.0)
                warped_clean = np.where(interior_holes[..., None], inp_f32, warped_clean)

            warped_clean = np.where(moved_sig[..., None], warped_clean, orig_roi)

            occ_a = np.clip(occ_roi, np.float32(0.0), np.float32(1.0))[..., None]
            out_roi = warped_clean * (np.float32(1.0) - occ_a) + orig_roi * occ_a
            out_roi = np.clip(np.where(occ_a >= 0.999, orig_roi, out_roi), np.float32(0.0), np.float32(1.0))
            if not out_is_u8:
                out_roi = np.where((cm_roi > np.float32(1e-6))[..., None], out_roi, orig_roi)
        else:
            warped_roi = cv2.remap(src_crop, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            moved = (mag2 > np.float32(1e-8)) if mag2 is not None else np.zeros((rh, rw), dtype=bool)
            write_f32 = moved if out_is_u8 else ((cm_roi > np.float32(1e-6)) & moved)
            out_roi = np.where(write_f32[..., None], np.clip(warped_roi, np.float32(0.0), np.float32(1.0)), orig_roi)

        if out_is_u8:
            cm_roi_u8 = np.clip(np.rint(cm_roi * np.float32(255.0)), np.float32(0.0), np.float32(255.0)).astype(np.uint8)
            roi_u8_out = np.clip(np.rint(out_roi * np.float32(255.0)), np.float32(0.0), np.float32(255.0)).astype(np.uint8)
            roi_mask = cm_roi_u8 > 0
            if roi_mask.any():
                out_roi_view = out_frame[y0:y1, x0:x1]
                if out_frame.flags.c_contiguous and out_roi_view.strides[-1] == 1:
                    cv2.copyTo(roi_u8_out, roi_mask.view(np.uint8), out_roi_view)
                else:
                    out_roi_view[roi_mask] = roi_u8_out[roi_mask]
            if comp_mask_dst is not None:
                np.maximum(comp_mask_dst[y0:y1, x0:x1], cm_roi_u8, out=comp_mask_dst[y0:y1, x0:x1])
        else:
            out_frame[y0:y1, x0:x1] = out_roi
            if comp_mask_dst is not None:
                np.maximum(comp_mask_dst[y0:y1, x0:x1], cm_roi, out=comp_mask_dst[y0:y1, x0:x1])

    if latent_mask_dst is not None and compute_latent_mask:
        l_patch = _build_generous_latent_mask_patch(latent_roi, x0, y0, x1, y1, h, w)
        if l_patch is not None:
            px0, py0, px1, py1, up = l_patch
            if latent_mask_dst.dtype == np.uint8:
                up_u8 = np.clip(np.rint(up * np.float32(255.0)), np.float32(0.0), np.float32(255.0)).astype(np.uint8)
                np.maximum(latent_mask_dst[py0:py1, px0:px1], up_u8, out=latent_mask_dst[py0:py1, px0:px1])
            else:
                np.maximum(latent_mask_dst[py0:py1, px0:px1], up, out=latent_mask_dst[py0:py1, px0:px1])

    if return_full_masks:
        comp_mask = np.zeros((h, w), dtype=np.float32)
        comp_mask[y0:y1, x0:x1] = cm_roi
        latent_mask = (
            _build_generous_latent_mask_roi(latent_roi, x0, y0, x1, y1, h, w)
            if compute_latent_mask
            else np.zeros((0, 0), dtype=np.float32)
        )
    else:
        comp_mask = np.zeros((0, 0), dtype=np.float32)
        latent_mask = np.zeros((0, 0), dtype=np.float32)

    if signed_dy_out is not None:
        signed_dy_out.append(_signed_dy_from_roi(dx_roi, dy_roi, mag2=mag2))
    captured = (dx_roi, dy_roi) if capture_field else None
    return (comp_mask, latent_mask, det_j_clamped, hole_frac, profile_tear, min_det_j_px, eff_disp_px, captured)


def _warp_single_frame_float32(
    frame_f32: np.ndarray,
    out_frame_f32: np.ndarray,
    side_bases: dict[str, _SingleSideTPSBasis],
    deltas_by_side_mm: dict[str, tuple[np.ndarray, np.ndarray]],
    side_weights: dict[str, float],
    origin_x: float,
    origin_y: float,
    px_per_mm: float,
    occ_frame: np.ndarray,
    *,
    has_external_matte: bool,
    yaw_rad: float,
    capture_field: bool = False,
    signed_dy_out: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, bool, float, bool, float, float, tuple[np.ndarray, np.ndarray] | None]:
    """Compose per-side canonical TPS fields smoothly across 50..70 deg yaw, enforce 4-corner pixel det J >= 0.20, and remap."""
    h, w = frame_f32.shape[:2]
    built = _build_person_field_roi(
        frame_f32,
        side_bases,
        deltas_by_side_mm,
        side_weights,
        origin_x,
        origin_y,
        px_per_mm,
        occ_frame,
        has_external_matte=has_external_matte,
        yaw_rad=yaw_rad,
    )
    if built is None:
        if signed_dy_out is not None:
            signed_dy_out.append(0.0)
        z = np.zeros((h, w), dtype=np.float32)
        return (z, z, False, 0.0, False, 1.0, 0.0, None)
    x0, y0, x1, y1, dx_roi, dy_roi, chest_roi, latent_roi, det_j_clamped, profile_tear = built
    return _finalize_and_remap_roi(
        frame_f32,
        out_frame_f32,
        x0,
        y0,
        x1,
        y1,
        dx_roi,
        dy_roi,
        chest_roi,
        latent_roi,
        occ_frame,
        has_external_matte=has_external_matte,
        det_j_clamped=det_j_clamped,
        profile_tear=profile_tear,
        capture_field=capture_field,
        signed_dy_out=signed_dy_out,
    )


def _passthrough_result(
    arr: np.ndarray,
    reason: str,
    telemetry: dict[str, Any] | None = None,
    *,
    compact_output: bool = False,
    compute_latent_mask: bool = True,
    return_bust_mask: bool = True,
) -> WarpResult:
    b, h, w = arr.shape[:3]
    z = (
        np.zeros((b, h, w), dtype=np.uint8 if compact_output else np.float32)
        if return_bust_mask
        else np.zeros((0, 0, 0), dtype=np.uint8 if compact_output else np.float32)
    )
    lm = (
        np.zeros((b, h, w), dtype=np.uint8 if compact_output else np.float32)
        if compute_latent_mask
        else np.zeros((0, 0, 0), dtype=np.uint8 if compact_output else np.float32)
    )
    tel = dict(telemetry) if telemetry else {}
    tel.update({"applied": False, "needs_stage2": False, "reason": reason})
    return WarpResult(
        images_rgb=arr,
        bust_mask=z,
        debug_rgb=arr[:1],
        applied=False,
        reason=reason,
        telemetry=tel,
        sim=None,
        latent_mask=lm,
        needs_stage2=False,
    )


def _enforce_advisor_on_sim(
    sim: MotionSimulationResult,
    eff_condition: str,
    *,
    shot: ShotTrack | None = None,
    fps: float = 24.0,
) -> MotionSimulationResult:
    """If advisor tightened eff_condition below sim.condition, resimulate preserving frequency_hz & amplitude_scale."""
    if (
        eff_condition in CONDITION_MOBILITY_RANK
        and sim.condition in CONDITION_MOBILITY_RANK
        and CONDITION_MOBILITY_RANK[eff_condition] < CONDITION_MOBILITY_RANK[sim.condition]
    ):
        if sim.activity in ACTIVITIES:
            return simulate_from_activity(
                volume_ml=sim.volume_ml,
                condition=eff_condition,
                activity=sim.activity,
                frames=sim.frames,
                fps=sim.fps,
                confirm_adult_character=True,
                side=sim.side,
                softness=sim.softness,
                damping=sim.damping,
                volume_mode="interpolate",
                sim_fps=max(60, sim.sim_fps),
                frequency_hz=sim.frequency_hz,
                amplitude_scale=sim.amplitude_scale,
            )
        if shot is not None:
            return simulate_dual_from_thorax_drives(
                thorax_x_m=shot.drive_x_m,
                thorax_y_m=shot.drive_y_m,
                thorax_z_m=shot.drive_z_m,
                yaw_rad=shot.yaw_rad,
                fps=fps,
                volume_ml=sim.volume_ml,
                condition=eff_condition,
                confirm_adult_character=True,
                side=sim.side,
                softness=sim.softness,
                damping=sim.damping,
                volume_mode="interpolate",
                sim_fps=max(120, int(round(fps * 4))),
            )
        return simulate_dual_from_thorax_drives(
            thorax_x_m=sim.thorax_x_mm * 0.001,
            thorax_y_m=sim.thorax_y_mm * 0.001,
            thorax_z_m=(sim.thorax_z_mm * 0.001) if sim.thorax_z_mm is not None else None,
            yaw_rad=0.0,
            fps=sim.fps,
            volume_ml=sim.volume_ml,
            condition=eff_condition,
            confirm_adult_character=True,
            side=sim.side,
            softness=sim.softness,
            damping=sim.damping,
            volume_mode="interpolate",
            sim_fps=max(120, int(round(sim.fps * 4))),
        )
    return sim


def _merge_explicit_occlusion_into_track(
    track: TrackAnalysisResult,
    occlusion_mask: np.ndarray,
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray, bool]]]:
    ext = normalize_external_occlusion_mask(occlusion_mask, track.frames, track.height, track.width)
    assert ext is not None
    if track.occ_patches is not None and track.occlusion_mask.size == 0:
        merged = ext.copy()
        for fi, p_t in enumerate(track.occ_patches):
            if p_t is not None and fi < track.frames:
                px0, py0, px1, py1, p_arr = p_t
                p_f = p_arr.astype(np.float32) * np.float32(1.0 / 255.0) if p_arr.dtype == np.uint8 else p_arr
                np.maximum(merged[fi, py0:py1, px0:px1], p_f, out=merged[fi, py0:py1, px0:px1])
    elif track.occlusion_mask.dtype == np.uint8:
        merged = np.empty_like(ext, dtype=np.float32)
        for fi in range(track.frames):
            merged[fi] = np.maximum(track.occlusion_mask[fi].astype(np.float32) * (1.0 / 255.0), ext[fi])
    else:
        merged = np.maximum(track.occlusion_mask, ext)
    per_shot_occ: list[tuple[np.ndarray, np.ndarray, bool]] = []
    for shot in track.shots:
        if shot.eligible:
            cov, qs = compute_occ_metrics_for_shot(
                merged[shot.start : shot.end],
                shot.anchor_x_px,
                shot.anchor_y_px,
                shot.anchor_type,
                shot.yaw_rad,
                shot.px_per_mm,
            )
            per_shot_occ.append((cov, qs, True))
        else:
            per_shot_occ.append((shot.occ_coverage, shot.is_quasi_static_occ, True))
    return (merged, per_shot_occ)


def _validate_or_retrack_target(
    track: TrackAnalysisResult,
    target_track: int,
    *,
    arr: np.ndarray,
    fps: float,
    pose_keypoints: Any,
    pose_keypoints_json: str,
    occlusion_mask: np.ndarray | None,
    roi_mode: str,
    view_angle: str,
    camera_stabilize: bool,
    manual_chest_x: float,
    manual_chest_y: float,
    manual_px_per_mm: float,
    chest_tilt_deg: float,
) -> tuple[TrackAnalysisResult | None, bool, str | None]:
    """Validate precomputed track against requested target_track; fail closed on multi-person track_all_people tracks when target_track < 0."""
    elig_shots = [s for s in track.shots if s.eligible]
    if target_track < 0:
        if any((s.person_count > 1 or len(s.sub_tracks) > 1) and s.selected_track < 0 for s in elig_shots):
            return (
                None,
                False,
                "SKIPPED_MULTI_PERSON_NO_TARGET: precomputed track contains multiple people (track_all_people=True); "
                "set target_track >= 0 or multi_person_mode='all_confirmed_adults'.",
            )
        return (track, True, None)
    if elig_shots and all(s.selected_track == target_track and target_track < s.person_count for s in elig_shots):
        return (track, True, None)

    # Check if raw pose is supplied so we can re-track for the requested target_track
    if pose_keypoints is not None or bool((pose_keypoints_json or "").strip()):
        retracked = analyze_video_track(
            arr,
            fps=fps,
            pose_keypoints=pose_keypoints,
            pose_keypoints_json=pose_keypoints_json,
            occlusion_mask=occlusion_mask,
            target_track=target_track,
            roi_mode=roi_mode,
            view_angle=view_angle,
            camera_stabilize=camera_stabilize,
            manual_chest_x=manual_chest_x,
            manual_chest_y=manual_chest_y,
            manual_px_per_mm=manual_px_per_mm,
            chest_tilt_deg=chest_tilt_deg,
            render_debug=False,
        )
        return (retracked, False, None)

    sel_info = elig_shots[0].selected_track if elig_shots else -1
    cnt_info = elig_shots[0].person_count if elig_shots else 0
    return (
        None,
        False,
        f"SKIPPED_INVALID_TARGET_TRACK: requested target_track={target_track} conflicts with precomputed track "
        f"(selected={sel_info}, person_count={cnt_info}).",
    )


def warp_video_self_refine(
    images_rgb_f32: np.ndarray,
    *,
    fps: float = 24.0,
    volume_ml: float = 400.0,
    condition: str = "bra",
    confirm_adult_character: bool = False,
    confirm_generated_or_cg: bool = False,
    enable_gate: bool = True,
    prompt: str = "",
    track: TrackAnalysisResult | None = None,
    advice: AdvisorResult | None = None,
    softness: float = 1.0,
    damping: float = 1.0,
    volume_mode: str = "interpolate",
    warp_strength: float = 1.0,
    warp_mode: str = "residual",
    video_vae_stride: str = "pixel_1x",
    roi_mode: str = "auto",
    view_angle: str = "auto",
    pose_keypoints: Any = None,
    pose_keypoints_json: str = "",
    occlusion_mask: np.ndarray | None = None,
    target_track: int = -1,
    camera_stabilize: bool = True,
    manual_chest_x: float = 0.56,
    manual_chest_y: float = 0.74,
    manual_px_per_mm: float = 0.0,
    chest_tilt_deg: float = -12.0,
    motion_override: MotionSimulationResult | None = None,
    render_debug: bool = False,
    capture_pixel_fields: bool = False,
    multi_person_mode: str = "skip_if_multiple",
    per_track_volumes_json: str = "",
    compact_output: bool = False,
    compute_latent_mask: bool = True,
    return_bust_mask: bool = True,
    in_place_compact: bool = False,
) -> WarpResult:
    """Shot-aware v0.2 physics warp engine with dual-side NatuPy, 4-corner pixel det J >= 0.20, hybrid occlusion, and optional multi-person support.

    When `compact_output=True` and input is uint8 [0, 255], warps strictly in ROI space without full-video
    float32 allocations (~4-6x lower peak RAM for CLI). Optional `return_bust_mask=False` and
    `in_place_compact=True` (default True/False to keep public APIs unchanged) allow standalone CLI warp-only
    runs to avoid duplicate output/mask buffers.
    """
    raw_in = np.asarray(images_rgb_f32)
    use_u8_compact = bool(compact_output and raw_in.dtype == np.uint8)
    arr = raw_in if use_u8_compact else np.asarray(raw_in, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[-1] != 3:
        raise ValueError(f"Expected images shape (B, H, W, 3), got {arr.shape}.")
    b, h, w, _ = arr.shape

    def _pass(reason: str, tel: dict[str, Any] | None = None) -> WarpResult:
        return _passthrough_result(
            arr,
            reason,
            tel,
            compact_output=use_u8_compact,
            compute_latent_mask=compute_latent_mask,
            return_bust_mask=return_bust_mask,
        )

    minor_hit = check_minor_guard(prompt or "")
    if minor_hit is not None:
        return _pass(
            f"BLOCKED_MINOR_OR_AMBIGUOUS_AGE: hard adult-only guard triggered ({minor_hit}).",
            {"minor_guard_hit": minor_hit},
        )
    if not enable_gate:
        return _pass("SKIPPED_DISABLED_BY_UPSTREAM_GATE")
    if confirm_adult_character is not True:
        return _pass("SKIPPED_ADULT_NOT_CONFIRMED: confirm_adult_character must be True.")
    if confirm_generated_or_cg is not True:
        return _pass("SKIPPED_GENERATED_OR_CG_NOT_CONFIRMED: confirm_generated_or_cg must be True.")

    if multi_person_mode not in MULTI_PERSON_MODES:
        return _pass(f"SKIPPED_INVALID_MULTI_PERSON_MODE: unknown multi_person_mode={multi_person_mode!r}.")

    # When motion_override is supplied, initialize base condition from motion_override.condition (matching still mode!)
    # so motion_override is NEVER silently downgraded by the warp node's default condition widget when no advisor is connected!
    base_condition = motion_override.condition if motion_override is not None else condition
    adv_allow, adv_veto_reason, eff_condition, eff_strength, adv_cautious_occ = apply_monotonic_advice(
        base_condition, float(warp_strength), advice
    )
    if not adv_allow:
        return _pass(f"SKIPPED_BY_ADVISOR: {adv_veto_reason}", {"advisor": advice.to_dict() if advice else None})

    per_track_map, pt_err = _parse_per_track_volumes_json(per_track_volumes_json, eff_condition, volume_mode=volume_mode)
    if pt_err or per_track_map is None:
        return _pass(pt_err or "SKIPPED_INVALID_PER_TRACK_VOLUMES")

    if b < 3:
        return _pass(
            f"SKIPPED_TOO_FEW_FRAMES: video self-refine requires >= 3 frames (got {b}).",
            {"frames": b},
        )
    if h < 32 or w < 32:
        return _pass(
            f"SKIPPED_FRAME_TOO_SMALL: minimum supported resolution is 32x32 (got {w}x{h}).",
            {"width": w, "height": h},
        )
    if occlusion_mask is not None and np.asarray(occlusion_mask).size == 0:
        return _pass("SKIPPED_EMPTY_OCCLUSION_MASK: occlusion_mask has zero elements.")

    want_all_people = multi_person_mode == "all_confirmed_adults"

    # ---- Step 1: Obtain & Validate Shot-Segmented TrackAnalysisResult ----
    supplied_track = track is not None and track.frames == b and track.height == h and track.width == w
    if supplied_track and want_all_people:
        assert track is not None
        needs_retrack_all = any(s.person_count > 1 and not s.sub_tracks for s in track.shots)
        if needs_retrack_all:
            retrack_occ = occlusion_mask
            if retrack_occ is None and track.has_external_matte:
                # Explicitly decode compact uint8 [0..255] cached track mattes (even if max == 1!)
                if track.occlusion_mask.dtype == np.uint8:
                    retrack_occ = track.occlusion_mask.astype(np.float32) * (1.0 / 255.0)
                else:
                    retrack_occ = track.occlusion_mask
            track = analyze_video_track(
                arr,
                fps=fps,
                pose_keypoints=pose_keypoints,
                pose_keypoints_json=pose_keypoints_json,
                occlusion_mask=retrack_occ,
                target_track=-1,
                roi_mode=roi_mode,
                view_angle=view_angle,
                camera_stabilize=camera_stabilize,
                manual_chest_x=manual_chest_x,
                manual_chest_y=manual_chest_y,
                manual_px_per_mm=manual_px_per_mm,
                chest_tilt_deg=chest_tilt_deg,
                render_debug=False,
                analyze_all_people=True,
                compact_output=use_u8_compact,
            )
            supplied_track = False
    elif supplied_track:
        assert track is not None
        track, supplied_track, tt_err = _validate_or_retrack_target(
            track,
            target_track,
            arr=arr,
            fps=fps,
            pose_keypoints=pose_keypoints,
            pose_keypoints_json=pose_keypoints_json,
            occlusion_mask=occlusion_mask,
            roi_mode=roi_mode,
            view_angle=view_angle,
            camera_stabilize=camera_stabilize,
            manual_chest_x=manual_chest_x,
            manual_chest_y=manual_chest_y,
            manual_px_per_mm=manual_px_per_mm,
            chest_tilt_deg=chest_tilt_deg,
        )
        if tt_err is not None or track is None:
            return _pass(tt_err or "SKIPPED_INVALID_TARGET_TRACK")
    else:
        track = analyze_video_track(
            arr,
            fps=fps,
            pose_keypoints=pose_keypoints,
            pose_keypoints_json=pose_keypoints_json,
            occlusion_mask=occlusion_mask,
            target_track=(-1 if want_all_people else target_track),
            roi_mode=roi_mode,
            view_angle=view_angle,
            camera_stabilize=camera_stabilize,
            manual_chest_x=manual_chest_x,
            manual_chest_y=manual_chest_y,
            manual_px_per_mm=manual_px_per_mm,
            chest_tilt_deg=chest_tilt_deg,
            render_debug=False,
            analyze_all_people=want_all_people,
            compact_output=use_u8_compact,
        )

    if not track.has_eligible_subject:
        return _pass(track.reason, {"track": track.to_summary_dict()})

    if supplied_track and occlusion_mask is not None:
        eff_occ_full, per_shot_occ_override = _merge_explicit_occlusion_into_track(track, occlusion_mask)
        eff_occ_patches: list[tuple[int, int, int, int, np.ndarray] | None] | None = None
    else:
        eff_occ_full = track.occlusion_mask
        eff_occ_patches = track.occ_patches if (track.occ_patches is not None and eff_occ_full.size == 0) else None
        per_shot_occ_override = [(s.occ_coverage, s.is_quasi_static_occ, s.has_external_matte) for s in track.shots]

    occ_is_u8 = (eff_occ_full.dtype == np.uint8) or (eff_occ_patches is not None)
    can_in_place = bool(use_u8_compact and in_place_compact and arr.flags.writeable and arr.flags.c_contiguous)
    out_buf: np.ndarray | None = None
    comp_masks = (
        np.zeros((b, h, w), dtype=np.uint8 if use_u8_compact else np.float32)
        if return_bust_mask
        else np.zeros((0, 0, 0), dtype=np.uint8 if use_u8_compact else np.float32)
    )
    latent_masks = (
        np.zeros((b, h, w), dtype=np.uint8 if use_u8_compact else np.float32)
        if compute_latent_mask
        else np.zeros((0, 0, 0), dtype=np.uint8 if use_u8_compact else np.float32)
    )
    dbg_u8: np.ndarray | None = None

    signed_dy_series = np.zeros(b, dtype=np.float32)
    apex_x_series = np.full(b, 0.50 * w, dtype=np.float32)
    apex_y_series = np.full(b, 0.50 * h, dtype=np.float32)
    apex_populated = np.zeros(b, dtype=bool)

    any_shot_applied = False
    any_det_j_clamped = False
    max_hole_frac = 0.0
    any_profile_tear = False
    min_det_j_global = 1.0
    max_disp_global_px = 0.0
    eff_disp_global_px = 0.0
    primary_sim: MotionSimulationResult | None = None
    shot_telemetry: list[dict[str, Any]] = []
    captured_fields: list[tuple[np.ndarray, np.ndarray]] | None = [] if capture_pixel_fields else None

    use_residual = warp_mode == "residual"

    for s_idx, shot in enumerate(track.shots):
        st, en = shot.start, shot.end
        n = shot.length
        if not shot.eligible or n < 3:
            shot_telemetry.append(
                {
                    "shot": s_idx,
                    "start": st,
                    "end": en,
                    "applied": False,
                    "reason": shot.reason if not shot.eligible else "SKIPPED_SHORT_SHOT",
                }
            )
            continue

        if (not want_all_people) and (shot.person_count > 1 or len(shot.sub_tracks) > 1) and shot.selected_track < 0:
            shot_telemetry.append(
                {
                    "shot": s_idx,
                    "start": st,
                    "end": en,
                    "applied": False,
                    "reason": "SKIPPED_MULTI_PERSON_NO_TARGET",
                }
            )
            continue

        person_tracks = (
            [sub for sub in shot.sub_tracks if sub.eligible]
            if (want_all_people and shot.sub_tracks)
            else [shot]
        )
        multi_in_shot = len(person_tracks) > 1
        shot_persons_tel: list[dict[str, Any]] = []
        shot_any_applied = False

        # Stage A: simulate & gate every person in the shot
        active_plans: list[dict[str, Any]] = []
        for p_idx, p_shot in enumerate(person_tracks):
            p_tid = int(p_shot.selected_track) if p_shot.selected_track >= 0 else 0
            p_vol, p_raw_cond = per_track_map.get(p_tid, (volume_ml, eff_condition))
            # Enforce advisor monotonic condition cap on EVERY per-track override too!
            _, _, p_cond, _, _ = apply_monotonic_advice(p_raw_cond, eff_strength, advice)

            if (
                motion_override is not None
                and len(track.shots) == 1
                and not multi_in_shot
                and p_tid not in per_track_map
                and motion_override.frames >= n
            ):
                sim = _enforce_advisor_on_sim(motion_override, p_cond, shot=p_shot, fps=fps)
            else:
                sim = simulate_dual_from_thorax_drives(
                    thorax_x_m=p_shot.drive_x_m,
                    thorax_y_m=p_shot.drive_y_m,
                    thorax_z_m=p_shot.drive_z_m,
                    yaw_rad=p_shot.yaw_rad,
                    fps=fps,
                    volume_ml=p_vol,
                    condition=p_cond,
                    confirm_adult_character=True,
                    side="R" if p_shot.view_angle == "side_right" else "L",
                    softness=softness,
                    damping=damping,
                    volume_mode=volume_mode,
                    sim_fps=max(120, int(round(fps * 4))),
                )

            if primary_sim is None:
                primary_sim = sim

            if multi_in_shot:
                if supplied_track and occlusion_mask is not None:
                    p_occ_cov, p_is_qs = compute_occ_metrics_for_shot(
                        eff_occ_full[st:en],
                        p_shot.anchor_x_px,
                        p_shot.anchor_y_px,
                        p_shot.anchor_type,
                        p_shot.yaw_rad,
                        p_shot.px_per_mm,
                    )
                    p_has_ext = True
                else:
                    p_occ_cov, p_is_qs, p_has_ext = (
                        p_shot.occ_coverage,
                        p_shot.is_quasi_static_occ,
                        p_shot.has_external_matte,
                    )
            else:
                p_occ_cov, p_is_qs, p_has_ext = per_shot_occ_override[s_idx]

            w_occ = _compute_occlusion_weights_with_hysteresis(
                p_occ_cov,
                p_is_qs,
                has_external_matte=p_has_ext,
                cautious_occlusion=adv_cautious_occ,
            )
            hard_zero = (
                (p_shot.w_track <= 1e-6)
                | (p_shot.w_yaw <= 1e-6)
                | (p_shot.w_visible <= 1e-6)
                | (w_occ <= 1e-6)
                | (p_shot.w_pose <= 1e-6)
            )
            w_raw = p_shot.w_track * p_shot.w_yaw * p_shot.w_visible * w_occ * p_shot.w_pose
            w_smooth = _smooth_shot_weights_preserving_hard_zeros(w_raw, hard_zero)

            tilt_rad = math.radians(p_shot.chest_tilt_deg)
            ppm = float(p_shot.px_per_mm)

            # Fast shot-level torso segmentation pre-pass (<=24 frames, warm-started GrabCut):
            # - Skipped cleanly for tiny/synthetic monochrome frames.
            # - Enables background-locked deformation on all natural-color views (incl. side & manual ROI).
            # - Computes smoothed underbust midline recenter on auto frontal/3-4 shots (manual keeps user X exact)
            #   and fits horizontal x_scale to torso width on frontal/3-4 shots.
            is_manual_mode = p_shot.detection_method == "manual" or roi_mode == "manual"
            use_bg_lock = False
            x_scale = 1.0
            mid_x_shift = np.zeros(n, dtype=np.float32)
            median_recenter_px = 0.0
            first_fg_state: tuple[int, int, int, int, np.ndarray, float, float] | None = None
            if min(h, w) >= 180:
                n_samp = min(n, 24)
                samp_idxs = np.unique(np.linspace(0, n - 1, n_samp, dtype=int))
                bgd_p: np.ndarray | None = None
                fgd_p: np.ndarray | None = None
                first_fg_lt: int | None = None
                valid_lt: list[int] = []
                valid_dx: list[float] = []
                valid_tw: list[float] = []
                for lt_s_i in samp_idxs:
                    lt_s = int(lt_s_i)
                    f_s = st + lt_s
                    fr_u8_s = arr[f_s] if use_u8_compact else np.clip(np.rint(arr[f_s] * 255.0), 0.0, 255.0).astype(np.uint8)
                    yaw_s = float(p_shot.yaw_rad[lt_s])
                    sw_s = _side_visibility_weights_for_yaw(yaw_s)
                    ox_s, oy_s = _thorax_origin_from_anchor(
                        float(p_shot.anchor_x_px[lt_s]),
                        float(p_shot.anchor_y_px[lt_s]),
                        p_shot.anchor_type,
                        sim.rest_L,
                        sim.rest_R,
                        sw_s,
                        yaw_s,
                        tilt_rad,
                        ppm,
                    )
                    est = _estimate_torso_fg_roi(fr_u8_s, ox_s, oy_s, ppm, yaw_s, bgd_m=bgd_p, fgd_m=fgd_p)
                    if est is not None:
                        ex0, ey0, ex1, ey1, fg_s_e, mx_s, tw_s, bgd_p, fgd_p = est
                        if first_fg_state is None:
                            first_fg_state = (ex0, ey0, ex1, ey1, fg_s_e, ox_s, oy_s)
                            first_fg_lt = lt_s
                        valid_lt.append(lt_s)
                        valid_dx.append(mx_s - ox_s)
                        valid_tw.append(tw_s)

                if len(valid_lt) >= max(1, math.ceil(0.5 * len(samp_idxs))):
                    use_bg_lock = True
                    med_yaw_deg = abs(float(np.median(np.degrees(p_shot.yaw_rad))))
                    if med_yaw_deg < 50.0 and p_shot.detection_method != "openpose_keypoints":
                        med_tw = float(np.median(valid_tw))
                        if not is_manual_mode:
                            clamp_dx = 0.35 * med_tw
                            interp_dx = np.interp(
                                np.arange(n, dtype=np.float64),
                                np.asarray(valid_lt, dtype=np.float64),
                                np.clip(np.asarray(valid_dx, dtype=np.float64), -clamp_dx, clamp_dx),
                            ).astype(np.float32)
                            if n >= 5:
                                k_sm = min(9, n if n % 2 == 1 else n - 1)
                                if k_sm >= 3:
                                    win = np.hanning(k_sm + 2)[1:-1].astype(np.float32)
                                    win /= float(np.sum(win))
                                    pad = k_sm // 2
                                    interp_dx = np.convolve(
                                        np.pad(interp_dx, pad, mode="edge"), win, mode="valid"
                                    ).astype(np.float32)
                            mid_x_shift = interp_dx
                            if first_fg_state is not None and first_fg_lt is not None:
                                s0 = first_fg_state
                                first_fg_state = (
                                    s0[0],
                                    s0[1],
                                    s0[2],
                                    s0[3],
                                    s0[4],
                                    s0[5] + float(mid_x_shift[first_fg_lt]),
                                    s0[6],
                                )
                            median_recenter_px = float(np.median(mid_x_shift))
                        n3_x_abs_mm = 0.5 * (abs(sim.rest_L["N3"][0]) + abs(sim.rest_R["N3"][0])) * 1000.0
                        x_scale = float(np.clip(min(1.0, (0.28 * med_tw) / max(n3_x_abs_mm * ppm, 1.0)), 0.55, 1.0))

            shot_deltas_by_side: list[dict[str, tuple[np.ndarray, np.ndarray]]] = []
            is_stepped_plan = bool(p_shot.cadence_mode == "stepped_foreground" and len(p_shot.fg_hold_mask) == n)
            shot_deltas_unit: list[dict[str, tuple[np.ndarray, np.ndarray]]] | None = [] if is_stepped_plan else None
            shot_side_weights: list[dict[str, float]] = []
            shot_max_px = 0.0
            plan_state_kind: str | None = None
            plan_unit_d: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
            plan_sw_map: dict[str, float] | None = None

            for lt in range(n):
                yaw_t = float(p_shot.yaw_rad[lt])
                sw_map = _side_visibility_weights_for_yaw(yaw_t)
                shot_side_weights.append(sw_map)
                wf = float(w_smooth[lt]) * eff_strength

                obs_sub_mm = 0.0
                if use_residual:
                    obs_scale = min(0.7, 0.7 * float(p_shot.observed_conf[lt]))
                    obs_sub_mm = (obs_scale * float(p_shot.observed_rel_y_px[lt])) / max(ppm, 1e-6)

                per_side_d: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                per_side_u: dict[str, tuple[np.ndarray, np.ndarray]] | None = {} if is_stepped_plan else None
                frame_raw_peak_px = 0.0
                for sd in ("L", "R"):
                    if sw_map[sd] <= 1e-6:
                        continue
                    disp_d = sim.displacements_L[lt] if sd == "L" else sim.displacements_R[lt]
                    n3_dy_abs = max(abs(disp_d["N3"][1]), 1e-4)
                    du_l: list[float] = []
                    dv_l: list[float] = []
                    du_u_l: list[float] | None = [] if is_stepped_plan else None
                    dv_u_l: list[float] | None = [] if is_stepped_plan else None
                    for k in MOVING_CONTROL_POINTS:
                        du_mm, dv_mm = _project_3d_to_canonical_mm(disp_d[k], yaw_t, tilt_rad)
                        if x_scale < 1.0:
                            du_mm *= x_scale
                        if use_residual and obs_sub_mm != 0.0:
                            pt_rel = 1.0 if k in ("N2", "N3", "N4", "M3", "B3") else max(0.35, min(1.0, abs(disp_d[k][1]) / n3_dy_abs))
                            dv_mm = dv_mm - obs_sub_mm * pt_rel
                        if du_u_l is not None and dv_u_l is not None:
                            du_u_l.append(du_mm)
                            dv_u_l.append(dv_mm)
                        du_l.append(du_mm * wf)
                        dv_l.append(dv_mm * wf)
                    du_a = np.asarray(du_l, dtype=np.float32)
                    dv_a = np.asarray(dv_l, dtype=np.float32)
                    per_side_d[sd] = (du_a, dv_a)
                    if per_side_u is not None and du_u_l is not None and dv_u_l is not None:
                        per_side_u[sd] = (np.asarray(du_u_l, dtype=np.float32), np.asarray(dv_u_l, dtype=np.float32))
                    peak_f = float(np.max(np.hypot(du_a, dv_a))) * ppm * sw_map[sd]
                    if peak_f > frame_raw_peak_px:
                        frame_raw_peak_px = peak_f
                if is_stepped_plan:
                    # Mirror Stage B's exact active / zero / hold semantics so discarded held-frame
                    # simulation deltas NEVER bypass SKIPPED_STATIC_DEADBAND or inflate max_disp_px!
                    is_hold_p = bool(p_shot.fg_hold_mask[lt])
                    hz_or_tiny = bool(hard_zero[lt]) or float(w_smooth[lt]) < 1e-3
                    if not is_hold_p:
                        if hz_or_tiny or frame_raw_peak_px < 0.05:
                            plan_state_kind = "zero"
                            plan_unit_d = None
                            plan_sw_map = None
                            resolved_peak_px = 0.0
                        else:
                            plan_state_kind = "active"
                            plan_unit_d = per_side_u
                            plan_sw_map = sw_map
                            resolved_peak_px = frame_raw_peak_px
                    elif plan_state_kind == "zero":
                        resolved_peak_px = 0.0
                    elif plan_state_kind == "active" and plan_unit_d is not None and plan_sw_map is not None:
                        if hz_or_tiny:
                            resolved_peak_px = 0.0
                        else:
                            hold_peak_px = max(
                                (
                                    float(np.max(np.hypot(du_u, dv_u))) * wf * ppm * plan_sw_map[sd]
                                    for sd, (du_u, dv_u) in plan_unit_d.items()
                                ),
                                default=0.0,
                            )
                            resolved_peak_px = 0.0 if hold_peak_px < 0.05 else hold_peak_px
                    else:
                        # Held frame preceding the first active drawing evaluates directly (matching Stage B).
                        resolved_peak_px = 0.0 if (hz_or_tiny or frame_raw_peak_px < 0.05) else frame_raw_peak_px
                    if resolved_peak_px > shot_max_px:
                        shot_max_px = resolved_peak_px
                elif frame_raw_peak_px > shot_max_px:
                    shot_max_px = frame_raw_peak_px
                shot_deltas_by_side.append(per_side_d)
                if shot_deltas_unit is not None and per_side_u is not None:
                    shot_deltas_unit.append(per_side_u)

            deadband_px = max(1.25 * float(h) / 768.0, 3.0 * float(p_shot.tracker_noise_px))
            if shot_max_px < deadband_px:
                shot_persons_tel.append(
                    {
                        "track_id": p_tid,
                        "volume_ml": round(float(p_vol), 2),
                        "condition": p_cond,
                        "applied": False,
                        "reason": "SKIPPED_STATIC_DEADBAND",
                        "max_disp_px": round(shot_max_px, 3),
                        "deadband_px": round(deadband_px, 3),
                        "tracker_noise_px": round(float(p_shot.tracker_noise_px), 3),
                        "bg_lock_applied": False,
                        "torso_x_scale": round(x_scale, 3),
                        "median_torso_recenter_px": round(median_recenter_px, 2),
                    }
                )
                continue

            active_plans.append(
                {
                    "p_shot": p_shot,
                    "p_tid": p_tid,
                    "p_vol": p_vol,
                    "p_cond": p_cond,
                    "sim": sim,
                    "p_has_ext": p_has_ext,
                    "hard_zero": hard_zero,
                    "w_smooth": w_smooth,
                    "tilt_rad": tilt_rad,
                    "ppm": ppm,
                    "deltas": shot_deltas_by_side,
                    "deltas_unit": shot_deltas_unit,
                    "side_weights": shot_side_weights,
                    "shot_max_px": shot_max_px,
                    "deadband_px": deadband_px,
                    "tps_cache": {},
                    "basis_rebuilds": 0,
                    "det_j_clamped": False,
                    "min_det_j": 1.0,
                    "eff_disp_px": 0.0,
                    "max_hole": 0.0,
                    "profile_tear": False,
                    "use_bg_lock": use_bg_lock,
                    "x_scale": x_scale,
                    "mid_x_shift": mid_x_shift,
                    "median_recenter_px": median_recenter_px,
                    "bg_lock_bgd": None,
                    "bg_lock_fgd": None,
                    "last_fg_state": first_fg_state,
                    "bg_lock_frames": 0,
                    "bg_lock_carried_frames": 0,
                    "warped_frames": 0,
                    "last_active_state": None,
                    "last_render_dbg": None,
                    "reused_hold_frames": 0,
                }
            )

        # Stage B: render active people (composing overlapping multi-person fields into ONE combined det J >= 0.20 remap!)
        if active_plans:
            if render_debug and dbg_u8 is None:
                if use_u8_compact:
                    dbg_u8 = arr.copy()
                else:
                    dbg_u8 = np.empty((b, h, w, 3), dtype=np.uint8)
                    for fi_d in range(b):
                        dbg_u8[fi_d] = np.clip(np.rint(arr[fi_d] * 255.0), 0.0, 255.0).astype(np.uint8)
            if out_buf is None:
                out_buf = arr if can_in_place else np.array(arr, copy=True, order="C")

            # Sequential Stage B preserves exact warm-started GrabCut GMM trajectory & avoids OpenCV thread oversubscription!
            for lt in range(n):
                f = st + lt
                frame_src = arr[f]
                occ_src = eff_occ_full[f] if eff_occ_patches is None else None
                occ_patch_f = eff_occ_patches[f] if eff_occ_patches is not None else None
                frame_u8: np.ndarray | None = frame_src if use_u8_compact else None
                frame_parts: list[tuple[dict[str, Any], float, float, tuple[int, int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, bool]]] = []
                frame_has_ext = False

                for p_i, pl in enumerate(active_plans):
                    p_shot = pl["p_shot"]
                    sim = pl["sim"]
                    ppm = pl["ppm"]
                    tilt_rad = pl["tilt_rad"]
                    xs_p = float(pl["x_scale"])
                    yaw_t = float(p_shot.yaw_rad[lt])
                    sw_map = pl["side_weights"][lt]
                    per_side_d = pl["deltas"][lt]
                    tps_cache = pl["tps_cache"]

                    for sd in ("L", "R"):
                        if sw_map[sd] <= 1e-6:
                            continue
                        cur_b = tps_cache.get(sd)
                        if cur_b is None or abs(yaw_t - cur_b.yaw_rad) > math.radians(3.0) or abs(xs_p - cur_b.x_scale) > 1e-4:
                            rest_s = sim.rest_L if sd == "L" else sim.rest_R
                            tps_cache[sd] = _build_single_side_tps_basis(sd, rest_s, yaw_t, tilt_rad, x_scale=xs_p)
                            pl["basis_rebuilds"] += 1

                    ox, oy = _thorax_origin_from_anchor(
                        float(p_shot.anchor_x_px[lt]),
                        float(p_shot.anchor_y_px[lt]),
                        p_shot.anchor_type,
                        sim.rest_L,
                        sim.rest_R,
                        sw_map,
                        yaw_t,
                        tilt_rad,
                        ppm,
                    )
                    ox += float(pl["mid_x_shift"][lt])
                    if p_i == 0 and not apex_populated[f]:
                        apx, apy = _project_n3_apex_xy(
                            ox, oy, sim.rest_L, sim.rest_R, sw_map, yaw_t, tilt_rad, ppm, x_scale=xs_p
                        )
                        apex_x_series[f] = float(apx)
                        apex_y_series[f] = float(apy)
                        apex_populated[f] = True

                    is_stepped_shot = bool(
                        p_shot.cadence_mode == "stepped_foreground" and len(p_shot.fg_hold_mask) == n
                    )
                    is_hold_f = bool(is_stepped_shot and p_shot.fg_hold_mask[lt])
                    pl["last_render_dbg"] = None

                    # Tagged state machine:
                    #   None -> no active drawing yet
                    #   {"kind": "zero"} -> most recent active drawing produced zero warp / was skipped
                    #   {"kind": "active", "unit_d": ..., "sw_map": ..., "roi_cache": ...} -> active warp applied
                    if is_stepped_shot and not is_hold_f:
                        pl["last_active_state"] = {"kind": "zero"}
                    elif is_hold_f:
                        st_prev = pl["last_active_state"]
                        if st_prev is not None and st_prev["kind"] == "zero":
                            # Hold frame after a zero/skipped active drawing MUST stay zero (never fall through!)
                            continue

                    wf_cur = float(pl["w_smooth"][lt]) * eff_strength
                    wf_cur_f32 = np.float32(wf_cur)
                    st_prev_act = pl["last_active_state"]
                    use_cached_hold = bool(is_hold_f and st_prev_act is not None and st_prev_act["kind"] == "active")
                    if use_cached_hold:
                        assert st_prev_act is not None
                        prev_unit_deltas = st_prev_act["unit_d"]
                        sw_map = st_prev_act["sw_map"]
                        per_side_d = {
                            sd: (du_u * wf_cur_f32, dv_u * wf_cur_f32) for sd, (du_u, dv_u) in prev_unit_deltas.items()
                        }
                        if p_i == 0:
                            apx_h, apy_h = _project_n3_apex_xy(
                                ox, oy, sim.rest_L, sim.rest_R, sw_map, yaw_t, tilt_rad, ppm, x_scale=xs_p
                            )
                            apex_x_series[f] = float(apx_h)
                            apex_y_series[f] = float(apy_h)
                            apex_populated[f] = True

                    peak_frame_px = max(
                        (float(np.max(np.hypot(du, dv))) * ppm * sw_map[sd] for sd, (du, dv) in per_side_d.items()),
                        default=0.0,
                    )
                    if bool(pl["hard_zero"][lt]) or float(pl["w_smooth"][lt]) < 1e-3 or peak_frame_px < 0.05:
                        continue

                    # Ensure TPS bases exist for every side in sw_map (in case yaw drifted during a hold)
                    for sd in ("L", "R"):
                        if sw_map[sd] > 1e-6 and sd not in tps_cache:
                            rest_s = sim.rest_L if sd == "L" else sim.rest_R
                            tps_cache[sd] = _build_single_side_tps_basis(sd, rest_s, yaw_t, tilt_rad, x_scale=xs_p)
                            pl["basis_rebuilds"] += 1

                    built: tuple[int, int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, bool] | None
                    if use_cached_hold:
                        assert st_prev_act is not None
                        rc = st_prev_act["roi_cache"]
                        used_fast_rc = False
                        built = None
                        if rc is not None and abs(wf_cur - float(rc[12])) <= 1e-4:
                            ax0, ay0, ax1, ay1, adx_r, ady_r, acm_r, alm_r, acl_r, _, prev_ox, prev_oy, _ = rc
                            sh_x = int(round(ox - prev_ox))
                            sh_y = int(round(oy - prev_oy))
                            tx0, ty0, tx1, ty1 = ax0 + sh_x, ay0 + sh_y, ax1 + sh_x, ay1 + sh_y
                            cx0_b, cy0_b = max(0, tx0), max(0, ty0)
                            cx1_b, cy1_b = min(w, tx1), min(h, ty1)
                            if cx1_b - cx0_b >= 8 and cy1_b - cy0_b >= 8:
                                cur_occ_hit = _extract_occ_roi(
                                    occ_src, occ_patch_f, cx0_b, cy0_b, cx1_b, cy1_b, occ_is_u8=occ_is_u8
                                )[0]
                                if not cur_occ_hit:
                                    sx0_b, sy0_b = cx0_b - tx0, cy0_b - ty0
                                    sx1_b, sy1_b = sx0_b + (cx1_b - cx0_b), sy0_b + (cy1_b - cy0_b)
                                    # Re-check profile silhouette tear against CURRENT frame pixels!
                                    tear_cur = _check_profile_tear(
                                        frame_src, tps_cache, per_side_d, ox, oy, ppm, yaw_t
                                    )
                                    built = (
                                        cx0_b,
                                        cy0_b,
                                        cx1_b,
                                        cy1_b,
                                        adx_r[sy0_b:sy1_b, sx0_b:sx1_b].copy(),
                                        ady_r[sy0_b:sy1_b, sx0_b:sx1_b].copy(),
                                        acm_r[sy0_b:sy1_b, sx0_b:sx1_b].copy(),
                                        alm_r[sy0_b:sy1_b, sx0_b:sx1_b].copy() if alm_r.size > 0 else alm_r,
                                        acl_r,
                                        tear_cur,
                                    )
                                    used_fast_rc = True
                        if not used_fast_rc:
                            # Rebuild directly at the held drawing's locked (per_side_d, sw_map) with current occ & wf_cur!
                            built = _build_person_field_roi(
                                frame_src,
                                tps_cache,
                                per_side_d,
                                sw_map,
                                ox,
                                oy,
                                ppm,
                                occ_src,
                                has_external_matte=pl["p_has_ext"],
                                yaw_rad=yaw_t,
                                occ_is_u8=occ_is_u8,
                                occ_patch=occ_patch_f,
                                compute_latent_mask=compute_latent_mask,
                            )
                        if built is not None:
                            pl["reused_hold_frames"] += 1
                    elif is_stepped_shot and pl["deltas_unit"] is not None:
                        # ALWAYS solve active drawing at actual current per_side_d (wf_cur) AND actual current occ!
                        built = _build_person_field_roi(
                            frame_src,
                            tps_cache,
                            per_side_d,
                            sw_map,
                            ox,
                            oy,
                            ppm,
                            occ_src,
                            has_external_matte=pl["p_has_ext"],
                            yaw_rad=yaw_t,
                            occ_is_u8=occ_is_u8,
                            occ_patch=occ_patch_f,
                            compute_latent_mask=compute_latent_mask,
                        )
                        if built is not None:
                            bx0_c, by0_c, bx1_c, by1_c, bdx_c, bdy_c, bcm_c, blm_c, bcl_c, btear_c = built
                            act_has_occ = _extract_occ_roi(
                                occ_src, occ_patch_f, bx0_c, by0_c, bx1_c, by1_c, occ_is_u8=occ_is_u8
                            )[0]
                            roi_cache = (
                                None
                                if act_has_occ
                                else (
                                    bx0_c,
                                    by0_c,
                                    bx1_c,
                                    by1_c,
                                    bdx_c.copy(),
                                    bdy_c.copy(),
                                    bcm_c.copy(),
                                    blm_c.copy() if blm_c.size > 0 else blm_c,
                                    bcl_c,
                                    btear_c,
                                    ox,
                                    oy,
                                    wf_cur,
                                )
                            )
                            pl["last_active_state"] = {
                                "kind": "active",
                                "unit_d": pl["deltas_unit"][lt],
                                "sw_map": sw_map,
                                "roi_cache": roi_cache,
                            }
                    else:
                        built = _build_person_field_roi(
                            frame_src,
                            tps_cache,
                            per_side_d,
                            sw_map,
                            ox,
                            oy,
                            ppm,
                            occ_src,
                            has_external_matte=pl["p_has_ext"],
                            yaw_rad=yaw_t,
                            occ_is_u8=occ_is_u8,
                            occ_patch=occ_patch_f,
                            compute_latent_mask=compute_latent_mask,
                        )
                    if built is not None:
                        if bool(pl["use_bg_lock"]):
                            if frame_u8 is None:
                                frame_u8 = np.clip(np.rint(frame_src * 255.0), 0.0, 255.0).astype(np.uint8)
                            fg_est = _estimate_torso_fg_roi(
                                frame_u8,
                                ox,
                                oy,
                                ppm,
                                yaw_t,
                                bgd_m=pl["bg_lock_bgd"],
                                fgd_m=pl["bg_lock_fgd"],
                            )
                            gc_mask_tuple: tuple[int, int, int, int, np.ndarray] | None = None
                            if fg_est is not None:
                                gc_x0, gc_y0, gc_x1, gc_y1, fg_small, _, _, bgd_n, fgd_n = fg_est
                                pl["bg_lock_bgd"] = bgd_n
                                pl["bg_lock_fgd"] = fgd_n
                                pl["last_fg_state"] = (gc_x0, gc_y0, gc_x1, gc_y1, fg_small, ox, oy)
                                pl["bg_lock_frames"] += 1
                                gc_mask_tuple = (gc_x0, gc_y0, gc_x1, gc_y1, fg_small)
                            elif pl["last_fg_state"] is not None:
                                prev_x0, prev_y0, prev_x1, prev_y1, prev_fg, prev_ox, prev_oy = pl["last_fg_state"]
                                dx_sh = int(round(ox - prev_ox))
                                dy_sh = int(round(oy - prev_oy))
                                pl["bg_lock_carried_frames"] += 1
                                gc_mask_tuple = (prev_x0 + dx_sh, prev_y0 + dy_sh, prev_x1 + dx_sh, prev_y1 + dy_sh, prev_fg)
                            else:
                                # Never revert to an unrestricted warp while background lock is enabled!
                                if is_stepped_shot and not is_hold_f:
                                    pl["last_active_state"] = {"kind": "zero"}
                                continue

                            bx0, by0, bx1, by1, bdx, bdy, bcm, blm, bcl, btear = built
                            gx0, gy0, gx1, gy1, g_fg = gc_mask_tuple
                            keep_fg = _compute_bg_lock_keep_roi(
                                g_fg, gx0, gy0, gx1, gy1, bx0, by0, bx1, by1, yaw_t, dx_roi=bdx, dy_roi=bdy
                            )
                            bdx *= keep_fg
                            bdy *= keep_fg
                            bcm *= keep_fg
                            built = (bx0, by0, bx1, by1, bdx, bdy, bcm, blm, bcl, btear)
                        pl["last_render_dbg"] = (per_side_d, sw_map)
                        pl["warped_frames"] += 1
                        frame_parts.append((pl, ox, oy, built))
                        if pl["p_has_ext"]:
                            frame_has_ext = True

                if not frame_parts:
                    continue

                if len(frame_parts) == 1:
                    _, _, _, (x0, y0, x1, y1, dx_u, dy_u, cm_u, lm_u, cl_u, tear_u) = frame_parts[0]
                else:
                    # Unified union ROI composition guarantees true combined 4-corner pixel det J >= 0.20 even when people overlap!
                    x0 = min(bp[0] for _, _, _, bp in frame_parts)
                    y0 = min(bp[1] for _, _, _, bp in frame_parts)
                    x1 = max(bp[2] for _, _, _, bp in frame_parts)
                    y1 = max(bp[3] for _, _, _, bp in frame_parts)
                    dx_u = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
                    dy_u = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
                    cm_u = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
                    lm_u = np.zeros((y1 - y0, x1 - x0), dtype=np.float32) if compute_latent_mask else np.zeros((0, 0), dtype=np.float32)
                    cl_u = False
                    tear_u = False
                    for _, _, _, (px0, py0, px1, py1, pdx, pdy, pcm, plm, pcl, ptear) in frame_parts:
                        ry0, ry1 = py0 - y0, py1 - y0
                        rx0, rx1 = px0 - x0, px1 - x0
                        dx_u[ry0:ry1, rx0:rx1] += pdx
                        dy_u[ry0:ry1, rx0:rx1] += pdy
                        cm_u[ry0:ry1, rx0:rx1] = np.maximum(cm_u[ry0:ry1, rx0:rx1], pcm)
                        if compute_latent_mask:
                            lm_u[ry0:ry1, rx0:rx1] = np.maximum(lm_u[ry0:ry1, rx0:rx1], plm)
                        cl_u = cl_u or pcl
                        tear_u = tear_u or ptear

                sdy_box: list[float] = []
                _, _, clamped_f, hfrac_f, tear_f, min_j_f, eff_d_f, fld = _finalize_and_remap_roi(
                    frame_src,
                    out_buf[f],
                    x0,
                    y0,
                    x1,
                    y1,
                    dx_u,
                    dy_u,
                    cm_u,
                    lm_u,
                    occ_src,
                    has_external_matte=frame_has_ext,
                    det_j_clamped=cl_u,
                    profile_tear=tear_u,
                    capture_field=capture_pixel_fields,
                    compute_latent_mask=compute_latent_mask,
                    signed_dy_out=sdy_box,
                    occ_is_u8=occ_is_u8,
                    occ_patch=occ_patch_f,
                    in_place_src=can_in_place,
                    comp_mask_dst=(comp_masks[f] if return_bust_mask else None),
                    latent_mask_dst=(latent_masks[f] if compute_latent_mask else None),
                    return_full_masks=False,
                )
                if sdy_box:
                    signed_dy_series[f] = float(sdy_box[0])
                if captured_fields is not None and fld is not None:
                    captured_fields.append(fld)

                if eff_d_f > eff_disp_global_px:
                    eff_disp_global_px = eff_d_f
                if clamped_f:
                    any_det_j_clamped = True
                if min_j_f < min_det_j_global:
                    min_det_j_global = min_j_f
                if hfrac_f > max_hole_frac:
                    max_hole_frac = hfrac_f
                if tear_f:
                    any_profile_tear = True

                for pl, _, _, _ in frame_parts:
                    if eff_d_f > pl["eff_disp_px"]:
                        pl["eff_disp_px"] = eff_d_f
                    if clamped_f:
                        pl["det_j_clamped"] = True
                    if min_j_f < pl["min_det_j"]:
                        pl["min_det_j"] = min_j_f
                    if hfrac_f > pl["max_hole"]:
                        pl["max_hole"] = hfrac_f
                    if tear_f:
                        pl["profile_tear"] = True

                if render_debug and dbg_u8 is not None:
                    vis = out_buf[f].copy() if use_u8_compact else np.clip(np.round(out_buf[f] * 255.0), 0, 255).astype(np.uint8)
                    for pl, ox, oy, _ in frame_parts:
                        p_shot = pl["p_shot"]
                        sim = pl["sim"]
                        ppm = pl["ppm"]
                        dbg_pair = pl.get("last_render_dbg")
                        if dbg_pair is not None:
                            per_side_d, sw_map = dbg_pair
                        else:
                            sw_map = pl["side_weights"][lt]
                            per_side_d = pl["deltas"][lt]
                        tps_cache = pl["tps_cache"]
                        for sd, (du_s, dv_s) in per_side_d.items():
                            tps_s = tps_cache[sd]
                            col = (255, 225, 60) if sd == "L" else (90, 235, 255)
                            for j in range(len(tps_s.ctrl_rest_mm)):
                                px = int(round(ox + (float(tps_s.ctrl_rest_mm[j, 0]) + float(du_s[j]) * sw_map[sd]) * ppm))
                                py = int(round(oy + (float(tps_s.ctrl_rest_mm[j, 1]) + float(dv_s[j]) * sw_map[sd]) * ppm))
                                if 0 <= px < w and 0 <= py < h:
                                    cv2.circle(vis, (px, py), 3, col, -1, cv2.LINE_AA)
                        if multi_in_shot:
                            ax_i, ay_i = int(round(p_shot.anchor_x_px[lt])), int(round(p_shot.anchor_y_px[lt]))
                            cv2.putText(
                                vis,
                                f"#{pl['p_tid']}:{sim.volume_ml:g}mL",
                                (max(4, ax_i - 28), max(40, ay_i - 18)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.50,
                                (70, 240, 255),
                                2,
                                cv2.LINE_AA,
                            )
                    pl_first = frame_parts[0][0]
                    cv2.putText(
                        vis,
                        f"NatuPy S{s_idx} f={f:03d} {pl_first['sim'].volume_ml:g}mL {pl_first['sim'].condition} ({pl_first['p_shot'].view_angle}) detJ>={min_j_f:.2f}",
                        (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    dbg_u8[f] = vis

            for pl in active_plans:
                p_shot = pl["p_shot"]
                if int(pl["warped_frames"]) <= 0:
                    shot_persons_tel.append(
                        {
                            "track_id": pl["p_tid"],
                            "volume_ml": round(float(pl["p_vol"]), 2),
                            "condition": pl["p_cond"],
                            "applied": False,
                            "reason": "SKIPPED_STATIC_DEADBAND",
                            "max_disp_px": 0.0,
                            "deadband_px": round(pl["deadband_px"], 2),
                            "tracker_noise_px": round(float(p_shot.tracker_noise_px), 3),
                            "bg_lock_applied": False,
                            "torso_x_scale": round(float(pl["x_scale"]), 3),
                            "median_torso_recenter_px": round(float(pl["median_recenter_px"]), 2),
                            "manual_tracking_lost_frames": int(p_shot.manual_tracking_lost_frames),
                            "cadence_mode": p_shot.cadence_mode,
                            "fg_hold_frames": int(np.sum(p_shot.fg_hold_mask)),
                            "reused_hold_frames": int(pl["reused_hold_frames"]),
                        }
                    )
                    continue
                shot_any_applied = True
                any_shot_applied = True
                if pl["shot_max_px"] > max_disp_global_px:
                    max_disp_global_px = pl["shot_max_px"]
                shot_persons_tel.append(
                    {
                        "track_id": pl["p_tid"],
                        "volume_ml": round(float(pl["p_vol"]), 2),
                        "condition": pl["p_cond"],
                        "applied": True,
                        "view_angle": p_shot.view_angle,
                        "active_sides_f0": list(_active_sides_for_weights(pl["side_weights"][0])),
                        "px_per_mm": round(pl["ppm"], 3),
                        "max_disp_px": round(pl["shot_max_px"], 2),
                        "effective_disp_px": round(pl["eff_disp_px"], 2),
                        "deadband_px": round(pl["deadband_px"], 2),
                        "tps_basis_rebuilds": pl["basis_rebuilds"],
                        "det_j_clamped": pl["det_j_clamped"],
                        "min_det_j": round(pl["min_det_j"], 3),
                        "max_hole_frac": round(pl["max_hole"], 4),
                        "profile_tear": pl["profile_tear"],
                        "camera_comp_method": p_shot.camera_comp_method,
                        "bg_lock_applied": bool(pl["use_bg_lock"] and (pl["bg_lock_frames"] + pl["bg_lock_carried_frames"]) > 0),
                        "bg_lock_frames": int(pl["bg_lock_frames"]),
                        "bg_lock_carried_frames": int(pl["bg_lock_carried_frames"]),
                        "bg_lock_coverage": round(
                            float(pl["bg_lock_frames"] + pl["bg_lock_carried_frames"]) / float(max(pl["warped_frames"], 1)),
                            4,
                        )
                        if bool(pl["use_bg_lock"])
                        else 0.0,
                        "torso_x_scale": round(float(pl["x_scale"]), 3),
                        "median_torso_recenter_px": round(float(pl["median_recenter_px"]), 2),
                        "manual_tracking_lost_frames": int(p_shot.manual_tracking_lost_frames),
                        "cadence_mode": p_shot.cadence_mode,
                        "fg_hold_frames": int(np.sum(p_shot.fg_hold_mask)),
                        "reused_hold_frames": int(pl["reused_hold_frames"]),
                    }
                )
            shot_persons_tel.sort(key=lambda d: int(d.get("track_id", 0)))

        if not shot_any_applied:
            p0 = shot_persons_tel[0] if shot_persons_tel else {}
            shot_telemetry.append(
                {
                    "shot": s_idx,
                    "start": st,
                    "end": en,
                    "applied": False,
                    "reason": "SKIPPED_STATIC_DEADBAND",
                    "max_disp_px": p0.get("max_disp_px", 0.0),
                    "deadband_px": p0.get("deadband_px", 0.0),
                    "tracker_noise_px": p0.get("tracker_noise_px", 0.0),
                    "bg_lock_applied": False,
                    "bg_lock_frames": 0,
                    "bg_lock_carried_frames": 0,
                    "bg_lock_coverage": 0.0,
                    "torso_x_scale": p0.get("torso_x_scale", 1.0),
                    "median_torso_recenter_px": p0.get("median_torso_recenter_px", 0.0),
                    "persons": shot_persons_tel,
                }
            )
        else:
            p_app = next((p for p in shot_persons_tel if p.get("applied")), shot_persons_tel[0])
            shot_telemetry.append(
                {
                    "shot": s_idx,
                    "start": st,
                    "end": en,
                    "applied": True,
                    "view_angle": p_app["view_angle"],
                    "active_sides_f0": p_app["active_sides_f0"],
                    "px_per_mm": p_app["px_per_mm"],
                    "max_disp_px": round(max(float(p.get("max_disp_px", 0.0)) for p in shot_persons_tel), 2),
                    "effective_disp_px": round(max(float(p.get("effective_disp_px", 0.0)) for p in shot_persons_tel), 2),
                    "deadband_px": p_app["deadband_px"],
                    "tps_basis_rebuilds": sum(int(p.get("tps_basis_rebuilds", 0)) for p in shot_persons_tel),
                    "det_j_clamped": any(bool(p.get("det_j_clamped", False)) for p in shot_persons_tel),
                    "min_det_j": round(min(float(p.get("min_det_j", 1.0)) for p in shot_persons_tel), 3),
                    "max_hole_frac": round(max(float(p.get("max_hole_frac", 0.0)) for p in shot_persons_tel), 4),
                    "profile_tear": any(bool(p.get("profile_tear", False)) for p in shot_persons_tel),
                    "camera_comp_method": p_app["camera_comp_method"],
                    "bg_lock_applied": any(bool(p.get("bg_lock_applied", False)) for p in shot_persons_tel),
                    "bg_lock_frames": sum(int(p.get("bg_lock_frames", 0)) for p in shot_persons_tel),
                    "bg_lock_carried_frames": sum(int(p.get("bg_lock_carried_frames", 0)) for p in shot_persons_tel),
                    "bg_lock_coverage": round(
                        min((float(p.get("bg_lock_coverage", 0.0)) for p in shot_persons_tel if p.get("applied")), default=0.0),
                        4,
                    ),
                    "torso_x_scale": round(min(float(p.get("torso_x_scale", 1.0)) for p in shot_persons_tel), 3),
                    "median_torso_recenter_px": p_app.get("median_torso_recenter_px", 0.0),
                    "manual_tracking_lost_frames": sum(int(p.get("manual_tracking_lost_frames", 0)) for p in shot_persons_tel),
                    "cadence_mode": p_app.get("cadence_mode", "continuous"),
                    "fg_hold_frames": int(p_app.get("fg_hold_frames", 0)),
                    "reused_hold_frames": sum(int(p.get("reused_hold_frames", 0)) for p in shot_persons_tel),
                    "persons_applied": sum(1 for p in shot_persons_tel if p.get("applied")),
                    "persons": shot_persons_tel,
                }
            )

    if not any_shot_applied or out_buf is None:
        return _pass(
            "SKIPPED_STATIC_DEADBAND: motion below visibility/tracker noise floor; returning bit-identical input.",
            {"shots": shot_telemetry, "track": track.to_summary_dict()},
        )

    shot_bounds = [(s.start, s.end) for s in track.shots]
    if compute_latent_mask:
        latent_masks = group_latent_mask_temporal(latent_masks, video_vae_stride, shot_bounds=shot_bounds)

    needs_stage2 = bool(any_det_j_clamped or (max_hole_frac > 0.04) or any_profile_tear)

    first_applied = next((st_d for st_d in shot_telemetry if st_d.get("applied")), shot_telemetry[0])
    first_elig_shot = next(s for s in track.shots if s.eligible)

    if render_debug and dbg_u8 is not None:
        if use_u8_compact:
            dbg_out = dbg_u8
        else:
            dbg_out = np.empty((b, h, w, 3), dtype=np.float32)
            for fi_d in range(b):
                dbg_out[fi_d] = dbg_u8[fi_d].astype(np.float32) * (1.0 / 255.0)
            del dbg_u8
    else:
        dbg_out = out_buf[:1]

    telemetry = {
        "applied": True,
        "mode": "video_self_refine",
        "warp_mode": warp_mode,
        "video_vae_stride": video_vae_stride,
        "detection_method": first_elig_shot.detection_method,
        "view_angle": first_elig_shot.view_angle,
        "px_per_mm": round(float(first_elig_shot.px_per_mm), 3),
        "effective_condition": primary_sim.condition if primary_sim is not None else eff_condition,
        "effective_strength": round(eff_strength, 3),
        "max_disp_px": round(max_disp_global_px, 2),
        "effective_disp_px": round(eff_disp_global_px, 2),
        "min_det_j": round(min_det_j_global, 3),
        "det_j_clamped": any_det_j_clamped,
        "max_hole_frac": round(max_hole_frac, 4),
        "profile_tear": any_profile_tear,
        "bg_lock_applied": any(bool(st_d.get("bg_lock_applied", False)) for st_d in shot_telemetry if st_d.get("applied")),
        "bg_lock_frames": sum(int(st_d.get("bg_lock_frames", 0)) for st_d in shot_telemetry if st_d.get("applied")),
        "bg_lock_carried_frames": sum(int(st_d.get("bg_lock_carried_frames", 0)) for st_d in shot_telemetry if st_d.get("applied")),
        "bg_lock_coverage": round(
            min((float(st_d.get("bg_lock_coverage", 0.0)) for st_d in shot_telemetry if st_d.get("applied")), default=0.0),
            4,
        ),
        "torso_x_scale": first_applied.get("torso_x_scale", 1.0),
        "median_torso_recenter_px": first_applied.get("median_torso_recenter_px", 0.0),
        "manual_tracking_lost_frames": sum(int(st_d.get("manual_tracking_lost_frames", 0)) for st_d in shot_telemetry if st_d.get("applied")),
        "cadence_mode": first_applied.get("cadence_mode", first_elig_shot.cadence_mode),
        "fg_hold_frames": sum(int(st_d.get("fg_hold_frames", 0)) for st_d in shot_telemetry if st_d.get("applied")),
        "needs_stage2": needs_stage2,
        "signed_dy_series_px": [round(float(v), 3) for v in signed_dy_series],
        "apex_x_series_px": [round(float(v), 2) for v in apex_x_series] if apex_populated.any() else [],
        "apex_y_series_px": [round(float(v), 2) for v in apex_y_series] if apex_populated.any() else [],
        "shots": shot_telemetry,
        "advisor": advice.to_dict() if advice is not None else None,
        "physics": primary_sim.metrics if primary_sim is not None else {},
    }

    return WarpResult(
        images_rgb=out_buf,
        bust_mask=comp_masks,
        debug_rgb=dbg_out,
        applied=True,
        reason=(
            f"APPLIED (video_self_refine, {warp_mode}, {first_elig_shot.detection_method}, "
            f"view={first_applied.get('view_angle', first_elig_shot.view_angle)}, "
            f"{volume_ml:g}mL {telemetry['effective_condition']}, needs_stage2={needs_stage2})"
        ),
        telemetry=telemetry,
        sim=primary_sim,
        latent_mask=latent_masks,
        needs_stage2=needs_stage2,
        pixel_warp_fields=captured_fields,
    )


def warp_still_image_canvas(
    ref_image_rgb_f32: np.ndarray,
    sim: MotionSimulationResult,
    *,
    confirm_adult_character: bool = False,
    confirm_generated_or_cg: bool = False,
    enable_gate: bool = True,
    prompt: str = "",
    track: TrackAnalysisResult | None = None,
    advice: AdvisorResult | None = None,
    occlusion_mask: np.ndarray | None = None,
    target_track: int = -1,
    warp_strength: float = 1.0,
    thorax_scale: float = 0.72,
    video_vae_stride: str = "pixel_1x",
    roi_mode: str = "auto",
    view_angle: str = "auto",
    pose_keypoints: Any = None,
    pose_keypoints_json: str = "",
    manual_chest_x: float = 0.56,
    manual_chest_y: float = 0.74,
    manual_px_per_mm: float = 0.0,
    chest_tilt_deg: float = -12.0,
    render_debug: bool = False,
) -> WarpResult:
    """Build an N-frame physics-warped canvas video from a single still reference image + NATUPY_MOTION.

    Honors advisor caps, supplied track + target_track validation, occlusion_mask, and frame-0 hard-zero exclusions.
    """
    arr = np.asarray(ref_image_rgb_f32, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[None, ...]
    ref_batch = arr[:1]
    _, h, w, _ = ref_batch.shape

    minor_hit = check_minor_guard(prompt or "")
    if minor_hit is not None:
        return _passthrough_result(ref_batch, f"BLOCKED_MINOR_OR_AMBIGUOUS_AGE ({minor_hit})")
    if not enable_gate:
        return _passthrough_result(ref_batch, "SKIPPED_DISABLED_BY_UPSTREAM_GATE")
    if confirm_adult_character is not True:
        return _passthrough_result(ref_batch, "SKIPPED_ADULT_NOT_CONFIRMED")
    if confirm_generated_or_cg is not True:
        return _passthrough_result(ref_batch, "SKIPPED_GENERATED_OR_CG_NOT_CONFIRMED")

    adv_allow, adv_veto, eff_condition, eff_strength, adv_cautious_occ = apply_monotonic_advice(
        sim.condition, float(warp_strength), advice
    )
    if not adv_allow:
        return _passthrough_result(ref_batch, f"SKIPPED_BY_ADVISOR: {adv_veto}")

    sim = _enforce_advisor_on_sim(sim, eff_condition)

    supplied_track = track is not None and track.height == h and track.width == w and track.frames >= 1
    if supplied_track:
        assert track is not None
        tr, _, tt_err = _validate_or_retrack_target(
            track,
            target_track,
            arr=ref_batch,
            fps=sim.fps,
            pose_keypoints=pose_keypoints,
            pose_keypoints_json=pose_keypoints_json,
            occlusion_mask=occlusion_mask,
            roi_mode=roi_mode,
            view_angle=view_angle,
            camera_stabilize=False,
            manual_chest_x=manual_chest_x,
            manual_chest_y=manual_chest_y,
            manual_px_per_mm=manual_px_per_mm,
            chest_tilt_deg=chest_tilt_deg,
        )
        if tt_err is not None or tr is None:
            return _passthrough_result(ref_batch, tt_err or "SKIPPED_INVALID_TARGET_TRACK")
    else:
        tr = analyze_video_track(
            ref_batch,
            fps=sim.fps,
            pose_keypoints=pose_keypoints,
            pose_keypoints_json=pose_keypoints_json,
            occlusion_mask=occlusion_mask,
            target_track=target_track,
            roi_mode=roi_mode,
            view_angle=view_angle,
            camera_stabilize=False,
            manual_chest_x=manual_chest_x,
            manual_chest_y=manual_chest_y,
            manual_px_per_mm=manual_px_per_mm,
            chest_tilt_deg=chest_tilt_deg,
            render_debug=False,
        )
    if not tr.has_eligible_subject:
        return _passthrough_result(ref_batch, tr.reason, {"track": tr.to_summary_dict()})

    # Strictly require the shot containing frame 0 to be eligible (do not borrow a later shot!)
    shot0 = next((s for s in tr.shots if s.start <= 0 < s.end), None)
    if shot0 is None or not shot0.eligible:
        reason = (shot0.reason if shot0 is not None else "SKIPPED_FRAME0_SHOT_INELIGIBLE") or "SKIPPED_FRAME0_SHOT_INELIGIBLE"
        return _passthrough_result(ref_batch, reason, {"track": tr.to_summary_dict()})
    if (shot0.person_count > 1 or len(shot0.sub_tracks) > 1) and shot0.selected_track < 0:
        return _passthrough_result(
            ref_batch,
            "SKIPPED_MULTI_PERSON_NO_TARGET: frame-0 shot contains multiple people; set target_track >= 0.",
            {"track": tr.to_summary_dict()},
        )
    shot = shot0
    if tr.occ_patches is not None and tr.occlusion_mask.size == 0:
        occ0 = np.zeros((h, w), dtype=np.float32)
        p0 = tr.occ_patches[0] if len(tr.occ_patches) > 0 else None
        if p0 is not None:
            px0, py0, px1, py1, pa = p0
            occ0[py0:py1, px0:px1] = pa.astype(np.float32) * np.float32(1.0 / 255.0) if pa.dtype == np.uint8 else pa
    else:
        occ0 = (
            tr.occlusion_mask[0].astype(np.float32) * (1.0 / 255.0)
            if tr.occlusion_mask.dtype == np.uint8
            else tr.occlusion_mask[0]
        )
    if occlusion_mask is not None:
        ext_m = normalize_external_occlusion_mask(occlusion_mask, 1, h, w)
        occ_ref = np.maximum(occ0, ext_m[0]) if ext_m is not None else occ0
        has_ext_occ = True
    else:
        occ_ref = occ0
        has_ext_occ = tr.has_external_matte

    # Enforce frame-0 hard-zero exclusions (w_yaw, w_pose, w_visible, w_occ) in still-image mode!
    ppm = float(shot.px_per_mm)
    yaw0 = float(shot.yaw_rad[0])
    cov0 = compute_chest_occ_coverage_fast(
        occ_ref, float(shot.anchor_x_px[0]), float(shot.anchor_y_px[0]), shot.anchor_type, yaw0, ppm
    )
    w_occ0 = float(
        _compute_occlusion_weights_with_hysteresis(
            np.array([cov0], dtype=np.float32),
            np.array([False], dtype=bool),
            has_external_matte=has_ext_occ,
            cautious_occlusion=adv_cautious_occ,
        )[0]
    )
    w_still = float(shot.w_track[0]) * float(shot.w_yaw[0]) * float(shot.w_pose[0]) * float(shot.w_visible[0]) * w_occ0
    if w_still <= 1e-6:
        return _passthrough_result(
            ref_batch,
            (
                f"SKIPPED_STILL_EXCLUSION_GATE: frame-0 weight is zero "
                f"(w_yaw={shot.w_yaw[0]:.2f}, w_pose={shot.w_pose[0]:.2f}, w_vis={shot.w_visible[0]:.2f}, w_occ={w_occ0:.2f})."
            ),
            {"w_yaw": float(shot.w_yaw[0]), "w_pose": float(shot.w_pose[0]), "w_visible": float(shot.w_visible[0]), "w_occ": w_occ0},
        )

    ref_u8 = np.clip(np.round(ref_batch[0] * 255.0), 0, 255).astype(np.uint8)

    rect_x0 = max(4, int(shot.thorax_roi_f0[0] - 0.15 * w))
    rect_x1 = min(w - 4, int(shot.thorax_roi_f0[2] + 0.22 * w))
    rect_y0 = max(4, int(shot.thorax_roi_f0[1] - 0.08 * h))
    rect = (rect_x0, rect_y0, max(32, rect_x1 - rect_x0), max(32, h - rect_y0 - 2))
    gc_mask = np.zeros((h, w), dtype=np.uint8)
    bgd_m = np.zeros((1, 65), dtype=np.float64)
    fgd_m = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.grabCut(cv2.cvtColor(ref_u8, cv2.COLOR_RGB2BGR), gc_mask, rect, bgd_m, fgd_m, 5, cv2.GC_INIT_WITH_RECT)
        fg_bin = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
    except cv2.error:
        fg_bin = np.ones((h, w), dtype=np.float32)

    fg_alpha = cv2.GaussianBlur(fg_bin, (5, 5), 1.2)
    inpaint_m = cv2.dilate((fg_bin > 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    bg_plate_f32 = cv2.inpaint(ref_u8, inpaint_m * 255, 14, cv2.INPAINT_TELEA).astype(np.float32) / 255.0

    tilt_rad = math.radians(shot.chest_tilt_deg)
    sw_map = _side_visibility_weights_for_yaw(yaw0)
    side_bases: dict[str, _SingleSideTPSBasis] = {}
    for sd in ("L", "R"):
        if sw_map[sd] > 1e-6:
            rest_s = sim.rest_L if sd == "L" else sim.rest_R
            side_bases[sd] = _build_single_side_tps_basis(sd, rest_s, yaw0, tilt_rad)

    ox, oy = _thorax_origin_from_anchor(
        float(shot.anchor_x_px[0]),
        float(shot.anchor_y_px[0]),
        shot.anchor_type,
        sim.rest_L,
        sim.rest_R,
        sw_map,
        yaw0,
        tilt_rad,
        ppm,
    )

    apx0, apy0 = _project_n3_apex_xy(ox, oy, sim.rest_L, sim.rest_R, sw_map, yaw0, tilt_rad, ppm)

    th_max = float(np.max(sim.thorax_y_mm))
    ty_px = (th_max - sim.thorax_y_mm) * ppm * float(thorax_scale)
    tx_px = (sim.thorax_x_mm - float(np.mean(sim.thorax_x_mm))) * ppm * float(thorax_scale)
    apex_x_still = [round(float(apx0 + tx_px[f]), 2) for f in range(sim.frames)]
    apex_y_still = [round(float(apy0 + ty_px[f]), 2) for f in range(sim.frames)]

    n = sim.frames
    out_f32 = np.empty((n, h, w, 3), dtype=np.float32)
    comp_masks = np.zeros((n, h, w), dtype=np.float32)
    latent_masks = np.zeros((n, h, w), dtype=np.float32)
    dbg_u8 = np.empty((n, h, w, 3), dtype=np.uint8) if render_debug else np.empty((1, h, w, 3), dtype=np.uint8)

    any_clamped = False
    min_det_j_all = 1.0
    total_scale = eff_strength * w_still
    signed_dy_still: list[float] = []

    for f in range(n):
        per_side_d: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for sd in side_bases:
            disp_d = sim.displacements_L[f] if sd == "L" else sim.displacements_R[f]
            du_l: list[float] = []
            dv_l: list[float] = []
            for k in MOVING_CONTROL_POINTS:
                du_mm, dv_mm = _project_3d_to_canonical_mm(disp_d[k], yaw0, tilt_rad)
                du_l.append(du_mm * total_scale)
                dv_l.append(dv_mm * total_scale)
            per_side_d[sd] = (np.asarray(du_l, dtype=np.float32), np.asarray(dv_l, dtype=np.float32))

        warped_subj = ref_batch[0].copy()
        sdy_f: list[float] = []
        cm_f, lm_f, clamped_f, _, _, min_j_f, _, _ = _warp_single_frame_float32(
            ref_batch[0],
            warped_subj,
            side_bases,
            per_side_d,
            sw_map,
            ox,
            oy,
            ppm,
            occ_ref,
            has_external_matte=has_ext_occ,
            yaw_rad=yaw0,
            signed_dy_out=sdy_f,
        )
        signed_dy_still.append(round(float(sdy_f[0]), 3) if sdy_f else 0.0)
        if clamped_f:
            any_clamped = True
        min_det_j_all = min(min_det_j_all, min_j_f)

        M = np.array([[1.0, 0.0, float(tx_px[f])], [0.0, 1.0, float(ty_px[f])]], dtype=np.float32)
        hopped_subj = cv2.warpAffine(warped_subj, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        hopped_alpha = cv2.warpAffine(fg_alpha, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)[..., None]
        hopped_cm = cv2.warpAffine(cm_f, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        hopped_lm = cv2.warpAffine(lm_f, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        comp = np.clip(hopped_subj * hopped_alpha + bg_plate_f32 * (1.0 - hopped_alpha), 0.0, 1.0)
        out_f32[f] = comp
        comp_masks[f] = hopped_cm
        latent_masks[f] = hopped_lm

        if render_debug:
            vis = np.clip(np.round(comp * 255.0), 0, 255).astype(np.uint8)
            for sd, (du_s, dv_s) in per_side_d.items():
                tps_s = side_bases[sd]
                for j in range(len(tps_s.ctrl_rest_mm)):
                    px = int(round(ox + (float(tps_s.ctrl_rest_mm[j, 0]) + float(du_s[j]) * sw_map[sd]) * ppm + float(tx_px[f])))
                    py = int(round(oy + (float(tps_s.ctrl_rest_mm[j, 1]) + float(dv_s[j]) * sw_map[sd]) * ppm + float(ty_px[f])))
                    if 0 <= px < w and 0 <= py < h:
                        cv2.circle(vis, (px, py), 3, (255, 225, 60), -1, cv2.LINE_AA)
            dbg_u8[f] = vis

    latent_masks = group_latent_mask_temporal(latent_masks, video_vae_stride, shot_bounds=[(0, n)])
    dbg_f32 = (dbg_u8.astype(np.float32) / 255.0) if render_debug else out_f32[:1]

    telemetry = {
        "applied": True,
        "mode": "still_image_canvas",
        "detection_method": shot.detection_method,
        "view_angle": shot.view_angle,
        "active_sides": list(_active_sides_for_weights(sw_map)),
        "px_per_mm": round(ppm, 3),
        "thorax_scale": float(thorax_scale),
        "effective_condition": sim.condition,
        "warp_strength": eff_strength,
        "still_weight": round(w_still, 3),
        "min_det_j": round(min_det_j_all, 3),
        "det_j_clamped": any_clamped,
        "needs_stage2": True,
        "video_vae_stride": video_vae_stride,
        "signed_dy_series_px": signed_dy_still,
        "apex_x_series_px": apex_x_still,
        "apex_y_series_px": apex_y_still,
        "apex_y_static_px": round(float(apy0), 2),
        "note": "Single-image 2D warp moves foreground cutout as a rigid torso plus localized bust TPS deformation.",
        "physics": sim.metrics,
    }
    return WarpResult(
        images_rgb=out_f32,
        bust_mask=comp_masks,
        debug_rgb=dbg_f32,
        applied=True,
        reason=f"APPLIED (still_image_canvas, {n}f, {shot.detection_method}, view={shot.view_angle}, {sim.volume_ml:g}mL {sim.condition})",
        telemetry=telemetry,
        sim=sim,
        latent_mask=latent_masks,
        needs_stage2=True,
    )
