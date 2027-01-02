"""Video self-refine warp pipeline (Layer 4) with unified 3D-projected diffeomorphic SVF, 2-tier clean plate, and per-shot advisor."""

from __future__ import annotations

from functools import lru_cache
import inspect
import json
import math
from dataclasses import dataclass, field, replace
from typing import Any, Iterator

import cv2
import numpy as np

from .._http import safe_json_loads
from ..advisor import (
    CONDITION_MOBILITY_RANK,
    AdvisorResult,
    _observed_frames_for_track,
    _resolve_track_bounds,
    apply_monotonic_advice,
    apply_monotonic_advice_for_shot,
)
from ..perception.protocol import AlphaROI, _safe_cast_to_f32, normalize_external_person_mask
from ..physics import (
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
from ..prompt_gate import check_minor_guard
from ..temporal.fail_closed import evaluate_matte_health
from ..temporal.kinematics import apply_view_override_yaw, yaw_to_view_label
from ..temporal.occlusion import compute_occ_metrics_for_shot, normalize_external_occlusion_mask
try:
    from ..temporal.pipeline import BG_LOCK_MODES as _TEMPORAL_BG_LOCK_MODES
except Exception:
    _TEMPORAL_BG_LOCK_MODES = ()
from ..temporal.pipeline import (
    ShotTrack,
    TrackAnalysisResult,
    _OccMaskStream,
    _PersonMaskStream,
    _trim_process_heap,
    analyze_video_track,
    analyze_video_track_streaming,
)
from .bg_lock import alpha_roi_to_full_mask, compute_bg_lock_from_alpha_roi
from .clean_plate import ShotCleanPlate, _is_valid_matte_entry, build_shot_clean_plate
from .jacobian import compute_pixel_det_j_min
from .render import (
    _compute_occlusion_weights_with_hysteresis,
    _extract_occ_roi,
    _finalize_and_remap_roi,
    _sample_alpha_roi_crop,
    _sample_svf_field_to_roi,
    _smooth_shot_weights_preserving_hard_zeros,
    group_latent_mask_temporal,
)
from .surface3d import Surface3DGeometryCache, build_3d_svf_field, rotation_matrix_3d
from .tps import (
    _active_sides_for_weights,
    _project_3d_to_canonical_mm,
    _side_visibility_weights_for_yaw,
    _thorax_origin_from_anchor,
    compute_frontal_x_scale,
    evaluate_rendered_n3_lobes,
    get_canonical_rest,
    project_primary_n3_lobe_xy,
    select_primary_n3_side,
)

BG_LOCK_MODES: tuple[str, ...] = tuple(
    dict.fromkeys((*_TEMPORAL_BG_LOCK_MODES, "auto", "external_only", "strict_interior", "off"))
)


def _to_u8_frame(fr: np.ndarray) -> np.ndarray:
    if fr.dtype == np.uint8:
        return fr
    f32 = np.nan_to_num(_safe_cast_to_f32(fr), nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(
        np.rint(np.clip(f32, np.float32(0.0), np.float32(1.0)) * np.float32(255.0)),
        0.0,
        255.0,
    ).astype(np.uint8)


def _cached_occ_for_retrack(occ: np.ndarray, *, streaming: bool) -> np.ndarray:
    if occ.ndim == 3 and occ.strides[0] == 0:
        if occ.dtype == np.uint8:
            return occ[0].astype(np.float32) * np.float32(1.0 / 255.0)
        return occ[0]
    if occ.dtype == np.uint8:
        occ_max = int(occ.max()) if occ.size > 0 else 0
        if streaming and (occ_max == 0 or occ_max > 1):
            return occ
        return occ.astype(np.float32) * np.float32(1.0 / 255.0)
    return occ


def _tilt_rad_for_yaw(chest_tilt_deg: float, yaw_rad: float = 0.0) -> float:
    """Convert chest_tilt_deg directly to radians uniformly across all yaws (tilt enters R(yaw, tilt))."""
    _ = yaw_rad
    return math.radians(float(chest_tilt_deg))


@lru_cache(maxsize=64)
def _fn_accepts_kwarg_cached(fn: Any, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if name in params:
        return params[name].kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _fn_accepts_kwarg(fn: Any, name: str) -> bool:
    """Return whether callable `fn` accepts keyword argument `name` via cached inspect.signature."""
    try:
        return _fn_accepts_kwarg_cached(fn, name)
    except TypeError:
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False
        if name in params:
            return params[name].kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


class _TrackingSVFCache(Surface3DGeometryCache):
    """Surface3DGeometryCache subclass that tracks exact unique projected-geometry rebuild count."""

    def __init__(self, max_entries: int = 16, tol: float = 1e-4) -> None:
        super().__init__(max_entries=max_entries, tol=tol)
        self.rebuilds: int = 0

    def get_or_build(
        self,
        yaw_rad: float,
        tilt_rad: float,
        x_scale: float,
        grid_n: int,
        volume_ml: float | None = None,
    ):
        prev_entries = list(self._entries)
        prev_ids = {id(e) for e in prev_entries}
        if _fn_accepts_kwarg(Surface3DGeometryCache.get_or_build, "volume_ml"):
            geom = super().get_or_build(yaw_rad, tilt_rad, x_scale, grid_n, volume_ml=volume_ml)
        else:
            geom = super().get_or_build(yaw_rad, tilt_rad, x_scale, grid_n)
        if id(geom) not in prev_ids:
            self.rebuilds += 1
        return geom


def _call_build_3d_svf_field(
    disp_L_mm: dict[str, tuple[float, float, float]] | None,
    disp_R_mm: dict[str, tuple[float, float, float]] | None,
    yaw_rad: float,
    tilt_rad: float,
    *,
    x_scale: float = 1.0,
    cache: Surface3DGeometryCache | None = None,
    compute_latent: bool = True,
    volume_ml: float | None = None,
):
    if _fn_accepts_kwarg(build_3d_svf_field, "volume_ml"):
        return build_3d_svf_field(
            disp_L_mm,
            disp_R_mm,
            yaw_rad,
            tilt_rad,
            x_scale=x_scale,
            cache=cache,
            compute_latent=compute_latent,
            volume_ml=volume_ml,
        )
    return build_3d_svf_field(
        disp_L_mm,
        disp_R_mm,
        yaw_rad,
        tilt_rad,
        x_scale=x_scale,
        cache=cache,
        compute_latent=compute_latent,
    )


def _call_compute_bg_lock(
    matte: AlphaROI,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    yaw_rad: float,
    *,
    dx_roi: np.ndarray | None = None,
    dy_roi: np.ndarray | None = None,
    native_mask_roi: np.ndarray | None = None,
    px_per_mm: float | None = None,
    max_disp_px: float | None = None,
) -> np.ndarray:
    kw: dict[str, Any] = {
        "dx_roi": dx_roi,
        "dy_roi": dy_roi,
        "native_mask_roi": native_mask_roi,
    }
    if _fn_accepts_kwarg(compute_bg_lock_from_alpha_roi, "px_per_mm"):
        kw["px_per_mm"] = px_per_mm
    elif _fn_accepts_kwarg(compute_bg_lock_from_alpha_roi, "ppm"):
        kw["ppm"] = px_per_mm
    if max_disp_px is not None and _fn_accepts_kwarg(compute_bg_lock_from_alpha_roi, "max_disp_px"):
        kw["max_disp_px"] = max_disp_px
    return compute_bg_lock_from_alpha_roi(matte, x0, y0, x1, y1, yaw_rad, **kw)


def _build_side_disp_3d_mm(
    disp_d: dict[str, tuple[float, float, float]],
    *,
    use_residual: bool,
    obs_sub_mm: float,
) -> dict[str, tuple[float, float, float]]:
    """Build unscaled 3D thorax displacement dict (mm) for all moving control points with residual subtraction."""
    n3_dy_abs = max(abs(float(disp_d["N3"][1])), 1e-4)
    out: dict[str, tuple[float, float, float]] = {}
    for k in MOVING_CONTROL_POINTS:
        dx_m, dy_m, dz_m = disp_d[k]
        dx_mm = float(dx_m) * 1000.0
        dy_mm = float(dy_m) * 1000.0
        dz_mm = float(dz_m) * 1000.0
        if use_residual and obs_sub_mm != 0.0:
            pt_rel = (
                1.0
                if k in ("N2", "N3", "N4", "M3", "B3")
                else max(0.35, min(1.0, abs(float(dy_m)) / n3_dy_abs))
            )
            # Screen-down dv = -y_mm, so subtracting obs_sub_mm * pt_rel from dv adds +obs_sub_mm * pt_rel to +y_mm.
            dy_mm = dy_mm + obs_sub_mm * pt_rel
        out[k] = (dx_mm, dy_mm, dz_mm)
    return out


def _scale_disp_3d_mm(
    disp_mm: dict[str, tuple[float, float, float]],
    scale: float,
) -> dict[str, tuple[float, float, float]]:
    sc = float(scale)
    return {k: (v[0] * sc, v[1] * sc, v[2] * sc) for k, v in disp_mm.items()}


def _projected_peak_px(
    disp_mm: dict[str, tuple[float, float, float]],
    M_uv: np.ndarray,
    ppm: float,
    scale: float = 1.0,
) -> float:
    """Compute peak projected 2D pixel displacement across control points via R(yaw, tilt)."""
    m00, m01, m02 = float(M_uv[0, 0]), float(M_uv[0, 1]), float(M_uv[0, 2])
    m10, m11, m12 = float(M_uv[1, 0]), float(M_uv[1, 1]), float(M_uv[1, 2])
    peak = 0.0
    for dx_mm, dy_mm, dz_mm in disp_mm.values():
        du = m00 * dx_mm + m01 * dy_mm + m02 * dz_mm
        dv = m10 * dx_mm + m11 * dy_mm + m12 * dz_mm
        mag = math.hypot(du, dv)
        if mag > peak:
            peak = mag
    return peak * float(ppm) * abs(float(scale))


def _shot_has_usable_matte(shot: ShotTrack) -> bool:
    return bool(shot.matte_active or (len(shot.person_mattes) == shot.length and any(m is not None for m in shot.person_mattes)))


def _shot_has_external_matte(shot: ShotTrack) -> bool:
    return any(m is not None and bool(getattr(m, "is_external", False)) for m in shot.person_mattes)

VAE_STRIDES: tuple[str, ...] = ("pixel_1x", "wan_4x", "ltx_8x", "h3_17_5")
WARP_MODES: tuple[str, ...] = ("residual", "additive")
MULTI_PERSON_MODES: tuple[str, ...] = ("skip_if_multiple", "all_confirmed_adults")


def _parse_per_track_volumes_json(
    raw_json: str,
    default_condition: str,
    volume_mode: str = "interpolate",
) -> tuple[dict[int, tuple[float, str]] | None, str]:
    txt = (raw_json or "").strip()
    if not txt:
        return ({}, "")
    parsed = safe_json_loads(txt)
    if not isinstance(parsed, dict):
        return (
            None,
            "SKIPPED_INVALID_PER_TRACK_VOLUMES: expected JSON object mapping track_id -> volume_ml or {volume_ml, condition}.",
        )
    out: dict[int, tuple[float, str]] = {}
    for k, v in parsed.items():
        if not isinstance(k, str) or not k.isascii() or not k.isdigit() or len(k) > 6:
            return (
                None,
                f"SKIPPED_INVALID_PER_TRACK_VOLUMES: invalid track key {k!r} (expected short ASCII non-negative integer string).",
            )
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
            return (
                None,
                f"SKIPPED_INVALID_PER_TRACK_VOLUMES: volume_ml={vol} out of [{MIN_VOLUME_ML:g}, {MAX_VOLUME_ML:g}] for track {tid}.",
            )
        vol_c = max(MIN_VOLUME_ML, min(MAX_VOLUME_ML, vol))
        if volume_mode == "strict" and vol_c > 1e-6 and all(abs(vol_c - ov) > 1e-3 for ov in OFFICIAL_VOLUMES_ML):
            return (
                None,
                f"SKIPPED_INVALID_PER_TRACK_VOLUMES: volume_ml={vol_c} is not an official strict NatuPy bucket for track {tid}.",
            )
        out[tid] = (vol_c, cond)
    return (out, "")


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

    images_rgb: np.ndarray
    bust_mask: np.ndarray
    debug_rgb: np.ndarray
    applied: bool
    reason: str
    telemetry: dict[str, Any]
    sim: MotionSimulationResult | None = None
    latent_mask: np.ndarray = field(default_factory=lambda: np.zeros((1, 1, 1), dtype=np.float32))
    needs_stage2: bool = False
    pixel_warp_fields: list[tuple[np.ndarray, np.ndarray]] | None = None

    def __post_init__(self) -> None:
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
    person_mask: np.ndarray | None = None,
    bg_lock_mode: str = "auto",
    model_dir: str | None = None,
    offline: bool = False,
    manual_chest_x: float = 0.56,
    manual_chest_y: float = 0.74,
    manual_px_per_mm: float = 0.0,
    chest_tilt_deg: float = 0.0,
) -> SubjectDetection:
    tr = analyze_video_track(
        frames_u8_rgb,
        fps=24.0,
        pose_keypoints_json=pose_keypoints_json,
        person_mask=person_mask,
        bg_lock_mode=bg_lock_mode,
        model_dir=model_dir,
        offline=offline,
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
    elif track.occlusion_mask.size == 0:
        merged = ext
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
                fps=float(track.fps),
            )
            per_shot_occ.append((cov, qs, True))
        else:
            per_shot_occ.append((shot.occ_coverage, shot.is_quasi_static_occ, True))
    return (merged, per_shot_occ)


class _LazyMergedOccSlice:
    """Shot-bounded O(1) view into _LazyMergedOccView compatible with compute_occ_metrics_for_shot."""

    def __init__(self, view: "_LazyMergedOccView", start: int, stop: int) -> None:
        self._view = view
        self._st = int(start)
        self._n = max(0, int(stop - start))
        self.shape = (self._n, view._h, view._w)
        self.ndim = 3
        self.dtype = np.dtype(np.float32)
        self.size = self._n * view._h * view._w

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, key: Any) -> np.ndarray:
        if isinstance(key, (int, np.integer)):
            idx = int(key)
            if idx < 0:
                idx += self._n
            if idx < 0 or idx >= self._n:
                raise IndexError(idx)
            return self._view._frame_f32(self._st + idx)
        if isinstance(key, tuple) and len(key) == 3:
            t_key, y_key, x_key = key
            idx = int(t_key)
            if idx < 0:
                idx += self._n
            if idx < 0 or idx >= self._n:
                raise IndexError(idx)
            return self._view._frame_f32(self._st + idx)[y_key, x_key]
        raise TypeError(f"Unsupported _LazyMergedOccSlice index: {key!r}")


class _LazyMergedOccView:
    """On-demand per-frame merger of cached track occlusion and explicit occlusion_mask (O(1) working RAM)."""

    def __init__(self, track: TrackAnalysisResult, occlusion_mask: np.ndarray) -> None:
        self._b = int(track.frames)
        self._h = int(track.height)
        self._w = int(track.width)
        self._ext = _OccMaskStream(occlusion_mask, self._b, self._h, self._w)
        self._track_occ = track.occlusion_mask
        self._patches = track.occ_patches if (track.occ_patches is not None and self._track_occ.size == 0) else None
        self.shape = (self._b, self._h, self._w)
        self.ndim = 3
        self.dtype = np.dtype(np.float32)
        self.size = self._b * self._h * self._w
        self._cached_idx: int = -1
        self._cached_frame: np.ndarray | None = None

    def __len__(self) -> int:
        return self._b

    def _frame_f32(self, fi: int) -> np.ndarray:
        idx = int(fi)
        if idx < 0:
            idx += self._b
        if idx < 0 or idx >= self._b:
            raise IndexError(idx)
        if idx == self._cached_idx and self._cached_frame is not None:
            return self._cached_frame
        ext_f = self._ext.frame_f32(idx)
        if self._patches is not None:
            p_t = self._patches[idx] if idx < len(self._patches) else None
            if p_t is None:
                merged_f = ext_f
            else:
                px0, py0, px1, py1, p_arr = p_t
                p_f = p_arr.astype(np.float32) * np.float32(1.0 / 255.0) if p_arr.dtype == np.uint8 else p_arr
                merged_f = ext_f.copy()
                np.maximum(merged_f[py0:py1, px0:px1], p_f, out=merged_f[py0:py1, px0:px1])
        elif self._track_occ.size == 0:
            merged_f = ext_f
        elif self._track_occ.dtype == np.uint8:
            merged_f = np.maximum(self._track_occ[idx].astype(np.float32) * np.float32(1.0 / 255.0), ext_f)
        else:
            merged_f = np.maximum(np.asarray(self._track_occ[idx], dtype=np.float32), ext_f)
        self._cached_idx = idx
        self._cached_frame = merged_f
        return merged_f

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, (int, np.integer)):
            return self._frame_f32(int(key))
        if isinstance(key, slice):
            start, stop, step = key.indices(self._b)
            if step != 1:
                raise ValueError(f"_LazyMergedOccView only supports contiguous slices (got step={step}).")
            return _LazyMergedOccSlice(self, start, stop)
        if isinstance(key, tuple) and len(key) == 3:
            t_key, y_key, x_key = key
            return self._frame_f32(int(t_key))[y_key, x_key]
        raise TypeError(f"Unsupported _LazyMergedOccView index: {key!r}")


def _merge_explicit_occlusion_into_track_streaming(
    track: TrackAnalysisResult,
    occlusion_mask: np.ndarray,
) -> tuple[_LazyMergedOccView, list[tuple[np.ndarray, np.ndarray, bool]]]:
    merged_view = _LazyMergedOccView(track, occlusion_mask)
    per_shot_occ: list[tuple[np.ndarray, np.ndarray, bool]] = []
    for shot in track.shots:
        if shot.eligible:
            cov, qs = compute_occ_metrics_for_shot(
                merged_view[shot.start : shot.end],
                shot.anchor_x_px,
                shot.anchor_y_px,
                shot.anchor_type,
                shot.yaw_rad,
                shot.px_per_mm,
                fps=float(track.fps),
            )
            per_shot_occ.append((cov, qs, True))
        else:
            per_shot_occ.append((shot.occ_coverage, shot.is_quasi_static_occ, True))
    return (merged_view, per_shot_occ)


_COCO17_NAME_TO_IDX: tuple[tuple[str, int], ...] = (
    ("nose", 0),
    ("l_eye", 1),
    ("r_eye", 2),
    ("l_ear", 3),
    ("r_ear", 4),
    ("l_sh", 5),
    ("r_sh", 6),
    ("l_elb", 7),
    ("r_elb", 8),
    ("l_wri", 9),
    ("r_wri", 10),
    ("l_hip", 11),
    ("r_hip", 12),
    ("l_knee", 13),
    ("r_knee", 14),
    ("l_ank", 15),
    ("r_ank", 16),
)


def _pose_dict_to_coco17(
    pose_dict: dict[str, tuple[float, float, float]] | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Reconstruct (17, 2) kpts_xy and (17,) kpts_conf from ShotTrack.pose_per_frame[lt]."""
    if not pose_dict:
        return (None, None)
    xy = np.zeros((17, 2), dtype=np.float32)
    cf = np.zeros(17, dtype=np.float32)
    found = False
    for name, idx in _COCO17_NAME_TO_IDX:
        pt = pose_dict.get(name)
        if pt is None or len(pt) < 3:
            continue
        x, y, c = float(pt[0]), float(pt[1]), float(pt[2])
        if math.isfinite(x) and math.isfinite(y) and math.isfinite(c):
            xy[idx, 0] = x
            xy[idx, 1] = y
            cf[idx] = c
            found = True
    return (xy, cf) if found else (None, None)


def _raw_person_mask_has_non_finite(mask: Any) -> bool:
    """Detect NaN/Inf/float32-overflow in raw person_mask with O(1) per-frame memory."""
    raw_pm = np.asarray(mask)
    if raw_pm.size == 0:
        return False
    if not np.issubdtype(raw_pm.dtype, np.floating):
        return False
    f32_max = np.float64(np.finfo(np.float32).max)
    if raw_pm.ndim >= 3 and raw_pm.shape[0] > 0:
        if raw_pm.shape[0] == 1 or raw_pm.strides[0] == 0:
            slices: Any = [raw_pm[0]]
        else:
            slices = (raw_pm[i] for i in range(raw_pm.shape[0]))
    else:
        slices = [raw_pm]
    for sl in slices:
        if not bool(np.all(np.isfinite(sl))):
            return True
        if sl.dtype == np.float64 and bool(np.any(np.abs(sl) > f32_max)):
            return True
    return False


def _native_person_matte_from_full_mask(
    mask_hw: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
    *,
    kpts_xy: np.ndarray | None = None,
    kpts_conf: np.ndarray | None = None,
) -> AlphaROI | None:
    """Build a native-resolution external AlphaROI crop without downsampling."""
    h, w = mask_hw.shape[:2]
    bx0, by0, bx1, by1 = bbox_xyxy
    bw = max(32.0, float(bx1 - bx0))
    bh = max(32.0, float(by1 - by0))
    cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
    pad_w = max(bw * 1.45, bh * 0.65)
    pad_h = bh * 1.2475
    x0 = max(0, int(round(cx - 0.5 * pad_w)))
    x1 = min(w, int(round(cx + 0.5 * pad_w)))
    y0 = max(0, int(round(cy - 0.5 * pad_h)))
    y1 = min(h, int(round(cy + 0.5 * pad_h)))
    if kpts_xy is not None and kpts_conf is not None and kpts_xy.shape == (17, 2) and kpts_conf.shape == (17,):
        pts = [kpts_xy[i] for i in (5, 6, 11, 12) if float(kpts_conf[i]) >= 0.25]
        if pts:
            arr_p = np.asarray(pts, dtype=np.float32)
            x0 = max(0, min(x0, int(math.floor(float(arr_p[:, 0].min())))))
            x1 = min(w, max(x1, int(math.ceil(float(arr_p[:, 0].max()))) + 1))
            y0 = max(0, min(y0, int(math.floor(float(arr_p[:, 1].min())))))
            y1 = min(h, max(y1, int(math.ceil(float(arr_p[:, 1].max()))) + 1))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    crop = np.asarray(mask_hw[y0:y1, x0:x1], dtype=np.float32).copy()
    if _fn_accepts_kwarg(AlphaROI, "is_external"):
        return AlphaROI(x0=x0, y0=y0, x1=x1, y1=y1, mask_f32=crop, is_external=True)
    roi = AlphaROI(x0=x0, y0=y0, x1=x1, y1=y1, mask_f32=crop)
    try:
        setattr(roi, "is_external", True)
    except Exception:
        pass
    return roi


def _canonical_track_id(p_shot: ShotTrack) -> int:
    """Return canonical track_id without coercing -1 to 0."""
    raw_tid = getattr(p_shot, "track_id", None)
    if raw_tid is not None and int(raw_tid) >= 0:
        return int(raw_tid)
    sel = int(p_shot.selected_track)
    return sel if sel >= 0 else -1


def _resolve_shot_advice(
    s_idx: int,
    requested_condition: str,
    requested_strength: float,
    advice: AdvisorResult | None,
) -> tuple[bool, str, str, float, bool]:
    """Per-shot advisor lookup that honors global vetoes without leaking other shots' caps on uninspected shots."""
    if advice is None or getattr(advice, "status", "") == "DISABLED":
        return (True, "", requested_condition, float(requested_strength), False)
    if not bool(getattr(advice, "allow", False)):
        return (False, getattr(advice, "veto_reason", "") or "ADVISOR_VETO", requested_condition, 0.0, True)
    per_shot = getattr(advice, "per_shot", None) or {}
    if per_shot and int(s_idx) not in per_shot:
        if bool(getattr(advice, "safety_strict", False)):
            return (False, "ADVISOR_STRICT_COVERAGE_INCOMPLETE", requested_condition, 0.0, True)
        return (True, "", requested_condition, float(requested_strength), False)
    return apply_monotonic_advice_for_shot(s_idx, requested_condition, float(requested_strength), advice)


def _extract_external_alpha_roi(
    matte: AlphaROI | None,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> np.ndarray | None:
    """Extract a native-resolution external AlphaROI slice aligned to [y0:y1, x0:x1] (zero outside ROI)."""
    if matte is None or not bool(getattr(matte, "is_external", False)):
        return None
    rh, rw = y1 - y0, x1 - x0
    if rh <= 0 or rw <= 0 or matte.mask_f32.size == 0:
        return None
    if not bool(np.all(np.isfinite(matte.mask_f32))):
        return np.zeros((rh, rw), dtype=np.float32)
    mx0, my0, mx1, my1 = int(matte.x0), int(matte.y0), int(matte.x1), int(matte.y1)
    mw, mh = mx1 - mx0, my1 - my0
    if matte.mask_f32.shape != (mh, mw):
        return None
    out = np.zeros((rh, rw), dtype=np.float32)
    ix0, iy0 = max(x0, mx0), max(y0, my0)
    ix1, iy1 = min(x1, mx1), min(y1, my1)
    if ix1 > ix0 and iy1 > iy0:
        out[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = np.clip(
            matte.mask_f32[iy0 - my0 : iy1 - my0, ix0 - mx0 : ix1 - mx0],
            np.float32(0.0),
            np.float32(1.0),
        )
    return out


def _subtrack_median_anchor(sub: ShotTrack, shot: ShotTrack | None = None) -> tuple[float, float] | None:
    """Compute median (anchor_x, anchor_y) strictly over real observed frames, matching advisor.py."""
    ax_arr = getattr(sub, "anchor_x_px", ())
    ay_arr = getattr(sub, "anchor_y_px", ())
    if len(ax_arr) == 0 or len(ay_arr) == 0 or len(ax_arr) != len(ay_arr):
        return None
    obs = _observed_frames_for_track(sub, shot)
    if not obs:
        return None
    arr_st, _, _ = _resolve_track_bounds(sub, shot)
    xs: list[float] = []
    ys: list[float] = []
    for fid in sorted(obs):
        lt = fid - arr_st
        if 0 <= lt < len(ax_arr) and 0 <= lt < len(ay_arr):
            ax = float(ax_arr[lt])
            ay = float(ay_arr[lt])
            if math.isfinite(ax) and math.isfinite(ay):
                xs.append(ax)
                ys.append(ay)
    if not xs or not ys:
        return None
    return (float(np.median(np.asarray(xs, dtype=np.float64))), float(np.median(np.asarray(ys, dtype=np.float64))))


def _shot_median_anchor_xy(sub: ShotTrack, shot: ShotTrack | None = None) -> tuple[float, float] | None:
    return _subtrack_median_anchor(sub, shot)


def _shot_anchor_tol_px(sub: ShotTrack) -> float:
    ppm = float(getattr(sub, "px_per_mm", 0.5) or 0.5)
    if not math.isfinite(ppm) or ppm <= 0.0:
        ppm = 0.5
    torso_w = max(80.0, 210.0 * ppm)
    return max(48.0, 0.35 * torso_w)


def _anchors_by_tid_for_shot(shot: ShotTrack | None) -> dict[int, list[tuple[float, float]]]:
    out: dict[int, list[tuple[float, float]]] = {}
    if shot is None:
        return out
    candidates = (
        [sub for sub in shot.sub_tracks if sub.eligible]
        if shot.sub_tracks
        else ([shot] if shot.eligible else [])
    )
    for sub in candidates:
        tid = _canonical_track_id(sub)
        anc = _subtrack_median_anchor(sub, shot)
        if tid >= 0 and anc is not None:
            out.setdefault(tid, []).append(anc)
    return out


def _shared_frames_anchor_matches(
    post_sub: ShotTrack,
    post_shot: ShotTrack,
    pre_matches: list[ShotTrack],
    pre_shot: ShotTrack,
    shared_obs: set[int],
    tol_px: float,
) -> bool:
    if not shared_obs:
        return False
    post_st, _, _ = _resolve_track_bounds(post_sub, post_shot)
    post_ax = getattr(post_sub, "anchor_x_px", ())
    post_ay = getattr(post_sub, "anchor_y_px", ())
    for pre_sub in pre_matches:
        pre_obs = _observed_frames_for_track(pre_sub, pre_shot)
        common = sorted(shared_obs & pre_obs)
        if not common:
            continue
        pre_st, _, _ = _resolve_track_bounds(pre_sub, pre_shot)
        pre_ax = getattr(pre_sub, "anchor_x_px", ())
        pre_ay = getattr(pre_sub, "anchor_y_px", ())
        dists: list[float] = []
        for fid in common:
            lt_post = fid - post_st
            lt_pre = fid - pre_st
            if (
                0 <= lt_post < len(post_ax)
                and 0 <= lt_post < len(post_ay)
                and 0 <= lt_pre < len(pre_ax)
                and 0 <= lt_pre < len(pre_ay)
            ):
                px1, py1 = float(post_ax[lt_post]), float(post_ay[lt_post])
                px0, py0 = float(pre_ax[lt_pre]), float(pre_ay[lt_pre])
                if math.isfinite(px1) and math.isfinite(py1) and math.isfinite(px0) and math.isfinite(py0):
                    dists.append(math.hypot(px1 - px0, py1 - py0))
        if dists and float(np.median(np.asarray(dists, dtype=np.float64))) <= tol_px:
            return True
    return False


def _extract_subtrack_from_track(track: TrackAnalysisResult, target_track: int) -> TrackAnalysisResult:
    """Extract canonical sub-track `target_track` from an all-person cached track, preserving cached mattes."""
    retargeted_shots: list[ShotTrack] = []
    for s in track.shots:
        if not s.eligible or (s.selected_track == target_track and target_track < s.person_count):
            retargeted_shots.append(s)
            continue
        match_sub = next((sub for sub in s.sub_tracks if _canonical_track_id(sub) == target_track), None)
        if match_sub is None:
            retargeted_shots.append(s)
            continue
        retargeted_shots.append(
            replace(
                match_sub,
                selected_track=target_track,
                person_count=max(int(s.person_count), int(match_sub.person_count)),
                sub_tracks=[],
                detected_people_f0=(
                    list(s.detected_people_f0) if s.detected_people_f0 else list(match_sub.detected_people_f0)
                ),
                all_people_boxes_by_frame=(
                    {gf: list(boxes) for gf, boxes in s.all_people_boxes_by_frame.items()}
                    if s.all_people_boxes_by_frame
                    else dict(match_sub.all_people_boxes_by_frame)
                ),
                has_external_matte=bool(match_sub.has_external_matte or s.has_external_matte),
                bg_lock_mode=s.bg_lock_mode,
            )
        )
    elig_count = sum(1 for sh in retargeted_shots if sh.eligible)
    has_elig = elig_count > 0
    return replace(
        track,
        shots=retargeted_shots,
        has_eligible_subject=has_elig,
        reason=(
            f"ELIGIBLE ({elig_count}/{len(retargeted_shots)} shots)"
            if has_elig
            else (retargeted_shots[0].reason if retargeted_shots else track.reason)
        ),
    )


def _check_strict_advisor_coverage(
    track: TrackAnalysisResult,
    advice: AdvisorResult | None,
    *,
    want_all_people: bool,
    min_shot_len: int = 3,
    retracked: bool = False,
    pre_track: TrackAnalysisResult | None = None,
) -> str | None:
    """Validate strict advisor coverage, temporal overlap, and spatial identity against final shots/track IDs."""
    if advice is None or getattr(advice, "status", "") == "DISABLED":
        return None
    if not bool(getattr(advice, "safety_strict", False)):
        return None
    if not bool(getattr(advice, "allow", False)):
        return "ADVISOR_STRICT_COVERAGE_INCOMPLETE: advisor_result.allow is False."
    per_shot = getattr(advice, "per_shot", None)
    if not per_shot:
        return "ADVISOR_STRICT_COVERAGE_INCOMPLETE: advisor_result.per_shot is empty under safety_strict=True."
    for s_idx, shot in enumerate(track.shots):
        if not shot.eligible or shot.length < min_shot_len:
            continue
        sa = per_shot.get(s_idx)
        if sa is None:
            return f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: eligible shot {s_idx} missing from advisor_result.per_shot."
        if not bool(getattr(sa, "available", True)):
            return f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} advisor entry is unavailable."
        if not bool(getattr(sa, "allow", True)):
            continue
        sa_end = int(getattr(sa, "end_frame", 0) or 0)
        sa_start = int(getattr(sa, "start_frame", 0) or 0)
        if sa_end <= 0:
            sa_end = int(getattr(sa, "end", 0) or 0)
            sa_start = int(getattr(sa, "start", 0) or 0)
        sh_start = int(getattr(shot, "start_frame", getattr(shot, "start", 0)))
        sh_end = int(getattr(shot, "end_frame", getattr(shot, "end", 0)))
        if sa_end > 0 and (sa_start, sa_end) != (sh_start, sh_end):
            return (
                f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} bounds mismatch "
                f"(advisor=({sa_start}, {sa_end}) vs track=({sh_start}, {sh_end}))."
            )
        if want_all_people and shot.sub_tracks:
            final_subs = [sub for sub in shot.sub_tracks if sub.eligible]
        elif (not want_all_people) and (shot.person_count > 1 or len(shot.sub_tracks) > 1) and shot.selected_track < 0:
            final_subs = []
        else:
            final_subs = [shot]
        inspected_ids = getattr(sa, "inspected_track_ids", ()) or ()
        inspected_set = {int(t) for t in inspected_ids}
        sa_pc = int(getattr(sa, "person_count", 0) or 0)
        active_tids = [_canonical_track_id(sub) for sub in final_subs]
        whole_union_ok = (-1 in inspected_set) and (sa_pc >= int(shot.person_count))

        parsed_anchors: list[tuple[int, float, float]] = []
        raw_anchors = getattr(sa, "inspected_anchors", ()) or ()
        for entry in raw_anchors:
            if not isinstance(entry, (tuple, list)) or len(entry) != 3:
                return f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} has malformed inspected_anchors entry."
            try:
                a_cid = int(entry[0])
                a_x = float(entry[1])
                a_y = float(entry[2])
            except (TypeError, ValueError, OverflowError):
                return f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} has malformed inspected_anchors entry."
            if not (math.isfinite(a_x) and math.isfinite(a_y)):
                return f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} has non-finite inspected_anchors entry."
            parsed_anchors.append((a_cid, a_x, a_y))

        raw_inspected_frames = getattr(sa, "inspected_frames", ())
        if raw_inspected_frames is None:
            raw_inspected_frames = ()
        if not isinstance(raw_inspected_frames, (tuple, list)):
            return f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} has malformed inspected_frames."
        inspected_frames_set: set[int] = set()
        for f_raw in raw_inspected_frames:
            if isinstance(f_raw, (bool, np.bool_)) or not isinstance(f_raw, (int, np.integer)):
                return f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} has malformed inspected_frames entry."
            fi = int(f_raw)
            if fi < 0 or (sh_end > sh_start and not (sh_start <= fi < sh_end)):
                return (
                    f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} inspected_frames entry {fi} "
                    f"out of shot bounds [{sh_start}, {sh_end})."
                )
            inspected_frames_set.add(fi)

        raw_subj_frames = getattr(sa, "inspected_subject_frames", ())
        if raw_subj_frames is None:
            raw_subj_frames = ()
        if not isinstance(raw_subj_frames, (tuple, list)):
            return f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} has malformed inspected_subject_frames."
        subj_frames_map: dict[int, set[int]] = {}
        for sf_entry in raw_subj_frames:
            if not isinstance(sf_entry, (tuple, list)) or len(sf_entry) != 2:
                return f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} has malformed inspected_subject_frames entry."
            cid_raw, fids_raw = sf_entry
            if isinstance(cid_raw, (bool, np.bool_)) or not isinstance(cid_raw, (int, np.integer)):
                return f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} has malformed inspected_subject_frames cid."
            if not isinstance(fids_raw, (tuple, list)):
                return f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} has malformed inspected_subject_frames list."
            cid_i = int(cid_raw)
            if cid_i in subj_frames_map:
                return f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} has duplicate inspected_subject_frames cid #{cid_i}."
            fset: set[int] = set()
            for f_raw in fids_raw:
                if isinstance(f_raw, (bool, np.bool_)) or not isinstance(f_raw, (int, np.integer)):
                    return f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} has malformed inspected_subject_frames frame."
                fi = int(f_raw)
                if fi < 0 or (sh_end > sh_start and not (sh_start <= fi < sh_end)):
                    return (
                        f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} inspected_subject_frames entry {fi} "
                        f"out of shot bounds [{sh_start}, {sh_end})."
                    )
                if inspected_frames_set and fi not in inspected_frames_set:
                    return (
                        f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} inspected_subject_frames frame {fi} "
                        f"not present in inspected_frames."
                    )
                fset.add(fi)
            if not fset:
                return (
                    f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} inspected_subject_frames entry "
                    f"for track #{cid_i} is empty."
                )
            subj_frames_map[cid_i] = fset

        if not inspected_frames_set:
            return (
                f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} lacks temporal inspection evidence "
                f"(inspected_frames is empty)."
            )

        has_per_track_ids = any(t >= 0 for t in inspected_set)
        has_per_track_anchors = any(a_cid >= 0 for a_cid, _, _ in parsed_anchors)
        requires_subject_frames = (not whole_union_ok) and (has_per_track_ids or has_per_track_anchors or sa_pc > 0)
        if requires_subject_frames and not subj_frames_map:
            return (
                f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} tracked advice lacks "
                f"inspected_subject_frames for per-subject temporal verification."
            )

        for sub in final_subs:
            tid = _canonical_track_id(sub)
            obs = _observed_frames_for_track(sub, shot)
            if not obs:
                return (
                    f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} track #{tid} has no observed frames "
                    f"for temporal verification."
                )
            if not (obs & inspected_frames_set):
                return (
                    f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} track #{tid} observed frames "
                    f"do not overlap advisor inspected_frames {sorted(inspected_frames_set)}."
                )
            if tid in subj_frames_map:
                if not (obs & subj_frames_map[tid]):
                    return (
                        f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} track #{tid} observed frames "
                        f"do not overlap advisor inspected_subject_frames {sorted(subj_frames_map[tid])}."
                    )
            elif (requires_subject_frames or subj_frames_map) and not whole_union_ok:
                return (
                    f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} track #{tid} missing from "
                    f"advisor inspected_subject_frames."
                )

        if inspected_set:
            covered_by_ids = all(tid >= 0 and tid in inspected_set for tid in active_tids)
            if active_tids and not (covered_by_ids or whole_union_ok):
                return (
                    f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} track coverage mismatch "
                    f"(inspected={sorted(inspected_set)} vs active={active_tids}, person_count={shot.person_count})."
                )
        elif sa_pc > 0 and sa_pc < int(shot.person_count):
            return (
                f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} person_count mismatch "
                f"(advisor={sa_pc} < track={shot.person_count})."
            )

        if parsed_anchors:
            has_per_track_anchors = any(a_cid >= 0 for a_cid, _, _ in parsed_anchors)
            if has_per_track_anchors or not whole_union_ok:
                for sub in final_subs:
                    tid = _canonical_track_id(sub)
                    if inspected_set and tid not in inspected_set and not whole_union_ok:
                        return (
                            f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} track #{tid} not in inspected_track_ids."
                        )
                    anc = _subtrack_median_anchor(sub, shot)
                    if tid < 0 or anc is None:
                        return (
                            f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} track #{tid} lacks anchor for spatial verification."
                        )
                    st_ax, st_ay = anc
                    tol_px = _shot_anchor_tol_px(sub)
                    matched = any(
                        a_cid == tid and math.hypot(st_ax - a_x, st_ay - a_y) <= tol_px
                        for a_cid, a_x, a_y in parsed_anchors
                    )
                    if not matched:
                        return (
                            f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} track #{tid} anchor "
                            f"({st_ax:.1f}, {st_ay:.1f}) does not match inspected_anchors within {tol_px:.1f} px."
                        )

        if retracked and subj_frames_map:
            pre_shot = pre_track.shots[s_idx] if (pre_track is not None and s_idx < len(pre_track.shots)) else None
            if pre_shot is not None:
                pre_candidates = (
                    [ps for ps in pre_shot.sub_tracks if ps.eligible]
                    if pre_shot.sub_tracks
                    else ([pre_shot] if pre_shot.eligible else [])
                )
                for sub in final_subs:
                    tid = _canonical_track_id(sub)
                    if tid not in subj_frames_map:
                        continue
                    pre_matches = [ps for ps in pre_candidates if _canonical_track_id(ps) == tid]
                    if not pre_matches:
                        continue
                    obs = _observed_frames_for_track(sub, shot)
                    shared_obs = obs & subj_frames_map[tid]
                    tol_px = _shot_anchor_tol_px(sub)
                    if not _shared_frames_anchor_matches(sub, shot, pre_matches, pre_shot, shared_obs, tol_px):
                        return (
                            f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} track #{tid} "
                            f"anchor shifted > {tol_px:.1f} px on shared observed frames {sorted(shared_obs)}."
                        )

        if retracked and not parsed_anchors:
            if sa_pc > 0 and sa_pc != int(shot.person_count):
                return (
                    f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} person_count changed on retrack "
                    f"(advisor={sa_pc} vs track={shot.person_count})."
                )
            if inspected_set and (-1 not in inspected_set):
                if active_tids and set(active_tids) != inspected_set:
                    return (
                        f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} selected track set changed on retrack "
                        f"(inspected={sorted(inspected_set)} vs active={sorted(set(active_tids))})."
                    )
            pre_shot = pre_track.shots[s_idx] if (pre_track is not None and s_idx < len(pre_track.shots)) else None
            if pre_shot is not None:
                if int(pre_shot.person_count) != int(shot.person_count):
                    return (
                        f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} person_count changed on retrack "
                        f"(pre={pre_shot.person_count} vs post={shot.person_count})."
                    )
                pre_anchors = _anchors_by_tid_for_shot(pre_shot)
                for sub in final_subs:
                    tid = _canonical_track_id(sub)
                    anc = _subtrack_median_anchor(sub, shot)
                    if tid in pre_anchors and anc is not None:
                        st_ax, st_ay = anc
                        if not any(math.hypot(st_ax - pax, st_ay - pay) <= 48.0 for pax, pay in pre_anchors[tid]):
                            return (
                                f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} track #{tid} anchor shifted > 48 px on retrack."
                            )
                    elif not inspected_set and pre_anchors:
                        return (
                            f"ADVISOR_STRICT_COVERAGE_INCOMPLETE: shot {s_idx} track #{tid} was not present before retrack."
                        )
    return None


def _validate_or_retrack_target(
    track: TrackAnalysisResult,
    target_track: int,
    *,
    arr: np.ndarray,
    fps: float,
    pose_keypoints: Any,
    pose_keypoints_json: str,
    occlusion_mask: np.ndarray | None,
    person_mask: np.ndarray | None,
    bg_lock_mode: str,
    model_dir: str | None,
    offline: bool,
    roi_mode: str,
    view_angle: str,
    camera_stabilize: bool,
    manual_chest_x: float,
    manual_chest_y: float,
    manual_px_per_mm: float,
    chest_tilt_deg: float,
    analyze_fn: Any = None,
    compact_output: bool = False,
) -> tuple[TrackAnalysisResult | None, bool, str | None]:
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

    has_new_poses = pose_keypoints is not None or bool((pose_keypoints_json or "").strip())
    has_cached_ext_matte = any(
        m is not None and bool(getattr(m, "is_external", False))
        for s in elig_shots
        for m in (list(s.person_mattes) + [mm for sub in s.sub_tracks for mm in sub.person_mattes])
    )
    can_extract_sub = bool(
        elig_shots
        and any(s.sub_tracks for s in elig_shots)
        and all(
            (s.selected_track == target_track and target_track < s.person_count)
            or any(_canonical_track_id(sub) == target_track for sub in s.sub_tracks)
            for s in elig_shots
        )
    )
    if can_extract_sub and (
        not has_new_poses
        or (bg_lock_mode == "external_only" and person_mask is None)
        or (bg_lock_mode != "off" and person_mask is None and has_cached_ext_matte)
    ):
        return (_extract_subtrack_from_track(track, target_track), True, None)

    if has_new_poses:
        if bg_lock_mode == "external_only" and person_mask is None:
            return (
                None,
                False,
                "SKIPPED_MATTE_COLLAPSE: external_only_retrack_missing_mask",
            )
        analyze_call = analyze_fn if analyze_fn is not None else analyze_video_track
        retrack_occ = occlusion_mask
        if retrack_occ is None and track.has_external_matte and track.occlusion_mask.size > 0:
            retrack_occ = _cached_occ_for_retrack(
                track.occlusion_mask, streaming=(analyze_fn is not None)
            )
        retracked = analyze_call(
            arr,
            fps=fps,
            pose_keypoints=pose_keypoints,
            pose_keypoints_json=pose_keypoints_json,
            occlusion_mask=retrack_occ,
            person_mask=person_mask,
            bg_lock_mode=bg_lock_mode,
            model_dir=model_dir,
            offline=offline,
            target_track=target_track,
            roi_mode=roi_mode,
            view_angle=view_angle,
            camera_stabilize=camera_stabilize,
            manual_chest_x=manual_chest_x,
            manual_chest_y=manual_chest_y,
            manual_px_per_mm=manual_px_per_mm,
            chest_tilt_deg=chest_tilt_deg,
            render_debug=False,
            sparse_occlusion=(retrack_occ is None),
            compact_output=bool(compact_output),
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


def _attach_override_person_mask(
    p_shot: ShotTrack,
    ext_person_shot: np.ndarray,
) -> list[Any]:
    n, h, w = ext_person_shot.shape[:3]
    out: list[Any] = []
    ppm = max(float(p_shot.px_per_mm), 0.15)
    for lt in range(n):
        ax = float(p_shot.anchor_x_px[lt])
        ay = float(p_shot.anchor_y_px[lt])
        bb = (
            max(0.0, ax - 260.0 * ppm),
            max(0.0, ay - 420.0 * ppm),
            min(float(w), ax + 260.0 * ppm),
            min(float(h), ay + 320.0 * ppm),
        )
        k_xy, k_cf = _pose_dict_to_coco17(p_shot.pose_per_frame[lt] if lt < len(p_shot.pose_per_frame) else None)
        out.append(_native_person_matte_from_full_mask(ext_person_shot[lt], bb, kpts_xy=k_xy, kpts_conf=k_cf))
    return out


class _LazyOverrideMattes:
    """On-demand external person mattes from _PersonMaskStream with O(1) recent-frame cache."""

    def __init__(self, p_shot: ShotTrack, ext_person_stream: Any, st: int) -> None:
        self._p_shot = p_shot
        self._stream = ext_person_stream
        self._st = int(st)
        self._n = len(p_shot.anchor_x_px)
        self._cache: dict[int, Any] = {}

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, lt: int) -> Any:
        lt_i = int(lt)
        if lt_i < 0:
            lt_i += self._n
        if lt_i < 0 or lt_i >= self._n:
            raise IndexError(lt_i)
        if lt_i in self._cache:
            return self._cache[lt_i]
        p_shot = self._p_shot
        mask_hw = self._stream.frame_f32(self._st + lt_i)
        h, w = mask_hw.shape[:2]
        ppm = max(float(p_shot.px_per_mm), 0.15)
        ax = float(p_shot.anchor_x_px[lt_i])
        ay = float(p_shot.anchor_y_px[lt_i])
        bb = (
            max(0.0, ax - 260.0 * ppm),
            max(0.0, ay - 420.0 * ppm),
            min(float(w), ax + 260.0 * ppm),
            min(float(h), ay + 320.0 * ppm),
        )
        k_xy, k_cf = _pose_dict_to_coco17(
            p_shot.pose_per_frame[lt_i] if lt_i < len(p_shot.pose_per_frame) else None
        )
        matte = _native_person_matte_from_full_mask(mask_hw, bb, kpts_xy=k_xy, kpts_conf=k_cf)
        if len(self._cache) >= 2:
            self._cache.pop(next(iter(self._cache)))
        self._cache[lt_i] = matte
        return matte


@dataclass
class StreamWarpResult:
    """Shared result container populated after stream_warp_video_self_refine completes."""

    applied: bool = False
    reason: str = ""
    needs_stage2: bool = False
    telemetry: dict[str, Any] = field(default_factory=dict)
    outside_mask_max_diff: float | None = None
    sim: MotionSimulationResult | None = None


class _StreamFrameSource:
    """Sequential single-frame source implementing minimal ndarray-like shape/dtype/__getitem__."""

    def __init__(self, frame_iter_factory: Any, num_frames: int, height: int, width: int) -> None:
        self._factory = frame_iter_factory
        self.shape = (int(num_frames), int(height), int(width), 3)
        self.dtype = np.uint8
        self.ndim = 4
        self._it: Any = None
        self._next_idx = 0
        self._cur_idx = -1
        self._cur: np.ndarray | None = None
        self.reset()

    def close(self) -> None:
        close_fn = getattr(self._it, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass
        self._it = None
        self._cur = None

    def reset(self) -> None:
        self.close()
        self._it = iter(self._factory())
        self._next_idx = 0
        self._cur_idx = -1
        self._cur = None

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, slice):
            if key.start in (None, 0) and key.stop is None:
                return self
            raise RuntimeError("StreamingFrameSource only supports integer frame indexing.")
        f = int(key)
        if f == self._cur_idx and self._cur is not None:
            return self._cur
        if f < self._next_idx or self._cur is None:
            self.reset()
        while self._next_idx <= f:
            try:
                fr = next(self._it)
            except StopIteration as exc:
                raise ValueError(
                    f"Short video stream read at frame {f}/{self.shape[0]}."
                ) from exc
            self._cur = _to_u8_frame(fr)
            self._cur_idx = self._next_idx
            self._next_idx += 1
        return self._cur


class _StreamFrameSink:
    """Single-frame scratch sink supporting ndarray-like indexing for streaming warp output buffers."""

    def __init__(self, num_frames: int, height: int, width: int, channels: int | None, dtype: Any) -> None:
        if channels is None:
            self.shape = (int(num_frames), int(height), int(width))
        else:
            self.shape = (int(num_frames), int(height), int(width), int(channels))
        self.dtype = np.dtype(dtype)
        self.ndim = len(self.shape)
        if channels is None:
            self._buf = np.zeros((int(height), int(width)), dtype=dtype)
        else:
            self._buf = np.zeros((int(height), int(width), int(channels)), dtype=dtype)
        self._cur_f = -1

    def prepare(self, f: int, orig: np.ndarray | None, *, zero: bool = False) -> None:
        self._cur_f = int(f)
        if zero:
            self._buf.fill(0)
        elif orig is not None:
            self._buf[:] = orig

    def current(self) -> np.ndarray:
        return self._buf

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, slice):
            return self._buf[None]
        self._cur_f = int(key)
        return self._buf

    def __setitem__(self, key: Any, value: Any) -> None:
        if isinstance(key, slice):
            self._buf[None] = value
        else:
            self._cur_f = int(key)
            self._buf[:] = value


class _SparseFrameProxy:
    """Zero-copy slice proxy over one cropped stored frame for build_shot_clean_plate."""

    def __init__(self, crop: np.ndarray | None, cx0: int, cy0: int, full_h: int, full_w: int) -> None:
        self._crop = crop
        self._cx0 = int(cx0)
        self._cy0 = int(cy0)
        self._ch = int(crop.shape[0]) if crop is not None else 0
        self._cw = int(crop.shape[1]) if crop is not None else 0
        self._h = int(full_h)
        self._w = int(full_w)
        self.dtype = np.dtype(np.uint8)

    def __getitem__(self, key: Any) -> np.ndarray:
        if not isinstance(key, tuple) or len(key) < 2:
            raise RuntimeError("SparseFrameProxy expects (yslice, xslice, ...) indexing.")
        ys, xs = key[0], key[1]
        if not isinstance(ys, slice) or not isinstance(xs, slice):
            raise RuntimeError("SparseFrameProxy expects slice indexing.")
        y0, y1, ystep = ys.indices(self._h)
        x0, x1, xstep = xs.indices(self._w)
        ys_idx = range(y0, y1, ystep)
        xs_idx = range(x0, x1, xstep)
        h_out, w_out = len(ys_idx), len(xs_idx)
        if h_out <= 0 or w_out <= 0:
            return np.zeros((max(0, h_out), max(0, w_out), 3), dtype=np.uint8)
        if self._crop is None:
            return np.zeros((h_out, w_out, 3), dtype=np.uint8)
        cy0, cx0 = self._cy0, self._cx0
        cy1, cx1 = cy0 + self._ch, cx0 + self._cw
        y_last = y0 + (h_out - 1) * ystep
        x_last = x0 + (w_out - 1) * xstep
        if (
            ystep > 0
            and xstep > 0
            and y0 >= cy0
            and y_last < cy1
            and x0 >= cx0
            and x_last < cx1
        ):
            return self._crop[
                y0 - cy0 : y_last - cy0 + 1 : ystep,
                x0 - cx0 : x_last - cx0 + 1 : xstep,
                :3,
            ]
        out = np.zeros((h_out, w_out, 3), dtype=np.uint8)
        ys_arr = np.arange(y0, y1, ystep, dtype=np.intp)
        xs_arr = np.arange(x0, x1, xstep, dtype=np.intp)
        if ys_arr.size == 0 or xs_arr.size == 0:
            return out
        in_y = (ys_arr >= cy0) & (ys_arr < cy1)
        in_x = (xs_arr >= cx0) & (xs_arr < cx1)
        if not bool(in_y.any()) or not bool(in_x.any()):
            return out
        src_y = ys_arr[in_y] - cy0
        src_x = xs_arr[in_x] - cx0
        dst_y = np.flatnonzero(in_y)
        dst_x = np.flatnonzero(in_x)
        out[dst_y[:, None], dst_x[None, :], :3] = self._crop[src_y[:, None], src_x[None, :], :3]
        return out


class _SparseShotFrames(np.ndarray):
    """Zero-allocation ndarray subclass exposing only selected cropped shot frames to clean-plate builder."""

    def __new__(
        cls,
        shape: tuple[int, int, int, int],
        dtype: Any,
        crops: dict[int, np.ndarray],
        crop_x0: int,
        crop_y0: int,
    ) -> "_SparseShotFrames":
        obj = np.ndarray.__new__(
            cls,
            shape=shape,
            dtype=dtype,
            buffer=bytearray(1),
            strides=(0, 0, 0, 0),
        )
        obj._crops = crops
        obj._crop_x0 = int(crop_x0)
        obj._crop_y0 = int(crop_y0)
        return obj

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, (int, np.integer)):
            lt = int(key)
            crop = self._crops.get(lt)
            return _SparseFrameProxy(crop, self._crop_x0, self._crop_y0, int(self.shape[1]), int(self.shape[2]))
        return super().__getitem__(key)


def _frame_outside_mask_max_diff(
    orig_u8: np.ndarray,
    warped_u8: np.ndarray,
    bust_mask_u8: np.ndarray | None,
) -> float:
    if bust_mask_u8 is None:
        return 0.0
    out_zone = bust_mask_u8 == 0
    if not bool(out_zone.any()):
        return 0.0
    ad = cv2.absdiff(warped_u8, orig_u8)
    ch_max = cv2.max(cv2.max(ad[..., 0], ad[..., 1]), ad[..., 2])
    _, mv_u8, _, _ = cv2.minMaxLoc(ch_max, mask=out_zone.view(np.uint8))
    return float(mv_u8) / 255.0


class _StreamWarpContext:
    """Owns streaming frame source, single-frame sinks, clean-plate sparse reader, and result accumulation."""

    def __init__(
        self,
        frame_iter_factory: Any,
        num_frames: int,
        height: int,
        width: int,
        *,
        return_bust_mask: bool,
        render_debug: bool,
        track_frame_iter_factory: Any = None,
        shot_frame_iter_factory: Any = None,
    ) -> None:
        self.frame_iter_factory = frame_iter_factory
        self.track_frame_iter_factory = track_frame_iter_factory or frame_iter_factory
        self.shot_frame_iter_factory = shot_frame_iter_factory
        self.num_frames = int(num_frames)
        self.h = int(height)
        self.w = int(width)
        self.return_bust_mask = bool(return_bust_mask)
        self.render_debug = bool(render_debug)
        self.source = _StreamFrameSource(frame_iter_factory, num_frames, height, width)
        self._cp_it: Any = None
        self._cp_next: int = 0
        self.out_sink = _StreamFrameSink(num_frames, height, width, 3, np.uint8)
        self.comp_sink = (
            _StreamFrameSink(num_frames, height, width, None, np.uint8) if self.return_bust_mask else None
        )
        self.dbg_sink = _StreamFrameSink(num_frames, height, width, 3, np.uint8) if self.render_debug else None
        self.yielded_count = 0
        self.next_frame = 0
        self.outside_mask_max_diff: float = 0.0 if self.return_bust_mask else None  # type: ignore[assignment]
        self._outside_accum: float = 0.0

    def close(self) -> None:
        self.source.close()
        close_fn = getattr(self._cp_it, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass
        self._cp_it = None

    def prepare_frame(self, f: int, orig: np.ndarray) -> None:
        self.out_sink.prepare(f, orig)
        if self.comp_sink is not None:
            self.comp_sink.prepare(f, None, zero=True)
        if self.dbg_sink is not None:
            self.dbg_sink.prepare(f, orig)

    def emit_frame(self, f: int, orig: np.ndarray) -> tuple[int, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        warped = self.out_sink.current()
        bust = self.comp_sink.current() if self.comp_sink is not None else None
        debug = self.dbg_sink.current() if self.dbg_sink is not None else None
        if self.return_bust_mask and bust is not None:
            d = _frame_outside_mask_max_diff(orig, warped, bust)
            if d > self._outside_accum:
                self._outside_accum = d
            self.outside_mask_max_diff = self._outside_accum
        self.yielded_count += 1
        self.next_frame = max(self.next_frame, int(f) + 1)
        return (
            int(f),
            orig,
            warped.copy(),
            bust.copy() if bust is not None else None,
            debug.copy() if debug is not None else None,
        )

    def prepare_clean_plate_frames(
        self,
        st: int,
        en: int,
        comb_mattes: list[Any],
        valid_frames: list[bool],
        cam_cum_dx: np.ndarray | None,
        cam_cum_dy: np.ndarray | None,
        roi_xyxy: tuple[int, int, int, int],
    ) -> _SparseShotFrames:
        n = int(en - st)
        h, w = self.h, self.w

        def _norm_cam(arr: np.ndarray | None) -> np.ndarray:
            if arr is None:
                return np.zeros(n, dtype=np.float32)
            a = np.asarray(arr, dtype=np.float32).ravel()
            if a.size == n:
                return a.copy()
            out = np.zeros(n, dtype=np.float32)
            if a.size > 0:
                m_len = min(n, a.size)
                out[:m_len] = a[:m_len]
                if m_len < n:
                    out[m_len:] = a[-1]
            return out

        cdx_arr = _norm_cam(cam_cum_dx)
        cdy_arr = _norm_cam(cam_cum_dy)
        cam_finite = np.isfinite(cdx_arr) & np.isfinite(cdy_arr)
        vf_raw = np.asarray(valid_frames, dtype=bool).ravel()
        vf_arr = np.zeros(n, dtype=bool)
        m_vf = min(n, vf_raw.size)
        if m_vf > 0:
            vf_arr[:m_vf] = vf_raw[:m_vf]
        n_mattes = len(comb_mattes)
        max_valid_n = min(n, n_mattes)
        frame_ok = [
            bool(vf_arr[lt]) and bool(cam_finite[lt]) and _is_valid_matte_entry(comb_mattes[lt], h, w)
            for lt in range(max_valid_n)
        ]
        max_s = 24
        stride = max(1, int(math.ceil(float(n) / float(max_s))))
        cand_indices = list(range(0, n, stride))
        if cand_indices and cand_indices[-1] != n - 1:
            if len(cand_indices) < max_s:
                cand_indices.append(n - 1)
            else:
                cand_indices[-1] = n - 1
        usable = [lt for lt in cand_indices if lt < max_valid_n and frame_ok[lt]]
        if not usable:
            all_usable = [lt for lt in range(max_valid_n) if frame_ok[lt]]
            if all_usable:
                step_u = max(1, int(math.ceil(float(len(all_usable)) / float(max_s))))
                usable = all_usable[::step_u]
                if usable[-1] != all_usable[-1] and len(usable) < max_s:
                    usable.append(all_usable[-1])

        crops: dict[int, np.ndarray] = {}
        rx0 = max(0, min(w, int(roi_xyxy[0])))
        ry0 = max(0, min(h, int(roi_xyxy[1])))
        rx1 = max(rx0, min(w, int(roi_xyxy[2])))
        ry1 = max(ry0, min(h, int(roi_xyxy[3])))
        finite_dx = cdx_arr[cam_finite]
        finite_dy = cdy_arr[cam_finite]
        if finite_dx.size > 0 and usable:
            range_x = float(finite_dx.max()) - float(finite_dx.min())
            range_y = float(finite_dy.max()) - float(finite_dy.min())
            cx0 = max(0, int(math.floor(float(rx0) - range_x)) - 8)
            cy0 = max(0, int(math.floor(float(ry0) - range_y)) - 8)
            cx1 = min(w, int(math.ceil(float(rx1) + range_x)) + 8)
            cy1 = min(h, int(math.ceil(float(ry1) + range_y)) + 8)
            if cx1 <= cx0 or cy1 <= cy0:
                cx0, cy0, cx1, cy1 = 0, 0, 0, 0
            g_need = {int(st) + int(lt) for lt in usable}
            if g_need:
                min_g = min(g_need)
                max_g = max(g_need)
                if self._cp_it is None or min_g < self._cp_next:
                    close_fn = getattr(self._cp_it, "close", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception:
                            pass
                    self._cp_it = iter(self.frame_iter_factory())
                    self._cp_next = 0
                while self._cp_next <= max_g:
                    try:
                        fr = next(self._cp_it)
                    except StopIteration as exc:
                        raise ValueError(
                            f"Short video read during clean-plate gathering at frame {self._cp_next}/{self.num_frames}."
                        ) from exc
                    gi = self._cp_next
                    self._cp_next += 1
                    if gi in g_need:
                        fr_u8 = _to_u8_frame(fr)
                        crops[gi - st] = np.ascontiguousarray(fr_u8[cy0:cy1, cx0:cx1, :3]).copy()
        else:
            cx0 = cy0 = 0
        return _SparseShotFrames((n, h, w, 3), np.uint8, crops, cx0, cy0)


def _analyze_track_compat(arr: Any, stream_ctx: _StreamWarpContext | None, **kwargs: Any) -> TrackAnalysisResult:
    if stream_ctx is not None:
        return analyze_video_track_streaming(
            stream_ctx.track_frame_iter_factory,
            num_frames=stream_ctx.num_frames,
            height=stream_ctx.h,
            width=stream_ctx.w,
            shot_frame_iter_factory=stream_ctx.shot_frame_iter_factory,
            **kwargs,
        )
    return analyze_video_track(arr, **kwargs)


def _warp_video_self_refine_gen(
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
    advisor_result: AdvisorResult | None = None,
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
    person_mask: np.ndarray | None = None,
    bg_lock_mode: str = "auto",
    model_dir: str | None = None,
    offline: bool = False,
    target_track: int = -1,
    camera_stabilize: bool = True,
    manual_chest_x: float = 0.56,
    manual_chest_y: float = 0.74,
    manual_px_per_mm: float = 0.0,
    chest_tilt_deg: float = 0.0,
    motion_override: MotionSimulationResult | None = None,
    render_debug: bool = False,
    capture_pixel_fields: bool = False,
    multi_person_mode: str = "skip_if_multiple",
    per_track_volumes_json: str = "",
    compact_output: bool = False,
    compute_latent_mask: bool = True,
    return_bust_mask: bool = True,
    in_place_compact: bool = False,
    _stream_ctx: _StreamWarpContext | None = None,
) -> Any:
    """Layer 4 shot-aware physics warp with AlphaROI distanceTransform bg_lock and per-shot advisor dispatch."""
    if bg_lock_mode not in BG_LOCK_MODES:
        raise ValueError(f"Unknown bg_lock_mode {bg_lock_mode!r}; expected one of {BG_LOCK_MODES}.")

    eff_advice = advisor_result if advisor_result is not None else advice
    if _stream_ctx is not None:
        if compute_latent_mask:
            raise ValueError("stream_warp_video_self_refine requires compute_latent_mask=False.")
        arr = _stream_ctx.source
        use_u8_compact = True
        b, h, w = _stream_ctx.num_frames, _stream_ctx.h, _stream_ctx.w
    else:
        raw_in = np.asarray(images_rgb_f32)
        use_u8_compact = bool(compact_output and raw_in.dtype == np.uint8)
        arr = raw_in if use_u8_compact else np.asarray(raw_in, dtype=np.float32)
        if arr.ndim != 4 or arr.shape[-1] != 3:
            raise ValueError(f"Expected images shape (B, H, W, 3), got {arr.shape}.")
        b, h, w, _ = arr.shape

    def _pass(reason: str, tel: dict[str, Any] | None = None) -> WarpResult:
        if _stream_ctx is not None:
            tel2 = dict(tel) if tel else {}
            tel2.update({"applied": False, "needs_stage2": False, "reason": reason})
            return WarpResult(
                images_rgb=arr,
                bust_mask=np.zeros((0, 0, 0), dtype=np.uint8),
                debug_rgb=np.zeros((0, 0, 0), dtype=np.uint8),
                applied=False,
                reason=reason,
                telemetry=tel2,
                sim=None,
                latent_mask=np.zeros((0, 0, 0), dtype=np.float32),
                needs_stage2=False,
            )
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

    # Global advisor veto (e.g. under-18 in ANY shot or safety_strict failure) stops entire video immediately!
    base_condition = motion_override.condition if motion_override is not None else condition
    advisor_active = eff_advice is not None and getattr(eff_advice, "status", "") != "DISABLED"
    adv_allow, adv_veto_reason, _, eff_strength, _ = apply_monotonic_advice(
        base_condition, float(warp_strength), eff_advice if advisor_active else None
    )
    if not adv_allow:
        return _pass(
            f"SKIPPED_BY_ADVISOR: {adv_veto_reason}",
            {"advisor": eff_advice.to_dict() if eff_advice else None},
        )

    per_track_map, pt_err = _parse_per_track_volumes_json(per_track_volumes_json, base_condition, volume_mode=volume_mode)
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

    eff_person_mask = person_mask if bg_lock_mode != "off" else None
    if eff_person_mask is not None and _raw_person_mask_has_non_finite(eff_person_mask):
        return _pass("SKIPPED_MATTE_COLLAPSE: matte_non_finite")
    ext_person_full = (
        normalize_external_person_mask(eff_person_mask, b, h, w)
        if (eff_person_mask is not None and _stream_ctx is None)
        else None
    )
    ext_person_stream = (
        _PersonMaskStream(eff_person_mask, b, h, w)
        if (eff_person_mask is not None and _stream_ctx is not None)
        else None
    )
    has_ext_person = (ext_person_full is not None) or (ext_person_stream is not None)
    if ext_person_full is not None and not bool(np.all(np.isfinite(ext_person_full))):
        return _pass("SKIPPED_MATTE_COLLAPSE: matte_non_finite")
    want_all_people = multi_person_mode == "all_confirmed_adults"

    # ---- Step 1: Obtain & validate TrackAnalysisResult ----
    supplied_track = track is not None and track.frames == b and track.height == h and track.width == w
    pre_track = track if supplied_track else None
    did_retrack = False
    if supplied_track and want_all_people:
        assert track is not None
        needs_retrack_all = any(s.person_count > 1 and not s.sub_tracks for s in track.shots)
        if needs_retrack_all:
            if bg_lock_mode == "external_only" and eff_person_mask is None:
                return _pass("SKIPPED_MATTE_COLLAPSE: external_only_retrack_missing_mask")
            did_retrack = True
            retrack_occ = occlusion_mask
            if retrack_occ is None and track.has_external_matte:
                retrack_occ = _cached_occ_for_retrack(
                    track.occlusion_mask, streaming=(_stream_ctx is not None)
                )
            track = _analyze_track_compat(
                arr,
                _stream_ctx,
                fps=fps,
                pose_keypoints=pose_keypoints,
                pose_keypoints_json=pose_keypoints_json,
                occlusion_mask=retrack_occ,
                person_mask=eff_person_mask,
                bg_lock_mode=bg_lock_mode,
                model_dir=model_dir,
                offline=offline,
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
                sparse_occlusion=(retrack_occ is None),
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
            person_mask=eff_person_mask,
            bg_lock_mode=bg_lock_mode,
            model_dir=model_dir,
            offline=offline,
            roi_mode=roi_mode,
            view_angle=view_angle,
            camera_stabilize=camera_stabilize,
            manual_chest_x=manual_chest_x,
            manual_chest_y=manual_chest_y,
            manual_px_per_mm=manual_px_per_mm,
            chest_tilt_deg=chest_tilt_deg,
            analyze_fn=(lambda _a, **kw: _analyze_track_compat(_a, _stream_ctx, **kw)) if _stream_ctx is not None else None,
            compact_output=use_u8_compact,
        )
        if tt_err is not None or track is None:
            return _pass(tt_err or "SKIPPED_INVALID_TARGET_TRACK")
        did_retrack = not supplied_track
    else:
        track = _analyze_track_compat(
            arr,
            _stream_ctx,
            fps=fps,
            pose_keypoints=pose_keypoints,
            pose_keypoints_json=pose_keypoints_json,
            occlusion_mask=occlusion_mask,
            person_mask=eff_person_mask,
            bg_lock_mode=bg_lock_mode,
            model_dir=model_dir,
            offline=offline,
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
            sparse_occlusion=(occlusion_mask is None),
        )

    if not track.has_eligible_subject:
        return _pass(track.reason, {"track": track.to_summary_dict()})

    # P0 fail-closed matte checks covering BOTH fresh and cached non-retrack paths
    elig_check_shots = [s for s in track.shots if s.eligible and s.length >= 3]
    if bg_lock_mode == "external_only" and eff_person_mask is None:
        has_cached_ext = bool(elig_check_shots) and all(
            all(
                _shot_has_external_matte(sub)
                for sub in ([sub for sub in s.sub_tracks if sub.eligible] if (want_all_people and s.sub_tracks) else [s])
            )
            for s in elig_check_shots
        )
        if not has_cached_ext:
            return _pass("SKIPPED_MATTE_COLLAPSE: external_only_missing_person_mask")
    if bg_lock_mode in ("auto", "strict_interior") and supplied_track and eff_person_mask is None:
        missing_matte = any(
            not _shot_has_usable_matte(sub)
            for s in elig_check_shots
            for sub in ([sub for sub in s.sub_tracks if sub.eligible] if (want_all_people and s.sub_tracks) else [s])
        )
        if missing_matte:
            return _pass("SKIPPED_MATTE_COLLAPSE: cached_track_missing_mattes")

    strict_cov_err = _check_strict_advisor_coverage(
        track,
        eff_advice,
        want_all_people=want_all_people,
        min_shot_len=3,
        retracked=did_retrack,
        pre_track=pre_track,
    )
    if strict_cov_err is not None:
        return _pass(strict_cov_err, {"advisor": eff_advice.to_dict() if eff_advice else None})

    # Honor view_angle != "auto" when track is supplied (via non-mutating replace copy; preserves real-pose w_yaw)
    if supplied_track and view_angle != "auto":
        patched_shots: list[ShotTrack] = []
        for s in track.shots:
            new_yaw = apply_view_override_yaw(s.yaw_rad, view_angle)
            new_lbl = yaw_to_view_label(float(np.median(new_yaw))) if len(new_yaw) else s.view_angle
            new_subs = []
            for sub in s.sub_tracks:
                sub_yaw = apply_view_override_yaw(sub.yaw_rad, view_angle)
                sub_lbl = yaw_to_view_label(float(np.median(sub_yaw))) if len(sub_yaw) else sub.view_angle
                new_subs.append(replace(sub, yaw_rad=sub_yaw, view_angle=sub_lbl))
            patched_shots.append(replace(s, yaw_rad=new_yaw, view_angle=new_lbl, sub_tracks=new_subs))
        track = replace(track, shots=patched_shots)

    canon_rest_L, canon_rest_R = get_canonical_rest()

    eff_occ_full: Any
    if supplied_track and occlusion_mask is not None:
        if _stream_ctx is not None:
            eff_occ_full, per_shot_occ_override = _merge_explicit_occlusion_into_track_streaming(track, occlusion_mask)
        else:
            eff_occ_full, per_shot_occ_override = _merge_explicit_occlusion_into_track(track, occlusion_mask)
        eff_occ_patches: list[tuple[int, int, int, int, np.ndarray] | None] | None = None
    else:
        eff_occ_full = track.occlusion_mask
        eff_occ_patches = track.occ_patches if (track.occ_patches is not None and eff_occ_full.size == 0) else None
        per_shot_occ_override = [(s.occ_coverage, s.is_quasi_static_occ, s.has_external_matte) for s in track.shots]

    occ_is_u8 = (eff_occ_full.dtype == np.uint8) or (eff_occ_patches is not None)
    can_in_place = bool(use_u8_compact and in_place_compact and arr.flags.writeable and arr.flags.c_contiguous)
    out_buf: np.ndarray | None = None
    comp_masks: np.ndarray | None = None
    latent_masks: np.ndarray | None = None
    dbg_out: np.ndarray | None = None
    dbg_frame_u8: np.ndarray | None = None

    signed_dy_series = np.zeros(b, dtype=np.float32)
    rendered_n3_dy_series = np.zeros(b, dtype=np.float32)
    frame_effective_disp_px = np.zeros(b, dtype=np.float32)
    apex_valid_mask = np.zeros(b, dtype=bool)
    apex_x_series = np.full(b, 0.50 * w, dtype=np.float32)
    apex_y_series = np.full(b, 0.50 * h, dtype=np.float32)
    apex_populated = np.zeros(b, dtype=bool)

    any_shot_applied = False
    any_det_j_clamped = False
    any_svf_strain_clamped = False
    any_coupled_unobs_stage2 = False
    max_hole_frac = 0.0
    min_det_j_global = 1.0
    peak_strain_global = 1.0
    min_sv_global = 1.0
    max_sv_global = 1.0
    max_unobs_disocc = 0.0
    max_d_over_l = 0.0
    total_svf_rebuilds = 0
    max_disp_global_px = 0.0
    eff_disp_global_px = 0.0
    zero_field_fallback_frames = 0
    seen_strategies: set[str] = set()
    primary_sim: MotionSimulationResult | None = None
    shot_telemetry: list[dict[str, Any]] = []
    captured_fields: list[tuple[np.ndarray, np.ndarray]] | None = [] if capture_pixel_fields else None
    pixel_field_frame_indices: list[int] = []
    cached_ext_mattes_by_frame: list[list[AlphaROI] | None] | None = (
        [None] * b if (compute_latent_mask and bg_lock_mode != "off" and not has_ext_person) else None
    )
    use_residual = warp_mode == "residual"

    def _yield_passthrough_span(st_p: int, en_p: int) -> Any:
        if _stream_ctx is None:
            return
        for lt_p in range(int(en_p - st_p)):
            f_p = int(st_p + lt_p)
            fr_p = arr[f_p]
            _stream_ctx.prepare_frame(f_p, fr_p)
            yield _stream_ctx.emit_frame(f_p, fr_p)

    for s_idx, shot in enumerate(track.shots):
        st, en = shot.start, shot.end
        n = shot.length
        if _stream_ctx is not None:
            if st < 0 or en > b or st > en or st < _stream_ctx.next_frame:
                raise ValueError(
                    f"Invalid or overlapping streaming shot bounds [{st}, {en}) at "
                    f"next_frame={_stream_ctx.next_frame} (num_frames={b})."
                )
            if st > _stream_ctx.next_frame:
                yield from _yield_passthrough_span(_stream_ctx.next_frame, st)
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
            if _stream_ctx is not None:
                yield from _yield_passthrough_span(st, en)
            continue

        # Per-shot semantic advisor isolation (armor/non-living veto applies ONLY to this shot!)
        sh_allow, sh_veto, sh_cond, sh_strength, sh_cautious_occ = _resolve_shot_advice(
            s_idx, base_condition, float(warp_strength), eff_advice
        )
        if not sh_allow:
            shot_telemetry.append(
                {
                    "shot": s_idx,
                    "start": st,
                    "end": en,
                    "applied": False,
                    "reason": f"SKIPPED_BY_ADVISOR: {sh_veto}",
                }
            )
            if _stream_ctx is not None:
                yield from _yield_passthrough_span(st, en)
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
            if _stream_ctx is not None:
                yield from _yield_passthrough_span(st, en)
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
        for p_shot in person_tracks:
            p_tid = _canonical_track_id(p_shot)
            if p_tid >= 0 and p_tid in per_track_map:
                p_vol, p_raw_cond = per_track_map[p_tid]
            elif p_tid < 0 and per_track_map:
                shot_persons_tel.append(
                    {
                        "track_id": p_tid,
                        "volume_ml": 0.0,
                        "condition": sh_cond,
                        "applied": False,
                        "reason": "SKIPPED_MISSING_CANONICAL_TRACK_ID",
                        "max_disp_px": 0.0,
                        "deadband_px": 0.0,
                        "tracker_noise_px": round(float(p_shot.tracker_noise_px), 3),
                        "bg_lock_applied": False,
                    }
                )
                continue
            else:
                p_vol, p_raw_cond = (volume_ml, sh_cond)
            _, _, p_cond, _, _ = _resolve_shot_advice(s_idx, p_raw_cond, sh_strength, eff_advice)
            if float(p_vol) <= 0.0:
                shot_persons_tel.append(
                    {
                        "track_id": p_tid,
                        "volume_ml": 0.0,
                        "condition": p_cond,
                        "applied": False,
                        "reason": "SKIPPED_ZERO_VOLUME",
                        "max_disp_px": 0.0,
                        "deadband_px": 0.0,
                        "tracker_noise_px": round(float(p_shot.tracker_noise_px), 3),
                        "bg_lock_applied": False,
                    }
                )
                continue

            if (
                motion_override is not None
                and len(track.shots) == 1
                and not multi_in_shot
                and p_tid not in per_track_map
                and motion_override.frames >= n
            ):
                sim = _enforce_advisor_on_sim(motion_override, p_cond, shot=p_shot, fps=fps)
                sim_vol_raw = getattr(sim, "volume_ml", None)
                if sim_vol_raw is not None:
                    sim_vol_f = float(sim_vol_raw)
                    if math.isfinite(sim_vol_f) and sim_vol_f > 0.0:
                        p_vol = sim_vol_f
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
                        fps=float(track.fps),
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
                cautious_occlusion=sh_cautious_occ,
            )
            eff_w_track = (
                p_shot.w_track_no_matte
                if (
                    bg_lock_mode == "off"
                    and getattr(p_shot, "w_track_no_matte", None) is not None
                    and len(p_shot.w_track_no_matte) == n
                )
                else p_shot.w_track
            )
            hard_zero = (
                (eff_w_track <= 1e-6)
                | (p_shot.w_yaw <= 1e-6)
                | (p_shot.w_visible <= 1e-6)
                | (w_occ <= 1e-6)
                | (p_shot.w_pose <= 1e-6)
            )
            w_raw = eff_w_track * p_shot.w_yaw * p_shot.w_visible * w_occ * p_shot.w_pose
            w_smooth = _smooth_shot_weights_preserving_hard_zeros(w_raw, hard_zero)

            ppm = float(p_shot.px_per_mm)
            x_scale = compute_frontal_x_scale(p_shot)

            # Pure AlphaROI background lock (ZERO GrabCut, ZERO YCrCb, ZERO GMM, ZERO RNG!)
            if bg_lock_mode == "off":
                mattes_list = []
                use_bg_lock = False
            elif has_ext_person and supplied_track:
                if ext_person_stream is not None:
                    mattes_list = _LazyOverrideMattes(p_shot, ext_person_stream, st)
                else:
                    mattes_list = _attach_override_person_mask(p_shot, ext_person_full[st:en])
                use_bg_lock = True
            else:
                mattes_list = p_shot.person_mattes
                use_bg_lock = bool(
                    bg_lock_mode != "off"
                    and (p_shot.matte_active or (len(mattes_list) == n and any(m is not None for m in mattes_list)))
                )

            is_stepped_plan = bool(p_shot.cadence_mode == "stepped_foreground" and len(p_shot.fg_hold_mask) == n)
            shot_side_weights: list[dict[str, float]] = []
            shot_tilt_rads: list[float] = []
            shot_m_uv: list[np.ndarray] = []

            def _build_plan_deltas(
                apply_obs_sub: bool,
            ) -> tuple[
                list[tuple[dict[str, tuple[float, float, float]], dict[str, tuple[float, float, float]]]],
                list[tuple[dict[str, tuple[float, float, float]], dict[str, tuple[float, float, float]]]] | None,
                float,
            ]:
                deltas_3d: list[
                    tuple[dict[str, tuple[float, float, float]], dict[str, tuple[float, float, float]]]
                ] = []
                deltas_unit: list[
                    tuple[dict[str, tuple[float, float, float]], dict[str, tuple[float, float, float]]]
                ] | None = [] if is_stepped_plan else None
                max_px = 0.0
                plan_state_kind: str | None = None
                plan_unit_d: (
                    tuple[dict[str, tuple[float, float, float]], dict[str, tuple[float, float, float]]] | None
                ) = None
                plan_sw_map: dict[str, float] | None = None

                for lt in range(n):
                    sw_map = shot_side_weights[lt]
                    M_uv = shot_m_uv[lt]
                    wf = float(w_smooth[lt]) * sh_strength

                    obs_sub_mm = 0.0
                    if apply_obs_sub:
                        obs_scale = min(0.7, 0.7 * float(p_shot.observed_conf[lt]))
                        obs_sub_mm = (obs_scale * float(p_shot.observed_rel_y_px[lt])) / max(ppm, 1e-6)

                    unit_L = _build_side_disp_3d_mm(
                        sim.displacements_L[lt], use_residual=apply_obs_sub, obs_sub_mm=obs_sub_mm
                    )
                    unit_R = _build_side_disp_3d_mm(
                        sim.displacements_R[lt], use_residual=apply_obs_sub, obs_sub_mm=obs_sub_mm
                    )
                    disp_L = _scale_disp_3d_mm(unit_L, wf)
                    disp_R = _scale_disp_3d_mm(unit_R, wf)

                    frame_raw_peak_px = max(
                        _projected_peak_px(disp_L, M_uv, ppm),
                        _projected_peak_px(disp_R, M_uv, ppm),
                    )

                    if is_stepped_plan:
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
                                plan_unit_d = (unit_L, unit_R)
                                plan_sw_map = sw_map
                                resolved_peak_px = frame_raw_peak_px
                        elif plan_state_kind == "zero":
                            resolved_peak_px = 0.0
                        elif plan_state_kind == "active" and plan_unit_d is not None and plan_sw_map is not None:
                            if hz_or_tiny:
                                resolved_peak_px = 0.0
                            else:
                                hold_peak_px = max(
                                    _projected_peak_px(plan_unit_d[0], M_uv, ppm, wf),
                                    _projected_peak_px(plan_unit_d[1], M_uv, ppm, wf),
                                )
                                resolved_peak_px = 0.0 if hold_peak_px < 0.05 else hold_peak_px
                        else:
                            resolved_peak_px = 0.0 if (hz_or_tiny or frame_raw_peak_px < 0.05) else frame_raw_peak_px
                        if resolved_peak_px > max_px:
                            max_px = resolved_peak_px
                    elif frame_raw_peak_px > max_px:
                        max_px = frame_raw_peak_px
                    deltas_3d.append((disp_L, disp_R))
                    if deltas_unit is not None:
                        deltas_unit.append((unit_L, unit_R))
                return (deltas_3d, deltas_unit, max_px)

            for lt in range(n):
                yaw_t = float(p_shot.yaw_rad[lt])
                tilt_t = _tilt_rad_for_yaw(p_shot.chest_tilt_deg, yaw_t)
                shot_tilt_rads.append(tilt_t)
                shot_side_weights.append(
                    _side_visibility_weights_for_yaw(yaw_t, x_scale=x_scale, tilt_rad=tilt_t)
                )
                shot_m_uv.append(rotation_matrix_3d(yaw_t, tilt_t)[:2, :])

            # Gate static deadband strictly on pure physics displacement BEFORE applying obs_sub_mm residual
            # subtraction so stationary clips with optical-flow jitter never bypass SKIPPED_STATIC_DEADBAND!
            deadband_px = max(1.25 * float(h) / 768.0, 3.0 * float(p_shot.tracker_noise_px))
            shot_deltas_3d, shot_deltas_unit, phys_shot_max_px = _build_plan_deltas(False)
            if phys_shot_max_px < deadband_px:
                shot_persons_tel.append(
                    {
                        "track_id": p_tid,
                        "volume_ml": round(float(p_vol), 2),
                        "condition": p_cond,
                        "applied": False,
                        "reason": "SKIPPED_STATIC_DEADBAND",
                        "max_disp_px": round(phys_shot_max_px, 3),
                        "deadband_px": round(deadband_px, 3),
                        "tracker_noise_px": round(float(p_shot.tracker_noise_px), 3),
                        "bg_lock_applied": False,
                    }
                )
                continue

            if use_residual:
                shot_deltas_3d, shot_deltas_unit, shot_max_px = _build_plan_deltas(True)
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
                        }
                    )
                    continue
            else:
                shot_max_px = phys_shot_max_px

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
                    "sh_strength": sh_strength,
                    "tilt_rads": shot_tilt_rads,
                    "ppm": ppm,
                    "x_scale": x_scale,
                    "deltas": shot_deltas_3d,
                    "deltas_unit": shot_deltas_unit,
                    "side_weights": shot_side_weights,
                    "shot_max_px": shot_max_px,
                    "deadband_px": deadband_px,
                    "svf_cache": _TrackingSVFCache(),
                    "det_j_clamped": False,
                    "svf_strain_clamped": False,
                    "min_det_j": 1.0,
                    "peak_strain_ratio": 1.0,
                    "min_singular_value": 1.0,
                    "max_singular_value": 1.0,
                    "max_unobserved_disocc": 0.0,
                    "max_d_over_l": 0.0,
                    "eff_disp_px": 0.0,
                    "max_hole": 0.0,
                    "use_bg_lock": use_bg_lock,
                    "mattes": mattes_list,
                    "bg_lock_frames": 0,
                    "bg_lock_skipped_matte": 0,
                    "warped_frames": 0,
                    "last_active_state": None,
                    "last_render_dbg": None,
                    "reused_hold_frames": 0,
                }
            )

        # Stage B: per-shot clean plate + unified all-yaw SVF rendering with back-to-front ROI composition
        if active_plans:
            primary_tid_for_shot = min((int(pl["p_tid"]) for pl in active_plans), default=-1)
            if _stream_ctx is not None:
                if dbg_out is None and render_debug:
                    dbg_out = _stream_ctx.dbg_sink
                if out_buf is None:
                    out_buf = _stream_ctx.out_sink
                if comp_masks is None:
                    comp_masks = (
                        _stream_ctx.comp_sink
                        if return_bust_mask and _stream_ctx.comp_sink is not None
                        else np.zeros((0, 0, 0), dtype=np.uint8)
                    )
                if latent_masks is None:
                    latent_masks = np.zeros((0, 0, 0), dtype=np.float32)
            else:
                if render_debug and dbg_out is None:
                    # Allocate final debug buffer directly and reuse a single-frame uint8 scratch (saves ~506 MiB on 1080p!)
                    dbg_out = arr.copy()
                    if not use_u8_compact:
                        dbg_frame_u8 = np.empty((h, w, 3), dtype=np.uint8)
                if out_buf is None:
                    out_buf = arr if can_in_place else np.array(arr, copy=True, order="C")
                if comp_masks is None:
                    comp_masks = (
                        np.zeros((b, h, w), dtype=np.uint8 if use_u8_compact else np.float32)
                        if return_bust_mask
                        else np.zeros((0, 0, 0), dtype=np.uint8 if use_u8_compact else np.float32)
                    )
                if latent_masks is None:
                    latent_masks = (
                        np.zeros((b, h, w), dtype=np.uint8 if use_u8_compact else np.float32)
                        if compute_latent_mask
                        else np.zeros((0, 0, 0), dtype=np.uint8 if use_u8_compact else np.float32)
                    )

            # Per-shot cache for evaluate_matte_health so clean-plate & render loops never evaluate the same frame twice
            matte_health_cache: dict[tuple[int, int, int], bool] = {}

            def _matte_healthy_cached(p_sh_obj: ShotTrack, matte_obj: Any, lt_idx: int) -> bool:
                if matte_obj is None:
                    return False
                key = (id(p_sh_obj), id(matte_obj), int(lt_idx))
                res_c = matte_health_cache.get(key)
                if res_c is not None:
                    return res_c
                k_xy_c, k_cf_c = _pose_dict_to_coco17(
                    p_sh_obj.pose_per_frame[lt_idx] if lt_idx < len(p_sh_obj.pose_per_frame) else None
                )
                ok_c, _, _ = evaluate_matte_health(matte_obj, k_xy_c, k_cf_c, frame_hw=(h, w))
                ok_b = bool(ok_c)
                matte_health_cache[key] = ok_b
                return ok_b

            # Record per-frame cached external mattes for post-temporal-grouping native latent_mask exclusion
            if cached_ext_mattes_by_frame is not None:
                shot_has_ext_plan_matte = any(
                    m is not None and bool(getattr(m, "is_external", False))
                    for pl in active_plans
                    for m in pl["mattes"]
                )
                shot_has_int_plan_matte = any(
                    m is not None and not bool(getattr(m, "is_external", False))
                    for pl in active_plans
                    for m in pl["mattes"]
                )
                if bg_lock_mode == "external_only" or shot_has_ext_plan_matte:
                    for lt_e in range(n):
                        f_e = st + lt_e
                        ext_m_f: list[AlphaROI] = []
                        seen_ext_ids: set[int] = set()
                        has_int_f = False
                        for pl in active_plans:
                            m_e = pl["mattes"][lt_e] if lt_e < len(pl["mattes"]) else None
                            if m_e is None:
                                continue
                            if bool(getattr(m_e, "is_external", False)):
                                if id(m_e) not in seen_ext_ids:
                                    seen_ext_ids.add(id(m_e))
                                    ext_m_f.append(m_e)
                            else:
                                has_int_f = True
                        if ext_m_f and not has_int_f:
                            cached_ext_mattes_by_frame[f_e] = ext_m_f
                        elif bg_lock_mode == "external_only" or (
                            shot_has_ext_plan_matte and not shot_has_int_plan_matte and not has_int_f
                        ):
                            cached_ext_mattes_by_frame[f_e] = []

            # Build compact Tier-1 temporal clean plate ONCE per shot when camera motion is known & internal mattes are used
            shot_clean_plate: ShotCleanPlate | None = None
            shot_cam_known = (n <= 1) or bool(getattr(shot, "cam_motion_known", False))
            if bg_lock_mode == "auto" and not has_ext_person and n >= 2 and shot_cam_known:
                has_internal_matte = any(
                    bool(pl["use_bg_lock"])
                    and any(
                        m is not None and not bool(getattr(m, "is_external", False))
                        for m in pl["mattes"]
                    )
                    for pl in active_plans
                )
                if has_internal_matte:
                    ux0, uy0, ux1, uy1 = w, h, 0, 0
                    for pl in active_plans:
                        p_sh = pl["p_shot"]
                        p_ppm = float(pl["ppm"])
                        p_hz = pl["hard_zero"]
                        p_ws = pl["w_smooth"]
                        for lt_b in range(n):
                            # Restrict clean-plate roi_xyxy union strictly to active non-hard-zero frames
                            if bool(p_hz[lt_b]) or float(p_ws[lt_b]) < 1e-3:
                                continue
                            yaw_b = float(p_sh.yaw_rad[lt_b])
                            tilt_b = float(pl["tilt_rads"][lt_b])
                            sw_b = pl["side_weights"][lt_b]
                            ox_b, oy_b = _thorax_origin_from_anchor(
                                float(p_sh.anchor_x_px[lt_b]),
                                float(p_sh.anchor_y_px[lt_b]),
                                p_sh.anchor_type,
                                canon_rest_L,
                                canon_rest_R,
                                sw_b,
                                yaw_b,
                                tilt_b,
                                p_ppm,
                                x_scale=pl["x_scale"],
                            )
                            ux0 = min(ux0, int(math.floor(ox_b - 245.0 * p_ppm)) - 48)
                            uy0 = min(uy0, int(math.floor(oy_b - 165.0 * p_ppm)) - 48)
                            ux1 = max(ux1, int(math.ceil(ox_b + 245.0 * p_ppm)) + 48)
                            uy1 = max(uy1, int(math.ceil(oy_b + 165.0 * p_ppm)) + 48)
                    rx0_p = max(0, min(w, ux0))
                    ry0_p = max(0, min(h, uy0))
                    rx1_p = max(rx0_p, min(w, ux1))
                    ry1_p = max(ry0_p, min(h, uy1))
                    if (rx1_p - rx0_p) >= 8 and (ry1_p - ry0_p) >= 8:
                        active_plan_shot_ids = {id(pl["p_shot"]) for pl in active_plans}
                        active_plan_tids = {int(pl["p_tid"]) for pl in active_plans if int(pl["p_tid"]) >= 0}
                        seen_sub_ids: set[int] = set(active_plan_shot_ids)
                        seen_bystander_tids: set[int] = set(active_plan_tids)
                        bystander_subs: list[tuple[ShotTrack, tuple[int, int, int]]] = []
                        for sub in shot.sub_tracks:
                            sub_tid = _canonical_track_id(sub)
                            if id(sub) in seen_sub_ids or (sub_tid >= 0 and sub_tid in seen_bystander_tids):
                                continue
                            seen_sub_ids.add(id(sub))
                            if sub_tid >= 0:
                                seen_bystander_tids.add(sub_tid)
                            bystander_subs.append((sub, _resolve_track_bounds(sub, shot)))
                        pre_shot_match: ShotTrack | None = (
                            pre_track.shots[s_idx]
                            if (
                                not did_retrack
                                and pre_track is not None
                                and s_idx < len(pre_track.shots)
                                and (pre_track.shots[s_idx].start, pre_track.shots[s_idx].end) == (st, en)
                            )
                            else None
                        )
                        if pre_shot_match is not None:
                            for pre_sub in pre_shot_match.sub_tracks:
                                pre_tid = _canonical_track_id(pre_sub)
                                if id(pre_sub) in seen_sub_ids or (pre_tid >= 0 and pre_tid in seen_bystander_tids):
                                    continue
                                seen_sub_ids.add(id(pre_sub))
                                if pre_tid >= 0:
                                    seen_bystander_tids.add(pre_tid)
                                bystander_subs.append((pre_sub, _resolve_track_bounds(pre_sub, shot)))

                        all_boxes_map: dict[int, list[tuple[int, float, float, float, float]]] = {}
                        seen_box_keys: set[tuple[int, int]] = set()

                        def _merge_boxes_src(src_map: Any) -> None:
                            if not isinstance(src_map, dict):
                                return
                            for gf_k, b_list in src_map.items():
                                try:
                                    gf_i = int(gf_k)
                                except (TypeError, ValueError):
                                    continue
                                if not (st <= gf_i < en) or not b_list:
                                    continue
                                for entry in b_list:
                                    if not isinstance(entry, (tuple, list)) or len(entry) != 5:
                                        continue
                                    try:
                                        cid_i = int(entry[0])
                                        bx0_f = float(entry[1])
                                        by0_f = float(entry[2])
                                        bx1_f = float(entry[3])
                                        by1_f = float(entry[4])
                                    except (TypeError, ValueError):
                                        continue
                                    key = (gf_i, cid_i)
                                    if key in seen_box_keys:
                                        continue
                                    seen_box_keys.add(key)
                                    all_boxes_map.setdefault(gf_i, []).append(
                                        (cid_i, bx0_f, by0_f, bx1_f, by1_f)
                                    )

                        _merge_boxes_src(getattr(shot, "all_people_boxes_by_frame", None))
                        for pl in active_plans:
                            _merge_boxes_src(getattr(pl["p_shot"], "all_people_boxes_by_frame", None))
                        for sub, _ in bystander_subs:
                            _merge_boxes_src(getattr(sub, "all_people_boxes_by_frame", None))
                        if pre_shot_match is not None:
                            _merge_boxes_src(getattr(pre_shot_match, "all_people_boxes_by_frame", None))

                        shot_person_count = int(getattr(shot, "person_count", 1) or 1)
                        tier1_unrepresented_people = (
                            shot_person_count > 1
                            and (not all_boxes_map)
                            and (len(active_plans) + len(bystander_subs)) < shot_person_count
                        )
                        if not tier1_unrepresented_people:
                            check_parent_shot = id(shot) not in active_plan_shot_ids
                            comb_mattes: list[Any] = []
                            valid_frames: list[bool] = [True] * n
                            box_mask_16 = np.ones((16, 16), dtype=np.float32)
                            for lt_m in range(n):
                                gf_m = st + lt_m
                                m_list: list[Any] = []
                                seen_m_ids: set[int] = set()
                                covered_tids: set[int] = set()
                                uncanonical_covered = 0
                                frame_ok = True

                                sh_collapsed = lt_m < len(shot.matte_collapse_flags) and bool(shot.matte_collapse_flags[lt_m])
                                if sh_collapsed:
                                    frame_ok = False

                                for pl in active_plans:
                                    p_sh = pl["p_shot"]
                                    pl_collapsed = lt_m < len(p_sh.matte_collapse_flags) and bool(p_sh.matte_collapse_flags[lt_m])
                                    if pl_collapsed:
                                        frame_ok = False
                                    if lt_m < len(p_sh.w_track) and float(p_sh.w_track[lt_m]) <= 1e-6:
                                        frame_ok = False
                                    m_pl = pl["mattes"][lt_m] if lt_m < len(pl["mattes"]) else None
                                    if m_pl is None:
                                        frame_ok = False
                                    else:
                                        if not _matte_healthy_cached(p_sh, m_pl, lt_m):
                                            frame_ok = False
                                        elif not pl_collapsed:
                                            pl_tid = int(pl["p_tid"])
                                            if pl_tid >= 0:
                                                covered_tids.add(pl_tid)
                                            elif id(m_pl) not in seen_m_ids:
                                                uncanonical_covered += 1
                                        if id(m_pl) not in seen_m_ids:
                                            seen_m_ids.add(id(m_pl))
                                            m_list.append(m_pl)

                                if check_parent_shot:
                                    m_sh = shot.person_mattes[lt_m] if lt_m < len(shot.person_mattes) else None
                                    if m_sh is not None:
                                        if not _matte_healthy_cached(shot, m_sh, lt_m):
                                            frame_ok = False
                                        elif not sh_collapsed:
                                            sh_tid = _canonical_track_id(shot)
                                            if sh_tid >= 0:
                                                covered_tids.add(sh_tid)
                                            elif (not shot.sub_tracks) and (id(m_sh) not in seen_m_ids):
                                                uncanonical_covered += 1
                                        if id(m_sh) not in seen_m_ids:
                                            seen_m_ids.add(id(m_sh))
                                            m_list.append(m_sh)
                                    elif (not shot.sub_tracks) or len(shot.person_mattes) > 0:
                                        if lt_m < len(shot.w_track) and float(shot.w_track[lt_m]) > 1e-6:
                                            frame_ok = False

                                for sub, (sub_base_st, sub_lo, sub_hi) in bystander_subs:
                                    if sub_hi > sub_lo and not (sub_lo <= gf_m < sub_hi):
                                        continue
                                    sub_lt = gf_m - sub_base_st
                                    if sub_lt < 0:
                                        continue
                                    sub_collapsed = sub_lt < len(sub.matte_collapse_flags) and bool(sub.matte_collapse_flags[sub_lt])
                                    if sub_collapsed:
                                        frame_ok = False
                                    sub_w = float(sub.w_track[sub_lt]) if sub_lt < len(sub.w_track) else 0.0
                                    m_sub = sub.person_mattes[sub_lt] if sub_lt < len(sub.person_mattes) else None
                                    if m_sub is not None:
                                        if not _matte_healthy_cached(sub, m_sub, sub_lt):
                                            frame_ok = False
                                        elif not sub_collapsed:
                                            sub_tid = _canonical_track_id(sub)
                                            if sub_tid >= 0:
                                                covered_tids.add(sub_tid)
                                            elif id(m_sub) not in seen_m_ids:
                                                uncanonical_covered += 1
                                        if id(m_sub) not in seen_m_ids:
                                            seen_m_ids.add(id(m_sub))
                                            m_list.append(m_sub)
                                    elif sub_w > 1e-6:
                                        frame_ok = False

                                for cid_b, bx0, by0, bx1, by1 in all_boxes_map.get(gf_m, ()):
                                    cid_i = int(cid_b)
                                    if cid_i in covered_tids:
                                        continue
                                    if not (
                                        math.isfinite(bx0)
                                        and math.isfinite(by0)
                                        and math.isfinite(bx1)
                                        and math.isfinite(by1)
                                    ):
                                        frame_ok = False
                                        continue
                                    if not (bx1 > bx0 and by1 > by0):
                                        continue
                                    bw = float(bx1) - float(bx0)
                                    bh = float(by1) - float(by0)
                                    pad = max(16, int(round(0.15 * max(bw, bh))))
                                    ex0 = max(0, int(math.floor(float(bx0))) - pad)
                                    ey0 = max(0, int(math.floor(float(by0))) - pad)
                                    ex1 = min(w, int(math.ceil(float(bx1))) + pad)
                                    ey1 = min(h, int(math.ceil(float(by1))) + pad)
                                    if ex1 > ex0 and ey1 > ey0:
                                        m_list.append(
                                            AlphaROI(
                                                x0=ex0,
                                                y0=ey0,
                                                x1=ex1,
                                                y1=ey1,
                                                mask_f32=box_mask_16,
                                            )
                                        )
                                        covered_tids.add(cid_i)

                                covered_canonical = sum(1 for tid_c in covered_tids if tid_c >= 0)
                                if shot_person_count > 1 and (covered_canonical + uncanonical_covered) < shot_person_count:
                                    frame_ok = False

                                if not m_list:
                                    frame_ok = False
                                    comb_mattes.append(None)
                                else:
                                    comb_mattes.append(m_list)
                                valid_frames[lt_m] = frame_ok

                            cam_dx_arg = (
                                shot.cam_cum_dx
                                if len(shot.cam_cum_dx) == n
                                else (
                                    active_plans[0]["p_shot"].cam_cum_dx
                                    if len(active_plans[0]["p_shot"].cam_cum_dx) == n
                                    else None
                                )
                            )
                            cam_dy_arg = (
                                shot.cam_cum_dy
                                if len(shot.cam_cum_dy) == n
                                else (
                                    active_plans[0]["p_shot"].cam_cum_dy
                                    if len(active_plans[0]["p_shot"].cam_cum_dy) == n
                                    else None
                                )
                            )
                            if _stream_ctx is not None:
                                frames_for_plate: Any = _stream_ctx.prepare_clean_plate_frames(
                                    st,
                                    en,
                                    comb_mattes,
                                    valid_frames,
                                    cam_dx_arg,
                                    cam_dy_arg,
                                    (rx0_p, ry0_p, rx1_p, ry1_p),
                                )
                            else:
                                frames_for_plate = arr[st:en]
                            shot_clean_plate = build_shot_clean_plate(
                                frames_for_plate,
                                comb_mattes,
                                cam_cum_dx=cam_dx_arg,
                                cam_cum_dy=cam_dy_arg,
                                valid_frames=valid_frames,
                                roi_xyxy=(rx0_p, ry0_p, rx1_p, ry1_p),
                            )
                            if _stream_ctx is not None:
                                frames_for_plate = None
                                _trim_process_heap()

            shot_primary_side: str | None = None
            for lt in range(n):
                f = st + lt
                frame_src = arr[f]
                if _stream_ctx is not None:
                    _stream_ctx.prepare_frame(f, frame_src)
                occ_src = eff_occ_full[f] if eff_occ_patches is None else None
                occ_patch_f = eff_occ_patches[f] if eff_occ_patches is not None else None
                frame_parts: list[
                    tuple[
                        dict[str, Any],
                        float,
                        float,
                        float,
                        float,
                        dict[str, float],
                        tuple[int, int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
                        AlphaROI | None,
                        AlphaROI | None,
                        bool,
                        str | None,
                    ]
                ] = []

                for pl in active_plans:
                    p_shot = pl["p_shot"]
                    ppm = pl["ppm"]
                    yaw_t = float(p_shot.yaw_rad[lt])
                    tilt_t = float(pl["tilt_rads"][lt])
                    cur_sw_map = pl["side_weights"][lt]
                    disp_L_lt, disp_R_lt = pl["deltas"][lt]
                    is_primary_track = int(pl["p_tid"]) == primary_tid_for_shot

                    ox, oy = _thorax_origin_from_anchor(
                        float(p_shot.anchor_x_px[lt]),
                        float(p_shot.anchor_y_px[lt]),
                        p_shot.anchor_type,
                        canon_rest_L,
                        canon_rest_R,
                        cur_sw_map,
                        yaw_t,
                        tilt_t,
                        ppm,
                        x_scale=pl["x_scale"],
                    )
                    frame_primary_side: str | None = None
                    if is_primary_track:
                        shot_primary_side = select_primary_n3_side(
                            canon_rest_L,
                            canon_rest_R,
                            cur_sw_map,
                            yaw_t,
                            x_scale=pl["x_scale"],
                            tilt_rad=tilt_t,
                            preferred_side=shot_primary_side,
                        )
                        frame_primary_side = shot_primary_side
                        if not apex_populated[f]:
                            apx, apy = project_primary_n3_lobe_xy(
                                ox,
                                oy,
                                canon_rest_L,
                                canon_rest_R,
                                cur_sw_map,
                                yaw_t,
                                tilt_t,
                                ppm,
                                x_scale=pl["x_scale"],
                                preferred_side=frame_primary_side,
                            )
                            apex_x_series[f] = float(apx)
                            apex_y_series[f] = float(apy)
                            apex_populated[f] = True

                    is_stepped_shot = bool(p_shot.cadence_mode == "stepped_foreground" and len(p_shot.fg_hold_mask) == n)
                    is_hold_f = bool(is_stepped_shot and p_shot.fg_hold_mask[lt])
                    pl["last_render_dbg"] = None

                    if is_stepped_shot and not is_hold_f:
                        pl["last_active_state"] = {"kind": "zero"}
                    elif is_hold_f:
                        st_prev = pl["last_active_state"]
                        if st_prev is not None and st_prev["kind"] == "zero":
                            continue

                    wf_cur = float(pl["w_smooth"][lt]) * float(pl["sh_strength"])
                    st_prev_act = pl["last_active_state"]
                    use_cached_hold = bool(is_hold_f and st_prev_act is not None and st_prev_act["kind"] == "active")
                    yaw_warp = yaw_t
                    tilt_warp = tilt_t
                    sw_warp = cur_sw_map
                    wf_eff = wf_cur
                    if use_cached_hold:
                        assert st_prev_act is not None
                        unit_L_prev, unit_R_prev = st_prev_act["unit_d"]
                        prev_wf = float(st_prev_act["wf"])
                        # Hold (wf_cur, yaw_t, tilt_t) from the preceding active frame on normal 2s/3s holds
                        # to eliminate anime shimmer while still honoring intentional fade-outs (> 5% drop).
                        if abs(wf_cur - prev_wf) <= 0.05 * max(prev_wf, 1e-4):
                            wf_eff = prev_wf
                        yaw_warp = float(st_prev_act["yaw_t"])
                        tilt_warp = float(st_prev_act["tilt_t"])
                        sw_warp = st_prev_act["sw_map"]
                        disp_L_lt = _scale_disp_3d_mm(unit_L_prev, wf_eff)
                        disp_R_lt = _scale_disp_3d_mm(unit_R_prev, wf_eff)

                    M_uv_lt = rotation_matrix_3d(yaw_warp, tilt_warp)[:2, :]
                    peak_frame_px = max(
                        _projected_peak_px(disp_L_lt, M_uv_lt, ppm),
                        _projected_peak_px(disp_R_lt, M_uv_lt, ppm),
                    )
                    if bool(pl["hard_zero"][lt]) or float(pl["w_smooth"][lt]) < 1e-3 or peak_frame_px < 0.05:
                        continue

                    # Enforce fail-closed matte health & per-frame provenance checks BEFORE building SVF field!
                    matte_lt = None
                    if bool(pl["use_bg_lock"]):
                        mattes_lt_list = pl["mattes"]
                        matte_lt = mattes_lt_list[lt] if lt < len(mattes_lt_list) else None
                        if bg_lock_mode == "external_only" and not has_ext_person:
                            if matte_lt is None or not bool(getattr(matte_lt, "is_external", False)):
                                pl["bg_lock_skipped_matte"] += 1
                                if is_stepped_shot and not is_hold_f:
                                    pl["last_active_state"] = {"kind": "zero"}
                                continue
                        if not _matte_healthy_cached(p_shot, matte_lt, lt) or matte_lt is None:
                            pl["bg_lock_skipped_matte"] += 1
                            if is_stepped_shot and not is_hold_f:
                                pl["last_active_state"] = {"kind": "zero"}
                            continue
                        # On held frames with internal mattes, lock matte to preceding active frame + shift
                        # (eliminates 2s/3s anime matte edge shimmer while never overriding external user masks!).
                        if (
                            use_cached_hold
                            and st_prev_act is not None
                            and not has_ext_person
                            and bg_lock_mode != "external_only"
                            and not bool(getattr(matte_lt, "is_external", False))
                        ):
                            prev_m = st_prev_act.get("matte")
                            if prev_m is not None and not bool(getattr(prev_m, "is_external", False)):
                                sh_mx = int(round(ox - float(st_prev_act["ox"])))
                                sh_my = int(round(oy - float(st_prev_act["oy"])))
                                if sh_mx == 0 and sh_my == 0:
                                    matte_lt = prev_m
                                else:
                                    matte_lt = AlphaROI(
                                        x0=int(prev_m.x0) + sh_mx,
                                        y0=int(prev_m.y0) + sh_my,
                                        x1=int(prev_m.x1) + sh_mx,
                                        y1=int(prev_m.y1) + sh_my,
                                        mask_f32=prev_m.mask_f32,
                                        is_external=False,
                                    )

                    sampled: tuple[int, int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
                    if use_cached_hold:
                        assert st_prev_act is not None
                        rc = st_prev_act["roi_cache"]
                        used_fast_rc = False
                        sampled = None
                        if rc is not None and abs(wf_eff - float(rc[10])) <= 1e-4:
                            ax0, ay0, ax1, ay1, adx_r, ady_r, asup_r, alm_r, prev_ox, prev_oy, _ = rc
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
                                    sampled = (
                                        cx0_b,
                                        cy0_b,
                                        cx1_b,
                                        cy1_b,
                                        adx_r[sy0_b:sy1_b, sx0_b:sx1_b].copy(),
                                        ady_r[sy0_b:sy1_b, sx0_b:sx1_b].copy(),
                                        asup_r[sy0_b:sy1_b, sx0_b:sx1_b].copy(),
                                        alm_r[sy0_b:sy1_b, sx0_b:sx1_b].copy() if alm_r.size > 0 else alm_r,
                                    )
                                    used_fast_rc = True
                        if not used_fast_rc:
                            svf_res = _call_build_3d_svf_field(
                                disp_L_lt,
                                disp_R_lt,
                                yaw_warp,
                                tilt_warp,
                                x_scale=pl["x_scale"],
                                cache=pl["svf_cache"],
                                compute_latent=compute_latent_mask,
                                volume_ml=pl["p_vol"],
                            )
                            svm = svf_res.svf_metrics
                            if svm.peak_strain_ratio > pl["peak_strain_ratio"]:
                                pl["peak_strain_ratio"] = float(svm.peak_strain_ratio)
                            if svm.min_singular_value < pl["min_singular_value"]:
                                pl["min_singular_value"] = float(svm.min_singular_value)
                            if svm.max_singular_value > pl["max_singular_value"]:
                                pl["max_singular_value"] = float(svm.max_singular_value)
                            if svm.d_over_l_ratio > pl["max_d_over_l"]:
                                pl["max_d_over_l"] = float(svm.d_over_l_ratio)
                            if svm.strain_clamped:
                                pl["svf_strain_clamped"] = True
                            sampled = _sample_svf_field_to_roi(
                                svf_res,
                                ox,
                                oy,
                                ppm,
                                h,
                                w,
                                compute_latent_mask=compute_latent_mask,
                            )
                        if sampled is not None:
                            pl["reused_hold_frames"] += 1
                    else:
                        svf_res = _call_build_3d_svf_field(
                            disp_L_lt,
                            disp_R_lt,
                            yaw_warp,
                            tilt_warp,
                            x_scale=pl["x_scale"],
                            cache=pl["svf_cache"],
                            compute_latent=compute_latent_mask,
                            volume_ml=pl["p_vol"],
                        )
                        svm = svf_res.svf_metrics
                        if svm.peak_strain_ratio > pl["peak_strain_ratio"]:
                            pl["peak_strain_ratio"] = float(svm.peak_strain_ratio)
                        if svm.min_singular_value < pl["min_singular_value"]:
                            pl["min_singular_value"] = float(svm.min_singular_value)
                        if svm.max_singular_value > pl["max_singular_value"]:
                            pl["max_singular_value"] = float(svm.max_singular_value)
                        if svm.d_over_l_ratio > pl["max_d_over_l"]:
                            pl["max_d_over_l"] = float(svm.d_over_l_ratio)
                        if svm.strain_clamped:
                            pl["svf_strain_clamped"] = True
                        sampled = _sample_svf_field_to_roi(
                            svf_res,
                            ox,
                            oy,
                            ppm,
                            h,
                            w,
                            compute_latent_mask=compute_latent_mask,
                        )
                        if is_stepped_shot and pl["deltas_unit"] is not None and sampled is not None:
                            bx0_c, by0_c, bx1_c, by1_c, bdx_c, bdy_c, bsup_c, blm_c = sampled
                            # `sampled` is purely the unoccluded SVF field (occlusion is applied later inside
                            # _finalize_and_remap_roi), so caching it unconditionally preserves exact parity
                            # when an active-frame occluder departs on the subsequent held frame!
                            roi_cache = (
                                bx0_c,
                                by0_c,
                                bx1_c,
                                by1_c,
                                bdx_c.copy(),
                                bdy_c.copy(),
                                bsup_c.copy(),
                                blm_c.copy() if blm_c.size > 0 else blm_c,
                                ox,
                                oy,
                                wf_eff,
                            )
                            pl["last_active_state"] = {
                                "kind": "active",
                                "unit_d": pl["deltas_unit"][lt],
                                "sw_map": sw_warp,
                                "yaw_t": yaw_warp,
                                "tilt_t": tilt_warp,
                                "wf": wf_eff,
                                "ox": ox,
                                "oy": oy,
                                "matte": matte_lt,
                                "roi_cache": roi_cache,
                            }

                    if sampled is not None:
                        ext_matte_for_part: AlphaROI | None = None
                        comp_matte_for_part: AlphaROI | None = None
                        is_unified_plate = False
                        if bool(pl["use_bg_lock"]) and matte_lt is not None:
                            # Unified all-yaw dispatch: front, 3/4, and side ALL use the exact same compositor!
                            is_unified_plate = bool(
                                bg_lock_mode == "auto"
                                and not has_ext_person
                                and not bool(getattr(matte_lt, "is_external", False))
                            )
                            if is_unified_plate:
                                comp_matte_for_part = matte_lt
                                pl["bg_lock_frames"] += 1
                            else:
                                bx0, by0, bx1, by1, bdx, bdy, bsup, blm = sampled
                                if has_ext_person:
                                    ext_frame = (
                                        ext_person_stream.frame_f32(f)
                                        if ext_person_stream is not None
                                        else ext_person_full[f]
                                    )
                                    native_roi = ext_frame[by0:by1, bx0:bx1]
                                else:
                                    native_roi = _extract_external_alpha_roi(matte_lt, bx0, by0, bx1, by1)
                                    if native_roi is not None:
                                        ext_matte_for_part = matte_lt
                                keep_fg = _call_compute_bg_lock(
                                    matte_lt,
                                    bx0,
                                    by0,
                                    bx1,
                                    by1,
                                    yaw_warp,
                                    dx_roi=bdx,
                                    dy_roi=bdy,
                                    native_mask_roi=native_roi,
                                    px_per_mm=ppm,
                                    max_disp_px=peak_frame_px,
                                )
                                bdx = bdx * keep_fg
                                bdy = bdy * keep_fg
                                pl["bg_lock_frames"] += 1
                                sampled = (bx0, by0, bx1, by1, bdx, bdy, bsup, blm)
                        pl["last_render_dbg"] = (disp_L_lt, disp_R_lt, sw_warp)
                        pl["warped_frames"] += 1
                        frame_parts.append(
                            (
                                pl,
                                ox,
                                oy,
                                yaw_t,
                                tilt_t,
                                cur_sw_map,
                                sampled,
                                ext_matte_for_part,
                                comp_matte_for_part,
                                is_unified_plate,
                                frame_primary_side,
                            )
                        )

                if not frame_parts:
                    if _stream_ctx is not None:
                        yield _stream_ctx.emit_frame(f, frame_src)
                    continue

                # Partition active person ROIs into disjoint connected components so separated adults clamp independently.
                n_fp = len(frame_parts)
                if n_fp == 1:
                    components = [frame_parts]
                else:
                    visited_fp = [False] * n_fp
                    components = []
                    for i_fp in range(n_fp):
                        if visited_fp[i_fp]:
                            continue
                        stack_fp = [i_fp]
                        visited_fp[i_fp] = True
                        comp_idx: list[int] = []
                        while stack_fp:
                            cur_fp = stack_fp.pop()
                            comp_idx.append(cur_fp)
                            cb_x0, cb_y0, cb_x1, cb_y1 = frame_parts[cur_fp][6][:4]
                            for j_fp in range(n_fp):
                                if visited_fp[j_fp]:
                                    continue
                                jb_x0, jb_y0, jb_x1, jb_y1 = frame_parts[j_fp][6][:4]
                                if max(cb_x0, jb_x0) < min(cb_x1, jb_x1) and max(cb_y0, jb_y0) < min(cb_y1, jb_y1):
                                    visited_fp[j_fp] = True
                                    stack_fp.append(j_fp)
                        comp_idx.sort()
                        components.append([frame_parts[idx] for idx in comp_idx])

                # Snapshot source once if multiple parts write into an in-place buffer whose read margins may touch.
                has_multi_parts = (len(components) > 1) or any(len(c) > 1 for c in components)
                frame_src_comp = arr[f].copy() if (can_in_place and has_multi_parts) else frame_src
                base_in_place_src = bool(frame_src_comp is out_buf[f])
                frame_eff_d_max = 0.0
                frame_min_j_min = 1.0
                frame_sdy_fallback: float | None = None
                frame_n3_resolved = False
                comp_fields: list[tuple[int, int, int, int, tuple[np.ndarray, np.ndarray]]] = []

                for comp_parts in components:
                    # Back-to-front multi-person compositing: sort ascending by px_per_mm (farther/smaller first,
                    # nearer/larger last) and pass overlapping nearer persons' mattes as explicit occluders.
                    # When overlapping nearer persons lack a matte (e.g. bg_lock_mode='off'), fall back cleanly
                    # to accumulating/summing overlapping displacement fields into one diffeomorphic remap!
                    ordered_parts = (
                        sorted(comp_parts, key=lambda fp: (float(fp[0]["ppm"]), int(fp[0]["p_tid"])))
                        if len(comp_parts) > 1
                        else comp_parts
                    )
                    n_ord = len(ordered_parts)

                    def _resolve_part_matte(fp_item: Any) -> AlphaROI | None:
                        m_item = fp_item[8] if fp_item[8] is not None else fp_item[7]
                        if m_item is None and bool(fp_item[0]["use_bg_lock"]):
                            ml_item = fp_item[0]["mattes"]
                            if lt < len(ml_item):
                                m_item = ml_item[lt]
                        return m_item

                    use_summed_unmatted = False
                    if n_ord > 1:
                        for i_o in range(n_ord - 1):
                            ix0_o, iy0_o, ix1_o, iy1_o = ordered_parts[i_o][6][:4]
                            for j_o in range(i_o + 1, n_ord):
                                jx0_o, jy0_o, jx1_o, jy1_o = ordered_parts[j_o][6][:4]
                                if max(ix0_o, jx0_o) < min(ix1_o, jx1_o) and max(iy0_o, jy0_o) < min(iy1_o, jy1_o):
                                    if _resolve_part_matte(ordered_parts[j_o]) is None:
                                        use_summed_unmatted = True
                                        break
                            if use_summed_unmatted:
                                break

                    if use_summed_unmatted:
                        ux0 = min(fp_o[6][0] for fp_o in ordered_parts)
                        uy0 = min(fp_o[6][1] for fp_o in ordered_parts)
                        ux1 = max(fp_o[6][2] for fp_o in ordered_parts)
                        uy1 = max(fp_o[6][3] for fp_o in ordered_parts)
                        uh, uw = uy1 - uy0, ux1 - ux0
                        dx_sum = np.zeros((uh, uw), dtype=np.float32)
                        dy_sum = np.zeros((uh, uw), dtype=np.float32)
                        cm_union = np.zeros((uh, uw), dtype=np.float32)
                        lm_union = (
                            np.zeros((uh, uw), dtype=np.float32)
                            if compute_latent_mask
                            else np.zeros((0, 0), dtype=np.float32)
                        )
                        ext_union_roi: np.ndarray | None = None
                        has_ext_occ_u = False
                        ppm_u = 0.0
                        for fp_o in ordered_parts:
                            pl_o = fp_o[0]
                            ext_m_o = fp_o[7]
                            is_uni_o = fp_o[9]
                            ox0_p, oy0_p, ox1_p, oy1_p, dx_o, dy_o, cm_o, lm_o = fp_o[6]
                            if bg_lock_mode == "off":
                                seen_strategies.add("off")
                            elif is_uni_o and bg_lock_mode == "auto" and not has_ext_person:
                                seen_strategies.add("unified_3d_svf")
                            elif has_ext_person or bg_lock_mode == "external_only" or ext_m_o is not None:
                                seen_strategies.add("strict_external")
                            else:
                                seen_strategies.add("strict_interior")
                            if bool(pl_o["p_has_ext"]):
                                has_ext_occ_u = True
                            if float(pl_o["ppm"]) > ppm_u:
                                ppm_u = float(pl_o["ppm"])
                            dx_sum[oy0_p - uy0 : oy1_p - uy0, ox0_p - ux0 : ox1_p - ux0] += dx_o
                            dy_sum[oy0_p - uy0 : oy1_p - uy0, ox0_p - ux0 : ox1_p - ux0] += dy_o
                            np.maximum(
                                cm_union[oy0_p - uy0 : oy1_p - uy0, ox0_p - ux0 : ox1_p - ux0],
                                cm_o,
                                out=cm_union[oy0_p - uy0 : oy1_p - uy0, ox0_p - ux0 : ox1_p - ux0],
                            )
                            if compute_latent_mask and lm_o.size > 0 and lm_o.shape == (oy1_p - oy0_p, ox1_p - ox0_p):
                                np.maximum(
                                    lm_union[oy0_p - uy0 : oy1_p - uy0, ox0_p - ux0 : ox1_p - ux0],
                                    lm_o,
                                    out=lm_union[oy0_p - uy0 : oy1_p - uy0, ox0_p - ux0 : ox1_p - ux0],
                                )
                            if bg_lock_mode != "off" and not has_ext_person and ext_m_o is not None:
                                ext_part_u = _extract_external_alpha_roi(ext_m_o, ux0, uy0, ux1, uy1)
                                if ext_part_u is not None:
                                    if ext_union_roi is None:
                                        ext_union_roi = ext_part_u
                                    else:
                                        np.maximum(ext_union_roi, ext_part_u, out=ext_union_roi)
                        if bg_lock_mode != "off" and has_ext_person:
                            ext_frame_u = (
                                ext_person_stream.frame_f32(f)
                                if ext_person_stream is not None
                                else ext_person_full[f]
                            )
                            ext_union_roi = ext_frame_u[uy0:uy1, ux0:ux1]

                        sdy_box: list[float] = []
                        zero_fb_box: list[bool] = []
                        unobs_box: list[float] = []
                        _, _, clamped_f, hfrac_f, _, min_j_f, eff_d_f, fld = _finalize_and_remap_roi(
                            frame_src_comp,
                            out_buf[f],
                            ux0,
                            uy0,
                            ux1,
                            uy1,
                            dx_sum,
                            dy_sum,
                            cm_union,
                            lm_union,
                            occ_src,
                            has_external_matte=has_ext_occ_u,
                            det_j_clamped=False,
                            profile_tear=False,
                            capture_field=True,
                            compute_latent_mask=compute_latent_mask,
                            signed_dy_out=sdy_box,
                            occ_is_u8=occ_is_u8,
                            occ_patch=occ_patch_f,
                            in_place_src=base_in_place_src,
                            comp_mask_dst=(comp_masks[f] if return_bust_mask else None),
                            latent_mask_dst=(latent_masks[f] if compute_latent_mask else None),
                            return_full_masks=False,
                            ext_person_roi=ext_union_roi,
                            compositor_alpha_full=None,
                            compositor_matte=None,
                            shot_clean_plate=None,
                            shot_local_t=lt,
                            zero_fallback_out=zero_fb_box,
                            unobserved_disocc_out=unobs_box,
                            px_per_mm=ppm_u if ppm_u > 0.0 else None,
                        )
                        if zero_fb_box:
                            zero_field_fallback_frames += 1
                        unobs_f = float(unobs_box[0]) if unobs_box else 0.0
                        if unobs_f > 0.35 and eff_d_f > 18.0:
                            any_coupled_unobs_stage2 = True
                        if eff_d_f > frame_eff_d_max:
                            frame_eff_d_max = eff_d_f
                        if min_j_f < frame_min_j_min:
                            frame_min_j_min = min_j_f
                        if fld is not None:
                            comp_fields.append((ux0, uy0, ux1, uy1, fld))
                        if sdy_box and (frame_sdy_fallback is None or abs(float(sdy_box[0])) > abs(frame_sdy_fallback)):
                            frame_sdy_fallback = float(sdy_box[0])
                        if fld is not None:
                            post_dx_u, post_dy_u = fld
                            for fp_o in ordered_parts:
                                pl_p, ox_p, oy_p, yaw_p, tilt_p, sw_p, samp_p, _, _, _, pref_side_p = fp_o
                                px0_o, py0_o, px1_o, py1_o = samp_p[:4]
                                sub_dx = post_dx_u[py0_o - uy0 : py1_o - uy0, px0_o - ux0 : px1_o - ux0]
                                sub_dy = post_dy_u[py0_o - uy0 : py1_o - uy0, px0_o - ux0 : px1_o - ux0]
                                if int(pl_p["p_tid"]) == primary_tid_for_shot:
                                    apx_n3, apy_n3, _, dy_n3, ok_n3 = evaluate_rendered_n3_lobes(
                                        ox_p,
                                        oy_p,
                                        canon_rest_L,
                                        canon_rest_R,
                                        sw_p,
                                        yaw_p,
                                        tilt_p,
                                        pl_p["ppm"],
                                        px0_o,
                                        py0_o,
                                        px1_o,
                                        py1_o,
                                        sub_dx,
                                        sub_dy,
                                        x_scale=pl_p["x_scale"],
                                        preferred_side=pref_side_p,
                                    )
                                    apex_x_series[f] = float(apx_n3)
                                    apex_y_series[f] = float(apy_n3)
                                    apex_populated[f] = True
                                    if ok_n3:
                                        rendered_n3_dy_series[f] = float(dy_n3)
                                        apex_valid_mask[f] = True
                                        signed_dy_series[f] = float(dy_n3)
                                        frame_n3_resolved = True
                                sub_eff = (
                                    math.sqrt(float(np.max(sub_dx * sub_dx + sub_dy * sub_dy)))
                                    if sub_dx.size
                                    else 0.0
                                )
                                if sub_eff > pl_p["eff_disp_px"]:
                                    pl_p["eff_disp_px"] = sub_eff
                                if clamped_f:
                                    pl_p["det_j_clamped"] = True
                                if math.isfinite(min_j_f) and min_j_f < pl_p["min_det_j"]:
                                    pl_p["min_det_j"] = min_j_f
                                if hfrac_f > pl_p["max_hole"]:
                                    pl_p["max_hole"] = hfrac_f
                                if unobs_f > pl_p["max_unobserved_disocc"]:
                                    pl_p["max_unobserved_disocc"] = unobs_f
                        if clamped_f:
                            any_det_j_clamped = True
                        if min_j_f < min_det_j_global:
                            min_det_j_global = min_j_f
                        if hfrac_f > max_hole_frac:
                            max_hole_frac = hfrac_f
                        if unobs_f > max_unobs_disocc:
                            max_unobs_disocc = unobs_f
                        continue

                    protected_by_nearer_matte = [False] * n_ord

                    for ord_idx, fp in enumerate(ordered_parts):
                        pl_p, ox_p, oy_p, yaw_p, tilt_p, sw_p, samp_p, ext_m_p, comp_m_p, is_uni_p, pref_side_p = fp
                        x0, y0, x1, y1, dx_u, dy_u, cm_u, lm_u = samp_p

                        if bg_lock_mode == "off":
                            seen_strategies.add("off")
                        elif is_uni_p and bg_lock_mode == "auto" and not has_ext_person:
                            seen_strategies.add("unified_3d_svf")
                        elif has_ext_person or bg_lock_mode == "external_only" or ext_m_p is not None:
                            seen_strategies.add("strict_external")
                        else:
                            seen_strategies.add("strict_interior")

                        # Build explicit occluder patch from any overlapping nearer person (j > ord_idx)
                        part_occ_frame = occ_src
                        part_occ_patch = occ_patch_f
                        part_occ_is_u8 = occ_is_u8
                        part_has_ext_occ = bool(pl_p["p_has_ext"])

                        if n_ord > 1 and ord_idx < (n_ord - 1):
                            nearer_mattes: list[AlphaROI] = []
                            for j_idx in range(ord_idx + 1, n_ord):
                                fp_j = ordered_parts[j_idx]
                                jx0, jy0, jx1, jy1 = fp_j[6][:4]
                                if max(x0, jx0) >= min(x1, jx1) or max(y0, jy0) >= min(y1, jy1):
                                    continue
                                m_j = _resolve_part_matte(fp_j)
                                if m_j is not None:
                                    nearer_mattes.append(m_j)
                                    protected_by_nearer_matte[j_idx] = True
                            if nearer_mattes:
                                max_d_est = (
                                    int(math.ceil(max(float(np.max(np.abs(dx_u))), float(np.max(np.abs(dy_u))), 4.0)))
                                    + 12
                                    if dx_u.size
                                    else 16
                                )
                                ox0_p = max(0, x0 - max_d_est)
                                oy0_p = max(0, y0 - max_d_est)
                                ox1_p = min(w, x1 + max_d_est)
                                oy1_p = min(h, y1 + max_d_est)
                                _, base_occ_crop = _extract_occ_roi(
                                    occ_src, occ_patch_f, ox0_p, oy0_p, ox1_p, oy1_p, occ_is_u8=occ_is_u8
                                )
                                comb_occ = (
                                    base_occ_crop.astype(np.float32, copy=True)
                                    if base_occ_crop is not None
                                    else np.zeros((oy1_p - oy0_p, ox1_p - ox0_p), dtype=np.float32)
                                )
                                for m_j in nearer_mattes:
                                    a_j = _sample_alpha_roi_crop(m_j, ox0_p, oy0_p, ox1_p, oy1_p)
                                    if a_j is not None:
                                        np.maximum(comb_occ, a_j, out=comb_occ)
                                part_occ_frame = None
                                part_occ_patch = (ox0_p, oy0_p, ox1_p, oy1_p, comb_occ)
                                part_occ_is_u8 = False
                                part_has_ext_occ = True

                        # If an overlapping nearer person's pixels were protected by its matte during earlier passes,
                        # read from out_buf[f] so its semi-transparent boundary composites over already-warped farther
                        # persons; otherwise read from clean frame_src_comp!
                        if ord_idx > 0 and protected_by_nearer_matte[ord_idx]:
                            part_src_img = out_buf[f]
                            part_in_place_src = True
                        else:
                            part_src_img = frame_src_comp
                            part_in_place_src = base_in_place_src

                        sdy_box: list[float] = []
                        zero_fb_box: list[bool] = []
                        unobs_box: list[float] = []
                        ext_p_roi: np.ndarray | None = None
                        if bg_lock_mode != "off":
                            if has_ext_person:
                                ext_frame_p = (
                                    ext_person_stream.frame_f32(f)
                                    if ext_person_stream is not None
                                    else ext_person_full[f]
                                )
                                ext_p_roi = ext_frame_p[y0:y1, x0:x1]
                            elif ext_m_p is not None:
                                ext_p_roi = _extract_external_alpha_roi(ext_m_p, x0, y0, x1, y1)

                        _, _, clamped_f, hfrac_f, _, min_j_f, eff_d_f, fld = _finalize_and_remap_roi(
                            part_src_img,
                            out_buf[f],
                            x0,
                            y0,
                            x1,
                            y1,
                            dx_u,
                            dy_u,
                            cm_u,
                            lm_u,
                            part_occ_frame,
                            has_external_matte=part_has_ext_occ,
                            det_j_clamped=False,
                            profile_tear=False,
                            capture_field=True,
                            compute_latent_mask=compute_latent_mask,
                            signed_dy_out=sdy_box,
                            occ_is_u8=part_occ_is_u8,
                            occ_patch=part_occ_patch,
                            in_place_src=part_in_place_src,
                            comp_mask_dst=(comp_masks[f] if return_bust_mask else None),
                            latent_mask_dst=(latent_masks[f] if compute_latent_mask else None),
                            return_full_masks=False,
                            ext_person_roi=ext_p_roi,
                            compositor_alpha_full=None,
                            compositor_matte=(comp_m_p if is_uni_p else None),
                            shot_clean_plate=(shot_clean_plate if is_uni_p else None),
                            shot_local_t=lt,
                            zero_fallback_out=zero_fb_box,
                            unobserved_disocc_out=unobs_box,
                            px_per_mm=float(pl_p["ppm"]),
                        )
                        if zero_fb_box:
                            zero_field_fallback_frames += 1
                        unobs_f = float(unobs_box[0]) if unobs_box else 0.0
                        if unobs_f > 0.35 and eff_d_f > 18.0:
                            any_coupled_unobs_stage2 = True

                        if eff_d_f > frame_eff_d_max:
                            frame_eff_d_max = eff_d_f
                        if min_j_f < frame_min_j_min:
                            frame_min_j_min = min_j_f
                        if fld is not None:
                            comp_fields.append((x0, y0, x1, y1, fld))

                        if sdy_box and (frame_sdy_fallback is None or abs(float(sdy_box[0])) > abs(frame_sdy_fallback)):
                            frame_sdy_fallback = float(sdy_box[0])

                        if fld is not None:
                            post_dx, post_dy = fld
                            if int(pl_p["p_tid"]) == primary_tid_for_shot:
                                apx_n3, apy_n3, _, dy_n3, ok_n3 = evaluate_rendered_n3_lobes(
                                    ox_p,
                                    oy_p,
                                    canon_rest_L,
                                    canon_rest_R,
                                    sw_p,
                                    yaw_p,
                                    tilt_p,
                                    pl_p["ppm"],
                                    x0,
                                    y0,
                                    x1,
                                    y1,
                                    post_dx,
                                    post_dy,
                                    x_scale=pl_p["x_scale"],
                                    preferred_side=pref_side_p,
                                )
                                apex_x_series[f] = float(apx_n3)
                                apex_y_series[f] = float(apy_n3)
                                apex_populated[f] = True
                                if ok_n3:
                                    rendered_n3_dy_series[f] = float(dy_n3)
                                    apex_valid_mask[f] = True
                                    signed_dy_series[f] = float(dy_n3)
                                    frame_n3_resolved = True

                            if eff_d_f > pl_p["eff_disp_px"]:
                                pl_p["eff_disp_px"] = eff_d_f
                            if clamped_f:
                                pl_p["det_j_clamped"] = True
                            if math.isfinite(min_j_f) and min_j_f < pl_p["min_det_j"]:
                                pl_p["min_det_j"] = min_j_f
                            if hfrac_f > pl_p["max_hole"]:
                                pl_p["max_hole"] = hfrac_f
                            if unobs_f > pl_p["max_unobserved_disocc"]:
                                pl_p["max_unobserved_disocc"] = unobs_f

                        if clamped_f:
                            any_det_j_clamped = True
                        if min_j_f < min_det_j_global:
                            min_det_j_global = min_j_f
                        if hfrac_f > max_hole_frac:
                            max_hole_frac = hfrac_f
                        if unobs_f > max_unobs_disocc:
                            max_unobs_disocc = unobs_f

                frame_effective_disp_px[f] = float(frame_eff_d_max)
                if frame_eff_d_max > eff_disp_global_px:
                    eff_disp_global_px = frame_eff_d_max
                if not frame_n3_resolved and frame_sdy_fallback is not None:
                    signed_dy_series[f] = frame_sdy_fallback
                if captured_fields is not None and comp_fields:
                    if len(comp_fields) == 1:
                        captured_fields.append(comp_fields[0][4])
                    else:
                        fx0 = min(cf[0] for cf in comp_fields)
                        fy0 = min(cf[1] for cf in comp_fields)
                        fx1 = max(cf[2] for cf in comp_fields)
                        fy1 = max(cf[3] for cf in comp_fields)
                        full_dx = np.zeros((fy1 - fy0, fx1 - fx0), dtype=np.float32)
                        full_dy = np.zeros((fy1 - fy0, fx1 - fx0), dtype=np.float32)
                        for cx0, cy0, cx1, cy1, (cdx, cdy) in comp_fields:
                            full_dx[cy0 - fy0 : cy1 - fy0, cx0 - fx0 : cx1 - fx0] = cdx
                            full_dy[cy0 - fy0 : cy1 - fy0, cx0 - fx0 : cx1 - fx0] = cdy
                        captured_fields.append((full_dx, full_dy))
                    pixel_field_frame_indices.append(f)
                min_j_f = frame_min_j_min

                if render_debug and dbg_out is not None:
                    if use_u8_compact:
                        dbg_out[f] = out_buf[f]
                        vis = dbg_out[f]
                    else:
                        assert dbg_frame_u8 is not None
                        dbg_frame_u8[:] = np.clip(
                            np.rint(out_buf[f] * np.float32(255.0)), np.float32(0.0), np.float32(255.0)
                        ).astype(np.uint8)
                        vis = dbg_frame_u8
                    for fp in frame_parts:
                        pl, ox, oy, yaw_d, tilt_d = fp[0], fp[1], fp[2], fp[3], fp[4]
                        p_shot = pl["p_shot"]
                        sim = pl["sim"]
                        ppm = pl["ppm"]
                        xs_c = max(0.50, min(1.0, float(pl["x_scale"])))
                        dbg_triple = pl.get("last_render_dbg")
                        if dbg_triple is not None:
                            disp_L_d, disp_R_d, sw_map = dbg_triple
                        else:
                            disp_L_d, disp_R_d = pl["deltas"][lt]
                            sw_map = pl["side_weights"][lt]
                        for sd, disp_s in (("L", disp_L_d), ("R", disp_R_d)):
                            if sw_map[sd] <= 1e-6:
                                continue
                            rest_s = canon_rest_L if sd == "L" else canon_rest_R
                            col = (255, 225, 60) if sd == "L" else (90, 235, 255)
                            for k in MOVING_CONTROL_POINTS:
                                rx, ry, rz = rest_s[k]
                                dx_mm, dy_mm, dz_mm = disp_s[k]
                                u_mm, v_mm = _project_3d_to_canonical_mm(
                                    (rx * xs_c + dx_mm * 0.001, ry + dy_mm * 0.001, rz + dz_mm * 0.001),
                                    yaw_d,
                                    tilt_d,
                                )
                                px = int(round(ox + u_mm * ppm))
                                py = int(round(oy + v_mm * ppm))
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
                    if not use_u8_compact:
                        np.multiply(vis, np.float32(1.0 / 255.0), out=dbg_out[f])

                if _stream_ctx is not None:
                    yield _stream_ctx.emit_frame(f, frame_src)

            shot_clean_plate = None
            for pl in active_plans:
                p_shot = pl["p_shot"]
                if int(pl["warped_frames"]) <= 0:
                    shot_persons_tel.append(
                        {
                            "track_id": pl["p_tid"],
                            "volume_ml": round(float(pl["p_vol"]), 2),
                            "condition": pl["p_cond"],
                            "applied": False,
                            "reason": "SKIPPED_MATTE_COLLAPSE" if pl["bg_lock_skipped_matte"] > 0 else "SKIPPED_STATIC_DEADBAND",
                            "max_disp_px": 0.0,
                            "deadband_px": round(pl["deadband_px"], 2),
                            "tracker_noise_px": round(float(p_shot.tracker_noise_px), 3),
                            "bg_lock_applied": False,
                            "bg_lock_skipped_matte": int(pl["bg_lock_skipped_matte"]),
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
                if pl["peak_strain_ratio"] > peak_strain_global:
                    peak_strain_global = float(pl["peak_strain_ratio"])
                if pl["min_singular_value"] < min_sv_global:
                    min_sv_global = float(pl["min_singular_value"])
                if pl["max_singular_value"] > max_sv_global:
                    max_sv_global = float(pl["max_singular_value"])
                if pl["max_d_over_l"] > max_d_over_l:
                    max_d_over_l = float(pl["max_d_over_l"])
                if pl["max_unobserved_disocc"] > max_unobs_disocc:
                    max_unobs_disocc = float(pl["max_unobserved_disocc"])
                if pl["svf_strain_clamped"]:
                    any_svf_strain_clamped = True
                p_rebuilds = int(pl["svf_cache"].rebuilds)
                total_svf_rebuilds += p_rebuilds
                shot_persons_tel.append(
                    {
                        "track_id": pl["p_tid"],
                        "volume_ml": round(float(pl["p_vol"]), 2),
                        "condition": pl["p_cond"],
                        "applied": True,
                        "warp_engine": "svf_3d_v040",
                        "view_angle": p_shot.view_angle,
                        "active_sides_f0": list(_active_sides_for_weights(pl["side_weights"][0])),
                        "px_per_mm": round(pl["ppm"], 3),
                        "max_disp_px": round(pl["shot_max_px"], 2),
                        "effective_disp_px": round(pl["eff_disp_px"], 2),
                        "deadband_px": round(pl["deadband_px"], 2),
                        "svf_geometry_rebuilds": p_rebuilds,
                        "tps_basis_rebuilds": p_rebuilds,
                        "det_j_clamped": pl["det_j_clamped"],
                        "svf_strain_clamped": bool(pl["svf_strain_clamped"]),
                        "min_det_j": round(pl["min_det_j"], 3),
                        "peak_strain_ratio": round(pl["peak_strain_ratio"], 3),
                        "min_singular_value": round(pl["min_singular_value"], 3),
                        "max_singular_value": round(pl["max_singular_value"], 3),
                        "unobserved_disocc_frac": round(pl["max_unobserved_disocc"], 4),
                        "d_over_l_ratio": round(pl["max_d_over_l"], 3),
                        "max_hole_frac": round(pl["max_hole"], 4),
                        "profile_tear": False,
                        "camera_comp_method": p_shot.camera_comp_method,
                        "bg_lock_applied": bool(pl["use_bg_lock"] and pl["bg_lock_frames"] > 0),
                        "bg_lock_frames": int(pl["bg_lock_frames"]),
                        "bg_lock_carried_frames": 0,
                        "bg_lock_skipped_matte": int(pl["bg_lock_skipped_matte"]),
                        "bg_lock_coverage": round(
                            float(pl["bg_lock_frames"]) / float(max(pl["warped_frames"], 1)),
                            4,
                        )
                        if bool(pl["use_bg_lock"])
                        else 0.0,
                        "manual_tracking_lost_frames": int(p_shot.manual_tracking_lost_frames),
                        "cadence_mode": p_shot.cadence_mode,
                        "fg_hold_frames": int(np.sum(p_shot.fg_hold_mask)),
                        "reused_hold_frames": int(pl["reused_hold_frames"]),
                    }
                )
            shot_persons_tel.sort(key=lambda d: int(d.get("track_id", 0)))

        if _stream_ctx is not None and not active_plans:
            yield from _yield_passthrough_span(st, en)

        if not shot_any_applied:
            p0 = shot_persons_tel[0] if shot_persons_tel else {}
            shot_telemetry.append(
                {
                    "shot": s_idx,
                    "start": st,
                    "end": en,
                    "applied": False,
                    "reason": p0.get("reason", "SKIPPED_STATIC_DEADBAND"),
                    "max_disp_px": p0.get("max_disp_px", 0.0),
                    "deadband_px": p0.get("deadband_px", 0.0),
                    "tracker_noise_px": p0.get("tracker_noise_px", 0.0),
                    "bg_lock_applied": False,
                    "bg_lock_frames": 0,
                    "bg_lock_carried_frames": 0,
                    "bg_lock_coverage": 0.0,
                    "persons": shot_persons_tel,
                }
            )
        else:
            p_app = next((p for p in shot_persons_tel if p.get("applied")), shot_persons_tel[0])
            sh_rebuilds = sum(int(p.get("svf_geometry_rebuilds", 0)) for p in shot_persons_tel)
            shot_telemetry.append(
                {
                    "shot": s_idx,
                    "start": st,
                    "end": en,
                    "applied": True,
                    "warp_engine": "svf_3d_v040",
                    "view_angle": p_app["view_angle"],
                    "active_sides_f0": p_app["active_sides_f0"],
                    "px_per_mm": p_app["px_per_mm"],
                    "max_disp_px": round(max(float(p.get("max_disp_px", 0.0)) for p in shot_persons_tel), 2),
                    "effective_disp_px": round(max(float(p.get("effective_disp_px", 0.0)) for p in shot_persons_tel), 2),
                    "deadband_px": p_app["deadband_px"],
                    "svf_geometry_rebuilds": sh_rebuilds,
                    "tps_basis_rebuilds": sh_rebuilds,
                    "det_j_clamped": any(bool(p.get("det_j_clamped", False)) for p in shot_persons_tel),
                    "svf_strain_clamped": any(bool(p.get("svf_strain_clamped", False)) for p in shot_persons_tel),
                    "min_det_j": round(min(float(p.get("min_det_j", 1.0)) for p in shot_persons_tel), 3),
                    "peak_strain_ratio": round(max(float(p.get("peak_strain_ratio", 1.0)) for p in shot_persons_tel), 3),
                    "min_singular_value": round(min(float(p.get("min_singular_value", 1.0)) for p in shot_persons_tel), 3),
                    "max_singular_value": round(max(float(p.get("max_singular_value", 1.0)) for p in shot_persons_tel), 3),
                    "unobserved_disocc_frac": round(
                        max(float(p.get("unobserved_disocc_frac", 0.0)) for p in shot_persons_tel), 4
                    ),
                    "d_over_l_ratio": round(max(float(p.get("d_over_l_ratio", 0.0)) for p in shot_persons_tel), 3),
                    "max_hole_frac": round(max(float(p.get("max_hole_frac", 0.0)) for p in shot_persons_tel), 4),
                    "profile_tear": False,
                    "camera_comp_method": p_app["camera_comp_method"],
                    "bg_lock_applied": any(bool(p.get("bg_lock_applied", False)) for p in shot_persons_tel),
                    "bg_lock_frames": sum(int(p.get("bg_lock_frames", 0)) for p in shot_persons_tel),
                    "bg_lock_carried_frames": 0,
                    "bg_lock_coverage": round(
                        min((float(p.get("bg_lock_coverage", 0.0)) for p in shot_persons_tel if p.get("applied")), default=0.0),
                        4,
                    ),
                    "manual_tracking_lost_frames": sum(int(p.get("manual_tracking_lost_frames", 0)) for p in shot_persons_tel),
                    "cadence_mode": p_app.get("cadence_mode", "continuous"),
                    "fg_hold_frames": int(p_app.get("fg_hold_frames", 0)),
                    "reused_hold_frames": sum(int(p.get("reused_hold_frames", 0)) for p in shot_persons_tel),
                    "persons_applied": sum(1 for p in shot_persons_tel if p.get("applied")),
                    "persons": shot_persons_tel,
                }
            )

    if not any_shot_applied or out_buf is None:
        if any(st_d.get("reason") == "SKIPPED_MATTE_COLLAPSE" for st_d in shot_telemetry):
            pass_reason = (
                "SKIPPED_MATTE_COLLAPSE: effective person matte failed health gate; "
                "returning bit-identical input."
            )
        else:
            pass_reason = (
                "SKIPPED_STATIC_DEADBAND: motion below visibility/tracker noise floor; "
                "returning bit-identical input."
            )
        return _pass(
            pass_reason,
            {"shots": shot_telemetry, "track": track.to_summary_dict()},
        )

    shot_bounds = [(s.start, s.end) for s in track.shots]
    if compute_latent_mask:
        latent_masks = group_latent_mask_temporal(
            latent_masks, video_vae_stride, shot_bounds=shot_bounds, in_place=True
        )
        if bg_lock_mode != "off":
            if ext_person_full is not None:
                for fi_ext in range(b):
                    latent_masks[fi_ext][ext_person_full[fi_ext] <= np.float32(0.0)] = 0
            elif cached_ext_mattes_by_frame is not None:
                for fi_ext in range(b):
                    ext_list = cached_ext_mattes_by_frame[fi_ext]
                    if ext_list is None:
                        continue
                    ext_union_hw: np.ndarray | None = None
                    for ext_m in ext_list:
                        ext_full_m = _extract_external_alpha_roi(ext_m, 0, 0, w, h)
                        if ext_full_m is None:
                            continue
                        cur_keep = ext_full_m > np.float32(0.0)
                        ext_union_hw = cur_keep if ext_union_hw is None else (ext_union_hw | cur_keep)
                    if ext_union_hw is not None:
                        latent_masks[fi_ext][~ext_union_hw] = 0
                    elif bg_lock_mode == "external_only" or len(ext_list) == 0:
                        latent_masks[fi_ext][:] = 0

    needs_stage2 = bool(
        any_det_j_clamped
        or any_svf_strain_clamped
        or (max_hole_frac > 0.04)
        or any_coupled_unobs_stage2
        or (peak_strain_global > 2.8)
    )
    first_applied = next((st_d for st_d in shot_telemetry if st_d.get("applied")), shot_telemetry[0])
    first_elig_shot = next(s for s in track.shots if s.eligible)

    dbg_final = dbg_out if (render_debug and dbg_out is not None) else out_buf[:1]

    if bg_lock_mode == "off":
        bg_lock_strategy = "off"
    elif "strict_external" in seen_strategies or has_ext_person or bg_lock_mode == "external_only":
        bg_lock_strategy = "strict_external"
    elif "strict_interior" in seen_strategies or bg_lock_mode == "strict_interior":
        bg_lock_strategy = "strict_interior"
    elif "unified_3d_svf" in seen_strategies:
        bg_lock_strategy = "unified_3d_svf"
    else:
        bg_lock_strategy = "strict_interior"

    telemetry = {
        "applied": True,
        "mode": "video_self_refine",
        "warp_engine": "svf_3d_v040",
        "warp_mode": warp_mode,
        "video_vae_stride": video_vae_stride,
        "detection_method": first_elig_shot.detection_method,
        "view_angle": first_applied.get("view_angle", first_elig_shot.view_angle),
        "px_per_mm": round(float(first_elig_shot.px_per_mm), 3),
        "effective_condition": primary_sim.condition if primary_sim is not None else base_condition,
        "effective_strength": round(eff_strength, 3),
        "max_disp_px": round(max_disp_global_px, 2),
        "effective_disp_px": round(eff_disp_global_px, 2),
        "min_det_j": round(min_det_j_global, 3),
        "det_j_clamped": any_det_j_clamped,
        "svf_strain_clamped": any_svf_strain_clamped,
        "peak_strain_ratio": round(peak_strain_global, 3),
        "min_singular_value": round(min_sv_global, 3),
        "max_singular_value": round(max_sv_global, 3),
        "unobserved_disocc_frac": round(max_unobs_disocc, 4),
        "d_over_l_ratio": round(max_d_over_l, 3),
        "svf_geometry_rebuilds": int(total_svf_rebuilds),
        "tps_basis_rebuilds": int(total_svf_rebuilds),
        "max_hole_frac": round(max_hole_frac, 4),
        "profile_tear": False,
        "bg_lock_mode": bg_lock_mode,
        "bg_lock_strategy": bg_lock_strategy,
        "bg_lock_applied": any(bool(st_d.get("bg_lock_applied", False)) for st_d in shot_telemetry if st_d.get("applied")),
        "bg_lock_frames": sum(int(st_d.get("bg_lock_frames", 0)) for st_d in shot_telemetry if st_d.get("applied")),
        "bg_lock_carried_frames": 0,
        "bg_lock_coverage": round(
            min((float(st_d.get("bg_lock_coverage", 0.0)) for st_d in shot_telemetry if st_d.get("applied")), default=0.0),
            4,
        ),
        "manual_tracking_lost_frames": sum(int(st_d.get("manual_tracking_lost_frames", 0)) for st_d in shot_telemetry if st_d.get("applied")),
        "cadence_mode": first_applied.get("cadence_mode", first_elig_shot.cadence_mode),
        "fg_hold_frames": sum(int(st_d.get("fg_hold_frames", 0)) for st_d in shot_telemetry if st_d.get("applied")),
        "needs_stage2": needs_stage2,
        "signed_dy_series_px": [round(float(v), 3) for v in signed_dy_series],
        "rendered_n3_dy_series_px": [round(float(v), 3) for v in rendered_n3_dy_series],
        "frame_effective_disp_px": [round(float(v), 3) for v in frame_effective_disp_px],
        "apex_valid_mask": [bool(v) for v in apex_valid_mask],
        "pixel_field_frame_indices": pixel_field_frame_indices,
        "zero_field_fallback_frames": int(zero_field_fallback_frames),
        "apex_x_series_px": [round(float(v), 2) for v in apex_x_series] if apex_populated.any() else [],
        "apex_y_series_px": [round(float(v), 2) for v in apex_y_series] if apex_populated.any() else [],
        "shots": shot_telemetry,
        "advisor": eff_advice.to_dict() if eff_advice is not None else None,
        "physics": primary_sim.metrics if primary_sim is not None else {},
    }

    eff_vol_reason = (
        float(primary_sim.volume_ml)
        if (
            primary_sim is not None
            and getattr(primary_sim, "volume_ml", None) is not None
            and math.isfinite(float(primary_sim.volume_ml))
            and float(primary_sim.volume_ml) > 0.0
        )
        else float(volume_ml)
    )
    return WarpResult(
        images_rgb=out_buf,
        bust_mask=comp_masks,
        debug_rgb=dbg_final,
        applied=True,
        reason=(
            f"APPLIED (video_self_refine, {warp_mode}, {first_elig_shot.detection_method}, "
            f"view={first_applied.get('view_angle', first_elig_shot.view_angle)}, "
            f"{eff_vol_reason:g}mL {telemetry['effective_condition']}, needs_stage2={needs_stage2})"
        ),
        telemetry=telemetry,
        sim=primary_sim,
        latent_mask=latent_masks,
        needs_stage2=needs_stage2,
        pixel_warp_fields=captured_fields,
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
    advisor_result: AdvisorResult | None = None,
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
    person_mask: np.ndarray | None = None,
    bg_lock_mode: str = "auto",
    model_dir: str | None = None,
    offline: bool = False,
    target_track: int = -1,
    camera_stabilize: bool = True,
    manual_chest_x: float = 0.56,
    manual_chest_y: float = 0.74,
    manual_px_per_mm: float = 0.0,
    chest_tilt_deg: float = 0.0,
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
    """Layer 4 shot-aware physics warp with AlphaROI distanceTransform bg_lock and per-shot advisor dispatch."""
    gen = _warp_video_self_refine_gen(
        images_rgb_f32,
        fps=fps,
        volume_ml=volume_ml,
        condition=condition,
        confirm_adult_character=confirm_adult_character,
        confirm_generated_or_cg=confirm_generated_or_cg,
        enable_gate=enable_gate,
        prompt=prompt,
        track=track,
        advice=advice,
        advisor_result=advisor_result,
        softness=softness,
        damping=damping,
        volume_mode=volume_mode,
        warp_strength=warp_strength,
        warp_mode=warp_mode,
        video_vae_stride=video_vae_stride,
        roi_mode=roi_mode,
        view_angle=view_angle,
        pose_keypoints=pose_keypoints,
        pose_keypoints_json=pose_keypoints_json,
        occlusion_mask=occlusion_mask,
        person_mask=person_mask,
        bg_lock_mode=bg_lock_mode,
        model_dir=model_dir,
        offline=offline,
        target_track=target_track,
        camera_stabilize=camera_stabilize,
        manual_chest_x=manual_chest_x,
        manual_chest_y=manual_chest_y,
        manual_px_per_mm=manual_px_per_mm,
        chest_tilt_deg=chest_tilt_deg,
        motion_override=motion_override,
        render_debug=render_debug,
        capture_pixel_fields=capture_pixel_fields,
        multi_person_mode=multi_person_mode,
        per_track_volumes_json=per_track_volumes_json,
        compact_output=compact_output,
        compute_latent_mask=compute_latent_mask,
        return_bust_mask=return_bust_mask,
        in_place_compact=in_place_compact,
    )
    try:
        while True:
            next(gen)
    except StopIteration as exc:
        return exc.value


def stream_warp_video_self_refine(
    frame_iter_factory: Any,
    *,
    num_frames: int,
    height: int,
    width: int,
    fps: float = 24.0,
    volume_ml: float = 400.0,
    condition: str = "bra",
    confirm_adult_character: bool = False,
    confirm_generated_or_cg: bool = False,
    enable_gate: bool = True,
    prompt: str = "",
    track: TrackAnalysisResult | None = None,
    advice: AdvisorResult | None = None,
    advisor_result: AdvisorResult | None = None,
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
    person_mask: np.ndarray | None = None,
    bg_lock_mode: str = "auto",
    model_dir: str | None = None,
    offline: bool = False,
    target_track: int = -1,
    camera_stabilize: bool = True,
    manual_chest_x: float = 0.56,
    manual_chest_y: float = 0.74,
    manual_px_per_mm: float = 0.0,
    chest_tilt_deg: float = 0.0,
    motion_override: MotionSimulationResult | None = None,
    render_debug: bool = False,
    capture_pixel_fields: bool = False,
    multi_person_mode: str = "skip_if_multiple",
    per_track_volumes_json: str = "",
    compact_output: bool = True,
    compute_latent_mask: bool = False,
    return_bust_mask: bool = True,
    in_place_compact: bool = False,
    result_out: StreamWarpResult | None = None,
    track_frame_iter_factory: Any = None,
    shot_frame_iter_factory: Any = None,
) -> Iterator[tuple[int, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]]:
    """Streaming Pass 2 3D-SVF warp yielding (f, orig_u8, warped_u8, bust_mask_u8_or_None, debug_u8_or_None)."""
    res = result_out if result_out is not None else StreamWarpResult()
    ctx = _StreamWarpContext(
        frame_iter_factory,
        num_frames,
        height,
        width,
        return_bust_mask=return_bust_mask,
        render_debug=render_debug,
        track_frame_iter_factory=track_frame_iter_factory,
        shot_frame_iter_factory=shot_frame_iter_factory,
    )
    gen = _warp_video_self_refine_gen(
        None,  # type: ignore[arg-type]
        fps=fps,
        volume_ml=volume_ml,
        condition=condition,
        confirm_adult_character=confirm_adult_character,
        confirm_generated_or_cg=confirm_generated_or_cg,
        enable_gate=enable_gate,
        prompt=prompt,
        track=track,
        advice=advice,
        advisor_result=advisor_result,
        softness=softness,
        damping=damping,
        volume_mode=volume_mode,
        warp_strength=warp_strength,
        warp_mode=warp_mode,
        video_vae_stride=video_vae_stride,
        roi_mode=roi_mode,
        view_angle=view_angle,
        pose_keypoints=pose_keypoints,
        pose_keypoints_json=pose_keypoints_json,
        occlusion_mask=occlusion_mask,
        person_mask=person_mask,
        bg_lock_mode=bg_lock_mode,
        model_dir=model_dir,
        offline=offline,
        target_track=target_track,
        camera_stabilize=camera_stabilize,
        manual_chest_x=manual_chest_x,
        manual_chest_y=manual_chest_y,
        manual_px_per_mm=manual_px_per_mm,
        chest_tilt_deg=chest_tilt_deg,
        motion_override=motion_override,
        render_debug=render_debug,
        capture_pixel_fields=capture_pixel_fields,
        multi_person_mode=multi_person_mode,
        per_track_volumes_json=per_track_volumes_json,
        compact_output=True,
        compute_latent_mask=compute_latent_mask,
        return_bust_mask=return_bust_mask,
        in_place_compact=False,
        _stream_ctx=ctx,
    )
    result: WarpResult | None = None
    try:
        while True:
            try:
                item = next(gen)
            except StopIteration as exc:
                result = exc.value
                break
            yield item

        if ctx.next_frame < ctx.num_frames:
            if ctx.next_frame == 0:
                ctx.source.reset()
            for f in range(ctx.next_frame, ctx.num_frames):
                orig = ctx.source[f]
                ctx.prepare_frame(f, orig)
                yield ctx.emit_frame(f, orig)

        if result is not None:
            res.applied = bool(result.applied)
            res.reason = str(result.reason)
            res.needs_stage2 = bool(result.needs_stage2)
            res.telemetry = result.telemetry
            res.sim = result.sim
        if not res.applied:
            res.outside_mask_max_diff = 0.0
        elif return_bust_mask:
            res.outside_mask_max_diff = ctx.outside_mask_max_diff
        else:
            res.outside_mask_max_diff = None
    finally:
        close_gen = getattr(gen, "close", None)
        if callable(close_gen):
            try:
                close_gen()
            except Exception:
                pass
        ctx.close()
