"""Layer 2 Temporal orchestrator: ShotTrack, TrackAnalysisResult, and analyze_video_track."""

from __future__ import annotations

import ctypes
import gc
import json
import math
import sys
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

from ..perception.external_passthrough import (
    ExternalPassthroughBackend,
    _accepts_kpts_kwargs,
    extract_pose_per_frame_coco17,
)
from ..perception.manual import (
    ManualPerceptionBackend,
    build_manual_ref_bank,
    manual_chest_bbox,
    register_manual_ref_patches,
)
from ..perception.protocol import (
    AlphaROI,
    FramePerception,
    PerceptionBackend,
    PersonPerception,
    _safe_cast_to_f32,
    normalize_external_person_mask,
    person_matte_from_full_mask,
)
from .cadence import measure_fg_cadence
from .camera import (
    compute_camera_motion_step,
    compute_camera_similarity_step,
    estimate_high_freq_noise_px,
    eval_camera_motion_at,
    repair_camera_steps,
    zero_phase_bandpass,
)
from .fail_closed import compute_fail_closed_w_track, detect_ambiguous_crossing
from .kinematics import (
    apply_view_override_yaw,
    coco17_to_obs_dict,
    compute_framing_visibility,
    compute_thorax_kinematics,
    smoothstep,
    yaw_to_view_label,
)
from .occlusion import (
    compute_occ_metrics_for_shot,
    merge_occ_patch,
    normalize_external_occlusion_mask,
    rasterize_pose_capsules_patch,
)
from .shots import ShotCutAccumulator, detect_shot_cuts
from .tracklet import (
    PersonObs,
    filter_persistent_tracklets,
    filter_safety_tracklets,
    match_tracklets,
    summarize_detected_people,
)


def _trim_process_heap() -> None:
    """Release freed Python objects and ask glibc (Linux) to return arena pages to the OS."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def _frame_to_u8_safe(frame: np.ndarray) -> np.ndarray:
    if frame.dtype == np.uint8:
        return frame
    f32 = np.nan_to_num(_safe_cast_to_f32(frame), nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(
        np.rint(np.clip(f32, np.float32(0.0), np.float32(1.0)) * np.float32(255.0)),
        0.0,
        255.0,
    ).astype(np.uint8)

_ELLIPSE_3X3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_ELLIPSE_5X5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
BG_LOCK_MODES: tuple[str, ...] = ("auto", "external_only", "strict_interior", "off")
_MAX_SHOT_FLOW_CACHE_BYTES: int = 64 * 1024 * 1024  # 64 MiB cap on multi-person DIS flow cache


class _U8AlphaROI:
    """Compact uint8 internal AlphaROI (4x smaller RAM than float32, same AlphaROI read surface)."""

    __slots__ = ("x0", "y0", "x1", "y1", "is_external", "mask_u8")

    def __init__(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        mask_u8: np.ndarray,
        is_external: bool = False,
    ) -> None:
        self.x0 = int(x0)
        self.y0 = int(y0)
        self.x1 = int(x1)
        self.y1 = int(y1)
        self.is_external = bool(is_external)
        arr = np.asarray(mask_u8, dtype=np.uint8)
        if arr.ndim != 2:
            raise ValueError(f"_U8AlphaROI.mask_u8 must be 2D, got shape {arr.shape}.")
        self.mask_u8 = arr

    @property
    def mask_f32(self) -> np.ndarray:
        return self.mask_u8.astype(np.float32) * np.float32(1.0 / 255.0)

    def shifted(self, dx: int, dy: int) -> "_U8AlphaROI":
        return _U8AlphaROI(
            self.x0 + int(dx),
            self.y0 + int(dy),
            self.x1 + int(dx),
            self.y1 + int(dy),
            self.mask_u8,
            self.is_external,
        )


def compact_alpha_roi_u8(roi: AlphaROI | None) -> AlphaROI | _U8AlphaROI | None:
    """Quantize internal finite float32 AlphaROI to compact uint8; preserve external / non-finite untouched."""
    if roi is None:
        return None
    if isinstance(roi, _U8AlphaROI):
        return roi
    if bool(getattr(roi, "is_external", False)):
        return roi
    m = np.asarray(roi.mask_f32)
    if m.size == 0:
        return _U8AlphaROI(roi.x0, roi.y0, roi.x1, roi.y1, np.zeros(m.shape, dtype=np.uint8), False)
    if not bool(np.all(np.isfinite(m))):
        return roi
    u8 = np.clip(np.rint(np.clip(m, 0.0, 1.0) * np.float32(255.0)), 0.0, 255.0).astype(np.uint8)
    return _U8AlphaROI(roi.x0, roi.y0, roi.x1, roi.y1, u8, False)


def _fill_occ_from_ext_occ(occ_out: np.ndarray, ext_occ_shot: np.ndarray, compact_occ: bool) -> None:
    if ext_occ_shot.dtype == np.uint8:
        if compact_occ and occ_out.dtype == np.uint8:
            occ_out[:] = ext_occ_shot
        else:
            occ_out[:] = ext_occ_shot.astype(np.float32) * np.float32(1.0 / 255.0)
    else:
        if compact_occ and occ_out.dtype == np.uint8:
            m = np.nan_to_num(ext_occ_shot, nan=0.0, posinf=1.0, neginf=0.0)
            occ_out[:] = np.clip(np.rint(np.clip(m, 0.0, 1.0) * 255.0), 0.0, 255.0).astype(np.uint8)
        else:
            occ_out[:] = ext_occ_shot


def _pchip_interp(all_t: np.ndarray, knots_t: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """Shape-preserving monotonic cubic Hermite interpolation (C1 smooth, edge-clamped, safe for <2 knots)."""
    if len(knots_t) < 2:
        return np.full_like(all_t, float(vals[0]) if len(vals) > 0 else 0.0, dtype=np.float64)
    clamped_t = np.clip(all_t, float(knots_t[0]), float(knots_t[-1]))
    return np.asarray(PchipInterpolator(knots_t, vals)(clamped_t), dtype=np.float64)


def _seg_accepts_kpts(provider: Any) -> bool:
    """Check (cached) whether provider.segment_person_roi accepts optional kpts_xy / kpts_conf kwargs."""
    return _accepts_kpts_kwargs(getattr(provider, "segment_person_roi", None))


def _call_segment_person_roi(
    provider: Any,
    frame_u8: np.ndarray,
    bbox: tuple[float, float, float, float],
    kpts_xy: np.ndarray | None = None,
    kpts_conf: np.ndarray | None = None,
    *,
    accepts_kpts: bool | None = None,
) -> AlphaROI | None:
    """Invoke provider.segment_person_roi passing kpts_xy/kpts_conf only when its signature accepts them."""
    use_kpts = _seg_accepts_kpts(provider) if accepts_kpts is None else accepts_kpts
    if use_kpts and (kpts_xy is not None or kpts_conf is not None):
        return provider.segment_person_roi(frame_u8, bbox, kpts_xy=kpts_xy, kpts_conf=kpts_conf)
    return provider.segment_person_roi(frame_u8, bbox)


@dataclass
class ShotTrack:
    """Tracked geometry, camera-compensated drives, SNR-gated chest signal, mattes, and occlusion state for one shot."""

    start: int
    end: int
    eligible: bool
    reason: str
    detection_method: str
    person_count: int
    selected_track: int
    px_per_mm: float
    anchor_type: str
    anchor_x_px: np.ndarray
    anchor_y_px: np.ndarray
    drive_x_m: np.ndarray
    drive_y_m: np.ndarray
    drive_z_m: np.ndarray
    yaw_rad: np.ndarray
    view_angle: str
    chest_tilt_deg: float
    camera_comp_method: str
    tracker_noise_px: float
    observed_rel_y_px: np.ndarray
    observed_conf: np.ndarray
    occ_coverage: np.ndarray
    is_quasi_static_occ: np.ndarray
    has_external_matte: bool
    w_track: np.ndarray
    w_yaw: np.ndarray
    w_pose: np.ndarray
    w_visible: np.ndarray
    thorax_roi_f0: tuple[int, int, int, int] = (0, 0, 0, 0)
    pose_per_frame: list[dict[str, tuple[float, float, float]] | None] = field(default_factory=list)
    detected_people_f0: list[dict[str, Any]] = field(default_factory=list)
    sub_tracks: list["ShotTrack"] = field(default_factory=list)
    manual_tracking_lost_frames: int = 0
    cadence_mode: str = "continuous"
    fg_hold_mask: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    # v0.3.0 perception/fail-closed payloads (optional with backward-compatible defaults)
    person_mattes: list[AlphaROI | None] = field(default_factory=list)
    bg_lock_mode: str = "auto"
    matte_active: bool = False
    matte_collapse_flags: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    crossing_flags: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    fail_closed_reasons: list[str] = field(default_factory=list)
    observed_frame_indices: tuple[int, ...] = ()
    all_people_boxes_by_frame: dict[int, list[tuple[int, float, float, float, float]]] = field(default_factory=dict)
    w_track_no_matte: np.ndarray | None = None
    cam_cum_dx: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    cam_cum_dy: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    cam_motion_known: bool = False

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass
class TrackAnalysisResult:
    """Full-clip tracking payload (`NATUPY_TRACK`) passed from NatuPyTrackAndAnalyze to Warp/Advisor."""

    frames: int
    height: int
    width: int
    fps: float
    shots: list[ShotTrack]
    occlusion_mask: np.ndarray
    has_external_matte: bool
    has_eligible_subject: bool
    reason: str
    debug_rgb: np.ndarray | None = None
    occ_patches: list[tuple[int, int, int, int, np.ndarray] | None] | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "frames": self.frames,
            "height": self.height,
            "width": self.width,
            "fps": float(self.fps),
            "shot_count": len(self.shots),
            "has_eligible_subject": bool(self.has_eligible_subject),
            "has_external_matte": bool(self.has_external_matte),
            "reason": self.reason,
            "shots": [
                {
                    "start": s.start,
                    "end": s.end,
                    "eligible": bool(s.eligible),
                    "reason": s.reason,
                    "detection_method": s.detection_method,
                    "person_count": s.person_count,
                    "selected_track": s.selected_track,
                    "view_angle": s.view_angle,
                    "px_per_mm": round(float(s.px_per_mm), 3),
                    "camera_comp_method": s.camera_comp_method,
                    "cam_motion_known": bool(s.cam_motion_known),
                    "tracker_noise_px": round(float(s.tracker_noise_px), 3),
                    "mean_yaw_deg": round(float(math.degrees(float(np.mean(s.yaw_rad)))), 1) if len(s.yaw_rad) else 0.0,
                    "mean_occ_coverage": round(float(np.mean(s.occ_coverage)), 3) if len(s.occ_coverage) else 0.0,
                    "quasi_static_occ_frames": int(np.sum(s.is_quasi_static_occ)),
                    "mean_observed_conf": round(float(np.mean(s.observed_conf)), 3) if len(s.observed_conf) else 0.0,
                    "mean_w_visible": round(float(np.mean(s.w_visible)), 3) if len(s.w_visible) else 0.0,
                    "mean_w_track": round(float(np.mean(s.w_track)), 3) if len(s.w_track) else 0.0,
                    "matte_collapse_frames": int(np.sum(s.matte_collapse_flags)) if len(s.matte_collapse_flags) else 0,
                    "crossing_frames": int(np.sum(s.crossing_flags)) if len(s.crossing_flags) else 0,
                    "manual_tracking_lost_frames": int(s.manual_tracking_lost_frames),
                    "cadence_mode": s.cadence_mode,
                    "fg_hold_frames": int(np.sum(s.fg_hold_mask)),
                    "bg_lock_mode": s.bg_lock_mode,
                    "detected_people": s.detected_people_f0,
                    "sub_track_count": len(s.sub_tracks),
                }
                for s in self.shots
            ],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_summary_dict(), indent=2, ensure_ascii=False)


def _make_ineligible_shot(
    start: int,
    end: int,
    reason: str,
    method: str,
    person_count: int,
    target_track: int,
    has_external_matte: bool,
    detected_people_f0: list[dict[str, Any]] | None = None,
    bg_lock_mode: str = "auto",
    all_people_boxes_by_frame: dict[int, list[tuple[int, float, float, float, float]]] | None = None,
) -> ShotTrack:
    n = end - start
    z = np.zeros(n, dtype=np.float64)
    zf = np.zeros(n, dtype=np.float32)
    zb = np.zeros(n, dtype=bool)
    boxes_copy = (
        {gf: list(boxes) for gf, boxes in all_people_boxes_by_frame.items()}
        if all_people_boxes_by_frame
        else {}
    )
    return ShotTrack(
        start=start,
        end=end,
        eligible=False,
        reason=reason,
        detection_method=method,
        person_count=person_count,
        selected_track=target_track,
        px_per_mm=0.5,
        anchor_type="thorax_midline",
        anchor_x_px=z.copy(),
        anchor_y_px=z.copy(),
        drive_x_m=z.copy(),
        drive_y_m=z.copy(),
        drive_z_m=z.copy(),
        yaw_rad=z.copy(),
        view_angle="front",
        chest_tilt_deg=0.0,
        camera_comp_method="disabled",
        tracker_noise_px=0.0,
        observed_rel_y_px=z.copy(),
        observed_conf=zf.copy(),
        occ_coverage=zf.copy(),
        is_quasi_static_occ=zb,
        has_external_matte=has_external_matte,
        w_track=zf.copy(),
        w_yaw=zf.copy(),
        w_pose=zf.copy(),
        w_visible=zf.copy(),
        pose_per_frame=[None] * n,
        detected_people_f0=list(detected_people_f0) if detected_people_f0 else [],
        manual_tracking_lost_frames=0,
        cadence_mode="continuous",
        fg_hold_mask=zb.copy(),
        person_mattes=[None] * n,
        bg_lock_mode=bg_lock_mode,
        matte_active=False,
        matte_collapse_flags=zb.copy(),
        crossing_flags=zb.copy(),
        fail_closed_reasons=[reason] * n,
        all_people_boxes_by_frame=boxes_copy,
        cam_cum_dx=zf.copy(),
        cam_cum_dy=zf.copy(),
        cam_motion_known=False,
    )


def _person_perception_to_obs(frame_idx: int, p: PersonPerception, img_h: int) -> PersonObs:
    kin = compute_thorax_kinematics(p, img_h)
    kpts_dict = coco17_to_obs_dict(p.kpts_xy, p.kpts_conf) if p.source != "manual" else {}
    return PersonObs(
        frame_idx=frame_idx,
        bbox=p.bbox_xyxy,
        torso_xy=(float(kin["anchor_x"]), float(kin["anchor_y"])),
        anchor_type=("chest_apex" if p.source == "manual" else "thorax_midline"),
        px_per_mm=float(kin["ppm"]),
        yaw_rad=float(kin["yaw_rad"]),
        confidence=float(p.det_score),
        keypoints=kpts_dict,
        kpts_xy=p.kpts_xy,
        kpts_conf=p.kpts_conf,
        method=p.source,
        has_torso_anchor=bool(p.has_torso_anchor and kin["has_torso"]),
        person_matte=p.person_matte,
        c_yaw=float(kin["c_yaw"]),
        face_conf=float(kin["face_conf"]),
        w_yaw=float(kin["w_yaw"]),
        w_pose=float(kin["w_pose"]),
        native_view=yaw_to_view_label(float(kin["yaw_rad"])),
        native_px_per_mm=float(kin["ppm"]),
    )


def _build_track_from_obs(
    shot_u8: np.ndarray,
    st: int,
    en: int,
    fps: float,
    *,
    grays_s: list[np.ndarray],
    scale_x: float,
    scale_y: float,
    scale_inv: float,
    valid_obs: list[PersonObs],
    other_tracks: list[list[PersonObs]],
    all_people_boxes: list[list[tuple[float, float, float, float]]],
    all_people_boxes_by_frame: dict[int, list[tuple[int, float, float, float, float]]] | None = None,
    person_count: int,
    selected_tid: int,
    detected_people_f0: list[dict[str, Any]],
    ext_occ_shot: np.ndarray | None,
    ext_person_shot: np.ndarray | None,
    bg_lock_mode: str,
    matte_required: bool,
    seg_provider: Any,
    roi_mode: str,
    view_angle: str,
    camera_stabilize: bool,
    chest_tilt_deg: float,
    is_single_frame_pose: bool,
    compact_occ: bool,
    occ_out: np.ndarray | None,
    sparse_occ: bool,
    occ_patches_out: list[tuple[int, int, int, int, np.ndarray] | None] | None,
    precomp_flows: list[np.ndarray | None] | None = None,
    precomp_cam_M: list[tuple[bool, np.ndarray | None]] | None = None,
    dis_inst: Any = None,
) -> tuple[ShotTrack, np.ndarray]:
    n, h, w = shot_u8.shape[:3]
    hs, ws = grays_s[0].shape[:2]
    has_ext_occ = ext_occ_shot is not None
    use_sparse_occ = bool(sparse_occ and not has_ext_occ and occ_patches_out is not None)
    det_method = valid_obs[0].method
    anchor_type = valid_obs[0].anchor_type

    if has_ext_occ:
        assert ext_occ_shot is not None
        if occ_out is not None:
            shot_occ = occ_out
            if not np.shares_memory(occ_out, ext_occ_shot):
                _fill_occ_from_ext_occ(shot_occ, ext_occ_shot, compact_occ)
        else:
            shot_occ = ext_occ_shot
        has_occ_frame = np.ones(n, dtype=bool)
        shot_occ_patches: list[tuple[int, int, int, int, np.ndarray] | None] = [None] * n
    elif use_sparse_occ:
        shot_occ = np.zeros((0, 0, 0), dtype=np.uint8)
        has_occ_frame = np.zeros(n, dtype=bool)
        shot_occ_patches = occ_patches_out if occ_patches_out is not None else [None] * n
    else:
        shot_occ = occ_out if occ_out is not None else np.zeros((n, h, w), dtype=np.uint8 if compact_occ else np.float32)
        shot_occ.fill(0)
        has_occ_frame = np.zeros(n, dtype=bool)
        shot_occ_patches = [None] * n

    # Map observations by local frame index
    selected_obs: list[PersonObs | None] = [None] * n
    for o in valid_obs:
        if 0 <= o.frame_idx < n:
            selected_obs[o.frame_idx] = o

    # Boundary-safe robust shot-level reference px_per_mm (median across valid observations)
    raw_ppms = np.array([o.px_per_mm for o in valid_obs], dtype=np.float64)
    px_per_mm = float(np.clip(float(np.median(raw_ppms)), 0.15, 4.0))
    ppm_series = np.full(n, px_per_mm, dtype=np.float64)
    for o in valid_obs:
        ppm_series[o.frame_idx] = float(o.px_per_mm)
    if len(valid_obs) >= 2 and not is_single_frame_pose:
        f_ids = np.array([o.frame_idx for o in valid_obs], dtype=np.float64)
        ppm_series = np.interp(np.arange(n, dtype=np.float64), f_ids, raw_ppms)

    # Native per-frame yaw, w_yaw, w_pose (interpolated smoothly across short 1f gaps; post-selection view override applied after!)
    yaw_native = np.zeros(n, dtype=np.float64)
    w_yaw_arr = np.ones(n, dtype=np.float32)
    w_pose_arr = np.ones(n, dtype=np.float32)
    if len(valid_obs) >= 2 and not is_single_frame_pose:
        f_ids = np.array([o.frame_idx for o in valid_obs], dtype=np.float64)
        unwrapped = np.unwrap([o.yaw_rad for o in valid_obs])
        all_t = np.arange(n, dtype=np.float64)
        yaw_native = np.interp(all_t, f_ids, unwrapped)
        w_yaw_arr = np.interp(all_t, f_ids, [o.w_yaw for o in valid_obs]).astype(np.float32)
        w_pose_arr = np.interp(all_t, f_ids, [o.w_pose for o in valid_obs]).astype(np.float32)
        # Preserve exact hard zeros at observed back-view / raised-arm frames
        for o in valid_obs:
            if o.w_yaw <= 1e-6:
                w_yaw_arr[o.frame_idx] = 0.0
            if o.w_pose <= 1e-6:
                w_pose_arr[o.frame_idx] = 0.0
        # Gentle 3-frame median smoothing on yaw_native to curb single-frame jitter (>3° TPS rebuilds),
        # strictly preserving exact yaw on observed back-view frames (w_yaw == 0).
        if n >= 3 and len(valid_obs) >= 3:
            pad_y = np.pad(yaw_native, 1, mode="edge")
            yaw_smooth = np.median(np.stack([pad_y[:-2], pad_y[1:-1], pad_y[2:]], axis=0), axis=0)
            for o in valid_obs:
                if o.w_yaw <= 1e-6:
                    yaw_smooth[o.frame_idx] = float(yaw_native[o.frame_idx])
            yaw_native = yaw_smooth
    else:
        first_o = valid_obs[0]
        yaw_native[:] = float(first_o.yaw_rad)
        w_yaw_arr[:] = np.float32(first_o.w_yaw)
        w_pose_arr[:] = np.float32(first_o.w_pose)

    # Post-selection view projection (NEVER alters detection, person count, or identity!)
    yaw_rad = apply_view_override_yaw(yaw_native, view_angle)
    if view_angle != "auto":
        # Explicit view_angle overrides yaw direction for projection, while keeping real-pose back-view safety!
        rep_view = view_angle
        if det_method != "manual" and float(np.max(w_yaw_arr)) < 0.05:
            pass
        elif det_method == "manual":
            w_yaw_arr[:] = 1.0
    else:
        # Use non-back representative view label if clip turns briefly; otherwise median yaw label
        med_yaw = float(np.median(np.unwrap(yaw_rad)))
        rep_view = yaw_to_view_label(med_yaw)

    tilt_deg = float(chest_tilt_deg)

    # Re-anchor thorax_midline observations with shot-consistent median px_per_mm (ny_t + 130.0 * ppm_shot)
    # so per-frame ppm(t) flicker never causes vertical origin bobbing.
    def _obs_anchor_xy(obs: PersonObs) -> tuple[float, float]:
        ax_o, ay_o = float(obs.torso_xy[0]), float(obs.torso_xy[1])
        if obs.anchor_type == "thorax_midline":
            obs_ppm = float(obs.native_px_per_mm if obs.native_px_per_mm > 0.0 else obs.px_per_mm)
            ny_o = ay_o - 130.0 * obs_ppm
            ay_o = ny_o + 130.0 * px_per_mm
        return (ax_o, ay_o)

    # Seed anchor coordinates
    first_obs = valid_obs[0]
    first_ax, first_ay = _obs_anchor_xy(first_obs)
    anchor_x = np.full(n, first_ax, dtype=np.float64)
    anchor_y = np.full(n, first_ay, dtype=np.float64)
    subj_vx = np.zeros(n, dtype=np.float64)
    subj_vy = np.zeros(n, dtype=np.float64)
    cam_dx = np.zeros(n, dtype=np.float64)
    cam_dy = np.zeros(n, dtype=np.float64)
    ransac_valid = np.zeros(max(0, n - 1), dtype=bool)
    obs_rel_vy = np.zeros(n, dtype=np.float64)
    obs_conf = np.zeros(n, dtype=np.float32)

    def _upper_sternum_box_px(ax: float, ay: float, yt: float) -> tuple[int, int, int, int]:
        cx = ax + (35.0 * math.sin(yt) * px_per_mm if anchor_type == "thorax_midline" else 0.0)
        # Span strictly [ny - 15*ppm, ny + 85*ppm] (above N3 at ny + 120*ppm) to avoid double-counting bust motion.
        cy = ay - 85.0 * px_per_mm
        rx = max(24.0, 120.0 * px_per_mm)
        ry = max(12.0, 50.0 * px_per_mm)
        x0 = max(0, min(w - 1, int(round(cx - rx))))
        y0 = max(0, min(h - 1, int(round(cy - ry))))
        x1 = max(x0 + 4, min(w, int(round(cx + rx))))
        y1 = max(y0 + 4, min(h, int(round(cy + ry))))
        if x1 - x0 < 24:
            x0 = max(0, x1 - 24)
            x1 = min(w, x0 + 24)
        if y1 - y0 < 24:
            y0 = max(0, y1 - 24)
            y1 = min(h, y0 + 24)
        return (x0, y0, x1, y1)

    thorax_roi_f0 = _upper_sternum_box_px(first_ax, first_ay, float(yaw_rad[0]))

    dis = dis_inst if dis_inst is not None else cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)

    # Back-propagate anchor if first_obs.frame_idx > 0
    for t in range(first_obs.frame_idx, 0, -1):
        fl = (
            precomp_flows[t]
            if (precomp_flows is not None and t < len(precomp_flows) and precomp_flows[t] is not None)
            else dis.calc(grays_s[t - 1], grays_s[t], None)
        )
        bx0, by0, bx1, by1 = _upper_sternum_box_px(anchor_x[t], anchor_y[t], float(yaw_rad[t]))
        sx0, sy0 = max(0, int(bx0 * scale_x)), max(0, int(by0 * scale_y))
        sx1, sy1 = min(ws, max(sx0 + 4, int(bx1 * scale_x))), min(hs, max(sy0 + 4, int(by1 * scale_y)))
        if sx1 > sx0 and sy1 > sy0:
            patch = fl[sy0:sy1, sx0:sx1]
            vx_m = float(np.median(patch[..., 0])) / scale_x
            vy_m = float(np.median(patch[..., 1])) / scale_y
        else:
            vx_m = vy_m = 0.0
        anchor_x[t - 1] = anchor_x[t] - vx_m
        anchor_y[t - 1] = anchor_y[t] - vy_m

    # Frame-0 explicit pose capsules (tight analytical bbox — zero full-frame alloc / np.nonzero!)
    occ_bboxes: list[tuple[int, int, int, int] | None] = [None] * n
    if not has_ext_occ and selected_obs[0] is not None and selected_obs[0].keypoints:
        occ_0_patch = rasterize_pose_capsules_patch(
            selected_obs[0].keypoints,
            float(yaw_rad[0]),
            float(anchor_x[0]),
            px_per_mm,
            h,
            w,
            compact_u8=(compact_occ or use_sparse_occ),
        )
        if occ_0_patch is not None:
            if use_sparse_occ:
                shot_occ_patches[0] = occ_0_patch
                has_occ_frame[0] = True
            else:
                px0, py0, px1, py1, p_arr = occ_0_patch
                shot_occ[0, py0:py1, px0:px1] = p_arr
                occ_bboxes[0] = (px0, py0, px1, py1)
                has_occ_frame[0] = True

    # Reference-anchored multi-patch manual ROI tracker (zero Haar/Anime cascade calls!)
    use_manual_ref = (roi_mode == "manual" or det_method == "manual") and n >= 4
    manual_ref_bank_0: list[tuple[np.ndarray, float, float, int, int]] = []
    manual_rgb_bank_0: list[tuple[np.ndarray, int, int, int, int]] = []
    manual_kf_banks: list[tuple[int, list[tuple[np.ndarray, float, float, int, int]]]] = []
    manual_f0_is_periodic = False
    manual_loss_guard = False
    manual_loss_frames_thr = 12
    cx0_m, cy0_m = float(anchor_x[0]), float(anchor_y[0])
    if use_manual_ref:
        gray0_full = cv2.cvtColor(shot_u8[0], cv2.COLOR_RGB2GRAY)
        manual_ref_bank_0 = build_manual_ref_bank(gray0_full, cx0_m, cy0_m, float(yaw_rad[0]), px_per_mm)
        if len(manual_ref_bank_0) >= 3:
            r_self = max(28, min(96, int(round(75.0 * px_per_mm))))
            self_margins: list[float] = []
            f0_rgb = shot_u8[0]
            for tmpl_s, rel_xs, rel_ys, pws, phs in manual_ref_bank_0:
                rx0_i = int(round(cx0_m + rel_xs))
                ry0_i = int(round(cy0_m + rel_ys))
                manual_rgb_bank_0.append(
                    (f0_rgb[ry0_i : ry0_i + phs, rx0_i : rx0_i + pws].copy(), rx0_i, ry0_i, pws, phs)
                )
                sx0_s, sy0_s = max(0, rx0_i - r_self), max(0, ry0_i - r_self)
                sx1_s, sy1_s = min(w, rx0_i + pws + r_self), min(h, ry0_i + phs + r_self)
                if sx1_s - sx0_s >= pws + 2 and sy1_s - sy0_s >= phs + 2:
                    res_self = cv2.matchTemplate(gray0_full[sy0_s:sy1_s, sx0_s:sx1_s], tmpl_s, cv2.TM_CCOEFF_NORMED)
                    _, bv_s, _, (bx_s, by_s) = cv2.minMaxLoc(res_self)
                    sr_s = max(6, min(pws, phs) // 3)
                    res_self[
                        max(0, by_s - sr_s) : min(res_self.shape[0], by_s + sr_s + 1),
                        max(0, bx_s - sr_s) : min(res_self.shape[1], bx_s + sr_s + 1),
                    ] = -1.0
                    sv_s = float(res_self.max()) if res_self.size > 0 else -1.0
                    self_margins.append(float(bv_s) - max(sv_s, -1.0))
            if self_margins and float(np.median(self_margins)) <= 0.12:
                manual_f0_is_periodic = True
        manual_loss_guard = len(manual_ref_bank_0) >= 3 and n >= 12
        manual_loss_frames_thr = 12 if n > 16 else min(10, max(6, n // 2))

    manual_k_idx: list[int] = [0]
    manual_k_err_x: list[float] = [0.0]
    manual_k_err_y: list[float] = [0.0]
    manual_last_err_x = 0.0
    manual_last_err_y = 0.0
    manual_last_good_xy: tuple[float, float] = (cx0_m, cy0_m)
    manual_last_good_t = 0
    manual_last_check_t = 0
    manual_prev_check_cur_xy: tuple[float, float] = (cx0_m, cy0_m)
    manual_last_kf_t = 0
    manual_lost_run = 0
    manual_unval_checks = 0
    manual_in_miss = False
    manual_in_lost = False
    manual_dis_clean_since_good = True
    manual_search_frozen_xy: tuple[float, float] | None = None
    manual_lost_flags = np.zeros(n, dtype=bool)
    manual_cur_scale = 1.0
    manual_peak_med = 0.0

    cur_x = float(anchor_x[0])
    cur_y = float(anchor_y[0])
    for t in range(1, n):
        fl = (
            precomp_flows[t]
            if (precomp_flows is not None and t < len(precomp_flows) and precomp_flows[t] is not None)
            else dis.calc(grays_s[t - 1], grays_s[t], None)
        )
        yaw_prev = float(yaw_rad[t - 1])
        track_box_x = cur_x + manual_last_err_x if (use_manual_ref and not manual_in_lost) else cur_x
        track_box_y = cur_y + manual_last_err_y if (use_manual_ref and not manual_in_lost) else cur_y
        if use_manual_ref and manual_in_lost and manual_search_frozen_xy is not None:
            track_box_x, track_box_y = manual_search_frozen_xy
        bx0, by0, bx1, by1 = _upper_sternum_box_px(track_box_x, track_box_y, yaw_prev)
        sx0, sy0 = max(0, int(round(bx0 * scale_x))), max(0, int(round(by0 * scale_y)))
        sx1, sy1 = min(ws, int(round(bx1 * scale_x))), min(hs, int(round(by1 * scale_y)))

        strong_count = 0
        if sx1 - sx0 >= 4 and sy1 - sy0 >= 4:
            g_patch = grays_s[t - 1][sy0:sy1, sx0:sx1].astype(np.float32)
            gx = cv2.Sobel(g_patch, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(g_patch, cv2.CV_32F, 0, 1, ksize=3)
            gmag = np.hypot(gx, gy)
            fl_patch = fl[sy0:sy1, sx0:sx1]
            thr_g = max(8.0, float(np.percentile(gmag, 60)))
            strong = gmag >= thr_g
            strong_count = int(strong.sum())
            if strong_count >= 12:
                vx = float(np.median(fl_patch[..., 0][strong])) / scale_x
                vy = float(np.median(fl_patch[..., 1][strong])) / scale_y
            else:
                vx = float(np.median(fl_patch[..., 0])) / scale_x
                vy = float(np.median(fl_patch[..., 1])) / scale_y
            if use_manual_ref and manual_dis_clean_since_good:
                if strong_count < 12:
                    manual_dis_clean_since_good = False
                else:
                    # Verify contrast-invariant frame-to-frame NCC across the upper-sternum patch
                    # (with +-1 px tolerance around the DIS displacement) so ANY textured or solid
                    # occluder entering/exiting between reference checks breaks DIS reliability even
                    # when its mean intensity & MAD are close to the torso's.
                    pw_s = sx1 - sx0
                    ph_s = sy1 - sy0
                    dx_s = float(vx * scale_x)
                    dy_s = float(vy * scale_y)
                    cx_next = float(sx0) + 0.5 * float(pw_s - 1) + dx_s
                    cy_next = float(sy0) + 0.5 * float(ph_s - 1) + dy_s
                    if (
                        cx_next - 0.5 * float(pw_s) >= 1.0
                        and cx_next + 0.5 * float(pw_s) <= float(ws - 1)
                        and cy_next - 0.5 * float(ph_s) >= 1.0
                        and cy_next + 0.5 * float(ph_s) <= float(hs - 1)
                    ):
                        g_search = cv2.getRectSubPix(
                            grays_s[t], (pw_s + 2, ph_s + 2), (cx_next, cy_next)
                        ).astype(np.float32)
                        if float(np.std(g_search)) < 3.0 or float(np.std(g_patch)) < 3.0:
                            manual_dis_clean_since_good = False
                        else:
                            ncc_map = cv2.matchTemplate(g_search, g_patch, cv2.TM_CCOEFF_NORMED)
                            best_patch_ncc = float(np.max(ncc_map)) if ncc_map.size > 0 else 0.0
                            g_center = g_search[1 : 1 + ph_s, 1 : 1 + pw_s]
                            if (
                                (not math.isfinite(best_patch_ncc))
                                or best_patch_ncc < 0.60
                                or float(np.mean(np.abs(g_center - g_patch))) > 22.0
                            ):
                                manual_dis_clean_since_good = False
                    else:
                        dsx = int(round(dx_s))
                        dsy = int(round(dy_s))
                        tx0 = max(0, min(ws - pw_s, sx0 + dsx))
                        ty0 = max(0, min(hs - ph_s, sy0 + dsy))
                        g_next = grays_s[t][ty0 : ty0 + ph_s, tx0 : tx0 + pw_s].astype(np.float32)
                        if g_next.shape == g_patch.shape:
                            a_zm = g_patch - float(np.mean(g_patch))
                            b_zm = g_next - float(np.mean(g_next))
                            den_ncc = math.sqrt(float(np.sum(a_zm * a_zm)) * float(np.sum(b_zm * b_zm)))
                            p_ncc = float(np.sum(a_zm * b_zm)) / den_ncc if den_ncc > 1e-6 else 0.0
                            if p_ncc < 0.60 or float(np.mean(np.abs(g_next - g_patch))) > 22.0:
                                manual_dis_clean_since_good = False
        else:
            vx = vy = 0.0
            if use_manual_ref:
                manual_dis_clean_since_good = False

        subj_vx[t] = vx
        subj_vy[t] = vy

        # Use direct pose observation whenever present on non-manual tracks; DIS bridges 1f blips / single-frame pose
        if selected_obs[t] is not None and det_method != "manual":
            cur_x, cur_y = _obs_anchor_xy(selected_obs[t])
            if selected_obs[t - 1] is not None and strong_count < 12:
                prev_ax, prev_ay = _obs_anchor_xy(selected_obs[t - 1])
                subj_vx[t] = cur_x - prev_ax
                subj_vy[t] = cur_y - prev_ay
        else:
            cur_x += vx
            cur_y += vy

        anchor_x[t] = cur_x
        anchor_y[t] = cur_y

        # Reference-anchored multi-patch validation for manual ROI
        if use_manual_ref and len(manual_ref_bank_0) >= 2:
            if manual_in_miss or manual_in_lost:
                check_stride = 2
            elif n <= 16:
                check_stride = 3
            else:
                check_stride = 6
            if t == n - 1 or (t - manual_last_check_t) >= check_stride:
                use_frozen_pred = (manual_in_lost or manual_in_miss) and manual_search_frozen_xy is not None
                if use_frozen_pred:
                    assert manual_search_frozen_xy is not None
                    pred_x, pred_y = manual_search_frozen_xy
                else:
                    pred_x, pred_y = cur_x + manual_last_err_x, cur_y + manual_last_err_y
                pred_is_dis = (not use_frozen_pred) and manual_dis_clean_since_good
                gray_t_full = cv2.cvtColor(shot_u8[t], cv2.COLOR_RGB2GRAY)
                acc_0, dx_0, dy_0, ncc_0, med_0, inl_0, mar_0, sc_0 = register_manual_ref_patches(
                    gray_t_full,
                    manual_ref_bank_0,
                    pred_x,
                    pred_y,
                    px_per_mm,
                    wide_search=manual_in_lost,
                    cur_scale=manual_cur_scale,
                    multi_scale=False,
                    pred_is_dis=pred_is_dis,
                )
                need_ms = (
                    (not acc_0)
                    or med_0 < 0.78
                    or (len(manual_ref_bank_0) >= 4 and inl_0 < len(manual_ref_bank_0) - 1)
                    or (manual_peak_med > 0.0 and (manual_peak_med - med_0) >= 0.08)
                    or (abs(manual_cur_scale - 1.0) > 0.02 and med_0 < 0.93)
                )
                if need_ms:
                    acc_ms, dx_ms, dy_ms, ncc_ms, med_ms, inl_ms, mar_ms, sc_ms = register_manual_ref_patches(
                        gray_t_full,
                        manual_ref_bank_0,
                        pred_x,
                        pred_y,
                        px_per_mm,
                        wide_search=manual_in_lost,
                        cur_scale=manual_cur_scale,
                        multi_scale=True,
                        pred_is_dis=pred_is_dis,
                    )
                    if acc_ms and (not acc_0 or (inl_ms, med_ms) > (inl_0, med_0)):
                        acc_0, dx_0, dy_0, ncc_0, med_0, inl_0, mar_0, sc_0 = (
                            acc_ms,
                            dx_ms,
                            dy_ms,
                            ncc_ms,
                            med_ms,
                            inl_ms,
                            mar_ms,
                            sc_ms,
                        )
                    elif not acc_0 and med_ms > med_0:
                        ncc_0, med_0 = ncc_ms, med_ms

                accepted = False
                corr_dx = corr_dy = 0.0
                best_ncc, best_med_ncc = ncc_0, med_0
                best_inliers, best_margin, best_scale = 0, 0.0, manual_cur_scale
                matched_f0 = False
                if acc_0:
                    accepted, corr_dx, corr_dy, best_inliers, best_margin, best_scale, matched_f0 = (
                        True,
                        dx_0,
                        dy_0,
                        inl_0,
                        mar_0,
                        sc_0,
                        True,
                    )
                elif manual_kf_banks:
                    for _, kf_bank in reversed(manual_kf_banks):
                        acc_k, dx_k, dy_k, ncc_k, med_k, inl_k, mar_k, _ = register_manual_ref_patches(
                            gray_t_full,
                            kf_bank,
                            pred_x,
                            pred_y,
                            px_per_mm,
                            wide_search=manual_in_lost,
                            pred_is_dis=pred_is_dis,
                        )
                        best_ncc = max(best_ncc, ncc_k)
                        best_med_ncc = max(best_med_ncc, med_k)
                        if acc_k:
                            accepted, corr_dx, corr_dy, best_inliers, best_margin, best_scale = (
                                True,
                                dx_k,
                                dy_k,
                                inl_k,
                                mar_k,
                                manual_cur_scale,
                            )
                            break

                if accepted:
                    reacq_strong = (
                        manual_in_lost and best_inliers >= 3 and best_ncc >= 0.70 and best_margin >= 0.10
                    )
                    fb_ok = reacq_strong
                    if not fb_ok:
                        fl_bwd = dis.calc(grays_s[t], grays_s[t - 1], None)
                        fb_x0, fb_y0, fb_x1, fb_y1 = _upper_sternum_box_px(pred_x + corr_dx, pred_y + corr_dy, yaw_prev)
                        fsx0 = max(0, min(ws - 1, int(round(fb_x0 * scale_x))))
                        fsy0 = max(0, min(hs - 1, int(round(fb_y0 * scale_y))))
                        fsx1 = max(fsx0 + 1, min(ws, int(round(fb_x1 * scale_x))))
                        fsy1 = max(fsy0 + 1, min(hs, int(round(fb_y1 * scale_y))))
                        ff_p = fl[fsy0:fsy1, fsx0:fsx1]
                        if ff_p.size > 0:
                            yy_fb, xx_fb = np.mgrid[fsy0:fsy1, fsx0:fsx1]
                            qx_fb = np.clip(np.rint(xx_fb + ff_p[..., 0]).astype(np.int32), 0, ws - 1)
                            qy_fb = np.clip(np.rint(yy_fb + ff_p[..., 1]).astype(np.int32), 0, hs - 1)
                            fb_p = fl_bwd[qy_fb, qx_fb]
                            fb_err_px = (
                                float(np.median(np.hypot(ff_p[..., 0] + fb_p[..., 0], ff_p[..., 1] + fb_p[..., 1])))
                                * scale_inv
                            )
                            fb_ok = fb_err_px <= max(3.5, 2.5 * scale_inv)
                    if not fb_ok:
                        accepted = False

                if accepted:
                    reg_x = pred_x + corr_dx
                    reg_y = pred_y + corr_dy
                    manual_last_err_x = reg_x - cur_x
                    manual_last_err_y = reg_y - cur_y
                    manual_last_good_xy = (reg_x, reg_y)
                    manual_last_good_t = t
                    manual_k_idx.append(t)
                    manual_k_err_x.append(manual_last_err_x)
                    manual_k_err_y.append(manual_last_err_y)
                    manual_lost_run = 0
                    manual_unval_checks = 0
                    manual_in_miss = False
                    manual_in_lost = False
                    manual_dis_clean_since_good = True
                    manual_search_frozen_xy = None
                    if matched_f0:
                        manual_cur_scale = float(np.clip(best_scale, 0.65, 1.60))
                        manual_peak_med = max(manual_peak_med, best_med_ncc)
                    if (
                        matched_f0
                        and best_ncc >= 0.65
                        and (t - manual_last_kf_t) >= 18
                        and len(manual_kf_banks) < 3
                        and abs(manual_cur_scale - 1.0) <= 0.12
                    ):
                        kf_new = build_manual_ref_bank(gray_t_full, reg_x, reg_y, float(yaw_rad[t]), px_per_mm)
                        if len(kf_new) >= 3:
                            manual_kf_banks.append((t, kf_new))
                            manual_last_kf_t = t
                else:
                    torso_w_cur = max(80.0, 210.0 * px_per_mm * manual_cur_scale)
                    unval_drift = math.hypot(
                        (cur_x + manual_last_err_x) - manual_last_good_xy[0],
                        (cur_y + manual_last_err_y) - manual_last_good_xy[1],
                    )
                    drift_exceeded = (unval_drift > max(36.0, 0.35 * torso_w_cur)) and (t - manual_last_good_t) >= 4
                    if manual_in_lost:
                        manual_search_frozen_xy = manual_last_good_xy
                    elif len(manual_ref_bank_0) >= 3:
                        step_since_check = math.hypot(
                            cur_x - manual_prev_check_cur_xy[0], cur_y - manual_prev_check_cur_xy[1]
                        )
                        periodic_stationary_ok = False
                        if (
                            manual_lost_run == 0
                            and manual_f0_is_periodic
                            and unval_drift <= 4.0
                            and step_since_check <= 2.5
                            and best_med_ncc >= 0.92
                            and manual_rgb_bank_0
                        ):
                            rgb_mads: list[float] = []
                            rgb_t_full = shot_u8[t]
                            for ref_rgb, rx0_i, ry0_i, pws, phs in manual_rgb_bank_0:
                                cur_rgb = rgb_t_full[ry0_i : ry0_i + phs, rx0_i : rx0_i + pws]
                                if cur_rgb.shape == ref_rgb.shape:
                                    rgb_mads.append(float(cv2.absdiff(cur_rgb, ref_rgb).mean()))
                            if rgb_mads and float(np.median(rgb_mads)) <= 12.0:
                                periodic_stationary_ok = True

                        if periodic_stationary_ok:
                            manual_lost_run = 0
                            manual_unval_checks = 0
                        else:
                            if not manual_in_miss:
                                manual_search_frozen_xy = manual_last_good_xy
                            manual_in_miss = True
                            manual_unval_checks += 1
                            manual_lost_run += t - manual_last_check_t
                            if manual_loss_guard and (
                                manual_lost_run >= manual_loss_frames_thr
                                or manual_unval_checks >= 4
                                or drift_exceeded
                            ):
                                fade_start = max(1, t - 6)
                                manual_lost_flags[fade_start : t + 1] = True
                                manual_in_lost = True
                                manual_search_frozen_xy = manual_last_good_xy

                if manual_in_lost:
                    manual_lost_flags[manual_last_check_t + 1 : t + 1] = True
                manual_prev_check_cur_xy = (cur_x, cur_y)
                manual_last_check_t = t
            elif manual_in_lost:
                manual_lost_flags[t] = True

        # Camera motion compensation (reuses shot-level precomputed similarity M when available!)
        if camera_stabilize:
            cx_s = (track_box_x if use_manual_ref else anchor_x[t - 1]) * scale_x
            cy_s = (track_box_y if use_manual_ref else anchor_y[t - 1]) * scale_y
            if precomp_cam_M is not None and t < len(precomp_cam_M):
                ok_m, M_t = precomp_cam_M[t]
                if ok_m and M_t is not None:
                    cdx, cdy = eval_camera_motion_at(M_t, (cx_s, cy_s), scale_inv)
                    ok_cam = bool(math.isfinite(cdx) and math.isfinite(cdy))
                else:
                    ok_cam, cdx, cdy = False, 0.0, 0.0
            else:
                subj_pad_x = int(round(260.0 * px_per_mm * scale_x))
                subj_pad_top = int(round(320.0 * px_per_mm * scale_y))
                subj_pad_bot = int(round(260.0 * px_per_mm * scale_y))
                sboxes: list[tuple[int, int, int, int]] = [
                    (
                        int(round(cx_s - subj_pad_x)),
                        int(round(cy_s - subj_pad_top)),
                        int(round(cx_s + subj_pad_x)),
                        int(round(cy_s + subj_pad_bot)),
                    )
                ]
                extra_boxes = all_people_boxes[t - 1] or all_people_boxes[0]
                for bx0_p, by0_p, bx1_p, by1_p in extra_boxes:
                    sboxes.append(
                        (
                            int(round(bx0_p * scale_x)) - 8,
                            int(round(by0_p * scale_y)) - 8,
                            int(round(bx1_p * scale_x)) + 8,
                            int(round(by1_p * scale_y)) + 8,
                        )
                    )
                ok_cam, cdx, cdy = compute_camera_motion_step(grays_s[t - 1], grays_s[t], sboxes, (cx_s, cy_s), scale_inv)
                ok_cam = bool(ok_cam and math.isfinite(cdx) and math.isfinite(cdy))
            ransac_valid[t - 1] = ok_cam
            if ok_cam:
                cam_dx[t] = cdx
                cam_dy[t] = cdy

        # Built-in occlusion: COCO-17 depth-ordered forearm+hand capsules + DIS residual outlier blobs
        ref_prev_x = track_box_x if use_manual_ref else anchor_x[t - 1]
        ref_prev_y = track_box_y if use_manual_ref else anchor_y[t - 1]
        chest_cx_prev = ref_prev_x + (100.0 * math.sin(yaw_prev) * px_per_mm if anchor_type == "thorax_midline" else 0.0)
        chest_cy_prev = ref_prev_y
        if not has_ext_occ:
            obs_t = selected_obs[t]
            occ_f_patch = rasterize_pose_capsules_patch(
                obs_t.keypoints if obs_t is not None else None,
                float(yaw_rad[t]),
                float(anchor_x[t]),
                px_per_mm,
                h,
                w,
                compact_u8=(compact_occ or use_sparse_occ),
            )
            crx = int(round(190.0 * px_per_mm * scale_x))
            cry = int(round(145.0 * px_per_mm * scale_y))
            cx0 = max(0, int(round(chest_cx_prev * scale_x - crx)))
            cx1 = min(ws, int(round(chest_cx_prev * scale_x + crx)))
            cy0 = max(0, int(round(chest_cy_prev * scale_y - cry)))
            cy1 = min(hs, int(round(chest_cy_prev * scale_y + cry)))
            blob_roi: np.ndarray | None = None
            px0_v = py0_v = px1_v = py1_v = 0
            if cx1 - cx0 >= 12 and cy1 - cy0 >= 12:
                fl_c = fl[cy0:cy1, cx0:cx1]
                fl_x = fl_c[..., 0] / scale_x
                fl_y = fl_c[..., 1] / scale_y
                res_mag = np.hypot(fl_x - subj_vx[t], fl_y - subj_vy[t])
                has_anc_vel = bool(
                    (not use_manual_ref)
                    and selected_obs[t] is not None
                    and selected_obs[t - 1] is not None
                )
                anc_vx = float(anchor_x[t] - anchor_x[t - 1]) if has_anc_vel else float(subj_vx[t])
                anc_vy = float(anchor_y[t] - anchor_y[t - 1]) if has_anc_vel else float(subj_vy[t])
                if has_anc_vel:
                    res_mag = np.minimum(res_mag, np.hypot(fl_x - anc_vx, fl_y - anc_vy))
                med_res = float(np.median(res_mag))
                mad_res = float(np.median(np.abs(res_mag - med_res)))
                cam_dx_t = float(cam_dx[t])
                cam_dy_t = float(cam_dy[t])
                subj_speed = max(
                    math.hypot(float(subj_vx[t]), float(subj_vy[t])),
                    math.hypot(anc_vx, anc_vy) if has_anc_vel else 0.0,
                )
                stat_thr = med_res + 3.0 * max(mad_res, 0.8)
                p25_res = float(np.percentile(res_mag, 25))
                if subj_speed < 2.5 and p25_res < 1.0:
                    # Large moving occluder on a stationary chest can inflate MAD past its own speed.
                    stat_thr = min(stat_thr, 6.5)
                elif subj_speed >= 4.0 and p25_res >= 0.75 * subj_speed and mad_res <= 2.5:
                    # Featureless/solid hopping torso produces uniform zero-flow res_mag ~= subj_speed;
                    # cap stat_thr so independently moving occluders remain detectable (flat torso stays excluded by bg_thr).
                    stat_thr = min(stat_thr, max(6.5, 0.85 * subj_speed))
                out_thr = max(4.0, 0.35 * subj_speed, stat_thr)
                bg_res_mag = np.hypot(fl_x - cam_dx_t, fl_y - cam_dy_t)
                bg_thr = max(2.5, 0.35 * subj_speed)
                outlier_bool = (res_mag > out_thr) & (bg_res_mag > bg_thr)
                alpha_c: np.ndarray | None = None
                if bool(outlier_bool.any()):
                    if ext_person_shot is not None:
                        xs_m = (np.arange(cx0, cx1, dtype=np.float32) + np.float32(0.5)) / np.float32(scale_x) - np.float32(0.5)
                        ys_m = (np.arange(cy0, cy1, dtype=np.float32) + np.float32(0.5)) / np.float32(scale_y) - np.float32(0.5)
                        gx_m, gy_m = np.meshgrid(xs_m, ys_m)
                        alpha_c = cv2.remap(
                            ext_person_shot[t - 1].astype(np.float32, copy=False),
                            gx_m,
                            gy_m,
                            cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT,
                            borderValue=0.0,
                        )
                    else:
                        obs_prev = selected_obs[t - 1]
                        m_subj = (
                            obs_prev.person_matte
                            if (obs_prev is not None and obs_prev.person_matte is not None)
                            else (obs_t.person_matte if obs_t is not None else None)
                        )
                        if (
                            m_subj is not None
                            and m_subj.mask_f32 is not None
                            and m_subj.mask_f32.size > 0
                            and bool(np.all(np.isfinite(m_subj.mask_f32)))
                        ):
                            mh_s, mw_s = m_subj.mask_f32.shape[:2]
                            gw_s = max(float(m_subj.x1 - m_subj.x0), 1.0)
                            gh_s = max(float(m_subj.y1 - m_subj.y0), 1.0)
                            xs_m = (np.arange(cx0, cx1, dtype=np.float32) + np.float32(0.5)) / np.float32(scale_x) - np.float32(0.5)
                            ys_m = (np.arange(cy0, cy1, dtype=np.float32) + np.float32(0.5)) / np.float32(scale_y) - np.float32(0.5)
                            mx_m = (xs_m - np.float32(m_subj.x0) + np.float32(0.5)) * np.float32(mw_s / gw_s) - np.float32(0.5)
                            my_m = (ys_m - np.float32(m_subj.y0) + np.float32(0.5)) * np.float32(mh_s / gh_s) - np.float32(0.5)
                            gx_m, gy_m = np.meshgrid(mx_m, my_m)
                            alpha_c = cv2.remap(
                                m_subj.mask_f32.astype(np.float32, copy=False),
                                gx_m,
                                gy_m,
                                cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT,
                                borderValue=0.0,
                            )
                    if alpha_c is not None:
                        outlier_bool = outlier_bool & ~((alpha_c < np.float32(0.15)) & (bg_res_mag < 3.5))
                if bool(outlier_bool.any()):
                    outliers = outlier_bool.astype(np.uint8)
                    outliers = cv2.morphologyEx(outliers, cv2.MORPH_OPEN, _ELLIPSE_3X3)
                    outliers = cv2.morphologyEx(outliers, cv2.MORPH_CLOSE, _ELLIPSE_5X5)
                    num_c, lbls, st_c, _ = cv2.connectedComponentsWithStats(outliers, connectivity=8)
                    box_area = float((cx1 - cx0) * (cy1 - cy0))
                    g0_c: np.ndarray | None = None
                    g1_crop: np.ndarray | None = None
                    xx_s: np.ndarray | None = None
                    yy_s: np.ndarray | None = None
                    bg_diff_c: np.ndarray | None = None
                    subj_diff_c: np.ndarray | None = None
                    anc_diff_c: np.ndarray | None = None
                    ref_vx_c = anc_vx if has_anc_vel else float(subj_vx[t])
                    ref_vy_c = anc_vy if has_anc_vel else float(subj_vy[t])
                    for cid in range(1, num_c):
                        frac_c = float(st_c[cid, cv2.CC_STAT_AREA]) / max(box_area, 1.0)
                        if 0.015 <= frac_c <= 0.70:
                            if bg_diff_c is None:
                                # Crop validation buffer strictly to padded chest ROI (no full-frame float32 copy!)
                                max_fx = max(
                                    abs(cam_dx_t * scale_x),
                                    abs(float(subj_vx[t]) * scale_x),
                                    abs(anc_vx * scale_x) if has_anc_vel else 0.0,
                                    float(np.max(np.abs(fl_c[..., 0]))),
                                )
                                max_fy = max(
                                    abs(cam_dy_t * scale_y),
                                    abs(float(subj_vy[t]) * scale_y),
                                    abs(anc_vy * scale_y) if has_anc_vel else 0.0,
                                    float(np.max(np.abs(fl_c[..., 1]))),
                                )
                                pad_vx = min(ws, max(16, int(math.ceil(max_fx)) + 4))
                                pad_vy = min(hs, max(16, int(math.ceil(max_fy)) + 4))
                                px0_v = max(0, cx0 - pad_vx)
                                px1_v = min(ws, cx1 + pad_vx)
                                py0_v = max(0, cy0 - pad_vy)
                                py1_v = min(hs, cy1 + pad_vy)
                                g0_c = grays_s[t - 1][cy0:cy1, cx0:cx1].astype(np.float32)
                                g1_crop = grays_s[t][py0_v:py1_v, px0_v:px1_v].astype(np.float32)
                                xx_rel = np.arange(cx0 - px0_v, cx1 - px0_v, dtype=np.float32)
                                yy_rel = np.arange(cy0 - py0_v, cy1 - py0_v, dtype=np.float32)
                                xx_s, yy_s = np.meshgrid(xx_rel, yy_rel)
                                g1_bg = cv2.remap(
                                    g1_crop,
                                    xx_s + np.float32(cam_dx_t * scale_x),
                                    yy_s + np.float32(cam_dy_t * scale_y),
                                    cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE,
                                )
                                g1_subj = cv2.remap(
                                    g1_crop,
                                    xx_s + np.float32(float(subj_vx[t]) * scale_x),
                                    yy_s + np.float32(float(subj_vy[t]) * scale_y),
                                    cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE,
                                )
                                bg_diff_c = np.abs(g1_bg - g0_c)
                                subj_diff_c = np.abs(g1_subj - g0_c)
                                if has_anc_vel:
                                    g1_anc = cv2.remap(
                                        g1_crop,
                                        xx_s + np.float32(anc_vx * scale_x),
                                        yy_s + np.float32(anc_vy * scale_y),
                                        cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_REPLICATE,
                                    )
                                    anc_diff_c = np.abs(g1_anc - g0_c)
                            cm = lbls == cid
                            # 1) Trim static-background exterior BEFORE the photometric & flow-model gate
                            if alpha_c is not None:
                                cm = cm & ~((alpha_c < np.float32(0.15)) & (bg_diff_c < np.float32(12.0)))
                                if (float(cm.sum()) / max(box_area, 1.0)) < 0.015:
                                    continue
                            assert subj_diff_c is not None and g0_c is not None and g1_crop is not None
                            assert xx_s is not None and yy_s is not None
                            med_fx = float(np.median(fl_c[..., 0][cm]))
                            med_fy = float(np.median(fl_c[..., 1][cm]))
                            # 1b) Prevent flagging coherent interior vertical chest bounce as external occlusion:
                            # vertical-only residual motion strictly bounded inside chest ROI & torso matte
                            # (does not cross chest boundary / silhouette edge).
                            rel_fx_px = (med_fx / scale_x) - ref_vx_c
                            rel_fy_px = (med_fy / scale_y) - ref_vy_c
                            touches_roi_border = bool(
                                cm[0, :].any() or cm[-1, :].any() or cm[:, 0].any() or cm[:, -1].any()
                            )
                            if (
                                not touches_roi_border
                                and abs(rel_fy_px) >= 2.2 * max(abs(rel_fx_px), 0.75)
                                and abs(rel_fy_px) <= max(20.0, 45.0 * px_per_mm)
                            ):
                                interior_torso = (
                                    True
                                    if alpha_c is None
                                    else (float(np.mean(alpha_c[cm] >= np.float32(0.5))) >= 0.92)
                                )
                                if interior_torso:
                                    fy_vals = fl_c[..., 1][cm] / scale_y
                                    mad_fy = float(np.median(np.abs(fy_vals - (med_fy / scale_y))))
                                    if mad_fy <= 0.35 * abs(rel_fy_px) + 1.5:
                                        continue
                            # 2) Boundary-inclusive evaluation mask (includes leading & trailing edges of smooth occluders)
                            cm_eval = cv2.dilate(cm.astype(np.uint8), _ELLIPSE_5X5) > 0
                            # 3) Flow-model photometric comparison using the component's DIS median motion
                            g1_flow = cv2.remap(
                                g1_crop,
                                xx_s + np.float32(med_fx),
                                yy_s + np.float32(med_fy),
                                cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE,
                            )
                            flow_diff_c = np.abs(g1_flow - g0_c)
                            p80_other = min(
                                float(np.percentile(bg_diff_c[cm], 80)),
                                float(np.percentile(subj_diff_c[cm], 80)),
                                float(np.percentile(anc_diff_c[cm], 80)) if anc_diff_c is not None else math.inf,
                            )
                            p95_other = min(
                                float(np.percentile(bg_diff_c[cm_eval], 95)),
                                float(np.percentile(subj_diff_c[cm_eval], 95)),
                                float(np.percentile(anc_diff_c[cm_eval], 95)) if anc_diff_c is not None else math.inf,
                            )
                            p95_flow = float(np.percentile(flow_diff_c[cm_eval], 95))
                            p90_flow = float(np.percentile(flow_diff_c[cm_eval], 90))
                            # Pass either (a) high-change / textured / motion-blurred occluder not contradicted by DIS flow,
                            # or (b) smooth uniform-interior occluder whose leading/trailing edges are cleanly explained by DIS flow.
                            pass_textured = (p80_other >= 14.0) and (p95_flow <= 1.45 * p95_other)
                            pass_smooth = (
                                (p95_other >= 7.5)
                                and (p90_flow <= 0.28 * p95_other)
                                and (p90_flow <= 6.0)
                                and ((p95_other - p90_flow) >= 5.5)
                            )
                            if not (pass_textured or pass_smooth):
                                continue
                            if blob_roi is None:
                                blob_roi = np.zeros((py1_v - py0_v, px1_v - px0_v), dtype=np.uint8)
                            ys_b, xs_b = np.nonzero(cm)
                            dst_x = np.clip(
                                np.round(xs_b + cx0 + med_fx).astype(np.int32) - px0_v,
                                0,
                                (px1_v - px0_v) - 1,
                            )
                            dst_y = np.clip(
                                np.round(ys_b + cy0 + med_fy).astype(np.int32) - py0_v,
                                0,
                                (py1_v - py0_v) - 1,
                            )
                            blob_roi[dst_y, dst_x] = 1
            if blob_roi is not None:
                blob_roi = cv2.morphologyEx(blob_roi, cv2.MORPH_CLOSE, _ELLIPSE_3X3)
                by_nz, bx_nz = np.nonzero(blob_roi)
                if by_nz.size > 0:
                    ry0 = max(0, int(math.floor((int(by_nz.min()) + py0_v - 1) / scale_y)))
                    ry1 = min(h, int(math.ceil((int(by_nz.max()) + py0_v + 2) / scale_y)))
                    rx0 = max(0, int(math.floor((int(bx_nz.min()) + px0_v - 1) / scale_x)))
                    rx1 = min(w, int(math.ceil((int(bx_nz.max()) + px0_v + 2) / scale_x)))
                    xs_b_up = (np.arange(rx0, rx1, dtype=np.float32) + np.float32(0.5)) * np.float32(
                        ws / float(w)
                    ) - np.float32(0.5 + px0_v)
                    ys_b_up = (np.arange(ry0, ry1, dtype=np.float32) + np.float32(0.5)) * np.float32(
                        hs / float(h)
                    ) - np.float32(0.5 + py0_v)
                    mx_b, my_b = np.meshgrid(xs_b_up, ys_b_up)
                    blob_roi_f = cv2.remap(
                        blob_roi.astype(np.float32), mx_b, my_b, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                    )
                    if use_sparse_occ:
                        blob_sub_u8 = (blob_roi_f > np.float32(0.35)).astype(np.uint8) * np.uint8(255)
                        p_blob: tuple[int, int, int, int, np.ndarray] | None = (rx0, ry0, rx1, ry1, blob_sub_u8)
                        shot_occ_patches[t] = merge_occ_patch(occ_f_patch, p_blob)
                        has_occ_frame[t] = True
                    elif occ_f_patch is None:
                        if compact_occ:
                            shot_occ[t, ry0:ry1, rx0:rx1] = (blob_roi_f > np.float32(0.35)).astype(np.uint8) * np.uint8(
                                255
                            )
                        else:
                            shot_occ[t, ry0:ry1, rx0:rx1] = (blob_roi_f > np.float32(0.35)).astype(np.float32)
                        occ_bboxes[t] = (rx0, ry0, rx1, ry1)
                        has_occ_frame[t] = True
                    else:
                        px0, py0, px1, py1, p_arr = occ_f_patch
                        shot_occ[t, py0:py1, px0:px1] = p_arr
                        if compact_occ:
                            blob_sub = (blob_roi_f > np.float32(0.35)).astype(np.uint8) * np.uint8(255)
                            np.maximum(shot_occ[t, ry0:ry1, rx0:rx1], blob_sub, out=shot_occ[t, ry0:ry1, rx0:rx1])
                        else:
                            blob_sub_f = (blob_roi_f > np.float32(0.35)).astype(np.float32)
                            np.maximum(shot_occ[t, ry0:ry1, rx0:rx1], blob_sub_f, out=shot_occ[t, ry0:ry1, rx0:rx1])
                        occ_bboxes[t] = (min(px0, rx0), min(py0, ry0), max(px1, rx1), max(py1, ry1))
                        has_occ_frame[t] = True
            elif occ_f_patch is not None:
                if use_sparse_occ:
                    shot_occ_patches[t] = occ_f_patch
                    has_occ_frame[t] = True
                else:
                    px0, py0, px1, py1, p_arr = occ_f_patch
                    shot_occ[t, py0:py1, px0:px1] = p_arr
                    occ_bboxes[t] = (px0, py0, px1, py1)
                    has_occ_frame[t] = True

        # SNR-gated observed relative vertical chest motion
        brx = int(round(140.0 * px_per_mm * scale_x))
        bry = int(round(100.0 * px_per_mm * scale_y))
        bx_0 = max(0, int(round(chest_cx_prev * scale_x - brx)))
        bx_1 = min(ws, int(round(chest_cx_prev * scale_x + brx)))
        by_0 = max(0, int(round(chest_cy_prev * scale_y - bry)))
        by_1 = min(hs, int(round(chest_cy_prev * scale_y + bry)))
        if bx_1 - bx_0 >= 8 and by_1 - by_0 >= 8:
            b_gray = grays_s[t - 1][by_0:by_1, bx_0:bx_1].astype(np.float32)
            bgx = cv2.Sobel(b_gray, cv2.CV_32F, 1, 0, ksize=3)
            bgy = cv2.Sobel(b_gray, cv2.CV_32F, 0, 1, ksize=3)
            bgmag = np.hypot(bgx, bgy)
            unocc = np.ones_like(bgmag, dtype=bool)
            if has_occ_frame[t - 1]:
                ox0 = max(0, int(math.floor(bx_0 / scale_x)))
                ox1 = min(w, int(math.ceil(bx_1 / scale_x)))
                oy0 = max(0, int(math.floor(by_0 / scale_y)))
                oy1 = min(h, int(math.ceil(by_1 / scale_y)))
                if use_sparse_occ:
                    p_prev = shot_occ_patches[t - 1]
                    if p_prev is not None and ox1 > ox0 and oy1 > oy0:
                        px0, py0, px1, py1, p_arr = p_prev
                        ix0, iy0 = max(ox0, px0), max(oy0, py0)
                        ix1, iy1 = min(ox1, px1), min(oy1, py1)
                        if ix1 > ix0 and iy1 > iy0:
                            occ_crop_f = np.zeros((oy1 - oy0, ox1 - ox0), dtype=np.float32)
                            occ_crop_f[iy0 - oy0 : iy1 - oy0, ix0 - ox0 : ix1 - ox0] = (
                                p_arr[iy0 - py0 : iy1 - py0, ix0 - px0 : ix1 - px0].astype(np.float32)
                                * np.float32(1.0 / 255.0)
                            )
                            occ_s = cv2.resize(occ_crop_f, (bx_1 - bx_0, by_1 - by_0), interpolation=cv2.INTER_AREA)
                            unocc = occ_s < 0.25
                else:
                    occ_crop = shot_occ[t - 1, oy0:oy1, ox0:ox1]
                    if occ_crop.size:
                        occ_crop_f = (
                            occ_crop.astype(np.float32) * np.float32(1.0 / 255.0)
                            if (compact_occ and occ_crop.dtype == np.uint8)
                            else occ_crop
                        )
                        occ_s = cv2.resize(occ_crop_f, (bx_1 - bx_0, by_1 - by_0), interpolation=cv2.INTER_AREA)
                        unocc = occ_s < 0.25
            if int(unocc.sum()) >= 16:
                p75 = float(np.percentile(bgmag[unocc], 75))
                hi_g = unocc & (bgmag >= max(p75, 14.0))
                if int(hi_g.sum()) >= 8:
                    vy_bust_vals = fl[by_0:by_1, bx_0:bx_1, 1][hi_g] / scale_y
                    vy_bust = float(np.median(vy_bust_vals))
                    obs_rel_vy[t] = vy_bust - subj_vy[t]
                    med_g = float(np.median(bgmag[hi_g]))
                    mad_v = float(np.median(np.abs(vy_bust_vals - vy_bust)))
                    edge_snr = float(np.clip((med_g - 14.0) / 40.0, 0.0, 1.0))
                    coherence = 1.0 / (1.0 + mad_v / 2.5)
                    obs_conf[t] = float(np.clip(edge_snr * coherence, 0.0, 1.0))

    # Apply interpolated manual patch corrections
    if use_manual_ref and len(manual_k_idx) >= 2:
        order_m = np.argsort(manual_k_idx)
        km_idx = np.asarray(manual_k_idx, dtype=np.float64)[order_m]
        km_ex = np.asarray(manual_k_err_x, dtype=np.float64)[order_m]
        km_ey = np.asarray(manual_k_err_y, dtype=np.float64)[order_m]
        all_t = np.arange(n, dtype=np.float64)
        anchor_x = anchor_x + np.interp(all_t, km_idx, km_ex)
        anchor_y = anchor_y + np.interp(all_t, km_idx, km_ey)

    # Assemble per-frame AlphaROI person mattes (reusing obs_t.person_matte when present; propagating for manual/1f pose!)
    person_mattes: list[AlphaROI | None] = [None] * n
    if ext_person_shot is not None:
        is_stream_slice = isinstance(ext_person_shot, _PersonMaskShotSlice)
        for t in range(n):
            obs_t = selected_obs[t]
            if obs_t is not None and obs_t.person_matte is not None and obs_t.person_matte.is_external:
                person_mattes[t] = obs_t.person_matte
            else:
                bb = obs_t.bbox if obs_t is not None else manual_chest_bbox(anchor_x[t], anchor_y[t], px_per_mm, w, h)
                if is_stream_slice:
                    person_mattes[t] = _lazy_external_matte_from_stream(
                        ext_person_shot._view, ext_person_shot._st + t, bb
                    )
                else:
                    person_mattes[t] = person_matte_from_full_mask(
                        ext_person_shot[t],
                        bb,
                        is_external=True,
                        preserve_native_res=True,
                    )
    elif matte_required:
        seg_kpts_ok = _seg_accepts_kpts(seg_provider) if seg_provider is not None else False
        last_valid_matte: tuple[AlphaROI, float, float] | None = None
        for t in range(n):
            obs_t = selected_obs[t]
            if obs_t is not None and obs_t.person_matte is not None:
                person_mattes[t] = obs_t.person_matte
                last_valid_matte = (obs_t.person_matte, float(anchor_x[t]), float(anchor_y[t]))
            elif seg_provider is not None and (det_method == "manual" or is_single_frame_pose):
                bb = manual_chest_bbox(anchor_x[t], anchor_y[t], px_per_mm, w, h) if det_method == "manual" else (
                    first_obs.bbox[0] + (anchor_x[t] - first_ax),
                    first_obs.bbox[1] + (anchor_y[t] - first_ay),
                    first_obs.bbox[2] + (anchor_x[t] - first_ax),
                    first_obs.bbox[3] + (anchor_y[t] - first_ay),
                )
                bb_c = (
                    max(0.0, float(bb[0])),
                    max(0.0, float(bb[1])),
                    min(float(w), float(bb[2])),
                    min(float(h), float(bb[3])),
                )
                m_t = _call_segment_person_roi(
                    seg_provider,
                    shot_u8[t],
                    bb_c,
                    obs_t.kpts_xy if obs_t is not None else None,
                    obs_t.kpts_conf if obs_t is not None else None,
                    accepts_kpts=seg_kpts_ok,
                )
                person_mattes[t] = m_t
                if m_t is not None:
                    last_valid_matte = (m_t, float(anchor_x[t]), float(anchor_y[t]))
            elif last_valid_matte is not None and obs_t is None and not is_single_frame_pose:
                # 1-frame detector blip keeps shifted matte; >=2 missing frames fail closed in Trigger #1!
                prev_m, pax, pay = last_valid_matte
                person_mattes[t] = prev_m.shifted(int(round(anchor_x[t] - pax)), int(round(anchor_y[t] - pay)))

    # Initialize frame-0 flow cleanly (no artificial 0 -> v[1] startup step kink before cumsum/cadence)
    if n >= 2:
        subj_vx[0] = subj_vx[1]
        subj_vy[0] = subj_vy[1]

    # Camera compensation + corroborated RANSAC spike/gap repair
    valid_step_frac = float(np.mean(ransac_valid)) if (n > 1 and len(ransac_valid) > 0) else 0.0
    use_ransac_comp = bool(camera_stabilize and n > 1 and valid_step_frac >= 0.60)
    if use_ransac_comp:
        repair_camera_steps(cam_dx, cam_dy, subj_vx, subj_vy, ransac_valid)
        if n >= 2:
            cam_dx[0] = cam_dx[1]
            cam_dy[0] = cam_dy[1]
    cam_cum_dx = np.zeros(n, dtype=np.float32)
    cam_cum_dy = np.zeros(n, dtype=np.float32)
    if use_ransac_comp and n >= 2:
        cam_cum_dx[1:] = np.cumsum(cam_dx[1:], dtype=np.float64).astype(np.float32)
        cam_cum_dy[1:] = np.cumsum(cam_dy[1:], dtype=np.float64).astype(np.float32)

    if n <= 1:
        cam_motion_known = True
    elif not camera_stabilize:
        cam_motion_known = False
    else:
        cam_motion_known = bool(
            use_ransac_comp
            and valid_step_frac >= 0.60
            and bool(np.all(np.isfinite(cam_dx)))
            and bool(np.all(np.isfinite(cam_dy)))
            and bool(np.all(np.isfinite(cam_cum_dx)))
            and bool(np.all(np.isfinite(cam_cum_dy)))
        )

    # Foreground stepped animation cadence detection & C1-smooth PCHIP drive reconstruction
    step_px_cad = np.hypot(subj_vx - cam_dx, subj_vy - cam_dy) if use_ransac_comp else np.hypot(subj_vx, subj_vy)
    cadence_mode, fg_hold_mask = measure_fg_cadence(
        shot_u8,
        anchor_x,
        anchor_y,
        yaw_rad,
        anchor_type,
        px_per_mm,
        step_px=step_px_cad,
        person_mattes=person_mattes,
    )
    active_idx = np.flatnonzero(~fg_hold_mask) if cadence_mode == "stepped_foreground" else np.zeros(0, dtype=np.int64)
    has_stepped_interp = cadence_mode == "stepped_foreground" and len(active_idx) >= 2
    all_t_c = np.arange(n, dtype=np.float64) if has_stepped_interp else np.zeros(0, dtype=np.float64)
    act_f = active_idx.astype(np.float64) if has_stepped_interp else np.zeros(0, dtype=np.float64)

    if not camera_stabilize:
        comp_method = "disabled"
        drive_x_px = np.cumsum(subj_vx)
        drive_y_px = np.cumsum(subj_vy)
        drive_x_px = drive_x_px - drive_x_px[0]
        drive_y_px = drive_y_px - drive_y_px[0]
        if has_stepped_interp:
            drive_x_px = _pchip_interp(all_t_c, act_f, drive_x_px[active_idx])
            drive_y_px = _pchip_interp(all_t_c, act_f, drive_y_px[active_idx])
        tracker_noise_px = estimate_high_freq_noise_px(drive_x_px, drive_y_px, fps)
    elif use_ransac_comp:
        comp_method = "ransac_similarity"
        drive_x_px = np.cumsum(subj_vx - cam_dx)
        drive_y_px = np.cumsum(subj_vy - cam_dy)
        drive_x_px = drive_x_px - drive_x_px[0]
        drive_y_px = drive_y_px - drive_y_px[0]
        if has_stepped_interp:
            drive_x_px = _pchip_interp(all_t_c, act_f, drive_x_px[active_idx])
            drive_y_px = _pchip_interp(all_t_c, act_f, drive_y_px[active_idx])
        if n >= 12:
            med_abs_cam_x = abs(float(np.median(cam_dx[1:])))
            p75_abs_cam_x = float(np.percentile(np.abs(cam_dx[1:]), 75))
            med_abs_subj_x = float(np.median(np.abs(subj_vx[1:])))
            end_drift_x_mm = abs(float(drive_x_px[-1] - drive_x_px[0])) / max(px_per_mm, 1e-4)
            strong_pan = (med_abs_cam_x >= 2.0 or p75_abs_cam_x >= 3.0) and (
                med_abs_cam_x > 1.5 * max(med_abs_subj_x, 0.5)
            )
            drift_pan = end_drift_x_mm > 150.0 and p75_abs_cam_x >= 2.0
            if strong_pan or drift_pan:
                drive_x_px = zero_phase_bandpass(drive_x_px, fps, 0.75, 4.5)
        tracker_noise_px = estimate_high_freq_noise_px(drive_x_px, drive_y_px, fps)
    else:
        comp_method = "bandpass_fallback"
        raw_x = np.cumsum(subj_vx)
        raw_y = np.cumsum(subj_vy)
        raw_x = raw_x - raw_x[0]
        raw_y = raw_y - raw_y[0]
        if has_stepped_interp:
            raw_x = _pchip_interp(all_t_c, act_f, raw_x[active_idx])
            raw_y = _pchip_interp(all_t_c, act_f, raw_y[active_idx])
        tracker_noise_px = estimate_high_freq_noise_px(raw_x, raw_y, fps)
        drive_x_px = zero_phase_bandpass(raw_x, fps, 0.75, 4.5)
        drive_y_px = zero_phase_bandpass(raw_y, fps, 0.75, 4.5)

    obs_rel_y_cum = np.cumsum(obs_rel_vy)
    if has_stepped_interp:
        obs_rel_y_cum = _pchip_interp(all_t_c, act_f, obs_rel_y_cum[active_idx])

    drive_x_m = (drive_x_px / max(px_per_mm, 1e-4)) * 0.001
    drive_y_m = (-drive_y_px / max(px_per_mm, 1e-4)) * 0.001
    drive_z_m = np.zeros(n, dtype=np.float64)
    observed_rel_y_px = zero_phase_bandpass(obs_rel_y_cum, fps, 0.8, 4.5) if n >= 6 else obs_rel_y_cum

    # Bounded, temporally smoothed, volume-independent anterior contour registration on side / 3-4 views.
    # Strictly runs AFTER rigid upper-thorax drive_x_m/drive_y_m computation so bust bounce never enters thorax drive!
    if anchor_type == "thorax_midline" and n >= 1:
        w_ant_arr = np.zeros(n, dtype=np.float64)
        dx_ant_raw = np.full(n, np.nan, dtype=np.float64)
        dy_ant_raw = np.full(n, np.nan, dtype=np.float64)
        tilt_rad_ant = math.radians(tilt_deg)
        ct_ant, st_ant = math.cos(tilt_rad_ant), math.sin(tilt_rad_ant)
        # Canonical volume-independent N3 reference (534.21 mL none: |x|=104.0 mm, y=-0.02 mm, z=118.4 mm)
        y_n3_canon = -0.02
        z_n3_canon = 118.4
        z_t_canon = z_n3_canon * ct_ant + y_n3_canon * st_ant
        y_t_canon = -z_n3_canon * st_ant + y_n3_canon * ct_ant
        v_n3_canon = -y_t_canon

        for lt in range(n):
            yt = float(yaw_rad[lt])
            abs_yaw_deg = abs(math.degrees(math.atan2(math.sin(yt), math.cos(yt))))
            if not (40.0 < abs_yaw_deg < 105.0):
                continue
            w_ant = float(smoothstep(abs_yaw_deg, 40.0, 65.0) * (1.0 - smoothstep(abs_yaw_deg, 95.0, 105.0)))
            if w_ant <= 1e-4:
                continue
            # Assign w_ant BEFORE any continue checks so occluded/missing-matte gaps actually receive interpolated values!
            w_ant_arr[lt] = w_ant

            m_roi = person_mattes[lt]
            if m_roi is None or m_roi.mask_f32.size == 0 or not bool(np.all(np.isfinite(m_roi.mask_f32))):
                continue
            ax_base = float(anchor_x[lt])
            ay_base = float(anchor_y[lt])
            ny_t = ay_base - 130.0 * px_per_mm
            by0 = max(0, int(round(ny_t + 60.0 * px_per_mm)))
            by1 = min(h, int(round(ny_t + 165.0 * px_per_mm)))
            if by1 - by0 < 4:
                continue
            mx0 = max(0, min(w, int(m_roi.x0)))
            my0 = max(0, min(h, int(m_roi.y0)))
            mx1 = max(mx0, min(w, int(m_roi.x1)))
            my1 = max(my0, min(h, int(m_roi.y1)))
            iy0 = max(by0, my0)
            iy1 = min(by1, my1)
            dir_x = 1.0 if math.sin(yt) >= 0.0 else -1.0
            if dir_x > 0.0:
                sx0_f = max(mx0, int(math.floor(ax_base - 20.0 * px_per_mm)))
                sx1_f = min(mx1, int(math.ceil(ax_base + 210.0 * px_per_mm)))
            else:
                sx0_f = max(mx0, int(math.floor(ax_base - 210.0 * px_per_mm)))
                sx1_f = min(mx1, int(math.ceil(ax_base + 20.0 * px_per_mm)))
            if iy1 - iy0 < 4 or sx1_f - sx0_f < 4:
                continue
            # Sub-pixel exact cv2.remap sampling from m_roi.mask_f32 into full-frame coords
            mh, mw = m_roi.mask_f32.shape[:2]
            roi_h = max(1.0, float(m_roi.y1 - m_roi.y0))
            roi_w = max(1.0, float(m_roi.x1 - m_roi.x0))
            xs_ant = (np.arange(sx0_f, sx1_f, dtype=np.float32) - np.float32(m_roi.x0) + np.float32(0.5)) * np.float32(
                mw / roi_w
            ) - np.float32(0.5)
            ys_ant = (np.arange(iy0, iy1, dtype=np.float32) - np.float32(m_roi.y0) + np.float32(0.5)) * np.float32(
                mh / roi_h
            ) - np.float32(0.5)
            gx_ant, gy_ant = np.meshgrid(xs_ant, ys_ant)
            band_alpha = cv2.remap(
                m_roi.mask_f32.astype(np.float32, copy=False),
                gx_ant,
                gy_ant,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
            fg_band = band_alpha > np.float32(0.50)
            # Subtract occlusion mask (occ > 0.35) so raised arms/hands are ignored
            if has_occ_frame[lt]:
                if use_sparse_occ:
                    p_occ = shot_occ_patches[lt]
                    if p_occ is not None:
                        px0, py0, px1, py1, p_arr = p_occ
                        ox0, oy0 = max(sx0_f, px0), max(iy0, py0)
                        ox1, oy1 = min(sx1_f, px1), min(iy1, py1)
                        if ox1 > ox0 and oy1 > oy0:
                            occ_sub = p_arr[oy0 - py0 : oy1 - py0, ox0 - px0 : ox1 - px0]
                            occ_thr = 90 if occ_sub.dtype == np.uint8 else 0.35
                            fg_band[oy0 - iy0 : oy1 - iy0, ox0 - sx0_f : ox1 - sx0_f] &= occ_sub <= occ_thr
                elif shot_occ.size > 0:
                    occ_sub = shot_occ[lt, iy0:iy1, sx0_f:sx1_f]
                    occ_thr = 90 if (compact_occ and occ_sub.dtype == np.uint8) else 0.35
                    fg_band &= occ_sub <= occ_thr

            # Vectorized anterior contour extraction (zero per-row Python loop!)
            has_fg_row = fg_band.any(axis=1)
            if int(has_fg_row.sum()) < 4:
                continue
            fg_valid = fg_band[has_fg_row]
            if dir_x > 0.0:
                col_ext = (fg_valid.shape[1] - 1) - np.argmax(fg_valid[:, ::-1], axis=1)
            else:
                col_ext = np.argmax(fg_valid, axis=1)
            rx_arr = float(sx0_f) + col_ext.astype(np.float64)
            ry_arr = float(iy0) + np.flatnonzero(has_fg_row).astype(np.float64)

            x_sil = dir_x * float(np.percentile(dir_x * rx_arr, 95))
            apex_mask = np.abs(rx_arr - x_sil) <= 3.0
            if bool(apex_mask.any()):
                y_sil_apex = float(np.mean(ry_arr[apex_mask]))
            else:
                y_sil_apex = float(ry_arr[int(np.argmin(np.abs(rx_arr - x_sil)))])

            x_n3 = -dir_x * 104.0
            u_n3_canon = x_n3 * math.cos(yt) + z_t_canon * math.sin(yt)
            raw_dx = (x_sil - (u_n3_canon + dir_x * 4.0) * px_per_mm) - ax_base
            clamped_fwd = float(np.clip(dir_x * raw_dx, 0.0, 115.0 * px_per_mm))
            raw_dy = (y_sil_apex - v_n3_canon * px_per_mm) - ay_base
            dx_ant_raw[lt] = dir_x * clamped_fwd
            dy_ant_raw[lt] = float(np.clip(raw_dy, -35.0 * px_per_mm, 35.0 * px_per_mm))

        valid_ant = np.flatnonzero(np.isfinite(dx_ant_raw))
        if valid_ant.size > 0:
            v_dx = dx_ant_raw[valid_ant]
            v_dy = dy_ant_raw[valid_ant]
            # Slower temporal smoothing on anterior anchor adjustment (especially dy) so 1.5..4 Hz
            # vertical bust bounce is NEVER absorbed into anchor_y!
            eff_fps_ant = max(float(fps), 1.0)
            target_win_x = max(7, int(round(0.45 * eff_fps_ant)) | 1)
            target_win_y = max(15, int(round(0.85 * eff_fps_ant)) | 1)

            if valid_ant.size >= target_win_x:
                half_x = target_win_x // 2
                pad_dx = np.pad(v_dx, half_x, mode="edge")
                sm_dx = np.median(np.lib.stride_tricks.sliding_window_view(pad_dx, target_win_x), axis=1)
            elif valid_ant.size >= 5:
                win_x_eff = int(valid_ant.size) if valid_ant.size % 2 == 1 else int(valid_ant.size) - 1
                half_x = win_x_eff // 2
                pad_dx = np.pad(v_dx, half_x, mode="edge")
                sm_dx = np.median(np.lib.stride_tricks.sliding_window_view(pad_dx, win_x_eff), axis=1)
            else:
                sm_dx = np.full(valid_ant.size, float(np.median(v_dx)), dtype=np.float64)

            if valid_ant.size >= target_win_y:
                half_y = target_win_y // 2
                pad_dy = np.pad(v_dy, half_y, mode="edge")
                sm_dy = np.median(np.lib.stride_tricks.sliding_window_view(pad_dy, target_win_y), axis=1)
            else:
                # Shot-wide median on short side segments prevents absorbing vertical bust bounce into anchor_y
                sm_dy = np.full(valid_ant.size, float(np.median(v_dy)), dtype=np.float64)

            # Interpolate smoothly across occluded / missing-matte gaps for all frames with w_ant > 0
            all_t_ant = np.arange(n, dtype=np.float64)
            va_f = valid_ant.astype(np.float64)
            dx_ant_all = np.interp(all_t_ant, va_f, sm_dx)
            dy_ant_all = np.interp(all_t_ant, va_f, sm_dy)
            ant_pos = w_ant_arr > 0.0
            anchor_x[ant_pos] += w_ant_arr[ant_pos] * dx_ant_all[ant_pos]
            anchor_y[ant_pos] += w_ant_arr[ant_pos] * dy_ant_all[ant_pos]

    occ_coverage, is_quasi_static = compute_occ_metrics_for_shot(
        shot_occ,
        anchor_x,
        anchor_y,
        anchor_type,
        yaw_rad,
        px_per_mm,
        subj_vx=subj_vx,
        subj_vy=subj_vy,
        has_occ_frame=has_occ_frame,
        occ_bboxes=occ_bboxes,
        occ_is_u8_255=(compact_occ or use_sparse_occ),
        occ_patches=(shot_occ_patches if use_sparse_occ else None),
        frame_shape=(h, w),
        fps=fps,
    )

    vis_raw = np.array(
        [
            compute_framing_visibility(
                float(anchor_x[t]), float(anchor_y[t]), anchor_type, float(yaw_rad[t]), px_per_mm, w, h, margin_px=12.0
            )
            for t in range(n)
        ],
        dtype=np.float32,
    )
    if n >= 5:
        kern = np.array([0.15, 0.20, 0.30, 0.20, 0.15], dtype=np.float32)
        vis_smooth = np.convolve(np.pad(vis_raw, 2, mode="edge"), kern, mode="valid")
    else:
        vis_smooth = vis_raw
    w_visible = smoothstep(vis_smooth, 0.25, 0.75).astype(np.float32)

    if float(np.max(vis_raw)) < 0.25:
        return (
            _make_ineligible_shot(
                st,
                en,
                "SKIPPED_CHEST_OUT_OF_FRAME: projected chest region lies outside frame boundaries.",
                det_method,
                person_count,
                selected_tid,
                has_ext_occ,
                detected_people_f0=detected_people_f0,
                bg_lock_mode=bg_lock_mode,
                all_people_boxes_by_frame=all_people_boxes_by_frame,
            ),
            shot_occ,
        )

    # All 6 fail-closed triggers -> hard-clamped structural failures + asymmetric ramp w_track[t]
    crossing_flags = detect_ambiguous_crossing(selected_obs, other_tracks, ppm_series)
    fc_cam_dx = cam_dx if use_ransac_comp else None
    fc_cam_dy = cam_dy if use_ransac_comp else None
    w_track, matte_collapse_flags, crossing_out, fc_reasons = compute_fail_closed_w_track(
        selected_obs=selected_obs,
        anchor_x=anchor_x,
        anchor_y=anchor_y,
        ppm_series=ppm_series,
        yaw_rad=yaw_rad,
        width=w,
        height=h,
        det_method=det_method,
        matte_required=matte_required,
        person_mattes=person_mattes,
        crossing_flags=crossing_flags,
        manual_lost_flags=manual_lost_flags if manual_loss_guard else None,
        is_single_frame_pose=is_single_frame_pose,
        cam_dx=fc_cam_dx,
        cam_dy=fc_cam_dy,
    )
    if matte_required and bool(np.any(matte_collapse_flags)):
        w_track_no_matte, _, _, _ = compute_fail_closed_w_track(
            selected_obs=selected_obs,
            anchor_x=anchor_x,
            anchor_y=anchor_y,
            ppm_series=ppm_series,
            yaw_rad=yaw_rad,
            width=w,
            height=h,
            det_method=det_method,
            matte_required=False,
            person_mattes=None,
            crossing_flags=crossing_flags,
            manual_lost_flags=manual_lost_flags if manual_loss_guard else None,
            is_single_frame_pose=is_single_frame_pose,
            cam_dx=fc_cam_dx,
            cam_dy=fc_cam_dy,
        )
    else:
        w_track_no_matte = None
    manual_tracking_lost_frames = int(np.sum(manual_lost_flags)) if manual_loss_guard else 0

    if float(np.max(w_yaw_arr)) < 0.05:
        return (
            _make_ineligible_shot(
                st,
                en,
                "SKIPPED_BACK_VIEW_ONLY: subject faces away from camera across entire shot.",
                det_method,
                person_count,
                selected_tid,
                has_ext_occ,
                detected_people_f0=detected_people_f0,
                bg_lock_mode=bg_lock_mode,
                all_people_boxes_by_frame=all_people_boxes_by_frame,
            ),
            shot_occ,
        )

    pose_list: list[dict[str, tuple[float, float, float]] | None] = [
        (o.keypoints if o is not None and o.keypoints else None) for o in selected_obs
    ]

    observed_frame_indices = tuple(sorted({st + int(o.frame_idx) for o in valid_obs if 0 <= int(o.frame_idx) < n}))
    boxes_by_frame_copy = (
        {gf: list(boxes) for gf, boxes in all_people_boxes_by_frame.items()}
        if all_people_boxes_by_frame
        else {}
    )

    shot = ShotTrack(
        start=st,
        end=en,
        eligible=True,
        reason=f"ELIGIBLE ({det_method}, view={rep_view}, comp={comp_method}, px_per_mm={px_per_mm:.2f})",
        detection_method=det_method,
        person_count=person_count,
        selected_track=selected_tid,
        px_per_mm=px_per_mm,
        anchor_type=anchor_type,
        anchor_x_px=anchor_x,
        anchor_y_px=anchor_y,
        drive_x_m=drive_x_m,
        drive_y_m=drive_y_m,
        drive_z_m=drive_z_m,
        yaw_rad=yaw_rad,
        view_angle=rep_view,
        chest_tilt_deg=tilt_deg,
        camera_comp_method=comp_method,
        tracker_noise_px=tracker_noise_px,
        observed_rel_y_px=observed_rel_y_px,
        observed_conf=obs_conf,
        occ_coverage=occ_coverage,
        is_quasi_static_occ=is_quasi_static,
        has_external_matte=has_ext_occ,
        w_track=w_track,
        w_yaw=w_yaw_arr,
        w_pose=w_pose_arr,
        w_visible=w_visible,
        thorax_roi_f0=thorax_roi_f0,
        pose_per_frame=pose_list,
        manual_tracking_lost_frames=manual_tracking_lost_frames,
        cadence_mode=cadence_mode,
        fg_hold_mask=fg_hold_mask,
        person_mattes=person_mattes,
        bg_lock_mode=bg_lock_mode,
        matte_active=bool(matte_required),
        matte_collapse_flags=matte_collapse_flags,
        crossing_flags=crossing_out,
        fail_closed_reasons=fc_reasons,
        observed_frame_indices=observed_frame_indices,
        all_people_boxes_by_frame=boxes_by_frame_copy,
        w_track_no_matte=w_track_no_matte,
        cam_cum_dx=cam_cum_dx,
        cam_cum_dy=cam_cum_dy,
        cam_motion_known=cam_motion_known,
        detected_people_f0=detected_people_f0
        if detected_people_f0
        else [
            {
                "track_id": selected_tid,
                "bbox": [float(thorax_roi_f0[0]), float(thorax_roi_f0[1]), float(thorax_roi_f0[2]), float(thorax_roi_f0[3])],
                "anchor_xy": [round(float(anchor_x[0]), 1), round(float(anchor_y[0]), 1)],
                "view_angle": rep_view,
                "px_per_mm": round(float(px_per_mm), 3),
                "has_torso_anchor": True,
                "persistent": True,
            }
        ],
    )
    return shot, shot_occ


def _build_all_people_boxes_by_frame(
    st: int,
    n: int,
    canonical_tracks: list[list[PersonObs]],
    raw_tracks: list[list[PersonObs]],
    obs_by_frame: list[list[PersonObs]],
) -> dict[int, list[tuple[int, float, float, float, float]]]:
    """Build gap-bridged, +-1-padded global-frame person boxes for every frame in a multi-person shot."""
    if len(canonical_tracks) <= 1 or n <= 0:
        return {}
    boxes_by_frame: dict[int, list[tuple[int, float, float, float, float]]] = {
        st + t: [] for t in range(n)
    }
    seen_obs_ids: set[int] = set()

    # 1) Canonical tracks: linearly bridge 1..3-frame interior dropouts (1 < t2 - t1 <= 4)
    #    and pad +-1 boundary frame at the start/end of each observed run within [0, n-1].
    for cid, tr in enumerate(canonical_tracks):
        obs_by_t: dict[int, tuple[float, float, float, float]] = {}
        for o in tr:
            seen_obs_ids.add(id(o))
            ti = int(o.frame_idx)
            if 0 <= ti < n:
                bx0_c, by0_c, bx1_c, by1_c = o.bbox
                obs_by_t[ti] = (float(bx0_c), float(by0_c), float(bx1_c), float(by1_c))
        if not obs_by_t:
            continue

        t_sorted = sorted(obs_by_t.keys())
        filled: dict[int, tuple[float, float, float, float]] = dict(obs_by_t)

        for t1, t2 in zip(t_sorted, t_sorted[1:]):
            gap = t2 - t1
            if 1 < gap <= 4:
                b1 = obs_by_t[t1]
                b2 = obs_by_t[t2]
                inv_g = 1.0 / float(gap)
                for tm in range(t1 + 1, t2):
                    a = float(tm - t1) * inv_g
                    filled[tm] = (
                        b1[0] + a * (b2[0] - b1[0]),
                        b1[1] + a * (b2[1] - b1[1]),
                        b1[2] + a * (b2[2] - b1[2]),
                        b1[3] + a * (b2[3] - b1[3]),
                    )

        run_ts = sorted(filled.keys())
        pad_entries: dict[int, tuple[float, float, float, float]] = {}
        run_start = run_ts[0]
        prev_t = run_ts[0]
        for ti in run_ts[1:]:
            if ti != prev_t + 1:
                if run_start - 1 >= 0 and (run_start - 1) not in filled:
                    pad_entries[run_start - 1] = filled[run_start]
                if prev_t + 1 < n and (prev_t + 1) not in filled:
                    pad_entries[prev_t + 1] = filled[prev_t]
                run_start = ti
            prev_t = ti
        if run_start - 1 >= 0 and (run_start - 1) not in filled:
            pad_entries[run_start - 1] = filled[run_start]
        if prev_t + 1 < n and (prev_t + 1) not in filled:
            pad_entries[prev_t + 1] = filled[prev_t]
        filled.update(pad_entries)

        for ti, (bx0_c, by0_c, bx1_c, by1_c) in filled.items():
            boxes_by_frame[st + ti].append((cid, bx0_c, by0_c, bx1_c, by1_c))

    # 2) Any untracked person detections outside canonical_tracks get unique negative cids (-1, -2, ...)
    next_synth_cid = -1
    for raw_tr in raw_tracks:
        untracked_by_t: dict[int, tuple[float, float, float, float]] = {}
        for o in raw_tr:
            if id(o) in seen_obs_ids:
                continue
            seen_obs_ids.add(id(o))
            ti = int(o.frame_idx)
            if 0 <= ti < n:
                bx0_c, by0_c, bx1_c, by1_c = o.bbox
                untracked_by_t[ti] = (float(bx0_c), float(by0_c), float(bx1_c), float(by1_c))
        if not untracked_by_t:
            continue
        synth_cid = next_synth_cid
        next_synth_cid -= 1
        for ti, (bx0_c, by0_c, bx1_c, by1_c) in untracked_by_t.items():
            boxes_by_frame[st + ti].append((synth_cid, bx0_c, by0_c, bx1_c, by1_c))

    for frame_obs in obs_by_frame:
        for o in frame_obs:
            if id(o) in seen_obs_ids:
                continue
            seen_obs_ids.add(id(o))
            ti = int(o.frame_idx)
            if 0 <= ti < n:
                synth_cid = next_synth_cid
                next_synth_cid -= 1
                bx0_c, by0_c, bx1_c, by1_c = o.bbox
                boxes_by_frame[st + ti].append((synth_cid, float(bx0_c), float(by0_c), float(bx1_c), float(by1_c)))

    for boxes_gf in boxes_by_frame.values():
        boxes_gf.sort(key=lambda item: item[0])
    return boxes_by_frame


def _resolve_shot_tracklets(
    perceptions: list[FramePerception],
    st: int,
    n: int,
    h: int,
    w: int,
    *,
    target_track: int,
    roi_mode: str,
    is_single_frame_pose: bool,
    analyze_all_people: bool,
) -> dict[str, Any]:
    """Convert Layer 1 FramePerceptions into canonical tracklets, selection indices, and early-ineligible status."""
    obs_by_frame: list[list[PersonObs]] = []
    all_people_boxes: list[list[tuple[float, float, float, float]]] = [[] for _ in range(n)]
    obs_to_perc: dict[int, tuple[int, PersonPerception]] = {}
    for fp in perceptions:
        t = int(fp.frame_idx)
        if not (0 <= t < n):
            continue
        frame_obs: list[PersonObs] = []
        for p in fp.people:
            o = _person_perception_to_obs(t, p, h)
            all_people_boxes[t].append(o.bbox)
            obs_to_perc[id(o)] = (t, p)
            frame_obs.append(o)
        obs_by_frame.append(frame_obs)

    if not any(obs_by_frame):
        method = "manual" if roi_mode == "manual" else "onnx_yolox_rtmpose"
        return {
            "early_ineligible": (
                "SKIPPED_NO_SUBJECT_DETECTED: no credible human torso detected in shot.",
                method,
                0,
                target_track,
                None,
                None,
            )
        }

    is_manual = roi_mode == "manual" and any(o.method == "manual" for fo in obs_by_frame for o in fo)
    raw_tracks = match_tracklets(obs_by_frame, w, h, max_stale_frames=30)

    # Apply 3-frame persistence filter to remove 1-2 frame detector blips (never drops single-frame pose or manual!)
    if is_manual or is_single_frame_pose:
        tracks = raw_tracks
    else:
        tracks = filter_persistent_tracklets(raw_tracks, n, min_frames=3, is_single_frame_pose=False)

    # Separate conservative multi-person safety evidence from 3-frame target persistence!
    safety_tracks = filter_safety_tracklets(
        raw_tracks,
        obs_by_frame,
        tracks,
        is_single_frame_pose=is_single_frame_pose,
        is_manual=is_manual,
    )

    # Unified canonical track ID namespace across safety_tracks, detected_people_f0, target_track & sub_tracks
    canonical_tracks = safety_tracks
    persistent_obj_ids = {id(tr) for tr in tracks}
    persistent_ids: set[int] = {
        cid for cid, tr in enumerate(canonical_tracks) if id(tr) in persistent_obj_ids
    }
    person_count = len(canonical_tracks)
    det_people_f0 = summarize_detected_people(canonical_tracks)
    for rec in det_people_f0:
        rec["persistent"] = int(rec.get("track_id", -1)) in persistent_ids

    # Populate gap-bridged, +-1-padded global-frame bounding boxes for ALL people whenever person_count > 1
    # (attached to every returned ShotTrack regardless of target_track, analyze_all_people, or eligibility!).
    all_people_boxes_by_frame = _build_all_people_boxes_by_frame(
        st, n, canonical_tracks, raw_tracks, obs_by_frame
    )

    if not persistent_ids:
        det_method_s = canonical_tracks[0][0].method if canonical_tracks else "onnx_yolox_rtmpose"
        if target_track >= 0 and canonical_tracks:
            if target_track >= len(canonical_tracks):
                return {
                    "early_ineligible": (
                        f"SKIPPED_TARGET_TRACK_OUT_OF_RANGE: target_track={target_track} out of range (person_count={person_count}).",
                        det_method_s,
                        person_count,
                        target_track,
                        det_people_f0,
                        all_people_boxes_by_frame,
                    )
                }
            return {
                "early_ineligible": (
                    f"SKIPPED_TARGET_TRACK_TRANSIENT: track #{target_track} is transient/non-persistent.",
                    det_method_s,
                    person_count,
                    target_track,
                    det_people_f0,
                    all_people_boxes_by_frame,
                )
            }
        if person_count >= 2 and target_track < 0 and not analyze_all_people:
            return {
                "early_ineligible": (
                    f"SKIPPED_MULTI_PERSON_NO_TARGET: detected {person_count} people in shot; set target_track >= 0.",
                    det_method_s,
                    person_count,
                    -1,
                    det_people_f0,
                    all_people_boxes_by_frame,
                )
            }
        return {
            "early_ineligible": (
                "SKIPPED_TRANSIENT_DETECTION: detections persisted < 3 frames.",
                det_method_s,
                person_count,
                target_track,
                det_people_f0,
                all_people_boxes_by_frame,
            )
        }

    # Separate torso-anchored persistent tracks vs partial face-only observations (partial still counts for multi-person fail-closed!)
    sorted_persistent_ids = sorted(persistent_ids)
    torso_track_ids = [cid for cid in sorted_persistent_ids if any(o.has_torso_anchor for o in canonical_tracks[cid])]
    det_method = canonical_tracks[sorted_persistent_ids[0]][0].method

    if target_track >= 0:
        if target_track >= len(canonical_tracks):
            return {
                "early_ineligible": (
                    f"SKIPPED_TARGET_TRACK_OUT_OF_RANGE: target_track={target_track} out of range (person_count={person_count}).",
                    det_method,
                    person_count,
                    target_track,
                    det_people_f0,
                    all_people_boxes_by_frame,
                )
            }
        if target_track not in persistent_ids:
            return {
                "early_ineligible": (
                    f"SKIPPED_TARGET_TRACK_TRANSIENT: track #{target_track} is transient/non-persistent.",
                    det_method,
                    person_count,
                    target_track,
                    det_people_f0,
                    all_people_boxes_by_frame,
                )
            }
        chosen_tr = [o for o in canonical_tracks[target_track] if o.has_torso_anchor]
        if not chosen_tr:
            return {
                "early_ineligible": (
                    f"SKIPPED_NO_UPPER_BODY_KEYPOINTS: target_track={target_track} lacks torso keypoints.",
                    det_method,
                    person_count,
                    target_track,
                    det_people_f0,
                    all_people_boxes_by_frame,
                )
            }
        selected_indices = [(target_track, chosen_tr)]
    elif not torso_track_ids:
        return {
            "early_ineligible": (
                "SKIPPED_NO_UPPER_BODY_KEYPOINTS: detected person lacks shoulder/neck keypoints.",
                det_method,
                person_count,
                target_track,
                det_people_f0,
                all_people_boxes_by_frame,
            )
        }
    elif person_count > 1 and not analyze_all_people:
        return {
            "early_ineligible": (
                f"SKIPPED_MULTI_PERSON_NO_TARGET: detected {person_count} people in shot; set target_track >= 0.",
                det_method,
                person_count,
                -1,
                det_people_f0,
                all_people_boxes_by_frame,
            )
        }
    elif analyze_all_people:
        selected_indices = [
            (cid, [o for o in canonical_tracks[cid] if o.has_torso_anchor])
            for cid in torso_track_ids
        ]
    else:
        tid0 = torso_track_ids[0]
        selected_indices = [(tid0, [o for o in canonical_tracks[tid0] if o.has_torso_anchor])]

    return {
        "early_ineligible": None,
        "obs_by_frame": obs_by_frame,
        "all_people_boxes": all_people_boxes,
        "obs_to_perc": obs_to_perc,
        "is_manual": is_manual,
        "canonical_tracks": canonical_tracks,
        "person_count": person_count,
        "det_people_f0": det_people_f0,
        "all_people_boxes_by_frame": all_people_boxes_by_frame,
        "det_method": det_method,
        "selected_indices": selected_indices,
    }


def _analyze_single_shot(
    shot_u8: np.ndarray,
    st: int,
    en: int,
    fps: float,
    *,
    perceptions: list[FramePerception],
    seg_provider: Any,
    ext_occ_shot: np.ndarray | None,
    ext_person_shot: np.ndarray | None,
    bg_lock_mode: str,
    matte_required: bool,
    target_track: int,
    roi_mode: str,
    view_angle: str,
    camera_stabilize: bool,
    chest_tilt_deg: float,
    is_single_frame_pose: bool,
    analyze_all_people: bool,
    compact_occ: bool,
    occ_out: np.ndarray | None,
    sparse_occ: bool,
    occ_patches_out: list[tuple[int, int, int, int, np.ndarray] | None] | None,
    resolved_tracklets: dict[str, Any] | None = None,
    grays_s_override: list[np.ndarray] | None = None,
) -> tuple[ShotTrack, np.ndarray]:
    n, h, w = shot_u8.shape[:3]
    has_ext_occ = ext_occ_shot is not None
    if has_ext_occ and occ_out is not None and ext_occ_shot is not None and not np.shares_memory(occ_out, ext_occ_shot):
        _fill_occ_from_ext_occ(occ_out, ext_occ_shot, compact_occ)

    resolved = (
        resolved_tracklets
        if resolved_tracklets is not None
        else _resolve_shot_tracklets(
            perceptions,
            st,
            n,
            h,
            w,
            target_track=target_track,
            roi_mode=roi_mode,
            is_single_frame_pose=is_single_frame_pose,
            analyze_all_people=analyze_all_people,
        )
    )
    early_inel = resolved.get("early_ineligible")
    if early_inel is not None:
        reason_i, method_i, pcount_i, tid_i, det_f0_i, boxes_i = early_inel
        return (
            _make_ineligible_shot(
                st,
                en,
                reason_i,
                method_i,
                pcount_i,
                tid_i,
                has_ext_occ,
                detected_people_f0=det_f0_i,
                bg_lock_mode=bg_lock_mode,
                all_people_boxes_by_frame=boxes_i,
            ),
            occ_out if occ_out is not None else np.zeros((0, 0, 0), dtype=np.uint8),
        )

    obs_by_frame: list[list[PersonObs]] = resolved["obs_by_frame"]
    all_people_boxes: list[list[tuple[float, float, float, float]]] = resolved["all_people_boxes"]
    is_manual: bool = resolved["is_manual"]
    canonical_tracks: list[list[PersonObs]] = resolved["canonical_tracks"]
    person_count: int = resolved["person_count"]
    det_people_f0: list[dict[str, Any]] = resolved["det_people_f0"]
    all_people_boxes_by_frame: dict[int, list[tuple[int, float, float, float, float]]] = resolved["all_people_boxes_by_frame"]
    det_method: str = resolved["det_method"]
    selected_indices: list[tuple[int, list[PersonObs]]] = resolved["selected_indices"]

    # Precompute downscaled grayscale sequence, camera RANSAC similarity, and (for multi-person) DIS flow ONCE per shot!
    max_side = max(h, w)
    scale_ds = min(1.0, 384.0 / float(max(max_side, 1)))
    ws = max(32, int(round(w * scale_ds)))
    hs = max(32, int(round(h * scale_ds)))
    scale_x = ws / float(w)
    scale_y = hs / float(h)
    scale_inv = 1.0 / max(0.5 * (scale_x + scale_y), 1e-6)
    if grays_s_override is not None:
        grays_s: list[np.ndarray] = list(grays_s_override)
    else:
        grays_s = []
        for t in range(n):
            g_full = cv2.cvtColor(shot_u8[t], cv2.COLOR_RGB2GRAY)
            grays_s.append(cv2.resize(g_full, (ws, hs), interpolation=cv2.INTER_AREA) if scale_ds < 0.999 else g_full)

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    shot_flows: list[np.ndarray | None] | None = None
    est_flow_bytes = max(0, n - 1) * hs * ws * 8
    if n > 1 and len(selected_indices) > 1 and est_flow_bytes <= _MAX_SHOT_FLOW_CACHE_BYTES:
        shot_flows = [None] + [dis.calc(grays_s[t_f - 1], grays_s[t_f], None) for t_f in range(1, n)]

    shot_cam_M: list[tuple[bool, np.ndarray | None]] | None = None
    if camera_stabilize and n > 1 and not is_manual and not is_single_frame_pose:
        obs_by_t_map: dict[int, list[PersonObs]] = {}
        for fo in obs_by_frame:
            if fo:
                obs_by_t_map[int(fo[0].frame_idx)] = fo
        shot_cam_M = [(False, None)]
        for t_c in range(1, n):
            prev_obs_list = obs_by_t_map.get(t_c - 1) or obs_by_t_map.get(0) or []
            sboxes_c: list[tuple[int, int, int, int]] = []
            for o_p in prev_obs_list:
                o_ppm = max(float(o_p.px_per_mm), 0.15)
                cx_p = float(o_p.torso_xy[0]) * scale_x
                cy_p = float(o_p.torso_xy[1]) * scale_y
                pad_x = int(round(260.0 * o_ppm * scale_x))
                pad_top = int(round(320.0 * o_ppm * scale_y))
                pad_bot = int(round(260.0 * o_ppm * scale_y))
                sboxes_c.append(
                    (
                        int(round(cx_p - pad_x)),
                        int(round(cy_p - pad_top)),
                        int(round(cx_p + pad_x)),
                        int(round(cy_p + pad_bot)),
                    )
                )
                bx0_p, by0_p, bx1_p, by1_p = o_p.bbox
                sboxes_c.append(
                    (
                        int(round(bx0_p * scale_x)) - 8,
                        int(round(by0_p * scale_y)) - 8,
                        int(round(bx1_p * scale_x)) + 8,
                        int(round(by1_p * scale_y)) + 8,
                    )
                )
            shot_cam_M.append(compute_camera_similarity_step(grays_s[t_c - 1], grays_s[t_c], sboxes_c, scale_inv))

    sub_tracks: list[ShotTrack] = []
    primary_shot: ShotTrack | None = None
    last_occ = occ_out if occ_out is not None else np.zeros((0, 0, 0), dtype=np.uint8)
    multi_sel = len(selected_indices) > 1
    wrap_multi = multi_sel or (analyze_all_people and person_count > 1)

    for idx_sel, (tid, tr_obs) in enumerate(selected_indices):
        orig_tr = canonical_tracks[tid]
        others = [tr for tr in canonical_tracks if tr is not orig_tr]
        if idx_sel == 0:
            sub_occ_out = occ_out
            sub_sparse = sparse_occ
            sub_patches = occ_patches_out
        elif has_ext_occ:
            sub_occ_out = occ_out
            sub_sparse = False
            sub_patches = None
        else:
            # Compute additional sub-tracks' occlusion as tiny sparse uint8 patches, then union into occ_out / occ_patches_out!
            sub_occ_out = None
            sub_sparse = True
            sub_patches = [None] * n

        s_t, sub_occ_ret = _build_track_from_obs(
            shot_u8,
            st,
            en,
            fps,
            grays_s=grays_s,
            scale_x=scale_x,
            scale_y=scale_y,
            scale_inv=scale_inv,
            valid_obs=tr_obs,
            other_tracks=others,
            all_people_boxes=all_people_boxes,
            all_people_boxes_by_frame=all_people_boxes_by_frame,
            person_count=person_count,
            selected_tid=tid,
            detected_people_f0=det_people_f0,
            ext_occ_shot=ext_occ_shot,
            ext_person_shot=ext_person_shot,
            bg_lock_mode=bg_lock_mode,
            matte_required=matte_required,
            seg_provider=seg_provider,
            roi_mode=roi_mode,
            view_angle=view_angle,
            camera_stabilize=camera_stabilize,
            chest_tilt_deg=chest_tilt_deg,
            is_single_frame_pose=is_single_frame_pose,
            compact_occ=compact_occ,
            occ_out=sub_occ_out,
            sparse_occ=sub_sparse,
            occ_patches_out=sub_patches,
            precomp_flows=shot_flows,
            precomp_cam_M=shot_cam_M,
            dis_inst=dis,
        )
        if idx_sel == 0:
            last_occ = sub_occ_ret
        elif multi_sel and not has_ext_occ and sub_patches is not None:
            if sparse_occ and occ_patches_out is not None:
                for t_m, p_t in enumerate(sub_patches):
                    if p_t is not None:
                        occ_patches_out[t_m] = merge_occ_patch(occ_patches_out[t_m], p_t)
            elif occ_out is not None:
                for t_m, p_t in enumerate(sub_patches):
                    if p_t is None:
                        continue
                    px0, py0, px1, py1, p_arr = p_t
                    dst = occ_out[t_m, py0:py1, px0:px1]
                    if compact_occ and occ_out.dtype == np.uint8:
                        np.maximum(dst, p_arr, out=dst)
                    else:
                        p_f = p_arr.astype(np.float32) * np.float32(1.0 / 255.0)
                        np.maximum(dst, p_f, out=dst)

        sub_tracks.append(s_t)
        if primary_shot is None and s_t.eligible:
            primary_shot = s_t

    if shot_flows is not None:
        shot_flows.clear()
    grays_s.clear()
    if not wrap_multi:
        return (sub_tracks[0], last_occ)

    agg_selected = -1 if (target_track < 0 and analyze_all_people) else (
        primary_shot.selected_track if primary_shot is not None else sub_tracks[0].selected_track
    )
    if primary_shot is None:
        out_inel = _make_ineligible_shot(
            st,
            en,
            sub_tracks[0].reason,
            det_method,
            person_count,
            agg_selected,
            has_ext_occ,
            detected_people_f0=det_people_f0,
            bg_lock_mode=bg_lock_mode,
        )
        out_inel.sub_tracks = sub_tracks
        out_inel.all_people_boxes_by_frame = {gf: list(boxes) for gf, boxes in all_people_boxes_by_frame.items()}
        return (out_inel, last_occ)

    # Construct a SEPARATE aggregate ShotTrack shell so sub_tracks keep their exact canonical track_id >= 0!
    n_elig = sum(1 for s in sub_tracks if s.eligible)
    obs_union = tuple(sorted({gf for s_sub in sub_tracks if s_sub.eligible for gf in s_sub.observed_frame_indices}))
    agg_shot = ShotTrack(
        start=primary_shot.start,
        end=primary_shot.end,
        eligible=True,
        reason=f"ELIGIBLE_MULTI_PERSON ({n_elig}/{person_count} tracks, {det_method})",
        detection_method=det_method,
        person_count=person_count,
        selected_track=agg_selected,
        px_per_mm=primary_shot.px_per_mm,
        anchor_type=primary_shot.anchor_type,
        anchor_x_px=primary_shot.anchor_x_px,
        anchor_y_px=primary_shot.anchor_y_px,
        drive_x_m=primary_shot.drive_x_m,
        drive_y_m=primary_shot.drive_y_m,
        drive_z_m=primary_shot.drive_z_m,
        yaw_rad=primary_shot.yaw_rad,
        view_angle=primary_shot.view_angle,
        chest_tilt_deg=primary_shot.chest_tilt_deg,
        camera_comp_method=primary_shot.camera_comp_method,
        tracker_noise_px=primary_shot.tracker_noise_px,
        observed_rel_y_px=primary_shot.observed_rel_y_px,
        observed_conf=primary_shot.observed_conf,
        occ_coverage=primary_shot.occ_coverage,
        is_quasi_static_occ=primary_shot.is_quasi_static_occ,
        has_external_matte=has_ext_occ,
        w_track=primary_shot.w_track,
        w_yaw=primary_shot.w_yaw,
        w_pose=primary_shot.w_pose,
        w_visible=primary_shot.w_visible,
        thorax_roi_f0=primary_shot.thorax_roi_f0,
        pose_per_frame=primary_shot.pose_per_frame,
        detected_people_f0=det_people_f0,
        sub_tracks=sub_tracks,
        manual_tracking_lost_frames=sum(int(s.manual_tracking_lost_frames) for s in sub_tracks),
        cadence_mode=primary_shot.cadence_mode,
        fg_hold_mask=primary_shot.fg_hold_mask.copy(),
        person_mattes=list(primary_shot.person_mattes),
        bg_lock_mode=bg_lock_mode,
        matte_active=primary_shot.matte_active,
        matte_collapse_flags=primary_shot.matte_collapse_flags.copy(),
        crossing_flags=primary_shot.crossing_flags.copy(),
        fail_closed_reasons=list(primary_shot.fail_closed_reasons),
        observed_frame_indices=obs_union,
        all_people_boxes_by_frame={gf: list(boxes) for gf, boxes in all_people_boxes_by_frame.items()},
        w_track_no_matte=(
            primary_shot.w_track_no_matte.copy() if primary_shot.w_track_no_matte is not None else None
        ),
        cam_cum_dx=primary_shot.cam_cum_dx.copy(),
        cam_cum_dy=primary_shot.cam_cum_dy.copy(),
        cam_motion_known=bool(primary_shot.cam_motion_known),
    )
    return (agg_shot, last_occ)


class _LazyShotFrames:
    """Minimal lazy (n, h, w, 3) frame sequence decoding at most 2 frames at a time from a sequential reader."""

    def __init__(self, shape: tuple[int, int, int, int], factory: Any) -> None:
        self.shape = shape
        self.dtype = np.uint8
        self.ndim = 4
        self._factory = factory
        self._it: Any = None
        self._next_idx = 0
        self._cache: dict[int, np.ndarray] = {}

    def close(self) -> None:
        if self._it is not None:
            close_fn = getattr(self._it, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            self._it = None
        self._cache.clear()

    def _reset(self) -> None:
        self.close()
        self._it = iter(self._factory())
        self._next_idx = 0

    def __getitem__(self, idx: int) -> np.ndarray:
        i = int(idx)
        if i < 0:
            i += int(self.shape[0])
        if i in self._cache:
            return self._cache[i]
        if self._it is None or i < self._next_idx:
            self._reset()
        while self._next_idx <= i:
            try:
                fr = next(self._it)
            except StopIteration as exc:
                raise ValueError(f"Short video read at shot frame {i}/{self.shape[0]}.") from exc
            fr = _frame_to_u8_safe(fr)
            self._cache = {k: v for k, v in self._cache.items() if k >= self._next_idx - 1}
            self._cache[self._next_idx] = fr
            self._next_idx += 1
        return self._cache[i]


class _PersonMaskStream:
    """Streaming-normalized external person_mask (2D/singleton broadcast or per-frame on-demand float32)."""

    def __init__(self, raw: np.ndarray, b: int, h: int, w: int) -> None:
        arr = np.asarray(raw)
        if arr.size == 0:
            raise ValueError("person_mask must not be empty.")
        if arr.ndim == 2:
            arr = arr[None, ...]
        elif arr.ndim == 4 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        if arr.ndim != 3:
            raise ValueError(f"Expected person_mask shape (B, H, W) or (H, W), got {arr.shape}.")
        in_b = int(arr.shape[0])
        self.is_singleton = in_b == 1 and b > 1
        if not self.is_singleton and in_b != b:
            raise ValueError(
                f"person_mask batch length ({in_b}) does not match video frame count ({b}); "
                "expected singleton (1 frame or 2D) or exact match B."
            )
        self._arr = arr
        self._b = int(b)
        self._h = int(h)
        self._w = int(w)
        self._raw_h = int(arr.shape[1])
        self._raw_w = int(arr.shape[2])
        self._dtype = arr.dtype
        if arr.dtype == np.bool_:
            self._mode = "unit"
        elif arr.dtype == np.uint8:
            self._mode = "u8_unit" if int(arr.max()) <= 1 else "u8_255"
        elif arr.dtype == np.uint16:
            self._mode = "u16_unit" if int(arr.max()) <= 1 else "u16_65535"
        else:
            self._mode = "float"
        self._cache: OrderedDict[int, tuple[np.ndarray, bool]] = OrderedDict()
        self._singleton_cache: np.ndarray | None = None
        self._singleton_non_finite: bool = False

    def _norm_frame(self, raw_frame: np.ndarray) -> tuple[np.ndarray, bool]:
        if self._mode == "unit":
            m = raw_frame.astype(np.float32)
        elif self._mode == "u8_unit":
            m = raw_frame.astype(np.float32)
        elif self._mode == "u8_255":
            m = raw_frame.astype(np.float32) * np.float32(1.0 / 255.0)
        elif self._mode == "u16_unit":
            m = raw_frame.astype(np.float32)
        elif self._mode == "u16_65535":
            m = raw_frame.astype(np.float32) * np.float32(1.0 / 65535.0)
        else:
            m = _safe_cast_to_f32(raw_frame)
        has_nf = False
        mh, mw = int(m.shape[0]), int(m.shape[1])
        if mh != self._h or mw != self._w:
            interp = cv2.INTER_AREA if (self._h < mh or self._w < mw) else cv2.INTER_LINEAR
            mt_min = float(m.min())
            mt_max = float(m.max())
            if math.isfinite(mt_min) and math.isfinite(mt_max):
                clipped = m if (0.0 <= mt_min and mt_max <= 1.0) else np.clip(m, np.float32(0.0), np.float32(1.0))
                m = np.clip(
                    cv2.resize(clipped, (self._w, self._h), interpolation=interp),
                    np.float32(0.0),
                    np.float32(1.0),
                )
            else:
                has_nf = True
                finite = np.isfinite(m)
                safe = np.where(finite, np.clip(m, np.float32(0.0), np.float32(1.0)), np.float32(0.0))
                resized = cv2.resize(safe, (self._w, self._h), interpolation=interp).astype(np.float32, copy=False)
                bad = cv2.resize((~finite).astype(np.uint8), (self._w, self._h), interpolation=cv2.INTER_NEAREST) > 0
                resized[bad] = np.nan
                if bool(np.all(np.isfinite(resized))):
                    resized[0, 0] = np.nan
                m = resized
        else:
            m_min = float(m.min())
            m_max = float(m.max())
            if math.isfinite(m_min) and math.isfinite(m_max):
                if not (0.0 <= m_min and m_max <= 1.0):
                    m = np.clip(m, np.float32(0.0), np.float32(1.0))
            else:
                has_nf = True
                m = np.where(np.isfinite(m), np.clip(m, np.float32(0.0), np.float32(1.0)), m).astype(
                    np.float32, copy=False
                )
        return m, has_nf

    def _get_entry(self, t: int) -> tuple[np.ndarray, bool]:
        if self.is_singleton:
            if self._singleton_cache is None:
                self._singleton_cache, self._singleton_non_finite = self._norm_frame(self._arr[0])
            return self._singleton_cache, self._singleton_non_finite
        idx = int(t)
        if idx in self._cache:
            self._cache.move_to_end(idx)
            return self._cache[idx]
        entry = self._norm_frame(self._arr[idx])
        self._cache[idx] = entry
        self._cache.move_to_end(idx)
        if len(self._cache) > 4:
            self._cache.popitem(last=False)
        return entry

    def frame_f32(self, t: int) -> np.ndarray:
        return self._get_entry(t)[0]

    def frame_has_non_finite(self, t: int) -> bool:
        return bool(self._get_entry(t)[1])

    def same(self, t1: int, t2: int) -> bool:
        if self.is_singleton:
            return True
        return bool(np.array_equal(self.frame_f32(t1), self.frame_f32(t2)))

    def shot_slice(self, st: int, en: int) -> "_PersonMaskShotSlice":
        return _PersonMaskShotSlice(self, st, en)


class _PersonMaskShotSlice:
    def __init__(self, view: _PersonMaskStream, st: int, en: int) -> None:
        self._view = view
        self._st = int(st)
        self.shape = (int(en - st), int(view._h), int(view._w))
        self.dtype = np.float32
        self.ndim = 3

    def __getitem__(self, idx: int) -> np.ndarray:
        return self._view.frame_f32(self._st + int(idx))


class _LazyStreamAlphaROI:
    """Zero-copy on-demand external AlphaROI backed by _PersonMaskStream (O(1) RAM across all frames)."""

    __slots__ = ("x0", "y0", "x1", "y1", "is_external", "_stream", "_frame_idx", "_src_x0", "_src_y0", "_src_x1", "_src_y1")

    def __init__(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        stream: "_PersonMaskStream",
        frame_idx: int,
        *,
        src_x0: int | None = None,
        src_y0: int | None = None,
        src_x1: int | None = None,
        src_y1: int | None = None,
    ) -> None:
        self.x0 = int(x0)
        self.y0 = int(y0)
        self.x1 = int(x1)
        self.y1 = int(y1)
        self.is_external = True
        self._stream = stream
        self._frame_idx = int(frame_idx)
        self._src_x0 = self.x0 if src_x0 is None else int(src_x0)
        self._src_y0 = self.y0 if src_y0 is None else int(src_y0)
        self._src_x1 = self.x1 if src_x1 is None else int(src_x1)
        self._src_y1 = self.y1 if src_y1 is None else int(src_y1)

    @property
    def mask_f32(self) -> np.ndarray:
        full = self._stream.frame_f32(self._frame_idx)
        crop = full[self._src_y0 : self._src_y1, self._src_x0 : self._src_x1]
        if self._stream.frame_has_non_finite(self._frame_idx) and bool(np.all(np.isfinite(crop))):
            bad = crop.copy()
            if bad.size > 0:
                bad.ravel()[0] = np.nan
            return bad
        return crop

    def shifted(self, dx: int, dy: int) -> "_LazyStreamAlphaROI":
        return _LazyStreamAlphaROI(
            self.x0 + int(dx),
            self.y0 + int(dy),
            self.x1 + int(dx),
            self.y1 + int(dy),
            self._stream,
            self._frame_idx,
            src_x0=self._src_x0,
            src_y0=self._src_y0,
            src_x1=self._src_x1,
            src_y1=self._src_y1,
        )


def _lazy_external_matte_from_stream(
    stream: _PersonMaskStream,
    frame_idx: int,
    bbox_xyxy: tuple[float, float, float, float],
    pad_ratio: float = 0.45,
) -> _LazyStreamAlphaROI | None:
    """Same bbox geometry as person_matte_from_full_mask, backed lazily by the mask stream."""
    w, h = int(stream._w), int(stream._h)
    bx0, by0, bx1, by1 = bbox_xyxy
    bw = max(32.0, float(bx1 - bx0))
    bh = max(32.0, float(by1 - by0))
    cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
    pad_w = max(bw * (1.0 + pad_ratio), bh * 0.65)
    pad_h = bh * max(1.15, 1.0 + 0.55 * pad_ratio)
    x0 = max(0, int(round(cx - 0.5 * pad_w)))
    x1 = min(w, int(round(cx + 0.5 * pad_w)))
    y0 = max(0, int(round(cy - 0.5 * pad_h)))
    y1 = min(h, int(round(cy + 0.5 * pad_h)))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return _LazyStreamAlphaROI(x0, y0, x1, y1, stream, frame_idx)


class _OccMaskStream:
    """Streaming-normalized external occlusion mask in compact uint8 [0..255] scale."""

    def __init__(self, raw: np.ndarray, b: int, h: int, w: int) -> None:
        arr = np.asarray(raw)
        if arr.ndim == 2:
            arr = arr[None, ...]
        elif arr.ndim == 4 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        if arr.ndim != 3:
            raise ValueError(f"Expected occlusion_mask shape (B, H, W) or (H, W), got {arr.shape}.")
        in_b = int(arr.shape[0])
        self.is_singleton = in_b == 1 and b > 1
        if not self.is_singleton and in_b != b:
            raise ValueError(
                f"occlusion_mask batch length ({in_b}) does not match video frame count ({b}); "
                "expected singleton (1 frame or 2D) or exact match B."
            )
        self._arr = arr
        self._b = int(b)
        self._h = int(h)
        self._w = int(w)
        self._raw_h = int(arr.shape[1])
        self._raw_w = int(arr.shape[2])
        self._needs_resize = (self._raw_h != self._h) or (self._raw_w != self._w)
        self._uint8_scale = bool(arr.dtype == np.uint8 and arr.size > 0 and int(arr.max()) > 1)
        self._singleton_u8: np.ndarray | None = None
        self._materialized: np.ndarray | None = None
        self._singleton_f32: np.ndarray | None = None
        self._materialized_f32: np.ndarray | None = None

    def _frame_u8(self, idx: int) -> np.ndarray:
        raw_f = self._arr[idx]
        if raw_f.dtype == np.uint8 and self._uint8_scale and not self._needs_resize:
            return raw_f
        m = self._frame_f32(idx)
        return np.clip(np.rint(m * np.float32(255.0)), 0.0, 255.0).astype(np.uint8)

    def _single_u8(self) -> np.ndarray:
        if self._singleton_u8 is None:
            self._singleton_u8 = self._frame_u8(0)
        return self._singleton_u8

    def _frame_f32(self, idx: int) -> np.ndarray:
        raw_f = self._arr[idx]
        if raw_f.dtype == np.uint8:
            if self._uint8_scale:
                m = raw_f.astype(np.float32) * np.float32(1.0 / 255.0)
            else:
                m = raw_f.astype(np.float32)
        else:
            m = np.nan_to_num(_safe_cast_to_f32(raw_f), nan=0.0, posinf=1.0, neginf=0.0)
        if self._needs_resize:
            m = cv2.resize(m, (self._w, self._h), interpolation=cv2.INTER_LINEAR)
        return np.clip(m, np.float32(0.0), np.float32(1.0))

    def _single_f32(self) -> np.ndarray:
        if self._singleton_f32 is None:
            self._singleton_f32 = self._frame_f32(0)
        return self._singleton_f32

    def frame_f32(self, idx: int) -> np.ndarray:
        if self.is_singleton:
            return self._single_f32()
        return self._frame_f32(int(idx))

    def track_array_f32(self) -> np.ndarray:
        if self.is_singleton:
            return np.broadcast_to(self._single_f32(), (self._b, self._h, self._w))
        if self._materialized_f32 is None:
            out = np.empty((self._b, self._h, self._w), dtype=np.float32)
            for fi in range(self._b):
                out[fi] = self._frame_f32(fi)
            self._materialized_f32 = out
        return self._materialized_f32

    def track_array(self) -> np.ndarray:
        if self.is_singleton:
            return np.broadcast_to(self._single_u8(), (self._b, self._h, self._w))
        if self._materialized is None:
            if not self._needs_resize and self._arr.dtype == np.uint8 and (self._uint8_scale or int(self._arr.max()) <= 1):
                if self._uint8_scale:
                    self._materialized = self._arr
                else:
                    self._materialized = (self._arr > 0).astype(np.uint8) * np.uint8(255)
            else:
                out = np.empty((self._b, self._h, self._w), dtype=np.uint8)
                for fi in range(self._b):
                    out[fi] = self._frame_u8(fi)
                self._materialized = out
        return self._materialized

    def shot_slice(self, st: int, en: int) -> np.ndarray:
        if self.is_singleton:
            return np.broadcast_to(self._single_u8(), (int(en - st), self._h, self._w))
        return self.track_array()[int(st) : int(en)]


def _clone_person_perception_for_stream(p: PersonPerception) -> PersonPerception:
    matte = p.person_matte
    if isinstance(matte, _U8AlphaROI):
        matte_c: Any = _U8AlphaROI(matte.x0, matte.y0, matte.x1, matte.y1, matte.mask_u8, matte.is_external)
    elif isinstance(matte, _LazyStreamAlphaROI):
        matte_c = _LazyStreamAlphaROI(
            matte.x0,
            matte.y0,
            matte.x1,
            matte.y1,
            matte._stream,
            matte._frame_idx,
            src_x0=matte._src_x0,
            src_y0=matte._src_y0,
            src_x1=matte._src_x1,
            src_y1=matte._src_y1,
        )
    elif matte is not None:
        matte_c = AlphaROI(
            x0=matte.x0,
            y0=matte.y0,
            x1=matte.x1,
            y1=matte.y1,
            mask_f32=matte.mask_f32.copy(),
            is_external=matte.is_external,
        )
    else:
        matte_c = None
    return PersonPerception(
        bbox_xyxy=p.bbox_xyxy,
        det_score=p.det_score,
        kpts_xy=p.kpts_xy.copy(),
        kpts_conf=p.kpts_conf.copy(),
        person_matte=matte_c,
        source=p.source,
        has_torso_anchor=p.has_torso_anchor,
    )


def analyze_video_track_streaming(
    frame_iter_factory: Any,
    *,
    num_frames: int,
    height: int,
    width: int,
    fps: float = 24.0,
    pose_keypoints: Any = None,
    pose_keypoints_json: str = "",
    occlusion_mask: np.ndarray | None = None,
    person_mask: np.ndarray | None = None,
    bg_lock_mode: str = "auto",
    model_dir: str | None = None,
    offline: bool = False,
    target_track: int = -1,
    roi_mode: str = "auto",
    view_angle: str = "auto",
    camera_stabilize: bool = True,
    manual_chest_x: float = 0.56,
    manual_chest_y: float = 0.74,
    manual_px_per_mm: float = 0.0,
    chest_tilt_deg: float = 0.0,
    render_debug: bool = False,
    analyze_all_people: bool = False,
    compact_output: bool = False,
    sparse_occlusion: bool = False,
    perception_backend: PerceptionBackend | None = None,
    shot_frame_iter_factory: Any = None,
) -> TrackAnalysisResult:
    """Streaming 1-frame-at-a-time Pass 1 tracker (same TrackAnalysisResult as analyze_video_track)."""
    if bg_lock_mode not in BG_LOCK_MODES:
        raise ValueError(f"Unknown bg_lock_mode {bg_lock_mode!r}; expected one of {BG_LOCK_MODES}.")
    if perception_backend is not None:
        raise NotImplementedError("perception_backend is not supported in streaming mode.")

    b, h, w = int(num_frames), int(height), int(width)
    first_frame_dbg = np.zeros((1, max(1, h), max(1, w), 3), dtype=np.uint8 if compact_output else np.float32)

    if b == 0 or h < 32 or w < 32:
        reason = (
            "SKIPPED_EMPTY_VIDEO"
            if b == 0
            else f"SKIPPED_FRAME_TOO_SMALL: minimum supported resolution is 32x32 (got {w}x{h})."
        )
        return TrackAnalysisResult(
            frames=b,
            height=h,
            width=w,
            fps=float(fps),
            shots=[],
            occlusion_mask=np.zeros((b, h, w), dtype=np.uint8 if compact_output else np.float32),
            has_external_matte=False,
            has_eligible_subject=False,
            reason=reason,
            debug_rgb=first_frame_dbg,
        )
    if occlusion_mask is not None and np.asarray(occlusion_mask).size == 0:
        return TrackAnalysisResult(
            frames=b,
            height=h,
            width=w,
            fps=float(fps),
            shots=[_make_ineligible_shot(0, b, "SKIPPED_EMPTY_OCCLUSION_MASK", "none", 0, target_track, False, bg_lock_mode=bg_lock_mode)],
            occlusion_mask=np.zeros((b, h, w), dtype=np.uint8 if compact_output else np.float32),
            has_external_matte=False,
            has_eligible_subject=False,
            reason="SKIPPED_EMPTY_OCCLUSION_MASK",
            debug_rgb=first_frame_dbg,
        )

    occ_view = _OccMaskStream(occlusion_mask, b, h, w) if occlusion_mask is not None else None
    has_ext_occ = occ_view is not None
    ext_person_view = _PersonMaskStream(person_mask, b, h, w) if (person_mask is not None and bg_lock_mode != "off") else None

    pose_provided, pose_per_frame_flag, all_pose_people, pose_err = extract_pose_per_frame_coco17(
        pose_keypoints, pose_keypoints_json, b, w, h
    )
    if pose_err is not None:
        inel_shot = _make_ineligible_shot(
            0, b, pose_err, "openpose_keypoints", 0, target_track, has_ext_occ, bg_lock_mode=bg_lock_mode
        )
        if occ_view is not None:
            if compact_output:
                occ_fail = occ_view.track_array()
            else:
                occ_fail = occ_view.track_array_f32()
        else:
            occ_fail = np.zeros((b, h, w), dtype=np.uint8 if compact_output else np.float32)
        return TrackAnalysisResult(
            frames=b,
            height=h,
            width=w,
            fps=float(fps),
            shots=[inel_shot],
            occlusion_mask=occ_fail,
            has_external_matte=has_ext_occ,
            has_eligible_subject=False,
            reason=pose_err,
            debug_rgb=first_frame_dbg,
        )

    want_onnx_seg = bool(ext_person_view is None and bg_lock_mode in ("auto", "strict_interior"))
    matte_required = bool(bg_lock_mode != "off" and (ext_person_view is not None or bg_lock_mode in ("auto", "strict_interior")))
    max_side = max(h, w)
    scale_ds = min(1.0, 384.0 / float(max(max_side, 1)))
    ws = max(32, int(round(w * scale_ds)))
    hs = max(32, int(round(h * scale_ds)))
    use_sparse_occ = bool(sparse_occlusion and not has_ext_occ and not render_debug)

    cut_acc = ShotCutAccumulator()
    grays_all: list[Any] = []
    global_perceptions: list[FramePerception | None] = [None] * b
    first_frame: np.ndarray | None = None

    def _lazy_seg_factory() -> Any:
        from ..perception.onnx_cpu import PPHumanSegRoi

        return PPHumanSegRoi(model_dir=model_dir, offline=offline)

    seg_session: Any = None
    seg_keep_for_phase2 = False
    onnx_backend: Any = None
    manual_backend: Any = None
    manual_seg_adapter: Any = None
    need_deferred_seg = False
    actual_n = 0

    try:
        if pose_provided:
            def _get_pose_seg() -> Any:
                nonlocal seg_session
                if seg_session is None and want_onnx_seg:
                    seg_session = _lazy_seg_factory()
                return seg_session

            seg_accepts_kpts: bool | None = None
            src_it = frame_iter_factory()
            try:
                for t, rgb in enumerate(src_it):
                    if t >= b:
                        raise ValueError(f"Video frame count exceeds expected {b} frames.")
                    rgb = _frame_to_u8_safe(rgb)
                    if first_frame is None:
                        first_frame = rgb.copy()
                    actual_n += 1
                    cut_acc.add_frame(rgb)
                    g_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                    grays_all.append(cv2.resize(g_full, (ws, hs), interpolation=cv2.INTER_AREA) if scale_ds < 0.999 else g_full)

                    if pose_per_frame_flag:
                        raw_people = all_pose_people[t] if t < len(all_pose_people) else []
                    else:
                        raw_people = all_pose_people[0] if t == 0 else []
                    people_out: list[PersonPerception] = []
                    for p in raw_people:
                        matte = p.person_matte
                        if matte is None and ext_person_view is not None and p.has_torso_anchor:
                            matte = _lazy_external_matte_from_stream(ext_person_view, t, p.bbox_xyxy)
                        elif (
                            matte is None
                            and want_onnx_seg
                            and ext_person_view is None
                            and p.has_torso_anchor
                            and (pose_per_frame_flag or t == 0)
                        ):
                            seg = _get_pose_seg()
                            if seg_accepts_kpts is None:
                                seg_accepts_kpts = _accepts_kpts_kwargs(seg.segment_person_roi)
                            if seg_accepts_kpts:
                                matte = seg.segment_person_roi(rgb, p.bbox_xyxy, kpts_xy=p.kpts_xy, kpts_conf=p.kpts_conf)
                            else:
                                matte = seg.segment_person_roi(rgb, p.bbox_xyxy)
                            matte = compact_alpha_roi_u8(matte)
                        elif matte is not None and not bool(getattr(matte, "is_external", False)):
                            matte = compact_alpha_roi_u8(matte)
                        people_out.append(
                            PersonPerception(
                                bbox_xyxy=p.bbox_xyxy,
                                det_score=p.det_score,
                                kpts_xy=p.kpts_xy.copy(),
                                kpts_conf=p.kpts_conf.copy(),
                                person_matte=matte,
                                source=p.source,
                                has_torso_anchor=p.has_torso_anchor,
                            )
                        )
                    global_perceptions[t] = FramePerception(frame_idx=t, people=people_out)
            finally:
                close_src = getattr(src_it, "close", None)
                if callable(close_src):
                    close_src()
            if not pose_per_frame_flag and want_onnx_seg and any(p.has_torso_anchor for p in all_pose_people[0]):
                need_deferred_seg = True
                seg_keep_for_phase2 = True
            if not seg_keep_for_phase2 and seg_session is not None:
                try:
                    seg_session.close()
                except Exception:
                    pass
                seg_session = None
                _trim_process_heap()
        elif roi_mode == "manual":
            src_it = frame_iter_factory()
            try:
                for t, rgb in enumerate(src_it):
                    if t >= b:
                        raise ValueError(f"Video frame count exceeds expected {b} frames.")
                    rgb = _frame_to_u8_safe(rgb)
                    if first_frame is None:
                        first_frame = rgb.copy()
                    actual_n += 1
                    cut_acc.add_frame(rgb)
                    g_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                    grays_all.append(cv2.resize(g_full, (ws, hs), interpolation=cv2.INTER_AREA) if scale_ds < 0.999 else g_full)
            finally:
                close_src = getattr(src_it, "close", None)
                if callable(close_src):
                    close_src()
        else:
            from ..perception.onnx_cpu import (
                _HELD_THUMB_MAD_THR,
                OnnxCpuBackend,
                _frame_gray_thumb,
                _is_true_held_pair,
                _pose_nms_items,
            )

            onnx_backend = OnnxCpuBackend(
                model_dir=model_dir,
                offline=offline,
                score_thr=0.45,
                load_segmentation=False,
            )
            prev_frame: np.ndarray | None = None
            ref_frame: np.ndarray | None = None
            prev_thumb: np.ndarray | None = None
            ref_thumb: np.ndarray | None = None
            ref_t = 0
            chunk_cap = max(1, min(4, 12_000_000 // max(1, h * w * 3)))
            pending_reqs: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
            held_src_map: dict[int, int] = {}

            def _flush_pending_reqs() -> None:
                if not pending_reqs:
                    return
                batched_poses = onnx_backend._pose.estimate_batch(
                    [(fr, bx, sc) for _, fr, bx, sc in pending_reqs], batch_size=4
                )
                for (u_t, _fr, _bx, _sc), pose_list in zip(pending_reqs, batched_poses):
                    pose_items = _pose_nms_items(pose_list)
                    people: list[PersonPerception] = []
                    for bbox, det_score, xy, cf in pose_items:
                        matte: Any = None
                        if ext_person_view is not None:
                            matte = _lazy_external_matte_from_stream(ext_person_view, u_t, bbox)
                        people.append(
                            PersonPerception(
                                bbox_xyxy=bbox,
                                det_score=det_score,
                                kpts_xy=xy,
                                kpts_conf=cf,
                                person_matte=matte,
                                source="onnx_yolox_rtmpose",
                                has_torso_anchor=True,
                            )
                        )
                    global_perceptions[u_t] = FramePerception(frame_idx=u_t, people=people)
                pending_reqs.clear()

            src_it = frame_iter_factory()
            try:
                for t, rgb in enumerate(src_it):
                    if t >= b:
                        raise ValueError(f"Video frame count exceeds expected {b} frames.")
                    rgb = _frame_to_u8_safe(rgb)
                    if first_frame is None:
                        first_frame = rgb.copy()
                    actual_n += 1
                    cut_acc.add_frame(rgb)
                    g_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                    grays_all.append(cv2.resize(g_full, (ws, hs), interpolation=cv2.INTER_AREA) if scale_ds < 0.999 else g_full)

                    if t == 0:
                        thumb = _frame_gray_thumb(rgb)
                        prev_frame = rgb
                        ref_frame = rgb
                        prev_thumb = thumb
                        ref_thumb = thumb
                        ref_t = 0
                        held = False
                    else:
                        thumb = _frame_gray_thumb(rgb)
                        thumb_close = float(cv2.absdiff(thumb, ref_thumb).mean()) < _HELD_THUMB_MAD_THR
                        if thumb_close and (t - 1) != ref_t:
                            thumb_close = float(cv2.absdiff(thumb, prev_thumb).mean()) < _HELD_THUMB_MAD_THR
                        held = False
                        if thumb_close:
                            mask_same = True if (ext_person_view is None or ext_person_view.is_singleton) else ext_person_view.same(t, ref_t)
                            if mask_same:
                                assert ref_frame is not None and prev_frame is not None
                                held_ok = _is_true_held_pair(rgb, ref_frame)
                                if held_ok and (t - 1) != ref_t:
                                    held_ok = _is_true_held_pair(rgb, prev_frame)
                                if held_ok:
                                    held = True
                        if held:
                            held_src_map[t] = ref_t
                            prev_frame = rgb
                            prev_thumb = thumb
                            continue

                    # Unique frame: YOLOX now, cross-frame mini-batched RTMPose (<=8 crops) on chunk flush
                    boxes, scores = onnx_backend._det.detect_rgb(rgb)
                    pending_reqs.append((t, rgb, boxes, scores))
                    if len(pending_reqs) >= chunk_cap:
                        _flush_pending_reqs()
                    prev_frame = rgb
                    ref_frame = rgb
                    prev_thumb = thumb
                    ref_thumb = thumb
                    ref_t = t
            finally:
                close_src = getattr(src_it, "close", None)
                if callable(close_src):
                    close_src()

            _flush_pending_reqs()
            for t_held, src_t in held_src_map.items():
                src_fp = global_perceptions[src_t]
                if src_fp is not None:
                    global_perceptions[t_held] = FramePerception(
                        frame_idx=t_held,
                        people=[_clone_person_perception_for_stream(p) for p in src_fp.people],
                        bg_alpha_override=None,
                    )
            pending_reqs.clear()
            prev_frame = None
            ref_frame = None
            # Close ALL ORT sessions + release heap BEFORE Layer 2 optical flow / tracking!
            onnx_backend.close()
            onnx_backend = None
            _trim_process_heap()
        if actual_n != b:
            raise ValueError(f"Expected {b} video frames from streaming reader, got {actual_n}.")
        shot_bounds = cut_acc.finalize()
        resolved_by_shot: list[dict[str, Any] | None] | None = None

        # Manual mode: build per-shot frame-0 ManualPerceptionBackend observations using only 1 frame per shot.
        if (not pose_provided) and roi_mode == "manual":
            manual_backend = ManualPerceptionBackend(
                manual_chest_x=manual_chest_x,
                manual_chest_y=manual_chest_y,
                manual_px_per_mm=manual_px_per_mm,
                view_angle=view_angle,
                bg_lock_mode=bg_lock_mode,
                seg_factory=_lazy_seg_factory,
            )

            class _ManualSegAdapter:
                def __init__(self, mb: ManualPerceptionBackend) -> None:
                    self._mb = mb

                def segment_person_roi(self, fr: np.ndarray, bbox: tuple[float, float, float, float]) -> AlphaROI | None:
                    return self._mb.segment_frame(fr, bbox)

            if want_onnx_seg:
                manual_seg_adapter = _ManualSegAdapter(manual_backend)
                need_deferred_seg = True
                seg_keep_for_phase2 = True
            f0_reader = _LazyShotFrames((b, h, w, 3), frame_iter_factory)
            try:
                for st, en in shot_bounds:
                    n_s = en - st
                    frame0 = f0_reader[st]
                    ext_p0 = ext_person_view.shot_slice(st, st + 1) if ext_person_view is not None else None
                    percs1 = manual_backend.perceive_shot(
                        frame0[None, ...],
                        run_segmentation=bool(want_onnx_seg and ext_p0 is None),
                        external_person_mask=ext_p0,
                    )
                    fp0 = percs1[0] if percs1 else FramePerception(frame_idx=0, people=[])
                    people0: list[PersonPerception] = []
                    for p in fp0.people:
                        matte = p.person_matte
                        if ext_person_view is not None and (matte is None or bool(getattr(matte, "is_external", False))):
                            matte = _lazy_external_matte_from_stream(ext_person_view, st, p.bbox_xyxy)
                        elif matte is not None and not bool(getattr(matte, "is_external", False)):
                            matte = compact_alpha_roi_u8(matte)
                        people0.append(
                            PersonPerception(
                                bbox_xyxy=p.bbox_xyxy,
                                det_score=p.det_score,
                                kpts_xy=p.kpts_xy.copy(),
                                kpts_conf=p.kpts_conf.copy(),
                                person_matte=matte,
                                source=p.source,
                                manual_anchor_xy=p.manual_anchor_xy,
                                manual_px_per_mm=p.manual_px_per_mm,
                                manual_yaw_rad=p.manual_yaw_rad,
                                has_torso_anchor=p.has_torso_anchor,
                            )
                        )
                    for lt in range(n_s):
                        global_perceptions[st + lt] = FramePerception(
                            frame_idx=lt,
                            people=(people0 if lt == 0 else []),
                            bg_alpha_override=(fp0.bg_alpha_override if lt == 0 else None),
                        )
            finally:
                f0_reader.close()
            if not want_onnx_seg and manual_backend is not None:
                manual_backend.close()
                manual_backend = None
                _trim_process_heap()

        # Pass 1b: deferred PPHumanSeg strictly for selected eligible tracks (mirrors analyze_video_track)
        if (not pose_provided) and roi_mode != "manual":
            resolved_by_shot = [None] * len(shot_bounds)
            seg_targets: dict[
                tuple[int, int],
                list[Any],
            ] = {}
            for s_idx, (st, en) in enumerate(shot_bounds):
                n_s = en - st
                shot_percs: list[FramePerception] = []
                for lt in range(n_s):
                    fp = global_perceptions[st + lt]
                    if fp is None:
                        fp = FramePerception(frame_idx=lt, people=[])
                    elif fp.frame_idx != lt:
                        fp.frame_idx = lt
                    global_perceptions[st + lt] = fp
                    shot_percs.append(fp)
                resolved_shot = _resolve_shot_tracklets(
                    shot_percs,
                    st,
                    n_s,
                    h,
                    w,
                    target_track=target_track,
                    roi_mode=roi_mode,
                    is_single_frame_pose=False,
                    analyze_all_people=analyze_all_people,
                )
                resolved_by_shot[s_idx] = resolved_shot
                if want_onnx_seg and ext_person_view is None and resolved_shot.get("early_ineligible") is None:
                    obs_to_perc: dict[int, tuple[int, PersonPerception]] = resolved_shot["obs_to_perc"]
                    for _tid_s, tr_obs_s in resolved_shot["selected_indices"]:
                        if not tr_obs_s:
                            continue
                        # Skip PPHumanSeg on back-view-only tracks (mirrors _build_track_from_obs check!)
                        if tr_obs_s[0].method != "manual" and max(float(o.w_yaw) for o in tr_obs_s) < 0.05:
                            continue
                        # Conservative out-of-frame pre-check (never skip borderline visible chests!)
                        med_ppm_s = float(np.clip(float(np.median([o.px_per_mm for o in tr_obs_s])), 0.15, 4.0))
                        max_vis_s = max(
                            compute_framing_visibility(
                                float(o.torso_xy[0]),
                                float(o.torso_xy[1]),
                                o.anchor_type,
                                float(
                                    apply_view_override_yaw(np.array([o.yaw_rad], dtype=np.float64), view_angle)[0]
                                ),
                                med_ppm_s,
                                w,
                                h,
                                margin_px=12.0,
                            )
                            for o in tr_obs_s
                        )
                        if max_vis_s < 0.05:
                            continue
                        for o_s in tr_obs_s:
                            if o_s.person_matte is not None:
                                continue
                            tp = obs_to_perc.get(id(o_s))
                            if tp is None:
                                continue
                            f_loc, perc_p = tp
                            gf = st + f_loc
                            fp_gf = global_perceptions[gf]
                            if fp_gf is None:
                                continue
                            p_idx = -1
                            for idx_p, p_cand in enumerate(fp_gf.people):
                                if p_cand is perc_p:
                                    p_idx = idx_p
                                    break
                            if p_idx < 0:
                                continue
                            src_gf = held_src_map.get(gf, gf)
                            key = (src_gf, p_idx)
                            entry = seg_targets.get(key)
                            if entry is None:
                                seg_targets[key] = [perc_p.bbox_xyxy, perc_p.kpts_xy, perc_p.kpts_conf, [(perc_p, o_s)]]
                            else:
                                entry[3].append((perc_p, o_s))
            if seg_targets:
                seg_frames: dict[int, list[tuple[tuple[int, int], tuple[float, float, float, float], np.ndarray, np.ndarray]]] = {}
                for key, (bbox_t, xy_t, cf_t, _refs) in seg_targets.items():
                    seg_frames.setdefault(key[0], []).append((key, bbox_t, xy_t, cf_t))
                seg_only = _lazy_seg_factory()
                try:
                    seg_kpts_ok = _seg_accepts_kpts(seg_only)
                    max_gf = max(seg_frames)
                    seg_it = frame_iter_factory()
                    processed_seg_frames = 0
                    try:
                        for gi, rgb in enumerate(seg_it):
                            if gi > max_gf:
                                break
                            reqs_g = seg_frames.get(gi)
                            if reqs_g is None:
                                continue
                            rgb = _frame_to_u8_safe(rgb)
                            for key, bbox_t, xy_t, cf_t in reqs_g:
                                matte_s = compact_alpha_roi_u8(
                                    _call_segment_person_roi(
                                        seg_only, rgb, bbox_t, xy_t, cf_t, accepts_kpts=seg_kpts_ok
                                    )
                                )
                                for perc_p, o_s in seg_targets[key][3]:
                                    perc_p.person_matte = matte_s
                                    o_s.person_matte = matte_s
                            processed_seg_frames += 1
                        if processed_seg_frames != len(seg_frames):
                            raise ValueError(
                                f"Short video read during deferred segmentation ({processed_seg_frames}/{len(seg_frames)} required frames)."
                            )
                    finally:
                        close_src = getattr(seg_it, "close", None)
                        if callable(close_src):
                            close_src()
                finally:
                    seg_only.close()
                    _trim_process_heap()
                seg_targets.clear()
                del seg_frames
            held_src_map.clear()

        shots: list[ShotTrack] = []
        occ_full: np.ndarray
        if use_sparse_occ:
            occ_full = np.zeros((0, 0, 0), dtype=np.uint8)
        elif has_ext_occ:
            assert occ_view is not None
            if compact_output:
                occ_full = occ_view.track_array()
            else:
                occ_full = occ_view.track_array_f32()
        else:
            occ_full = np.zeros((b, h, w), dtype=np.uint8 if compact_output else np.float32)
        all_occ_patches: list[tuple[int, int, int, int, np.ndarray] | None] | None = (
            [None] * b if use_sparse_occ else None
        )

        # Share a small pool of monotonically advancing sequential readers across all shots in Phase 2
        # so multi-shot manual/pose/ONNX analysis never re-grabs prefixes from frame 0 (O(N), VFR-safe).
        p2_cursors: list[_LazyShotFrames] = []

        class _MonotonicShotView:
            def __init__(self, st_v: int, n_v: int) -> None:
                self._st = int(st_v)
                self.shape = (int(n_v), h, w, 3)
                self.dtype = np.uint8
                self.ndim = 4
                self._pass_idx = 0

            def __getitem__(self, idx: int) -> np.ndarray:
                i = int(idx)
                if i < 0:
                    i += int(self.shape[0])
                g_idx = self._st + i
                while self._pass_idx < len(p2_cursors):
                    cur = p2_cursors[self._pass_idx]
                    if g_idx in cur._cache or g_idx >= cur._next_idx:
                        return cur[g_idx]
                    self._pass_idx += 1
                new_cur = _LazyShotFrames((b, h, w, 3), frame_iter_factory)
                p2_cursors.append(new_cur)
                return new_cur[g_idx]

        try:
            for s_idx, (st, en) in enumerate(shot_bounds):
                n_s = en - st
                shot_percs: list[FramePerception] = []
                for lt in range(n_s):
                    fp = global_perceptions[st + lt]
                    if fp is None:
                        fp = FramePerception(frame_idx=lt, people=[])
                    if fp.frame_idx != lt:
                        fp = FramePerception(frame_idx=lt, people=fp.people, bg_alpha_override=fp.bg_alpha_override)
                    shot_percs.append(fp)
                lazy_s: Any = _MonotonicShotView(st, n_s)
                ext_p_shot = ext_person_view.shot_slice(st, en) if ext_person_view is not None else None
                is_single_f = bool(pose_provided and not pose_per_frame_flag and s_idx == 0)
                if pose_provided:
                    eff_seg_prov = seg_session if (seg_keep_for_phase2 and is_single_f) else None
                elif roi_mode == "manual":
                    eff_seg_prov = manual_seg_adapter if (manual_seg_adapter is not None and want_onnx_seg) else None
                else:
                    eff_seg_prov = None
                shot_patches: list[tuple[int, int, int, int, np.ndarray] | None] | None = (
                    [None] * n_s if use_sparse_occ else None
                )
                ext_occ_shot = occ_full[st:en] if has_ext_occ else None
                occ_out_arg: np.ndarray | None
                if use_sparse_occ or has_ext_occ:
                    occ_out_arg = None
                else:
                    occ_out_arg = occ_full[st:en]
                shot, _ = _analyze_single_shot(
                    lazy_s,
                    st,
                    en,
                    fps,
                    perceptions=shot_percs,
                    seg_provider=eff_seg_prov,
                    ext_occ_shot=ext_occ_shot,
                    ext_person_shot=ext_p_shot,
                    bg_lock_mode=bg_lock_mode,
                    matte_required=matte_required,
                    target_track=target_track,
                    roi_mode=roi_mode,
                    view_angle=view_angle,
                    camera_stabilize=camera_stabilize,
                    chest_tilt_deg=chest_tilt_deg,
                    is_single_frame_pose=is_single_f,
                    analyze_all_people=analyze_all_people,
                    compact_occ=compact_output,
                    occ_out=occ_out_arg,
                    sparse_occ=use_sparse_occ,
                    occ_patches_out=shot_patches,
                    resolved_tracklets=(resolved_by_shot[s_idx] if resolved_by_shot is not None else None),
                    grays_s_override=grays_all[st:en],
                )
                if use_sparse_occ and all_occ_patches is not None and shot_patches is not None:
                    all_occ_patches[st:en] = shot_patches
                shots.append(shot)
                if resolved_by_shot is not None:
                    resolved_by_shot[s_idx] = None
                for k in range(st, en):
                    global_perceptions[k] = None
                    grays_all[k] = None
        finally:
            for cur_p2 in p2_cursors:
                cur_p2.close()
            p2_cursors.clear()
    finally:
        closed_any = False
        if onnx_backend is not None:
            try:
                onnx_backend.close()
            except Exception:
                pass
            onnx_backend = None
            closed_any = True
        if seg_session is not None:
            try:
                seg_session.close()
            except Exception:
                pass
            seg_session = None
            closed_any = True
        if manual_backend is not None:
            try:
                manual_backend.close()
            except Exception:
                pass
            manual_backend = None
            closed_any = True
        if closed_any:
            _trim_process_heap()

    eligible_shots = [s for s in shots if s.eligible]
    has_eligible = len(eligible_shots) > 0
    if has_eligible:
        reason = f"ELIGIBLE ({len(eligible_shots)}/{len(shots)} shots, first={eligible_shots[0].reason})"
    else:
        reason = shots[0].reason if shots else "SKIPPED_EMPTY_VIDEO"

    debug_rgb: np.ndarray | None
    if render_debug:
        tmp_track = TrackAnalysisResult(
            frames=b,
            height=h,
            width=w,
            fps=float(fps),
            shots=shots,
            occlusion_mask=occ_full,
            has_external_matte=has_ext_occ,
            has_eligible_subject=has_eligible,
            reason=reason,
            occ_patches=all_occ_patches,
        )
        debug_rgb = np.zeros((b, h, w, 3), dtype=np.uint8 if compact_output else np.float32)
        for fi, vis in enumerate(
            iter_track_debug_frames_u8(frame_iter_factory, tmp_track, num_frames=b, height=h, width=w)
        ):
            if fi >= b:
                break
            if compact_output:
                debug_rgb[fi] = vis
            else:
                debug_rgb[fi] = vis.astype(np.float32) * np.float32(1.0 / 255.0)
    elif first_frame is None:
        debug_rgb = first_frame_dbg
    elif compact_output:
        debug_rgb = first_frame[None, ...]
    else:
        debug_rgb = (first_frame.astype(np.float32) * np.float32(1.0 / 255.0))[None, ...]

    return TrackAnalysisResult(
        frames=b,
        height=h,
        width=w,
        fps=float(fps),
        shots=shots,
        occlusion_mask=occ_full,
        has_external_matte=has_ext_occ,
        has_eligible_subject=has_eligible,
        reason=reason,
        debug_rgb=debug_rgb,
        occ_patches=all_occ_patches,
    )


def iter_track_debug_frames_u8(
    frame_iter_factory: Any,
    track: TrackAnalysisResult,
    *,
    num_frames: int,
    height: int,
    width: int,
) -> Any:
    """Yield per-frame uint8 inspect debug overlays one frame at a time (zero full-clip buffer)."""
    b, h, w = int(num_frames), int(height), int(width)
    shots = list(track.shots)
    occ_is_u8 = track.occlusion_mask.dtype == np.uint8
    src_it = frame_iter_factory()
    try:
        for f, frame in enumerate(src_it):
            if f >= b:
                break
            vis = _frame_to_u8_safe(frame)
            if vis is frame:
                vis = np.ascontiguousarray(vis).copy()
            s_idx = -1
            shot = None
            for idx_s, sh in enumerate(shots):
                if sh.start <= f < sh.end:
                    s_idx, shot = idx_s, sh
                    break
            # Occlusion tint (dense uint8/float or sparse uint8 patches) — only for eligible shots
            if shot is not None and shot.eligible:
                if track.occ_patches is not None and f < len(track.occ_patches):
                    p_occ = track.occ_patches[f]
                    if p_occ is not None:
                        px0, py0, px1, py1, p_arr = p_occ
                        sub = vis[py0:py1, px0:px1]
                        occ_mask_2d = p_arr > (90 if p_arr.dtype == np.uint8 else 0.35)
                        if bool(occ_mask_2d.any()):
                            tinted = (sub[occ_mask_2d].astype(np.uint16) * np.uint16(166) >> np.uint16(8)) + np.array(
                                [90, 25, 25], dtype=np.uint16
                            )
                            sub[occ_mask_2d] = np.minimum(tinted, np.uint16(255)).astype(np.uint8)
                elif track.occlusion_mask.size > 0 and f < track.occlusion_mask.shape[0]:
                    occ_f = track.occlusion_mask[f]
                    occ_thr = 25 if occ_is_u8 else 0.1
                    occ_hi = 90 if occ_is_u8 else 0.35
                    if float(occ_f.max()) > occ_thr:
                        occ_mask_2d = occ_f > occ_hi
                        if bool(occ_mask_2d.any()):
                            tinted = (vis[occ_mask_2d].astype(np.uint16) * np.uint16(166) >> np.uint16(8)) + np.array(
                                [90, 25, 25], dtype=np.uint16
                            )
                            vis[occ_mask_2d] = np.minimum(tinted, np.uint16(255)).astype(np.uint8)
            if shot is not None:
                local_t = f - shot.start
                active_subs = shot.sub_tracks if shot.sub_tracks else ([shot] if shot.eligible else [])
                for p_meta in shot.detected_people_f0:
                    tid = int(p_meta.get("track_id", 0))
                    bx0, by0, bx1, by1 = [int(round(v)) for v in p_meta.get("bbox", [0, 0, 0, 0])]
                    bx0, by0 = max(0, min(w - 1, bx0)), max(0, min(h - 1, by0))
                    bx1, by1 = max(bx0 + 1, min(w - 1, bx1)), max(by0 + 1, min(h - 1, by1))
                    is_active = any(st_sub.eligible and st_sub.selected_track == tid for st_sub in active_subs)
                    box_col = (70, 230, 255) if is_active else (255, 190, 60)
                    if bx1 - bx0 > 8 and by1 - by0 > 8 and (shot.person_count > 1 or not shot.eligible):
                        cv2.rectangle(vis, (bx0, by0), (bx1, by1), box_col, 2, cv2.LINE_AA)
                        badge = f"#{tid} ({p_meta.get('view_angle', '?')})"
                        by_txt = max(18, by0 + 18)
                        cv2.rectangle(vis, (bx0, by_txt - 15), (min(w - 1, bx0 + 140), by_txt + 4), (15, 18, 24), -1)
                        cv2.putText(vis, badge, (bx0 + 4, by_txt), cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_col, 1, cv2.LINE_AA)
                if shot.eligible:
                    for st_p in active_subs:
                        if not st_p.eligible:
                            continue
                        ax = int(round(st_p.anchor_x_px[local_t]))
                        ay = int(round(st_p.anchor_y_px[local_t]))
                        cv2.circle(vis, (ax, ay), 5, (70, 220, 255), -1, cv2.LINE_AA)
                        if len(active_subs) > 1 or shot.person_count > 1:
                            cv2.putText(
                                vis,
                                f"#{st_p.selected_track}",
                                (ax + 8, max(16, ay - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                (70, 240, 255),
                                2,
                                cv2.LINE_AA,
                            )
                    yaw_d = math.degrees(float(shot.yaw_rad[local_t]))
                    txt = (
                        f"Shot {s_idx} f={f:03d} | ppl={shot.person_count} {shot.view_angle} yaw={yaw_d:+.0f}deg | "
                        f"w_tr={shot.w_track[local_t]:.2f} w_yaw={shot.w_yaw[local_t]:.2f} occ={shot.occ_coverage[local_t]:.2f}"
                    )
                    cv2.putText(vis, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 250, 255), 2, cv2.LINE_AA)
                else:
                    cv2.putText(
                        vis,
                        f"Shot {s_idx} SKIPPED: {shot.reason[:64]}",
                        (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (255, 110, 110),
                        2,
                        cv2.LINE_AA,
                    )
            yield vis
    finally:
        close_src = getattr(src_it, "close", None)
        if callable(close_src):
            close_src()


def analyze_video_track(
    images_rgb_f32: np.ndarray,
    *,
    fps: float = 24.0,
    pose_keypoints: Any = None,
    pose_keypoints_json: str = "",
    occlusion_mask: np.ndarray | None = None,
    person_mask: np.ndarray | None = None,
    bg_lock_mode: str = "auto",
    model_dir: str | None = None,
    offline: bool = False,
    target_track: int = -1,
    roi_mode: str = "auto",
    view_angle: str = "auto",
    camera_stabilize: bool = True,
    manual_chest_x: float = 0.56,
    manual_chest_y: float = 0.74,
    manual_px_per_mm: float = 0.0,
    chest_tilt_deg: float = 0.0,
    render_debug: bool = False,
    analyze_all_people: bool = False,
    compact_output: bool = False,
    sparse_occlusion: bool = False,
    perception_backend: PerceptionBackend | None = None,
) -> TrackAnalysisResult:
    """Analyze a video batch through Layer 1 (Perception) -> Layer 2 (Temporal, Kinematics & Fail-Closed).

    - Zero legacy Haar / Anime LBP / HOG / Tier-3 skin detectors!
    - External `pose_keypoints` + `person_mask` (or `bg_lock_mode in ("off", "external_only")`) NEVER imports `onnxruntime`.
    - ONNX Runtime sessions are explicitly closed right after Layer 1 finishes to minimize peak RAM.
    """
    if bg_lock_mode not in BG_LOCK_MODES:
        raise ValueError(f"Unknown bg_lock_mode {bg_lock_mode!r}; expected one of {BG_LOCK_MODES}.")

    raw = np.asarray(images_rgb_f32)
    if raw.ndim == 3:
        raw = raw[None, ...]
    if raw.ndim != 4 or raw.shape[-1] < 3:
        raise ValueError(f"Expected images shape (B, H, W, 3), got {raw.shape}.")
    b, h, w = int(raw.shape[0]), int(raw.shape[1]), int(raw.shape[2])
    is_u8_in = raw.dtype == np.uint8

    def _first_frame_dbg() -> np.ndarray:
        if b == 0:
            return np.zeros((0, h, w, 3), dtype=np.uint8 if compact_output else np.float32)
        f0 = raw[:1, ..., :3]
        if compact_output:
            if is_u8_in:
                return np.ascontiguousarray(f0)
            return np.clip(np.rint(f0.astype(np.float32) * 255.0), 0, 255).astype(np.uint8)
        if is_u8_in:
            return f0.astype(np.float32) * np.float32(1.0 / 255.0)
        return np.clip(f0.astype(np.float32, copy=False), 0.0, 1.0)

    if b == 0 or h < 32 or w < 32:
        reason = (
            "SKIPPED_EMPTY_VIDEO"
            if b == 0
            else f"SKIPPED_FRAME_TOO_SMALL: minimum supported resolution is 32x32 (got {w}x{h})."
        )
        return TrackAnalysisResult(
            frames=b,
            height=h,
            width=w,
            fps=float(fps),
            shots=[],
            occlusion_mask=np.zeros((b, h, w), dtype=np.uint8 if compact_output else np.float32),
            has_external_matte=False,
            has_eligible_subject=False,
            reason=reason,
            debug_rgb=_first_frame_dbg(),
        )
    if occlusion_mask is not None and np.asarray(occlusion_mask).size == 0:
        return TrackAnalysisResult(
            frames=b,
            height=h,
            width=w,
            fps=float(fps),
            shots=[_make_ineligible_shot(0, b, "SKIPPED_EMPTY_OCCLUSION_MASK", "none", 0, target_track, False, bg_lock_mode=bg_lock_mode)],
            occlusion_mask=np.zeros((b, h, w), dtype=np.uint8 if compact_output else np.float32),
            has_external_matte=False,
            has_eligible_subject=False,
            reason="SKIPPED_EMPTY_OCCLUSION_MASK",
            debug_rgb=_first_frame_dbg(),
        )

    ext_occ = normalize_external_occlusion_mask(occlusion_mask, b, h, w)
    has_ext_occ = ext_occ is not None
    # Strictly ignore external person_mask when bg_lock_mode == "off"
    ext_person = (
        normalize_external_person_mask(person_mask, b, h, w)
        if (person_mask is not None and bg_lock_mode != "off")
        else None
    )

    # Check external pose BEFORE touching ONNX / model_registry
    pose_provided, pose_per_frame_flag, all_pose_people, pose_err = extract_pose_per_frame_coco17(
        pose_keypoints, pose_keypoints_json, b, w, h
    )
    if pose_err is not None:
        inel_shot = _make_ineligible_shot(
            0, b, pose_err, "openpose_keypoints", 0, target_track, has_ext_occ, bg_lock_mode=bg_lock_mode
        )
        occ_fail = (
            ext_occ if ext_occ is not None else np.zeros((b, h, w), dtype=np.uint8 if compact_output else np.float32)
        )
        return TrackAnalysisResult(
            frames=b,
            height=h,
            width=w,
            fps=float(fps),
            shots=[inel_shot],
            occlusion_mask=occ_fail,
            has_external_matte=has_ext_occ,
            has_eligible_subject=False,
            reason=pose_err,
            debug_rgb=_first_frame_dbg(),
        )

    # Convert input to uint8 RGB frame-by-frame
    if is_u8_in:
        frames_u8 = np.ascontiguousarray(raw[..., :3]) if raw.shape[-1] > 3 else raw
    else:
        frames_u8 = np.empty((b, h, w, 3), dtype=np.uint8)
        for fi in range(b):
            frames_u8[fi] = np.clip(np.rint(np.clip(raw[fi, ..., :3], 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)

    shot_bounds = detect_shot_cuts(frames_u8)
    want_onnx_seg = bool(ext_person is None and bg_lock_mode in ("auto", "strict_interior"))
    matte_required = bool(bg_lock_mode != "off" and (ext_person is not None or bg_lock_mode in ("auto", "strict_interior")))

    def _lazy_seg_factory() -> Any:
        from ..perception.onnx_cpu import PPHumanSegRoi

        return PPHumanSegRoi(model_dir=model_dir, offline=offline)

    # Determine Layer 1 backend cleanly (zero ORT import on external passthrough / manual-without-ONNX!)
    owns_backend = False
    onnx_backend: Any = None
    if perception_backend is not None:
        shared_backend: PerceptionBackend | None = perception_backend
    elif pose_provided:
        shared_backend = None  # Built per shot as ExternalPassthroughBackend
    elif roi_mode == "manual":
        shared_backend = ManualPerceptionBackend(
            manual_chest_x=manual_chest_x,
            manual_chest_y=manual_chest_y,
            manual_px_per_mm=manual_px_per_mm,
            view_angle=view_angle,
            bg_lock_mode=bg_lock_mode,
            seg_factory=_lazy_seg_factory,
        )
        owns_backend = True
    else:
        from ..perception.onnx_cpu import OnnxCpuBackend

        onnx_supports_defer = callable(getattr(OnnxCpuBackend, "segment_person_roi", None))
        onnx_backend = OnnxCpuBackend(
            model_dir=model_dir,
            offline=offline,
            score_thr=0.45,
            load_segmentation=bool(want_onnx_seg and not onnx_supports_defer),
        )
        shared_backend = onnx_backend
        owns_backend = True

    shots: list[ShotTrack] = []
    use_sparse_occ = bool(sparse_occlusion and not has_ext_occ and not render_debug)
    if use_sparse_occ:
        full_occ = np.zeros((0, 0, 0), dtype=np.uint8)
    elif has_ext_occ and not compact_output:
        assert ext_occ is not None
        full_occ = ext_occ
    else:
        full_occ = np.zeros((b, h, w), dtype=np.uint8 if compact_output else np.float32)
    all_occ_patches: list[tuple[int, int, int, int, np.ndarray] | None] | None = (
        [None] * b if use_sparse_occ else None
    )

    # Track one lazy seg session across shots ONLY when needed for single-frame pose / manual frame propagation
    lazy_ext_seg: list[Any] = [None]

    def _get_lazy_seg() -> Any:
        if shared_backend is not None and hasattr(shared_backend, "segment_person_roi"):
            return shared_backend
        if lazy_ext_seg[0] is None and want_onnx_seg:
            lazy_ext_seg[0] = _lazy_seg_factory()
        return lazy_ext_seg[0]

    class _ManualSegAdapter:
        def __init__(self, mb: ManualPerceptionBackend) -> None:
            self._mb = mb

        def segment_person_roi(self, fr: np.ndarray, bbox: tuple[float, float, float, float]) -> AlphaROI | None:
            return self._mb.segment_frame(fr, bbox)

    manual_seg_adapter = (
        _ManualSegAdapter(shared_backend)
        if isinstance(shared_backend, ManualPerceptionBackend) and want_onnx_seg
        else None
    )
    backend_closed = False
    lazy_closed = False

    def _close_lazy_seg() -> bool:
        nonlocal lazy_closed
        if lazy_ext_seg[0] is not None:
            close_fn = getattr(lazy_ext_seg[0], "close", None)
            if callable(close_fn):
                close_fn()
            lazy_ext_seg[0] = None
            lazy_closed = True
            return True
        return False

    def _close_owned_backend() -> bool:
        nonlocal backend_closed, onnx_backend
        if owns_backend and shared_backend is not None and not backend_closed:
            shared_backend.close()
            backend_closed = True
            onnx_backend = None
            return True
        return False

    shot_perceptions: list[
        tuple[int, int, np.ndarray, np.ndarray | None, list[FramePerception], bool, Any, dict[str, Any] | None] | None
    ] = []
    try:
        # Phase 1: Layer 1 perception across ALL shots first so ORT sessions can be released
        # BEFORE Phase 2 optical flow & track building allocate peak buffers (-122 MiB Peak RSS).
        need_deferred_seg = False
        can_defer_onnx_seg = bool(
            want_onnx_seg
            and shared_backend is not None
            and not isinstance(shared_backend, ManualPerceptionBackend)
            and callable(getattr(shared_backend, "segment_person_roi", None))
        )
        defer_seg_accepts_kpts = _seg_accepts_kpts(shared_backend) if can_defer_onnx_seg else False

        for s_idx, (st, en) in enumerate(shot_bounds):
            shot_u8 = frames_u8[st:en]
            ext_p_shot = ext_person[st:en] if ext_person is not None else None
            resolved_shot: dict[str, Any] | None = None

            if pose_provided and perception_backend is None:
                if pose_per_frame_flag:
                    shot_pose_people = all_pose_people[st:en]
                    is_single_f = False
                else:
                    if s_idx == 0:
                        shot_pose_people = [all_pose_people[0]] + [[] for _ in range(max(0, en - st - 1))]
                        is_single_f = True
                    else:
                        shot_pose_people = [[] for _ in range(en - st)]
                        is_single_f = False
                ext_backend = ExternalPassthroughBackend(
                    shot_pose_people,
                    bg_lock_mode=bg_lock_mode,
                    seg_factory=(_get_lazy_seg if want_onnx_seg else None),
                )
                perceptions = ext_backend.perceive_shot(
                    shot_u8,
                    run_segmentation=want_onnx_seg,
                    external_person_mask=ext_p_shot,
                )
                wants_shot_seg = bool(want_onnx_seg and is_single_f and any(p.people for p in perceptions))
                if wants_shot_seg:
                    need_deferred_seg = True
                eff_seg_prov: Any = _get_lazy_seg() if wants_shot_seg else None
            else:
                assert shared_backend is not None
                defer_this_shot = bool(can_defer_onnx_seg and ext_p_shot is None)
                perceptions = shared_backend.perceive_shot(
                    shot_u8,
                    run_segmentation=(
                        False if defer_this_shot else (bg_lock_mode in ("auto", "strict_interior") and ext_p_shot is None)
                    ),
                    external_person_mask=ext_p_shot,
                )
                is_single_f = False
                if defer_this_shot:
                    # Deferred ONNX PPHumanSeg: run tracklet selection first, then segment ONLY selected eligible tracks!
                    resolved_shot = _resolve_shot_tracklets(
                        perceptions,
                        st,
                        en - st,
                        h,
                        w,
                        target_track=target_track,
                        roi_mode=roi_mode,
                        is_single_frame_pose=False,
                        analyze_all_people=analyze_all_people,
                    )
                    if resolved_shot.get("early_ineligible") is None:
                        obs_to_perc: dict[int, tuple[int, PersonPerception]] = resolved_shot["obs_to_perc"]
                        for _tid_s, tr_obs_s in resolved_shot["selected_indices"]:
                            if not tr_obs_s:
                                continue
                            # Skip PPHumanSeg on back-view-only tracks (mirrors _build_track_from_obs check!)
                            if tr_obs_s[0].method != "manual" and max(float(o.w_yaw) for o in tr_obs_s) < 0.05:
                                continue
                            # Conservative out-of-frame pre-check (never skip borderline visible chests!)
                            med_ppm_s = float(np.clip(float(np.median([o.px_per_mm for o in tr_obs_s])), 0.15, 4.0))
                            max_vis_s = max(
                                compute_framing_visibility(
                                    float(o.torso_xy[0]),
                                    float(o.torso_xy[1]),
                                    o.anchor_type,
                                    float(
                                        apply_view_override_yaw(np.array([o.yaw_rad], dtype=np.float64), view_angle)[0]
                                    ),
                                    med_ppm_s,
                                    w,
                                    h,
                                    margin_px=12.0,
                                )
                                for o in tr_obs_s
                            )
                            if max_vis_s < 0.05:
                                continue
                            for o_s in tr_obs_s:
                                if o_s.person_matte is not None:
                                    continue
                                tp = obs_to_perc.get(id(o_s))
                                if tp is None:
                                    continue
                                f_loc, perc_p = tp
                                matte_s = _call_segment_person_roi(
                                    shared_backend,
                                    shot_u8[f_loc],
                                    perc_p.bbox_xyxy,
                                    perc_p.kpts_xy,
                                    perc_p.kpts_conf,
                                    accepts_kpts=defer_seg_accepts_kpts,
                                )
                                perc_p.person_matte = matte_s
                                o_s.person_matte = matte_s
                    eff_seg_prov = None
                elif manual_seg_adapter is not None:
                    # Reuse ManualPerceptionBackend's single lazy PP-HumanSeg session — NEVER construct a duplicate!
                    eff_seg_prov = manual_seg_adapter
                    need_deferred_seg = True
                elif roi_mode == "manual" and want_onnx_seg:
                    eff_seg_prov = _get_lazy_seg()
                    need_deferred_seg = True
                else:
                    eff_seg_prov = None

            shot_perceptions.append(
                (st, en, shot_u8, ext_p_shot, perceptions, is_single_f, eff_seg_prov, resolved_shot)
            )

        # Immediately release ALL ORT sessions before optical flow & track building when not needed in Phase 2!
        released_any = False
        if not need_deferred_seg:
            released_any = _close_lazy_seg() or released_any
            released_any = _close_owned_backend() or released_any
            if released_any:
                _trim_process_heap()

        # Phase 2: Layer 2 optical flow, tracking, occlusion & fail-closed analysis
        for sp_idx in range(len(shot_perceptions)):
            entry = shot_perceptions[sp_idx]
            assert entry is not None
            st, en, shot_u8, ext_p_shot, perceptions, is_single_f, eff_seg_prov, resolved_shot = entry
            shot_patches: list[tuple[int, int, int, int, np.ndarray] | None] | None = (
                [None] * (en - st) if use_sparse_occ else None
            )
            shot, _ = _analyze_single_shot(
                shot_u8,
                st,
                en,
                fps,
                perceptions=perceptions,
                seg_provider=eff_seg_prov,
                ext_occ_shot=(ext_occ[st:en] if ext_occ is not None else None),
                ext_person_shot=ext_p_shot,
                bg_lock_mode=bg_lock_mode,
                matte_required=matte_required,
                target_track=target_track,
                roi_mode=roi_mode,
                view_angle=view_angle,
                camera_stabilize=camera_stabilize,
                chest_tilt_deg=chest_tilt_deg,
                is_single_frame_pose=is_single_f,
                analyze_all_people=analyze_all_people,
                compact_occ=compact_output,
                occ_out=(None if use_sparse_occ else full_occ[st:en]),
                sparse_occ=use_sparse_occ,
                occ_patches_out=shot_patches,
                resolved_tracklets=resolved_shot,
            )
            if use_sparse_occ and all_occ_patches is not None and shot_patches is not None:
                all_occ_patches[st:en] = shot_patches
            shots.append(shot)
            # Progressively release completed shot perceptions & temporary tracklet refs to cut peak RAM
            shot_perceptions[sp_idx] = None
    finally:
        # Release any remaining ONNX Runtime sessions (e.g. deferred manual/single-frame seg or error path)
        released_end = _close_lazy_seg()
        released_end = _close_owned_backend() or released_end
        if released_end:
            _trim_process_heap()

    ext_occ = None
    ext_person = None

    eligible_shots = [s for s in shots if s.eligible]
    has_eligible = len(eligible_shots) > 0
    if has_eligible:
        reason = f"ELIGIBLE ({len(eligible_shots)}/{len(shots)} shots, first={eligible_shots[0].reason})"
    else:
        reason = shots[0].reason if shots else "SKIPPED_EMPTY_VIDEO"

    debug_rgb: np.ndarray | None = None
    if render_debug:
        dbg_u8 = frames_u8.copy()
        occ_is_u8 = full_occ.dtype == np.uint8
        for s_idx, shot in enumerate(shots):
            active_subs = shot.sub_tracks if shot.sub_tracks else ([shot] if shot.eligible else [])
            for local_t in range(shot.length):
                f = shot.start + local_t
                vis = dbg_u8[f]
                occ_thr = 25 if occ_is_u8 else 0.1
                occ_hi = 90 if occ_is_u8 else 0.35
                if shot.eligible and full_occ.size > 0 and float(full_occ[f].max()) > occ_thr:
                    occ_mask_2d = full_occ[f] > occ_hi
                    if bool(occ_mask_2d.any()):
                        tinted = (vis[occ_mask_2d].astype(np.uint16) * np.uint16(166) >> np.uint16(8)) + np.array(
                            [90, 25, 25], dtype=np.uint16
                        )
                        vis[occ_mask_2d] = np.minimum(tinted, np.uint16(255)).astype(np.uint8)
                for p_meta in shot.detected_people_f0:
                    tid = int(p_meta.get("track_id", 0))
                    bx0, by0, bx1, by1 = [int(round(v)) for v in p_meta.get("bbox", [0, 0, 0, 0])]
                    bx0, by0 = max(0, min(w - 1, bx0)), max(0, min(h - 1, by0))
                    bx1, by1 = max(bx0 + 1, min(w - 1, bx1)), max(by0 + 1, min(h - 1, by1))
                    is_active = any(st_sub.eligible and st_sub.selected_track == tid for st_sub in active_subs)
                    box_col = (70, 230, 255) if is_active else (255, 190, 60)
                    if bx1 - bx0 > 8 and by1 - by0 > 8 and (shot.person_count > 1 or not shot.eligible):
                        cv2.rectangle(vis, (bx0, by0), (bx1, by1), box_col, 2, cv2.LINE_AA)
                        badge = f"#{tid} ({p_meta.get('view_angle', '?')})"
                        by_txt = max(18, by0 + 18)
                        cv2.rectangle(vis, (bx0, by_txt - 15), (min(w - 1, bx0 + 140), by_txt + 4), (15, 18, 24), -1)
                        cv2.putText(vis, badge, (bx0 + 4, by_txt), cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_col, 1, cv2.LINE_AA)

                if shot.eligible:
                    for st_p in active_subs:
                        if not st_p.eligible:
                            continue
                        ax = int(round(st_p.anchor_x_px[local_t]))
                        ay = int(round(st_p.anchor_y_px[local_t]))
                        cv2.circle(vis, (ax, ay), 5, (70, 220, 255), -1, cv2.LINE_AA)
                        if len(active_subs) > 1 or shot.person_count > 1:
                            cv2.putText(
                                vis,
                                f"#{st_p.selected_track}",
                                (ax + 8, max(16, ay - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                (70, 240, 255),
                                2,
                                cv2.LINE_AA,
                            )
                    yaw_d = math.degrees(float(shot.yaw_rad[local_t]))
                    txt = (
                        f"Shot {s_idx} f={f:03d} | ppl={shot.person_count} {shot.view_angle} yaw={yaw_d:+.0f}deg | "
                        f"w_tr={shot.w_track[local_t]:.2f} w_yaw={shot.w_yaw[local_t]:.2f} occ={shot.occ_coverage[local_t]:.2f}"
                    )
                    cv2.putText(vis, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 250, 255), 2, cv2.LINE_AA)
                else:
                    cv2.putText(
                        vis,
                        f"Shot {s_idx} SKIPPED: {shot.reason[:64]}",
                        (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (255, 110, 110),
                        2,
                        cv2.LINE_AA,
                    )
        if compact_output:
            debug_rgb = dbg_u8
        else:
            debug_rgb = np.empty((b, h, w, 3), dtype=np.float32)
            for fi in range(b):
                debug_rgb[fi] = dbg_u8[fi].astype(np.float32) * np.float32(1.0 / 255.0)
            del dbg_u8
    else:
        debug_rgb = _first_frame_dbg()

    return TrackAnalysisResult(
        frames=b,
        height=h,
        width=w,
        fps=float(fps),
        shots=shots,
        occlusion_mask=full_occ,
        has_external_matte=has_ext_occ,
        has_eligible_subject=has_eligible,
        reason=reason,
        debug_rgb=debug_rgb,
        occ_patches=all_occ_patches,
    )
