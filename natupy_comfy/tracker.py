"""Backward-compatible public tracking API facade delegating to Layer 1 (`perception/`) & Layer 2 (`temporal/`)."""

from __future__ import annotations

from .perception.external_passthrough import (
    extract_pose_per_frame_coco17 as _extract_pose_per_frame,
    parse_single_pose_frame_coco17 as parse_pose_keypoints,
)
from .perception.manual import (
    build_manual_ref_bank as _build_manual_ref_bank,
    register_manual_ref_patches as _register_manual_ref_patches,
)
from .temporal.cadence import measure_fg_cadence as _measure_fg_cadence
from .temporal.camera import (
    compute_camera_motion_step as _compute_camera_motion_step,
    estimate_high_freq_noise_px as _estimate_high_freq_noise_px,
    zero_phase_bandpass as _zero_phase_bandpass,
)
from .temporal.kinematics import (
    compute_framing_visibility as _compute_framing_visibility,
    smoothstep as _smoothstep,
    yaw_to_view_label as _yaw_to_view_label,
)
from .temporal.occlusion import (
    compute_chest_occ_coverage_fast,
    compute_occ_metrics_for_shot,
    merge_occ_patch as _merge_occ_patch,
    normalize_external_occlusion_mask,
    rasterize_pose_capsules as _rasterize_pose_capsules,
)
from .temporal.pipeline import (
    BG_LOCK_MODES,
    ShotTrack,
    TrackAnalysisResult,
    analyze_video_track,
)
from .temporal.shots import detect_shot_cuts
from .temporal.tracklet import (
    PersonObs as _PersonObs,
    box_iou as _box_iou,
    match_tracklets as _match_tracklets,
)

__all__ = [
    "BG_LOCK_MODES",
    "ShotTrack",
    "TrackAnalysisResult",
    "analyze_video_track",
    "detect_shot_cuts",
    "parse_pose_keypoints",
    "compute_chest_occ_coverage_fast",
    "compute_occ_metrics_for_shot",
    "normalize_external_occlusion_mask",
    "_PersonObs",
    "_box_iou",
    "_match_tracklets",
    "_build_manual_ref_bank",
    "_register_manual_ref_patches",
    "_measure_fg_cadence",
    "_compute_camera_motion_step",
    "_estimate_high_freq_noise_px",
    "_zero_phase_bandpass",
    "_compute_framing_visibility",
    "_smoothstep",
    "_yaw_to_view_label",
    "_merge_occ_patch",
    "_rasterize_pose_capsules",
    "_extract_pose_per_frame",
]
