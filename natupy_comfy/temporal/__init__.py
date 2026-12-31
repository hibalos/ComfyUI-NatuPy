"""Layer 2 Temporal, Kinematics & Cadence package."""

from .cadence import measure_fg_cadence
from .camera import (
    compute_camera_motion_step,
    estimate_high_freq_noise_px,
    repair_camera_steps,
    zero_phase_bandpass,
)
from .fail_closed import (
    RECOVERY_CLEAN_STREAK,
    TAU_DOWN_FRAMES,
    TAU_UP_FRAMES,
    ZERO_CLAMP_EPS,
    compute_fail_closed_w_track,
    detect_ambiguous_crossing,
    evaluate_matte_health,
)
from .kinematics import (
    apply_view_override_yaw,
    coco17_to_obs_dict,
    compute_framing_visibility,
    compute_thorax_kinematics,
    smoothstep,
    yaw_to_view_label,
)
from .occlusion import (
    compute_chest_occ_coverage_fast,
    compute_occ_metrics_for_shot,
    merge_occ_patch,
    normalize_external_occlusion_mask,
    rasterize_pose_capsules,
)
from .pipeline import (
    BG_LOCK_MODES,
    ShotTrack,
    TrackAnalysisResult,
    analyze_video_track,
)
from .shots import detect_shot_cuts
from .tracklet import (
    PersonObs,
    box_iou,
    canonical_track_order,
    filter_persistent_tracklets,
    match_tracklets,
    summarize_detected_people,
)

__all__ = [
    "BG_LOCK_MODES",
    "TAU_DOWN_FRAMES",
    "TAU_UP_FRAMES",
    "RECOVERY_CLEAN_STREAK",
    "ZERO_CLAMP_EPS",
    "PersonObs",
    "ShotTrack",
    "TrackAnalysisResult",
    "detect_shot_cuts",
    "box_iou",
    "match_tracklets",
    "filter_persistent_tracklets",
    "canonical_track_order",
    "summarize_detected_people",
    "smoothstep",
    "yaw_to_view_label",
    "coco17_to_obs_dict",
    "compute_thorax_kinematics",
    "apply_view_override_yaw",
    "compute_framing_visibility",
    "zero_phase_bandpass",
    "estimate_high_freq_noise_px",
    "compute_camera_motion_step",
    "repair_camera_steps",
    "measure_fg_cadence",
    "rasterize_pose_capsules",
    "merge_occ_patch",
    "compute_chest_occ_coverage_fast",
    "compute_occ_metrics_for_shot",
    "normalize_external_occlusion_mask",
    "evaluate_matte_health",
    "detect_ambiguous_crossing",
    "compute_fail_closed_w_track",
    "analyze_video_track",
]
