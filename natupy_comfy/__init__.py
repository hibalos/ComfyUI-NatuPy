"""Core package for ComfyUI-NatuPy."""

from .advisor import (
    CONDITION_MOBILITY_RANK,
    AdvisorResult,
    apply_monotonic_advice,
    is_loopback_url,
    neutral_advice,
    query_semantic_advisor,
    select_advisor_frame_indices,
)
from .composite import composite_stage2_frames
from .physics import (
    ACTIVITIES,
    CONDITIONS,
    OFFICIAL_VOLUMES_ML,
    DualSwayResult,
    MotionSimulationResult,
    render_motion_plot,
    rotate_world_drive_to_thorax,
    simulate_dual_from_thorax_drives,
    simulate_from_activity,
    simulate_from_thorax_track,
    soft_knee_limit_drive_vec,
)
from .prompt_gate import (
    GateDecision,
    check_minor_guard,
    evaluate_and_inject_prompt,
    evaluate_prompt_gate,
)
from .tracker import (
    ShotTrack,
    TrackAnalysisResult,
    analyze_video_track,
    detect_shot_cuts,
)
from .warp import (
    VAE_STRIDES,
    WARP_MODES,
    SubjectDetection,
    WarpResult,
    compute_pixel_det_j_min,
    detect_subject_and_chest,
    group_latent_mask_temporal,
    warp_still_image_canvas,
    warp_video_self_refine,
)

__version__ = "0.2.6"

__all__ = [
    "__version__",
    "ACTIVITIES",
    "CONDITIONS",
    "CONDITION_MOBILITY_RANK",
    "OFFICIAL_VOLUMES_ML",
    "VAE_STRIDES",
    "WARP_MODES",
    "MotionSimulationResult",
    "DualSwayResult",
    "GateDecision",
    "ShotTrack",
    "TrackAnalysisResult",
    "AdvisorResult",
    "SubjectDetection",
    "WarpResult",
    "check_minor_guard",
    "evaluate_prompt_gate",
    "evaluate_and_inject_prompt",
    "simulate_from_activity",
    "simulate_from_thorax_track",
    "simulate_dual_from_thorax_drives",
    "rotate_world_drive_to_thorax",
    "soft_knee_limit_drive_vec",
    "render_motion_plot",
    "detect_shot_cuts",
    "analyze_video_track",
    "query_semantic_advisor",
    "apply_monotonic_advice",
    "neutral_advice",
    "is_loopback_url",
    "select_advisor_frame_indices",
    "detect_subject_and_chest",
    "compute_pixel_det_j_min",
    "group_latent_mask_temporal",
    "warp_video_self_refine",
    "warp_still_image_canvas",
    "composite_stage2_frames",
]
