"""Layer 4 Warp package: canonical TPS, AlphaROI bg_lock, Jacobian guard, hybrid occlusion render, video & still pipelines."""

from .bg_lock import (
    _compute_bg_lock_keep_roi,
    alpha_roi_to_full_mask,
    compute_bg_lock_from_alpha_roi,
)
from .jacobian import (
    _clamp_pixel_det_j_roi,
    compute_pixel_det_j_min,
)
from .pipeline import (
    MULTI_PERSON_MODES,
    VAE_STRIDES,
    WARP_MODES,
    SubjectDetection,
    WarpResult,
    _parse_per_track_volumes_json,
    detect_subject_and_chest,
    warp_video_self_refine,
)
from .render import (
    _build_person_field_roi,
    _compute_occlusion_weights_with_hysteresis,
    _finalize_and_remap_roi,
    _sample_canonical_to_roi,
    _smooth_shot_weights_preserving_hard_zeros,
    _solve_single_side_coarse_field,
    _warp_single_frame_float32,
    group_latent_mask_temporal,
)
from .still import warp_still_image_canvas
from .tps import (
    _SingleSideTPSBasis,
    _build_single_side_tps_basis,
    _project_3d_to_canonical_mm,
    _project_n3_apex_xy,
    _side_visibility_weights_for_yaw,
    _thorax_origin_from_anchor,
)

__all__ = [
    "MULTI_PERSON_MODES",
    "VAE_STRIDES",
    "WARP_MODES",
    "SubjectDetection",
    "WarpResult",
    "detect_subject_and_chest",
    "compute_pixel_det_j_min",
    "group_latent_mask_temporal",
    "compute_bg_lock_from_alpha_roi",
    "alpha_roi_to_full_mask",
    "warp_video_self_refine",
    "warp_still_image_canvas",
    "_compute_bg_lock_keep_roi",
    "_clamp_pixel_det_j_roi",
    "_parse_per_track_volumes_json",
    "_build_person_field_roi",
    "_finalize_and_remap_roi",
    "_warp_single_frame_float32",
    "_compute_occlusion_weights_with_hysteresis",
    "_smooth_shot_weights_preserving_hard_zeros",
    "_SingleSideTPSBasis",
    "_build_single_side_tps_basis",
    "_project_3d_to_canonical_mm",
    "_project_n3_apex_xy",
    "_side_visibility_weights_for_yaw",
    "_thorax_origin_from_anchor",
]
