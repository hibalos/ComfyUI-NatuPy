"""Layer 4 Warp package: unified 3D-projected diffeomorphic SVF, 2-tier clean plate, AlphaROI bg_lock, Jacobian guard, video & still pipelines."""

from .bg_lock import (
    _compute_bg_lock_keep_roi,
    alpha_roi_to_full_mask,
    compute_bg_lock_from_alpha_roi,
)
from .clean_plate import (
    ShotCleanPlate,
    build_eroded_pull_push_plate,
    build_shot_clean_plate,
    resolve_clean_plate_roi,
)
from .jacobian import (
    _clamp_pixel_det_j_roi,
    compute_pixel_det_j_min,
)
from .pipeline import (
    BG_LOCK_MODES,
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
    _compute_occlusion_weights_with_hysteresis,
    _finalize_and_remap_roi,
    _sample_svf_field_to_roi,
    _smooth_shot_weights_preserving_hard_zeros,
    group_latent_mask_temporal,
)
from .still import warp_still_image_canvas
from .surface3d import (
    Surface3DFieldResult,
    Surface3DGeometryCache,
    build_3d_svf_field,
    rotation_matrix_3d,
)
from .svf import (
    SVFMetrics,
    compute_field_strain_maps,
    integrate_svf,
)
from .tps import (
    _project_3d_to_canonical_mm,
    _project_n3_apex_xy,
    _side_visibility_weights_for_yaw,
    _thorax_origin_from_anchor,
    get_canonical_rest,
    get_canonical_rest_19,
)

__all__ = [
    "BG_LOCK_MODES",
    "MULTI_PERSON_MODES",
    "VAE_STRIDES",
    "WARP_MODES",
    "SubjectDetection",
    "WarpResult",
    "SVFMetrics",
    "integrate_svf",
    "compute_field_strain_maps",
    "Surface3DFieldResult",
    "Surface3DGeometryCache",
    "build_3d_svf_field",
    "rotation_matrix_3d",
    "ShotCleanPlate",
    "build_shot_clean_plate",
    "build_eroded_pull_push_plate",
    "resolve_clean_plate_roi",
    "detect_subject_and_chest",
    "compute_pixel_det_j_min",
    "group_latent_mask_temporal",
    "compute_bg_lock_from_alpha_roi",
    "alpha_roi_to_full_mask",
    "warp_video_self_refine",
    "warp_still_image_canvas",
    "get_canonical_rest",
    "get_canonical_rest_19",
    "_compute_bg_lock_keep_roi",
    "_clamp_pixel_det_j_roi",
    "_parse_per_track_volumes_json",
    "_sample_svf_field_to_roi",
    "_finalize_and_remap_roi",
    "_compute_occlusion_weights_with_hysteresis",
    "_smooth_shot_weights_preserving_hard_zeros",
    "_project_3d_to_canonical_mm",
    "_project_n3_apex_xy",
    "_side_visibility_weights_for_yaw",
    "_thorax_origin_from_anchor",
]
