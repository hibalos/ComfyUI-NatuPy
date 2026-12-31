"""Layer 1 Perception package: unified protocol, SHA-256 ONNX registry, CPU ONNX, external passthrough, and manual ROI."""

from .external_passthrough import (
    ExternalPassthroughBackend,
    extract_pose_per_frame_coco17,
    parse_single_pose_frame_coco17,
)
from .manual import (
    ManualPerceptionBackend,
    build_manual_ref_bank,
    manual_chest_bbox,
    register_manual_ref_patches,
)
from .model_registry import (
    MODEL_MANIFEST,
    ModelSpec,
    ModelUnavailableError,
    ensure_model,
    is_offline_mode,
    resolve_model_dir,
    safe_extract_onnx_from_zip,
    verify_model_file,
)
from .protocol import (
    COCO17_NAMES,
    AlphaROI,
    FramePerception,
    PerceptionBackend,
    PersonPerception,
    normalize_external_person_mask,
    person_matte_from_full_mask,
)

__all__ = [
    "COCO17_NAMES",
    "AlphaROI",
    "PersonPerception",
    "FramePerception",
    "PerceptionBackend",
    "person_matte_from_full_mask",
    "normalize_external_person_mask",
    "MODEL_MANIFEST",
    "ModelSpec",
    "ModelUnavailableError",
    "resolve_model_dir",
    "is_offline_mode",
    "verify_model_file",
    "safe_extract_onnx_from_zip",
    "ensure_model",
    "ExternalPassthroughBackend",
    "extract_pose_per_frame_coco17",
    "parse_single_pose_frame_coco17",
    "ManualPerceptionBackend",
    "build_manual_ref_bank",
    "register_manual_ref_patches",
    "manual_chest_bbox",
]
