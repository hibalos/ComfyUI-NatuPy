"""Core package for ComfyUI-NatuPy."""

from .physics import (
    ACTIVITIES,
    CONDITIONS,
    OFFICIAL_VOLUMES_ML,
    MotionSimulationResult,
    render_motion_plot,
    simulate_from_activity,
    simulate_from_thorax_track,
)
from .prompt_gate import (
    GateDecision,
    evaluate_and_inject_prompt,
    evaluate_prompt_gate,
)
from .warp import (
    WarpResult,
    detect_subject_and_chest,
    warp_still_image_canvas,
    warp_video_self_refine,
)

__version__ = "0.1.0"

__all__ = [
    "ACTIVITIES",
    "CONDITIONS",
    "OFFICIAL_VOLUMES_ML",
    "MotionSimulationResult",
    "GateDecision",
    "WarpResult",
    "simulate_from_activity",
    "simulate_from_thorax_track",
    "render_motion_plot",
    "evaluate_prompt_gate",
    "evaluate_and_inject_prompt",
    "detect_subject_and_chest",
    "warp_video_self_refine",
    "warp_still_image_canvas",
]
