"""ComfyUI node definitions for ComfyUI-NatuPy."""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    from .natupy_comfy.physics import (
        ACTIVITIES,
        CONDITIONS,
        MAX_VOLUME_ML,
        MIN_VOLUME_ML,
        MotionSimulationResult,
        render_motion_plot,
        simulate_from_activity,
    )
    from .natupy_comfy.prompt_gate import evaluate_and_inject_prompt
    from .natupy_comfy.warp import warp_still_image_canvas, warp_video_self_refine
except ImportError:  # pragma: no cover - direct top-level import
    from natupy_comfy.physics import (
        ACTIVITIES,
        CONDITIONS,
        MAX_VOLUME_ML,
        MIN_VOLUME_ML,
        MotionSimulationResult,
        render_motion_plot,
        simulate_from_activity,
    )
    from natupy_comfy.prompt_gate import evaluate_and_inject_prompt
    from natupy_comfy.warp import warp_still_image_canvas, warp_video_self_refine

try:
    import torch  # type: ignore
except ImportError:
    torch = None  # Allows CPU-only unit tests without torch


def _images_to_numpy(images: Any) -> np.ndarray:
    if torch is not None and isinstance(images, torch.Tensor):
        arr = images.detach().to("cpu", dtype=torch.float32).numpy()
    else:
        arr = np.asarray(images, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.ndim != 4 or arr.shape[-1] < 3:
        raise ValueError(f"Expected ComfyUI IMAGE tensor (B, H, W, 3), got shape {arr.shape}.")
    return np.clip(arr[..., :3], 0.0, 1.0).astype(np.float32, copy=False)


def _numpy_to_images(arr: np.ndarray) -> Any:
    out = np.ascontiguousarray(np.clip(arr, 0.0, 1.0), dtype=np.float32)
    return torch.from_numpy(out) if torch is not None else out


def _numpy_to_mask(arr: np.ndarray) -> Any:
    out = np.ascontiguousarray(np.clip(arr, 0.0, 1.0), dtype=np.float32)
    return torch.from_numpy(out) if torch is not None else out


class NatuPySimulate:
    """Run NatuPy adult FEM-fitted secondary chest physics simulation for a target volume in mL."""

    CATEGORY = "NatuPy/Physics"
    DESCRIPTION = (
        "Simulates adult secondary chest surface displacement (19 points) using NatuPy "
        "for any volume between 100.0 and 984.55 mL."
    )
    RETURN_TYPES = ("NATUPY_MOTION", "STRING", "STRING")
    RETURN_NAMES = ("motion", "metrics_json", "summary")
    OUTPUT_TOOLTIPS = (
        "Simulated NatuPy motion payload for NatuPyMotionPreview or NatuPyPhysicsWarpV2V.",
        "JSON metrics including N3 dY/dZ, B3/U3 ratio, effective G, and FEM bucket status.",
        "Human-readable summary of the simulated physics response.",
    )
    FUNCTION = "simulate"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "volume_ml": (
                    "FLOAT",
                    {
                        "default": 400.0,
                        "min": MIN_VOLUME_ML,
                        "max": MAX_VOLUME_ML,
                        "step": 5.0,
                        "tooltip": "Single-side breast volume in mL (100.0 to 984.55 mL).",
                    },
                ),
                "condition": (
                    list(CONDITIONS),
                    {
                        "default": "bra",
                        "tooltip": "Support condition: bra, none, sports, or bikini.",
                    },
                ),
                "activity": (
                    list(ACTIVITIES),
                    {
                        "default": "jump_rope",
                        "tooltip": "Synthetic thorax motion driver.",
                    },
                ),
                "frames": (
                    "INT",
                    {"default": 124, "min": 8, "max": 600, "step": 1},
                ),
                "fps": (
                    "FLOAT",
                    {"default": 24.0, "min": 8.0, "max": 120.0, "step": 0.5},
                ),
                "confirm_adult_character": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Required: confirm subject is an adult character (NatuPy is for adult bodies only).",
                    },
                ),
            },
            "optional": {
                "softness": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 1.0,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "1.0 is FEM-standard; >1.0 amplifies sway for visual tuning.",
                    },
                ),
                "damping": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.25,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "1.0 is FEM-standard; smaller values prolong rebound settle.",
                    },
                ),
                "side": (["L", "R"], {"default": "L"}),
                "volume_mode": (
                    ["interpolate", "nearest", "strict"],
                    {
                        "default": "interpolate",
                        "tooltip": "How to map arbitrary mL values to NatuPy's 9 official FEM buckets.",
                    },
                ),
                "sim_fps": (
                    "INT",
                    {
                        "default": 120,
                        "min": 60,
                        "max": 240,
                        "step": 12,
                        "tooltip": "Internal physics integration rate (>=60 Hz recommended by NatuPy).",
                    },
                ),
                "frequency_hz": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 5.0,
                        "step": 0.1,
                        "tooltip": "0.0 uses activity default cadence (e.g., 2.0 Hz for jump_rope).",
                    },
                ),
                "amplitude_scale": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.1, "max": 2.0, "step": 0.05},
                ),
            },
        }

    def simulate(
        self,
        volume_ml: float,
        condition: str,
        activity: str,
        frames: int,
        fps: float,
        confirm_adult_character: bool,
        softness: float = 1.0,
        damping: float = 1.0,
        side: str = "L",
        volume_mode: str = "interpolate",
        sim_fps: int = 120,
        frequency_hz: float = 0.0,
        amplitude_scale: float = 1.0,
    ) -> tuple[MotionSimulationResult, str, str]:
        sim = simulate_from_activity(
            volume_ml=volume_ml,
            condition=condition,
            activity=activity,
            frames=frames,
            fps=fps,
            confirm_adult_character=confirm_adult_character,
            side=side,
            softness=softness,
            damping=damping,
            volume_mode=volume_mode,
            sim_fps=sim_fps,
            frequency_hz=frequency_hz,
            amplitude_scale=amplitude_scale,
        )
        return (sim, sim.to_metrics_json(), sim.summary_text())


class NatuPyPromptGateAndInject:
    """Auto-gated EN/JA prompt enhancer that translates NatuPy physics into visual prose (zero raw numbers)."""

    CATEGORY = "NatuPy/Physics"
    DESCRIPTION = (
        "Automatically detects whether a prompt depicts an eligible adult human upper body in motion, "
        "runs NatuPy for the target mL, and injects qualitative visual-language motion cues without "
        "raw numbers or equations. Safely passes non-human, out-of-frame, or underage prompts through unchanged."
    )
    RETURN_TYPES = ("STRING", "BOOLEAN", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("prompt", "applied", "gate_reason", "physics_clause", "metrics_json")
    OUTPUT_TOOLTIPS = (
        "Enhanced prompt (or verbatim original prompt if the automatic gate skipped).",
        "True when NatuPy physics was applied; wire into NatuPyPhysicsWarpV2V.enable_gate.",
        "Human-readable explanation of why the gate applied or skipped.",
        "Standalone generated visual motion clause (empty if skipped).",
        "Structured JSON telemetry for the simulation and gate decision.",
    )
    FUNCTION = "process_prompt"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "volume_ml": (
                    "FLOAT",
                    {"default": 400.0, "min": MIN_VOLUME_ML, "max": MAX_VOLUME_ML, "step": 5.0},
                ),
                "condition": (
                    ["auto", *CONDITIONS],
                    {
                        "default": "auto",
                        "tooltip": "'auto' infers support from prompt garments, falling back to fallback_condition.",
                    },
                ),
                "activity": (
                    ["auto", *ACTIVITIES],
                    {
                        "default": "auto",
                        "tooltip": "'auto' infers activity from prompt motion verbs.",
                    },
                ),
                "confirm_adult_character": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Required: confirm subject is an adult character; False safely passes prompt through.",
                    },
                ),
            },
            "optional": {
                "softness": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 2.0, "step": 0.05}),
                "damping": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 1.0, "step": 0.05}),
                "volume_mode": (["interpolate", "nearest", "strict"], {"default": "interpolate"}),
                "fallback_condition": (list(CONDITIONS), {"default": "bra"}),
                "fallback_activity": (list(ACTIVITIES), {"default": "walk"}),
                "preserve_garment_text": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Keep user's original clothing description untouched (recommended).",
                    },
                ),
                "gate_mode": (
                    ["rule", "rule_plus_llm"],
                    {
                        "default": "rule",
                        "tooltip": "'rule' uses zero-VRAM deterministic EN/JA gating; 'rule_plus_llm' optionally polishes prose via OpenAI-compatible API.",
                    },
                ),
                "llm_base_url": ("STRING", {"default": "", "tooltip": "Optional e.g. http://127.0.0.1:11434/v1"}),
                "llm_model": ("STRING", {"default": "", "tooltip": "Optional model name for rule_plus_llm."}),
                "llm_api_key": ("STRING", {"default": ""}),
            },
        }

    def process_prompt(
        self,
        prompt: str,
        volume_ml: float,
        condition: str,
        activity: str,
        confirm_adult_character: bool,
        softness: float = 1.0,
        damping: float = 1.0,
        volume_mode: str = "interpolate",
        fallback_condition: str = "bra",
        fallback_activity: str = "walk",
        preserve_garment_text: bool = True,
        gate_mode: str = "rule",
        llm_base_url: str = "",
        llm_model: str = "",
        llm_api_key: str = "",
    ) -> tuple[str, bool, str, str, str]:
        res = evaluate_and_inject_prompt(
            prompt=prompt,
            volume_ml=volume_ml,
            condition=condition,
            activity=activity,
            confirm_adult_character=confirm_adult_character,
            softness=softness,
            damping=damping,
            volume_mode=volume_mode,
            fallback_condition=fallback_condition,
            fallback_activity=fallback_activity,
            preserve_garment_text=preserve_garment_text,
            gate_mode=gate_mode,
            llm_base_url=llm_base_url,
            llm_model=llm_model,
            llm_api_key=llm_api_key,
        )
        return (
            res["prompt"],
            bool(res["applied"]),
            res["gate_reason"],
            res["physics_clause"],
            res["metrics_json"],
        )


class NatuPyPhysicsWarpV2V:
    """Prompt-preserving localized 2D TPS physics warp for video self-refinement (B>1) or still canvas (B=1)."""

    CATEGORY = "NatuPy/Physics"
    DESCRIPTION = (
        "Reproduces target mL NatuPy secondary motion in pixel space. For video batches (B>=3), automatically "
        "tracks the video's own thorax motion and warps ONLY the localized chest region + outputs a feathered "
        "bust_mask so Stage-2 low-denoise V2V preserves the user's original prompt, character, outfit, and audio. "
        "For single images (B=1), builds an N-frame physics-warped canvas video."
    )
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "BOOLEAN", "STRING", "STRING")
    RETURN_NAMES = ("images", "bust_mask", "debug_preview", "applied", "gate_reason", "telemetry_json")
    OUTPUT_TOOLTIPS = (
        "Warped video frames ready for low-denoise V2V / Canvas refinement (or untouched input if skipped).",
        "Soft feathered mask covering only the localized chest warp zone (for differential diffusion / masked V2V).",
        "Optional diagnostic overlay showing thorax ROI and NatuPy control points.",
        "True if physics warp was applied; False if passed through untouched.",
        "Explanation of auto-detection, mode, and skip/apply decision.",
        "JSON telemetry with tracked thorax amplitude, px_per_mm, and NatuPy physical response.",
    )
    FUNCTION = "warp"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "images": ("IMAGE",),
                "volume_ml": (
                    "FLOAT",
                    {"default": 400.0, "min": MIN_VOLUME_ML, "max": MAX_VOLUME_ML, "step": 5.0},
                ),
                "condition": (list(CONDITIONS), {"default": "bra"}),
                "fps": ("FLOAT", {"default": 24.0, "min": 8.0, "max": 120.0, "step": 0.5}),
                "confirm_adult_character": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Required: confirm subject is an adult character; False safely passes frames through.",
                    },
                ),
            },
            "optional": {
                "enable_gate": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Wire from NatuPyPromptGateAndInject.applied to automatically skip non-human prompts.",
                    },
                ),
                "motion_override": (
                    "NATUPY_MOTION",
                    {
                        "tooltip": "Optional precomputed NATUPY_MOTION (used for still-image canvas mode or custom driver).",
                    },
                ),
                "pose_keypoints_json": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional OpenPose/DWPose POSE_KEYPOINT JSON for exact skeleton alignment.",
                    },
                ),
                "roi_mode": (["auto", "manual"], {"default": "auto"}),
                "view_angle": (["auto", "side_right", "side_left", "front"], {"default": "auto"}),
                "softness": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 2.0, "step": 0.05}),
                "damping": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 1.0, "step": 0.05}),
                "volume_mode": (["interpolate", "nearest", "strict"], {"default": "interpolate"}),
                "warp_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.5, "step": 0.05}),
                "still_activity": (
                    list(ACTIVITIES),
                    {
                        "default": "jump_rope",
                        "tooltip": "Activity used only when input is a single still image (B=1) without motion_override.",
                    },
                ),
                "still_frames": (
                    "INT",
                    {
                        "default": 72,
                        "min": 8,
                        "max": 300,
                        "step": 1,
                        "tooltip": "Output frame count when input is a single still image (B=1) without motion_override.",
                    },
                ),
                "thorax_scale": (
                    "FLOAT",
                    {
                        "default": 0.72,
                        "min": 0.1,
                        "max": 1.2,
                        "step": 0.02,
                        "tooltip": "Still-image mode only: vertical thorax shift attenuation to prevent frame clipping.",
                    },
                ),
                "manual_chest_x": ("FLOAT", {"default": 0.56, "min": 0.05, "max": 0.95, "step": 0.01}),
                "manual_chest_y": ("FLOAT", {"default": 0.74, "min": 0.05, "max": 0.95, "step": 0.01}),
                "manual_px_per_mm": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 3.0, "step": 0.05, "tooltip": "0.0 = auto-estimate."},
                ),
                "chest_tilt_deg": ("FLOAT", {"default": -12.0, "min": -35.0, "max": 35.0, "step": 1.0}),
                "render_debug": ("BOOLEAN", {"default": False}),
            },
        }

    def warp(
        self,
        images: Any,
        volume_ml: float,
        condition: str,
        fps: float,
        confirm_adult_character: bool,
        enable_gate: bool = True,
        motion_override: MotionSimulationResult | None = None,
        pose_keypoints_json: str = "",
        roi_mode: str = "auto",
        view_angle: str = "auto",
        softness: float = 1.0,
        damping: float = 1.0,
        volume_mode: str = "interpolate",
        warp_strength: float = 1.0,
        still_activity: str = "jump_rope",
        still_frames: int = 72,
        thorax_scale: float = 0.72,
        manual_chest_x: float = 0.56,
        manual_chest_y: float = 0.74,
        manual_px_per_mm: float = 0.0,
        chest_tilt_deg: float = -12.0,
        render_debug: bool = False,
    ) -> tuple[Any, Any, Any, bool, str, str]:
        arr = _images_to_numpy(images)
        b = arr.shape[0]

        if b == 1:
            if not enable_gate or confirm_adult_character is not True:
                sim = None
            elif motion_override is not None:
                sim = motion_override
            else:
                sim = simulate_from_activity(
                    volume_ml=volume_ml,
                    condition=condition,
                    activity=still_activity,
                    frames=still_frames,
                    fps=fps,
                    confirm_adult_character=True,
                    softness=softness,
                    damping=damping,
                    volume_mode=volume_mode,
                    sim_fps=max(120, int(round(fps * 4))),
                )
            if sim is None:
                h, w = arr.shape[1:3]
                reason = "SKIPPED_DISABLED_BY_UPSTREAM_GATE" if not enable_gate else "SKIPPED_ADULT_NOT_CONFIRMED"
                return (
                    _numpy_to_images(arr),
                    _numpy_to_mask(np.zeros((1, h, w), dtype=np.float32)),
                    _numpy_to_images(arr),
                    False,
                    reason,
                    f'{{"applied": false, "reason": "{reason}"}}',
                )
            res = warp_still_image_canvas(
                ref_image_rgb_f32=arr,
                sim=sim,
                confirm_adult_character=confirm_adult_character,
                enable_gate=enable_gate,
                warp_strength=warp_strength,
                thorax_scale=thorax_scale,
                roi_mode=roi_mode,
                view_angle=view_angle,
                pose_keypoints_json=pose_keypoints_json,
                manual_chest_x=manual_chest_x,
                manual_chest_y=manual_chest_y,
                manual_px_per_mm=manual_px_per_mm,
                chest_tilt_deg=chest_tilt_deg,
                render_debug=render_debug,
            )
        else:
            res = warp_video_self_refine(
                images_rgb_f32=arr,
                fps=fps,
                volume_ml=volume_ml,
                condition=condition,
                confirm_adult_character=confirm_adult_character,
                enable_gate=enable_gate,
                softness=softness,
                damping=damping,
                volume_mode=volume_mode,
                warp_strength=warp_strength,
                roi_mode=roi_mode,
                view_angle=view_angle,
                pose_keypoints_json=pose_keypoints_json,
                manual_chest_x=manual_chest_x,
                manual_chest_y=manual_chest_y,
                manual_px_per_mm=manual_px_per_mm,
                chest_tilt_deg=chest_tilt_deg,
                motion_override=motion_override,
                render_debug=render_debug,
            )

        return (
            _numpy_to_images(res.images_rgb),
            _numpy_to_mask(res.bust_mask),
            _numpy_to_images(res.debug_rgb),
            bool(res.applied),
            res.reason,
            res.to_telemetry_json(),
        )


class NatuPyMotionPreview:
    """Render a 3-panel waveform preview IMAGE (Thorax Y, N3/U3/B3 dY, N3 dZ) from NATUPY_MOTION."""

    CATEGORY = "NatuPy/Physics"
    DESCRIPTION = "Renders a diagnostic waveform plot IMAGE of a NatuPy simulation for PreviewImage."
    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "summary", "metrics_json")
    FUNCTION = "render"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "motion": ("NATUPY_MOTION",),
            },
            "optional": {
                "width": ("INT", {"default": 960, "min": 480, "max": 1920, "step": 16}),
                "height": ("INT", {"default": 540, "min": 320, "max": 1080, "step": 16}),
            },
        }

    def render(
        self,
        motion: MotionSimulationResult,
        width: int = 960,
        height: int = 540,
    ) -> tuple[Any, str, str]:
        rgb_u8 = render_motion_plot(motion, width=width, height=height)
        batch = (rgb_u8.astype(np.float32) / 255.0)[None, ...]
        return (_numpy_to_images(batch), motion.summary_text(), motion.to_metrics_json())


NODE_CLASS_MAPPINGS = {
    "NatuPySimulate": NatuPySimulate,
    "NatuPyPromptGateAndInject": NatuPyPromptGateAndInject,
    "NatuPyPhysicsWarpV2V": NatuPyPhysicsWarpV2V,
    "NatuPyMotionPreview": NatuPyMotionPreview,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NatuPySimulate": "NatuPy: Physics Simulator (mL)",
    "NatuPyPromptGateAndInject": "NatuPy: Auto-Gated Prompt Physics (Text)",
    "NatuPyPhysicsWarpV2V": "NatuPy: Physics Warp V2V (Self-Refine / Canvas)",
    "NatuPyMotionPreview": "NatuPy: Motion Waveform Preview",
}
