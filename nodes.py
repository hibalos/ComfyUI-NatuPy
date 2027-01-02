"""ComfyUI node definitions for ComfyUI-NatuPy v0.4.2 (7 nodes)."""

from __future__ import annotations

import json
import math
import os
from typing import Any

import numpy as np

if __package__:
    from .natupy_comfy.advisor import (
        AdvisorResult,
        apply_monotonic_advice,
        neutral_advice,
        query_semantic_advisor,
        select_advisor_frame_indices_by_shot,
    )
    from .natupy_comfy.composite import composite_stage2_frames
    from .natupy_comfy.physics import (
        ACTIVITIES,
        CONDITIONS,
        MAX_VOLUME_ML,
        MIN_VOLUME_ML,
        MotionSimulationResult,
        render_motion_plot,
        simulate_from_activity,
    )
    from .natupy_comfy.perception.protocol import _safe_cast_to_f32
    from .natupy_comfy.prompt_gate import check_minor_guard, evaluate_and_inject_prompt
    from .natupy_comfy.tracker import BG_LOCK_MODES, TrackAnalysisResult, analyze_video_track
    from .natupy_comfy.warp import (
        MULTI_PERSON_MODES,
        VAE_STRIDES,
        WARP_MODES,
        warp_still_image_canvas,
        warp_video_self_refine,
    )
else:  # pragma: no cover - direct top-level import
    from natupy_comfy.advisor import (
        AdvisorResult,
        apply_monotonic_advice,
        neutral_advice,
        query_semantic_advisor,
        select_advisor_frame_indices_by_shot,
    )
    from natupy_comfy.composite import composite_stage2_frames
    from natupy_comfy.physics import (
        ACTIVITIES,
        CONDITIONS,
        MAX_VOLUME_ML,
        MIN_VOLUME_ML,
        MotionSimulationResult,
        render_motion_plot,
        simulate_from_activity,
    )
    from natupy_comfy.perception.protocol import _safe_cast_to_f32
    from natupy_comfy.prompt_gate import check_minor_guard, evaluate_and_inject_prompt
    from natupy_comfy.tracker import BG_LOCK_MODES, TrackAnalysisResult, analyze_video_track
    from natupy_comfy.warp import (
        MULTI_PERSON_MODES,
        VAE_STRIDES,
        WARP_MODES,
        warp_still_image_canvas,
        warp_video_self_refine,
    )

try:
    import torch  # type: ignore
except ImportError:
    torch = None  # Allows CPU-only unit tests without torch

try:
    import comfy.model_management as _comfy_mm  # type: ignore
    import comfy.utils as _comfy_utils  # type: ignore
except ImportError:
    _comfy_mm = None
    _comfy_utils = None

_BG_LOCK_CHOICES: tuple[str, ...] = tuple(
    dict.fromkeys(("auto", "external_only", "strict_interior", "off", *BG_LOCK_MODES))
)

# Sentinel distinguishing an UNCONNECTED optional lazy input from a LINKED pending input (None)
_UNCONNECTED = object()


def _check_comfy_interrupt() -> None:
    """Honor ComfyUI cancel/interrupt requests when running inside ComfyUI (no-op standalone)."""
    if _comfy_mm is not None:
        fn = getattr(_comfy_mm, "throw_exception_if_processing_interrupted", None)
        if callable(fn):
            fn()


class _OptionalProgressBar:
    """Guarded wrapper around comfy.utils.ProgressBar (silent no-op outside ComfyUI)."""

    def __init__(self, total: int) -> None:
        self._pbar = None
        if _comfy_utils is not None and total > 0:
            cls = getattr(_comfy_utils, "ProgressBar", None)
            if cls is not None:
                try:
                    self._pbar = cls(int(total))
                except Exception:
                    self._pbar = None

    def update(self, value: int = 1) -> None:
        if self._pbar is not None:
            try:
                self._pbar.update(int(value))
            except Exception:
                pass


def _images_to_numpy(images: Any) -> np.ndarray:
    if torch is not None and isinstance(images, torch.Tensor):
        arr = images.detach().to("cpu", dtype=torch.float32).numpy()
    else:
        arr = _safe_cast_to_f32(np.asarray(images))
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.ndim != 4 or arr.shape[-1] < 3:
        raise ValueError(f"Expected ComfyUI IMAGE tensor (B, H, W, 3), got shape {arr.shape}.")
    return np.clip(arr[..., :3], np.float32(0.0), np.float32(1.0)).astype(np.float32, copy=False)


def _images_to_u8_numpy(images: Any) -> np.ndarray:
    """Convert ComfyUI IMAGE tensor or ndarray to contiguous uint8 RGB (B, H, W, 3) with minimal peak RAM."""
    if torch is not None and isinstance(images, torch.Tensor):
        t = images.detach()
        if t.ndim == 3:
            t = t.unsqueeze(0)
        if t.ndim != 4 or int(t.shape[-1]) < 3:
            raise ValueError(f"Expected ComfyUI IMAGE tensor (B, H, W, 3), got shape {tuple(t.shape)}.")
        b, h, w = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])
        if t.dtype == torch.uint8:
            arr_u8 = t[..., :3].to("cpu").numpy()
            return np.array(arr_u8, dtype=np.uint8, copy=True, order="C")
        out_u8 = np.empty((b, h, w, 3), dtype=np.uint8)
        if b == 0 or h == 0 or w == 0:
            return out_u8
        scratch = np.empty((h, w, 3), dtype=np.float32)
        for i in range(b):
            f_np = t[i, ..., :3].to("cpu", dtype=torch.float32).numpy()
            np.clip(f_np, np.float32(0.0), np.float32(1.0), out=scratch)
            if not math.isfinite(float(scratch.min())):
                np.nan_to_num(scratch, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
            scratch *= np.float32(255.0)
            np.rint(scratch, out=scratch)
            out_u8[i] = scratch.astype(np.uint8)
        return out_u8

    raw = np.asarray(images)
    if raw.ndim == 3:
        raw = raw[None, ...]
    if raw.ndim != 4 or raw.shape[-1] < 3:
        raise ValueError(f"Expected ComfyUI IMAGE tensor (B, H, W, 3), got shape {raw.shape}.")
    if raw.dtype == np.uint8:
        return np.array(raw[..., :3], dtype=np.uint8, copy=True, order="C")
    b, h, w = int(raw.shape[0]), int(raw.shape[1]), int(raw.shape[2])
    out_u8 = np.empty((b, h, w, 3), dtype=np.uint8)
    if b == 0 or h == 0 or w == 0:
        return out_u8
    scratch = np.empty((h, w, 3), dtype=np.float32)
    for i in range(b):
        f_np = _safe_cast_to_f32(np.asarray(raw[i, ..., :3]))
        np.clip(f_np, np.float32(0.0), np.float32(1.0), out=scratch)
        if not math.isfinite(float(scratch.min())):
            np.nan_to_num(scratch, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
        scratch *= np.float32(255.0)
        np.rint(scratch, out=scratch)
        out_u8[i] = scratch.astype(np.uint8)
    return out_u8


def _slice_single_frame_to_numpy(images: Any, frame_idx: int) -> np.ndarray:
    """Extract only one frame to CPU numpy without copying the whole video tensor."""
    if torch is not None and isinstance(images, torch.Tensor):
        f = images[frame_idx] if images.ndim == 4 else images
        if f.dtype == torch.uint8:
            return np.array(f[..., :3].detach().to("cpu").numpy(), dtype=np.uint8, copy=True, order="C")
        arr = f[..., :3].detach().to("cpu", dtype=torch.float32).numpy()
    else:
        raw = np.asarray(images[frame_idx] if np.ndim(images) == 4 else images)
        if raw.dtype == np.uint8:
            return np.array(raw[..., :3], dtype=np.uint8, copy=True, order="C")
        arr = _safe_cast_to_f32(np.asarray(raw[..., :3]))
    return np.clip(arr, np.float32(0.0), np.float32(1.0)).astype(np.float32, copy=False)


def _batch_frame_count(images: Any) -> int:
    shape = getattr(images, "shape", None)
    if shape is not None:
        return int(shape[0]) if len(shape) == 4 else 1
    arr = np.asarray(images)
    return int(arr.shape[0]) if arr.ndim == 4 else 1


def _mask_to_numpy(mask: Any) -> np.ndarray | None:
    if mask is None or mask is _UNCONNECTED:
        return None
    owned = False
    if torch is not None and isinstance(mask, torch.Tensor):
        raw = mask.detach().to("cpu")
        is_u8 = raw.dtype == torch.uint8
        if is_u8:
            arr = raw.to(dtype=torch.float32).numpy()
            owned = True
        else:
            arr = raw.to(dtype=torch.float32).numpy()
    else:
        raw = np.asarray(mask)
        is_u8 = raw.dtype == np.uint8
        if raw.dtype == np.float32:
            arr = raw
        else:
            arr = _safe_cast_to_f32(raw)
            owned = True
    if arr.size == 0:
        return arr.astype(np.float32, copy=False)
    if is_u8:
        mx_u8 = float(arr.max())
        if mx_u8 > 1.0:
            if owned and arr.flags.writeable:
                arr *= np.float32(1.0 / 255.0)
            else:
                arr = arr * np.float32(1.0 / 255.0)
        return arr
    # Fast-path: single min/max pass catches NaN/±inf and skips all extra copies when already finite in [0, 1]!
    mn = float(arr.min())
    mx = float(arr.max())
    if math.isfinite(mn) and math.isfinite(mx):
        if 0.0 <= mn and mx <= 1.0:
            return arr
        if owned and arr.flags.writeable:
            np.clip(arr, np.float32(0.0), np.float32(1.0), out=arr)
            return arr
        return np.clip(arr, np.float32(0.0), np.float32(1.0)).astype(np.float32, copy=False)
    # Preserve non-finite values (+inf, -inf, NaN) instead of clipping ±inf to [0, 1]
    # so downstream matte health checks always fail closed.
    return np.where(np.isfinite(arr), np.clip(arr, 0.0, 1.0), arr).astype(np.float32, copy=False)


def _numpy_to_images(arr: np.ndarray, *, owned: bool = False) -> Any:
    if arr.dtype == np.uint8:
        out = np.ascontiguousarray(arr, dtype=np.float32)
        out *= np.float32(1.0 / 255.0)
    elif owned and arr.dtype == np.float32 and arr.flags.c_contiguous and arr.flags.writeable:
        np.clip(arr, np.float32(0.0), np.float32(1.0), out=arr)
        out = arr
    else:
        out = np.ascontiguousarray(np.clip(arr, 0.0, 1.0), dtype=np.float32)
    return torch.from_numpy(out) if torch is not None else out


def _numpy_to_mask(arr: np.ndarray, *, owned: bool = False) -> Any:
    if arr.dtype == np.uint8:
        out = np.ascontiguousarray(arr, dtype=np.float32)
        if out.size > 0 and float(out.max()) > 1.0:
            out *= np.float32(1.0 / 255.0)
    elif owned and arr.dtype == np.float32 and arr.flags.c_contiguous and arr.flags.writeable:
        np.clip(arr, np.float32(0.0), np.float32(1.0), out=arr)
        out = arr
    else:
        out = np.ascontiguousarray(np.clip(arr, 0.0, 1.0), dtype=np.float32)
    return torch.from_numpy(out) if torch is not None else out


class NatuPySimulate:
    """Run dual-side NatuPy adult FEM-fitted secondary chest physics simulation for a target volume in mL."""

    CATEGORY = "NatuPy/Physics"
    DESCRIPTION = (
        "Simulates adult secondary chest surface displacement (19 points, both L & R sides) using NatuPy "
        "for any volume between 0.0 and 984.55 mL (0..100 mL scales linearly from the 100 mL FEM bucket)."
    )
    RETURN_TYPES = ("NATUPY_MOTION", "STRING", "STRING")
    RETURN_NAMES = ("motion", "metrics_json", "summary")
    FUNCTION = "simulate"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "volume_ml": ("FLOAT", {"default": 400.0, "min": MIN_VOLUME_ML, "max": MAX_VOLUME_ML, "step": 5.0}),
                "condition": (list(CONDITIONS), {"default": "bra"}),
                "activity": (list(ACTIVITIES), {"default": "jump_rope"}),
                "frames": ("INT", {"default": 124, "min": 8, "max": 600, "step": 1}),
                "fps": ("FLOAT", {"default": 24.0, "min": 8.0, "max": 120.0, "step": 0.5}),
                "confirm_adult_character": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "softness": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 2.0, "step": 0.05}),
                "damping": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 1.0, "step": 0.05}),
                "side": (["L", "R"], {"default": "L"}),
                "volume_mode": (["interpolate", "nearest", "strict"], {"default": "interpolate"}),
                "sim_fps": ("INT", {"default": 120, "min": 60, "max": 240, "step": 12}),
                "frequency_hz": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 5.0, "step": 0.1}),
                "amplitude_scale": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 2.0, "step": 0.05}),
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
        "raw numbers or equations. Optional rule_plus_llm reads bearer token solely from NATUPY_LLM_API_KEY env var."
    )
    RETURN_TYPES = ("STRING", "BOOLEAN", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("prompt", "applied", "gate_reason", "physics_clause", "metrics_json")
    FUNCTION = "process_prompt"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "volume_ml": ("FLOAT", {"default": 400.0, "min": MIN_VOLUME_ML, "max": MAX_VOLUME_ML, "step": 5.0}),
                "condition": (["auto", *CONDITIONS], {"default": "auto"}),
                "activity": (["auto", *ACTIVITIES], {"default": "auto"}),
                "confirm_adult_character": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "softness": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 2.0, "step": 0.05}),
                "damping": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 1.0, "step": 0.05}),
                "volume_mode": (["interpolate", "nearest", "strict"], {"default": "interpolate"}),
                "fallback_condition": (list(CONDITIONS), {"default": "bra"}),
                "fallback_activity": (list(ACTIVITIES), {"default": "walk"}),
                "preserve_garment_text": ("BOOLEAN", {"default": True}),
                "gate_mode": (["rule", "rule_plus_llm"], {"default": "rule"}),
                "llm_base_url": ("STRING", {"default": ""}),
                "llm_model": ("STRING", {"default": ""}),
                "allow_male_subjects": ("BOOLEAN", {"default": False}),
                "refresh_token": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Change this token to force ComfyUI cache re-evaluation without network side-effects during hashing.",
                    },
                ),
            },
        }

    @classmethod
    def IS_CHANGED(
        cls,
        prompt: str = "",
        volume_ml: float = 400.0,
        condition: str = "auto",
        activity: str = "auto",
        confirm_adult_character: bool = False,
        softness: float = 1.0,
        damping: float = 1.0,
        volume_mode: str = "interpolate",
        fallback_condition: str = "bra",
        fallback_activity: str = "walk",
        preserve_garment_text: bool = True,
        gate_mode: str = "rule",
        llm_base_url: str = "",
        llm_model: str = "",
        allow_male_subjects: bool = False,
        refresh_token: str = "",
    ) -> Any:
        # Pure deterministic cache key — zero network sockets opened during ComfyUI graph hashing.
        allow_remote = os.environ.get("NATUPY_ALLOW_REMOTE_LLM", "").strip() == "1" if gate_mode == "rule_plus_llm" else False
        return (
            prompt,
            float(volume_ml),
            condition,
            activity,
            bool(confirm_adult_character),
            float(softness),
            float(damping),
            volume_mode,
            fallback_condition,
            fallback_activity,
            bool(preserve_garment_text),
            gate_mode,
            llm_base_url,
            llm_model,
            bool(allow_male_subjects),
            str(refresh_token),
            allow_remote,
        )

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
        allow_male_subjects: bool = False,
        refresh_token: str = "",
    ) -> tuple[str, bool, str, str, str]:
        _ = refresh_token
        _check_comfy_interrupt()
        pbar = _OptionalProgressBar(2)
        pbar.update(1)
        _check_comfy_interrupt()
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
            allow_male_subjects=allow_male_subjects,
        )
        pbar.update(1)
        return (
            res["prompt"],
            bool(res["applied"]),
            res["gate_reason"],
            res["physics_clause"],
            res["metrics_json"],
        )


class NatuPyTrackAndAnalyze:
    """Shot-aware multi-person thorax tracker, camera compensator, yaw/pose analyzer, and occlusion estimator."""

    CATEGORY = "NatuPy/Physics"
    DESCRIPTION = (
        "Segments shots, tracks upper-sternum placement and camera-compensated 3D thorax drive, "
        "estimates continuous yaw, framing visibility, SNR-gated observed chest motion, and occlusion masks."
    )
    RETURN_TYPES = ("NATUPY_TRACK", "MASK", "IMAGE", "BOOLEAN", "STRING")
    RETURN_NAMES = ("track", "occlusion_mask_out", "track_debug", "has_eligible_subject", "track_json")
    FUNCTION = "analyze"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "images": ("IMAGE",),
                "fps": ("FLOAT", {"default": 24.0, "min": 8.0, "max": 120.0, "step": 0.5}),
            },
            "optional": {
                "pose_keypoints": ("POSE_KEYPOINT",),
                "pose_keypoints_json": ("STRING", {"default": "", "multiline": False}),
                "occlusion_mask": ("MASK",),
                "target_track": ("INT", {"default": -1, "min": -1, "max": 32, "step": 1}),
                "roi_mode": (["auto", "manual"], {"default": "auto"}),
                "view_angle": (["auto", "side_right", "side_left", "front"], {"default": "auto"}),
                "camera_stabilize": ("BOOLEAN", {"default": True}),
                "manual_chest_x": ("FLOAT", {"default": 0.56, "min": 0.05, "max": 0.95, "step": 0.01}),
                "manual_chest_y": ("FLOAT", {"default": 0.74, "min": 0.05, "max": 0.95, "step": 0.01}),
                "manual_px_per_mm": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 4.0, "step": 0.05}),
                "chest_tilt_deg": ("FLOAT", {"default": 0.0, "min": -35.0, "max": 35.0, "step": 1.0}),
                "render_debug": ("BOOLEAN", {"default": False}),
                "track_all_people": ("BOOLEAN", {"default": False}),
                "person_mask": ("MASK",),
                "bg_lock_mode": (list(_BG_LOCK_CHOICES), {"default": "auto"}),
            },
        }

    def analyze(
        self,
        images: Any,
        fps: float,
        pose_keypoints: Any = None,
        pose_keypoints_json: str = "",
        occlusion_mask: Any = None,
        target_track: int = -1,
        roi_mode: str = "auto",
        view_angle: str = "auto",
        camera_stabilize: bool = True,
        manual_chest_x: float = 0.56,
        manual_chest_y: float = 0.74,
        manual_px_per_mm: float = 0.0,
        chest_tilt_deg: float = 0.0,
        render_debug: bool = False,
        track_all_people: bool = False,
        person_mask: Any = None,
        bg_lock_mode: str = "auto",
    ) -> tuple[TrackAnalysisResult, Any, Any, bool, str]:
        _check_comfy_interrupt()
        pbar = _OptionalProgressBar(2)
        arr_u8 = _images_to_u8_numpy(images)
        occ = _mask_to_numpy(occlusion_mask)
        pmask = _mask_to_numpy(person_mask)
        pbar.update(1)
        _check_comfy_interrupt()
        res = analyze_video_track(
            arr_u8,
            fps=fps,
            pose_keypoints=pose_keypoints,
            pose_keypoints_json=pose_keypoints_json,
            occlusion_mask=occ,
            person_mask=pmask,
            bg_lock_mode=bg_lock_mode,
            target_track=target_track,
            roi_mode=roi_mode,
            view_angle=view_angle,
            camera_stabilize=camera_stabilize,
            manual_chest_x=manual_chest_x,
            manual_chest_y=manual_chest_y,
            manual_px_per_mm=manual_px_per_mm,
            chest_tilt_deg=chest_tilt_deg,
            render_debug=render_debug,
            analyze_all_people=track_all_people,
        )
        pbar.update(1)
        if res.debug_rgb is not None:
            dbg_out = _numpy_to_images(res.debug_rgb, owned=True)
        elif torch is not None and isinstance(images, torch.Tensor):
            dbg_out = images[:1] if images.ndim == 4 else images.unsqueeze(0)
        else:
            dbg_out = _numpy_to_images(arr_u8[:1])
        return (
            res,
            _numpy_to_mask(res.occlusion_mask, owned=True),
            dbg_out,
            bool(res.has_eligible_subject),
            res.to_json(),
        )


class NatuPySemanticAdvisor:
    """Optional external ultra-lightweight VLM/LLM advisor (d1-2B /v1/systemone or /v1/chat/completions) with monotonic veto."""

    CATEGORY = "NatuPy/Physics"
    DESCRIPTION = (
        "Optional zero-VRAM semantic advisor querying a local llama-server (e.g. LiquidAI/d1-2B on CPU via "
        "/v1/systemone) or OpenAI-compatible VLM. Loopback-only by default (server env NATUPY_ALLOW_REMOTE_ADVISOR=1 "
        "to allow remote URLs; optional bearer token via server env NATUPY_ADVISOR_API_KEY). Strictly monotonic veto."
    )
    RETURN_TYPES = ("NATUPY_ADVICE", "STRING")
    RETURN_NAMES = ("advice", "advice_json")
    FUNCTION = "advise"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "images": ("IMAGE",),
                "base_url": ("STRING", {"default": "http://127.0.0.1:8080"}),
                "model": ("STRING", {"default": "d1-2B"}),
                "backend": (["auto", "systemone", "chat_json"], {"default": "auto"}),
            },
            "optional": {
                "track": ("NATUPY_TRACK",),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "enabled": ("BOOLEAN", {"default": False}),
                "timeout_s": ("FLOAT", {"default": 8.0, "min": 0.5, "max": 60.0, "step": 0.5}),
                "on_unavailable": (["use_rules", "skip"], {"default": "use_rules"}),
                "refresh_token": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 2147483647,
                        "step": 1,
                        "tooltip": "Increment to force ComfyUI cache re-evaluation without network side-effects during hashing.",
                    },
                ),
                "safety_strict": ("BOOLEAN", {"default": False}),
            },
        }

    @classmethod
    def IS_CHANGED(
        cls,
        images: Any = None,
        base_url: str = "http://127.0.0.1:8080",
        model: str = "d1-2B",
        backend: str = "auto",
        track: Any = None,
        prompt: str = "",
        enabled: bool = False,
        timeout_s: float = 8.0,
        on_unavailable: str = "use_rules",
        refresh_token: int = 0,
        safety_strict: bool = False,
    ) -> Any:
        # Pure deterministic cache fingerprint — ZERO network sockets opened during graph hashing!
        if not enabled:
            return "disabled"
        allow_remote = os.environ.get("NATUPY_ALLOW_REMOTE_ADVISOR", "").strip() == "1"
        return (base_url, model, backend, on_unavailable, prompt, int(refresh_token), allow_remote, bool(safety_strict))

    def advise(
        self,
        images: Any,
        base_url: str,
        model: str,
        backend: str,
        track: TrackAnalysisResult | None = None,
        prompt: str = "",
        enabled: bool = False,
        timeout_s: float = 8.0,
        on_unavailable: str = "use_rules",
        refresh_token: int = 0,
        safety_strict: bool = False,
    ) -> tuple[AdvisorResult, str]:
        # Short-circuit BEFORE converting full video tensor to numpy!
        _check_comfy_interrupt()
        if not enabled:
            res = neutral_advice("DISABLED", safety_strict=bool(safety_strict))
            return (res, res.to_json())

        minor_hit = check_minor_guard(prompt or "")
        if minor_hit is not None:
            res = AdvisorResult(
                available=False,
                status="SKIPPED_UPSTREAM_MINOR_GUARD",
                allow=False,
                veto_reason=f"BLOCKED_MINOR_OR_AMBIGUOUS_AGE ({minor_hit})",
                strength_cap=0.0,
                cautious_occlusion=True,
                safety_strict=bool(safety_strict),
            )
            return (res, res.to_json())

        if track is not None and (not track.has_eligible_subject or not any(s.eligible for s in track.shots)):
            if safety_strict:
                res = AdvisorResult(
                    available=False,
                    status="SKIPPED_UPSTREAM_INELIGIBLE_TRACK",
                    allow=False,
                    veto_reason="ADVISOR_STRICT_UNINSPECTED_TRACK",
                    strength_cap=0.0,
                    cautious_occlusion=True,
                    safety_strict=True,
                )
            else:
                res = neutral_advice("SKIPPED_UPSTREAM_INELIGIBLE_TRACK", safety_strict=False)
            return (res, res.to_json())

        # Slice ONLY the selected frames across ALL eligible shots before CPU/numpy conversion!
        n_frames = _batch_frame_count(images)
        mismatched_shots = (
            [
                i
                for i, s in enumerate(track.shots)
                if s.eligible and (s.start < 0 or s.end <= s.start or n_frames < s.end)
            ]
            if track is not None
            else ([0] if n_frames <= 0 else [])
        )
        if mismatched_shots and safety_strict:
            res = AdvisorResult(
                available=False,
                status="ADVISOR_FRAME_RANGE_MISMATCH",
                allow=False,
                veto_reason=f"ADVISOR_FRAME_RANGE_MISMATCH (shots={mismatched_shots})",
                strength_cap=0.0,
                cautious_occlusion=True,
                safety_strict=True,
            )
            return (res, res.to_json())

        pbar = _OptionalProgressBar(2)
        pbar.update(1)
        _check_comfy_interrupt()
        by_shot_spec, over_budget = select_advisor_frame_indices_by_shot(n_frames, track)
        if over_budget and safety_strict:
            res = AdvisorResult(
                available=False,
                status="UNAVAILABLE_SKIP:max_shots_budget_exceeded",
                allow=False,
                veto_reason=f"ADVISOR_UNAVAILABLE_FAIL_CLOSED (over_budget_shots={over_budget})",
                strength_cap=0.0,
                cautious_occlusion=True,
                safety_strict=True,
            )
            return (res, res.to_json())
        if not by_shot_spec and mismatched_shots:
            if on_unavailable == "skip":
                res = AdvisorResult(
                    available=False,
                    status="ADVISOR_FRAME_RANGE_MISMATCH",
                    allow=False,
                    veto_reason=f"ADVISOR_FRAME_RANGE_MISMATCH (shots={mismatched_shots})",
                    strength_cap=0.0,
                    cautious_occlusion=True,
                    safety_strict=False,
                )
            else:
                res = neutral_advice("ADVISOR_FRAME_RANGE_MISMATCH", safety_strict=False)
            return (res, res.to_json())
        needed: set[int] = set()
        for c_ids, m_id in by_shot_spec.values():
            needed.update(c_ids)
            needed.add(m_id)
        sampled_frames = {idx: _slice_single_frame_to_numpy(images, idx) for idx in needed}

        res = query_semantic_advisor(
            sampled_frames,
            base_url=base_url,
            model=model,
            backend=backend,
            track=track,
            prompt=prompt,
            enabled=True,
            timeout_s=timeout_s,
            on_unavailable=on_unavailable,
            safety_strict=bool(safety_strict),
            sampled_frame_spec=by_shot_spec,
        )
        pbar.update(1)
        return (res, res.to_json())


class NatuPyPhysicsWarpV2V:
    """Prompt-preserving localized unified 3D-projected diffeomorphic SVF physics warp with pixel-level Jacobian guard, 2-tier clean plate, and dual masks."""

    CATEGORY = "NatuPy/Physics"
    DESCRIPTION = (
        "Reproduces target mL NatuPy secondary motion in pixel space using dual-side L+R simulation, "
        "a unified 3D-projected diffeomorphic SVF Layer 4 engine across all camera yaws, "
        "true pixel-level det J >= 0.2 guard, residual demodulation, 2-tier clean-plate & occlusion compositing, "
        "and dual composite/latent masks. "
        "Requires both confirm_adult_character=True and confirm_generated_or_cg=True."
    )
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "BOOLEAN", "STRING", "STRING", "MASK", "BOOLEAN")
    RETURN_NAMES = (
        "images",
        "bust_mask",
        "debug_preview",
        "applied",
        "gate_reason",
        "telemetry_json",
        "latent_mask",
        "needs_stage2",
    )
    FUNCTION = "warp"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "images": ("IMAGE",),
                "volume_ml": ("FLOAT", {"default": 400.0, "min": MIN_VOLUME_ML, "max": MAX_VOLUME_ML, "step": 5.0}),
                "condition": (list(CONDITIONS), {"default": "bra"}),
                "fps": ("FLOAT", {"default": 24.0, "min": 8.0, "max": 120.0, "step": 0.5}),
                "confirm_adult_character": ("BOOLEAN", {"default": False}),
                "confirm_generated_or_cg": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "enable_gate": ("BOOLEAN", {"default": True}),
                "track": ("NATUPY_TRACK", {"lazy": True}),
                "advice": ("NATUPY_ADVICE", {"lazy": True}),
                "prompt": ("STRING", {"default": "", "multiline": False}),
                "motion_override": ("NATUPY_MOTION", {"lazy": True}),
                "pose_keypoints": ("POSE_KEYPOINT",),
                "pose_keypoints_json": ("STRING", {"default": "", "multiline": False}),
                "occlusion_mask": ("MASK", {"lazy": True}),
                "target_track": ("INT", {"default": -1, "min": -1, "max": 32, "step": 1}),
                "roi_mode": (["auto", "manual"], {"default": "auto"}),
                "view_angle": (["auto", "side_right", "side_left", "front"], {"default": "auto"}),
                "warp_mode": (list(WARP_MODES), {"default": "residual"}),
                "video_vae_stride": (list(VAE_STRIDES), {"default": "pixel_1x"}),
                "softness": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 2.0, "step": 0.05}),
                "damping": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 1.0, "step": 0.05}),
                "volume_mode": (["interpolate", "nearest", "strict"], {"default": "interpolate"}),
                "warp_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.5, "step": 0.05}),
                "still_activity": (list(ACTIVITIES), {"default": "jump_rope"}),
                "still_frames": ("INT", {"default": 72, "min": 8, "max": 300, "step": 1}),
                "thorax_scale": ("FLOAT", {"default": 0.72, "min": 0.1, "max": 1.2, "step": 0.02}),
                "manual_chest_x": ("FLOAT", {"default": 0.56, "min": 0.05, "max": 0.95, "step": 0.01}),
                "manual_chest_y": ("FLOAT", {"default": 0.74, "min": 0.05, "max": 0.95, "step": 0.01}),
                "manual_px_per_mm": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 4.0, "step": 0.05}),
                "chest_tilt_deg": ("FLOAT", {"default": 0.0, "min": -35.0, "max": 35.0, "step": 1.0}),
                "render_debug": ("BOOLEAN", {"default": False}),
                "multi_person_mode": (list(MULTI_PERSON_MODES), {"default": "skip_if_multiple"}),
                "per_track_volumes_json": ("STRING", {"default": "", "multiline": False}),
                "person_mask": ("MASK", {"lazy": True}),
                "bg_lock_mode": (list(_BG_LOCK_CHOICES), {"default": "auto"}),
            },
        }

    def check_lazy_status(
        self,
        images: Any,
        volume_ml: float,
        condition: str,
        fps: float,
        confirm_adult_character: bool,
        confirm_generated_or_cg: bool = False,
        enable_gate: bool = True,
        track: Any = _UNCONNECTED,
        advice: Any = _UNCONNECTED,
        prompt: str = "",
        motion_override: Any = _UNCONNECTED,
        pose_keypoints: Any = None,
        pose_keypoints_json: str = "",
        occlusion_mask: Any = _UNCONNECTED,
        target_track: int = -1,
        roi_mode: str = "auto",
        view_angle: str = "auto",
        warp_mode: str = "residual",
        video_vae_stride: str = "pixel_1x",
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
        chest_tilt_deg: float = 0.0,
        render_debug: bool = False,
        multi_person_mode: str = "skip_if_multiple",
        per_track_volumes_json: str = "",
        person_mask: Any = _UNCONNECTED,
        bg_lock_mode: str = "auto",
    ) -> list[str]:
        # Skip ALL upstream heavy nodes when gated off, unconfirmed, minor-blocked, or 0 mL passthrough!
        if (
            not enable_gate
            or confirm_adult_character is not True
            or confirm_generated_or_cg is not True
            or check_minor_guard(prompt or "") is not None
        ):
            return []
        if (
            abs(float(volume_ml)) <= 1e-6
            and volume_mode != "strict"
            and motion_override is _UNCONNECTED
            and not (per_track_volumes_json or "").strip()
        ):
            return []
        # If advice already arrived and globally vetoed, skip remaining heavy upstream inputs!
        if advice is not _UNCONNECTED and advice is not None and not getattr(advice, "allow", True):
            return []
        needed: list[str] = []
        if advice is None:
            needed.append("advice")
        if track is None:
            needed.append("track")
        if motion_override is None:
            needed.append("motion_override")
        if occlusion_mask is None:
            needed.append("occlusion_mask")
        if person_mask is None and bg_lock_mode != "off":
            needed.append("person_mask")
        return needed

    def warp(
        self,
        images: Any,
        volume_ml: float,
        condition: str,
        fps: float,
        confirm_adult_character: bool,
        confirm_generated_or_cg: bool = False,
        enable_gate: bool = True,
        track: TrackAnalysisResult | Any = None,
        advice: AdvisorResult | Any = None,
        prompt: str = "",
        motion_override: MotionSimulationResult | Any = None,
        pose_keypoints: Any = None,
        pose_keypoints_json: str = "",
        occlusion_mask: Any = None,
        target_track: int = -1,
        roi_mode: str = "auto",
        view_angle: str = "auto",
        warp_mode: str = "residual",
        video_vae_stride: str = "pixel_1x",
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
        chest_tilt_deg: float = 0.0,
        render_debug: bool = False,
        multi_person_mode: str = "skip_if_multiple",
        per_track_volumes_json: str = "",
        person_mask: Any = None,
        bg_lock_mode: str = "auto",
    ) -> tuple[Any, Any, Any, bool, str, str, Any, bool]:
        _check_comfy_interrupt()
        if track is _UNCONNECTED:
            track = None
        if advice is _UNCONNECTED:
            advice = None
        if motion_override is _UNCONNECTED:
            motion_override = None
        if occlusion_mask is _UNCONNECTED:
            occlusion_mask = None
        if person_mask is _UNCONNECTED:
            person_mask = None

        # Fast passthrough BEFORE touching video tensor on disabled/unconfirmed/minor-blocked/0-mL paths!
        minor_hit = check_minor_guard(prompt or "")
        base_cond = motion_override.condition if motion_override is not None else condition
        adv_allow, adv_veto, eff_cond, _, _ = apply_monotonic_advice(base_cond, float(warp_strength), advice)
        zero_vol_skip = (
            abs(float(volume_ml)) <= 1e-6
            and volume_mode != "strict"
            and motion_override is None
            and not (per_track_volumes_json or "").strip()
        )
        if (
            minor_hit is not None
            or not enable_gate
            or confirm_adult_character is not True
            or confirm_generated_or_cg is not True
            or not adv_allow
            or zero_vol_skip
        ):
            shape = getattr(images, "shape", None)
            if shape is not None and len(shape) == 4:
                b_s, h_s, w_s = int(shape[0]), int(shape[1]), int(shape[2])
            else:
                tmp = _images_to_numpy(images)
                b_s, h_s, w_s = tmp.shape[:3]
            if minor_hit is not None:
                reason = f"BLOCKED_MINOR_OR_AMBIGUOUS_AGE ({minor_hit})"
            elif not enable_gate:
                reason = "SKIPPED_DISABLED_BY_UPSTREAM_GATE"
            elif confirm_adult_character is not True:
                reason = "SKIPPED_ADULT_NOT_CONFIRMED"
            elif confirm_generated_or_cg is not True:
                reason = "SKIPPED_GENERATED_OR_CG_NOT_CONFIRMED"
            elif not adv_allow:
                reason = f"SKIPPED_BY_ADVISOR: {adv_veto}"
            else:
                reason = "SKIPPED_ZERO_VOLUME"
            # Single zero mask allocation shared by bust_mask and latent_mask on fast passthrough
            z_mask = (
                torch.zeros((b_s, h_s, w_s), dtype=torch.float32)
                if torch is not None
                else np.zeros((b_s, h_s, w_s), dtype=np.float32)
            )
            tel_json = json.dumps({"applied": False, "needs_stage2": False, "reason": reason}, ensure_ascii=False)
            return (
                images,  # Original input tensor returned untouched!
                z_mask,
                images[:1] if b_s > 1 else images,
                False,
                reason,
                tel_json,
                z_mask,
                False,
            )

        pbar = _OptionalProgressBar(2)
        arr = _images_to_numpy(images)
        occ = _mask_to_numpy(occlusion_mask)
        pmask = _mask_to_numpy(person_mask)
        b = arr.shape[0]
        pbar.update(1)
        _check_comfy_interrupt()

        if b == 1:
            sim = (
                motion_override
                if motion_override is not None
                else simulate_from_activity(
                    volume_ml=volume_ml,
                    condition=eff_cond,
                    activity=still_activity,
                    frames=still_frames,
                    fps=fps,
                    confirm_adult_character=True,
                    softness=softness,
                    damping=damping,
                    volume_mode=volume_mode,
                    sim_fps=max(120, int(round(fps * 4))),
                )
            )
            res = warp_still_image_canvas(
                ref_image_rgb_f32=arr,
                sim=sim,
                confirm_adult_character=confirm_adult_character,
                confirm_generated_or_cg=confirm_generated_or_cg,
                enable_gate=enable_gate,
                prompt=prompt,
                track=track,
                advice=advice,
                occlusion_mask=occ,
                person_mask=pmask,
                bg_lock_mode=bg_lock_mode,
                target_track=target_track,
                warp_strength=warp_strength,
                thorax_scale=thorax_scale,
                video_vae_stride=video_vae_stride,
                roi_mode=roi_mode,
                view_angle=view_angle,
                pose_keypoints=pose_keypoints,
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
                confirm_generated_or_cg=confirm_generated_or_cg,
                enable_gate=enable_gate,
                prompt=prompt,
                track=track,
                advice=advice,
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
                occlusion_mask=occ,
                person_mask=pmask,
                bg_lock_mode=bg_lock_mode,
                target_track=target_track,
                manual_chest_x=manual_chest_x,
                manual_chest_y=manual_chest_y,
                manual_px_per_mm=manual_px_per_mm,
                chest_tilt_deg=chest_tilt_deg,
                motion_override=motion_override,
                render_debug=render_debug,
                multi_person_mode=multi_person_mode,
                per_track_volumes_json=per_track_volumes_json,
            )

        pbar.update(1)
        if not res.applied:
            return (
                images,  # Original input tensor returned untouched on static deadband / skipped shots!
                _numpy_to_mask(res.bust_mask, owned=True),
                images[:1] if b > 1 else images,
                False,
                res.reason,
                res.to_telemetry_json(),
                _numpy_to_mask(res.latent_mask, owned=True),
                False,
            )

        return (
            _numpy_to_images(res.images_rgb, owned=True),
            _numpy_to_mask(res.bust_mask, owned=True),
            _numpy_to_images(res.debug_rgb, owned=True),
            True,
            res.reason,
            res.to_telemetry_json(),
            _numpy_to_mask(res.latent_mask, owned=True),
            bool(res.needs_stage2),
        )


class NatuPyCompositeStage2:
    """Lazy 1x Stage-2 compositor with boundary-ring color matching (handles disconnected lazy input safely)."""

    CATEGORY = "NatuPy/Physics"
    DESCRIPTION = (
        "Lazily pulls Stage-2 V2V repaired frames ONLY when needs_stage2=True AND stage2_images is connected, "
        "applies ROI-local low-frequency boundary-ring color matching, and composites at 1x native resolution "
        "through composite_mask (preserving background, occluders, and tail frames untouched)."
    )
    RETURN_TYPES = ("IMAGE", "BOOLEAN")
    RETURN_NAMES = ("images", "used_stage2")
    FUNCTION = "composite"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "base_images": ("IMAGE",),
                "composite_mask": ("MASK",),
                "needs_stage2": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "stage2_images": ("IMAGE", {"lazy": True}),
                "color_match": ("BOOLEAN", {"default": True}),
            },
        }

    def check_lazy_status(
        self,
        base_images: Any,
        composite_mask: Any,
        needs_stage2: bool,
        stage2_images: Any = _UNCONNECTED,
        color_match: bool = True,
    ) -> list[str]:
        # Disconnected optional lazy input arrives as _UNCONNECTED -> NEVER request it (avoids ComfyUI NodeInputError)!
        if not needs_stage2 or stage2_images is _UNCONNECTED:
            return []
        if stage2_images is None:
            return ["stage2_images"]
        return []

    def composite(
        self,
        base_images: Any,
        composite_mask: Any,
        needs_stage2: bool,
        stage2_images: Any = _UNCONNECTED,
        color_match: bool = True,
    ) -> tuple[Any, bool]:
        if not needs_stage2 or stage2_images is _UNCONNECTED or stage2_images is None:
            return (base_images, False)
        _check_comfy_interrupt()
        pbar = _OptionalProgressBar(2)
        pbar.update(1)
        _check_comfy_interrupt()
        base = _images_to_numpy(base_images)
        s2 = _images_to_numpy(stage2_images)
        mask = _mask_to_numpy(composite_mask)
        if mask is None:
            return (base_images, False)
        out = composite_stage2_frames(base, s2, mask, color_match=bool(color_match))
        pbar.update(1)
        return (_numpy_to_images(out, owned=True), True)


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
    "NatuPyTrackAndAnalyze": NatuPyTrackAndAnalyze,
    "NatuPySemanticAdvisor": NatuPySemanticAdvisor,
    "NatuPyPhysicsWarpV2V": NatuPyPhysicsWarpV2V,
    "NatuPyCompositeStage2": NatuPyCompositeStage2,
    "NatuPyMotionPreview": NatuPyMotionPreview,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NatuPySimulate": "NatuPy: Physics Simulator (mL)",
    "NatuPyPromptGateAndInject": "NatuPy: Auto-Gated Prompt Physics (Text)",
    "NatuPyTrackAndAnalyze": "NatuPy: Track & Analyze (Shots / Yaw / Occlusion)",
    "NatuPySemanticAdvisor": "NatuPy: Semantic Advisor (Optional d1-2B / VLM)",
    "NatuPyPhysicsWarpV2V": "NatuPy: Physics Warp V2V (Self-Refine / Canvas)",
    "NatuPyCompositeStage2": "NatuPy: Composite Stage-2 (Lazy 1x Color Match)",
    "NatuPyMotionPreview": "NatuPy: Motion Waveform Preview",
}
