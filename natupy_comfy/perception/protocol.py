"""Layer 1 perception data contracts and backend protocol (zero ONNX/OpenCV detector coupling)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Protocol, runtime_checkable

import numpy as np

_F32_MAX = float(np.finfo(np.float32).max)


def _safe_cast_to_f32(arr: np.ndarray, *, copy: bool = False) -> np.ndarray:
    """Cast to float32 without emitting overflow RuntimeWarning while preserving ±inf for huge finite values."""
    if arr.dtype == np.float32:
        return arr.copy() if copy else arr
    if arr.size == 0 or not np.issubdtype(arr.dtype, np.floating) or arr.dtype.itemsize <= 4:
        return arr.astype(np.float32, copy=copy)
    a_min = float(arr.min())
    a_max = float(arr.max())
    if math.isfinite(a_min) and math.isfinite(a_max) and (a_min >= -_F32_MAX) and (a_max <= _F32_MAX):
        return arr.astype(np.float32, copy=copy)
    over_pos = np.isfinite(arr) & (arr > _F32_MAX)
    over_neg = np.isfinite(arr) & (arr < -_F32_MAX)
    if bool(over_pos.any()) or bool(over_neg.any()):
        safe = np.where(over_pos, np.inf, np.where(over_neg, -np.inf, arr))
        return safe.astype(np.float32, copy=False)
    return arr.astype(np.float32, copy=copy)


# COCO-17 keypoint layout indices:
# 0:nose, 1:l_eye, 2:r_eye, 3:l_ear, 4:r_ear,
# 5:l_sh, 6:r_sh, 7:l_elb, 8:r_elb, 9:l_wri, 10:r_wri,
# 11:l_hip, 12:r_hip, 13:l_knee, 14:r_knee, 15:l_ank, 16:r_ank
COCO17_NAMES: tuple[str, ...] = (
    "nose",
    "l_eye",
    "r_eye",
    "l_ear",
    "r_ear",
    "l_sh",
    "r_sh",
    "l_elb",
    "r_elb",
    "l_wri",
    "r_wri",
    "l_hip",
    "r_hip",
    "l_knee",
    "r_knee",
    "l_ank",
    "r_ank",
)


@dataclass
class AlphaROI:
    """Native small float32 [0, 1] person alpha matte inside image rect [y0:y1, x0:x1]."""

    x0: int
    y0: int
    x1: int
    y1: int
    mask_f32: np.ndarray  # (h_small, w_small) float32 in [0, 1]
    is_external: bool = False

    def __post_init__(self) -> None:
        m = _safe_cast_to_f32(np.asarray(self.mask_f32))
        if m.ndim != 2:
            raise ValueError(f"AlphaROI.mask_f32 must be 2D, got shape {m.shape}.")
        if m.size == 0:
            self.mask_f32 = m
            return
        # Zero-alloc finite fast path while preserving non-finite values (+inf, -inf, NaN) fail-closed.
        m_min = float(m.min())
        m_max = float(m.max())
        if math.isfinite(m_min) and math.isfinite(m_max):
            if 0.0 <= m_min and m_max <= 1.0:
                self.mask_f32 = m
            else:
                self.mask_f32 = np.clip(m, np.float32(0.0), np.float32(1.0))
        else:
            self.mask_f32 = np.where(np.isfinite(m), np.clip(m, np.float32(0.0), np.float32(1.0)), m).astype(
                np.float32, copy=False
            )

    def shifted(self, dx: int, dy: int) -> "AlphaROI":
        return AlphaROI(
            x0=int(self.x0) + int(dx),
            y0=int(self.y0) + int(dy),
            x1=int(self.x1) + int(dx),
            y1=int(self.y1) + int(dy),
            mask_f32=self.mask_f32,
            is_external=self.is_external,
        )


@dataclass
class PersonPerception:
    """Single-person detection + COCO-17 pose + optional native person alpha matte."""

    bbox_xyxy: tuple[float, float, float, float]
    det_score: float
    kpts_xy: np.ndarray  # (17, 2) float32 in image pixel coords
    kpts_conf: np.ndarray  # (17,) float32 in [0, 1]
    person_matte: AlphaROI | None = None
    source: str = "onnx_yolox_rtmpose"
    # Optional metadata for manual/external compatibility
    manual_anchor_xy: tuple[float, float] | None = None
    manual_px_per_mm: float = 0.0
    manual_yaw_rad: float = 0.0
    has_torso_anchor: bool = True

    def __post_init__(self) -> None:
        xy = np.asarray(self.kpts_xy, dtype=np.float32)
        cf = np.asarray(self.kpts_conf, dtype=np.float32)
        if xy.shape != (17, 2):
            raise ValueError(f"kpts_xy must have shape (17, 2), got {xy.shape}.")
        if cf.shape != (17,):
            raise ValueError(f"kpts_conf must have shape (17,), got {cf.shape}.")
        self.kpts_xy = xy
        self.kpts_conf = np.clip(cf, 0.0, 1.0)


@dataclass
class FramePerception:
    """All perceived people for one frame inside a shot (local frame_idx in [0, len(shot)))."""

    frame_idx: int
    people: list[PersonPerception] = field(default_factory=list)
    bg_alpha_override: AlphaROI | None = None


@runtime_checkable
class PerceptionBackend(Protocol):
    """Unified Layer 1 interface returning per-frame perceptions for a shot."""

    def perceive_shot(
        self,
        frames_u8_rgb: np.ndarray,
        *,
        run_segmentation: bool = True,
        external_person_mask: np.ndarray | None = None,
    ) -> list[FramePerception]:
        ...

    def close(self) -> None:
        ...


def person_matte_from_full_mask(
    mask_hw: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
    *,
    pad_ratio: float = 0.45,
    max_side: int = 192,
    is_external: bool = False,
    preserve_native_res: bool = False,
) -> AlphaROI | None:
    """Extract an AlphaROI covering a person's padded bbox from a full-frame float32 [0, 1] mask.

    When `is_external` or `preserve_native_res` is True, the ROI crop stays at native resolution so
    1-pixel zero holes inside the foreground are never blurred away by downsampling.
    """
    import cv2

    full_arr = np.asarray(mask_hw)
    full_f32 = _safe_cast_to_f32(full_arr, copy=False)
    has_non_finite = False
    already_in_unit = False
    if full_f32.size > 0 and np.issubdtype(full_arr.dtype, np.floating):
        f_min = float(full_f32.min())
        f_max = float(full_f32.max())
        if math.isfinite(f_min) and math.isfinite(f_max):
            already_in_unit = 0.0 <= f_min and f_max <= 1.0
        else:
            has_non_finite = True
    h, w = full_f32.shape[:2]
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
    raw_crop = full_f32[y0:y1, x0:x1]
    ch, cw = raw_crop.shape[:2]
    needs_resize = not (is_external or preserve_native_res) and max(ch, cw) > max_side
    if has_non_finite:
        if needs_resize:
            scale = max_side / float(max(ch, cw))
            nw = max(8, int(round(cw * scale)))
            nh = max(8, int(round(ch * scale)))
            finite_crop = np.isfinite(raw_crop)
            safe_crop = np.where(finite_crop, np.clip(raw_crop, np.float32(0.0), np.float32(1.0)), np.float32(0.0))
            crop = cv2.resize(safe_crop, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32, copy=False)
            if not bool(finite_crop.all()):
                bad_rs = cv2.resize((~finite_crop).astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
                crop[bad_rs] = np.nan
            if bool(np.all(np.isfinite(crop))):
                crop[0, 0] = np.nan
        else:
            crop = np.where(np.isfinite(raw_crop), np.clip(raw_crop, np.float32(0.0), np.float32(1.0)), raw_crop).astype(
                np.float32, copy=True
            )
            if bool(np.all(np.isfinite(crop))):
                crop[0, 0] = np.nan
        return AlphaROI(x0=x0, y0=y0, x1=x1, y1=y1, mask_f32=crop, is_external=bool(is_external))

    crop = raw_crop.copy() if (already_in_unit and not needs_resize) else (
        raw_crop if already_in_unit else np.clip(raw_crop, np.float32(0.0), np.float32(1.0)).astype(np.float32, copy=False)
    )
    if needs_resize:
        scale = max_side / float(max(ch, cw))
        nw = max(8, int(round(cw * scale)))
        nh = max(8, int(round(ch * scale)))
        crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32)
    return AlphaROI(x0=x0, y0=y0, x1=x1, y1=y1, mask_f32=crop, is_external=bool(is_external))


def normalize_external_person_mask(
    mask: np.ndarray | None,
    b: int,
    h: int,
    w: int,
) -> np.ndarray | None:
    """Normalize external person_mask ([B,H,W] or [H,W] float/uint16/uint8/bool) to (B, H, W) float32 [0, 1].

    Resizes and normalizes before batch expansion and returns a read-only broadcast view for singleton masks.
    Preserves non-finite values (+inf, -inf, NaN) without clipping ±inf or letting cv2.resize
    erase them so downstream matte health checks always fail closed.
    """
    import cv2

    if mask is None:
        return None
    raw = np.asarray(mask)
    if raw.size == 0:
        raise ValueError("person_mask must not be empty.")

    arr = raw
    if arr.ndim == 2:
        arr = arr[None, ...]
    elif arr.ndim == 4 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 3:
        raise ValueError(f"Expected person_mask shape (B, H, W) or (H, W), got {arr.shape}.")

    in_b = int(arr.shape[0])
    is_singleton = in_b == 1 and b > 1
    if not is_singleton and in_b != b:
        raise ValueError(
            f"person_mask batch length ({in_b}) does not match video frame count ({b}); "
            "expected singleton (1 frame or 2D) or exact match B."
        )

    if arr.dtype == np.bool_:
        m = arr.astype(np.float32)
    elif arr.dtype == np.uint8:
        m = arr.astype(np.float32) if int(arr.max()) <= 1 else arr.astype(np.float32) * np.float32(1.0 / 255.0)
    elif arr.dtype == np.uint16:
        m = arr.astype(np.float32) if int(arr.max()) <= 1 else arr.astype(np.float32) * np.float32(1.0 / 65535.0)
    else:
        m = _safe_cast_to_f32(arr, copy=False)

    mh, mw = int(m.shape[1]), int(m.shape[2])
    if mh != h or mw != w:
        interp = cv2.INTER_AREA if (h < mh or w < mw) else cv2.INTER_LINEAR
        out = np.empty((in_b, h, w), dtype=np.float32)
        for t in range(in_b):
            mt = m[t]
            mt_min = float(mt.min())
            mt_max = float(mt.max())
            if math.isfinite(mt_min) and math.isfinite(mt_max):
                clipped_mt = mt if (0.0 <= mt_min and mt_max <= 1.0) else np.clip(mt, np.float32(0.0), np.float32(1.0))
                out[t] = np.clip(cv2.resize(clipped_mt, (w, h), interpolation=interp), np.float32(0.0), np.float32(1.0))
            else:
                finite_t = np.isfinite(mt)
                safe_mt = np.where(finite_t, np.clip(mt, np.float32(0.0), np.float32(1.0)), np.float32(0.0))
                resized = cv2.resize(safe_mt, (w, h), interpolation=interp).astype(np.float32, copy=False)
                bad_rs = cv2.resize((~finite_t).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                resized[bad_rs] = np.nan
                if bool(np.all(np.isfinite(resized))):
                    resized[0, 0] = np.nan
                out[t] = resized
        m = out
    else:
        m_min = float(m.min())
        m_max = float(m.max())
        if math.isfinite(m_min) and math.isfinite(m_max):
            if not (0.0 <= m_min and m_max <= 1.0):
                m = np.clip(m, np.float32(0.0), np.float32(1.0))
        else:
            m = np.where(np.isfinite(m), np.clip(m, np.float32(0.0), np.float32(1.0)), m).astype(
                np.float32, copy=False
            )

    if is_singleton:
        return np.broadcast_to(m, (b, h, w))
    return m
