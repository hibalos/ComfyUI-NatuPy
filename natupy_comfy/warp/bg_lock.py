"""Deterministic smooth distance-transform background lock driven purely by AlphaROI mattes."""

from __future__ import annotations

import math

import cv2
import numpy as np

from ..perception.protocol import AlphaROI
from .tps import _get_ellipse_kernel


def _compute_bg_lock_keep_roi(
    fg_small: np.ndarray,
    gc_x0: int,
    gc_y0: int,
    gc_x1: int,
    gc_y1: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    yaw_rad: float,
    *,
    dx_roi: np.ndarray | None = None,
    dy_roi: np.ndarray | None = None,
    is_external: bool = False,
    native_mask_roi: np.ndarray | None = None,
    px_per_mm: float | None = None,
) -> np.ndarray:
    """Build smooth distance-transform foreground weight over TPS ROI [y0:y1, x0:x1] (0.0 strictly outside matte)."""
    rh, rw = y1 - y0, x1 - x0
    if rh <= 0 or rw <= 0:
        return np.zeros((max(0, rh), max(0, rw)), dtype=np.float32)

    if native_mask_roi is not None:
        if native_mask_roi.shape != (rh, rw) or not bool(np.all(np.isfinite(native_mask_roi))):
            return np.zeros((rh, rw), dtype=np.float32)
        fg_roi = np.clip(native_mask_roi.astype(np.float32, copy=False), np.float32(0.0), np.float32(1.0))
        px_step = 1.0
        exact_external = True
    else:
        if fg_small.size == 0 or not bool(np.all(np.isfinite(fg_small))):
            return np.zeros((rh, rw), dtype=np.float32)
        fg_roi = np.zeros((rh, rw), dtype=np.float32)
        ix0, iy0 = max(x0, gc_x0), max(y0, gc_y0)
        ix1, iy1 = min(x1, gc_x1), min(y1, gc_y1)
        sh_g, sw_g = fg_small.shape[:2]
        gc_w = float(max(gc_x1 - gc_x0, 1))
        gc_h = float(max(gc_y1 - gc_y0, 1))
        exact_external = bool(is_external)
        if ix1 > ix0 and iy1 > iy0:
            if is_external and sh_g == (gc_y1 - gc_y0) and sw_g == (gc_x1 - gc_x0):
                fg_roi[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = np.clip(
                    fg_small[iy0 - gc_y0 : iy1 - gc_y0, ix0 - gc_x0 : ix1 - gc_x0],
                    np.float32(0.0),
                    np.float32(1.0),
                )
            else:
                xs_g = ((np.arange(ix0, ix1, dtype=np.float32) - float(gc_x0) + 0.5) * (sw_g / gc_w)) - 0.5
                ys_g = ((np.arange(iy0, iy1, dtype=np.float32) - float(gc_y0) + 0.5) * (sh_g / gc_h)) - 0.5
                mx_g, my_g = np.meshgrid(xs_g, ys_g)
                fg_roi[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = cv2.remap(
                    fg_small, mx_g, my_g, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
                )
        px_step = max(
            float(gc_x1 - gc_x0) / max(float(sw_g), 1.0),
            float(gc_y1 - gc_y0) / max(float(sh_g), 1.0),
        )

    if exact_external:
        bg_bin_u8 = (fg_roi < 0.80).astype(np.uint8)
        yaw_deg = abs(math.degrees(math.atan2(math.sin(yaw_rad), math.cos(yaw_rad))))
        if yaw_deg >= 60.0:
            k_sz = max(5, min(9, 2 * int(math.ceil(px_step * 0.7)) + 1))
        else:
            k_sz = max(7, min(11, 2 * int(math.ceil(px_step)) + 1))
        bg_dil_u8 = cv2.dilate(bg_bin_u8, _get_ellipse_kernel(k_sz))
        dist = cv2.distanceTransform((bg_dil_u8 == 0).astype(np.uint8), cv2.DIST_L2, 5)
    else:
        fg_bin_u8 = (fg_roi >= 0.50).astype(np.uint8)
        fg_eroded = cv2.erode(fg_bin_u8, _get_ellipse_kernel(3))
        dist = cv2.distanceTransform(fg_eroded, cv2.DIST_L2, 5)

    if px_per_mm is not None and math.isfinite(float(px_per_mm)) and float(px_per_mm) > 0.0:
        ramp_px = float(np.clip(18.0 * float(px_per_mm), 5.0, 18.0))
    else:
        ramp_px = 14.0
    t = np.clip(dist * np.float32(1.0 / max(ramp_px, 1e-6)), np.float32(0.0), np.float32(1.0))
    keep = t * t * (np.float32(3.0) - np.float32(2.0) * t)
    if exact_external:
        keep[fg_roi <= np.float32(0.0)] = np.float32(0.0)
    else:
        keep[fg_eroded == 0] = np.float32(0.0)
    return keep


def compute_bg_lock_from_alpha_roi(
    matte: AlphaROI,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    yaw_rad: float,
    *,
    dx_roi: np.ndarray | None = None,
    dy_roi: np.ndarray | None = None,
    native_mask_roi: np.ndarray | None = None,
    px_per_mm: float | None = None,
) -> np.ndarray:
    """Compute smooth distance-transform bg_lock weight directly from a Layer-1 AlphaROI."""
    return _compute_bg_lock_keep_roi(
        matte.mask_f32,
        matte.x0,
        matte.y0,
        matte.x1,
        matte.y1,
        x0,
        y0,
        x1,
        y1,
        yaw_rad,
        dx_roi=dx_roi,
        dy_roi=dy_roi,
        is_external=bool(getattr(matte, "is_external", False)),
        native_mask_roi=native_mask_roi,
        px_per_mm=px_per_mm,
    )


def alpha_roi_to_full_mask(matte: AlphaROI, height: int, width: int) -> np.ndarray:
    """Expand a native small AlphaROI to a full-frame (H, W) float32 [0, 1] alpha mask."""
    out = np.zeros((height, width), dtype=np.float32)
    if matte.mask_f32.size == 0 or not bool(np.all(np.isfinite(matte.mask_f32))):
        return out
    x0 = max(0, min(width, int(matte.x0)))
    y0 = max(0, min(height, int(matte.y0)))
    x1 = max(x0, min(width, int(matte.x1)))
    y1 = max(y0, min(height, int(matte.y1)))
    if x1 <= x0 or y1 <= y0:
        return out
    if bool(getattr(matte, "is_external", False)) and matte.mask_f32.shape == (y1 - y0, x1 - x0):
        out[y0:y1, x0:x1] = matte.mask_f32
    else:
        out[y0:y1, x0:x1] = cv2.resize(matte.mask_f32, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    return np.clip(out, 0.0, 1.0)
