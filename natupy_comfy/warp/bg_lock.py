"""Deterministic smooth distance-transform background lock driven purely by AlphaROI mattes."""

from __future__ import annotations

import math

import cv2
import numpy as np

from ..perception.protocol import AlphaROI
from .tps import _get_ellipse_kernel


def _array_is_finite(arr: np.ndarray) -> bool:
    if arr.size == 0:
        return True
    return math.isfinite(float(arr.min())) and math.isfinite(float(arr.max()))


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
    yaw_rad: float = 0.0,
    *,
    dx_roi: np.ndarray | None = None,
    dy_roi: np.ndarray | None = None,
    is_external: bool = False,
    native_mask_roi: np.ndarray | None = None,
    px_per_mm: float | None = None,
    ppm: float | None = None,
    max_disp_px: float | None = None,
) -> np.ndarray:
    """Build smooth distance-transform foreground weight over warp ROI [y0:y1, x0:x1] (0.0 strictly outside matte)."""
    _ = yaw_rad
    rh, rw = y1 - y0, x1 - x0
    if rh <= 0 or rw <= 0:
        return np.zeros((max(0, rh), max(0, rw)), dtype=np.float32)

    if native_mask_roi is not None:
        if native_mask_roi.shape != (rh, rw) or not _array_is_finite(native_mask_roi):
            return np.zeros((rh, rw), dtype=np.float32)
        fg_roi = np.clip(native_mask_roi.astype(np.float32, copy=False), np.float32(0.0), np.float32(1.0))
        px_step = 1.0
        exact_external = True
    else:
        if fg_small.size == 0:
            return np.zeros((rh, rw), dtype=np.float32)
        fg_s_min = float(fg_small.min())
        fg_s_max = float(fg_small.max())
        if not (math.isfinite(fg_s_min) and math.isfinite(fg_s_max)):
            return np.zeros((rh, rw), dtype=np.float32)
        ix0, iy0 = max(x0, gc_x0), max(y0, gc_y0)
        ix1, iy1 = min(x1, gc_x1), min(y1, gc_y1)
        exact_external = bool(is_external)
        fg_thr = 0.80 if exact_external else 0.50
        if ix1 <= ix0 or iy1 <= iy0 or fg_s_max < fg_thr:
            return np.zeros((rh, rw), dtype=np.float32)
        if ix0 == x0 and ix1 == x1 and iy0 == y0 and iy1 == y1 and fg_s_min >= fg_thr:
            return np.ones((rh, rw), dtype=np.float32)
        fg_roi = np.zeros((rh, rw), dtype=np.float32)
        sh_g, sw_g = fg_small.shape[:2]
        gc_w = float(max(gc_x1 - gc_x0, 1))
        gc_h = float(max(gc_y1 - gc_y0, 1))
        if ix1 > ix0 and iy1 > iy0:
            fg_src = fg_small.astype(np.float32, copy=False)
            ow, oh = ix1 - ix0, iy1 - iy0
            if is_external and sh_g == (gc_y1 - gc_y0) and sw_g == (gc_x1 - gc_x0):
                fg_roi[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = np.clip(
                    fg_src[iy0 - gc_y0 : iy1 - gc_y0, ix0 - gc_x0 : ix1 - gc_x0],
                    np.float32(0.0),
                    np.float32(1.0),
                )
            elif ix0 == gc_x0 and ix1 == gc_x1 and iy0 == gc_y0 and iy1 == gc_y1:
                fg_roi[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = np.clip(
                    cv2.resize(fg_src, (ow, oh), interpolation=cv2.INTER_LINEAR),
                    np.float32(0.0),
                    np.float32(1.0),
                )
            else:
                # Exact rectilinear sub-rect sampling via diagonal warpAffine (zero meshgrid allocation).
                sx = float(sw_g) / gc_w
                sy = float(sh_g) / gc_h
                m_aff = np.array(
                    [
                        [sx, 0.0, (float(ix0 - gc_x0) + 0.5) * sx - 0.5],
                        [0.0, sy, (float(iy0 - gc_y0) + 0.5) * sy - 0.5],
                    ],
                    dtype=np.float64,
                )
                fg_roi[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = np.clip(
                    cv2.warpAffine(
                        fg_src,
                        m_aff,
                        (ow, oh),
                        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0.0,
                    ),
                    np.float32(0.0),
                    np.float32(1.0),
                )
        px_step = max(
            float(gc_x1 - gc_x0) / max(float(sw_g), 1.0),
            float(gc_y1 - gc_y0) / max(float(sh_g), 1.0),
        )

    if exact_external:
        bg_bin_u8 = (fg_roi < np.float32(0.80)).astype(np.uint8)
        if not bg_bin_u8.any():
            return np.ones((rh, rw), dtype=np.float32)
        if bg_bin_u8.all():
            return np.zeros((rh, rw), dtype=np.float32)
        k_sz = max(5, min(9, 2 * int(math.ceil(px_step * 0.85)) + 1))
        bg_dil_u8 = cv2.dilate(bg_bin_u8, _get_ellipse_kernel(k_sz))
        dist = cv2.distanceTransform((bg_dil_u8 == 0).astype(np.uint8), cv2.DIST_L2, 5)
    else:
        fg_bin_u8 = (fg_roi >= np.float32(0.50)).astype(np.uint8)
        if fg_bin_u8.all():
            return np.ones((rh, rw), dtype=np.float32)
        if not fg_bin_u8.any():
            return np.zeros((rh, rw), dtype=np.float32)
        fg_eroded = cv2.erode(fg_bin_u8, _get_ellipse_kernel(3))
        if not fg_eroded.any():
            return np.zeros((rh, rw), dtype=np.float32)
        dist = cv2.distanceTransform(fg_eroded, cv2.DIST_L2, 5)

    ppm_raw = px_per_mm if px_per_mm is not None else ppm
    if ppm_raw is not None and math.isfinite(float(ppm_raw)) and float(ppm_raw) > 0.0:
        ramp_base = max(10.0, 18.0 * float(ppm_raw))
    else:
        ramp_base = 14.0

    disp_b = 0.0
    if (
        dx_roi is not None
        and dy_roi is not None
        and dx_roi.shape == (rh, rw)
        and dy_roi.shape == (rh, rw)
        and _array_is_finite(dx_roi)
        and _array_is_finite(dy_roi)
    ):
        band = (dist > np.float32(0.0)) & (dist <= np.float32(max(ramp_base, 16.0)))
        if band.any():
            bx = dx_roi[band]
            by = dy_roi[band]
            disp_b = float(math.sqrt(max(0.0, float(np.max(bx * bx + by * by)))))
    elif max_disp_px is not None and math.isfinite(float(max_disp_px)) and float(max_disp_px) > 0.0:
        disp_b = float(max_disp_px)

    if disp_b > 0.0:
        ramp_px = min(128.0, max(ramp_base, 1.10 * disp_b))
    else:
        ramp_px = min(128.0, ramp_base)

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
    yaw_rad: float = 0.0,
    *,
    dx_roi: np.ndarray | None = None,
    dy_roi: np.ndarray | None = None,
    native_mask_roi: np.ndarray | None = None,
    px_per_mm: float | None = None,
    ppm: float | None = None,
    max_disp_px: float | None = None,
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
        ppm=ppm,
        max_disp_px=max_disp_px,
    )


def alpha_roi_to_full_mask(matte: AlphaROI, height: int, width: int) -> np.ndarray:
    """Expand a native small AlphaROI to a full-frame (H, W) float32 [0, 1] alpha mask."""
    out = np.zeros((height, width), dtype=np.float32)
    if matte.mask_f32.size == 0 or not _array_is_finite(matte.mask_f32):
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
