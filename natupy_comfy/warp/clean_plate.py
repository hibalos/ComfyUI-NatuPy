"""2-Tier Temporal Clean-Plate Background Engine (ROI-cropped temporal mosaic + eroded-exterior pull-push)."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

_KERNEL_CACHE_LOCK = threading.Lock()
_KERNEL_CACHE: dict[int, np.ndarray] = {}


def _ellipse_kernel(k_sz: int) -> np.ndarray:
    k_i = max(1, int(k_sz))
    with _KERNEL_CACHE_LOCK:
        k = _KERNEL_CACHE.get(k_i)
        if k is None:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_i, k_i))
            _KERNEL_CACHE[k_i] = k
        return k


def _array_is_finite(arr: np.ndarray) -> bool:
    if arr.size == 0:
        return True
    if not np.issubdtype(arr.dtype, np.floating):
        return True
    return math.isfinite(float(arr.min())) and math.isfinite(float(arr.max()))


def _smootherstep(x: float | np.ndarray, e0: float, e1: float):
    """Quintic C2 smootherstep: 6t^5 - 15t^4 + 10t^3."""
    inv = 1.0 / max(float(e1) - float(e0), 1e-6)
    if isinstance(x, np.ndarray):
        t = np.clip(
            (x.astype(np.float32, copy=False) - np.float32(e0)) * np.float32(inv),
            np.float32(0.0),
            np.float32(1.0),
        )
        return (t * t * t * (t * (np.float32(6.0) * t - np.float32(15.0)) + np.float32(10.0))).astype(
            np.float32, copy=False
        )
    t_f = max(0.0, min(1.0, (float(x) - float(e0)) * inv))
    return t_f * t_f * t_f * (t_f * (6.0 * t_f - 15.0) + 10.0)


def _sample_single_matte_window(
    matte: Any,
    wx0: int,
    wy0: int,
    wx1: int,
    wy1: int,
    frame_h: int,
    frame_w: int,
    *,
    skip_finite: bool = False,
) -> np.ndarray | None:
    """Sample a single AlphaROI or full-frame mask onto pixel window [wy0:wy1, wx0:wx1]."""
    wh, ww = wy1 - wy0, wx1 - wx0
    if matte is None or wh <= 0 or ww <= 0:
        return None
    if isinstance(matte, np.ndarray):
        if matte.ndim != 2 or matte.shape[:2] != (frame_h, frame_w):
            return None
        if not skip_finite and not _array_is_finite(matte):
            return None
        out = np.zeros((wh, ww), dtype=np.float32)
        ix0, iy0 = max(wx0, 0), max(wy0, 0)
        ix1, iy1 = min(wx1, frame_w), min(wy1, frame_h)
        if ix1 > ix0 and iy1 > iy0:
            out[iy0 - wy0 : iy1 - wy0, ix0 - wx0 : ix1 - wx0] = np.clip(
                matte[iy0:iy1, ix0:ix1].astype(np.float32, copy=False),
                np.float32(0.0),
                np.float32(1.0),
            )
        return out

    m = getattr(matte, "mask_f32", None)
    if m is None or m.size == 0 or m.ndim != 2 or (not skip_finite and not _array_is_finite(m)):
        return None
    out = np.zeros((wh, ww), dtype=np.float32)
    mx0, my0, mx1, my1 = int(matte.x0), int(matte.y0), int(matte.x1), int(matte.y1)
    ix0, iy0 = max(wx0, mx0), max(wy0, my0)
    ix1, iy1 = min(wx1, mx1), min(wy1, my1)
    if ix1 > ix0 and iy1 > iy0:
        sh_g, sw_g = m.shape[:2]
        ow, oh = ix1 - ix0, iy1 - iy0
        # Fast-path constant-1.0 bystander boxes (zero resample overhead)
        if m.size <= 1024 and float(m[0, 0]) >= 1.0 and float(m.min()) >= 1.0:
            out[iy0 - wy0 : iy1 - wy0, ix0 - wx0 : ix1 - wx0] = np.float32(1.0)
            return out
        gc_w = float(max(mx1 - mx0, 1))
        gc_h = float(max(my1 - my0, 1))
        m_f32 = m.astype(np.float32, copy=False)
        if sh_g == (my1 - my0) and sw_g == (mx1 - mx0):
            out[iy0 - wy0 : iy1 - wy0, ix0 - wx0 : ix1 - wx0] = np.clip(
                m_f32[iy0 - my0 : iy1 - my0, ix0 - mx0 : ix1 - mx0],
                np.float32(0.0),
                np.float32(1.0),
            )
        elif ix0 == mx0 and ix1 == mx1 and iy0 == my0 and iy1 == my1:
            out[iy0 - wy0 : iy1 - wy0, ix0 - wx0 : ix1 - wx0] = np.clip(
                cv2.resize(m_f32, (ow, oh), interpolation=cv2.INTER_LINEAR),
                np.float32(0.0),
                np.float32(1.0),
            )
        else:
            sx = float(sw_g) / gc_w
            sy = float(sh_g) / gc_h
            m_aff = np.array(
                [
                    [sx, 0.0, (float(ix0 - mx0) + 0.5) * sx - 0.5],
                    [0.0, sy, (float(iy0 - my0) + 0.5) * sy - 0.5],
                ],
                dtype=np.float64,
            )
            out[iy0 - wy0 : iy1 - wy0, ix0 - wx0 : ix1 - wx0] = np.clip(
                cv2.warpAffine(
                    m_f32,
                    m_aff,
                    (ow, oh),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_REPLICATE,
                ),
                np.float32(0.0),
                np.float32(1.0),
            )
    return out


def _is_valid_single_matte(matte: Any, frame_h: int, frame_w: int) -> bool:
    """Return True iff matte is finite, well-shaped, overlaps the frame, and is non-empty (> 0.02)."""
    if matte is None:
        return False
    if isinstance(matte, np.ndarray):
        if matte.ndim != 2 or matte.shape[:2] != (frame_h, frame_w):
            return False
        if not _array_is_finite(matte):
            return False
        return float(matte.max()) > 0.02
    m = getattr(matte, "mask_f32", None)
    if m is None or not isinstance(m, np.ndarray) or m.size == 0 or m.ndim != 2:
        return False
    if not _array_is_finite(m):
        return False
    x0 = max(0, min(frame_w, int(matte.x0)))
    y0 = max(0, min(frame_h, int(matte.y0)))
    x1 = max(x0, min(frame_w, int(matte.x1)))
    y1 = max(y0, min(frame_h, int(matte.y1)))
    if x1 <= x0 or y1 <= y0:
        return False
    return float(m.max()) > 0.02


def _is_valid_matte_entry(matte_entry: Any, frame_h: int, frame_w: int) -> bool:
    """Fail-closed validation for a single matte or a per-frame sequence of all-person mattes."""
    if matte_entry is None:
        return False
    if isinstance(matte_entry, (list, tuple)):
        if len(matte_entry) == 0:
            return False
        return all(_is_valid_single_matte(item, frame_h, frame_w) for item in matte_entry)
    return _is_valid_single_matte(matte_entry, frame_h, frame_w)


def _sample_matte_alpha_window(
    matte_entry: Any,
    wx0: int,
    wy0: int,
    wx1: int,
    wy1: int,
    frame_h: int,
    frame_w: int,
    *,
    skip_finite: bool = False,
) -> np.ndarray | None:
    """Sample an AlphaROI, full-frame mask, or sequence of mattes onto [wy0:wy1, wx0:wx1]."""
    if matte_entry is None:
        return None
    if isinstance(matte_entry, (list, tuple)):
        if len(matte_entry) == 0:
            return None
        acc: np.ndarray | None = None
        for item in matte_entry:
            a = _sample_single_matte_window(
                item, wx0, wy0, wx1, wy1, frame_h, frame_w, skip_finite=skip_finite
            )
            if a is None:
                return None
            if acc is None:
                acc = a
            else:
                np.maximum(acc, a, out=acc)
        return acc
    return _sample_single_matte_window(
        matte_entry, wx0, wy0, wx1, wy1, frame_h, frame_w, skip_finite=skip_finite
    )


def _matte_entry_samplable(matte_entry: Any, frame_h: int, frame_w: int) -> bool:
    """Lightweight one-shot validation matching _sample_matte_alpha_window null conditions."""
    if matte_entry is None:
        return False
    if isinstance(matte_entry, (list, tuple)):
        return len(matte_entry) > 0 and all(_matte_entry_samplable(item, frame_h, frame_w) for item in matte_entry)
    if isinstance(matte_entry, np.ndarray):
        return matte_entry.ndim == 2 and matte_entry.shape[:2] == (frame_h, frame_w) and _array_is_finite(matte_entry)
    m = getattr(matte_entry, "mask_f32", None)
    return m is not None and m.size > 0 and m.ndim == 2 and _array_is_finite(m)


def _matte_bbox_xyxy(matte_entry: Any, frame_h: int, frame_w: int) -> tuple[int, int, int, int] | None:
    """Return finite pixel bounding box (x0, y0, x1, y1) for an AlphaROI, full mask, or list of mattes."""
    if matte_entry is None:
        return None
    if isinstance(matte_entry, (list, tuple)):
        if len(matte_entry) == 0:
            return None
        bx0, by0, bx1, by1 = frame_w, frame_h, 0, 0
        for item in matte_entry:
            bb = _matte_bbox_xyxy(item, frame_h, frame_w)
            if bb is None:
                return None
            bx0 = min(bx0, bb[0])
            by0 = min(by0, bb[1])
            bx1 = max(bx1, bb[2])
            by1 = max(by1, bb[3])
        return (bx0, by0, bx1, by1) if (bx1 > bx0 and by1 > by0) else None
    if isinstance(matte_entry, np.ndarray):
        if matte_entry.ndim != 2 or matte_entry.shape[:2] != (frame_h, frame_w):
            return None
        if not _array_is_finite(matte_entry):
            return None
        ys, xs = np.nonzero(matte_entry > np.float32(0.02))
        if ys.size == 0:
            return None
        return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    m = getattr(matte_entry, "mask_f32", None)
    if m is None or not isinstance(m, np.ndarray) or m.size == 0 or m.ndim != 2 or not _array_is_finite(m):
        return None
    if float(m.max()) <= 0.02:
        return None
    x0 = max(0, min(frame_w, int(matte_entry.x0)))
    y0 = max(0, min(frame_h, int(matte_entry.y0)))
    x1 = max(x0, min(frame_w, int(matte_entry.x1)))
    y1 = max(y0, min(frame_h, int(matte_entry.y1)))
    return (x0, y0, x1, y1) if (x1 > x0 and y1 > y0) else None


def _arr_to_f32(sl: np.ndarray) -> np.ndarray:
    if sl.dtype == np.uint8:
        out = np.ascontiguousarray(sl).astype(np.float32)
        out *= np.float32(1.0 / 255.0)
        return out
    arr = np.ascontiguousarray(sl, dtype=np.float32)
    if _array_is_finite(arr):
        return np.clip(arr, np.float32(0.0), np.float32(1.0))
    fin = np.isfinite(arr)
    return np.where(
        fin,
        np.clip(np.where(fin, arr, np.float32(0.0)), np.float32(0.0), np.float32(1.0)),
        np.float32(np.nan),
    )


def _frame_slice_to_f32(frame: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    return _arr_to_f32(frame[y0:y1, x0:x1, :3])


def _snap_shift(shift: float) -> tuple[int, float]:
    """Split a bilinear translation shift into snapped integer origin and fractional offset in [0, 1)."""
    i0 = int(math.floor(shift))
    f = shift - float(i0)
    if f < 1e-4:
        f = 0.0
    elif f > 1.0 - 1e-4:
        i0 += 1
        f = 0.0
    return (i0, f)


def _translate_bilinear_rgb_valid(
    rgb_src: np.ndarray,
    valid_src: np.ndarray,
    shift_x0: float,
    shift_y0: float,
    dh: int,
    dw: int,
    *,
    valid_thresh: float = 0.95,
    zero_invalid: bool = True,
    clip_unit: bool = True,
) -> tuple[int, int, int, int, np.ndarray, np.ndarray] | None:
    """Pure-translation 1/2/4-tap separable SIMD bilinear sampler for (rgb_f32, valid_bool).

    Maps destination index (j, k) to source coordinate (shift_y0 + j, shift_x0 + k).
    Returns (oy0, oy1, ox0, ox1, rgb_sub, valid_sub) over the overlapping destination box, or None.
    """
    src_h, src_w = rgb_src.shape[:2]
    if src_h <= 0 or src_w <= 0 or dh <= 0 or dw <= 0:
        return None
    if not math.isfinite(float(valid_thresh)) or float(valid_thresh) >= 1.0:
        return None

    ix0, fx = _snap_shift(shift_x0)
    iy0, fy = _snap_shift(shift_y0)

    need_x1 = fx > 0.0
    need_y1 = fy > 0.0

    ox0 = max(0, -ix0)
    ox1 = min(dw, src_w - (1 if need_x1 else 0) - ix0)
    oy0 = max(0, -iy0)
    oy1 = min(dh, src_h - (1 if need_y1 else 0) - iy0)
    if ox1 <= ox0 or oy1 <= oy0:
        return None

    sx0, sx1 = ix0 + ox0, ix0 + ox1
    sy0, sy1 = iy0 + oy0, iy0 + oy1
    thr = np.float32(valid_thresh)
    strict_thresh_margin = (1.0 - float(valid_thresh)) + 1e-6

    if (not need_x1) and (not need_y1):
        v_sub = valid_src[sy0:sy1, sx0:sx1]
        if not bool(v_sub.any()):
            return None
        r_sub = rgb_src[sy0:sy1, sx0:sx1].astype(np.float32, copy=False)
        if zero_invalid and not bool(v_sub.all()):
            rgb_out = np.where(v_sub[..., None], r_sub, np.float32(0.0)).astype(np.float32, copy=False)
            if clip_unit:
                np.clip(rgb_out, np.float32(0.0), np.float32(1.0), out=rgb_out)
        elif clip_unit:
            rgb_out = np.clip(r_sub, np.float32(0.0), np.float32(1.0))
        else:
            rgb_out = r_sub
        return (oy0, oy1, ox0, ox1, rgb_out, v_sub.copy() if zero_invalid else v_sub)

    if need_x1 and (not need_y1):
        w0 = 1.0 - fx
        w1 = fx
        v0 = valid_src[sy0:sy1, sx0:sx1]
        v1 = valid_src[sy0:sy1, sx0 + 1 : sx1 + 1]
        v_all = v0 & v1
        if float(valid_thresh) < (1.0 - 1e-6) and min(w0, w1) >= strict_thresh_margin:
            valid_sub = v_all
            if not bool(valid_sub.any()):
                return None
            partial = None
            w_sum = None
        else:
            w_sum = v0.astype(np.float32)
            w_sum *= np.float32(w0)
            w_sum += v1.astype(np.float32) * np.float32(w1)
            valid_sub = w_sum > thr
            if not bool(valid_sub.any()):
                return None
            partial = valid_sub & (~v_all)
        r0 = rgb_src[sy0:sy1, sx0:sx1]
        r1 = rgb_src[sy0:sy1, sx0 + 1 : sx1 + 1]
        rgb_out = cv2.addWeighted(r0, w0, r1, w1, 0.0)
        if partial is not None and bool(partial.any()):
            assert w_sum is not None
            r0_p = np.where(v0[partial][:, None], r0[partial], np.float32(0.0))
            r1_p = np.where(v1[partial][:, None], r1[partial], np.float32(0.0))
            p_num = r0_p * np.float32(w0) + r1_p * np.float32(w1)
            rgb_out[partial] = p_num / np.maximum(w_sum[partial, None], thr)
        if clip_unit:
            np.clip(rgb_out, np.float32(0.0), np.float32(1.0), out=rgb_out)
        if zero_invalid and not bool(valid_sub.all()):
            rgb_out[~valid_sub] = np.float32(0.0)
        return (oy0, oy1, ox0, ox1, rgb_out, valid_sub)

    if (not need_x1) and need_y1:
        w0 = 1.0 - fy
        w1 = fy
        v0 = valid_src[sy0:sy1, sx0:sx1]
        v1 = valid_src[sy0 + 1 : sy1 + 1, sx0:sx1]
        v_all = v0 & v1
        if float(valid_thresh) < (1.0 - 1e-6) and min(w0, w1) >= strict_thresh_margin:
            valid_sub = v_all
            if not bool(valid_sub.any()):
                return None
            partial = None
            w_sum = None
        else:
            w_sum = v0.astype(np.float32)
            w_sum *= np.float32(w0)
            w_sum += v1.astype(np.float32) * np.float32(w1)
            valid_sub = w_sum > thr
            if not bool(valid_sub.any()):
                return None
            partial = valid_sub & (~v_all)
        r0 = rgb_src[sy0:sy1, sx0:sx1]
        r1 = rgb_src[sy0 + 1 : sy1 + 1, sx0:sx1]
        rgb_out = cv2.addWeighted(r0, w0, r1, w1, 0.0)
        if partial is not None and bool(partial.any()):
            assert w_sum is not None
            r0_p = np.where(v0[partial][:, None], r0[partial], np.float32(0.0))
            r1_p = np.where(v1[partial][:, None], r1[partial], np.float32(0.0))
            p_num = r0_p * np.float32(w0) + r1_p * np.float32(w1)
            rgb_out[partial] = p_num / np.maximum(w_sum[partial, None], thr)
        if clip_unit:
            np.clip(rgb_out, np.float32(0.0), np.float32(1.0), out=rgb_out)
        if zero_invalid and not bool(valid_sub.all()):
            rgb_out[~valid_sub] = np.float32(0.0)
        return (oy0, oy1, ox0, ox1, rgb_out, valid_sub)

    # General 4-tap bilinear slice shift (exact float32 separable 2-pass C++ SIMD via cv2.addWeighted)
    w00 = (1.0 - fx) * (1.0 - fy)
    w01 = fx * (1.0 - fy)
    w10 = (1.0 - fx) * fy
    w11 = fx * fy

    v00 = valid_src[sy0:sy1, sx0:sx1]
    v01 = valid_src[sy0:sy1, sx0 + 1 : sx1 + 1]
    v10 = valid_src[sy0 + 1 : sy1 + 1, sx0:sx1]
    v11 = valid_src[sy0 + 1 : sy1 + 1, sx0 + 1 : sx1 + 1]
    v_all = (v00 & v01) & (v10 & v11)

    if float(valid_thresh) < (1.0 - 1e-6) and min(w00, w01, w10, w11) >= strict_thresh_margin:
        valid_sub = v_all
        if not bool(valid_sub.any()):
            return None
        partial = None
        w_sum = None
    else:
        w_sum = v00.astype(np.float32)
        w_sum *= np.float32(w00)
        w_sum += v01.astype(np.float32) * np.float32(w01)
        w_sum += v10.astype(np.float32) * np.float32(w10)
        w_sum += v11.astype(np.float32) * np.float32(w11)
        valid_sub = w_sum > thr
        if not bool(valid_sub.any()):
            return None
        partial = valid_sub & (~v_all)

    tmp_h = cv2.addWeighted(
        rgb_src[sy0 : sy1 + 1, sx0:sx1],
        1.0 - fx,
        rgb_src[sy0 : sy1 + 1, sx0 + 1 : sx1 + 1],
        fx,
        0.0,
    )
    rgb_out = cv2.addWeighted(tmp_h[:-1], 1.0 - fy, tmp_h[1:], fy, 0.0)
    if partial is not None and bool(partial.any()):
        assert w_sum is not None
        r00 = rgb_src[sy0:sy1, sx0:sx1]
        r01 = rgb_src[sy0:sy1, sx0 + 1 : sx1 + 1]
        r10 = rgb_src[sy0 + 1 : sy1 + 1, sx0:sx1]
        r11 = rgb_src[sy0 + 1 : sy1 + 1, sx0 + 1 : sx1 + 1]
        r00_p = np.where(v00[partial][:, None], r00[partial], np.float32(0.0))
        r01_p = np.where(v01[partial][:, None], r01[partial], np.float32(0.0))
        r10_p = np.where(v10[partial][:, None], r10[partial], np.float32(0.0))
        r11_p = np.where(v11[partial][:, None], r11[partial], np.float32(0.0))
        p_num = (
            r00_p * np.float32(w00)
            + r01_p * np.float32(w01)
            + r10_p * np.float32(w10)
            + r11_p * np.float32(w11)
        )
        rgb_out[partial] = p_num / np.maximum(w_sum[partial, None], thr)
    if clip_unit:
        np.clip(rgb_out, np.float32(0.0), np.float32(1.0), out=rgb_out)
    if zero_invalid and not bool(valid_sub.all()):
        rgb_out[~valid_sub] = np.float32(0.0)
    return (oy0, oy1, ox0, ox1, rgb_out, valid_sub)


@dataclass
class ShotCleanPlate:
    """Compact ROI-cropped temporal clean-plate mosaic in shot frame-0 reference coordinates."""

    x0: int
    y0: int
    x1: int
    y1: int
    bg_rgb_f32: np.ndarray  # (rh, rw, 3) float32 in [0, 1]
    valid_mask: np.ndarray  # (rh, rw) bool
    cam_cum_dx: np.ndarray  # (n,) float32
    cam_cum_dy: np.ndarray  # (n,) float32

    @property
    def ref_x0(self) -> int:
        return int(self.x0)

    @property
    def ref_y0(self) -> int:
        return int(self.y0)

    @property
    def ref_x1(self) -> int:
        return int(self.x1)

    @property
    def ref_y1(self) -> int:
        return int(self.y1)

    @property
    def mosaic_w(self) -> int:
        return int(self.bg_rgb_f32.shape[1]) if self.bg_rgb_f32.ndim >= 2 else max(0, int(self.x1) - int(self.x0))

    @property
    def mosaic_h(self) -> int:
        return int(self.bg_rgb_f32.shape[0]) if self.bg_rgb_f32.ndim >= 2 else max(0, int(self.y1) - int(self.y0))

    def sample_for_frame(self, lt: int, rx0: int, ry0: int, rx1: int, ry1: int) -> tuple[np.ndarray, np.ndarray]:
        """Sample (bg_roi_f32, valid_roi_bool) for destination [ry0:ry1, rx0:rx1] in shot-local frame lt."""
        rx0_i, ry0_i, rx1_i, ry1_i = int(rx0), int(ry0), int(rx1), int(ry1)
        dh = max(0, ry1_i - ry0_i)
        dw = max(0, rx1_i - rx0_i)
        if dh == 0 or dw == 0 or self.bg_rgb_f32.size == 0 or self.valid_mask.size == 0:
            return (np.zeros((dh, dw, 3), dtype=np.float32), np.zeros((dh, dw), dtype=bool))

        n_cam = min(len(self.cam_cum_dx), len(self.cam_cum_dy))
        if n_cam > 0:
            idx = max(0, min(n_cam - 1, int(lt)))
            cdx = float(self.cam_cum_dx[idx])
            cdy = float(self.cam_cum_dy[idx])
        else:
            cdx = 0.0
            cdy = 0.0
        if not (math.isfinite(cdx) and math.isfinite(cdy)):
            return (np.zeros((dh, dw, 3), dtype=np.float32), np.zeros((dh, dw), dtype=bool))

        # x_ref = x_lt - cdx; mosaic index mx = x_ref - self.x0 = (rx0_i + k) - (cdx + self.x0)
        shift_x0 = float(rx0_i) - (cdx + float(self.x0))
        shift_y0 = float(ry0_i) - (cdy + float(self.y0))
        res = _translate_bilinear_rgb_valid(
            self.bg_rgb_f32,
            self.valid_mask,
            shift_x0,
            shift_y0,
            dh,
            dw,
            valid_thresh=0.95,
        )
        if res is None:
            return (np.zeros((dh, dw, 3), dtype=np.float32), np.zeros((dh, dw), dtype=bool))
        oy0, oy1, ox0, ox1, rgb_sub, valid_sub = res
        if oy0 == 0 and oy1 == dh and ox0 == 0 and ox1 == dw:
            return (rgb_sub, valid_sub)
        out_bg = np.zeros((dh, dw, 3), dtype=np.float32)
        out_valid = np.zeros((dh, dw), dtype=bool)
        out_bg[oy0:oy1, ox0:ox1] = rgb_sub
        out_valid[oy0:oy1, ox0:ox1] = valid_sub
        return (out_bg, out_valid)


def sample_shot_clean_plate_roi(
    shot_plate: ShotCleanPlate,
    lt: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample (bg_roi_f32, valid_roi_bool) from ShotCleanPlate for ROI [y0:y1, x0:x1] in frame lt."""
    return shot_plate.sample_for_frame(lt, x0, y0, x1, y1)


_LUMA_W = np.array([0.299, 0.587, 0.114], dtype=np.float32)
_INV_CNT_LUT = np.zeros(256, dtype=np.float32)
_M2_FAC_LUT = np.zeros(256, dtype=np.float32)
_INV_3M1_LUT = np.zeros(256, dtype=np.float32)
_lut_c = np.arange(1, 256, dtype=np.float64)
_INV_CNT_LUT[1:] = (1.0 / _lut_c).astype(np.float32)
_M2_FAC_LUT[1:] = ((_lut_c - 1.0) / _lut_c).astype(np.float32)
_INV_3M1_LUT[2:] = (1.0 / (3.0 * (_lut_c[1:] - 1.0))).astype(np.float32)
del _lut_c


def _estimate_order_independent_frame_gains(
    frames_shot: np.ndarray,
    person_mattes: list[AlphaROI | np.ndarray | None],
    usable: list[int],
    cdx_arr: np.ndarray,
    cdy_arr: np.ndarray,
    x0: int,
    y0: int,
    rh: int,
    rw: int,
    h: int,
    w: int,
    dil_kernel: np.ndarray | None,
    dil_pad: int,
    frame_is_u8: bool,
) -> dict[int, float]:
    """Compute 100% permutation-invariant global exposure gains across sampled frames.

    Builds a lightweight strided median reference mosaic across all usable frames (independent
    of temporal order), then accepts a scalar gain g_cand for a frame ONLY when the change is a
    spatially uniform global exposure shift (P95 post-error <= max(0.05, pre_p95) and <= 2% pixels degraded)
    so partial-scene outliers never corrupt or clip unchanging control pixels.
    """
    n_u = len(usable)
    if n_u < 2:
        return {lt: 1.0 for lt in usable}

    # Cap reference grid size so per-array scratch stays modest (~4-12 MiB even at 16 MP mosaic cap or large n_u).
    area = rh * rw
    target_px = max(1024, min(65536, 1_000_000 // max(1, n_u * 3)))
    s_exp = max(1, int(math.ceil(math.sqrt(float(area) / float(target_px)))))
    sh_s = (rh + s_exp - 1) // s_exp
    sw_s = (rw + s_exp - 1) // s_exp
    matte_ok_map = {lt: _matte_entry_samplable(person_mattes[lt], h, w) for lt in usable}

    def _sample_frame_mosaic(
        lt: int, stride: int
    ) -> tuple[int, int, int, int, np.ndarray, np.ndarray] | None:
        cdx_lt = float(cdx_arr[lt])
        cdy_lt = float(cdy_arr[lt])
        if not matte_ok_map.get(lt, False):
            return None
        use_strip = (stride > 1) or ((rh * rw) > 131_072)
        if math.hypot(cdx_lt, cdy_lt) < 1e-3:
            ix0, iy0 = max(x0, 0), max(y0, 0)
            ix1, iy1 = min(x0 + rw, w), min(y0 + rh, h)
            if ix1 <= ix0 or iy1 <= iy0:
                return None
            ih, iw = iy1 - iy0, ix1 - ix0
            my0, my1 = iy0 - y0, iy1 - y0
            mx0, mx1 = ix0 - x0, ix1 - x0
            gy0 = (my0 + stride - 1) // stride
            gy1 = (my1 + stride - 1) // stride
            gx0 = (mx0 + stride - 1) // stride
            gx1 = (mx1 + stride - 1) // stride
            if gy1 <= gy0 or gx1 <= gx0:
                return None
            oy0 = gy0 * stride - my0
            ox0 = gx0 * stride - mx0
            nh, nw = gy1 - gy0, gx1 - gx0
            if not use_strip:
                px0, py0 = ix0 - dil_pad, iy0 - dil_pad
                px1, py1 = ix1 + dil_pad, iy1 + dil_pad
                alpha_pad = _sample_matte_alpha_window(person_mattes[lt], px0, py0, px1, py1, h, w, skip_finite=True)
                if alpha_pad is None:
                    return None
                fg_u8 = (alpha_pad > np.float32(0.02)).astype(np.uint8)
                dil_u8 = cv2.dilate(fg_u8, dil_kernel) if dil_kernel is not None else fg_u8
                dil_win = dil_u8[dil_pad : dil_pad + ih, dil_pad : dil_pad + iw] if dil_pad > 0 else dil_u8
                rgb_win = _frame_slice_to_f32(frames_shot[lt], iy0, iy1, ix0, ix1)
                ext_b = (dil_win == 0) if frame_is_u8 else ((dil_win == 0) & np.all(np.isfinite(rgb_win), axis=-1))
                if not bool(ext_b.any()):
                    return None
                rgb_sub = rgb_win[oy0 : oy0 + nh * stride : stride, ox0 : ox0 + nw * stride : stride]
                val_sub = ext_b[oy0 : oy0 + nh * stride : stride, ox0 : ox0 + nw * stride : stride]
                if not bool(val_sub.any()):
                    return None
                return (gy0, gy1, gx0, gx1, rgb_sub, val_sub)

            # Direct strided RGB extraction (no full-frame float32 conversion) + strip-bounded dilation
            rgb_slice = frames_shot[lt][
                iy0 + oy0 : iy0 + oy0 + nh * stride : stride,
                ix0 + ox0 : ix0 + ox0 + nw * stride : stride,
                :3,
            ]
            rgb_sub = _arr_to_f32(rgb_slice)
            px0, px1 = ix0 - dil_pad, ix1 + dil_pad
            strip_h = max(stride, 1_572_864 // max(1, iw))
            strip_h = ((strip_h + stride - 1) // stride) * stride
            row_positions = oy0 + np.arange(nh, dtype=np.intp) * stride
            col_stop = ox0 + nw * stride
            dil_val = np.zeros((nh, nw), dtype=bool)
            for sy0 in range(0, ih, strip_h):
                sy1 = min(ih, sy0 + strip_h)
                k0 = int(np.searchsorted(row_positions, sy0, side="left"))
                k1 = int(np.searchsorted(row_positions, sy1, side="left"))
                if k1 <= k0:
                    continue
                py0_s = iy0 + sy0 - dil_pad
                py1_s = iy0 + sy1 + dil_pad
                alpha_pad = _sample_matte_alpha_window(person_mattes[lt], px0, py0_s, px1, py1_s, h, w, skip_finite=True)
                if alpha_pad is None:
                    return None
                fg_u8 = (alpha_pad > np.float32(0.02)).astype(np.uint8)
                dil_u8 = cv2.dilate(fg_u8, dil_kernel) if dil_kernel is not None else fg_u8
                strip_rows = sy1 - sy0
                dil_strip = dil_u8[dil_pad : dil_pad + strip_rows, dil_pad : dil_pad + iw]
                lr0 = int(row_positions[k0]) - sy0
                dil_sub = dil_strip[lr0 : lr0 + (k1 - k0) * stride : stride, ox0:col_stop:stride]
                dil_val[k0:k1, :] = dil_sub == 0
            ext_b = dil_val if frame_is_u8 else (dil_val & np.all(np.isfinite(rgb_sub), axis=-1))
            if not bool(ext_b.any()):
                return None
            return (gy0, gy1, gx0, gx1, rgb_sub, ext_b)

        fx0 = max(0, int(math.floor(float(x0) + cdx_lt)) - 2)
        fy0 = max(0, int(math.floor(float(y0) + cdy_lt)) - 2)
        fx1 = min(w, int(math.ceil(float(x0 + rw) + cdx_lt)) + 2)
        fy1 = min(h, int(math.ceil(float(y0 + rh) + cdy_lt)) + 2)
        if fx1 <= fx0 or fy1 <= fy0:
            return None
        fh_s, fw_s = fy1 - fy0, fx1 - fx0
        shift_x0 = float(x0) + cdx_lt - float(fx0)
        shift_y0 = float(y0) + cdy_lt - float(fy0)

        if not use_strip:
            px0, py0 = fx0 - dil_pad, fy0 - dil_pad
            px1, py1 = fx1 + dil_pad, fy1 + dil_pad
            alpha_pad = _sample_matte_alpha_window(person_mattes[lt], px0, py0, px1, py1, h, w, skip_finite=True)
            if alpha_pad is None:
                return None
            fg_u8 = (alpha_pad > np.float32(0.02)).astype(np.uint8)
            dil_u8 = cv2.dilate(fg_u8, dil_kernel) if dil_kernel is not None else fg_u8
            dil_crop = dil_u8[dil_pad : dil_pad + fh_s, dil_pad : dil_pad + fw_s] if dil_pad > 0 else dil_u8
            rgb_src = _frame_slice_to_f32(frames_shot[lt], fy0, fy1, fx0, fx1)
            ext_src_b = (dil_crop == 0) if frame_is_u8 else ((dil_crop == 0) & np.all(np.isfinite(rgb_src), axis=-1))
            if not bool(ext_src_b.any()):
                return None
            shifted = _translate_bilinear_rgb_valid(
                rgb_src,
                ext_src_b,
                shift_x0,
                shift_y0,
                rh,
                rw,
                valid_thresh=0.99,
                zero_invalid=False,
                clip_unit=(not frame_is_u8),
            )
            if shifted is None:
                return None
            my0, my1, mx0, mx1, rgb_clean, pure = shifted
            if not frame_is_u8:
                pure = pure & np.all(np.isfinite(rgb_clean), axis=-1)
            if not bool(pure.any()):
                return None
            return (my0, my1, mx0, mx1, rgb_clean, pure)

        ix0_g, fx_g = _snap_shift(shift_x0)
        iy0_g, fy_g = _snap_shift(shift_y0)
        nx1_g = fx_g > 0.0
        ny1_g = fy_g > 0.0
        ox0_g = max(0, -ix0_g)
        ox1_g = min(rw, fw_s - (1 if nx1_g else 0) - ix0_g)
        oy0_g = max(0, -iy0_g)
        oy1_g = min(rh, fh_s - (1 if ny1_g else 0) - iy0_g)
        if ox1_g <= ox0_g or oy1_g <= oy0_g:
            return None
        gy0 = (oy0_g + stride - 1) // stride
        gy1 = (oy1_g + stride - 1) // stride
        gx0 = (ox0_g + stride - 1) // stride
        gx1 = (ox1_g + stride - 1) // stride
        if gy1 <= gy0 or gx1 <= gx0:
            return None
        sy_s0 = iy0_g + gy0 * stride
        sy_s1 = iy0_g + gy1 * stride
        sx_s0 = ix0_g + gx0 * stride
        sx_s1 = ix0_g + gx1 * stride
        n_rows, n_cols = gy1 - gy0, gx1 - gx0
        frame_lt = frames_shot[lt]
        taps: dict[tuple[int, int], np.ndarray] = {}
        for dr in ([0, 1] if ny1_g else [0]):
            for dc in ([0, 1] if nx1_g else [0]):
                sl = frame_lt[
                    fy0 + sy_s0 + dr : fy0 + sy_s1 + dr : stride,
                    fx0 + sx_s0 + dc : fx0 + sx_s1 + dc : stride,
                    :3,
                ]
                taps[(dr, dc)] = _arr_to_f32(sl)
        base_rows = sy_s0 + np.arange(n_rows, dtype=np.intp) * stride
        px0, px1 = fx0 - dil_pad, fx1 + dil_pad
        strip_h = max(stride, 1_572_864 // max(1, fw_s))
        strip_h = ((strip_h + stride - 1) // stride) * stride
        dil_taps = {key: np.zeros((n_rows, n_cols), dtype=bool) for key in taps}
        extra_rows = 1 if ny1_g else 0
        for sy0 in range(0, fh_s, strip_h):
            sy1 = min(fh_s, sy0 + strip_h)
            k0 = int(np.searchsorted(base_rows, sy0, side="left"))
            k1 = int(np.searchsorted(base_rows, sy1, side="left"))
            if k1 <= k0:
                continue
            dil_rows_end = min(fh_s, sy1 + extra_rows)
            py0_s = fy0 + sy0 - dil_pad
            py1_s = fy0 + dil_rows_end + dil_pad
            alpha_pad = _sample_matte_alpha_window(person_mattes[lt], px0, py0_s, px1, py1_s, h, w, skip_finite=True)
            if alpha_pad is None:
                return None
            fg_u8 = (alpha_pad > np.float32(0.02)).astype(np.uint8)
            dil_u8 = cv2.dilate(fg_u8, dil_kernel) if dil_kernel is not None else fg_u8
            n_drows = dil_rows_end - sy0
            dil_win = dil_u8[dil_pad : dil_pad + n_drows, dil_pad : dil_pad + fw_s]
            lr0 = int(base_rows[k0]) - sy0
            for (dr, dc), dtap in dil_taps.items():
                sub = dil_win[
                    lr0 + dr : lr0 + dr + (k1 - k0) * stride : stride,
                    sx_s0 + dc : sx_s0 + dc + n_cols * stride : stride,
                ]
                dtap[k0:k1, :] = sub == 0
        ext_taps: dict[tuple[int, int], np.ndarray] = {}
        for key, dtap in dil_taps.items():
            if frame_is_u8:
                ext_taps[key] = dtap
            else:
                ext_taps[key] = dtap & np.all(np.isfinite(taps[key]), axis=-1)

        if (not nx1_g) and (not ny1_g):
            val_sub = ext_taps[(0, 0)]
            if not bool(val_sub.any()):
                return None
            rgb_sub = taps[(0, 0)]
        elif nx1_g and (not ny1_g):
            w0, w1 = np.float32(1.0 - fx_g), np.float32(fx_g)
            v0 = ext_taps[(0, 0)]
            v1 = ext_taps[(0, 1)]
            v_all = v0 & v1
            if min(1.0 - fx_g, fx_g) >= 0.01 + 1e-6:
                val_sub = v_all
                if not bool(val_sub.any()):
                    return None
                part = None
                w_sum_g = None
            else:
                w_sum_g = v0.astype(np.float32) * w0 + v1.astype(np.float32) * w1
                val_sub = w_sum_g > np.float32(0.99)
                if not bool(val_sub.any()):
                    return None
                part = val_sub & (~v_all)
            r0 = taps[(0, 0)]
            r1 = taps[(0, 1)]
            rgb_sub = r0 * w0 + r1 * w1
            if part is not None and bool(part.any()):
                assert w_sum_g is not None
                r0_p = np.where(v0[part][:, None], r0[part], np.float32(0.0))
                r1_p = np.where(v1[part][:, None], r1[part], np.float32(0.0))
                p_num = r0_p * w0 + r1_p * w1
                rgb_sub[part] = p_num / np.maximum(w_sum_g[part, None], np.float32(0.99))
        elif (not nx1_g) and ny1_g:
            w0, w1 = np.float32(1.0 - fy_g), np.float32(fy_g)
            v0 = ext_taps[(0, 0)]
            v1 = ext_taps[(1, 0)]
            v_all = v0 & v1
            if min(1.0 - fy_g, fy_g) >= 0.01 + 1e-6:
                val_sub = v_all
                if not bool(val_sub.any()):
                    return None
                part = None
                w_sum_g = None
            else:
                w_sum_g = v0.astype(np.float32) * w0 + v1.astype(np.float32) * w1
                val_sub = w_sum_g > np.float32(0.99)
                if not bool(val_sub.any()):
                    return None
                part = val_sub & (~v_all)
            r0 = taps[(0, 0)]
            r1 = taps[(1, 0)]
            rgb_sub = r0 * w0 + r1 * w1
            if part is not None and bool(part.any()):
                assert w_sum_g is not None
                r0_p = np.where(v0[part][:, None], r0[part], np.float32(0.0))
                r1_p = np.where(v1[part][:, None], r1[part], np.float32(0.0))
                p_num = r0_p * w0 + r1_p * w1
                rgb_sub[part] = p_num / np.maximum(w_sum_g[part, None], np.float32(0.99))
        else:
            w00 = (1.0 - fx_g) * (1.0 - fy_g)
            w01 = fx_g * (1.0 - fy_g)
            w10 = (1.0 - fx_g) * fy_g
            w11 = fx_g * fy_g
            v00 = ext_taps[(0, 0)]
            v01 = ext_taps[(0, 1)]
            v10 = ext_taps[(1, 0)]
            v11 = ext_taps[(1, 1)]
            v_all = (v00 & v01) & (v10 & v11)
            if min(w00, w01, w10, w11) >= 0.01 + 1e-6:
                val_sub = v_all
                if not bool(val_sub.any()):
                    return None
                part = None
                w_sum_g = None
            else:
                w_sum_g = (
                    v00.astype(np.float32) * np.float32(w00)
                    + v01.astype(np.float32) * np.float32(w01)
                    + v10.astype(np.float32) * np.float32(w10)
                    + v11.astype(np.float32) * np.float32(w11)
                )
                val_sub = w_sum_g > np.float32(0.99)
                if not bool(val_sub.any()):
                    return None
                part = val_sub & (~v_all)
            r00 = taps[(0, 0)]
            r01 = taps[(0, 1)]
            r10 = taps[(1, 0)]
            r11 = taps[(1, 1)]
            rgb_sub = (
                r00 * np.float32(w00)
                + r01 * np.float32(w01)
                + r10 * np.float32(w10)
                + r11 * np.float32(w11)
            )
            if part is not None and bool(part.any()):
                assert w_sum_g is not None
                r00_p = np.where(v00[part][:, None], r00[part], np.float32(0.0))
                r01_p = np.where(v01[part][:, None], r01[part], np.float32(0.0))
                r10_p = np.where(v10[part][:, None], r10[part], np.float32(0.0))
                r11_p = np.where(v11[part][:, None], r11[part], np.float32(0.0))
                p_num = (
                    r00_p * np.float32(w00)
                    + r01_p * np.float32(w01)
                    + r10_p * np.float32(w10)
                    + r11_p * np.float32(w11)
                )
                rgb_sub[part] = p_num / np.maximum(w_sum_g[part, None], np.float32(0.99))
        if not frame_is_u8:
            np.clip(rgb_sub, np.float32(0.0), np.float32(1.0), out=rgb_sub)
            val_sub = val_sub & np.all(np.isfinite(rgb_sub), axis=-1)
            if not bool(val_sub.any()):
                return None
        return (gy0, gy1, gx0, gx1, rgb_sub, val_sub)

    def _sample_frame_mosaic_strip(
        lt: int, ry0: int, ry1: int
    ) -> tuple[int, int, int, int, np.ndarray, np.ndarray] | None:
        """Full-resolution (stride=1) mosaic sampler restricted strictly to mosaic rows [ry0:ry1]."""
        sh_strip = ry1 - ry0
        if sh_strip <= 0:
            return None
        if not matte_ok_map.get(lt, False):
            return None
        y0_s = y0 + ry0
        cdx_lt = float(cdx_arr[lt])
        cdy_lt = float(cdy_arr[lt])
        if math.hypot(cdx_lt, cdy_lt) < 1e-3:
            ix0, iy0 = max(x0, 0), max(y0_s, 0)
            ix1, iy1 = min(x0 + rw, w), min(y0_s + sh_strip, h)
            if ix1 <= ix0 or iy1 <= iy0:
                return None
            ih, iw = iy1 - iy0, ix1 - ix0
            px0, py0 = ix0 - dil_pad, iy0 - dil_pad
            px1, py1 = ix1 + dil_pad, iy1 + dil_pad
            alpha_pad = _sample_matte_alpha_window(person_mattes[lt], px0, py0, px1, py1, h, w, skip_finite=True)
            if alpha_pad is None:
                return None
            fg_u8 = (alpha_pad > np.float32(0.02)).astype(np.uint8)
            dil_u8 = cv2.dilate(fg_u8, dil_kernel) if dil_kernel is not None else fg_u8
            dil_win = dil_u8[dil_pad : dil_pad + ih, dil_pad : dil_pad + iw] if dil_pad > 0 else dil_u8
            rgb_win = _frame_slice_to_f32(frames_shot[lt], iy0, iy1, ix0, ix1)
            ext_b = (dil_win == 0) if frame_is_u8 else ((dil_win == 0) & np.all(np.isfinite(rgb_win), axis=-1))
            if not bool(ext_b.any()):
                return None
            return (iy0 - y0_s, iy1 - y0_s, ix0 - x0, ix1 - x0, rgb_win, ext_b)

        fx0 = max(0, int(math.floor(float(x0) + cdx_lt)) - 2)
        fy0 = max(0, int(math.floor(float(y0_s) + cdy_lt)) - 2)
        fx1 = min(w, int(math.ceil(float(x0 + rw) + cdx_lt)) + 2)
        fy1 = min(h, int(math.ceil(float(y0_s + sh_strip) + cdy_lt)) + 2)
        if fx1 <= fx0 or fy1 <= fy0:
            return None
        fh_s, fw_s = fy1 - fy0, fx1 - fx0
        px0, py0 = fx0 - dil_pad, fy0 - dil_pad
        px1, py1 = fx1 + dil_pad, fy1 + dil_pad
        alpha_pad = _sample_matte_alpha_window(person_mattes[lt], px0, py0, px1, py1, h, w, skip_finite=True)
        if alpha_pad is None:
            return None
        fg_u8 = (alpha_pad > np.float32(0.02)).astype(np.uint8)
        dil_u8 = cv2.dilate(fg_u8, dil_kernel) if dil_kernel is not None else fg_u8
        dil_crop = dil_u8[dil_pad : dil_pad + fh_s, dil_pad : dil_pad + fw_s] if dil_pad > 0 else dil_u8
        rgb_src = _frame_slice_to_f32(frames_shot[lt], fy0, fy1, fx0, fx1)
        ext_src_b = (dil_crop == 0) if frame_is_u8 else ((dil_crop == 0) & np.all(np.isfinite(rgb_src), axis=-1))
        if not bool(ext_src_b.any()):
            return None
        shift_x0 = float(x0) + cdx_lt - float(fx0)
        shift_y0 = float(y0_s) + cdy_lt - float(fy0)
        shifted = _translate_bilinear_rgb_valid(
            rgb_src,
            ext_src_b,
            shift_x0,
            shift_y0,
            sh_strip,
            rw,
            valid_thresh=0.99,
            zero_invalid=False,
            clip_unit=(not frame_is_u8),
        )
        if shifted is None:
            return None
        my0, my1, mx0, mx1, rgb_clean, pure = shifted
        if not frame_is_u8:
            pure = pure & np.all(np.isfinite(rgb_clean), axis=-1)
        if not bool(pure.any()):
            return None
        return (my0, my1, mx0, mx1, rgb_clean, pure)

    samples_rgb: list[tuple[int, np.ndarray, np.ndarray]] = []
    # Collect strided mosaic-aligned RGB + valid mask for each usable frame
    for lt in usable:
        sampled = _sample_frame_mosaic(lt, s_exp)
        if sampled is None:
            continue
        gy0, gy1, gx0, gx1, rgb_sub, val_sub = sampled
        rgb_g = np.zeros((sh_s, sw_s, 3), dtype=np.float32)
        val_g = np.zeros((sh_s, sw_s), dtype=bool)
        rgb_g[gy0:gy1, gx0:gx1] = rgb_sub
        val_g[gy0:gy1, gx0:gx1] = val_sub
        samples_rgb.append((lt, rgb_g, val_g))

    gains: dict[int, float] = {lt: 1.0 for lt in usable}
    k = len(samples_rgb)
    if k < 2:
        return gains

    # Compute exact permutation-invariant per-pixel median reference across all k frames
    stack = np.full((k, sh_s, sw_s, 3), np.float32(2.0), dtype=np.float32)
    cnt_g = np.zeros((sh_s, sw_s), dtype=np.int32)
    for si, (_, rgb_g, val_g) in enumerate(samples_rgb):
        stack[si][val_g] = rgb_g[val_g]
        cnt_g += val_g.astype(np.int32)

    # Compute permutation-invariant median reference AND temporal std across all sufficiently observed pixels
    # (cnt_g >= max(2, ceil(0.5*k))) so partially occluded unchanging control strips are also visible to
    # degradation validation, while g_cand estimation strictly prefers all-k-frame pixels (zero moving-FG bias
    # on true global lighting fades!).
    ref_valid_gain = cnt_g == k
    if int(ref_valid_gain.sum()) < 32:
        ref_valid_gain = cnt_g >= max(2, int(math.ceil(0.85 * float(k))))
    if int(ref_valid_gain.sum()) < 32:
        ref_valid_gain = cnt_g >= 2
    if int(ref_valid_gain.sum()) < 32:
        return gains

    ref_valid_check = cnt_g >= max(2, int(math.ceil(0.50 * float(k))))
    ref_valid_union = ref_valid_gain | ref_valid_check
    n_rv = int(ref_valid_union.sum())
    vals = stack[:, ref_valid_union, :]  # (k, n_rv, 3)
    cnt_rv = cnt_g[ref_valid_union]      # (n_rv,)
    vals_t = np.transpose(vals, (1, 2, 0))  # (n_rv, 3, k)
    vals_t.sort(axis=2)
    hi_i = cnt_rv // 2
    lo_i = (cnt_rv - 1) // 2
    row_idx = np.arange(n_rv, dtype=np.intp)[:, None]
    ch_idx = np.arange(3, dtype=np.intp)[None, :]
    ref_rv = np.float32(0.5) * (vals_t[row_idx, ch_idx, lo_i[:, None]] + vals_t[row_idx, ch_idx, hi_i[:, None]])
    # Permutation-invariant temporal standard deviation across unclipped valid observations detects
    # genuinely static control pixels regardless of sample count k AND even when one RGB channel
    # is saturated (e.g. [1.0, 0.6, 0.5] still has usable G & B channels, while pure white [1, 1, 1] is excluded).
    valid_m = vals < np.float32(1.5)
    vals_z = np.where(valid_m, vals, np.float32(0.0))
    cnt_f = np.maximum(cnt_rv.astype(np.float32)[:, None], np.float32(1.0))
    mean_rv = np.sum(vals_z, axis=0) / cnt_f
    diff_rv = np.where(valid_m, vals - mean_rv[None, :, :], np.float32(0.0))
    var_rv = np.sum(diff_rv * diff_rv, axis=0) / cnt_f
    uc_ref_ch = ref_rv < np.float32(0.98)
    has_uc_ref = np.any(uc_ref_ch, axis=-1)
    var_uc = np.where(uc_ref_ch, var_rv, np.float32(0.0))
    std_rv = np.sqrt(np.maximum(np.max(var_uc, axis=-1), np.float32(0.0))).astype(np.float32, copy=False)
    ref_small = np.zeros((sh_s, sw_s, 3), dtype=np.float32)
    ref_small[ref_valid_union] = ref_rv
    static_ctrl_small = np.zeros((sh_s, sw_s), dtype=bool)
    static_ctrl_small[ref_valid_union] = (std_rv <= np.float32(0.022)) & has_uc_ref
    del stack, vals, vals_t, valid_m, vals_z, diff_rv, mean_rv, var_rv, var_uc, uc_ref_ch

    # Pass A: Estimate raw candidate global scalar gain per frame strictly against the order-independent
    # median reference (evaluating per-channel unclipped residuals so pure white highlights are ignored
    # while single-channel saturated colored strips still contribute their unclipped channels).
    cand_gains: list[float] = [1.0] * k
    for si, (lt, rgb_g, val_g) in enumerate(samples_rgb):
        ov = val_g & ref_valid_gain
        if int(ov.sum()) < 32:
            continue
        m_st = ref_small[ov]
        r_st = rgb_g[ov]
        l_m = m_st @ _LUMA_W
        l_r = r_st @ _LUMA_W
        bright = (l_m >= np.float32(0.04)) & (l_r >= np.float32(0.02))
        if int(bright.sum()) < 32:
            continue
        ratios = (l_m[bright] + np.float32(1e-4)) / (l_r[bright] + np.float32(1e-4))
        g_cand = float(np.median(ratios))
        if not math.isfinite(g_cand) or g_cand < 0.40 or g_cand > 2.50:
            continue
        if abs(g_cand - 1.0) <= 0.015:
            continue
        rel_dev = np.abs(ratios / np.float32(g_cand) - np.float32(1.0))
        if float(np.mean(rel_dev <= np.float32(0.12))) < 0.85:
            continue
        r_adj = np.clip(r_st * np.float32(g_cand), np.float32(0.0), np.float32(1.0))
        uc_ch = (m_st < np.float32(0.98)) & (r_st < np.float32(0.98))
        n_uc = np.sum(uc_ch, axis=-1)
        has_uc = n_uc > 0
        if int(has_uc.sum()) >= 32:
            uc_f = uc_ch[has_uc].astype(np.float32)
            den_u = n_uc[has_uc].astype(np.float32)
            pre_chk = np.sum(np.abs(r_st[has_uc] - m_st[has_uc]) * uc_f, axis=-1) / den_u
            post_chk = np.sum(np.abs(r_adj[has_uc] - m_st[has_uc]) * uc_f, axis=-1) / den_u
        else:
            pre_chk = np.mean(np.abs(r_st - m_st), axis=-1)
            post_chk = np.mean(np.abs(r_adj - m_st), axis=-1)
        pre_mae = float(np.mean(pre_chk))
        post_mae = float(np.mean(post_chk))
        pre_p95 = float(np.percentile(pre_chk, 95.0))
        post_p95 = float(np.percentile(post_chk, 95.0))
        degraded_frac = float(np.mean(post_chk > (pre_chk + np.float32(0.05))))
        if (
            post_mae < 0.035
            and post_mae < (pre_mae - 0.005)
            and post_p95 <= max(0.05, pre_p95)
            and degraded_frac <= 0.02
        ):
            cand_gains[si] = g_cand

    # Pass B: Guard partially occluded static control strips (100% permutation-invariant).
    # Count a pixel as static control for frame si ONLY if:
    #   1) it has at least one unclipped channel (< 0.98),
    #   2) it has low observed temporal std across unclipped channels (<= 0.022),
    #   3) the candidate gains of the frames that actually observed it predict a substantial
    #      brightness change (max_uc_ref * std(1/cand_gain) > max(0.015, 2.0 * std_obs)) so
    #      pixels observed only during dark + mid-level frames of a multi-level step are NEVER
    #      misclassified as static control while moderate (+10% / +-12%) static strips stay protected, AND
    #   4) it was also observed in at least one frame sj whose candidate gain differs by > 5%.
    q_inv_g_all = [int(round((1.0 / max(float(g), 1e-4)) * 4096.0)) for g in cand_gains]
    cand_b = (std_rv <= np.float32(0.022)) & has_uc_ref
    idx_cb = np.flatnonzero(cand_b)
    static_ctrl_small = np.zeros((sh_s, sw_s), dtype=bool)
    if idx_cb.size > 0:
        ref_cb = ref_rv[idx_cb]
        sum_pred_b = np.zeros((idx_cb.size, 3), dtype=np.uint64)
        sum_pred2_b = np.zeros((idx_cb.size, 3), dtype=np.uint64)
        for si, (_, _, val_g) in enumerate(samples_rgb):
            v = val_g[ref_valid_union][idx_cb]
            if not bool(v.any()):
                continue
            g_si = np.float32(cand_gains[si])
            pred = np.minimum(np.float32(1.0), ref_cb[v] / g_si)
            q_p = np.rint(pred * np.float32(4096.0)).astype(np.uint64)
            sum_pred_b[v] += q_p
            sum_pred2_b[v] += q_p * q_p
        cnt_cb = np.maximum(cnt_rv[idx_cb].astype(np.float64), 1.0)
        mean_pb = (sum_pred_b.astype(np.float64) * (1.0 / 4096.0)) / cnt_cb[:, None]
        ex2_pb = (sum_pred2_b.astype(np.float64) * (1.0 / (4096.0 * 4096.0))) / cnt_cb[:, None]
        var_pb = np.maximum(ex2_pb - mean_pb * mean_pb, 0.0)
        uc_cb = ref_cb < np.float32(0.98)
        exp_std_b = np.sqrt(np.max(np.where(uc_cb, var_pb, 0.0), axis=-1)).astype(np.float32)
        cond_cb = exp_std_b > np.maximum(np.float32(0.015), np.float32(2.0) * std_rv[idx_cb])
        if bool(cond_cb.any()):
            union_flat_idx = np.flatnonzero(ref_valid_union.ravel())
            static_ctrl_small.ravel()[union_flat_idx[idx_cb[cond_cb]]] = True

    for si, (lt, rgb_g, val_g) in enumerate(samples_rgb):
        g_cand = cand_gains[si]
        if abs(g_cand - 1.0) <= 0.015:
            continue
        other_side_obs = np.zeros((sh_s, sw_s), dtype=bool)
        for sj, (_, _, val_j) in enumerate(samples_rgb):
            if abs(cand_gains[sj] - g_cand) > 0.05:
                other_side_obs |= val_j
        ov_ctrl = val_g & ref_valid_check & static_ctrl_small & other_side_obs
        if int(ov_ctrl.sum()) >= 16:
            mc = ref_small[ov_ctrl]
            rc = rgb_g[ov_ctrl]
            rc_adj = np.clip(rc * np.float32(g_cand), np.float32(0.0), np.float32(1.0))
            uc_c = (mc < np.float32(0.98)) & (rc < np.float32(0.98))
            n_uc_c = np.sum(uc_c, axis=-1)
            has_uc_c = n_uc_c > 0
            if int(has_uc_c.sum()) >= 16:
                uc_cf = uc_c[has_uc_c].astype(np.float32)
                den_cf = n_uc_c[has_uc_c].astype(np.float32)
                rc_u = rc[has_uc_c]
                mc_u = mc[has_uc_c]
                rc_adj_u = rc_adj[has_uc_c]
                # Restrict denominator to informative static pixels (pre_c <= 0.035 AND expected gain
                # shift > 0.055) so neither low-signal dark regions (0.05 -> 0.07) nor midtone
                # proportional regions (0.15 -> 0.21) can dilute coherent static control strips.
                pre_c = np.sum(np.abs(rc_u - mc_u) * uc_cf, axis=-1) / den_cf
                exp_shift_c = np.sum(np.abs(rc_adj_u - rc_u) * uc_cf, axis=-1) / den_cf
                inf_c = (pre_c <= np.float32(0.035)) & (exp_shift_c > np.float32(0.055))
                if int(inf_c.sum()) >= 16:
                    post_c = np.sum(np.abs(rc_adj_u[inf_c] - mc_u[inf_c]) * uc_cf[inf_c], axis=-1) / den_cf[inf_c]
                    if float(np.mean(post_c > (pre_c[inf_c] + np.float32(0.05)))) > 0.10:
                        continue
        gains[lt] = g_cand

    # Pass C (tiled full-resolution static-control validation): when strided sampling (s_exp > 1)
    # proposed nontrivial gains, verify at FULL RESOLUTION (stride=1) in ~128K-pixel horizontal strips
    # (~6.5 MiB accumulators per strip; bounded strip scratch independent of frame count and mosaic height)
    # with 100% permutation-invariant fixed-point accumulators and exp_std > max(0.015, 2.0 * std_obs).
    # Zero overhead on normal constant-exposure shots!
    nontrivial_idx = [si for si, (lt, _, _) in enumerate(samples_rgb) if abs(gains[lt] - 1.0) > 0.015]
    if s_exp > 1 and nontrivial_idx:
        strip_h = max(1, min(rh, 131_072 // max(1, rw)))
        q_scale = np.float32(1024.0)
        sq_dtype = np.uint32 if k <= 2048 else np.uint64
        min_obs_c = max(2, int(math.ceil(0.50 * float(k))))
        inf_tot: dict[int, int] = {si: 0 for si in nontrivial_idx}
        deg_tot: dict[int, int] = {si: 0 for si in nontrivial_idx}

        for ry0 in range(0, rh, strip_h):
            ry1 = min(rh, ry0 + strip_h)
            ch_c = ry1 - ry0
            sum_q = np.zeros((ch_c, rw, 3), dtype=np.uint32)
            sum_q2 = np.zeros((ch_c, rw, 3), dtype=sq_dtype)
            sum_ig = np.zeros((ch_c, rw), dtype=np.uint64)
            sum_ig2 = np.zeros((ch_c, rw), dtype=np.uint64)
            cnt_c = np.zeros((ch_c, rw), dtype=np.int32)
            min_g_c = np.full((ch_c, rw), np.float32(1e9), dtype=np.float32)
            max_g_c = np.full((ch_c, rw), np.float32(-1e9), dtype=np.float32)
            obs_bits = np.zeros((ch_c, rw), dtype=np.uint64) if k <= 64 else None

            for si, (lt, _, _) in enumerate(samples_rgb):
                sampled_c = _sample_frame_mosaic_strip(lt, ry0, ry1)
                if sampled_c is None:
                    continue
                gy0, gy1, gx0, gx1, rgb_sub, val_sub = sampled_c
                idx_v = np.flatnonzero(val_sub)
                if idx_v.size == 0:
                    continue
                rgb_flat = rgb_sub.reshape(-1, 3)[idx_v]
                q_v = np.rint(np.clip(rgb_flat, np.float32(0.0), np.float32(1.0)) * q_scale).astype(sq_dtype)
                if gy0 == 0 and gy1 == ch_c and gx0 == 0 and gx1 == rw:
                    sum_q.reshape(-1, 3)[idx_v] += q_v.astype(np.uint32, copy=False)
                    sum_q2.reshape(-1, 3)[idx_v] += q_v * q_v
                    qig = np.uint64(q_inv_g_all[si])
                    sum_ig.ravel()[idx_v] += qig
                    sum_ig2.ravel()[idx_v] += qig * qig
                    cnt_c.ravel()[idx_v] += np.int32(1)
                    if obs_bits is not None:
                        obs_bits.ravel()[idx_v] |= np.uint64(1) << np.uint64(si)
                    g_si = np.float32(cand_gains[si])
                    mg_r = min_g_c.ravel()
                    mg_r[idx_v] = np.minimum(mg_r[idx_v], g_si)
                    xg_r = max_g_c.ravel()
                    xg_r[idx_v] = np.maximum(xg_r[idx_v], g_si)
                else:
                    ys_v, xs_v = np.divmod(idx_v, gx1 - gx0)
                    ys_v += gy0
                    xs_v += gx0
                    sum_q[ys_v, xs_v] += q_v.astype(np.uint32, copy=False)
                    sum_q2[ys_v, xs_v] += q_v * q_v
                    qig = np.uint64(q_inv_g_all[si])
                    sum_ig[ys_v, xs_v] += qig
                    sum_ig2[ys_v, xs_v] += qig * qig
                    cnt_c[ys_v, xs_v] += np.int32(1)
                    if obs_bits is not None:
                        obs_bits[ys_v, xs_v] |= np.uint64(1) << np.uint64(si)
                    g_si = np.float32(cand_gains[si])
                    min_g_c[ys_v, xs_v] = np.minimum(min_g_c[ys_v, xs_v], g_si)
                    max_g_c[ys_v, xs_v] = np.maximum(max_g_c[ys_v, xs_v], g_si)

            ref_chk_c = cnt_c >= min_obs_c
            static_ctrl_c = np.zeros((ch_c, rw), dtype=bool)
            mean_c = np.zeros((ch_c, rw, 3), dtype=np.float32)
            idx_chk = np.flatnonzero(ref_chk_c)
            if idx_chk.size > 0:
                inv_cnt64 = 1.0 / cnt_c.ravel()[idx_chk].astype(np.float64)
                m_rv64 = sum_q.reshape(-1, 3)[idx_chk].astype(np.float64)
                m_rv64 *= 1.0 / 1024.0
                m_rv64 *= inv_cnt64[:, None]
                m_rv = m_rv64.astype(np.float32)
                ex2_rv64 = sum_q2.reshape(-1, 3)[idx_chk].astype(np.float64)
                ex2_rv64 *= 1.0 / (1024.0 * 1024.0)
                ex2_rv64 *= inv_cnt64[:, None]
                np.square(m_rv64, out=m_rv64)
                ex2_rv64 -= m_rv64
                np.maximum(ex2_rv64, 0.0, out=ex2_rv64)
                del m_rv64
                uc_ref_rv = m_rv < np.float32(0.98)
                has_uc_rv = np.any(uc_ref_rv, axis=-1)
                np.multiply(ex2_rv64, uc_ref_rv, out=ex2_rv64)
                std_rv_c = np.sqrt(np.max(ex2_rv64, axis=-1)).astype(np.float32)
                del ex2_rv64

                mean_ig_rv = sum_ig.ravel()[idx_chk].astype(np.float64)
                mean_ig_rv *= 1.0 / 4096.0
                mean_ig_rv *= inv_cnt64
                ex2_ig_rv = sum_ig2.ravel()[idx_chk].astype(np.float64)
                ex2_ig_rv *= 1.0 / (4096.0 * 4096.0)
                ex2_ig_rv *= inv_cnt64
                tmp_ig = mean_ig_rv * mean_ig_rv
                ex2_ig_rv -= tmp_ig
                np.maximum(ex2_ig_rv, 0.0, out=ex2_ig_rv)
                del tmp_ig
                std_ig_rv = np.sqrt(ex2_ig_rv).astype(np.float32)
                max_uc_rv = np.max(np.where(uc_ref_rv, m_rv, np.float32(0.0)), axis=-1)
                exp_std_rv = max_uc_rv * std_ig_rv

                mean_c.reshape(-1, 3)[idx_chk] = m_rv
                static_ctrl_c.ravel()[idx_chk] = (
                    (std_rv_c <= np.float32(0.022))
                    & has_uc_rv
                    & (exp_std_rv > np.maximum(np.float32(0.015), np.float32(2.0) * std_rv_c))
                )
                cand_clip = (
                    (std_rv_c <= np.float32(0.022))
                    & has_uc_rv
                    & (exp_std_rv > np.maximum(np.float32(0.015), np.float32(2.0) * std_rv_c))
                    & (max_uc_rv >= min_g_c.ravel()[idx_chk] - np.float32(1e-4))
                )
                if bool(cand_clip.any()):
                    idx_cc = idx_chk[cand_clip]
                    ref_cc = m_rv[cand_clip]
                    n_cc = idx_cc.size
                    sum_pred_c = np.zeros((n_cc, 3), dtype=np.uint64)
                    sum_pred2_c = np.zeros((n_cc, 3), dtype=np.uint64)
                    if obs_bits is not None:
                        ob_cc = obs_bits.ravel()[idx_cc]
                        for si in range(k):
                            v = ((ob_cc >> np.uint64(si)) & np.uint64(1)) != 0
                            if not bool(v.any()):
                                continue
                            g_si = np.float32(cand_gains[si])
                            pred = np.minimum(np.float32(1.0), ref_cc[v] / g_si)
                            q_p = np.rint(pred * np.float32(4096.0)).astype(np.uint64)
                            sum_pred_c[v] += q_p
                            sum_pred2_c[v] += q_p * q_p
                    else:
                        ys_cc, xs_cc = np.divmod(idx_cc, rw)
                        for si, (lt_c, _, _) in enumerate(samples_rgb):
                            sampled_r = _sample_frame_mosaic_strip(lt_c, ry0, ry1)
                            if sampled_r is None:
                                continue
                            gy0_r, gy1_r, gx0_r, gx1_r, _rgb_r, val_r = sampled_r
                            ry_rel = ys_cc - gy0_r
                            rx_rel = xs_cc - gx0_r
                            inb = (
                                (ry_rel >= 0)
                                & (ry_rel < val_r.shape[0])
                                & (rx_rel >= 0)
                                & (rx_rel < val_r.shape[1])
                            )
                            v = np.zeros(n_cc, dtype=bool)
                            if bool(inb.any()):
                                v[inb] = val_r[ry_rel[inb], rx_rel[inb]]
                            if not bool(v.any()):
                                continue
                            g_si = np.float32(cand_gains[si])
                            pred = np.minimum(np.float32(1.0), ref_cc[v] / g_si)
                            q_p = np.rint(pred * np.float32(4096.0)).astype(np.uint64)
                            sum_pred_c[v] += q_p
                            sum_pred2_c[v] += q_p * q_p
                    cnt_cc = np.maximum(cnt_c.ravel()[idx_cc].astype(np.float64), 1.0)
                    mean_pc = (sum_pred_c.astype(np.float64) * (1.0 / 4096.0)) / cnt_cc[:, None]
                    ex2_pc = (sum_pred2_c.astype(np.float64) * (1.0 / (4096.0 * 4096.0))) / cnt_cc[:, None]
                    var_pc = np.maximum(ex2_pc - mean_pc * mean_pc, 0.0)
                    uc_cc = ref_cc < np.float32(0.98)
                    exp_exact = np.sqrt(np.max(np.where(uc_cc, var_pc, 0.0), axis=-1)).astype(np.float32)
                    static_ctrl_c.ravel()[idx_cc] = exp_exact > np.maximum(
                        np.float32(0.015), np.float32(2.0) * std_rv_c[cand_clip]
                    )
                    del idx_cc, ref_cc, sum_pred_c, sum_pred2_c, cnt_cc, mean_pc, ex2_pc, var_pc, uc_cc, exp_exact
                del (
                    inv_cnt64,
                    m_rv,
                    uc_ref_rv,
                    has_uc_rv,
                    std_rv_c,
                    mean_ig_rv,
                    ex2_ig_rv,
                    std_ig_rv,
                    max_uc_rv,
                    exp_std_rv,
                    cand_clip,
                )
            del sum_q, sum_q2, sum_ig, sum_ig2, cnt_c, obs_bits

            if bool(static_ctrl_c.any()):
                for si in nontrivial_idx:
                    lt = samples_rgb[si][0]
                    g_cand = gains[lt]
                    sampled_c = _sample_frame_mosaic_strip(lt, ry0, ry1)
                    if sampled_c is None:
                        continue
                    gy0, gy1, gx0, gx1, rgb_sub, val_sub = sampled_c
                    g_c32 = np.float32(g_cand)
                    other_side_c = (np.abs(max_g_c[gy0:gy1, gx0:gx1] - g_c32) > np.float32(0.05)) | (
                        np.abs(min_g_c[gy0:gy1, gx0:gx1] - g_c32) > np.float32(0.05)
                    )
                    ov_ctrl_c = val_sub & static_ctrl_c[gy0:gy1, gx0:gx1] & other_side_c
                    idx_o = np.flatnonzero(ov_ctrl_c)
                    if idx_o.size == 0:
                        continue
                    ys_o, xs_o = np.divmod(idx_o, gx1 - gx0)
                    mc = mean_c[gy0 + ys_o, gx0 + xs_o]
                    rc = rgb_sub.reshape(-1, 3)[idx_o]
                    rc_adj = np.clip(rc * g_c32, np.float32(0.0), np.float32(1.0))
                    uc_c = (mc < np.float32(0.98)) & (rc < np.float32(0.98))
                    n_uc_c = np.sum(uc_c, axis=-1)
                    has_uc_c = n_uc_c > 0
                    if not bool(has_uc_c.any()):
                        continue
                    uc_cf = uc_c[has_uc_c].astype(np.float32)
                    den_cf = n_uc_c[has_uc_c].astype(np.float32)
                    rc_u = rc[has_uc_c]
                    mc_u = mc[has_uc_c]
                    rc_adj_u = rc_adj[has_uc_c]
                    pre_c = np.sum(np.abs(rc_u - mc_u) * uc_cf, axis=-1) / den_cf
                    exp_shift_c = np.sum(np.abs(rc_adj_u - rc_u) * uc_cf, axis=-1) / den_cf
                    inf_c = (pre_c <= np.float32(0.035)) & (exp_shift_c > np.float32(0.055))
                    n_inf = int(inf_c.sum())
                    if n_inf > 0:
                        post_c = (
                            np.sum(np.abs(rc_adj_u[inf_c] - mc_u[inf_c]) * uc_cf[inf_c], axis=-1) / den_cf[inf_c]
                        )
                        inf_tot[si] += n_inf
                        deg_tot[si] += int(np.sum(post_c > (pre_c[inf_c] + np.float32(0.05))))
                    del idx_o, ys_o, xs_o, mc, rc, rc_adj, uc_c, n_uc_c, has_uc_c, uc_cf, den_cf, rc_u, mc_u, rc_adj_u
                    del pre_c, exp_shift_c, inf_c
                sampled_c = None
                idx_o = ys_o = xs_o = mc = rc = rc_adj = None
                uc_c = uc_cf = rc_u = mc_u = rc_adj_u = None
                pre_c = exp_shift_c = inf_c = post_c = None
            del mean_c, min_g_c, max_g_c, static_ctrl_c, idx_chk, ref_chk_c

        for si in nontrivial_idx:
            if inf_tot[si] >= 16 and (float(deg_tot[si]) / float(inf_tot[si])) > 0.10:
                gains[samples_rgb[si][0]] = 1.0
    return gains


def _welford_accumulate(
    mean_sub: np.ndarray,
    m2_sub: np.ndarray,
    cnt_sub: np.ndarray,
    rgb_cur: np.ndarray,
    upd_mask: np.ndarray,
) -> None:
    """In-place cache-blocked exact unweighted ordinary Welford accumulation (100% order-independent)."""
    sh, sw = cnt_sub.shape
    if sh <= 0 or sw <= 0:
        return
    # Process in ~128K-pixel horizontal strips (~1.5 MiB float32 RGB) for L3 cache locality & < 5 MiB scratch.
    strip_h = max(1, min(sh, 131072 // max(1, sw)))
    zero32 = np.float32(0.0)
    use_u8 = cnt_sub.dtype == np.uint8
    max_c = np.uint8(255) if use_u8 else np.uint16(65535)
    one_c = np.uint8(1) if use_u8 else np.uint16(1)
    for y0 in range(0, sh, strip_h):
        y1 = min(sh, y0 + strip_h)
        c_s = cnt_sub[y0:y1]
        upd = upd_mask[y0:y1] & (c_s < max_c)
        if not bool(upd.any()):
            continue
        m_s = mean_sub[y0:y1]
        m2_s = m2_sub[y0:y1]
        r_s = rgb_cur[y0:y1]
        if bool(upd.all()):
            c_s += one_c
            delta = r_s - m_s
            if use_u8:
                inv_c = _INV_CNT_LUT[c_s]
                m2_fac = _M2_FAC_LUT[c_s]
            else:
                cf = np.maximum(c_s.astype(np.float32), np.float32(1.0))
                inv_c = np.float32(1.0) / cf
                m2_fac = (cf - np.float32(1.0)) * inv_c
            m_s += delta * inv_c[..., None]
            delta *= delta
            delta *= m2_fac[..., None]
            m2_s += delta
        else:
            c_s += upd.astype(c_s.dtype)
            delta = np.where(upd[..., None], r_s - m_s, zero32)
            if use_u8:
                inv_c = _INV_CNT_LUT[c_s]
                m2_fac = _M2_FAC_LUT[c_s]
            else:
                cf = np.maximum(c_s.astype(np.float32), np.float32(1.0))
                inv_c = np.where(c_s > 0, np.float32(1.0) / cf, zero32)
                m2_fac = np.where(c_s > 0, (cf - np.float32(1.0)) * inv_c, zero32)
            m_s += delta * inv_c[..., None]
            delta *= delta
            delta *= m2_fac[..., None]
            m2_s += delta


@dataclass
class _SampledFrameMeta:
    """Lightweight per-frame metadata recorded in Pass 1 for bounded-memory Pass-2 tiled robust color."""

    lt: int
    is_static: bool
    g_apply: float
    my0: int
    my1: int
    mx0: int
    mx1: int
    src_y0: int
    src_x0: int
    ix0: int
    iy0: int
    fx: float
    fy: float
    fg_bbox: tuple[int, int, int, int] | None
    fg_packed: np.ndarray | None
    recompute_mask: bool


def _pack_fg_mask(
    dil_mask: np.ndarray,
    budget_remaining: int,
) -> tuple[tuple[int, int, int, int] | None, np.ndarray | None, bool, int]:
    """Pack tight bounding box of dilated foreground (dil_mask > 0) into 1-bit row-packed uint8."""
    fg_b = dil_mask > 0
    rows = np.any(fg_b, axis=1)
    if not bool(rows.any()):
        return (None, None, False, 0)
    sh = int(fg_b.shape[0])
    ry0 = int(np.argmax(rows))
    ry1 = sh - int(np.argmax(rows[::-1]))
    cols = np.any(fg_b[ry0:ry1], axis=0)
    sw = int(fg_b.shape[1])
    rx0 = int(np.argmax(cols))
    rx1 = sw - int(np.argmax(cols[::-1]))
    bh = ry1 - ry0
    bw = rx1 - rx0
    n_bytes = bh * ((bw + 7) // 8)
    if n_bytes > budget_remaining:
        return ((ry0, ry1, rx0, rx1), None, True, 0)
    packed = np.packbits(fg_b[ry0:ry1, rx0:rx1], axis=1)
    return ((ry0, ry1, rx0, rx1), packed, False, int(packed.nbytes))


def _extract_ext_window(
    meta: _SampledFrameMeta,
    qy0: int,
    qy1: int,
    qx0: int,
    qx1: int,
    person_matte: Any,
    frame_h: int,
    frame_w: int,
    dil_kernel: np.ndarray | None,
    dil_pad: int,
) -> np.ndarray | None:
    """Return boolean exterior mask (dil == 0) on source-crop window [qy0:qy1, qx0:qx1]."""
    qh, qw = qy1 - qy0, qx1 - qx0
    if qh <= 0 or qw <= 0:
        return None
    if meta.fg_bbox is None:
        return np.ones((qh, qw), dtype=bool)
    ry0, ry1, rx0, rx1 = meta.fg_bbox
    iy0, iy1 = max(qy0, ry0), min(qy1, ry1)
    ix0, ix1 = max(qx0, rx0), min(qx1, rx1)
    if iy1 <= iy0 or ix1 <= ix0:
        return np.ones((qh, qw), dtype=bool)

    if not meta.recompute_mask and meta.fg_packed is not None:
        c0 = ix0 - rx0
        c1 = ix1 - rx0
        b0 = c0 // 8
        b1 = (c1 + 7) // 8
        bits = np.unpackbits(meta.fg_packed[iy0 - ry0 : iy1 - ry0, b0:b1], axis=1)
        fg_sub = bits[:, (c0 - b0 * 8) : (c1 - b0 * 8)].astype(bool, copy=False)
        if iy0 == qy0 and iy1 == qy1 and ix0 == qx0 and ix1 == qx1:
            return ~fg_sub
        ext = np.ones((qh, qw), dtype=bool)
        ext[iy0 - qy0 : iy1 - qy0, ix0 - qx0 : ix1 - qx0] = ~fg_sub
        return ext

    fy0 = meta.src_y0 + qy0
    fx0 = meta.src_x0 + qx0
    fy1 = meta.src_y0 + qy1
    fx1 = meta.src_x0 + qx1
    alpha_pad = _sample_matte_alpha_window(
        person_matte,
        fx0 - dil_pad,
        fy0 - dil_pad,
        fx1 + dil_pad,
        fy1 + dil_pad,
        frame_h,
        frame_w,
    )
    if alpha_pad is None:
        return None
    fg_u8 = (alpha_pad > np.float32(0.02)).astype(np.uint8)
    dil_u8 = cv2.dilate(fg_u8, dil_kernel) if dil_kernel is not None else fg_u8
    dil_win = dil_u8[dil_pad : dil_pad + qh, dil_pad : dil_pad + qw] if dil_pad > 0 else dil_u8
    return dil_win == 0


def build_shot_clean_plate(
    frames_shot: np.ndarray,
    person_mattes: list[Any],
    *,
    cam_cum_dx: np.ndarray | None = None,
    cam_cum_dy: np.ndarray | None = None,
    valid_frames: np.ndarray | list[bool] | None = None,
    roi_xyxy: tuple[int, int, int, int] | None = None,
    sample_stride: int = 1,
    dilate_px: int | None = None,
    max_samples: int = 24,
    max_std: float = 0.08,
) -> ShotCleanPlate | None:
    """Build a compact ROI-cropped Tier-1 temporal clean plate from exterior pixels across a shot."""
    if frames_shot is None or not isinstance(frames_shot, np.ndarray) or frames_shot.ndim != 4:
        return None
    n, h, w, c = frames_shot.shape
    if n < 2 or h <= 0 or w <= 0 or c < 3 or not person_mattes:
        return None

    frame_is_u8 = frames_shot.dtype == np.uint8

    def _norm_cam(arr: np.ndarray | None) -> np.ndarray:
        if arr is None:
            return np.zeros(n, dtype=np.float32)
        a = np.asarray(arr, dtype=np.float32).ravel()
        if a.size == n:
            return a.copy()
        out = np.zeros(n, dtype=np.float32)
        if a.size > 0:
            m_len = min(n, a.size)
            out[:m_len] = a[:m_len]
            if m_len < n:
                out[m_len:] = a[-1]
        return out

    cdx_arr = _norm_cam(cam_cum_dx)
    cdy_arr = _norm_cam(cam_cum_dy)
    cam_finite = np.isfinite(cdx_arr) & np.isfinite(cdy_arr)
    if not bool(cam_finite.any()):
        return None

    if valid_frames is not None:
        vf_raw = np.asarray(valid_frames, dtype=bool).ravel()
        vf_arr = np.zeros(n, dtype=bool)
        m_vf = min(n, vf_raw.size)
        if m_vf > 0:
            vf_arr[:m_vf] = vf_raw[:m_vf]
    else:
        vf_arr = np.ones(n, dtype=bool)

    n_mattes = len(person_mattes)
    max_valid_n = min(n, n_mattes)
    frame_ok = [
        bool(vf_arr[lt]) and bool(cam_finite[lt]) and _is_valid_matte_entry(person_mattes[lt], h, w)
        for lt in range(max_valid_n)
    ]

    max_s = max(2, int(max_samples))
    stride = max(1, int(sample_stride), int(math.ceil(float(n) / float(max_s))))
    cand_indices = list(range(0, n, stride))
    if cand_indices and cand_indices[-1] != n - 1:
        if len(cand_indices) < max_s:
            cand_indices.append(n - 1)
        else:
            cand_indices[-1] = n - 1

    usable = [lt for lt in cand_indices if lt < max_valid_n and frame_ok[lt]]
    if not usable:
        all_usable = [lt for lt in range(max_valid_n) if frame_ok[lt]]
        if not all_usable:
            return None
        step_u = max(1, int(math.ceil(float(len(all_usable)) / float(max_s))))
        usable = all_usable[::step_u]
        if usable[-1] != all_usable[-1] and len(usable) < max_s:
            usable.append(all_usable[-1])

    u_dx = cdx_arr[usable]
    u_dy = cdy_arr[usable]
    finite_dx = cdx_arr[cam_finite]
    finite_dy = cdy_arr[cam_finite]

    # Exact union of all usable frames in frame-0 reference coordinates (may extend < 0 or > w/h!)
    union_x0 = int(math.floor(-float(u_dx.max())))
    union_y0 = int(math.floor(-float(u_dy.max())))
    union_x1 = int(math.ceil(float(w) - float(u_dx.min())))
    union_y1 = int(math.ceil(float(h) - float(u_dy.min())))

    if roi_xyxy is not None:
        rx0 = max(0, min(w, int(roi_xyxy[0])))
        ry0 = max(0, min(h, int(roi_xyxy[1])))
        rx1 = max(rx0, min(w, int(roi_xyxy[2])))
        ry1 = max(ry0, min(h, int(roi_xyxy[3])))
        if rx1 <= rx0 or ry1 <= ry0:
            return None
        ref_x0 = int(math.floor(float(rx0) - float(finite_dx.max())))
        ref_y0 = int(math.floor(float(ry0) - float(finite_dy.max())))
        ref_x1 = int(math.ceil(float(rx1) - float(finite_dx.min())))
        ref_y1 = int(math.ceil(float(ry1) - float(finite_dy.min())))
    else:
        ux0, uy0, ux1, uy1 = math.inf, math.inf, -math.inf, -math.inf
        found_bb = False
        for lt in usable:
            bb = _matte_bbox_xyxy(person_mattes[lt], h, w)
            if bb is None:
                continue
            cdx_lt = float(cdx_arr[lt])
            cdy_lt = float(cdy_arr[lt])
            ux0 = min(ux0, float(bb[0]) - cdx_lt)
            uy0 = min(uy0, float(bb[1]) - cdy_lt)
            ux1 = max(ux1, float(bb[2]) - cdx_lt)
            uy1 = max(uy1, float(bb[3]) - cdy_lt)
            found_bb = True
        if not found_bb:
            return None
        pad = 32
        ref_x0 = int(math.floor(ux0)) - pad
        ref_y0 = int(math.floor(uy0)) - pad
        ref_x1 = int(math.ceil(ux1)) + pad
        ref_y1 = int(math.ceil(uy1)) + pad

    # Intersect with actual usable frame coverage (never clamps to frame-0 [0..w, 0..h]!)
    ref_x0 = max(ref_x0, union_x0)
    ref_y0 = max(ref_y0, union_y0)
    ref_x1 = min(ref_x1, union_x1)
    ref_y1 = min(ref_y1, union_y1)

    # Sane memory cap: <= 2.5x frame dimensions AND <= +2048 px padding per axis (prevents whip-pan OOM)
    max_mosaic_w = max(w, min(int(math.ceil(2.5 * float(w))), w + 2048))
    max_mosaic_h = max(h, min(int(math.ceil(2.5 * float(h))), h + 2048))
    if (ref_x1 - ref_x0) > max_mosaic_w:
        cx_cap = (ref_x0 + ref_x1) // 2
        ref_x0 = cx_cap - (max_mosaic_w // 2)
        ref_x1 = ref_x0 + max_mosaic_w
    if (ref_y1 - ref_y0) > max_mosaic_h:
        cy_cap = (ref_y0 + ref_y1) // 2
        ref_y0 = cy_cap - (max_mosaic_h // 2)
        ref_y1 = ref_y0 + max_mosaic_h

    mw_cur = ref_x1 - ref_x0
    mh_cur = ref_y1 - ref_y0
    max_pixels = 16_000_000
    if mw_cur > 0 and mh_cur > 0 and (mw_cur * mh_cur) > max_pixels:
        sc_cap = math.sqrt(float(max_pixels) / float(mw_cur * mh_cur))
        new_w = max(2, int(math.floor(mw_cur * sc_cap)))
        new_h = max(2, int(math.floor(mh_cur * sc_cap)))
        cx_cap = (ref_x0 + ref_x1) // 2
        cy_cap = (ref_y0 + ref_y1) // 2
        ref_x0 = cx_cap - (new_w // 2)
        ref_x1 = ref_x0 + new_w
        ref_y0 = cy_cap - (new_h // 2)
        ref_y1 = ref_y0 + new_h

    x0, y0, x1, y1 = ref_x0, ref_y0, ref_x1, ref_y1
    rh, rw = y1 - y0, x1 - x0
    if rh < 2 or rw < 2:
        return None

    # Scale-aware default dilate_px (at 720p -> 15 px, scales cleanly to 384p..4K)
    if dilate_px is None:
        dil_k = max(5, min(25, int(round(15.0 * float(min(h, w)) / 720.0)))) | 1
    else:
        dil_k = max(1, int(dilate_px))
    dil_kernel = _ellipse_kernel(dil_k) if dil_k > 1 else None
    dil_pad = (dil_k // 2) + 2 if dil_k > 1 else 0

    # Pre-pass: 100% order-independent per-frame global exposure gains against strided median reference.
    frame_gains = _estimate_order_independent_frame_gains(
        frames_shot,
        person_mattes,
        usable,
        cdx_arr,
        cdy_arr,
        x0,
        y0,
        rh,
        rw,
        h,
        w,
        dil_kernel,
        dil_pad,
        frame_is_u8,
    )

    # Pass 1: Exact order-independent unweighted Welford (zero seed/robust full-mosaic buffers!)
    bg_mean = np.zeros((rh, rw, 3), dtype=np.float32)
    bg_m2 = np.zeros((rh, rw, 3), dtype=np.float32)
    cnt_dtype = np.uint8 if len(usable) <= 255 else np.uint16
    bg_cnt = np.zeros((rh, rw), dtype=cnt_dtype)
    sampled_entries: list[_SampledFrameMeta] = []
    mask_cache_budget = 4 * 1024 * 1024  # <= 4 MiB hard cap across all bitpacked foreground masks

    for lt in usable:
        cdx_lt = float(cdx_arr[lt])
        cdy_lt = float(cdy_arr[lt])
        g_apply = float(frame_gains.get(lt, 1.0))
        if math.hypot(cdx_lt, cdy_lt) < 1e-3:
            ix0, iy0 = max(x0, 0), max(y0, 0)
            ix1, iy1 = min(x1, w), min(y1, h)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            ih, iw = iy1 - iy0, ix1 - ix0
            px0, py0 = ix0 - dil_pad, iy0 - dil_pad
            px1, py1 = ix1 + dil_pad, iy1 + dil_pad
            alpha_pad = _sample_matte_alpha_window(person_mattes[lt], px0, py0, px1, py1, h, w)
            if alpha_pad is None:
                continue
            fg_u8 = (alpha_pad > np.float32(0.02)).astype(np.uint8)
            dil_u8 = cv2.dilate(fg_u8, dil_kernel) if dil_kernel is not None else fg_u8
            dil_win = dil_u8[dil_pad : dil_pad + ih, dil_pad : dil_pad + iw] if dil_pad > 0 else dil_u8
            rgb_win = _frame_slice_to_f32(frames_shot[lt], iy0, iy1, ix0, ix1)
            ext_b = (dil_win == 0) if frame_is_u8 else ((dil_win == 0) & np.all(np.isfinite(rgb_win), axis=-1))
            if not bool(ext_b.any()):
                continue
            my0, my1 = iy0 - y0, iy1 - y0
            mx0, mx1 = ix0 - x0, ix1 - x0
            rgb_in = (
                np.clip(rgb_win * np.float32(g_apply), np.float32(0.0), np.float32(1.0))
                if abs(g_apply - 1.0) > 1e-4
                else rgb_win
            )
            _welford_accumulate(
                bg_mean[my0:my1, mx0:mx1],
                bg_m2[my0:my1, mx0:mx1],
                bg_cnt[my0:my1, mx0:mx1],
                rgb_in,
                ext_b,
            )
            fg_bbox, fg_packed, recomp, used_b = _pack_fg_mask(dil_win, mask_cache_budget)
            mask_cache_budget = max(0, mask_cache_budget - used_b)
            sampled_entries.append(
                _SampledFrameMeta(
                    lt=lt,
                    is_static=True,
                    g_apply=float(g_apply),
                    my0=my0,
                    my1=my1,
                    mx0=mx0,
                    mx1=mx1,
                    src_y0=iy0,
                    src_x0=ix0,
                    ix0=0,
                    iy0=0,
                    fx=0.0,
                    fy=0.0,
                    fg_bbox=fg_bbox,
                    fg_packed=fg_packed,
                    recompute_mask=recomp,
                )
            )
        else:
            fx0 = max(0, int(math.floor(float(x0) + cdx_lt)) - 2)
            fy0 = max(0, int(math.floor(float(y0) + cdy_lt)) - 2)
            fx1 = min(w, int(math.ceil(float(x1) + cdx_lt)) + 2)
            fy1 = min(h, int(math.ceil(float(y1) + cdy_lt)) + 2)
            if fx1 <= fx0 or fy1 <= fy0:
                continue
            fh_s, fw_s = fy1 - fy0, fx1 - fx0
            px0, py0 = fx0 - dil_pad, fy0 - dil_pad
            px1, py1 = fx1 + dil_pad, fy1 + dil_pad
            alpha_pad = _sample_matte_alpha_window(person_mattes[lt], px0, py0, px1, py1, h, w)
            if alpha_pad is None:
                continue
            fg_u8 = (alpha_pad > np.float32(0.02)).astype(np.uint8)
            dil_u8 = cv2.dilate(fg_u8, dil_kernel) if dil_kernel is not None else fg_u8
            dil_crop = dil_u8[dil_pad : dil_pad + fh_s, dil_pad : dil_pad + fw_s] if dil_pad > 0 else dil_u8
            rgb_src = _frame_slice_to_f32(frames_shot[lt], fy0, fy1, fx0, fx1)
            ext_src_b = (dil_crop == 0) if frame_is_u8 else ((dil_crop == 0) & np.all(np.isfinite(rgb_src), axis=-1))
            if not bool(ext_src_b.any()):
                continue

            # Pure-translation 4-tap bilinear slice shift from source crop into mosaic [y0:y1, x0:x1]
            # src_x = (x0 + k) + cdx_lt - fx0
            shift_x0 = float(x0) + cdx_lt - float(fx0)
            shift_y0 = float(y0) + cdy_lt - float(fy0)
            shifted = _translate_bilinear_rgb_valid(
                rgb_src,
                ext_src_b,
                shift_x0,
                shift_y0,
                rh,
                rw,
                valid_thresh=0.99,
                zero_invalid=False,
                clip_unit=(not frame_is_u8),
            )
            if shifted is None:
                continue
            my0, my1, mx0, mx1, rgb_clean, pure = shifted
            if not frame_is_u8:
                pure = pure & np.all(np.isfinite(rgb_clean), axis=-1)
                if not bool(pure.any()):
                    continue
            rgb_in = (
                np.clip(rgb_clean * np.float32(g_apply), np.float32(0.0), np.float32(1.0))
                if abs(g_apply - 1.0) > 1e-4
                else rgb_clean
            )
            _welford_accumulate(
                bg_mean[my0:my1, mx0:mx1],
                bg_m2[my0:my1, mx0:mx1],
                bg_cnt[my0:my1, mx0:mx1],
                rgb_in,
                pure,
            )
            ix0_s, fx_s = _snap_shift(shift_x0)
            iy0_s, fy_s = _snap_shift(shift_y0)
            fg_bbox, fg_packed, recomp, used_b = _pack_fg_mask(dil_crop, mask_cache_budget)
            mask_cache_budget = max(0, mask_cache_budget - used_b)
            sampled_entries.append(
                _SampledFrameMeta(
                    lt=lt,
                    is_static=False,
                    g_apply=float(g_apply),
                    my0=my0,
                    my1=my1,
                    mx0=mx0,
                    mx1=mx1,
                    src_y0=fy0,
                    src_x0=fx0,
                    ix0=ix0_s,
                    iy0=iy0_s,
                    fx=fx_s,
                    fy=fy_s,
                    fg_bbox=fg_bbox,
                    fg_packed=fg_packed,
                    recompute_mask=recomp,
                )
            )

    has_obs = bg_cnt >= 1
    if not bool(has_obs.any()):
        return None
    multi_obs = bg_cnt >= 2
    rms_std = np.zeros((rh, rw), dtype=np.float32)
    if bool(multi_obs.any()):
        # Exact unweighted Bessel-corrected (n - 1) sample variance computed in bounded strips (zero full-mosaic copy)
        std_strip_h = max(1, min(rh, 131072 // max(1, rw)))
        use_u8_cnt = bg_cnt.dtype == np.uint8
        for sy0 in range(0, rh, std_strip_h):
            sy1 = min(rh, sy0 + std_strip_h)
            c_st = bg_cnt[sy0:sy1]
            if not bool((c_st >= 2).any()):
                continue
            m2_sum = np.maximum(bg_m2[sy0:sy1].sum(axis=-1), np.float32(0.0))
            if use_u8_cnt:
                rms_std[sy0:sy1] = np.sqrt(m2_sum * _INV_3M1_LUT[c_st])
            else:
                inv_3m1 = np.where(
                    c_st >= 2,
                    np.float32(1.0) / (np.float32(3.0) * np.maximum(c_st.astype(np.float32) - np.float32(1.0), np.float32(1.0))),
                    np.float32(0.0),
                )
                rms_std[sy0:sy1] = np.sqrt(m2_sum * inv_3m1)
    del bg_m2

    # Edge-aware variance tolerance computed strictly from unweighted bg_mean (100% order-independent):
    # high-contrast background edges under sub-pixel camera jitter naturally experience slightly
    # larger per-pixel std than flat walls (capped tightly at +0.06).
    luma_m = (bg_mean @ _LUMA_W).astype(np.float32, copy=False)
    grad_mag = np.zeros((rh, rw), dtype=np.float32)
    if rh >= 3 and rw >= 3:
        gx = np.abs(luma_m[:, 2:] - luma_m[:, :-2]) * np.float32(0.5)
        gy = np.abs(luma_m[2:, :] - luma_m[:-2, :]) * np.float32(0.5)
        grad_mag[1:-1, 1:-1] = np.hypot(gx[1:-1, :], gy[:, 1:-1])
    base_std = max(0.0, float(max_std))
    tol_map = np.float32(base_std) + np.minimum(grad_mag * np.float32(0.35), np.float32(0.06))
    valid = has_obs & ((~multi_obs) | (rms_std <= tol_map))
    if not bool(valid.any()):
        return None

    # Exact trimmed mean equals bg_mean when bg_cnt <= 2 or all observations are identical (rms_std == 0.0).
    need_med_full = valid & (bg_cnt >= 3) & (rms_std > np.float32(0.0))
    del rms_std, luma_m, grad_mag, tol_map, has_obs, multi_obs

    # Reuse bg_mean in-place as output clean-plate RGB (avoids a second full-mosaic float32 buffer).
    np.clip(bg_mean, np.float32(0.0), np.float32(1.0), out=bg_mean)
    bg_mean[~valid] = np.float32(0.0)
    bg_rgb_f32 = bg_mean

    # Pass 2: Bounded-memory tiled exact order-independent robust color (25% trimmed mean / IQM;
    # exact median for n in {3, 4}) over valid pixels with >= 3 non-identical samples.
    if len(sampled_entries) >= 3 and bool(need_med_full.any()):
        k_entries = len(sampled_entries)
        # Keep v_pool + vt_pool strictly <= 4.8 MiB even at 16 MP mosaic cap OR large max_samples (e.g. 1024).
        max_tile_pixels = max(1, 2_400_000 // max(1, k_entries * 12))
        tile_w = min(rw, 256, max_tile_pixels)
        tile_h = max(1, min(rh, max_tile_pixels // max(1, tile_w)))
        max_npix = tile_h * tile_w

        sentinel = np.float32(2.0)
        v_pool = np.empty((k_entries, max_npix, 3), dtype=np.float32)
        vt_pool = np.empty((max_npix, 3, k_entries), dtype=np.float32)
        cnt_pool = np.empty(max_npix, dtype=np.int32)
        pix_id_pool = np.empty((tile_h, tile_w), dtype=np.int32)

        for ty0 in range(0, rh, tile_h):
            ty1 = min(rh, ty0 + tile_h)
            th = ty1 - ty0
            for tx0 in range(0, rw, tile_w):
                tx1 = min(rw, tx0 + tile_w)
                tw = tx1 - tx0
                need_t = need_med_full[ty0:ty1, tx0:tx1]
                if not bool(need_t.any()):
                    continue

                n_pix = int(need_t.sum())
                all_need = n_pix == (th * tw)
                if not all_need:
                    pix_id = pix_id_pool[:th, :tw]
                    pix_id.fill(-1)
                    pix_id[need_t] = np.arange(n_pix, dtype=np.int32)

                v = v_pool[:, :n_pix, :]
                v.fill(sentinel)
                cnt_p = cnt_pool[:n_pix]
                cnt_p.fill(0)

                for si, meta in enumerate(sampled_entries):
                    ov_y0 = max(ty0, meta.my0)
                    ov_y1 = min(ty1, meta.my1)
                    ov_x0 = max(tx0, meta.mx0)
                    ov_x1 = min(tx1, meta.mx1)
                    if ov_y1 <= ov_y0 or ov_x1 <= ov_x0:
                        continue
                    ly0, ly1 = ov_y0 - ty0, ov_y1 - ty0
                    lx0, lx1 = ov_x0 - tx0, ov_x1 - tx0
                    if not all_need and not bool(need_t[ly0:ly1, lx0:lx1].any()):
                        continue

                    dh_ov = ov_y1 - ov_y0
                    dw_ov = ov_x1 - ov_x0
                    if meta.is_static:
                        qy0 = ov_y0 - meta.my0
                        qy1 = ov_y1 - meta.my0
                        qx0 = ov_x0 - meta.mx0
                        qx1 = ov_x1 - meta.mx0
                        ext_t = _extract_ext_window(
                            meta,
                            qy0,
                            qy1,
                            qx0,
                            qx1,
                            person_mattes[meta.lt],
                            h,
                            w,
                            dil_kernel,
                            dil_pad,
                        )
                        if ext_t is None or not bool(ext_t.any()):
                            continue
                        rgb_t = _frame_slice_to_f32(
                            frames_shot[meta.lt],
                            meta.src_y0 + qy0,
                            meta.src_y0 + qy1,
                            meta.src_x0 + qx0,
                            meta.src_x0 + qx1,
                        )
                        if not frame_is_u8:
                            ext_t = ext_t & np.all(np.isfinite(rgb_t), axis=-1)
                            if not bool(ext_t.any()):
                                continue
                        v_ov = ext_t
                        rgb_ov = rgb_t
                    else:
                        sx0_c = meta.ix0 + ov_x0
                        sx1_c = meta.ix0 + ov_x1 + (1 if meta.fx > 0.0 else 0)
                        sy0_c = meta.iy0 + ov_y0
                        sy1_c = meta.iy0 + ov_y1 + (1 if meta.fy > 0.0 else 0)
                        ext_tsrc = _extract_ext_window(
                            meta,
                            sy0_c,
                            sy1_c,
                            sx0_c,
                            sx1_c,
                            person_mattes[meta.lt],
                            h,
                            w,
                            dil_kernel,
                            dil_pad,
                        )
                        if ext_tsrc is None or not bool(ext_tsrc.any()):
                            continue
                        rgb_tsrc = _frame_slice_to_f32(
                            frames_shot[meta.lt],
                            meta.src_y0 + sy0_c,
                            meta.src_y0 + sy1_c,
                            meta.src_x0 + sx0_c,
                            meta.src_x0 + sx1_c,
                        )
                        if not frame_is_u8:
                            ext_tsrc = ext_tsrc & np.all(np.isfinite(rgb_tsrc), axis=-1)
                            if not bool(ext_tsrc.any()):
                                continue
                        sh_t = _translate_bilinear_rgb_valid(
                            rgb_tsrc,
                            ext_tsrc,
                            meta.fx,
                            meta.fy,
                            dh_ov,
                            dw_ov,
                            valid_thresh=0.99,
                            zero_invalid=False,
                            clip_unit=(not frame_is_u8),
                        )
                        if sh_t is None:
                            continue
                        ry0_t, ry1_t, rx0_t, rx1_t, rgb_ov, v_ov = sh_t
                        ly0 += ry0_t
                        ly1 = ly0 + (ry1_t - ry0_t)
                        lx0 += rx0_t
                        lx1 = lx0 + (rx1_t - rx0_t)
                        if not frame_is_u8:
                            v_ov = v_ov & np.all(np.isfinite(rgb_ov), axis=-1)
                            if not bool(v_ov.any()):
                                continue

                    if abs(meta.g_apply - 1.0) > 1e-4:
                        rgb_ov = np.clip(rgb_ov * np.float32(meta.g_apply), np.float32(0.0), np.float32(1.0))

                    if all_need and ly0 == 0 and ly1 == th and lx0 == 0 and lx1 == tw and bool(v_ov.all()):
                        v[si] = rgb_ov.reshape(n_pix, 3)
                        cnt_p += 1
                    elif all_need:
                        if ly0 == 0 and ly1 == th and lx0 == 0 and lx1 == tw:
                            flat_mask = v_ov.ravel()
                            v[si, flat_mask] = rgb_ov[v_ov]
                            cnt_p[flat_mask] += 1
                        else:
                            vy, vx = np.nonzero(v_ov)
                            if vy.size > 0:
                                flat_idx = (ly0 + vy) * tw + (lx0 + vx)
                                v[si, flat_idx] = rgb_ov[vy, vx]
                                cnt_p[flat_idx] += 1
                    else:
                        v_use = v_ov & need_t[ly0:ly1, lx0:lx1]
                        if bool(v_use.any()):
                            ids = pix_id[ly0:ly1, lx0:lx1][v_use]
                            v[si, ids] = rgb_ov[v_use]
                            cnt_p[ids] += 1

                c_max = int(cnt_p.max())
                if c_max <= 0:
                    continue
                c_min = int(cnt_p.min())
                vt = vt_pool[:n_pix]
                np.copyto(vt, v.transpose(1, 2, 0))
                vt.sort(axis=-1)
                # Order-independent 25% symmetric trimmed mean (Interquartile Mean; exact median for n in {3, 4}):
                # trims up to 25% one-sided outliers with zero bias while avoiding pure-median's discontinuous
                # jump on 50/50 bimodal sub-pixel-resampled moving-camera edges.
                if c_min == c_max:
                    trim_i = max(1, c_min >> 2) if c_min >= 3 else 0
                    hi_i = c_min - trim_i
                    if hi_i - trim_i == 1:
                        med_rgb = vt[:, :, trim_i]
                    else:
                        med_rgb = np.mean(vt[:, :, trim_i:hi_i], axis=-1)
                else:
                    c_safe = np.maximum(cnt_p, 1)
                    lo = np.where(c_safe >= 3, np.maximum(1, c_safe >> 2), 0)
                    hi = c_safe - lo
                    keep_f = (hi - lo).astype(np.float32)[:, None]
                    vt_act = vt[:, :, :c_max]
                    np.cumsum(vt_act, axis=-1, out=vt_act)
                    row_idx = np.arange(n_pix, dtype=np.intp)
                    sum_hi = vt_act[row_idx, :, hi - 1]
                    sum_lo = np.where(
                        (lo > 0)[:, None],
                        vt_act[row_idx, :, np.maximum(lo - 1, 0)],
                        np.float32(0.0),
                    )
                    med_rgb = (sum_hi - sum_lo) / keep_f
                med_rgb = np.clip(med_rgb, np.float32(0.0), np.float32(1.0))
                if all_need and c_min > 0:
                    bg_rgb_f32[ty0:ty1, tx0:tx1] = med_rgb.reshape(th, tw, 3)
                elif c_min > 0:
                    bg_rgb_f32[ty0:ty1, tx0:tx1][need_t] = med_rgb
                else:
                    has_c = cnt_p >= 1
                    ny, nx = np.nonzero(need_t)
                    bg_rgb_f32[ty0 + ny[has_c], tx0 + nx[has_c]] = med_rgb[has_c]

    return ShotCleanPlate(
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        bg_rgb_f32=bg_rgb_f32,
        valid_mask=valid,
        cam_cum_dx=cdx_arr,
        cam_cum_dy=cdy_arr,
    )


def build_eroded_pull_push_plate(
    src_f32: np.ndarray,
    alpha_f32: np.ndarray,
    *,
    erode_ksize: int = 5,
    levels: int = 4,
    compute_conf: bool = True,
    seed_rgb_f32: np.ndarray | None = None,
    seed_valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Tier-2 eroded-exterior normalized pull-push pyramid (exact C1 upsample, optional Tier-1 seam seeding)."""
    src = np.asarray(src_f32, dtype=np.float32)
    alpha = np.asarray(alpha_f32, dtype=np.float32)
    if src.size == 0 or src.ndim != 3:
        h0 = int(src.shape[0]) if src.ndim >= 1 else 0
        w0 = int(src.shape[1]) if src.ndim >= 2 else 0
        conf_empty = np.zeros((h0, w0), dtype=np.float32) if compute_conf else np.zeros((0, 0), dtype=np.float32)
        return (src.astype(np.float32, copy=True), conf_empty)
    h, w, c = src.shape
    if h == 0 or w == 0:
        conf_empty = np.zeros((h, w), dtype=np.float32) if compute_conf else np.zeros((0, 0), dtype=np.float32)
        return (src.astype(np.float32, copy=True), conf_empty)

    src_min = float(src.min())
    src_max = float(src.max())
    src_all_fin = math.isfinite(src_min) and math.isfinite(src_max)
    src_finite = np.ones((h, w), dtype=bool) if src_all_fin else np.all(np.isfinite(src), axis=-1)
    alpha_ok = (alpha < np.float32(0.02)) if _array_is_finite(alpha) else (np.isfinite(alpha) & (alpha < np.float32(0.02)))
    ext_raw = (alpha_ok & src_finite).astype(np.uint8)
    ek = max(1, int(erode_ksize))
    ext_seed = cv2.erode(ext_raw, _ellipse_kernel(ek)) if ek > 1 else ext_raw
    if not bool(ext_seed.any()):
        ext_seed = ext_raw

    if src_all_fin:
        safe_src = (
            src
            if (src_min >= 0.0 and src_max <= 1.0)
            else np.clip(src, np.float32(0.0), np.float32(1.0)).astype(np.float32, copy=False)
        )
    else:
        safe_src = np.clip(
            np.where(np.isfinite(src), src, np.float32(0.0)),
            np.float32(0.0),
            np.float32(1.0),
        ).astype(np.float32, copy=False)

    # Optional Tier-1 seam seeding: seed valid exposure-matched Tier-1 pixels alongside eroded exterior
    # so the pull-push fill transitions with zero seam from Tier-1 into unobserved Tier-2 pixels!
    has_extra_seed = False
    seed_mask_u8 = ext_seed
    base_rgb = safe_src
    if (
        seed_rgb_f32 is not None
        and seed_valid_mask is not None
        and seed_rgb_f32.shape[:2] == (h, w)
        and seed_valid_mask.shape[:2] == (h, w)
    ):
        seed_all_fin = _array_is_finite(seed_rgb_f32)
        if seed_all_fin:
            t1_fin = np.ones((h, w), dtype=bool)
            seed_min = float(seed_rgb_f32.min())
            seed_max = float(seed_rgb_f32.max())
        else:
            t1_fin = np.all(np.isfinite(seed_rgb_f32), axis=-1)
            seed_min = seed_max = -1.0
        t1_ok = seed_valid_mask.astype(bool, copy=False) & t1_fin
        if bool(t1_ok.any()):
            seed_f32 = seed_rgb_f32.astype(np.float32, copy=False)
            if seed_all_fin and seed_min >= 0.0 and seed_max <= 1.0:
                t1_clipped = seed_f32
            else:
                t1_clipped = np.clip(seed_f32, np.float32(0.0), np.float32(1.0))
            ext_b = ext_seed > 0
            use_t1_rgb = t1_ok & (~ext_b)
            if bool(use_t1_rgb.any()):
                base_rgb = np.where(use_t1_rgb[..., None], t1_clipped, safe_src)
                seed_mask_u8 = (ext_b | t1_ok).astype(np.uint8)
                has_extra_seed = True

    if not bool(seed_mask_u8.any()):
        conf_z = np.zeros((h, w), dtype=np.float32) if compute_conf else np.zeros((0, 0), dtype=np.float32)
        return (safe_src.astype(np.float32, copy=True), conf_z)

    if bool(seed_mask_u8.all()):
        conf_1 = np.ones((h, w), dtype=np.float32) if compute_conf else np.zeros((0, 0), dtype=np.float32)
        return (base_rgb.copy(), conf_1)

    w0 = seed_mask_u8.astype(np.float32)
    cw0 = np.empty((h, w, c + 1), dtype=np.float32)
    cw0[..., :c] = base_rgb
    cw0[..., :c] *= w0[..., None]
    cw0[..., c] = w0
    total_w = float(w0.sum())
    global_mean = (cw0[..., :c].reshape(-1, c).sum(axis=0) / max(total_w, 1e-6)).astype(np.float32)

    pyr_cw: list[np.ndarray] = [cw0]
    max_lvls = max(1, int(levels))

    # Pull phase: downscale at least up to `levels` (and continue while coarsest still has unseeded holes).
    lvl = 0
    while True:
        cur_cw = pyr_cw[-1]
        ch, cwid = cur_cw.shape[:2]
        if ch < 2 or cwid < 2:
            break
        has_holes = float(cur_cw[..., c].min()) <= 1e-4
        if lvl >= max_lvls and not has_holes:
            break
        if lvl >= max_lvls + 8:
            break
        next_cw = cv2.pyrDown(cur_cw)
        pyr_cw.append(next_cw.astype(np.float32, copy=False))
        lvl += 1

    cw_top = pyr_cw[-1]
    c_top = cw_top[..., :c]
    w_top = cw_top[..., c]
    valid_top = w_top > np.float32(1e-4)
    cur = np.where(
        valid_top[..., None],
        np.clip(c_top / np.maximum(w_top[..., None], np.float32(1e-4)), np.float32(0.0), np.float32(1.0)),
        global_mean[None, None, :],
    ).astype(np.float32)

    # Exact C1 pull-push upsample: cl is already premultiplied (wl * fine_rgb), so
    # cur = cl + (1 - wl) * up is an exact convex C1 blend without division or boundary softening!
    one32 = np.float32(1.0)
    for i in range(len(pyr_cw) - 2, -1, -1):
        cw_i = pyr_cw[i]
        cl = cw_i[..., :c]
        wl = np.clip(cw_i[..., c], np.float32(0.0), one32)
        lh, lw = wl.shape[:2]
        up = cv2.resize(cur, (lw, lh), interpolation=cv2.INTER_LINEAR)
        inv_w = one32 - wl
        up *= inv_w[..., None]
        up += cl
        cur = up

    cur_out = np.clip(cur, np.float32(0.0), one32).astype(np.float32, copy=False)
    if compute_conf:
        dist_inside = cv2.distanceTransform((seed_mask_u8 == 0).astype(np.uint8), cv2.DIST_L2, 5)
        conf_f32 = np.exp(-dist_inside * np.float32(1.0 / 16.0)).astype(np.float32)
    else:
        conf_f32 = np.zeros((0, 0), dtype=np.float32)
    _ = has_extra_seed
    return (cur_out, conf_f32)


def _run_cropped_tier2_pull_push(
    src_f32: np.ndarray,
    alpha_f32: np.ndarray,
    unobs_mask: np.ndarray | None,
    *,
    bg_t1: np.ndarray | None = None,
    valid_t1: np.ndarray | None = None,
    erode_ksize: int = 5,
    levels: int = 4,
) -> np.ndarray:
    """Run Tier-2 pull-push strictly inside the padded tight bbox of unobs_mask, seeded with Tier-1 if available."""
    rh, rw = src_f32.shape[:2]
    use_seed = bg_t1 is not None and valid_t1 is not None and bool(valid_t1.any())

    if unobs_mask is not None and unobs_mask.shape == (rh, rw):
        ys, xs = np.nonzero(unobs_mask)
        if ys.size == 0:
            if use_seed:
                assert bg_t1 is not None and valid_t1 is not None
                return np.where(valid_t1[..., None], bg_t1, src_f32).astype(np.float32, copy=False)
            return src_f32
        pad = max(36, (1 << max(1, int(levels))) * 2 + int(erode_ksize) + 8)
        cy0 = max(0, int(ys.min()) - pad)
        cy1 = min(rh, int(ys.max()) + 1 + pad)
        cx0 = max(0, int(xs.min()) - pad)
        cx1 = min(rw, int(xs.max()) + 1 + pad)
        crop_area = (cy1 - cy0) * (cx1 - cx0)
        if crop_area < int(0.75 * rh * rw):
            a_crop = alpha_f32[cy0:cy1, cx0:cx1]
            v1_crop = valid_t1[cy0:cy1, cx0:cx1] if use_seed and valid_t1 is not None else None
            has_seed = bool((a_crop < np.float32(0.02)).any()) or (v1_crop is not None and bool(v1_crop.any()))
            if has_seed:
                b1_crop = bg_t1[cy0:cy1, cx0:cx1] if use_seed and bg_t1 is not None else None
                t2_crop, _ = build_eroded_pull_push_plate(
                    src_f32[cy0:cy1, cx0:cx1],
                    a_crop,
                    erode_ksize=erode_ksize,
                    levels=levels,
                    compute_conf=False,
                    seed_rgb_f32=b1_crop,
                    seed_valid_mask=v1_crop,
                )
                if use_seed:
                    assert bg_t1 is not None and valid_t1 is not None
                    out = np.where(valid_t1[..., None], bg_t1, src_f32).astype(np.float32, copy=True)
                    out[cy0:cy1, cx0:cx1] = np.where(v1_crop[..., None], b1_crop, t2_crop)
                else:
                    out = src_f32.copy()
                    out[cy0:cy1, cx0:cx1] = t2_crop
                return out

    bg_t2, _ = build_eroded_pull_push_plate(
        src_f32,
        alpha_f32,
        erode_ksize=erode_ksize,
        levels=levels,
        compute_conf=False,
        seed_rgb_f32=(bg_t1 if use_seed else None),
        seed_valid_mask=(valid_t1 if use_seed else None),
    )
    if use_seed:
        assert bg_t1 is not None and valid_t1 is not None
        return np.where(valid_t1[..., None], bg_t1, bg_t2).astype(np.float32, copy=False)
    return bg_t2


def _validate_and_apply_t1_exposure_gain(
    src_f32: np.ndarray,
    bg_t1: np.ndarray,
    ext_shared: np.ndarray,
) -> tuple[bool, np.ndarray]:
    """Estimate & validate Tier-1 per-channel exposure gain against exterior pixels.

    Uses [::4, ::4] strided sampling for fast candidate gain estimation, then validates any
    nontrivial gain (> 1.5% shift) at FULL resolution across ext_shared using:
      - per-channel unclipped residuals (plate < 0.98 & orig < 0.98) so pure white highlights
        never break global fades while single-channel saturated static controls still protect G/B,
      - relative P95 bound p95_post <= max(0.05, p95_pre) so 10/255 grainy global fades keep gain,
      - 3x3 spatially smoothed static-control guard so narrow (>= 3 px) static strips cannot be
        missed by stride aliasing AND isolated 10/255 noise speckles cannot falsely veto a fade.

    Returns (use_t1, matched_bg_t1).
    """
    ext_sub = ext_shared[::4, ::4]
    if int(ext_sub.sum()) >= 16:
        orig_ext = src_f32[::4, ::4][ext_sub]
        plate_ext = bg_t1[::4, ::4][ext_sub]
    elif int(ext_shared.sum()) >= 16:
        orig_ext = src_f32[ext_shared]
        plate_ext = bg_t1[ext_shared]
    else:
        return (True, np.clip(bg_t1, np.float32(0.0), np.float32(1.0)).astype(np.float32, copy=False))

    gain = np.ones(3, dtype=np.float32)
    raw_gains = np.ones(3, dtype=np.float32)
    active_gains: list[float] = []
    for ch in range(3):
        o_c = orig_ext[:, ch]
        p_c = plate_ext[:, ch]
        bright_p = p_c >= np.float32(0.04)
        if int(bright_p.sum()) >= 8:
            r_vals = (o_c[bright_p] + np.float32(1e-4)) / (p_c[bright_p] + np.float32(1e-4))
            g_raw = float(np.median(r_vals))
            is_active = True
        else:
            lo_i = max(0, int(0.1 * len(o_c)))
            hi_i = max(lo_i + 1, int(0.9 * len(o_c)))
            o_tm = float(np.mean(np.sort(o_c)[lo_i:hi_i]))
            p_tm = float(np.mean(np.sort(p_c)[lo_i:hi_i]))
            if p_tm >= 0.015:
                g_raw = (o_tm + 1e-3) / (p_tm + 1e-3)
                is_active = True
            else:
                g_raw = 1.0
                is_active = False
        if not math.isfinite(g_raw):
            g_raw = 1.0
        raw_gains[ch] = np.float32(g_raw)
        g_clamped = max(0.35, min(2.5, g_raw))
        gain[ch] = np.float32(g_clamped)
        if is_active:
            active_gains.append(g_clamped)

    non_trivial_g = bool(np.any(np.abs(gain - np.float32(1.0)) > np.float32(0.015)))
    if non_trivial_g:
        # Full-resolution validation across ext_shared so narrow (>= 3 px) static strips can never
        # slip between [::4, ::4] stride columns!
        idx_ext = np.flatnonzero(ext_shared)
        orig_full = src_f32.reshape(-1, 3)[idx_ext]
        plate_full = bg_t1.reshape(-1, 3)[idx_ext]
        plate_adj_full = np.clip(plate_full * gain[None, :], np.float32(0.0), np.float32(1.0))
        uc_ch = (plate_full < np.float32(0.98)) & (orig_full < np.float32(0.98))
        n_uc = np.sum(uc_ch, axis=-1)
        has_uc = n_uc > 0
        if int(has_uc.sum()) >= 16:
            uc_f = uc_ch[has_uc].astype(np.float32)
            den_u = n_uc[has_uc].astype(np.float32)
            pre_chk = np.sum(np.abs(plate_full[has_uc] - orig_full[has_uc]) * uc_f, axis=-1) / den_u
            post_chk = np.sum(np.abs(plate_adj_full[has_uc] - orig_full[has_uc]) * uc_f, axis=-1) / den_u
        else:
            pre_chk = np.mean(np.abs(plate_full - orig_full), axis=-1)
            post_chk = np.mean(np.abs(plate_adj_full - orig_full), axis=-1)
        p95_pre = float(np.percentile(pre_chk, 95.0))
        p95_chk = float(np.percentile(post_chk, 95.0))
        deg_chk = float(np.mean(post_chk > (pre_chk + np.float32(0.05))))

        # 3x3 spatially smoothed per-channel unclipped static-control check:
        # isolates coherent >= 3 px static strips while suppressing random noise speckles (effective up to
        # ~5/255 grain; above ~6/255 grain the relative P95 bound prioritizes preserving global fades).
        # Crucially, restrict matched_pre to informative pixels whose expected gain shift exceeds 0.055
        # so dark proportional regions (e.g. 0.05 -> 0.07, shift=0.02) cannot dilute the denominator.
        ctrl_deg = False
        if int(ext_shared.sum()) >= 8:
            ys_e, xs_e = np.nonzero(ext_shared)
            hy0 = max(0, int(ys_e.min()) - 1)
            hy1 = min(int(src_f32.shape[0]), int(ys_e.max()) + 2)
            hx0 = max(0, int(xs_e.min()) - 1)
            hx1 = min(int(src_f32.shape[1]), int(xs_e.max()) + 2)
            bg_c = bg_t1[hy0:hy1, hx0:hx1]
            src_c = src_f32[hy0:hy1, hx0:hx1]
            ext_c = ext_shared[hy0:hy1, hx0:hx1]
            uc_2d = (bg_c < np.float32(0.98)) & (src_c < np.float32(0.98)) & ext_c[..., None]
            uc_2d_f = uc_2d.astype(np.float32)
            bg_adj_2d = np.clip(bg_c * gain[None, None, :], np.float32(0.0), np.float32(1.0))
            pre_s_sum = cv2.boxFilter(
                (bg_c - src_c) * uc_2d_f, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT
            )
            post_s_sum = cv2.boxFilter(
                (bg_adj_2d - src_c) * uc_2d_f, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT
            )
            shift_s_sum = cv2.boxFilter(
                np.abs(bg_adj_2d - bg_c) * uc_2d_f, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT
            )
            cnt_s = cv2.boxFilter(uc_2d_f, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
            valid_ch_s = (cnt_s >= np.float32(3.0)) & uc_2d
            n_vc_s = np.sum(valid_ch_s, axis=-1)
            has_vc_s = ext_c & (n_vc_s > 0)
            if bool(has_vc_s.any()):
                idx_vc = np.flatnonzero(has_vc_s)
                vc_f = valid_ch_s.reshape(-1, 3)[idx_vc].astype(np.float32)
                den_vc = n_vc_s.ravel()[idx_vc].astype(np.float32)
                cnt_safe = np.maximum(cnt_s.reshape(-1, 3)[idx_vc], np.float32(1.0))
                pre_loc = np.sum(np.abs(pre_s_sum.reshape(-1, 3)[idx_vc] / cnt_safe) * vc_f, axis=-1) / den_vc
                post_loc = np.sum(np.abs(post_s_sum.reshape(-1, 3)[idx_vc] / cnt_safe) * vc_f, axis=-1) / den_vc
                shift_loc = np.sum((shift_s_sum.reshape(-1, 3)[idx_vc] / cnt_safe) * vc_f, axis=-1) / den_vc
                matched_pre = (pre_loc <= np.float32(0.035)) & (shift_loc > np.float32(0.055))
                if int(matched_pre.sum()) >= 8:
                    ctrl_deg = (
                        float(np.mean(post_loc[matched_pre] > (pre_loc[matched_pre] + np.float32(0.05)))) > 0.10
                    )

        if deg_chk > 0.02 or p95_chk > max(0.05, p95_pre) or ctrl_deg:
            gain[:] = np.float32(1.0)
            ext_mae = float(np.mean(np.abs(plate_full - orig_full)))
        else:
            ext_mae = float(np.mean(np.abs(plate_adj_full - orig_full)))
    else:
        plate_ext_adj = np.clip(plate_ext * gain[None, :], np.float32(0.0), np.float32(1.0))
        ext_mae = float(np.mean(np.abs(plate_ext_adj - orig_ext)))

    gain_hit_clamp = bool(np.any((raw_gains < np.float32(0.35)) | (raw_gains > np.float32(2.5))))
    channel_div = (
        (max(active_gains) / max(min(active_gains), 1e-4)) > 2.0
        if len(active_gains) >= 2
        else False
    )
    if (
        (not math.isfinite(ext_mae))
        or ext_mae > 0.08
        or ((gain_hit_clamp or channel_div) and ext_mae > 0.04)
    ):
        return (False, bg_t1)
    if bool(np.all(gain == np.float32(1.0))):
        matched = np.clip(bg_t1, np.float32(0.0), np.float32(1.0)).astype(np.float32, copy=False)
    else:
        matched = np.clip(bg_t1 * gain[None, None, :], np.float32(0.0), np.float32(1.0)).astype(
            np.float32, copy=False
        )
    return (True, matched)


def resolve_clean_plate_roi(
    src_roi_f32: np.ndarray,
    alpha_roi_f32: np.ndarray,
    *,
    shot_plate: ShotCleanPlate | None = None,
    lt: int = 0,
    x0: int = 0,
    y0: int = 0,
    x1: int = 0,
    y1: int = 0,
    vacated_mask: np.ndarray | None = None,
    fill_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Resolve Tier-1 temporal mosaic (with exposure matching & residual gate) and Tier-2 pull-push fallback."""
    src_f32 = np.asarray(src_roi_f32, dtype=np.float32)
    alpha_f32 = np.asarray(alpha_roi_f32, dtype=np.float32)
    rh, rw = src_f32.shape[:2]
    eff_x1 = x1 if x1 > x0 else (x0 + rw)
    eff_y1 = y1 if y1 > y0 else (y0 + rh)

    vac_b: np.ndarray | None = None
    vac_cnt = 0
    if vacated_mask is not None and vacated_mask.size > 0:
        vac_b = vacated_mask.astype(bool, copy=False)
        vac_cnt = int(vac_b.sum())

    fill_b: np.ndarray | None = None
    if fill_mask is not None and fill_mask.shape == (rh, rw):
        fill_b = fill_mask.astype(bool, copy=False)
        if vac_b is not None:
            fill_b = fill_b | vac_b

    req_fill = fill_b if fill_b is not None else vac_b

    if shot_plate is not None:
        bg_t1, valid_t1 = shot_plate.sample_for_frame(lt, x0, y0, eff_x1, eff_y1)
        use_t1 = bool(valid_t1.any())
        # Early-skip Tier-1 exposure matching when vac_b & valid_t1 is completely empty!
        if use_t1 and req_fill is not None and not bool((req_fill & valid_t1).any()):
            use_t1 = False
        if use_t1:
            src_fin = (
                np.all(np.isfinite(src_f32), axis=-1)
                if not _array_is_finite(src_f32)
                else np.ones((rh, rw), dtype=bool)
            )
            bg_fin = (
                np.all(np.isfinite(bg_t1), axis=-1)
                if not _array_is_finite(bg_t1)
                else np.ones((rh, rw), dtype=bool)
            )
            alpha_ext = (
                (np.isfinite(alpha_f32) & (alpha_f32 < np.float32(0.02)))
                if not _array_is_finite(alpha_f32)
                else (alpha_f32 < np.float32(0.02))
            )
            ext_raw_b = alpha_ext & valid_t1 & src_fin & bg_fin
            ext_shared = cv2.erode(ext_raw_b.astype(np.uint8), _ellipse_kernel(3)) > 0

            use_t1, bg_t1 = _validate_and_apply_t1_exposure_gain(src_f32, bg_t1, ext_shared)

        if use_t1:
            if vac_b is not None:
                if vac_cnt == 0 and (fill_b is None or not bool((fill_b & (~valid_t1)).any())):
                    bg_out = np.where(valid_t1[..., None], bg_t1, src_f32).astype(np.float32, copy=False)
                    return (bg_out, 0.0)
                unobs_vac = vac_b & (~valid_t1)
                unobs_cnt = int(unobs_vac.sum())
                unobs_frac = (float(unobs_cnt) / float(vac_cnt)) if vac_cnt > 0 else 0.0
                unobs_fill = (req_fill & (~valid_t1)) if req_fill is not None else unobs_vac
                if not bool(unobs_fill.any()):
                    bg_out = np.where(valid_t1[..., None], bg_t1, src_f32).astype(np.float32, copy=False)
                    return (bg_out, unobs_frac)
                B_roi = _run_cropped_tier2_pull_push(
                    src_f32,
                    alpha_f32,
                    unobs_fill,
                    bg_t1=bg_t1,
                    valid_t1=valid_t1,
                )
                return (B_roi, unobs_frac)

            if bool(valid_t1.all()):
                return (bg_t1, 0.0)
            unobs_full = (~valid_t1) & (alpha_f32 >= np.float32(0.02))
            B_roi = _run_cropped_tier2_pull_push(
                src_f32,
                alpha_f32,
                unobs_full if bool(unobs_full.any()) else (~valid_t1),
                bg_t1=bg_t1,
                valid_t1=valid_t1,
            )
            return (B_roi, 0.0)

    unobs_frac = 1.0 if (vac_b is not None and vac_cnt > 0) else 0.0
    bg_t2 = _run_cropped_tier2_pull_push(src_f32, alpha_f32, req_fill)
    return (bg_t2, unobs_frac)
