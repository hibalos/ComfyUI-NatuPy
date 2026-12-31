"""2-Tier Temporal Clean-Plate Background Engine (ROI-cropped temporal mosaic + eroded-exterior pull-push)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

_KERNEL_CACHE: dict[int, np.ndarray] = {}


def _ellipse_kernel(k_sz: int) -> np.ndarray:
    k_i = max(1, int(k_sz))
    k = _KERNEL_CACHE.get(k_i)
    if k is None:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_i, k_i))
        _KERNEL_CACHE[k_i] = k
    return k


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
) -> np.ndarray | None:
    """Sample a single AlphaROI or full-frame mask onto pixel window [wy0:wy1, wx0:wx1]."""
    wh, ww = wy1 - wy0, wx1 - wx0
    if matte is None or wh <= 0 or ww <= 0:
        return None
    if isinstance(matte, np.ndarray):
        if matte.ndim != 2 or matte.shape[:2] != (frame_h, frame_w):
            return None
        if not bool(np.all(np.isfinite(matte))):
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
    if m is None or m.size == 0 or m.ndim != 2 or not bool(np.all(np.isfinite(m))):
        return None
    out = np.zeros((wh, ww), dtype=np.float32)
    mx0, my0, mx1, my1 = int(matte.x0), int(matte.y0), int(matte.x1), int(matte.y1)
    ix0, iy0 = max(wx0, mx0), max(wy0, my0)
    ix1, iy1 = min(wx1, mx1), min(wy1, my1)
    if ix1 > ix0 and iy1 > iy0:
        sh_g, sw_g = m.shape[:2]
        gc_w = float(max(mx1 - mx0, 1))
        gc_h = float(max(my1 - my0, 1))
        if sh_g == (my1 - my0) and sw_g == (mx1 - mx0):
            out[iy0 - wy0 : iy1 - wy0, ix0 - wx0 : ix1 - wx0] = np.clip(
                m[iy0 - my0 : iy1 - my0, ix0 - mx0 : ix1 - mx0].astype(np.float32, copy=False),
                np.float32(0.0),
                np.float32(1.0),
            )
        else:
            xs_g = (
                (np.arange(ix0, ix1, dtype=np.float32) - np.float32(mx0) + np.float32(0.5))
                * np.float32(sw_g / gc_w)
            ) - np.float32(0.5)
            ys_g = (
                (np.arange(iy0, iy1, dtype=np.float32) - np.float32(my0) + np.float32(0.5))
                * np.float32(sh_g / gc_h)
            ) - np.float32(0.5)
            gx_m, gy_m = np.meshgrid(xs_g, ys_g)
            out[iy0 - wy0 : iy1 - wy0, ix0 - wx0 : ix1 - wx0] = np.clip(
                cv2.remap(
                    m.astype(np.float32, copy=False),
                    gx_m,
                    gy_m,
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0.0,
                ),
                np.float32(0.0),
                np.float32(1.0),
            )
    return out


def _sample_matte_alpha_window(
    matte_entry: Any,
    wx0: int,
    wy0: int,
    wx1: int,
    wy1: int,
    frame_h: int,
    frame_w: int,
) -> np.ndarray | None:
    """Sample an AlphaROI, full-frame mask, or sequence of mattes onto [wy0:wy1, wx0:wx1]."""
    if matte_entry is None:
        return None
    if isinstance(matte_entry, (list, tuple)):
        acc: np.ndarray | None = None
        for item in matte_entry:
            a = _sample_single_matte_window(item, wx0, wy0, wx1, wy1, frame_h, frame_w)
            if a is not None:
                acc = a if acc is None else np.maximum(acc, a)
        return acc
    return _sample_single_matte_window(matte_entry, wx0, wy0, wx1, wy1, frame_h, frame_w)


def _matte_bbox_xyxy(matte_entry: Any, frame_h: int, frame_w: int) -> tuple[int, int, int, int] | None:
    """Return finite pixel bounding box (x0, y0, x1, y1) for an AlphaROI, full mask, or list of mattes."""
    if matte_entry is None:
        return None
    if isinstance(matte_entry, (list, tuple)):
        bx0, by0, bx1, by1 = frame_w, frame_h, 0, 0
        found = False
        for item in matte_entry:
            bb = _matte_bbox_xyxy(item, frame_h, frame_w)
            if bb is not None:
                bx0 = min(bx0, bb[0])
                by0 = min(by0, bb[1])
                bx1 = max(bx1, bb[2])
                by1 = max(by1, bb[3])
                found = True
        return (bx0, by0, bx1, by1) if (found and bx1 > bx0 and by1 > by0) else None
    if isinstance(matte_entry, np.ndarray):
        if matte_entry.ndim != 2 or matte_entry.shape[:2] != (frame_h, frame_w):
            return None
        if not bool(np.all(np.isfinite(matte_entry))):
            return None
        ys, xs = np.nonzero(matte_entry > np.float32(0.02))
        if ys.size == 0:
            return None
        return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    m = getattr(matte_entry, "mask_f32", None)
    if m is None or m.size == 0 or m.ndim != 2 or not bool(np.all(np.isfinite(m))):
        return None
    x0 = max(0, min(frame_w, int(matte_entry.x0)))
    y0 = max(0, min(frame_h, int(matte_entry.y0)))
    x1 = max(x0, min(frame_w, int(matte_entry.x1)))
    y1 = max(y0, min(frame_h, int(matte_entry.y1)))
    return (x0, y0, x1, y1) if (x1 > x0 and y1 > y0) else None


def _frame_slice_to_f32(frame: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    sl = frame[y0:y1, x0:x1, :3]
    if sl.dtype == np.uint8:
        return np.ascontiguousarray(sl).astype(np.float32) * np.float32(1.0 / 255.0)
    return np.clip(np.ascontiguousarray(sl, dtype=np.float32), np.float32(0.0), np.float32(1.0))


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
    _premul_4ch: np.ndarray | None = field(default=None, init=False, repr=False)

    def _get_premul_4ch(self) -> np.ndarray:
        if self._premul_4ch is None:
            rh, rw = self.bg_rgb_f32.shape[:2]
            v = self.valid_mask.astype(np.float32)
            packed = np.empty((rh, rw, 4), dtype=np.float32)
            packed[..., :3] = self.bg_rgb_f32 * v[..., None]
            packed[..., 3] = v
            self._premul_4ch = packed
        return self._premul_4ch

    def sample_for_frame(self, lt: int, rx0: int, ry0: int, rx1: int, ry1: int) -> tuple[np.ndarray, np.ndarray]:
        """Sample (bg_roi_f32, valid_roi_bool) for destination [ry0:ry1, rx0:rx1] in shot-local frame lt."""
        rx0_i, ry0_i, rx1_i, ry1_i = int(rx0), int(ry0), int(rx1), int(ry1)
        dh = max(0, ry1_i - ry0_i)
        dw = max(0, rx1_i - rx0_i)
        out_bg = np.zeros((dh, dw, 3), dtype=np.float32)
        out_valid = np.zeros((dh, dw), dtype=bool)
        if dh == 0 or dw == 0 or self.bg_rgb_f32.size == 0 or self.valid_mask.size == 0:
            return (out_bg, out_valid)

        mh, mw = self.bg_rgb_f32.shape[:2]
        n_cam = min(len(self.cam_cum_dx), len(self.cam_cum_dy))
        if n_cam > 0:
            idx = max(0, min(n_cam - 1, int(lt)))
            cdx = float(self.cam_cum_dx[idx])
            cdy = float(self.cam_cum_dy[idx])
        else:
            cdx = 0.0
            cdy = 0.0
        if not (math.isfinite(cdx) and math.isfinite(cdy)):
            return (out_bg, out_valid)

        if math.hypot(cdx, cdy) < 0.25:
            ix0 = max(rx0_i, self.x0)
            iy0 = max(ry0_i, self.y0)
            ix1 = min(rx1_i, self.x1)
            iy1 = min(ry1_i, self.y1)
            if ix1 > ix0 and iy1 > iy0:
                out_bg[iy0 - ry0_i : iy1 - ry0_i, ix0 - rx0_i : ix1 - rx0_i] = self.bg_rgb_f32[
                    iy0 - self.y0 : iy1 - self.y0, ix0 - self.x0 : ix1 - self.x0
                ]
                out_valid[iy0 - ry0_i : iy1 - ry0_i, ix0 - rx0_i : ix1 - rx0_i] = self.valid_mask[
                    iy0 - self.y0 : iy1 - self.y0, ix0 - self.x0 : ix1 - self.x0
                ]
            return (out_bg, out_valid)

        # x_ref = x_lt - cdx; mosaic index mx = x_ref - self.x0
        mx_vec = np.arange(rx0_i, rx1_i, dtype=np.float32) - np.float32(cdx + float(self.x0))
        my_vec = np.arange(ry0_i, ry1_i, dtype=np.float32) - np.float32(cdy + float(self.y0))
        in_x = (mx_vec >= np.float32(0.0)) & (mx_vec <= np.float32(mw - 1))
        in_y = (my_vec >= np.float32(0.0)) & (my_vec <= np.float32(mh - 1))
        if not (bool(in_x.any()) and bool(in_y.any())):
            return (out_bg, out_valid)

        vx = np.flatnonzero(in_x)
        vy = np.flatnonzero(in_y)
        ox0, ox1 = int(vx[0]), int(vx[-1]) + 1
        oy0, oy1 = int(vy[0]), int(vy[-1]) + 1
        map_x, map_y = np.meshgrid(mx_vec[ox0:ox1], my_vec[oy0:oy1])

        sampled = cv2.remap(
            self._get_premul_4ch(),
            map_x,
            map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        w_sub = sampled[..., 3]
        valid_sub = w_sub > np.float32(0.95)
        rgb_norm = np.clip(
            sampled[..., :3] / np.maximum(w_sub[..., None], np.float32(0.95)),
            np.float32(0.0),
            np.float32(1.0),
        )
        out_bg[oy0:oy1, ox0:ox1] = np.where(valid_sub[..., None], rgb_norm, np.float32(0.0))
        out_valid[oy0:oy1, ox0:ox1] = valid_sub
        return (out_bg, out_valid)


def build_shot_clean_plate(
    frames_shot: np.ndarray,
    person_mattes: list[Any],
    *,
    cam_cum_dx: np.ndarray | None = None,
    cam_cum_dy: np.ndarray | None = None,
    roi_xyxy: tuple[int, int, int, int] | None = None,
    sample_stride: int = 2,
    dilate_px: int = 15,
    max_samples: int = 48,
) -> ShotCleanPlate | None:
    """Build a compact ROI-cropped Tier-1 temporal clean plate from exterior pixels across a shot."""
    if frames_shot is None or not isinstance(frames_shot, np.ndarray) or frames_shot.ndim != 4:
        return None
    n, h, w, c = frames_shot.shape
    if n < 2 or h <= 0 or w <= 0 or c < 3 or not person_mattes:
        return None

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

    max_s = max(2, int(max_samples))
    stride = max(1, int(sample_stride), int(math.ceil(float(n) / float(max_s))))
    cand_indices = list(range(0, n, stride))
    if cand_indices and cand_indices[-1] != n - 1:
        if len(cand_indices) < max_s:
            cand_indices.append(n - 1)
        else:
            cand_indices[-1] = n - 1

    n_mattes = len(person_mattes)
    usable = [lt for lt in cand_indices if lt < n_mattes and person_mattes[lt] is not None and bool(cam_finite[lt])]
    if not usable:
        all_usable = [lt for lt in range(min(n, n_mattes)) if person_mattes[lt] is not None and bool(cam_finite[lt])]
        if not all_usable:
            return None
        step_u = max(1, int(math.ceil(float(len(all_usable)) / float(max_s))))
        usable = all_usable[::step_u]
        if usable[-1] != all_usable[-1] and len(usable) < max_s:
            usable.append(all_usable[-1])

    finite_dx = cdx_arr[cam_finite]
    finite_dy = cdy_arr[cam_finite]
    cdx_min, cdx_max = float(finite_dx.min()), float(finite_dx.max())
    cdy_min, cdy_max = float(finite_dy.min()), float(finite_dy.max())

    if roi_xyxy is not None:
        rx0, ry0, rx1, ry1 = (int(roi_xyxy[0]), int(roi_xyxy[1]), int(roi_xyxy[2]), int(roi_xyxy[3]))
        x0 = max(0, min(w, int(math.floor(float(rx0) - max(cdx_max, 0.0)))))
        y0 = max(0, min(h, int(math.floor(float(ry0) - max(cdy_max, 0.0)))))
        x1 = max(x0, min(w, int(math.ceil(float(rx1) - min(cdx_min, 0.0)))))
        y1 = max(y0, min(h, int(math.ceil(float(ry1) - min(cdy_min, 0.0)))))
    else:
        ux0, uy0, ux1, uy1 = float(w), float(h), 0.0, 0.0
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
        x0 = max(0, min(w, int(math.floor(ux0)) - pad))
        y0 = max(0, min(h, int(math.floor(uy0)) - pad))
        x1 = max(x0, min(w, int(math.ceil(ux1)) + pad))
        y1 = max(y0, min(h, int(math.ceil(uy1)) + pad))

    rh, rw = y1 - y0, x1 - x0
    if rh < 2 or rw < 2:
        return None

    dil_k = max(1, int(dilate_px))
    dil_kernel = _ellipse_kernel(dil_k) if dil_k > 1 else None
    dil_pad = (dil_k // 2) + 2 if dil_k > 1 else 0

    bg_acc = np.zeros((rh, rw, 3), dtype=np.float32)
    bg_cnt = np.zeros((rh, rw), dtype=np.float32)
    xs_ref = np.arange(x0, x1, dtype=np.float32)
    ys_ref = np.arange(y0, y1, dtype=np.float32)

    for lt in usable:
        cdx_lt = float(cdx_arr[lt])
        cdy_lt = float(cdy_arr[lt])
        if math.hypot(cdx_lt, cdy_lt) < 0.25:
            px0, py0 = x0 - dil_pad, y0 - dil_pad
            px1, py1 = x1 + dil_pad, y1 + dil_pad
            alpha_pad = _sample_matte_alpha_window(person_mattes[lt], px0, py0, px1, py1, h, w)
            if alpha_pad is None:
                continue
            fg_u8 = (alpha_pad > np.float32(0.02)).astype(np.uint8)
            dil_u8 = cv2.dilate(fg_u8, dil_kernel) if dil_kernel is not None else fg_u8
            dil_win = dil_u8[dil_pad : dil_pad + rh, dil_pad : dil_pad + rw] if dil_pad > 0 else dil_u8
            ext = (dil_win == 0).astype(np.float32)
            if not bool(ext.any()):
                continue
            rgb_win = _frame_slice_to_f32(frames_shot[lt], y0, y1, x0, x1)
            bg_acc += rgb_win * ext[..., None]
            bg_cnt += ext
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
            ext_src = (dil_crop == 0).astype(np.float32)
            if not bool(ext_src.any()):
                continue

            sx_vec = xs_ref + np.float32(cdx_lt - float(fx0))
            sy_vec = ys_ref + np.float32(cdy_lt - float(fy0))
            in_x = (sx_vec >= np.float32(0.0)) & (sx_vec <= np.float32(fw_s - 1))
            in_y = (sy_vec >= np.float32(0.0)) & (sy_vec <= np.float32(fh_s - 1))
            if not (bool(in_x.any()) and bool(in_y.any())):
                continue
            vx = np.flatnonzero(in_x)
            vy = np.flatnonzero(in_y)
            mx0, mx1 = int(vx[0]), int(vx[-1]) + 1
            my0, my1 = int(vy[0]), int(vy[-1]) + 1
            map_x, map_y = np.meshgrid(sx_vec[mx0:mx1], sy_vec[my0:my1])

            rgb_src = _frame_slice_to_f32(frames_shot[lt], fy0, fy1, fx0, fx1)
            packed = np.empty((fh_s, fw_s, 4), dtype=np.float32)
            packed[..., :3] = rgb_src * ext_src[..., None]
            packed[..., 3] = ext_src
            warped = cv2.remap(
                packed,
                map_x,
                map_y,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
            ext_w = warped[..., 3]
            pure = ext_w > np.float32(0.99)
            if not bool(pure.any()):
                continue
            rgb_clean = np.clip(
                warped[..., :3] / np.maximum(ext_w[..., None], np.float32(0.99)),
                np.float32(0.0),
                np.float32(1.0),
            )
            pure_f = pure.astype(np.float32)
            bg_acc[my0:my1, mx0:mx1] += rgb_clean * pure_f[..., None]
            bg_cnt[my0:my1, mx0:mx1] += pure_f

    valid = bg_cnt >= np.float32(0.95)
    if not bool(valid.any()):
        return None
    bg_rgb_f32 = np.where(
        valid[..., None],
        np.clip(bg_acc / np.maximum(bg_cnt[..., None], np.float32(1.0)), np.float32(0.0), np.float32(1.0)),
        np.float32(0.0),
    ).astype(np.float32)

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
) -> tuple[np.ndarray, np.ndarray]:
    """Tier-2 eroded-exterior normalized pull-push pyramid (zero foreground bleed, pure NumPy+OpenCV)."""
    src = np.asarray(src_f32, dtype=np.float32)
    alpha = np.asarray(alpha_f32, dtype=np.float32)
    if src.size == 0 or src.ndim != 3:
        h0 = int(src.shape[0]) if src.ndim >= 1 else 0
        w0 = int(src.shape[1]) if src.ndim >= 2 else 0
        return (src.astype(np.float32, copy=True), np.zeros((h0, w0), dtype=np.float32))
    h, w, c = src.shape
    if h == 0 or w == 0:
        return (src.astype(np.float32, copy=True), np.zeros((h, w), dtype=np.float32))

    src_finite = np.all(np.isfinite(src), axis=-1)
    ext_raw = (np.isfinite(alpha) & (alpha < np.float32(0.02)) & src_finite).astype(np.uint8)
    ek = max(1, int(erode_ksize))
    ext_seed = cv2.erode(ext_raw, _ellipse_kernel(ek)) if ek > 1 else ext_raw
    if not bool(ext_seed.any()):
        ext_seed = ext_raw
    if not bool(ext_seed.any()):
        safe_src = np.clip(np.where(np.isfinite(src), src, np.float32(0.0)), np.float32(0.0), np.float32(1.0))
        return (safe_src.astype(np.float32), np.zeros((h, w), dtype=np.float32))

    safe_src = np.clip(np.where(np.isfinite(src), src, np.float32(0.0)), np.float32(0.0), np.float32(1.0)).astype(
        np.float32, copy=False
    )
    if bool(ext_seed.all()):
        return (safe_src.copy(), np.ones((h, w), dtype=np.float32))

    w0 = ext_seed.astype(np.float32)
    c0 = safe_src * w0[..., None]
    total_w = float(w0.sum())
    global_mean = (c0.reshape(-1, c).sum(axis=0) / max(total_w, 1e-6)).astype(np.float32)

    pyr_c: list[np.ndarray] = [c0]
    pyr_w: list[np.ndarray] = [w0]
    max_lvls = max(1, int(levels))

    # Pull phase: downscale at least up to `levels` (and continue while coarsest still has unseeded holes).
    lvl = 0
    while True:
        cur_w_arr = pyr_w[-1]
        cur_c_arr = pyr_c[-1]
        ch, cw = cur_w_arr.shape[:2]
        if ch < 2 or cw < 2:
            break
        has_holes = bool((cur_w_arr <= np.float32(1e-4)).any())
        if lvl >= max_lvls and not has_holes:
            break
        if lvl >= max_lvls + 8:
            break
        next_c = cv2.pyrDown(cur_c_arr)
        next_w = cv2.pyrDown(cur_w_arr)
        pyr_c.append(next_c.astype(np.float32, copy=False))
        pyr_w.append(next_w.astype(np.float32, copy=False))
        lvl += 1

    c_top = pyr_c[-1]
    w_top = pyr_w[-1]
    valid_top = w_top > np.float32(1e-4)
    cur = np.where(
        valid_top[..., None],
        np.clip(c_top / np.maximum(w_top[..., None], np.float32(1e-4)), np.float32(0.0), np.float32(1.0)),
        global_mean[None, None, :],
    ).astype(np.float32)

    # Push phase: upsample coarse exterior fill and smoothly blend fine normalized exterior.
    for i in range(len(pyr_c) - 2, -1, -1):
        cl = pyr_c[i]
        wl = pyr_w[i]
        lh, lw = wl.shape[:2]
        up = cv2.resize(cur, (lw, lh), interpolation=cv2.INTER_LINEAR)
        has_fine = wl > np.float32(1e-4)
        fine_rgb = np.where(
            has_fine[..., None],
            np.clip(cl / np.maximum(wl[..., None], np.float32(1e-4)), np.float32(0.0), np.float32(1.0)),
            up,
        )
        blend = np.clip(wl * np.float32(1.5), np.float32(0.0), np.float32(1.0))[..., None]
        cur = up * (np.float32(1.0) - blend) + fine_rgb * blend

    dist_inside = cv2.distanceTransform((ext_seed == 0).astype(np.uint8), cv2.DIST_L2, 5)
    conf_f32 = np.exp(-dist_inside * np.float32(1.0 / 16.0)).astype(np.float32)
    return (np.clip(cur, np.float32(0.0), np.float32(1.0)).astype(np.float32), conf_f32)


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
) -> tuple[np.ndarray, float]:
    """Resolve Tier-1 temporal mosaic with Tier-2 eroded pull-push fallback for an ROI."""
    rh, rw = src_roi_f32.shape[:2]
    eff_x1 = x1 if x1 > x0 else (x0 + rw)
    eff_y1 = y1 if y1 > y0 else (y0 + rh)

    vac_b: np.ndarray | None = None
    vac_cnt = 0
    if vacated_mask is not None and vacated_mask.size > 0:
        vac_b = vacated_mask.astype(bool, copy=False)
        vac_cnt = int(vac_b.sum())

    if shot_plate is not None:
        bg_t1, valid_t1 = shot_plate.sample_for_frame(lt, x0, y0, eff_x1, eff_y1)
        if vac_b is not None:
            if vac_cnt == 0:
                bg_out = np.where(valid_t1[..., None], bg_t1, src_roi_f32).astype(np.float32, copy=False)
                return (bg_out, 0.0)
            unobs_mask = vac_b & (~valid_t1)
            unobs_cnt = int(unobs_mask.sum())
            unobs_frac = float(unobs_cnt) / float(vac_cnt)
            if unobs_cnt == 0:
                bg_out = np.where(valid_t1[..., None], bg_t1, src_roi_f32).astype(np.float32, copy=False)
                return (bg_out, 0.0)
            bg_t2, _ = build_eroded_pull_push_plate(src_roi_f32, alpha_roi_f32)
            B_roi = np.where(valid_t1[..., None], bg_t1, bg_t2).astype(np.float32, copy=False)
            return (B_roi, unobs_frac)

        if bool(valid_t1.all()):
            return (bg_t1, 0.0)
        bg_t2, _ = build_eroded_pull_push_plate(src_roi_f32, alpha_roi_f32)
        B_roi = np.where(valid_t1[..., None], bg_t1, bg_t2).astype(np.float32, copy=False)
        return (B_roi, 0.0)

    unobs_frac = 1.0 if (vac_b is not None and vac_cnt > 0) else 0.0
    bg_t2, _ = build_eroded_pull_push_plate(src_roi_f32, alpha_roi_f32)
    return (bg_t2, unobs_frac)
