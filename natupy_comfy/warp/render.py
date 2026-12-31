"""Unified all-yaw premultiplied compositor, SVF ROI sampler, occlusion hysteresis, and latent mask builder."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from .clean_plate import (
    _smootherstep,
    build_eroded_pull_push_plate,
    resolve_clean_plate_roi,
)
from .jacobian import _clamp_pixel_det_j_roi_with_status, compute_pixel_det_j_min
from .tps import (
    _ELLIPSE_5X5,
    _get_ellipse_kernel,
    _signed_dy_from_roi,
    _smoothstep,
)


def _compute_occlusion_weights_with_hysteresis(
    occ_coverage: np.ndarray,
    is_quasi_static: np.ndarray,
    *,
    has_external_matte: bool,
    cautious_occlusion: bool,
) -> np.ndarray:
    n = len(occ_coverage)
    w_occ = np.ones(n, dtype=np.float32)
    locked_zero = False
    for t in range(n):
        cov = float(occ_coverage[t])
        use_cautious = (not has_external_matte) or bool(is_quasi_static[t]) or cautious_occlusion
        lo, hi = (0.15, 0.35) if use_cautious else (0.35, 0.60)
        if locked_zero:
            if cov < (hi - 0.04):
                locked_zero = False
                w_occ[t] = float(1.0 - _smoothstep(cov, lo, hi))
            else:
                w_occ[t] = 0.0
        else:
            if cov >= hi:
                locked_zero = True
                w_occ[t] = 0.0
            else:
                w_occ[t] = float(1.0 - _smoothstep(cov, lo, hi))
    return w_occ


def _smooth_shot_weights_preserving_hard_zeros(w_raw: np.ndarray, hard_zero: np.ndarray) -> np.ndarray:
    """Smooth weights over ~6 frames ONLY within contiguous active runs; NEVER leak into hard-zero frames!"""
    n = len(w_raw)
    out = np.zeros(n, dtype=np.float32)
    active = (~hard_zero) & (w_raw > 1e-6)
    i = 0
    while i < n:
        if not active[i]:
            i += 1
            continue
        j = i
        while j < n and active[j]:
            j += 1
        seg = w_raw[i:j].astype(np.float32)
        seg_n = j - i
        if seg_n < 4:
            out[i:j] = seg
        else:
            k = min(7, seg_n if seg_n % 2 == 1 else seg_n - 1)
            if k < 3:
                out[i:j] = seg
            else:
                win = np.hanning(k + 2)[1:-1].astype(np.float32)
                win /= float(np.sum(win))
                pad = k // 2
                padded = np.pad(seg, pad, mode="edge")
                out[i:j] = np.convolve(padded, win, mode="valid").astype(np.float32)
        i = j
    out[hard_zero] = 0.0
    return out


def group_latent_mask_temporal(
    latent_mask: np.ndarray,
    video_vae_stride: str,
    shot_bounds: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Group generous near-binary latent_mask temporally by causal VAE stride strictly within each shot."""
    b = int(latent_mask.shape[0])
    if b <= 1 or video_vae_stride == "pixel_1x":
        return latent_mask

    bounds = shot_bounds if shot_bounds else [(0, b)]
    out = latent_mask.copy()

    for st, en in bounds:
        st_c = max(0, min(b, int(st)))
        en_c = max(st_c, min(b, int(en)))
        seg_n = en_c - st_c
        if seg_n <= 1:
            continue

        if video_vae_stride == "h3_17_5":
            chunk_start = 0
            while chunk_start < seg_n:
                chunk_end = min(seg_n, chunk_start + 17)
                t = chunk_start + 1
                while t < chunk_end:
                    t_end = min(chunk_end, t + 4)
                    grp_max = np.max(out[st_c + t : st_c + t_end], axis=0)
                    out[st_c + t : st_c + t_end] = grp_max[None, ...]
                    t = t_end
                chunk_start = chunk_end
        elif video_vae_stride in ("wan_4x", "ltx_8x"):
            stride = 4 if video_vae_stride == "wan_4x" else 8
            t = 1
            while t < seg_n:
                t_end = min(seg_n, t + stride)
                grp_max = np.max(out[st_c + t : st_c + t_end], axis=0)
                out[st_c + t : st_c + t_end] = grp_max[None, ...]
                t = t_end

    return out


def _build_generous_latent_mask_patch(
    latent_roi: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    h: int,
    w: int,
) -> tuple[int, int, int, int, np.ndarray] | None:
    if latent_roi.size == 0 or float(latent_roi.max()) < 0.05:
        return None
    dil_r = max(16, int(round(0.025 * max(h, w))))
    pad = dil_r + 8
    px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
    px1, py1 = min(w, x1 + pad), min(h, y1 + pad)
    pw, ph = px1 - px0, py1 - py0
    if pw < 8 or ph < 8:
        return None
    patch = np.zeros((ph, pw), dtype=np.uint8)
    patch[y0 - py0 : y1 - py0, x0 - px0 : x1 - px0] = (latent_roi > 0.25).astype(np.uint8)
    ds = 4
    sw, sh = max(8, pw // ds), max(8, ph // ds)
    r_s = max(2, int(round(dil_r / float(ds))))
    small = cv2.resize(patch, (sw, sh), interpolation=cv2.INTER_AREA)
    k = _get_ellipse_kernel(2 * r_s + 1)
    dil_s = cv2.dilate((small > 0).astype(np.uint8), k).astype(np.float32)
    dil_s = cv2.GaussianBlur(dil_s, (5, 5), 1.0)
    up = cv2.resize(dil_s, (pw, ph), interpolation=cv2.INTER_LINEAR)
    return (px0, py0, px1, py1, np.clip(up * np.float32(1.35), np.float32(0.0), np.float32(1.0)))


def _build_generous_latent_mask_roi(
    latent_roi: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    h: int,
    w: int,
) -> np.ndarray:
    out = np.zeros((h, w), dtype=np.float32)
    res = _build_generous_latent_mask_patch(latent_roi, x0, y0, x1, y1, h, w)
    if res is not None:
        px0, py0, px1, py1, up = res
        out[py0:py1, px0:px1] = up
    return out


def _extract_occ_roi(
    occ_frame: np.ndarray | None,
    occ_patch: tuple[int, int, int, int, np.ndarray] | None,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    *,
    occ_is_u8: bool,
) -> tuple[bool, np.ndarray | None]:
    if occ_patch is not None:
        px0, py0, px1, py1, p_arr = occ_patch
        ix0, iy0 = max(x0, px0), max(y0, py0)
        ix1, iy1 = min(x1, px1), min(y1, py1)
        if ix1 <= ix0 or iy1 <= iy0:
            return (False, None)
        sub_p = p_arr[iy0 - py0 : iy1 - py0, ix0 - px0 : ix1 - px0]
        if p_arr.dtype == np.uint8:
            if int(sub_p.max()) <= 2:
                return (False, None)
            roi = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
            roi[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = sub_p.astype(np.float32) * np.float32(1.0 / 255.0)
            return (True, roi)
        if float(sub_p.max()) <= 0.01:
            return (False, None)
        roi = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
        roi[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = sub_p
        return (True, roi)
    if occ_frame is None or occ_frame.size == 0:
        return (False, None)
    occ_raw = occ_frame[y0:y1, x0:x1]
    if occ_is_u8 and occ_raw.dtype == np.uint8:
        if int(occ_raw.max()) <= 2:
            return (False, None)
        return (True, occ_raw.astype(np.float32) * np.float32(1.0 / 255.0))
    if float(occ_raw.max()) <= 0.01:
        return (False, None)
    return (True, occ_raw)


def _sample_alpha_roi_crop(matte: Any, sx0: int, sy0: int, sx1: int, sy1: int) -> np.ndarray | None:
    """Sample an AlphaROI directly onto source crop [sy0:sy1, sx0:sx1] without allocating a full-frame mask."""
    if matte is None:
        return None
    m = getattr(matte, "mask_f32", None)
    if m is None or m.size == 0 or not bool(np.all(np.isfinite(m))):
        return None
    sh_c, sw_c = sy1 - sy0, sx1 - sx0
    if sh_c <= 0 or sw_c <= 0:
        return None
    out = np.zeros((sh_c, sw_c), dtype=np.float32)
    mx0, my0, mx1, my1 = int(matte.x0), int(matte.y0), int(matte.x1), int(matte.y1)
    ix0, iy0 = max(sx0, mx0), max(sy0, my0)
    ix1, iy1 = min(sx1, mx1), min(sy1, my1)
    if ix1 > ix0 and iy1 > iy0:
        sh_g, sw_g = m.shape[:2]
        gc_w = float(max(mx1 - mx0, 1))
        gc_h = float(max(my1 - my0, 1))
        if bool(getattr(matte, "is_external", False)) and sh_g == (my1 - my0) and sw_g == (mx1 - mx0):
            out[iy0 - sy0 : iy1 - sy0, ix0 - sx0 : ix1 - sx0] = np.clip(
                m[iy0 - my0 : iy1 - my0, ix0 - mx0 : ix1 - mx0], np.float32(0.0), np.float32(1.0)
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
            gx_m, gy_m = np.meshgrid(xs_g.astype(np.float32), ys_g.astype(np.float32))
            out[iy0 - sy0 : iy1 - sy0, ix0 - sx0 : ix1 - sx0] = np.clip(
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


def _sample_svf_field_to_roi(
    svf_res: Any,
    origin_x: float,
    origin_y: float,
    px_per_mm: float,
    frame_h: int,
    frame_w: int,
    *,
    compute_latent_mask: bool = True,
) -> tuple[int, int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Bilinearly sample an SVF inverse displacement & support grid onto a clamped pixel ROI in one remap."""
    if svf_res is None:
        return None
    ppm = float(px_per_mm)
    ox = float(origin_x)
    oy = float(origin_y)
    if not (math.isfinite(ppm) and ppm > 0.0 and math.isfinite(ox) and math.isfinite(oy)):
        return None

    u_min = float(svf_res.u_min)
    u_max = float(svf_res.u_max)
    v_min = float(svf_res.v_min)
    v_max = float(svf_res.v_max)
    if not (
        math.isfinite(u_min)
        and math.isfinite(u_max)
        and math.isfinite(v_min)
        and math.isfinite(v_max)
        and u_max > u_min
        and v_max > v_min
    ):
        return None

    du_inv = np.asarray(svf_res.du_inv_mm, dtype=np.float32)
    dv_inv = np.asarray(svf_res.dv_inv_mm, dtype=np.float32)
    sup_c = np.asarray(svf_res.support_coarse, dtype=np.float32)
    if du_inv.ndim != 2 or dv_inv.shape != du_inv.shape or sup_c.shape != du_inv.shape:
        return None
    gh, gw = du_inv.shape[:2]
    if gh < 2 or gw < 2:
        return None

    x0 = max(0, int(math.floor(ox + u_min * ppm)))
    x1 = min(int(frame_w), int(math.ceil(ox + u_max * ppm)))
    y0 = max(0, int(math.floor(oy + v_min * ppm)))
    y1 = min(int(frame_h), int(math.ceil(oy + v_max * ppm)))
    if (x1 - x0) < 8 or (y1 - y0) < 8:
        return None

    inv_ppm = np.float32(1.0 / max(ppm, 1e-6))
    xs = np.arange(x0, x1, dtype=np.float32)
    ys = np.arange(y0, y1, dtype=np.float32)
    u_mm = (xs - np.float32(ox)) * inv_ppm
    v_mm = (ys - np.float32(oy)) * inv_ppm
    gx = (u_mm - np.float32(u_min)) * np.float32((gw - 1) / max(u_max - u_min, 1e-6))
    gy = (v_mm - np.float32(v_min)) * np.float32((gh - 1) / max(v_max - v_min, 1e-6))
    map_x, map_y = np.meshgrid(gx, gy)

    n_ch = 4 if compute_latent_mask else 3
    packed = np.empty((gh, gw, n_ch), dtype=np.float32)
    packed[..., 0] = du_inv
    packed[..., 1] = dv_inv
    packed[..., 2] = sup_c
    if compute_latent_mask:
        lat_raw = getattr(svf_res, "latent_coarse", None)
        if lat_raw is not None:
            lat_c = np.asarray(lat_raw, dtype=np.float32)
            packed[..., 3] = lat_c if lat_c.shape == (gh, gw) else sup_c
        else:
            packed[..., 3] = sup_c

    sampled = cv2.remap(
        packed,
        map_x,
        map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    ppm_f32 = np.float32(ppm)
    dx_roi = (sampled[..., 0] * ppm_f32).astype(np.float32, copy=False)
    dy_roi = (sampled[..., 1] * ppm_f32).astype(np.float32, copy=False)
    support_roi = np.clip(sampled[..., 2], np.float32(0.0), np.float32(1.0)).astype(np.float32, copy=False)
    latent_roi = (
        np.clip(sampled[..., 3], np.float32(0.0), np.float32(1.0)).astype(np.float32, copy=False)
        if compute_latent_mask
        else np.zeros((0, 0), dtype=np.float32)
    )
    return (x0, y0, x1, y1, dx_roi, dy_roi, support_roi, latent_roi)


def _soft_cap_outward_1d(
    v: np.ndarray,
    dist_1d: np.ndarray,
    *,
    alpha: float = 0.72,
    s0: float = 0.50,
) -> np.ndarray:
    """C^2 soft-saturation bounding outward displacement v > 0 strictly below alpha * dist_1d.

    Exact identity wherever v <= s0 * alpha * dist_1d; vanishes smoothly to 0 at dist_1d == 0
    so remap coordinates stay inside frame boundaries with d(coord - v)/dcoord >= 1 - alpha.
    """
    lim = dist_1d * np.float32(alpha)
    knee = lim * np.float32(s0)
    exceed = v > knee
    if not bool(exceed.any()):
        return v
    m = lim * np.float32(1.0 - s0)
    r = np.maximum(v - knee, np.float32(0.0))
    capped = knee + (m * r) / np.maximum(np.hypot(m, r), np.float32(1e-12))
    return np.where(exceed, capped, v).astype(np.float32, copy=False)


def _apply_frame_border_guard(
    dx_roi: np.ndarray,
    dy_roi: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    frame_w: int,
    frame_h: int,
    *,
    alpha: float = 0.72,
    s0: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Smoothly bound outward displacements near full-frame borders (zero-overhead no-op on interior ROIs)."""
    if dx_roi.size == 0 or dy_roi.size == 0:
        return (dx_roi, dy_roi, False)
    if not (np.isfinite(dx_roi).all() and np.isfinite(dy_roi).all()):
        return (dx_roi, dy_roi, False)
    max_x = float(np.max(np.abs(dx_roi)))
    max_y = float(np.max(np.abs(dy_roi)))
    knee_fac = float(alpha * s0)
    need_l = max_x > (knee_fac * float(x0))
    need_r = max_x > (knee_fac * float(max(frame_w - x1, 0)))
    need_t = max_y > (knee_fac * float(y0))
    need_b = max_y > (knee_fac * float(max(frame_h - y1, 0)))
    if not (need_l or need_r or need_t or need_b):
        return (dx_roi, dy_roi, False)

    dx_out = dx_roi
    dy_out = dy_roi
    modified = False
    if need_l:
        d_l = np.arange(x0, x1, dtype=np.float32)[None, :]
        dx_new = _soft_cap_outward_1d(dx_out, d_l, alpha=alpha, s0=s0)
        if dx_new is not dx_out:
            dx_out = dx_new
            modified = True
    if need_r:
        d_r = (np.float32(frame_w - 1) - np.arange(x0, x1, dtype=np.float32))[None, :]
        neg_dx = -dx_out
        neg_new = _soft_cap_outward_1d(neg_dx, d_r, alpha=alpha, s0=s0)
        if neg_new is not neg_dx:
            dx_out = (-neg_new).astype(np.float32, copy=False)
            modified = True
    if need_t:
        d_t = np.arange(y0, y1, dtype=np.float32)[:, None]
        dy_new = _soft_cap_outward_1d(dy_out, d_t, alpha=alpha, s0=s0)
        if dy_new is not dy_out:
            dy_out = dy_new
            modified = True
    if need_b:
        d_b = (np.float32(frame_h - 1) - np.arange(y0, y1, dtype=np.float32))[:, None]
        neg_dy = -dy_out
        neg_new = _soft_cap_outward_1d(neg_dy, d_b, alpha=alpha, s0=s0)
        if neg_new is not neg_dy:
            dy_out = (-neg_new).astype(np.float32, copy=False)
            modified = True
    return (dx_out, dy_out, modified)


def _clipped_map_det_j_min(
    x_local: np.ndarray,
    y_local: np.ndarray,
    map_x: np.ndarray,
    map_y: np.ndarray,
) -> float:
    """Compute exact float64 4-corner + central minimum Jacobian determinant of actual float32 remap coordinates."""
    eff_dx = np.subtract(x_local, map_x, dtype=np.float64)
    eff_dy = np.subtract(y_local, map_y, dtype=np.float64)
    return compute_pixel_det_j_min(eff_dx, eff_dy)


def _scalar_clamp_det_j_preserving_bounds(
    dx_g: np.ndarray,
    dy_g: np.ndarray,
    x_local: np.ndarray,
    y_local: np.ndarray,
    map_x_max: np.float32,
    map_y_max: np.float32,
    *,
    floor: float = 0.20,
    target: float = 0.205,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, bool]:
    """Bisect scalar attenuation s in [0, 1] until exact float32 clipped remap satisfies det J >= floor."""
    zero32 = np.float32(0.0)
    dx_try = np.empty(dx_g.shape, dtype=np.float32)
    dy_try = np.empty(dy_g.shape, dtype=np.float32)
    mx_try = np.empty(dx_g.shape, dtype=np.float32)
    my_try = np.empty(dy_g.shape, dtype=np.float32)
    goal = max(float(floor), float(target))

    def _eval_scale(s_val: float) -> float:
        s32 = np.float32(s_val)
        np.multiply(dx_g, s32, out=dx_try)
        np.multiply(dy_g, s32, out=dy_try)
        np.subtract(x_local, dx_try, out=mx_try)
        np.subtract(y_local, dy_try, out=my_try)
        np.clip(mx_try, zero32, map_x_max, out=mx_try)
        np.clip(my_try, zero32, map_y_max, out=my_try)
        return _clipped_map_det_j_min(x_local, y_local, mx_try, my_try)

    mj1 = _eval_scale(1.0)
    if math.isfinite(mj1) and mj1 >= floor:
        mx_out = mx_try.copy()
        my_out = my_try.copy()
        edx = np.subtract(x_local, mx_out, dtype=np.float32)
        edy = np.subtract(y_local, my_out, dtype=np.float32)
        return (edx, edy, mx_out, my_out, mj1, False)

    lo = 0.0
    hi = 1.0
    best_target: tuple[np.ndarray, np.ndarray, float] | None = None
    best_floor: tuple[float, np.ndarray, np.ndarray, float] | None = None
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        mj_m = _eval_scale(mid)
        if math.isfinite(mj_m) and mj_m >= goal:
            lo = mid
            best_target = (mx_try.copy(), my_try.copy(), mj_m)
        else:
            if math.isfinite(mj_m) and mj_m >= floor:
                if best_floor is None or mid > best_floor[0]:
                    best_floor = (mid, mx_try.copy(), my_try.copy(), mj_m)
            hi = mid

    if best_target is not None:
        mx_out, my_out, mj_out = best_target
        edx = np.subtract(x_local, mx_out, dtype=np.float32)
        edy = np.subtract(y_local, my_out, dtype=np.float32)
        return (edx, edy, mx_out, my_out, mj_out, False)
    if best_floor is not None:
        _, mx_out, my_out, mj_out = best_floor
        edx = np.subtract(x_local, mx_out, dtype=np.float32)
        edy = np.subtract(y_local, my_out, dtype=np.float32)
        return (edx, edy, mx_out, my_out, mj_out, False)

    z = np.zeros(dx_g.shape, dtype=np.float32)
    mx0 = np.broadcast_to(x_local, dx_g.shape).astype(np.float32, copy=True)
    my0 = np.broadcast_to(y_local, dy_g.shape).astype(np.float32, copy=True)
    return (z, z.copy(), mx0, my0, 1.0, True)


def _write_comp_mask_dst(
    comp_mask_dst: np.ndarray | None,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    cm_roi: np.ndarray,
    cm_roi_u8: np.ndarray | None = None,
) -> None:
    if comp_mask_dst is None:
        return
    if comp_mask_dst.dtype == np.uint8:
        u8 = (
            cm_roi_u8
            if cm_roi_u8 is not None
            else np.clip(np.rint(cm_roi * np.float32(255.0)), np.float32(0.0), np.float32(255.0)).astype(np.uint8)
        )
        np.maximum(comp_mask_dst[y0:y1, x0:x1], u8, out=comp_mask_dst[y0:y1, x0:x1])
    else:
        np.maximum(comp_mask_dst[y0:y1, x0:x1], cm_roi, out=comp_mask_dst[y0:y1, x0:x1])


def _finalize_and_remap_roi(
    frame_img: np.ndarray,
    out_frame: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    dx_roi: np.ndarray,
    dy_roi: np.ndarray,
    chest_roi: np.ndarray,
    latent_roi: np.ndarray,
    occ_frame: np.ndarray | None,
    *,
    has_external_matte: bool,
    det_j_clamped: bool = False,
    profile_tear: bool = False,
    capture_field: bool = False,
    compute_latent_mask: bool = True,
    signed_dy_out: list[float] | None = None,
    occ_is_u8: bool = False,
    occ_patch: tuple[int, int, int, int, np.ndarray] | None = None,
    in_place_src: bool = False,
    comp_mask_dst: np.ndarray | None = None,
    latent_mask_dst: np.ndarray | None = None,
    return_full_masks: bool = True,
    ext_person_roi: np.ndarray | None = None,
    compositor_alpha_full: np.ndarray | None = None,
    compositor_matte: Any = None,
    shot_clean_plate: Any = None,
    shot_local_t: int = 0,
    zero_fallback_out: list[bool] | None = None,
    unobserved_disocc_out: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, bool, float, bool, float, float, tuple[np.ndarray, np.ndarray] | None]:
    """Unified all-yaw premultiplied compositor with pixel Jacobian guard and 2-tier clean-plate recovery."""
    _ = profile_tear
    h, w = frame_img.shape[:2]
    rh, rw = y1 - y0, x1 - x0
    frame_is_u8 = frame_img.dtype == np.uint8
    out_is_u8 = out_frame.dtype == np.uint8

    if rh <= 0 or rw <= 0:
        if signed_dy_out is not None:
            signed_dy_out.append(0.0)
        if unobserved_disocc_out is not None:
            unobserved_disocc_out.append(0.0)
        comp_empty = np.zeros((h, w), dtype=np.float32) if return_full_masks else np.zeros((0, 0), dtype=np.float32)
        lat_empty = (
            np.zeros((h, w), dtype=np.float32)
            if (return_full_masks and compute_latent_mask)
            else np.zeros((0, 0), dtype=np.float32)
        )
        captured = (dx_roi, dy_roi) if capture_field else None
        return (comp_empty, lat_empty, det_j_clamped, 0.0, False, 1.0, 0.0, captured)

    has_occ, occ_roi = _extract_occ_roi(occ_frame, occ_patch, x0, y0, x1, y1, occ_is_u8=occ_is_u8)

    if (not has_external_matte) and has_occ and occ_roi is not None:
        occ_dil = cv2.dilate((occ_roi > 0.35).astype(np.uint8), _ELLIPSE_5X5)
        dist_o = cv2.distanceTransform((occ_dil == 0).astype(np.uint8), cv2.DIST_L2, 5)
        ramp_o = float(np.clip(0.10 * min(rh, rw), 14.0, 22.0))
        keep_px = _smoothstep(dist_o / np.float32(ramp_o), 0.0, 1.0).astype(np.float32)
        dx_roi = dx_roi * keep_px
        dy_roi = dy_roi * keep_px

    ext_keep_bool: np.ndarray | None = None
    if ext_person_roi is not None:
        if ext_person_roi.shape != (rh, rw) or not bool(np.all(np.isfinite(ext_person_roi))):
            ext_keep_bool = np.zeros((rh, rw), dtype=bool)
        else:
            ext_keep_bool = ext_person_roi > np.float32(0.0)
        keep_ext = ext_keep_bool.astype(np.float32)
        dx_roi = dx_roi * keep_ext
        dy_roi = dy_roi * keep_ext
        chest_roi = chest_roi * keep_ext
        if compute_latent_mask and latent_roi.size > 0 and latent_roi.shape == (rh, rw):
            latent_roi = latent_roi * keep_ext

    dx_roi, dy_roi, _ = _apply_frame_border_guard(dx_roi, dy_roi, x0, y0, x1, y1, w, h)

    dx_roi, dy_roi, clamped_now, min_det_j_px, zero_fb = _clamp_pixel_det_j_roi_with_status(
        dx_roi, dy_roi, floor=0.20, target=0.205
    )
    if clamped_now:
        det_j_clamped = True
    if zero_fb and zero_fallback_out is not None:
        zero_fallback_out.append(True)

    if dx_roi.size:
        mag2 = dx_roi * dx_roi + dy_roi * dy_roi
        eff_disp_px = math.sqrt(float(mag2.max()))
    else:
        mag2 = None
        eff_disp_px = 0.0

    # Fast exact zero-motion identity bypass
    if eff_disp_px < 1e-4:
        if signed_dy_out is not None:
            signed_dy_out.append(0.0)
        if unobserved_disocc_out is not None:
            unobserved_disocc_out.append(0.0)
        comp_mask = np.zeros((h, w), dtype=np.float32) if return_full_masks else np.zeros((0, 0), dtype=np.float32)
        latent_mask = (
            np.zeros((h, w), dtype=np.float32)
            if (return_full_masks and compute_latent_mask)
            else np.zeros((0, 0), dtype=np.float32)
        )
        captured = (dx_roi, dy_roi) if capture_field else None
        return (comp_mask, latent_mask, det_j_clamped, 0.0, False, min_det_j_px, eff_disp_px, captured)

    max_shift = int(math.ceil(max(eff_disp_px, 2.0))) + 4
    sx0, sy0 = max(0, x0 - max_shift), max(0, y0 - max_shift)
    sx1, sy1 = min(w, x1 + max_shift), min(h, y1 + max_shift)

    x_local = np.arange(x0 - sx0, x1 - sx0, dtype=np.float32)[None, :]
    y_local = np.arange(y0 - sy0, y1 - sy0, dtype=np.float32)[:, None]
    map_x_max = np.float32(sx1 - sx0 - 1)
    map_y_max = np.float32(sy1 - sy0 - 1)

    map_x = np.empty((rh, rw), dtype=np.float32)
    np.subtract(x_local, dx_roi, out=map_x)
    map_y = np.empty((rh, rw), dtype=np.float32)
    np.subtract(y_local, dy_roi, out=map_y)

    needs_clip = (
        float(map_x.min()) < 0.0
        or float(map_x.max()) > float(map_x_max)
        or float(map_y.min()) < 0.0
        or float(map_y.max()) > float(map_y_max)
    )
    if needs_clip:
        np.clip(map_x, np.float32(0.0), map_x_max, out=map_x)
        np.clip(map_y, np.float32(0.0), map_y_max, out=map_y)

    min_j_eff = _clipped_map_det_j_min(x_local, y_local, map_x, map_y)
    remap_modified = needs_clip
    if not (math.isfinite(min_j_eff) and min_j_eff >= 0.20):
        det_j_clamped = True
        remap_modified = True
        if needs_clip:
            dx_base, dy_base, _ = _apply_frame_border_guard(dx_roi, dy_roi, x0, y0, x1, y1, w, h, alpha=0.70)
        else:
            dx_base, dy_base = dx_roi, dy_roi
        dx_clamped, dy_clamped, _, _, _, zero_fb_g = _scalar_clamp_det_j_preserving_bounds(
            dx_base, dy_base, x_local, y_local, map_x_max, map_y_max, floor=0.20, target=0.205
        )
        np.subtract(x_local, dx_clamped, out=map_x)
        np.subtract(y_local, dy_clamped, out=map_y)
        np.clip(map_x, np.float32(0.0), map_x_max, out=map_x)
        np.clip(map_y, np.float32(0.0), map_y_max, out=map_y)
        dx_roi = np.subtract(x_local, map_x, dtype=np.float32)
        dy_roi = np.subtract(y_local, map_y, dtype=np.float32)
        min_j_eff = _clipped_map_det_j_min(x_local, y_local, map_x, map_y)
        if not (math.isfinite(min_j_eff) and min_j_eff >= 0.20):
            dx_roi = np.zeros(dx_roi.shape, dtype=np.float32)
            dy_roi = np.zeros(dy_roi.shape, dtype=np.float32)
            map_x = np.broadcast_to(x_local, dx_roi.shape).astype(np.float32, copy=True)
            map_y = np.broadcast_to(y_local, dy_roi.shape).astype(np.float32, copy=True)
            min_j_eff = _clipped_map_det_j_min(x_local, y_local, map_x, map_y)
            zero_fb_g = True
        if zero_fb_g and zero_fallback_out is not None and not zero_fb:
            zero_fallback_out.append(True)
    elif needs_clip:
        det_j_clamped = True
        dx_roi = np.subtract(x_local, map_x, dtype=np.float32)
        dy_roi = np.subtract(y_local, map_y, dtype=np.float32)

    min_det_j_px = float(min_j_eff)
    if remap_modified:
        mag2 = dx_roi * dx_roi + dy_roi * dy_roi
        eff_disp_px = math.sqrt(float(mag2.max())) if dx_roi.size else 0.0
        if eff_disp_px < 1e-4:
            if signed_dy_out is not None:
                signed_dy_out.append(0.0)
            if unobserved_disocc_out is not None:
                unobserved_disocc_out.append(0.0)
            comp_mask = np.zeros((h, w), dtype=np.float32) if return_full_masks else np.zeros((0, 0), dtype=np.float32)
            latent_mask = (
                np.zeros((h, w), dtype=np.float32)
                if (return_full_masks and compute_latent_mask)
                else np.zeros((0, 0), dtype=np.float32)
            )
            captured = (dx_roi, dy_roi) if capture_field else None
            return (comp_mask, latent_mask, det_j_clamped, 0.0, False, min_det_j_px, eff_disp_px, captured)

    cm_roi = (
        chest_roi * np.clip(np.float32(1.0) - occ_roi, np.float32(0.0), np.float32(1.0))
        if occ_roi is not None
        else chest_roi
    )
    hole_frac = 0.0
    unobs_frac = 0.0

    # Resolve optional compositor alpha crop for unified all-yaw premultiplied compositing
    a0_src: np.ndarray | None = None
    if compositor_alpha_full is not None and compositor_alpha_full.shape[:2] == (h, w):
        cand_a = compositor_alpha_full[sy0:sy1, sx0:sx1]
        if cand_a.size and bool(np.all(np.isfinite(cand_a))):
            a0_src = np.clip(cand_a.astype(np.float32, copy=False), np.float32(0.0), np.float32(1.0))
    elif compositor_matte is not None:
        a0_src = _sample_alpha_roi_crop(compositor_matte, sx0, sy0, sx1, sy1)

    if a0_src is not None:
        if frame_is_u8:
            src_crop = np.ascontiguousarray(frame_img[sy0:sy1, sx0:sx1]).astype(np.float32) * np.float32(1.0 / 255.0)
            orig_roi = src_crop[y0 - sy0 : y1 - sy0, x0 - sx0 : x1 - sx0]
        else:
            src_view_f = frame_img[sy0:sy1, sx0:sx1]
            src_crop = (
                np.ascontiguousarray(src_view_f)
                if (not frame_img.flags.c_contiguous)
                else (src_view_f.copy() if in_place_src else src_view_f)
            )
            orig_roi = src_crop[y0 - sy0 : y1 - sy0, x0 - sx0 : x1 - sx0]

        oy_off, ox_off = y0 - sy0, x0 - sx0
        a0_roi = a0_src[oy_off : oy_off + rh, ox_off : ox_off + rw]
        a1_roi = cv2.remap(
            a0_src,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        a1_roi = np.clip(a1_roi, np.float32(0.0), np.float32(1.0))

        if has_external_matte and has_occ and occ_roi is not None:
            _, occ_src = _extract_occ_roi(occ_frame, occ_patch, sx0, sy0, sx1, sy1, occ_is_u8=occ_is_u8)
            if occ_src is None:
                occ_src = np.zeros((sy1 - sy0, sx1 - sx0), dtype=np.float32)
            occ_dil_src = cv2.dilate((occ_src > 0.25).astype(np.uint8), _ELLIPSE_5X5).astype(np.float32)
            w_src = a0_src * np.clip(np.float32(1.0) - occ_dil_src, np.float32(0.0), np.float32(1.0))
            w_den = cv2.remap(
                w_src,
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
            w_den = np.clip(w_den, np.float32(0.0), np.float32(1.0))
        else:
            w_src = a0_src
            w_den = a1_roi

        w_premul = cv2.remap(
            src_crop * w_src[..., None],
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        fg_w = np.where(
            w_den[..., None] >= np.float32(0.04),
            np.clip(w_premul / np.maximum(w_den[..., None], np.float32(0.04)), np.float32(0.0), np.float32(1.0)),
            orig_roi,
        )

        mag_px = np.sqrt(mag2) if mag2 is not None else np.zeros((rh, rw), dtype=np.float32)
        moved_sil = (mag2 > np.float32(0.0064)) if mag2 is not None else np.zeros((rh, rw), dtype=bool)
        if has_external_matte and has_occ and occ_roi is not None:
            fg_chest = (chest_roi > np.float32(0.20)) & (a1_roi >= np.float32(0.04))
            interior_holes = (w_den < np.float32(0.04)) & fg_chest & (occ_roi < np.float32(0.99)) & moved_sil
            chest_area = max(float(fg_chest.sum()), 1.0)
            hole_frac = float(interior_holes.sum()) / chest_area

        vacated = (
            (a0_roi > np.float32(0.02))
            & ((a0_roi - a1_roi) > np.float32(0.05))
            & (a1_roi < np.float32(0.98))
            & moved_sil
        )
        semi_shifted = (
            moved_sil
            & (a0_roi > np.float32(0.02))
            & (a1_roi < np.float32(0.99))
            & ((a0_roi - a1_roi) > np.float32(5e-3))
        )
        has_vac = bool(vacated.any())
        if has_vac or bool(semi_shifted.any()):
            req_mask = vacated if has_vac else semi_shifted
            if bool((a0_roi < np.float32(0.02)).any()) or not bool((a0_src < np.float32(0.02)).any()):
                B_roi, u_frac = resolve_clean_plate_roi(
                    orig_roi,
                    a0_roi,
                    shot_plate=shot_clean_plate,
                    lt=shot_local_t,
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                    vacated_mask=req_mask,
                )
            else:
                req_src = np.zeros(a0_src.shape, dtype=bool)
                req_src[oy_off : oy_off + rh, ox_off : ox_off + rw] = req_mask
                B_src, u_frac = resolve_clean_plate_roi(
                    src_crop,
                    a0_src,
                    shot_plate=shot_clean_plate,
                    lt=shot_local_t,
                    x0=sx0,
                    y0=sy0,
                    x1=sx1,
                    y1=sy1,
                    vacated_mask=req_src,
                )
                B_roi = B_src[oy_off : oy_off + rh, ox_off : ox_off + rw]
            unobs_frac = float(u_frac) if has_vac else 0.0
        else:
            B_roi = orig_roi
            unobs_frac = 0.0

        motion_gate = _smootherstep(mag_px, 0.08, 0.40)
        vac_w = _smootherstep(a0_roi - a1_roi, 0.005, 0.04) * motion_gate
        B_eff = orig_roi + (B_roi - orig_roi) * vac_w[..., None]
        comp = a1_roi[..., None] * fg_w + (np.float32(1.0) - a1_roi[..., None]) * B_eff
        comp = orig_roi + (comp - orig_roi) * motion_gate[..., None]
        if has_external_matte and has_occ and occ_roi is not None:
            occ_a = np.clip(occ_roi, np.float32(0.0), np.float32(1.0))[..., None]
            comp = comp * (np.float32(1.0) - occ_a) + orig_roi * occ_a

        write_mask = (
            moved_sil
            & ((a0_roi > np.float32(0.01)) | (a1_roi > np.float32(0.01)))
            & ((cm_roi > np.float32(1e-4)) | (a1_roi > np.float32(0.01)) | vacated)
        )
        if has_external_matte and has_occ and occ_roi is not None:
            write_mask = write_mask & (occ_roi < np.float32(0.999))
        if ext_keep_bool is not None:
            write_mask = write_mask & ext_keep_bool

        if compute_latent_mask and latent_roi.size > 0 and latent_roi.shape == (rh, rw):
            latent_roi = np.maximum(latent_roi, vacated.astype(np.float32))
            latent_roi = np.maximum(latent_roi, (a1_roi * moved_sil.astype(np.float32)) * np.float32(0.5))
            if ext_keep_bool is not None:
                latent_roi = np.where(ext_keep_bool, latent_roi, np.float32(0.0))

        cm_roi = np.where(
            write_mask,
            np.clip(np.maximum(cm_roi, np.maximum(a0_roi, a1_roi)), np.float32(0.0), np.float32(1.0)),
            np.float32(0.0),
        )

        if out_is_u8:
            roi_u8_out = np.clip(np.rint(comp * np.float32(255.0)), np.float32(0.0), np.float32(255.0)).astype(
                np.uint8
            )
            if bool(write_mask.any()):
                out_roi_view = out_frame[y0:y1, x0:x1]
                if out_frame.flags.c_contiguous and out_roi_view.strides[-1] == 1:
                    cv2.copyTo(roi_u8_out, write_mask.view(np.uint8), out_roi_view)
                else:
                    out_roi_view[write_mask] = roi_u8_out[write_mask]
            _write_comp_mask_dst(comp_mask_dst, y0, y1, x0, x1, cm_roi)
        else:
            if bool(write_mask.any()):
                out_roi_view = out_frame[y0:y1, x0:x1]
                out_roi_view[write_mask] = np.clip(comp[write_mask], np.float32(0.0), np.float32(1.0))
            _write_comp_mask_dst(comp_mask_dst, y0, y1, x0, x1, cm_roi)
    elif frame_is_u8 and out_is_u8 and not (has_external_matte and has_occ):
        src_view_u8 = frame_img[sy0:sy1, sx0:sx1]
        src_crop_u8 = (
            np.ascontiguousarray(src_view_u8)
            if (not frame_img.flags.c_contiguous)
            else (src_view_u8.copy() if in_place_src else src_view_u8)
        )
        warped_u8 = cv2.remap(
            src_crop_u8, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        cm_roi_u8 = np.clip(np.rint(cm_roi * np.float32(255.0)), np.float32(0.0), np.float32(255.0)).astype(np.uint8)
        moved = (mag2 > np.float32(1e-8)) if mag2 is not None else np.zeros((rh, rw), dtype=bool)
        write_mask = (cm_roi_u8 > 0) & moved
        if ext_keep_bool is not None:
            write_mask = write_mask & ext_keep_bool
            cm_roi = np.where(ext_keep_bool, cm_roi, np.float32(0.0))
            cm_roi_u8 = np.where(ext_keep_bool, cm_roi_u8, np.uint8(0))
        if bool(write_mask.any()):
            out_roi_view = out_frame[y0:y1, x0:x1]
            if out_frame.flags.c_contiguous and out_roi_view.strides[-1] == 1:
                cv2.copyTo(warped_u8, write_mask.view(np.uint8), out_roi_view)
            else:
                out_roi_view[write_mask] = warped_u8[write_mask]
        _write_comp_mask_dst(comp_mask_dst, y0, y1, x0, x1, cm_roi, cm_roi_u8=cm_roi_u8)
    else:
        if frame_is_u8:
            src_crop = np.ascontiguousarray(frame_img[sy0:sy1, sx0:sx1]).astype(np.float32) * np.float32(1.0 / 255.0)
            orig_roi = src_crop[y0 - sy0 : y1 - sy0, x0 - sx0 : x1 - sx0]
        else:
            src_view_f = frame_img[sy0:sy1, sx0:sx1]
            src_crop = (
                np.ascontiguousarray(src_view_f)
                if (not frame_img.flags.c_contiguous)
                else (src_view_f.copy() if in_place_src else src_view_f)
            )
            orig_roi = src_crop[y0 - sy0 : y1 - sy0, x0 - sx0 : x1 - sx0]

        if has_external_matte and has_occ and occ_roi is not None:
            _, occ_src = _extract_occ_roi(occ_frame, occ_patch, sx0, sy0, sx1, sy1, occ_is_u8=occ_is_u8)
            if occ_src is None:
                occ_src = np.zeros((sy1 - sy0, sx1 - sx0), dtype=np.float32)
            alpha_dil = cv2.dilate((occ_src > 0.25).astype(np.uint8), _ELLIPSE_5X5).astype(np.float32)
            w_bg = np.clip(np.float32(1.0) - alpha_dil, np.float32(0.0), np.float32(1.0))

            weighted_img = src_crop * w_bg[..., None]
            num_roi = cv2.remap(
                weighted_img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            den_roi = cv2.remap(w_bg, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

            valid_den = den_roi >= np.float32(0.05)
            warped_clean = np.where(
                valid_den[..., None],
                np.clip(num_roi / np.maximum(den_roi[..., None], np.float32(0.05)), np.float32(0.0), np.float32(1.0)),
                orig_roi,
            )

            moved_sig = (np.abs(dx_roi) >= np.float32(0.1)) | (np.abs(dy_roi) >= np.float32(0.1))
            interior_holes = (
                (~valid_den) & (chest_roi > np.float32(0.20)) & (occ_roi < np.float32(0.99)) & moved_sig
            )
            chest_area = max(float((chest_roi > np.float32(0.20)).sum()), 1.0)
            hole_frac = float(interior_holes.sum()) / chest_area
            if bool(interior_holes.any()):
                fill_mask = (interior_holes | (~valid_den)).astype(np.float32)
                hole_alpha = fill_mask if bool((fill_mask < np.float32(0.02)).any()) else interior_holes.astype(np.float32)
                inp_f32, _ = build_eroded_pull_push_plate(warped_clean, hole_alpha, erode_ksize=3)
                warped_clean = np.where(interior_holes[..., None], inp_f32, warped_clean)

            warped_clean = np.where(moved_sig[..., None], warped_clean, orig_roi)

            occ_a = np.clip(occ_roi, np.float32(0.0), np.float32(1.0))[..., None]
            out_roi = warped_clean * (np.float32(1.0) - occ_a) + orig_roi * occ_a
            out_roi = np.clip(np.where(occ_a >= np.float32(0.999), orig_roi, out_roi), np.float32(0.0), np.float32(1.0))
            write_f32 = moved_sig & (occ_roi < np.float32(0.999))
            if not out_is_u8:
                write_f32 = write_f32 & (cm_roi > np.float32(1e-6))
            if ext_keep_bool is not None:
                write_f32 = write_f32 & ext_keep_bool
                cm_roi = np.where(ext_keep_bool, cm_roi, np.float32(0.0))
        else:
            warped_roi = cv2.remap(
                src_crop, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            moved = (mag2 > np.float32(1e-8)) if mag2 is not None else np.zeros((rh, rw), dtype=bool)
            write_f32 = moved if out_is_u8 else ((cm_roi > np.float32(1e-6)) & moved)
            if ext_keep_bool is not None:
                write_f32 = write_f32 & ext_keep_bool
                cm_roi = np.where(ext_keep_bool, cm_roi, np.float32(0.0))
            out_roi = np.clip(warped_roi, np.float32(0.0), np.float32(1.0))

        if out_is_u8:
            cm_roi_u8 = np.clip(np.rint(cm_roi * np.float32(255.0)), np.float32(0.0), np.float32(255.0)).astype(
                np.uint8
            )
            roi_u8_out = np.clip(np.rint(out_roi * np.float32(255.0)), np.float32(0.0), np.float32(255.0)).astype(
                np.uint8
            )
            roi_mask = (cm_roi_u8 > 0) & write_f32
            if bool(roi_mask.any()):
                out_roi_view = out_frame[y0:y1, x0:x1]
                if out_frame.flags.c_contiguous and out_roi_view.strides[-1] == 1:
                    cv2.copyTo(roi_u8_out, roi_mask.view(np.uint8), out_roi_view)
                else:
                    out_roi_view[roi_mask] = roi_u8_out[roi_mask]
            _write_comp_mask_dst(comp_mask_dst, y0, y1, x0, x1, cm_roi, cm_roi_u8=cm_roi_u8)
        else:
            if bool(write_f32.any()):
                out_roi_view = out_frame[y0:y1, x0:x1]
                out_roi_view[write_f32] = out_roi[write_f32]
            _write_comp_mask_dst(comp_mask_dst, y0, y1, x0, x1, cm_roi)

    if latent_mask_dst is not None and compute_latent_mask:
        l_patch = _build_generous_latent_mask_patch(latent_roi, x0, y0, x1, y1, h, w)
        if l_patch is not None:
            px0, py0, px1, py1, up = l_patch
            if latent_mask_dst.dtype == np.uint8:
                up_u8 = np.clip(np.rint(up * np.float32(255.0)), np.float32(0.0), np.float32(255.0)).astype(np.uint8)
                np.maximum(latent_mask_dst[py0:py1, px0:px1], up_u8, out=latent_mask_dst[py0:py1, px0:px1])
            else:
                np.maximum(latent_mask_dst[py0:py1, px0:px1], up, out=latent_mask_dst[py0:py1, px0:px1])

    if return_full_masks:
        comp_mask = np.zeros((h, w), dtype=np.float32)
        comp_mask[y0:y1, x0:x1] = cm_roi
        latent_mask = (
            _build_generous_latent_mask_roi(latent_roi, x0, y0, x1, y1, h, w)
            if compute_latent_mask
            else np.zeros((0, 0), dtype=np.float32)
        )
    else:
        comp_mask = np.zeros((0, 0), dtype=np.float32)
        latent_mask = np.zeros((0, 0), dtype=np.float32)

    if signed_dy_out is not None:
        signed_dy_out.append(_signed_dy_from_roi(dx_roi, dy_roi, mag2=mag2))
    if unobserved_disocc_out is not None:
        unobserved_disocc_out.append(float(unobs_frac))
    captured = (dx_roi, dy_roi) if capture_field else None
    return (comp_mask, latent_mask, det_j_clamped, hole_frac, False, min_det_j_px, eff_disp_px, captured)
