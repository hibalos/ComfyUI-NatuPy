"""Unified all-yaw premultiplied compositor, SVF ROI sampler, occlusion hysteresis, and latent mask builder."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from .clean_plate import (
    _array_is_finite,
    _run_cropped_tier2_pull_push,
    _smootherstep,
    _validate_and_apply_t1_exposure_gain,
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

_RECT_7X7 = np.ones((7, 7), dtype=np.uint8)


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
    *,
    in_place: bool = False,
) -> np.ndarray:
    """Group generous near-binary latent_mask temporally by causal VAE stride strictly within each shot."""
    b = int(latent_mask.shape[0])
    if b <= 1 or video_vae_stride == "pixel_1x":
        return latent_mask

    bounds = shot_bounds if shot_bounds else [(0, b)]
    out = latent_mask if in_place else latent_mask.copy()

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
    # Use {0, 255} uint8 before INTER_AREA downscale so 1-2 px vacated crescents never truncate to 0!
    patch[y0 - py0 : y1 - py0, x0 - px0 : x1 - px0] = np.where(
        latent_roi > np.float32(0.25), np.uint8(255), np.uint8(0)
    )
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
    """Sample an AlphaROI directly onto source crop [sy0:sy1, sx0:sx1] via resize/warpAffine (zero meshgrid)."""
    if matte is None:
        return None
    m = getattr(matte, "mask_f32", None)
    if m is None or m.size == 0 or not _array_is_finite(m):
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
        ow, oh = ix1 - ix0, iy1 - iy0
        gc_w = float(max(mx1 - mx0, 1))
        gc_h = float(max(my1 - my0, 1))
        m_f32 = m.astype(np.float32, copy=False)
        if sh_g == (my1 - my0) and sw_g == (mx1 - mx0):
            out[iy0 - sy0 : iy1 - sy0, ix0 - sx0 : ix1 - sx0] = np.clip(
                m_f32[iy0 - my0 : iy1 - my0, ix0 - mx0 : ix1 - mx0], np.float32(0.0), np.float32(1.0)
            )
        elif ix0 == mx0 and ix1 == mx1 and iy0 == my0 and iy1 == my1:
            out[iy0 - sy0 : iy1 - sy0, ix0 - sx0 : ix1 - sx0] = np.clip(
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
            out[iy0 - sy0 : iy1 - sy0, ix0 - sx0 : ix1 - sx0] = np.clip(
                cv2.warpAffine(
                    m_f32,
                    m_aff,
                    (ow, oh),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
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
    """Tight-crop and subpixel-aligned float32 bilinearly sample an SVF grid onto a pixel ROI via cv2.resize."""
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

    lat_c: np.ndarray | None = None
    if compute_latent_mask:
        lat_raw = getattr(svf_res, "latent_coarse", None)
        if lat_raw is not None:
            cand_l = np.asarray(lat_raw, dtype=np.float32)
            lat_c = cand_l if cand_l.shape == (gh, gw) else sup_c
        else:
            lat_c = sup_c

    # Tight-crop to non-zero coarse bbox + 2-cell zero pad
    nz = (np.abs(du_inv) > np.float32(1e-6)) | (np.abs(dv_inv) > np.float32(1e-6)) | (sup_c > np.float32(1e-6))
    if lat_c is not None:
        nz = nz | (lat_c > np.float32(1e-6))
    ys_nz, xs_nz = np.nonzero(nz)
    if ys_nz.size == 0:
        return None

    gy0 = max(0, int(ys_nz.min()) - 2)
    gy1 = min(gh - 1, int(ys_nz.max()) + 2)
    gx0 = max(0, int(xs_nz.min()) - 2)
    gx1 = min(gw - 1, int(xs_nz.max()) + 2)
    if gy1 <= gy0:
        gy0 = max(0, gy0 - 1)
        gy1 = min(gh - 1, gy0 + 1)
    if gx1 <= gx0:
        gx0 = max(0, gx0 - 1)
        gx1 = min(gw - 1, gx0 + 1)
    ch = gy1 - gy0 + 1
    cw = gx1 - gx0 + 1

    step_u = (u_max - u_min) / float(gw - 1)
    step_v = (v_max - v_min) / float(gh - 1)
    u_lo = u_min + float(gx0) * step_u
    v_lo = v_min + float(gy0) * step_v

    # Pixel bounds aligned to OpenCV cv2.resize center convention:
    # grid node k in [0..cw-1] sits at pixel x = ox + (u_lo + k * step_u) * ppm,
    # so cell edges [-0.5, cw - 0.5] map to [x_s_f - 0.5, x_e_f - 0.5].
    x_s_f = ox + (u_lo - 0.5 * step_u) * ppm + 0.5
    x_e_f = ox + (u_lo + (float(cw) - 0.5) * step_u) * ppm + 0.5
    y_s_f = oy + (v_lo - 0.5 * step_v) * ppm + 0.5
    y_e_f = oy + (v_lo + (float(ch) - 0.5) * step_v) * ppm + 0.5

    x_s = int(math.floor(x_s_f))
    x_e = int(math.ceil(x_e_f))
    y_s = int(math.floor(y_s_f))
    y_e = int(math.ceil(y_e_f))

    x0 = max(0, x_s)
    x1 = min(int(frame_w), x_e)
    y0 = max(0, y_s)
    y1 = min(int(frame_h), y_e)
    if (x1 - x0) < 8 or (y1 - y0) < 8:
        return None

    # When clipped at frame edges, keep 1 coarse cell of off-screen pad during cv2.resize
    # so OpenCV's half-cell edge clamp never flattens active gradients at frame borders.
    pad_cx = max(1, int(math.ceil(0.6 * step_u * ppm)))
    pad_cy = max(1, int(math.ceil(0.6 * step_v * ppm)))
    xa0 = max(x_s, x0 - pad_cx) if x0 > x_s else x0
    xa1 = min(x_e, x1 + pad_cx) if x1 < x_e else x1
    ya0 = max(y_s, y0 - pad_cy) if y0 > y_s else y0
    ya1 = min(y_e, y1 + pad_cy) if y1 < y_e else y1
    wa = xa1 - xa0
    ha = ya1 - ya0

    n_ch = 4 if compute_latent_mask else 3
    crop = np.empty((ch, cw, n_ch), dtype=np.float32)
    crop[..., 0] = du_inv[gy0 : gy1 + 1, gx0 : gx1 + 1]
    crop[..., 1] = dv_inv[gy0 : gy1 + 1, gx0 : gx1 + 1]
    crop[..., 2] = sup_c[gy0 : gy1 + 1, gx0 : gx1 + 1]
    if compute_latent_mask and lat_c is not None:
        crop[..., 3] = lat_c[gy0 : gy1 + 1, gx0 : gx1 + 1]

    # Pre-align tiny (ch x cw) coarse grid to exact subpixel cv2.resize centers (zero 5-bit remap quantization!)
    inv_ppm = np.float32(1.0 / max(ppm, 1e-6))
    inv_step_u = np.float32(1.0 / max(step_u, 1e-6))
    inv_step_v = np.float32(1.0 / max(step_v, 1e-6))

    jx = (np.arange(cw, dtype=np.float32) + np.float32(0.5)) * np.float32(float(wa) / float(cw)) - np.float32(0.5)
    jy = (np.arange(ch, dtype=np.float32) + np.float32(0.5)) * np.float32(float(ha) / float(ch)) - np.float32(0.5)
    gx_k = (((np.float32(xa0) + jx - np.float32(ox)) * inv_ppm) - np.float32(u_lo)) * inv_step_u
    gy_k = (((np.float32(ya0) + jy - np.float32(oy)) * inv_ppm) - np.float32(v_lo)) * inv_step_v

    # Separable exact float32 bilinear on tiny (ch x cw x n_ch) with zero border outside [0..cw-1, 0..ch-1]
    gy_c = np.clip(gy_k, np.float32(0.0), np.float32(ch - 1))
    gx_c = np.clip(gx_k, np.float32(0.0), np.float32(cw - 1))
    iy0 = np.minimum(gy_c.astype(np.intp), ch - 2)
    ix0 = np.minimum(gx_c.astype(np.intp), cw - 2)
    wy = (gy_c - iy0.astype(np.float32))[:, None, None]
    wx = (gx_c - ix0.astype(np.float32))[None, :, None]
    # Border-constant attenuation for coordinates slightly outside [0, ch-1] / [0, cw-1]
    my_in = np.clip(np.float32(1.0) - np.maximum(np.float32(0.0), np.maximum(-gy_k, gy_k - np.float32(ch - 1))), np.float32(0.0), np.float32(1.0))[:, None, None]
    mx_in = np.clip(np.float32(1.0) - np.maximum(np.float32(0.0), np.maximum(-gx_k, gx_k - np.float32(cw - 1))), np.float32(0.0), np.float32(1.0))[None, :, None]
    tmp_y = (crop[iy0] * (np.float32(1.0) - wy) + crop[iy0 + 1] * wy) * my_in
    aligned = (tmp_y[:, ix0] * (np.float32(1.0) - wx) + tmp_y[:, ix0 + 1] * wx) * mx_in

    sampled_full = cv2.resize(aligned, (wa, ha), interpolation=cv2.INTER_LINEAR)
    if ya0 != y0 or ya1 != y1 or xa0 != x0 or xa1 != x1:
        sampled = sampled_full[y0 - ya0 : y1 - ya0, x0 - xa0 : x1 - xa0]
    else:
        sampled = sampled_full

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
    if not (_array_is_finite(dx_roi) and _array_is_finite(dy_roi)):
        return (dx_roi, dy_roi, False)
    max_x = max(abs(float(dx_roi.min())), abs(float(dx_roi.max())))
    max_y = max(abs(float(dy_roi.min())), abs(float(dy_roi.max())))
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


def _smootherstep_f32(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Fast strictly-float32 C2 quintic smootherstep (avoids float64 upcast in hot ROI loops)."""
    inv = np.float32(1.0 / (hi - lo))
    t = np.subtract(x, np.float32(lo))
    t *= inv
    np.clip(t, np.float32(0.0), np.float32(1.0), out=t)
    p = np.multiply(t, np.float32(6.0))
    p -= np.float32(15.0)
    p *= t
    p += np.float32(10.0)
    p *= t
    p *= t
    p *= t
    return p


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


def _sample_and_match_tier1_crop(
    src_f32: np.ndarray,
    a0_bg_src: np.ndarray,
    shot_plate: Any,
    lt: int,
    sx0: int,
    sy0: int,
    sx1: int,
    sy1: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Sample Tier-1 ShotCleanPlate on [sy0:sy1, sx0:sx1] with exact exposure matching & MAE gating."""
    if shot_plate is None:
        return (None, None)
    bg_t1, valid_t1 = shot_plate.sample_for_frame(lt, sx0, sy0, sx1, sy1)
    if bg_t1.size == 0 or valid_t1.size == 0 or not bool(valid_t1.any()):
        return (None, None)

    sh_s, sw_s = src_f32.shape[:2]
    if bg_t1.shape[:2] != (sh_s, sw_s) or valid_t1.shape[:2] != (sh_s, sw_s):
        return (None, None)

    bg_fin = (
        np.all(np.isfinite(bg_t1), axis=-1)
        if not _array_is_finite(bg_t1)
        else np.ones((sh_s, sw_s), dtype=bool)
    )
    valid_clean = valid_t1.astype(bool, copy=False) & bg_fin
    if not bool(valid_clean.any()):
        return (None, None)

    src_fin = (
        np.all(np.isfinite(src_f32), axis=-1)
        if not _array_is_finite(src_f32)
        else np.ones((sh_s, sw_s), dtype=bool)
    )
    alpha_ext = (
        (np.isfinite(a0_bg_src) & (a0_bg_src < np.float32(0.02)))
        if not _array_is_finite(a0_bg_src)
        else (a0_bg_src < np.float32(0.02))
    )
    ext_raw_b = alpha_ext & valid_clean & src_fin
    ext_shared = cv2.erode(ext_raw_b.astype(np.uint8), _get_ellipse_kernel(3)) > 0

    use_t1, bg_t1 = _validate_and_apply_t1_exposure_gain(src_f32, bg_t1, ext_shared)
    if not use_t1:
        return (None, None)
    return (bg_t1, valid_clean)


def _decontaminate_premul_fg(
    src_crop: np.ndarray,
    a0_src: np.ndarray,
    occ_excl_src: np.ndarray | None = None,
    bg_plate_src: np.ndarray | None = None,
    bg_plate_valid_src: np.ndarray | None = None,
    *,
    active_src_mask: np.ndarray | None = None,
    premul_base: np.ndarray | None = None,
    occ_bg_src: np.ndarray | None = None,
    return_full_pp: bool = False,
) -> tuple[np.ndarray | None, ...]:
    """Compute division-free color-decontaminated premultiplied FG and per-pixel reliability map.

    Returns (premul_fg, rel_src, premul_full_dec, has_bg_src, ext_bg_src, ext_bg_valid_src):
    - premul_fg: reliability-blended premultiplied FG for tangential/general motion (exact on Tier-1,
      flat, smooth linear gradient, and mild sensor grain; preserves orig_roi on high-contrast texture).
    - rel_src: tangential reliability in [0, 1] (or None if no decontamination was applied).
    - premul_full_dec / has_bg_src: populated ONLY when exterior exists without full-crop clean plate
      (rel_src < 1), so normal-to-silhouette expanding/contracting edges still use fully decontaminated FG
      to reduce double-compositing halos while pure tangential slides stay crisp on orig_roi.
    - ext_bg_src / ext_bg_valid_src: exact Tier-2 exterior background estimate used during decontamination,
      returned so the destination compositor reuses the IDENTICAL background estimate (zero mismatch halo
      on tangential linear gradients!).
    - Optional `active_src_mask` restricts Tier-2 decontamination strictly to the exact 4x4 cubic tap
      support of pixels with `dec_eff > 1e-4`, avoiding wasted pull-push work on solid torso interiors.
    - When `return_full_pp=True`, appends the full-`src_crop` far_semi pull-push result (`full_pp_src` or None).
    """
    premul = premul_base if premul_base is not None else (src_crop * a0_src[..., None])
    sh_s, sw_s = a0_src.shape[:2]
    full_pp_src: np.ndarray | None = None

    def _ret(res6: tuple[Any, ...]) -> tuple[Any, ...]:
        return res6 + (full_pp_src,) if return_full_pp else res6

    plate_valid: np.ndarray | None = None
    if (
        bg_plate_src is not None
        and bg_plate_src.ndim == 3
        and bg_plate_src.shape[:2] == (sh_s, sw_s)
        and bg_plate_src.shape[2] >= 3
    ):
        if bg_plate_valid_src is not None:
            if bg_plate_valid_src.shape[:2] == (sh_s, sw_s):
                plate_valid = bg_plate_valid_src.astype(bool, copy=False)
        else:
            plate_valid = np.ones((sh_s, sw_s), dtype=bool)
        if plate_valid is not None and not _array_is_finite(bg_plate_src[..., :3]):
            plate_valid = plate_valid & np.all(np.isfinite(bg_plate_src[..., :3]), axis=-1)
        if plate_valid is not None and not bool(plate_valid.any()):
            plate_valid = None

    has_plate = plate_valid is not None
    all_plate = has_plate and bool(plate_valid.all())

    occ_bg_eff = occ_bg_src if occ_bg_src is not None else occ_excl_src
    ext_b = a0_src < np.float32(0.02)
    if occ_bg_eff is not None:
        occ_ext_thr = np.float32(0.02) if occ_bg_src is not None else np.float32(0.25)
        ext_b = ext_b & (occ_bg_eff < occ_ext_thr)
    has_ext = (not all_plate) and bool(ext_b.any())

    need_ext_mask = (~plate_valid) if has_plate else np.ones((sh_s, sw_s), dtype=bool)
    semi_full = (a0_src > np.float32(0.015)) & (a0_src < np.float32(0.999))
    semi = semi_full & active_src_mask if active_src_mask is not None else semi_full
    need_ext_semi = semi & need_ext_mask
    need_ext_semi_full = semi_full & need_ext_mask
    has_ext_eval = has_ext and (
        bool(need_ext_semi.any())
        or (
            active_src_mask is not None
            and bool(need_ext_semi_full.any())
            and bool((need_ext_mask & active_src_mask).any())
        )
    )
    if (not bool(semi.any())) and (not has_ext_eval):
        return _ret((premul, None, None, None, None, None))
    if (not has_plate) and (not has_ext):
        return _ret((premul, None, None, None, None, None))

    rel_src = np.zeros((sh_s, sw_s), dtype=np.float32)
    has_bg_src = np.zeros((sh_s, sw_s), dtype=np.float32)
    premul_dec = premul.copy()
    ext_bg_src: np.ndarray | None = None
    ext_bg_valid_src: np.ndarray | None = None

    # Priority 1: Exact measured clean plate (Tier-1 ShotCleanPlate or static still-canvas bg_plate_f32)
    sc_flat = src_crop.reshape(-1, 3)
    a0_flat = a0_src.ravel()
    pre_flat = premul_dec.reshape(-1, 3)

    def _decon_w_idx(idx: np.ndarray) -> np.ndarray:
        a_v = a0_flat[idx]
        t = np.clip((a_v - np.float32(0.015)) * np.float32(1.0 / 0.02), np.float32(0.0), np.float32(1.0))
        return t * t * t * (np.float32(10.0) + t * (np.float32(-15.0) + np.float32(6.0) * t))

    if has_plate:
        assert bg_plate_src is not None and plate_valid is not None
        rel_src[plate_valid] = np.float32(1.0)
        has_bg_src[plate_valid] = np.float32(1.0)
        plate_semi = semi & plate_valid
        if bool(plate_semi.any()):
            idx_p = np.flatnonzero(plate_semi)
            bg_est_p = np.clip(bg_plate_src[..., :3].reshape(-1, 3)[idx_p], np.float32(0.0), np.float32(1.0))
            a_sub = a0_flat[idx_p, None]
            w_sub = _decon_w_idx(idx_p)[:, None]
            p_dec = np.clip(
                sc_flat[idx_p] - (np.float32(1.0) - a_sub) * bg_est_p,
                np.float32(0.0),
                a_sub,
            )
            cur_p = pre_flat[idx_p]
            pre_flat[idx_p] = cur_p + w_sub * (p_dec - cur_p)

    # Priority 2: Tier-2 exterior estimation on non-plate pixels.
    # Without an exact measured clean plate, background underneath semi-transparent pixels (a > 0)
    # is physically unobservable, so keep rel_src = 0.0 (preserving exact tangential compositing
    # across flat, gradient, grain, AND arbitrary localized/multi-scale/interior-onset textures with
    # zero threshold discontinuity!) while setting has_bg_src = 1.0 so normal-to-silhouette motion
    # (|a1 - a0| > 0) smoothly applies full decontamination to eliminate expanding/contracting halos.
    if has_ext_eval:
        # Preserve EXACT full-domain 3x3 erosion + fallback semantics on 1-ch uint8 (~15 us),
        # then crop ONLY the expensive 4-ch float32 GaussianBlur(sigma=3.0, kernel radius=12px)
        # with pad=13px strictly around the active evaluation bbox (exact 0.0 difference vs full blur!).
        ext_u8 = ext_b.astype(np.uint8)
        ext_eroded = cv2.erode(ext_u8, _get_ellipse_kernel(3))
        if not bool(ext_eroded.any()):
            ext_eroded = ext_u8

        use_sub_blur = False
        by0 = by1 = bx0 = bx1 = gy0 = gy1 = gx0 = gx1 = 0
        if active_src_mask is not None:
            blur_eval_mask = need_ext_semi | (need_ext_mask & active_src_mask)
            ns_y, ns_x = np.nonzero(blur_eval_mask)
            by0, by1 = int(ns_y.min()), int(ns_y.max()) + 1
            bx0, bx1 = int(ns_x.min()), int(ns_x.max()) + 1
            gy0, gy1 = max(0, by0 - 13), min(sh_s, by1 + 13)
            gx0, gx1 = max(0, bx0 - 13), min(sw_s, bx1 + 13)
            use_sub_blur = ((gy1 - gy0) * (gx1 - gx0)) < int(0.80 * sh_s * sw_s)

        if use_sub_blur:
            bg_den = np.zeros((sh_s, sw_s), dtype=np.float32)
            bg_fit_rgb = np.zeros((sh_s, sw_s, 3), dtype=np.float32)
            ext_er_s = ext_eroded[gy0:gy1, gx0:gx1]
            if bool(ext_er_s.any()):
                ext_f_s = ext_er_s.astype(np.float32)
                ext_4_s = np.empty((gy1 - gy0, gx1 - gx0, 4), dtype=np.float32)
                ext_4_s[..., :3] = src_crop[gy0:gy1, gx0:gx1] * ext_f_s[..., None]
                ext_4_s[..., 3] = ext_f_s
                blur_4_s = cv2.GaussianBlur(ext_4_s, (0, 0), sigmaX=3.0, sigmaY=3.0)
                iy0_s, iy1_s = by0 - gy0, by1 - gy0
                ix0_s, ix1_s = bx0 - gx0, bx1 - gx0
                bg_den_in = blur_4_s[iy0_s:iy1_s, ix0_s:ix1_s, 3]
                bg_fit_den_in = np.maximum(bg_den_in, np.float32(1e-3))
                bg_fit_rgb_in = np.clip(
                    blur_4_s[iy0_s:iy1_s, ix0_s:ix1_s, :3] / bg_fit_den_in[..., None],
                    np.float32(0.0),
                    np.float32(1.0),
                )
                bg_den[by0:by1, bx0:bx1] = bg_den_in
                bg_fit_rgb[by0:by1, bx0:bx1] = bg_fit_rgb_in
        else:
            ext_f = ext_eroded.astype(np.float32)
            ext_4 = np.empty((sh_s, sw_s, 4), dtype=np.float32)
            ext_4[..., :3] = src_crop * ext_f[..., None]
            ext_4[..., 3] = ext_f
            blur_4 = cv2.GaussianBlur(ext_4, (0, 0), sigmaX=3.0, sigmaY=3.0)
            bg_den = blur_4[..., 3]
            bg_fit_den = np.maximum(bg_den, np.float32(1e-3))
            bg_fit_rgb = np.clip(blur_4[..., :3] / bg_fit_den[..., None], np.float32(0.0), np.float32(1.0))

        has_bg_src = np.where(need_ext_mask, np.float32(1.0), has_bg_src)
        ext_bg_src = bg_fit_rgb
        ext_bg_valid_src = need_ext_mask & (bg_den > np.float32(1e-3))

        has_bg = need_ext_semi & (bg_den > np.float32(1e-3))
        if bool(has_bg.any()):
            idx_b = np.flatnonzero(has_bg)
            bg_est = bg_fit_rgb.reshape(-1, 3)[idx_b]
            a_sub = a0_flat[idx_b, None]
            p_dec = np.clip(
                sc_flat[idx_b] - (np.float32(1.0) - a_sub) * bg_est,
                np.float32(0.0),
                a_sub,
            )
            w_full = _decon_w_idx(idx_b)[:, None]
            cur_b = pre_flat[idx_b]
            pre_flat[idx_b] = cur_b + w_full * (p_dec - cur_b)

        far_semi = need_ext_semi & (bg_den <= np.float32(1e-3))
        if bool(far_semi.any()):
            a0_decon = np.maximum(a0_src, occ_bg_eff) if occ_bg_eff is not None else a0_src
            bg_pp, _ = build_eroded_pull_push_plate(
                src_crop,
                a0_decon,
                erode_ksize=5,
                compute_conf=False,
                seed_rgb_f32=(bg_plate_src[..., :3] if has_plate and bg_plate_src is not None else None),
                seed_valid_mask=(plate_valid if has_plate else None),
            )
            full_pp_src = bg_pp
            ext_bg_src = np.where(far_semi[..., None], bg_pp, ext_bg_src)
            ext_bg_valid_src = ext_bg_valid_src | far_semi
            idx_f = np.flatnonzero(far_semi)
            bg_far = bg_pp.reshape(-1, 3)[idx_f]
            a_sub = a0_flat[idx_f, None]
            p_dec = np.clip(
                sc_flat[idx_f] - (np.float32(1.0) - a_sub) * bg_far,
                np.float32(0.0),
                a_sub,
            )
            w_full = _decon_w_idx(idx_f)[:, None]
            cur_f = pre_flat[idx_f]
            pre_flat[idx_f] = cur_f + w_full * (p_dec - cur_f)

    if float(has_bg_src.max()) <= 1e-4:
        return _ret((premul, None, None, None, None, None))
    if float(rel_src.min()) >= 1.0 - 1e-4:
        # Fast single-remap path: complete Tier-1 plate or full still-canvas bg_plate_f32.
        return _ret((premul_dec, rel_src, None, None, ext_bg_src, ext_bg_valid_src))
    # Dual-buffer path (Tier-2 exterior or partial Tier-1): return undecontaminated
    # premul + fully decontaminated premul_dec so the destination blends smoothly by
    # max(rel_src_warped * rel_dst, max(normal_w, vac_w) * has_bg_w).
    return _ret(
        (
            premul,
            rel_src,
            premul_dec,
            has_bg_src,
            ext_bg_src,
            ext_bg_valid_src,
        )
    )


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
    px_per_mm: float | None = None,
    bg_plate_f32: np.ndarray | None = None,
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
        occ_dil = cv2.dilate((occ_roi > np.float32(0.35)).astype(np.uint8), _ELLIPSE_5X5)
        dist_o = cv2.distanceTransform((occ_dil == 0).astype(np.uint8), cv2.DIST_L2, 5)
        if px_per_mm is not None and math.isfinite(float(px_per_mm)) and float(px_per_mm) > 0.0:
            ramp_o = float(np.clip(22.0 * float(px_per_mm), 14.0, 44.0))
        else:
            ramp_o = float(np.clip(0.10 * min(rh, rw), 14.0, 22.0))
        keep_px = _smoothstep(dist_o / np.float32(ramp_o), 0.0, 1.0).astype(np.float32)
        dx_roi = dx_roi * keep_px
        dy_roi = dy_roi * keep_px

    ext_keep_bool: np.ndarray | None = None
    if ext_person_roi is not None:
        if ext_person_roi.shape != (rh, rw) or not _array_is_finite(ext_person_roi):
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

    # O(1) interior check: skip 4 full-ROI min/max scans whenever shift margins strictly dominate eff_disp_px
    margin_ok = (
        float(x0 - sx0) >= eff_disp_px + 1e-3
        and float(sx1 - x1) >= eff_disp_px + 1e-3
        and float(y0 - sy0) >= eff_disp_px + 1e-3
        and float(sy1 - y1) >= eff_disp_px + 1e-3
    )
    if margin_ok:
        needs_clip = False
    else:
        needs_clip = (
            float(map_x.min()) < 0.0
            or float(map_x.max()) > float(map_x_max)
            or float(map_y.min()) < 0.0
            or float(map_y.max()) > float(map_y_max)
        )
    if needs_clip:
        np.clip(map_x, np.float32(0.0), map_x_max, out=map_x)
        np.clip(map_y, np.float32(0.0), map_y_max, out=map_y)

    # Skip expensive float64 _clipped_map_det_j_min when not needs_clip AND IEEE-754 float32 rounding
    # perturbation bound rigorously guarantees exact float64 4-corner det J >= 0.20!
    u32 = 2.0**-24
    m_max = max(float(map_x_max), float(map_y_max), 1.0)
    eta = u32 * m_max
    err_bound = (
        (4.0 + 16.0 * eff_disp_px) * eta
        + 8.0 * eta * eta
        + (128.0 * u32) * ((1.0 + eff_disp_px) ** 2)
    )
    if (
        (not needs_clip)
        and math.isfinite(min_det_j_px)
        and math.isfinite(err_bound)
        and (min_det_j_px - err_bound) >= 0.20
    ):
        min_j_eff = float(min_det_j_px)
    else:
        min_j_eff = _clipped_map_det_j_min(x_local, y_local, map_x, map_y)

    remap_modified = needs_clip
    if not (math.isfinite(min_j_eff) and min_j_eff >= 0.20):
        det_j_clamped = True
        remap_modified = True
        if needs_clip:
            dx_base, dy_base, _ = _apply_frame_border_guard(dx_roi, dy_roi, x0, y0, x1, y1, w, h, alpha=0.70)
        else:
            dx_base, dy_base = dx_roi, dy_roi
        # Unpack and reuse exact verified (dx_roi, dy_roi, map_x, map_y, min_j_eff, zero_fb_g) — avoids 1-ULP drift!
        dx_roi, dy_roi, map_x, map_y, min_j_eff, zero_fb_g = _scalar_clamp_det_j_preserving_bounds(
            dx_base, dy_base, x_local, y_local, map_x_max, map_y_max, floor=0.20, target=0.205
        )
        if not (math.isfinite(min_j_eff) and min_j_eff >= 0.20):
            dx_roi = np.zeros(dx_roi.shape, dtype=np.float32)
            dy_roi = np.zeros(dy_roi.shape, dtype=np.float32)
            map_x = np.broadcast_to(x_local, dx_roi.shape).astype(np.float32, copy=True)
            map_y = np.broadcast_to(y_local, dy_roi.shape).astype(np.float32, copy=True)
            min_j_eff = 1.0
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
        if cand_a.size and _array_is_finite(cand_a):
            a0_src = np.clip(cand_a.astype(np.float32, copy=False), np.float32(0.0), np.float32(1.0))
    elif compositor_matte is not None:
        a0_src = _sample_alpha_roi_crop(compositor_matte, sx0, sy0, sx1, sy1)

    if a0_src is not None:
        if frame_is_u8:
            src_crop = frame_img[sy0:sy1, sx0:sx1].astype(np.float32)
            src_crop *= np.float32(1.0 / 255.0)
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
        sh_s, sw_s = a0_src.shape[:2]

        occ_excl_src: np.ndarray | None = None
        occ_bg_src: np.ndarray | None = None
        if occ_frame is not None or occ_patch is not None:
            has_occ_src, occ_src = _extract_occ_roi(occ_frame, occ_patch, sx0, sy0, sx1, sy1, occ_is_u8=occ_is_u8)
            if has_occ_src and occ_src is not None:
                occ_bg_src = np.clip(occ_src, np.float32(0.0), np.float32(1.0))
                occ_thr = np.float32(0.25) if has_external_matte else np.float32(0.35)
                occ_hard = occ_bg_src > occ_thr
                if bool(occ_hard.any()):
                    occ_excl_src = cv2.dilate(occ_hard.astype(np.uint8), _ELLIPSE_5X5).astype(np.float32)
                    w_src = a0_src * np.clip(np.float32(1.0) - occ_excl_src, np.float32(0.0), np.float32(1.0))
                else:
                    w_src = a0_src
            else:
                w_src = a0_src
        else:
            w_src = a0_src

        a0_bg_src = np.maximum(a0_src, occ_bg_src) if occ_bg_src is not None else a0_src
        bg_plate_src: np.ndarray | None = None
        bg_plate_valid_src: np.ndarray | None = None
        t1_pre_checked = False
        t1_bg_src: np.ndarray | None = None
        t1_valid_src: np.ndarray | None = None
        has_any_semi = bool(((a0_src > np.float32(0.015)) & (a0_src < np.float32(0.999))).any())

        if bg_plate_f32 is not None and bg_plate_f32.ndim == 3 and bg_plate_f32.shape[2] >= 3:
            if bg_plate_f32.shape[:2] == (h, w):
                bg_plate_src = bg_plate_f32[sy0:sy1, sx0:sx1, :3]
            elif bg_plate_f32.shape[:2] == (rh, rw):
                bg_plate_src = np.zeros((sh_s, sw_s, 3), dtype=np.float32)
                bg_plate_src[oy_off : oy_off + rh, ox_off : ox_off + rw] = bg_plate_f32[..., :3]
                bg_plate_valid_src = np.zeros((sh_s, sw_s), dtype=bool)
                bg_plate_valid_src[oy_off : oy_off + rh, ox_off : ox_off + rw] = True
        elif shot_clean_plate is not None and has_any_semi:
            t1_pre_checked = True
            t1_bg_src, t1_valid_src = _sample_and_match_tier1_crop(
                src_crop, a0_bg_src, shot_clean_plate, shot_local_t, sx0, sy0, sx1, sy1
            )
            bg_plate_src = t1_bg_src
            bg_plate_valid_src = t1_valid_src

        # Resolve exact plate_valid mask upfront so dec_eff can gate decontamination BEFORE running it.
        plate_valid_eff: np.ndarray | None = None
        if (
            bg_plate_src is not None
            and bg_plate_src.ndim == 3
            and bg_plate_src.shape[:2] == (sh_s, sw_s)
            and bg_plate_src.shape[2] >= 3
        ):
            if bg_plate_valid_src is not None and bg_plate_valid_src.shape[:2] == (sh_s, sw_s):
                plate_valid_eff = bg_plate_valid_src.astype(bool, copy=False)
            elif bg_plate_valid_src is None:
                plate_valid_eff = np.ones((sh_s, sw_s), dtype=bool)
            if plate_valid_eff is not None and not _array_is_finite(bg_plate_src[..., :3]):
                plate_valid_eff = plate_valid_eff & np.all(np.isfinite(bg_plate_src[..., :3]), axis=-1)
            if plate_valid_eff is not None and not bool(plate_valid_eff.any()):
                plate_valid_eff = None

        has_plate_eff = plate_valid_eff is not None
        all_plate_eff = has_plate_eff and bool(plate_valid_eff.all())

        # Keep INTER_LINEAR strictly single-channel for alpha (and optional partial-plate reliability):
        # zero ringing AND exact numerical parity across OpenCV versions (multi-channel INTER_LINEAR
        # in OpenCV 5.x uses a different fixed-point interpolation path than single-channel float32).
        a1_roi = cv2.remap(
            a0_src,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        np.clip(a1_roi, np.float32(0.0), np.float32(1.0), out=a1_roi)

        rel_src_w_pre: np.ndarray | None = None
        if has_any_semi and has_plate_eff and (not all_plate_eff):
            assert plate_valid_eff is not None
            rel_src_w_pre = cv2.remap(
                plate_valid_eff.astype(np.float32),
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            np.clip(rel_src_w_pre, np.float32(0.0), np.float32(1.0), out=rel_src_w_pre)

        mag_px = np.sqrt(mag2) if mag2 is not None else np.zeros((rh, rw), dtype=np.float32)
        moved_sil = (mag2 > np.float32(0.0064)) if mag2 is not None else np.zeros((rh, rw), dtype=bool)
        motion_gate = _smootherstep_f32(mag_px, 0.08, 0.40)

        vacated = (
            (a0_roi > np.float32(0.02))
            & ((a0_roi - a1_roi) > np.float32(0.05))
            & (a1_roi < np.float32(0.98))
            & moved_sil
        )
        vac_w = _smootherstep_f32(a0_roi - a1_roi, 0.005, 0.04) * motion_gate

        # Allocate packed_4 once; compute premul_base directly into packed_4[..., :3].
        packed_4 = np.empty((sh_s, sw_s, 4), dtype=np.float32)
        packed_4[..., :3] = src_crop
        packed_4[..., :3] *= a0_src[..., None]
        occ_keep_s: np.ndarray | None = None
        if occ_excl_src is not None:
            occ_keep_s = np.clip(np.float32(1.0) - occ_excl_src, np.float32(0.0), np.float32(1.0))
            packed_4[..., :3] *= occ_keep_s[..., None]
        premul_base = packed_4[..., :3]
        packed_4[..., 3] = w_src

        premul_fg = premul_base
        rel_src: np.ndarray | None = None
        premul_full_dec: np.ndarray | None = None
        ext_bg_src: np.ndarray | None = None
        ext_bg_valid_src: np.ndarray | None = None
        full_pp_src: np.ndarray | None = None
        dec_eff_pre: np.ndarray | None = None
        dec_bbox: tuple[int, int, int, int] | None = None
        dual_path = not all_plate_eff

        w_premul: np.ndarray | None = None
        w_den_raw: np.ndarray | None = None
        valid_w_den: np.ndarray | None = None
        fb_w: np.ndarray | None = None
        fg_w: np.ndarray | None = None
        interior_holes: np.ndarray | None = None
        has_holes = False

        def _fill_fg_w() -> None:
            nonlocal fg_w, fb_w, valid_w_den
            assert w_premul is not None and w_den_raw is not None
            valid_w_den = w_den_raw >= np.float32(0.04)
            fb_w = _smootherstep_f32(w_den_raw, 0.015, 0.025)
            fg_w = np.divide(w_premul, np.maximum(w_den_raw, np.float32(0.015))[..., None])
            np.clip(fg_w, np.float32(0.0), np.float32(1.0), out=fg_w)
            fg_w -= orig_roi
            fg_w *= fb_w[..., None]
            fg_w += orig_roi

        def _detect_interior_holes() -> None:
            nonlocal interior_holes, has_holes, hole_frac
            interior_holes = None
            has_holes = False
            if has_occ and occ_roi is not None and valid_w_den is not None:
                fg_chest = (chest_roi > np.float32(0.20)) & (a1_roi >= np.float32(0.04))
                interior_holes = (
                    (~valid_w_den) & (a1_roi >= np.float32(0.04)) & (occ_roi < np.float32(0.99)) & moved_sil
                )
                if has_external_matte:
                    chest_holes = interior_holes & (chest_roi > np.float32(0.20))
                    chest_area = max(float(fg_chest.sum()), 1.0)
                    hole_frac = float(chest_holes.sum()) / chest_area
            has_holes = interior_holes is not None and bool(interior_holes.any())

        if dual_path:
            # premul_fg is always premul_base on the dual-buffer path -> remap FIRST to expose interior_holes
            remapped_4 = cv2.remap(
                packed_4, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
            )
            w_premul = remapped_4[..., :3]
            w_den_raw = remapped_4[..., 3]
            _fill_fg_w()
            _detect_interior_holes()

        if has_any_semi:
            if all_plate_eff:
                (
                    premul_fg,
                    rel_src,
                    premul_full_dec,
                    _,
                    ext_bg_src,
                    ext_bg_valid_src,
                    full_pp_src,
                ) = _decontaminate_premul_fg(
                    src_crop,
                    a0_src,
                    occ_excl_src=occ_excl_src,
                    bg_plate_src=bg_plate_src,
                    bg_plate_valid_src=plate_valid_eff,
                    premul_base=premul_base,
                    occ_bg_src=occ_bg_src,
                    return_full_pp=True,
                )
            else:
                ext_b_pre = a0_bg_src < np.float32(0.02)
                has_ext_eff = bool(ext_b_pre.any())
                if has_plate_eff or has_ext_eff:
                    normal_w = _smootherstep_f32(np.abs(a1_roi - a0_roi), 0.005, 0.04) * motion_gate
                    norm_vac = np.maximum(normal_w, vac_w)
                    if has_plate_eff:
                        assert plate_valid_eff is not None and rel_src_w_pre is not None
                        rel_dst_pre = plate_valid_eff[oy_off : oy_off + rh, ox_off : ox_off + rw].astype(np.float32)
                        rel_joint_pre = rel_src_w_pre * rel_dst_pre
                        has_bg_w_pre = np.float32(1.0) if has_ext_eff else rel_src_w_pre
                        dec_eff_pre = np.maximum(rel_joint_pre, norm_vac * has_bg_w_pre)
                    else:
                        dec_eff_pre = norm_vac

                    dec_mask_roi = dec_eff_pre > np.float32(1e-4)
                    need_hole_bg = (
                        interior_holes & (a1_roi < np.float32(0.999)) & (~vacated)
                        if interior_holes is not None
                        else None
                    )
                    has_need_hole = need_hole_bg is not None and bool(need_hole_bg.any())
                    if bool(dec_mask_roi.any()) or has_need_hole:
                        # Build exact 4x4 cubic-tap source support mask (7x7 square around floor(map_y, map_x)
                        # strictly encloses {floor-1, floor, floor+1, floor+2} + union with dec_mask_roi and
                        # interior-hole background pixels for exact ext_bg_roi parity).
                        src_need_u8 = np.zeros((sh_s, sw_s), dtype=np.uint8)
                        if bool(dec_mask_roi.any()):
                            dy_nz, dx_nz = np.nonzero(dec_mask_roi)
                            dy0_d, dy1_d = int(dy_nz.min()), int(dy_nz.max()) + 1
                            dx0_d, dx1_d = int(dx_nz.min()), int(dx_nz.max()) + 1
                            dec_bbox = (dy0_d, dy1_d, dx0_d, dx1_d)
                            my_act = np.clip(np.floor(map_y[dec_mask_roi]).astype(np.intp), 0, sh_s - 1)
                            mx_act = np.clip(np.floor(map_x[dec_mask_roi]).astype(np.intp), 0, sw_s - 1)
                            src_need_u8[my_act, mx_act] = 1
                            src_need_u8 = cv2.dilate(src_need_u8, _RECT_7X7)
                            src_need_u8[oy_off : oy_off + rh, ox_off : ox_off + rw][dec_mask_roi] = 1
                        if has_need_hole:
                            assert need_hole_bg is not None
                            src_need_u8[oy_off : oy_off + rh, ox_off : ox_off + rw][need_hole_bg] = 1
                        active_src_mask = src_need_u8 > 0

                        (
                            premul_fg,
                            rel_src,
                            premul_full_dec,
                            _,
                            ext_bg_src,
                            ext_bg_valid_src,
                            full_pp_src,
                        ) = _decontaminate_premul_fg(
                            src_crop,
                            a0_src,
                            occ_excl_src=occ_excl_src,
                            bg_plate_src=bg_plate_src,
                            bg_plate_valid_src=plate_valid_eff,
                            active_src_mask=active_src_mask,
                            premul_base=premul_base,
                            occ_bg_src=occ_bg_src,
                            return_full_pp=True,
                        )

        if dual_path:
            if premul_fg is not premul_base:
                packed_4[..., :3] = premul_fg
                packed_4[..., 3] = w_src
                remapped_4 = cv2.remap(
                    packed_4, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
                )
                w_premul = remapped_4[..., :3]
                w_den_raw = remapped_4[..., 3]
                _fill_fg_w()
                _detect_interior_holes()
            if premul_full_dec is not None and occ_keep_s is not None:
                premul_full_dec = premul_full_dec * occ_keep_s[..., None]
        else:
            if occ_keep_s is not None and premul_fg is not premul_base:
                premul_fg = premul_fg * occ_keep_s[..., None]
            if premul_full_dec is not None and occ_keep_s is not None:
                premul_full_dec = premul_full_dec * occ_keep_s[..., None]
            packed_4[..., :3] = premul_fg
            packed_4[..., 3] = w_src
            remapped_4 = cv2.remap(
                packed_4, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
            )
            w_premul = remapped_4[..., :3]
            w_den_raw = remapped_4[..., 3]
            _fill_fg_w()
            _detect_interior_holes()

        assert w_den_raw is not None and fg_w is not None and fb_w is not None

        # Dual clean-background & decontamination weight:
        #   - Fast path (premul_full_dec is None & rel_src is not None): rel_src == 1.0 everywhere
        #     (complete Tier-1 plate) -> fg_w is already fully decontaminated, bg_clean_w = smooth(a0).
        #   - Dual path (Tier-2 exterior or partial Tier-1): remap premul_full_dec strictly on the
        #     tight bounding box of dec_eff > 1e-4 (bit-exact 4x4 cubic support), coupling FG
        #     decontamination and BG replacement in lockstep!
        bg_clean_w: np.ndarray | None = None
        if rel_src is not None:
            if premul_full_dec is None:
                bg_clean_w = _smootherstep_f32(a0_roi, 0.015, 0.035)
            elif dec_eff_pre is not None and dec_bbox is not None:
                dy0_d, dy1_d, dx0_d, dx1_d = dec_bbox
                mx_sub = map_x[dy0_d:dy1_d, dx0_d:dx1_d]
                my_sub = map_y[dy0_d:dy1_d, dx0_d:dx1_d]
                sx_d0 = max(0, int(math.floor(float(mx_sub.min()))) - 3)
                sx_d1 = min(sw_s, int(math.ceil(float(mx_sub.max()))) + 4)
                sy_d0 = max(0, int(math.floor(float(my_sub.min()))) - 3)
                sy_d1 = min(sh_s, int(math.ceil(float(my_sub.max()))) + 4)
                if sx_d0 == 0 and sy_d0 == 0 and sx_d1 == sw_s and sy_d1 == sh_s:
                    remapped_full_sub = cv2.remap(
                        premul_full_dec,
                        mx_sub,
                        my_sub,
                        interpolation=cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                else:
                    remapped_full_sub = cv2.remap(
                        premul_full_dec[sy_d0:sy_d1, sx_d0:sx_d1],
                        mx_sub - np.float32(sx_d0),
                        my_sub - np.float32(sy_d0),
                        interpolation=cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                w_den_sub = w_den_raw[dy0_d:dy1_d, dx0_d:dx1_d]
                fb_sub = fb_w[dy0_d:dy1_d, dx0_d:dx1_d]
                np.divide(
                    remapped_full_sub,
                    np.maximum(w_den_sub, np.float32(0.015))[..., None],
                    out=remapped_full_sub,
                )
                np.clip(remapped_full_sub, np.float32(0.0), np.float32(1.0), out=remapped_full_sub)
                fg_full_sub = remapped_full_sub
                orig_sub = orig_roi[dy0_d:dy1_d, dx0_d:dx1_d]
                fg_full_sub -= orig_sub
                fg_full_sub *= fb_sub[..., None]
                fg_full_sub += orig_sub
                fg_w_sub = fg_w[dy0_d:dy1_d, dx0_d:dx1_d]
                dec_sub = dec_eff_pre[dy0_d:dy1_d, dx0_d:dx1_d, None]
                fg_w[dy0_d:dy1_d, dx0_d:dx1_d] = fg_w_sub + dec_sub * (fg_full_sub - fg_w_sub)
                bg_clean_w = _smootherstep_f32(a0_roi, 0.015, 0.035) * dec_eff_pre

        eff_bg_w = np.maximum(vac_w, bg_clean_w) if bg_clean_w is not None else vac_w
        if has_holes:
            assert interior_holes is not None
            eff_bg_w = np.where(interior_holes, np.float32(1.0), eff_bg_w)

        soft_fill = moved_sil & (eff_bg_w > np.float32(1e-4)) & (a1_roi < np.float32(0.999))
        fill_req = (soft_fill | interior_holes) if has_holes else soft_fill
        has_vac = bool(vacated.any())
        need_bg_plate = has_vac or bool(fill_req.any())

        src_is_roi = oy_off == 0 and ox_off == 0 and sh_s == rh and sw_s == rw

        def _would_build_full(unobs_mask: np.ndarray, alpha: np.ndarray, v1: np.ndarray | None) -> bool:
            sh_m, sw_m = unobs_mask.shape[:2]
            ys_u, xs_u = np.nonzero(unobs_mask)
            if ys_u.size == 0:
                return False
            pad = max(36, (1 << 4) * 2 + 5 + 8)
            cy0 = max(0, int(ys_u.min()) - pad)
            cy1 = min(sh_m, int(ys_u.max()) + 1 + pad)
            cx0 = max(0, int(xs_u.min()) - pad)
            cx1 = min(sw_m, int(xs_u.max()) + 1 + pad)
            crop_area = (cy1 - cy0) * (cx1 - cx0)
            if crop_area < int(0.75 * sh_m * sw_m):
                a_crop = alpha[cy0:cy1, cx0:cx1]
                v1_crop = v1[cy0:cy1, cx0:cx1] if v1 is not None else None
                has_seed = bool((a_crop < np.float32(0.02)).any()) or (v1_crop is not None and bool(v1_crop.any()))
                if has_seed:
                    return False
            return True

        def _run_tier2_reuse(
            src_f32: np.ndarray,
            alpha_f32: np.ndarray,
            unobs_mask: np.ndarray | None,
            bg_t1: np.ndarray | None,
            valid_t1: np.ndarray | None,
        ) -> np.ndarray:
            assert full_pp_src is not None
            use_seed = bg_t1 is not None and valid_t1 is not None and bool(valid_t1.any())
            if unobs_mask is not None and unobs_mask.shape == src_f32.shape[:2]:
                ys_u, _ = np.nonzero(unobs_mask)
                if ys_u.size == 0:
                    if use_seed:
                        assert bg_t1 is not None and valid_t1 is not None
                        return np.where(valid_t1[..., None], bg_t1, src_f32).astype(np.float32, copy=False)
                    return src_f32
            if use_seed:
                assert bg_t1 is not None and valid_t1 is not None
                return np.where(valid_t1[..., None], bg_t1, full_pp_src).astype(np.float32, copy=False)
            return full_pp_src

        if need_bg_plate:
            B_roi = None
            has_valid_direct_plate = (
                bg_plate_f32 is not None
                and bg_plate_src is not None
                and has_plate_eff
                and plate_valid_eff is not None
            )
            if has_valid_direct_plate:
                assert bg_plate_src is not None and plate_valid_eff is not None
                b_fin_src = plate_valid_eff
                b_fin_roi = b_fin_src[oy_off : oy_off + rh, ox_off : ox_off + rw]
                b_cand_roi = bg_plate_src[oy_off : oy_off + rh, ox_off : ox_off + rw, :3]
                if bool(b_fin_roi.all()):
                    B_roi = np.clip(b_cand_roi.astype(np.float32, copy=False), np.float32(0.0), np.float32(1.0))
                else:
                    b_safe_src = np.where(
                        b_fin_src[..., None],
                        np.clip(
                            np.where(b_fin_src[..., None], bg_plate_src[..., :3], np.float32(0.0)),
                            np.float32(0.0),
                            np.float32(1.0),
                        ),
                        np.float32(0.0),
                    ).astype(np.float32, copy=False)
                    b_safe_roi = b_safe_src[oy_off : oy_off + rh, ox_off : ox_off + rw]
                    req_fill_roi = (fill_req | vacated) if has_vac else fill_req
                    unobs_fill_b = req_fill_roi & (~b_fin_roi)
                    if not bool(unobs_fill_b.any()):
                        B_roi = np.where(b_fin_roi[..., None], b_safe_roi, orig_roi).astype(np.float32, copy=False)
                    else:
                        a0_bg_roi = np.maximum(a0_roi, occ_roi) if (has_occ and occ_roi is not None) else a0_roi
                        roi_has_seed = bool((a0_bg_roi < np.float32(0.02)).any()) or bool(b_fin_roi.any())
                        src_has_seed = bool((a0_bg_src < np.float32(0.02)).any()) or bool(b_fin_src.any())
                        if roi_has_seed or not src_has_seed:
                            if (
                                full_pp_src is not None
                                and src_is_roi
                                and _would_build_full(
                                    unobs_fill_b, a0_bg_roi, b_fin_roi if bool(b_fin_roi.any()) else None
                                )
                            ):
                                B_roi = _run_tier2_reuse(orig_roi, a0_bg_roi, unobs_fill_b, b_safe_roi, b_fin_roi)
                            else:
                                B_roi = _run_cropped_tier2_pull_push(
                                    orig_roi,
                                    a0_bg_roi,
                                    unobs_fill_b,
                                    bg_t1=b_safe_roi,
                                    valid_t1=b_fin_roi,
                                )
                        else:
                            unobs_fill_src = np.zeros(a0_src.shape, dtype=bool)
                            unobs_fill_src[oy_off : oy_off + rh, ox_off : ox_off + rw] = unobs_fill_b
                            if full_pp_src is not None and _would_build_full(
                                unobs_fill_src, a0_bg_src, b_fin_src if bool(b_fin_src.any()) else None
                            ):
                                B_src = _run_tier2_reuse(src_crop, a0_bg_src, unobs_fill_src, b_safe_src, b_fin_src)
                            else:
                                B_src = _run_cropped_tier2_pull_push(
                                    src_crop,
                                    a0_bg_src,
                                    unobs_fill_src,
                                    bg_t1=b_safe_src,
                                    valid_t1=b_fin_src,
                                )
                            B_roi = B_src[oy_off : oy_off + rh, ox_off : ox_off + rw]
                unobs_frac = 1.0 if has_vac else 0.0

            if B_roi is None:
                a0_bg_roi = np.maximum(a0_roi, occ_roi) if (has_occ and occ_roi is not None) else a0_roi
                if t1_pre_checked and t1_bg_src is not None and t1_valid_src is not None:
                    t1_bg_roi = t1_bg_src[oy_off : oy_off + rh, ox_off : ox_off + rw]
                    t1_valid_roi = t1_valid_src[oy_off : oy_off + rh, ox_off : ox_off + rw]
                    req_fill_roi = (fill_req | vacated) if has_vac else fill_req
                    if has_vac:
                        unobs_vac = vacated & (~t1_valid_roi)
                        unobs_frac = float(unobs_vac.sum()) / float(vacated.sum())
                    else:
                        unobs_frac = 0.0
                    unobs_fill_roi = req_fill_roi & (~t1_valid_roi)
                    if not bool(unobs_fill_roi.any()):
                        B_roi = np.where(t1_valid_roi[..., None], t1_bg_roi, orig_roi).astype(np.float32, copy=False)
                    else:
                        roi_has_seed = bool((a0_bg_roi < np.float32(0.02)).any()) or bool(t1_valid_roi.any())
                        src_has_seed = bool((a0_bg_src < np.float32(0.02)).any()) or bool(t1_valid_src.any())
                        if roi_has_seed or not src_has_seed:
                            if (
                                full_pp_src is not None
                                and src_is_roi
                                and _would_build_full(
                                    unobs_fill_roi, a0_bg_roi, t1_valid_roi if bool(t1_valid_roi.any()) else None
                                )
                            ):
                                B_roi = _run_tier2_reuse(orig_roi, a0_bg_roi, unobs_fill_roi, t1_bg_roi, t1_valid_roi)
                            else:
                                B_roi = _run_cropped_tier2_pull_push(
                                    orig_roi,
                                    a0_bg_roi,
                                    unobs_fill_roi,
                                    bg_t1=t1_bg_roi,
                                    valid_t1=t1_valid_roi,
                                )
                        else:
                            unobs_fill_src = np.zeros(a0_src.shape, dtype=bool)
                            unobs_fill_src[oy_off : oy_off + rh, ox_off : ox_off + rw] = unobs_fill_roi
                            if full_pp_src is not None and _would_build_full(
                                unobs_fill_src, a0_bg_src, t1_valid_src if bool(t1_valid_src.any()) else None
                            ):
                                B_src = _run_tier2_reuse(src_crop, a0_bg_src, unobs_fill_src, t1_bg_src, t1_valid_src)
                            else:
                                B_src = _run_cropped_tier2_pull_push(
                                    src_crop,
                                    a0_bg_src,
                                    unobs_fill_src,
                                    bg_t1=t1_bg_src,
                                    valid_t1=t1_valid_src,
                                )
                            B_roi = B_src[oy_off : oy_off + rh, ox_off : ox_off + rw]
                else:
                    eff_shot_plate = None if t1_pre_checked else shot_clean_plate
                    if bool((a0_bg_roi < np.float32(0.02)).any()) or not bool((a0_bg_src < np.float32(0.02)).any()):
                        req_fill_roi = (fill_req | vacated) if has_vac else fill_req
                        if (
                            full_pp_src is not None
                            and eff_shot_plate is None
                            and src_is_roi
                            and _would_build_full(req_fill_roi, a0_bg_roi, None)
                        ):
                            B_roi = _run_tier2_reuse(orig_roi, a0_bg_roi, req_fill_roi, None, None)
                            unobs_frac = 1.0 if has_vac else 0.0
                        else:
                            B_roi, u_frac = resolve_clean_plate_roi(
                                orig_roi,
                                a0_bg_roi,
                                shot_plate=eff_shot_plate,
                                lt=shot_local_t,
                                x0=x0,
                                y0=y0,
                                x1=x1,
                                y1=y1,
                                vacated_mask=vacated,
                                fill_mask=fill_req,
                            )
                            unobs_frac = float(u_frac) if has_vac else 0.0
                    else:
                        vac_src = np.zeros(a0_src.shape, dtype=bool)
                        vac_src[oy_off : oy_off + rh, ox_off : ox_off + rw] = vacated
                        fill_src = np.zeros(a0_src.shape, dtype=bool)
                        fill_src[oy_off : oy_off + rh, ox_off : ox_off + rw] = fill_req
                        req_fill_src = (fill_src | vac_src) if has_vac else fill_src
                        if (
                            full_pp_src is not None
                            and eff_shot_plate is None
                            and _would_build_full(req_fill_src, a0_bg_src, None)
                        ):
                            B_src = _run_tier2_reuse(src_crop, a0_bg_src, req_fill_src, None, None)
                            unobs_frac = 1.0 if has_vac else 0.0
                        else:
                            B_src, u_frac = resolve_clean_plate_roi(
                                src_crop,
                                a0_bg_src,
                                shot_plate=eff_shot_plate,
                                lt=shot_local_t,
                                x0=sx0,
                                y0=sy0,
                                x1=sx1,
                                y1=sy1,
                                vacated_mask=vac_src,
                                fill_mask=fill_src,
                            )
                            unobs_frac = float(u_frac) if has_vac else 0.0
                        B_roi = B_src[oy_off : oy_off + rh, ox_off : ox_off + rw]
            # Where Tier-2 exterior decontamination ran (no Tier-1 plate, non-vacated soft edge), reuse the
            # IDENTICAL exterior background estimate ext_bg_src that decontaminated fg_w so
            # a * (I - (1-a)*B_est)/a + (1-a)*B_est == I identically on tangential linear gradients!
            if (
                (bg_plate_f32 is None or not has_plate_eff)
                and ext_bg_src is not None
                and ext_bg_valid_src is not None
                and B_roi is not None
            ):
                ext_bg_roi = ext_bg_src[oy_off : oy_off + rh, ox_off : ox_off + rw]
                ext_valid_roi = ext_bg_valid_src[oy_off : oy_off + rh, ox_off : ox_off + rw]
                use_same_est = ext_valid_roi & soft_fill & (~vacated)
                if t1_pre_checked and t1_valid_src is not None:
                    use_same_est = use_same_est & (~t1_valid_src[oy_off : oy_off + rh, ox_off : ox_off + rw])
                if bool(use_same_est.any()):
                    B_roi = np.where(use_same_est[..., None], ext_bg_roi, B_roi)
        else:
            B_roi = orig_roi
            unobs_frac = 0.0

        # Fill interior disoccluded holes behind occlusion matte from clean warped FG (fallback to clean plate B_roi)
        if has_holes:
            assert interior_holes is not None
            valid_fg_seed = valid_w_den & (a1_roi >= np.float32(0.20))
            if occ_roi is not None:
                valid_fg_seed = valid_fg_seed & (occ_roi < np.float32(0.25))
            if bool(valid_fg_seed.any()):
                hole_alpha = (~valid_fg_seed).astype(np.float32)
                fg_fill, _ = build_eroded_pull_push_plate(
                    fg_w, hole_alpha, erode_ksize=3, levels=4, compute_conf=False
                )
                fg_w = np.where(interior_holes[..., None], fg_fill, fg_w)
            else:
                fg_w = np.where(interior_holes[..., None], B_roi, fg_w)

        # In-place float32 compositing (avoids ~9 intermediate full-ROI RGB float32 allocations per frame)
        comp = B_roi - orig_roi
        comp *= eff_bg_w[..., None]
        comp += orig_roi
        a1_3 = a1_roi[..., None]
        comp *= np.float32(1.0) - a1_3
        fg_w *= a1_3
        comp += fg_w
        comp -= orig_roi
        comp *= motion_gate[..., None]
        comp += orig_roi
        if has_external_matte and has_occ and occ_roi is not None:
            occ_a = np.clip(occ_roi, np.float32(0.0), np.float32(1.0))[..., None]
            comp *= np.float32(1.0) - occ_a
            comp += orig_roi * occ_a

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
            if interior_holes is not None and bool(interior_holes.any()):
                latent_roi = np.maximum(latent_roi, interior_holes.astype(np.float32))
            if ext_keep_bool is not None:
                latent_roi = np.where(ext_keep_bool, latent_roi, np.float32(0.0))

        cm_roi = np.where(
            write_mask,
            np.clip(np.maximum(cm_roi, np.maximum(a0_roi, a1_roi)), np.float32(0.0), np.float32(1.0)),
            np.float32(0.0),
        )

        if out_is_u8:
            comp *= np.float32(255.0)
            np.rint(comp, out=comp)
            np.clip(comp, np.float32(0.0), np.float32(255.0), out=comp)
            roi_u8_out = comp.astype(np.uint8)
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
    elif frame_is_u8 and out_is_u8 and not has_occ:
        src_view_u8 = frame_img[sy0:sy1, sx0:sx1]
        src_crop_u8 = (
            np.ascontiguousarray(src_view_u8)
            if (not frame_img.flags.c_contiguous)
            else (src_view_u8.copy() if in_place_src else src_view_u8)
        )
        # Safe INTER_CUBIC RGB remap (uint8 output automatically clamps to [0, 255] inside OpenCV)
        warped_u8 = cv2.remap(
            src_crop_u8, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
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
            src_crop = frame_img[sy0:sy1, sx0:sx1].astype(np.float32)
            src_crop *= np.float32(1.0 / 255.0)
            orig_roi = src_crop[y0 - sy0 : y1 - sy0, x0 - sx0 : x1 - sx0]
        else:
            src_view_f = frame_img[sy0:sy1, sx0:sx1]
            src_crop = (
                np.ascontiguousarray(src_view_f)
                if (not frame_img.flags.c_contiguous)
                else (src_view_f.copy() if in_place_src else src_view_f)
            )
            orig_roi = src_crop[y0 - sy0 : y1 - sy0, x0 - sx0 : x1 - sx0]

        if has_occ and occ_roi is not None:
            _, occ_src = _extract_occ_roi(occ_frame, occ_patch, sx0, sy0, sx1, sy1, occ_is_u8=occ_is_u8)
            if occ_src is None:
                occ_src = np.zeros((sy1 - sy0, sx1 - sx0), dtype=np.float32)
            occ_thr = np.float32(0.25) if has_external_matte else np.float32(0.35)
            alpha_dil = cv2.dilate((occ_src > occ_thr).astype(np.uint8), _ELLIPSE_5X5).astype(np.float32)
            w_bg = np.clip(np.float32(1.0) - alpha_dil, np.float32(0.0), np.float32(1.0))

            sh_s, sw_s = w_bg.shape[:2]
            packed_4 = np.empty((sh_s, sw_s, 4), dtype=np.float32)
            packed_4[..., :3] = src_crop * w_bg[..., None]
            packed_4[..., 3] = w_bg
            remapped_4 = cv2.remap(
                packed_4, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
            )
            num_roi = remapped_4[..., :3]
            den_raw = remapped_4[..., 3]

            # Divide by unclipped cubic-weighted denominator den_raw so constant colors stay exact (DC gain == 1.0)!
            valid_den = den_raw >= np.float32(0.05)
            warped_clean = np.where(
                valid_den[..., None],
                np.clip(num_roi / np.maximum(den_raw[..., None], np.float32(0.05)), np.float32(0.0), np.float32(1.0)),
                orig_roi,
            )

            moved_sig = (np.abs(dx_roi) >= np.float32(0.1)) | (np.abs(dy_roi) >= np.float32(0.1))
            interior_holes = (
                (~valid_den) & (chest_roi > np.float32(0.20)) & (occ_roi < np.float32(0.99)) & moved_sig
            )
            if has_external_matte:
                chest_area = max(float((chest_roi > np.float32(0.20)).sum()), 1.0)
                hole_frac = float(interior_holes.sum()) / chest_area
            if bool(interior_holes.any()):
                fill_mask = (interior_holes | (~valid_den)).astype(np.float32)
                hole_alpha = fill_mask if bool((fill_mask < np.float32(0.02)).any()) else interior_holes.astype(np.float32)
                inp_f32, _ = build_eroded_pull_push_plate(warped_clean, hole_alpha, erode_ksize=3, compute_conf=False)
                warped_clean = np.where(interior_holes[..., None], inp_f32, warped_clean)

            warped_clean = np.where(moved_sig[..., None], warped_clean, orig_roi)

            if has_external_matte:
                occ_a = np.clip(occ_roi, np.float32(0.0), np.float32(1.0))[..., None]
                out_roi = warped_clean * (np.float32(1.0) - occ_a) + orig_roi * occ_a
                out_roi = np.clip(np.where(occ_a >= np.float32(0.999), orig_roi, out_roi), np.float32(0.0), np.float32(1.0))
                write_f32 = moved_sig & (occ_roi < np.float32(0.999))
            else:
                out_roi = np.clip(warped_clean, np.float32(0.0), np.float32(1.0))
                moved = (mag2 > np.float32(1e-8)) if mag2 is not None else np.zeros((rh, rw), dtype=bool)
                write_f32 = moved & (occ_roi <= np.float32(0.35))
            if not out_is_u8:
                write_f32 = write_f32 & (cm_roi > np.float32(1e-6))
            if ext_keep_bool is not None:
                write_f32 = write_f32 & ext_keep_bool
                cm_roi = np.where(ext_keep_bool, cm_roi, np.float32(0.0))
        else:
            warped_roi = cv2.remap(
                src_crop, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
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
