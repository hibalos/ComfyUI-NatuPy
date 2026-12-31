"""Hybrid occlusion remap, union-ROI field composition, held-drawing checks, and generous latent mask builder."""

from __future__ import annotations

import math

import cv2
import numpy as np

from .jacobian import _clamp_pixel_det_j_roi, _min_fwd_jacobian_coarse, _min_inv_jacobian_coarse
from .tps import (
    _ELLIPSE_5X5,
    _ELLIPSE_7X7,
    _ELLIPSE_9X9,
    _SingleSideTPSBasis,
    _get_ellipse_kernel,
    _signed_dy_from_roi,
    _smoothstep,
)


def _solve_single_side_coarse_field(
    tps: _SingleSideTPSBasis,
    deltas_u_mm: np.ndarray,
    deltas_v_mm: np.ndarray,
    occ_coarse_soft: np.ndarray | None = None,
    min_det_j_target: float = 0.22,
) -> tuple[np.ndarray, np.ndarray, bool]:
    du_fwd = np.tensordot(tps.basis, deltas_u_mm.astype(np.float32), axes=([2], [0])) * tps.taper_coarse
    dv_fwd = np.tensordot(tps.basis, deltas_v_mm.astype(np.float32), axes=([2], [0])) * tps.taper_coarse
    det_j_clamped = False

    min_jf = _min_fwd_jacobian_coarse(du_fwd, dv_fwd, tps.step_u, tps.step_v)
    if min_jf < 0.25:
        for _ in range(4):
            if min_jf >= 0.25:
                break
            du_fwd = cv2.GaussianBlur(du_fwd, (0, 0), sigmaX=1.35, sigmaY=1.35) * tps.taper_coarse
            dv_fwd = cv2.GaussianBlur(dv_fwd, (0, 0), sigmaX=1.35, sigmaY=1.35) * tps.taper_coarse
            min_jf = _min_fwd_jacobian_coarse(du_fwd, dv_fwd, tps.step_u, tps.step_v)
        if min_jf < 0.25:
            det_j_clamped = True
            lo, hi = 0.0, 1.0
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                if _min_fwd_jacobian_coarse(du_fwd * mid, dv_fwd * mid, tps.step_u, tps.step_v) >= 0.26:
                    lo = mid
                else:
                    hi = mid
            du_fwd = (du_fwd * lo).astype(np.float32)
            dv_fwd = (dv_fwd * lo).astype(np.float32)

    gi_x = (
        tps.gi_x
        if tps.gi_x.shape == (tps.gh, tps.gw)
        else np.meshgrid(np.arange(tps.gw, dtype=np.float32), np.arange(tps.gh, dtype=np.float32))[0]
    )
    gi_y = (
        tps.gi_y
        if tps.gi_y.shape == (tps.gh, tps.gw)
        else np.meshgrid(np.arange(tps.gw, dtype=np.float32), np.arange(tps.gh, dtype=np.float32))[1]
    )
    fwd_2ch = np.stack((du_fwd, dv_fwd), axis=-1)
    inv_2ch = fwd_2ch
    inv_su = np.float32(1.0 / max(tps.step_u, 1e-6))
    inv_sv = np.float32(1.0 / max(tps.step_v, 1e-6))
    max_gx = np.float32(tps.gw - 1.0)
    max_gy = np.float32(tps.gh - 1.0)
    for _ in range(4):
        qx = np.clip(gi_x - inv_2ch[..., 0] * inv_su, np.float32(0.0), max_gx)
        qy = np.clip(gi_y - inv_2ch[..., 1] * inv_sv, np.float32(0.0), max_gy)
        inv_2ch = cv2.remap(fwd_2ch, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    du_inv = inv_2ch[..., 0] * tps.outer_rim_coarse
    dv_inv = inv_2ch[..., 1] * tps.outer_rim_coarse

    if occ_coarse_soft is not None:
        keep = np.clip(1.0 - occ_coarse_soft, 0.0, 1.0).astype(np.float32)
        du_inv *= keep
        dv_inv *= keep

    min_j, _ = _min_inv_jacobian_coarse(du_inv, dv_inv, tps.step_u, tps.step_v)
    if min_j < min_det_j_target:
        for _ in range(4):
            if min_j >= min_det_j_target:
                break
            du_inv = cv2.GaussianBlur(du_inv, (0, 0), sigmaX=1.35, sigmaY=1.35) * tps.outer_rim_coarse
            dv_inv = cv2.GaussianBlur(dv_inv, (0, 0), sigmaX=1.35, sigmaY=1.35) * tps.outer_rim_coarse
            if occ_coarse_soft is not None:
                keep = np.clip(1.0 - occ_coarse_soft, 0.0, 1.0).astype(np.float32)
                du_inv *= keep
                dv_inv *= keep
            min_j, _ = _min_inv_jacobian_coarse(du_inv, dv_inv, tps.step_u, tps.step_v)

        if min_j < min_det_j_target:
            det_j_clamped = True
            lo, hi = 0.0, 1.0
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                mj, _ = _min_inv_jacobian_coarse(du_inv * mid, dv_inv * mid, tps.step_u, tps.step_v)
                if mj >= min_det_j_target + 0.005:
                    lo = mid
                else:
                    hi = mid
            du_inv = (du_inv * lo).astype(np.float32)
            dv_inv = (dv_inv * lo).astype(np.float32)

    return (du_inv, dv_inv, det_j_clamped)


def _sample_canonical_to_roi(
    coarse_map: np.ndarray,
    tps: _SingleSideTPSBasis,
    origin_x: float,
    origin_y: float,
    px_per_mm: float,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    interp: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """Bilinearly sample canonical grid onto destination pixel window [y0:y1, x0:x1]."""
    inv_ppm = 1.0 / max(px_per_mm, 1e-6)
    xs = np.arange(x0, x1, dtype=np.float32)
    ys = np.arange(y0, y1, dtype=np.float32)
    u_mm = (xs - float(origin_x)) * inv_ppm
    v_mm = (ys - float(origin_y)) * inv_ppm
    gx = ((u_mm - tps.u_min) / max(tps.u_max - tps.u_min, 1e-6)) * (tps.gw - 1)
    gy = ((v_mm - tps.v_min) / max(tps.v_max - tps.v_min, 1e-6)) * (tps.gh - 1)
    map_x, map_y = np.meshgrid(gx.astype(np.float32), gy.astype(np.float32))
    return cv2.remap(coarse_map.astype(np.float32), map_x, map_y, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)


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


def _check_profile_tear(
    frame_img: np.ndarray,
    side_bases: dict[str, _SingleSideTPSBasis],
    deltas_by_side_mm: dict[str, tuple[np.ndarray, np.ndarray]],
    origin_x: float,
    origin_y: float,
    px_per_mm: float,
    yaw_rad: float,
) -> bool:
    """Side-profile silhouette tear check evaluated strictly on the CURRENT frame & scaled deltas."""
    h, w = frame_img.shape[:2]
    yaw_deg = abs(math.degrees(math.atan2(math.sin(yaw_rad), math.cos(yaw_rad))))
    if yaw_deg >= 60.0:
        near_sd = "R" if math.sin(yaw_rad) >= 0 else "L"
        if near_sd in side_bases and near_sd in deltas_by_side_mm:
            tps_n = side_bases[near_sd]
            dx_n3_px = float(deltas_by_side_mm[near_sd][0][tps_n.n3_idx]) * float(px_per_mm)
            dir_sign = 1.0 if math.sin(yaw_rad) >= 0 else -1.0
            if dir_sign * dx_n3_px > 14.0:
                n3_px = int(round(origin_x + float(tps_n.ctrl_rest_mm[tps_n.n3_idx, 0]) * px_per_mm))
                n3_py = int(round(origin_y + float(tps_n.ctrl_rest_mm[tps_n.n3_idx, 1]) * px_per_mm))
                in_x = max(0, min(w - 1, int(round(n3_px - dir_sign * 16.0 * px_per_mm))))
                out_x = max(0, min(w - 1, int(round(n3_px + dir_sign * abs(dx_n3_px)))))
                py_c = max(0, min(h - 1, n3_py))
                p_out = frame_img[py_c, out_x].astype(np.float32)
                p_in = frame_img[py_c, in_x].astype(np.float32)
                if frame_img.dtype == np.uint8:
                    p_out *= np.float32(1.0 / 255.0)
                    p_in *= np.float32(1.0 / 255.0)
                if float(np.linalg.norm(p_out - p_in)) > 0.25:
                    return True
    return False


def _build_person_field_roi(
    frame_img: np.ndarray,
    side_bases: dict[str, _SingleSideTPSBasis],
    deltas_by_side_mm: dict[str, tuple[np.ndarray, np.ndarray]],
    side_weights: dict[str, float],
    origin_x: float,
    origin_y: float,
    px_per_mm: float,
    occ_frame: np.ndarray | None,
    *,
    has_external_matte: bool,
    yaw_rad: float,
    occ_is_u8: bool = False,
    occ_patch: tuple[int, int, int, int, np.ndarray] | None = None,
    compute_latent_mask: bool = True,
) -> tuple[int, int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, bool] | None:
    h, w = frame_img.shape[:2]
    active_sides = [sd for sd in ("L", "R") if side_weights.get(sd, 0.0) > 1e-6 and sd in side_bases]
    if not active_sides:
        return None

    u_min = min(side_bases[sd].u_min for sd in active_sides)
    u_max = max(side_bases[sd].u_max for sd in active_sides)
    v_min = min(side_bases[sd].v_min for sd in active_sides)
    v_max = max(side_bases[sd].v_max for sd in active_sides)

    x0 = max(0, int(math.floor(origin_x + u_min * px_per_mm)))
    x1 = min(w, int(math.ceil(origin_x + u_max * px_per_mm)))
    y0 = max(0, int(math.floor(origin_y + v_min * px_per_mm)))
    y1 = min(h, int(math.ceil(origin_y + v_max * px_per_mm)))

    if x1 - x0 < 8 or y1 - y0 < 8:
        return None

    rh, rw = y1 - y0, x1 - x0
    has_occ, occ_roi = _extract_occ_roi(occ_frame, occ_patch, x0, y0, x1, y1, occ_is_u8=occ_is_u8)

    occ_s_roi: np.ndarray | None = None
    if (not has_external_matte) and has_occ and occ_roi is not None:
        occ_d = cv2.dilate((occ_roi > 0.25).astype(np.uint8), _ELLIPSE_7X7).astype(np.float32)
        occ_s_roi = cv2.GaussianBlur(occ_d, (7, 7), 1.6)

    dx_roi = np.zeros((rh, rw), dtype=np.float32)
    dy_roi = np.zeros((rh, rw), dtype=np.float32)
    chest_roi = np.zeros((rh, rw), dtype=np.float32)
    latent_roi = np.zeros((rh, rw), dtype=np.float32) if compute_latent_mask else np.zeros((0, 0), dtype=np.float32)
    det_j_clamped = False

    inv_ppm = np.float32(1.0 / max(px_per_mm, 1e-6))
    ppm_f32 = np.float32(px_per_mm)
    xs_roi = np.arange(x0, x1, dtype=np.float32)
    ys_roi = np.arange(y0, y1, dtype=np.float32)
    u_mm_vec = (xs_roi - np.float32(origin_x)) * inv_ppm
    v_mm_vec = (ys_roi - np.float32(origin_y)) * inv_ppm

    for sd in active_sides:
        sw = float(side_weights[sd])
        sw_f32 = np.float32(sw)
        tps = side_bases[sd]
        du_s_mm, dv_s_mm = deltas_by_side_mm[sd]

        occ_coarse_soft: np.ndarray | None = None
        if occ_s_roi is not None:
            us = np.linspace(tps.u_min, tps.u_max, tps.gw, dtype=np.float32)
            vs = np.linspace(tps.v_min, tps.v_max, tps.gh, dtype=np.float32)
            mx, my = np.meshgrid(origin_x + us * px_per_mm - float(x0), origin_y + vs * px_per_mm - float(y0))
            occ_coarse_soft = cv2.remap(occ_s_roi, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

        du_inv_mm, dv_inv_mm, clamped_s = _solve_single_side_coarse_field(
            tps, du_s_mm * sw, dv_s_mm * sw, occ_coarse_soft=occ_coarse_soft, min_det_j_target=0.22
        )
        if clamped_s:
            det_j_clamped = True

        gx = (u_mm_vec - np.float32(tps.u_min)) * np.float32((tps.gw - 1) / max(tps.u_max - tps.u_min, 1e-6))
        gy = (v_mm_vec - np.float32(tps.v_min)) * np.float32((tps.gh - 1) / max(tps.v_max - tps.v_min, 1e-6))
        valid_x = np.flatnonzero((gx > np.float32(-1.0)) & (gx < np.float32(tps.gw)))
        valid_y = np.flatnonzero((gy > np.float32(-1.0)) & (gy < np.float32(tps.gh)))
        if valid_x.size == 0 or valid_y.size == 0:
            continue
        ix0, ix1 = int(valid_x[0]), int(valid_x[-1]) + 1
        iy0, iy1 = int(valid_y[0]), int(valid_y[-1]) + 1

        map_x, map_y = np.meshgrid(gx[ix0:ix1], gy[iy0:iy1])
        n_ch = 4 if compute_latent_mask else 3
        packed = np.empty((tps.gh, tps.gw, n_ch), dtype=np.float32)
        packed[..., 0] = du_inv_mm
        packed[..., 1] = dv_inv_mm
        packed[..., 2] = tps.chest_mask_coarse
        if compute_latent_mask:
            packed[..., 3] = tps.latent_core_coarse
        sampled = cv2.remap(packed, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

        dx_roi[iy0:iy1, ix0:ix1] += sampled[..., 0] * ppm_f32
        dy_roi[iy0:iy1, ix0:ix1] += sampled[..., 1] * ppm_f32
        cm_s = np.clip(sampled[..., 2], np.float32(0.0), np.float32(1.0)) * sw_f32
        np.maximum(chest_roi[iy0:iy1, ix0:ix1], cm_s, out=chest_roi[iy0:iy1, ix0:ix1])
        if compute_latent_mask:
            lm_s = np.clip(sampled[..., 3], np.float32(0.0), np.float32(1.0)) * sw_f32
            np.maximum(latent_roi[iy0:iy1, ix0:ix1], lm_s, out=latent_roi[iy0:iy1, ix0:ix1])

    profile_tear = _check_profile_tear(frame_img, side_bases, deltas_by_side_mm, origin_x, origin_y, px_per_mm, yaw_rad)
    return (x0, y0, x1, y1, dx_roi, dy_roi, chest_roi, latent_roi, det_j_clamped, profile_tear)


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
    det_j_clamped: bool,
    profile_tear: bool,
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
) -> tuple[np.ndarray, np.ndarray, bool, float, bool, float, float, tuple[np.ndarray, np.ndarray] | None]:
    h, w = frame_img.shape[:2]
    rh, rw = y1 - y0, x1 - x0
    frame_is_u8 = frame_img.dtype == np.uint8
    out_is_u8 = out_frame.dtype == np.uint8

    has_occ, occ_roi = _extract_occ_roi(occ_frame, occ_patch, x0, y0, x1, y1, occ_is_u8=occ_is_u8)

    if (not has_external_matte) and has_occ and occ_roi is not None:
        occ_bin = (occ_roi > 0.35).astype(np.uint8)
        occ_exp = cv2.dilate(occ_bin, _ELLIPSE_9X9).astype(np.float32)
        max_d_roi = float(max(max(-float(dx_roi.min()), float(dx_roi.max())), max(-float(dy_roi.min()), float(dy_roi.max()))))
        sig = max(4.0, min(14.0, 0.55 * max_d_roi + 2.5))
        if sig > 5.0 and rh >= 32 and rw >= 32:
            sh, sw_d = max(8, rh // 2), max(8, rw // 2)
            small_occ = cv2.resize(occ_exp, (sw_d, sh), interpolation=cv2.INTER_AREA)
            sig_s = sig * 0.5
            ks_s = int(2 * math.ceil(2.5 * sig_s) + 1)
            blur_s = cv2.GaussianBlur(small_occ, (ks_s, ks_s), sig_s)
            occ_blur = cv2.resize(blur_s, (rw, rh), interpolation=cv2.INTER_LINEAR)
        else:
            ks = int(2 * math.ceil(2.5 * sig) + 1)
            occ_blur = cv2.GaussianBlur(occ_exp, (ks, ks), sig)
        occ_feathered = np.maximum(occ_bin.astype(np.float32), occ_blur)
        keep_px = np.clip(np.float32(1.0) - occ_feathered, np.float32(0.0), np.float32(1.0))
        dx_roi = dx_roi * keep_px
        dy_roi = dy_roi * keep_px

    if ext_person_roi is not None:
        if ext_person_roi.shape != (rh, rw) or not bool(np.all(np.isfinite(ext_person_roi))):
            keep_ext = np.zeros((rh, rw), dtype=np.float32)
        else:
            keep_ext = (ext_person_roi > np.float32(0.0)).astype(np.float32)
        dx_roi = dx_roi * keep_ext
        dy_roi = dy_roi * keep_ext
        chest_roi = chest_roi * keep_ext

    dx_roi, dy_roi, clamped_now, min_det_j_px = _clamp_pixel_det_j_roi(dx_roi, dy_roi, floor=0.20, target=0.205)
    if clamped_now:
        det_j_clamped = True

    if dx_roi.size:
        mag2 = dx_roi * dx_roi + dy_roi * dy_roi
        eff_disp_px = math.sqrt(float(mag2.max()))
    else:
        mag2 = None
        eff_disp_px = 0.0

    max_shift = int(math.ceil(max(eff_disp_px, 2.0))) + 4
    sx0, sy0 = max(0, x0 - max_shift), max(0, y0 - max_shift)
    sx1, sy1 = min(w, x1 + max_shift), min(h, y1 + max_shift)

    map_x = np.empty((rh, rw), dtype=np.float32)
    np.subtract(np.arange(x0 - sx0, x1 - sx0, dtype=np.float32)[None, :], dx_roi, out=map_x)
    np.clip(map_x, np.float32(0.0), np.float32(sx1 - sx0 - 1), out=map_x)
    map_y = np.empty((rh, rw), dtype=np.float32)
    np.subtract(np.arange(y0 - sy0, y1 - sy0, dtype=np.float32)[:, None], dy_roi, out=map_y)
    np.clip(map_y, np.float32(0.0), np.float32(sy1 - sy0 - 1), out=map_y)

    cm_roi = chest_roi * np.clip(np.float32(1.0) - occ_roi, np.float32(0.0), np.float32(1.0)) if occ_roi is not None else chest_roi
    hole_frac = 0.0

    if frame_is_u8 and out_is_u8 and not (has_external_matte and has_occ):
        src_view_u8 = frame_img[sy0:sy1, sx0:sx1]
        src_crop_u8 = (
            np.ascontiguousarray(src_view_u8)
            if (not frame_img.flags.c_contiguous)
            else (src_view_u8.copy() if in_place_src else src_view_u8)
        )
        warped_u8 = cv2.remap(src_crop_u8, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        cm_roi_u8 = np.clip(np.rint(cm_roi * np.float32(255.0)), np.float32(0.0), np.float32(255.0)).astype(np.uint8)
        moved = (mag2 > np.float32(1e-8)) if mag2 is not None else np.zeros((rh, rw), dtype=bool)
        write_mask = (cm_roi_u8 > 0) & moved
        if write_mask.any():
            out_roi_view = out_frame[y0:y1, x0:x1]
            if out_frame.flags.c_contiguous and out_roi_view.strides[-1] == 1:
                cv2.copyTo(warped_u8, write_mask.view(np.uint8), out_roi_view)
            else:
                out_roi_view[write_mask] = warped_u8[write_mask]
        if comp_mask_dst is not None:
            np.maximum(comp_mask_dst[y0:y1, x0:x1], cm_roi_u8, out=comp_mask_dst[y0:y1, x0:x1])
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
            num_roi = cv2.remap(weighted_img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            den_roi = cv2.remap(w_bg, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

            valid_den = den_roi >= 0.05
            warped_clean = np.where(
                valid_den[..., None],
                np.clip(num_roi / np.maximum(den_roi[..., None], np.float32(0.05)), np.float32(0.0), np.float32(1.0)),
                orig_roi,
            )

            moved_sig = (np.abs(dx_roi) >= 0.1) | (np.abs(dy_roi) >= 0.1)
            interior_holes = (~valid_den) & (chest_roi > 0.20) & (occ_roi < 0.99) & moved_sig
            chest_area = max(float((chest_roi > 0.20).sum()), 1.0)
            hole_frac = float(interior_holes.sum()) / chest_area
            if int(interior_holes.sum()) > 0:
                roi_u8 = np.clip(np.round(warped_clean * 255.0), 0, 255).astype(np.uint8)
                hole_u8 = (interior_holes.astype(np.uint8)) * 255
                inp_u8 = cv2.inpaint(roi_u8, hole_u8, 3, cv2.INPAINT_TELEA)
                inp_f32 = inp_u8.astype(np.float32) * np.float32(1.0 / 255.0)
                warped_clean = np.where(interior_holes[..., None], inp_f32, warped_clean)

            warped_clean = np.where(moved_sig[..., None], warped_clean, orig_roi)

            occ_a = np.clip(occ_roi, np.float32(0.0), np.float32(1.0))[..., None]
            out_roi = warped_clean * (np.float32(1.0) - occ_a) + orig_roi * occ_a
            out_roi = np.clip(np.where(occ_a >= 0.999, orig_roi, out_roi), np.float32(0.0), np.float32(1.0))
            if not out_is_u8:
                out_roi = np.where((cm_roi > np.float32(1e-6))[..., None], out_roi, orig_roi)
        else:
            warped_roi = cv2.remap(src_crop, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            moved = (mag2 > np.float32(1e-8)) if mag2 is not None else np.zeros((rh, rw), dtype=bool)
            write_f32 = moved if out_is_u8 else ((cm_roi > np.float32(1e-6)) & moved)
            out_roi = np.where(write_f32[..., None], np.clip(warped_roi, np.float32(0.0), np.float32(1.0)), orig_roi)

        if out_is_u8:
            cm_roi_u8 = np.clip(np.rint(cm_roi * np.float32(255.0)), np.float32(0.0), np.float32(255.0)).astype(np.uint8)
            roi_u8_out = np.clip(np.rint(out_roi * np.float32(255.0)), np.float32(0.0), np.float32(255.0)).astype(np.uint8)
            roi_mask = cm_roi_u8 > 0
            if roi_mask.any():
                out_roi_view = out_frame[y0:y1, x0:x1]
                if out_frame.flags.c_contiguous and out_roi_view.strides[-1] == 1:
                    cv2.copyTo(roi_u8_out, roi_mask.view(np.uint8), out_roi_view)
                else:
                    out_roi_view[roi_mask] = roi_u8_out[roi_mask]
            if comp_mask_dst is not None:
                np.maximum(comp_mask_dst[y0:y1, x0:x1], cm_roi_u8, out=comp_mask_dst[y0:y1, x0:x1])
        else:
            out_frame[y0:y1, x0:x1] = out_roi
            if comp_mask_dst is not None:
                np.maximum(comp_mask_dst[y0:y1, x0:x1], cm_roi, out=comp_mask_dst[y0:y1, x0:x1])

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
    captured = (dx_roi, dy_roi) if capture_field else None
    return (comp_mask, latent_mask, det_j_clamped, hole_frac, profile_tear, min_det_j_px, eff_disp_px, captured)


def _warp_single_frame_float32(
    frame_f32: np.ndarray,
    out_frame_f32: np.ndarray,
    side_bases: dict[str, _SingleSideTPSBasis],
    deltas_by_side_mm: dict[str, tuple[np.ndarray, np.ndarray]],
    side_weights: dict[str, float],
    origin_x: float,
    origin_y: float,
    px_per_mm: float,
    occ_frame: np.ndarray,
    *,
    has_external_matte: bool,
    yaw_rad: float,
    capture_field: bool = False,
    signed_dy_out: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, bool, float, bool, float, float, tuple[np.ndarray, np.ndarray] | None]:
    h, w = frame_f32.shape[:2]
    built = _build_person_field_roi(
        frame_f32,
        side_bases,
        deltas_by_side_mm,
        side_weights,
        origin_x,
        origin_y,
        px_per_mm,
        occ_frame,
        has_external_matte=has_external_matte,
        yaw_rad=yaw_rad,
    )
    if built is None:
        if signed_dy_out is not None:
            signed_dy_out.append(0.0)
        z = np.zeros((h, w), dtype=np.float32)
        return (z, z, False, 0.0, False, 1.0, 0.0, None)
    x0, y0, x1, y1, dx_roi, dy_roi, chest_roi, latent_roi, det_j_clamped, profile_tear = built
    return _finalize_and_remap_roi(
        frame_f32,
        out_frame_f32,
        x0,
        y0,
        x1,
        y1,
        dx_roi,
        dy_roi,
        chest_roi,
        latent_roi,
        occ_frame,
        has_external_matte=has_external_matte,
        det_j_clamped=det_j_clamped,
        profile_tear=profile_tear,
        capture_field=capture_field,
        signed_dy_out=signed_dy_out,
    )
