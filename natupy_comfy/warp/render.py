"""Hybrid occlusion remap, union-ROI field composition, held-drawing checks, and generous latent mask builder."""

from __future__ import annotations

import math

from typing import Any

import cv2
import numpy as np

from .jacobian import _clamp_pixel_det_j_roi_with_status, _min_fwd_jacobian_coarse, _min_inv_jacobian_coarse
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
    anatomical_pin_coarse: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    du_fwd = np.tensordot(tps.basis, deltas_u_mm.astype(np.float32), axes=([2], [0])) * tps.taper_coarse
    dv_fwd = np.tensordot(tps.basis, deltas_v_mm.astype(np.float32), axes=([2], [0])) * tps.taper_coarse
    pin_f: np.ndarray | None = None
    if anatomical_pin_coarse is not None:
        pin_f = np.clip(anatomical_pin_coarse.astype(np.float32, copy=False), np.float32(0.0), np.float32(1.0))
        du_fwd = du_fwd * pin_f
        dv_fwd = dv_fwd * pin_f
    det_j_clamped = False

    min_jf = _min_fwd_jacobian_coarse(du_fwd, dv_fwd, tps.step_u, tps.step_v)
    if min_jf < 0.25:
        det_j_clamped = True
        lo, hi = 0.0, 1.0
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            if _min_fwd_jacobian_coarse(du_fwd * mid, dv_fwd * mid, tps.step_u, tps.step_v) >= 0.26:
                lo = mid
            else:
                hi = mid
        du_fwd = (du_fwd * np.float32(lo)).astype(np.float32)
        dv_fwd = (dv_fwd * np.float32(lo)).astype(np.float32)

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
    for _ in range(16):
        qx = np.clip(gi_x - inv_2ch[..., 0] * inv_su, np.float32(0.0), max_gx)
        qy = np.clip(gi_y - inv_2ch[..., 1] * inv_sv, np.float32(0.0), max_gy)
        cand = cv2.remap(fwd_2ch, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        max_diff = float(np.max(np.abs(cand - inv_2ch)))
        inv_2ch = np.float32(0.5) * inv_2ch + np.float32(0.5) * cand
        if max_diff < 0.05:
            break
    du_inv = inv_2ch[..., 0] * tps.outer_rim_coarse
    dv_inv = inv_2ch[..., 1] * tps.outer_rim_coarse
    if pin_f is not None:
        du_inv = du_inv * pin_f
        dv_inv = dv_inv * pin_f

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
        du_inv = (du_inv * np.float32(lo)).astype(np.float32)
        dv_inv = (dv_inv * np.float32(lo)).astype(np.float32)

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


def _check_profile_tear_from_roi(
    frame_img: np.ndarray,
    dx_roi: np.ndarray,
    dy_roi: np.ndarray,
    x0: int,
    y0: int,
    side_bases: dict[str, _SingleSideTPSBasis],
    origin_x: float,
    origin_y: float,
    px_per_mm: float,
    yaw_rad: float,
) -> bool:
    """Side-profile silhouette tear check evaluated on post-clamp pixel displacement (dx_roi, dy_roi)."""
    h, w = frame_img.shape[:2]
    rh, rw = dx_roi.shape[:2]
    yaw_deg = abs(math.degrees(math.atan2(math.sin(yaw_rad), math.cos(yaw_rad))))
    if yaw_deg < 60.0 or rh == 0 or rw == 0:
        return False
    near_sd = "R" if math.sin(yaw_rad) >= 0 else "L"
    tps_n = side_bases.get(near_sd)
    if tps_n is None:
        return False
    n3_fx = origin_x + float(tps_n.ctrl_rest_mm[tps_n.n3_idx, 0]) * px_per_mm
    n3_fy = origin_y + float(tps_n.ctrl_rest_mm[tps_n.n3_idx, 1]) * px_per_mm
    lx = int(round(n3_fx)) - x0
    ly = int(round(n3_fy)) - y0
    if not (0 <= lx < rw and 0 <= ly < rh):
        return False
    dx_n3_px = float(dx_roi[ly, lx])
    dir_sign = 1.0 if math.sin(yaw_rad) >= 0 else -1.0
    if dir_sign * dx_n3_px <= 14.0:
        return False
    n3_px = int(round(n3_fx))
    n3_py = int(round(n3_fy))
    in_x = max(0, min(w - 1, int(round(n3_px - dir_sign * 16.0 * px_per_mm))))
    out_x = max(0, min(w - 1, int(round(n3_px + dir_sign * abs(dx_n3_px)))))
    py_c = max(0, min(h - 1, n3_py))
    p_out = frame_img[py_c, out_x].astype(np.float32)
    p_in = frame_img[py_c, in_x].astype(np.float32)
    if frame_img.dtype == np.uint8:
        p_out *= np.float32(1.0 / 255.0)
        p_in *= np.float32(1.0 / 255.0)
    return float(np.linalg.norm(p_out - p_in)) > 0.25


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
            xs_g = ((np.arange(ix0, ix1, dtype=np.float32) - np.float32(mx0) + np.float32(0.5)) * np.float32(sw_g / gc_w)) - np.float32(0.5)
            ys_g = ((np.arange(iy0, iy1, dtype=np.float32) - np.float32(my0) + np.float32(0.5)) * np.float32(sh_g / gc_h)) - np.float32(0.5)
            gx_m, gy_m = np.meshgrid(xs_g.astype(np.float32), ys_g.astype(np.float32))
            out[iy0 - sy0 : iy1 - sy0, ix0 - sx0 : ix1 - sx0] = np.clip(
                cv2.remap(m.astype(np.float32, copy=False), gx_m, gy_m, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0),
                np.float32(0.0),
                np.float32(1.0),
            )
    return out


def _build_anatomical_pin_coarse(
    tps: _SingleSideTPSBasis,
    origin_x: float,
    origin_y: float,
    px_per_mm: float,
    yaw_rad: float,
    shoulder_xy: tuple[tuple[float, float, float] | None, tuple[float, float, float] | None] | None,
) -> np.ndarray:
    """Build superior clavicle/collar pin and C1 yaw-smooth lateral sleeve/armpit guard on the coarse TPS grid."""
    l_sh = shoulder_xy[0] if shoulder_xy is not None else None
    r_sh = shoulder_xy[1] if shoulder_xy is not None else None
    has_l = (
        l_sh is not None
        and len(l_sh) >= 3
        and float(l_sh[2]) >= 0.25
        and math.isfinite(float(l_sh[0]))
        and math.isfinite(float(l_sh[1]))
    )
    has_r = (
        r_sh is not None
        and len(r_sh) >= 3
        and float(r_sh[2]) >= 0.25
        and math.isfinite(float(r_sh[0]))
        and math.isfinite(float(r_sh[1]))
    )
    if has_l and has_r:
        assert l_sh is not None and r_sh is not None
        ny_f = 0.5 * (float(l_sh[1]) + float(r_sh[1]))
    elif has_l:
        assert l_sh is not None
        ny_f = float(l_sh[1])
    elif has_r:
        assert r_sh is not None
        ny_f = float(r_sh[1])
    else:
        ny_f = float(origin_y) - 130.0 * float(px_per_mm)

    us_g = np.linspace(tps.u_min, tps.u_max, tps.gw, dtype=np.float32)
    vs_g = np.linspace(tps.v_min, tps.v_max, tps.gh, dtype=np.float32)
    xs_grid = float(origin_x) + us_g * float(px_per_mm)
    ys_grid = float(origin_y) + vs_g * float(px_per_mm)
    collar_pin = _smoothstep(ys_grid, ny_f + 18.0 * px_per_mm, ny_f + 62.0 * px_per_mm).astype(np.float32)

    yaw_deg = math.degrees(math.atan2(math.sin(yaw_rad), math.cos(yaw_rad)))
    if has_l and has_r and abs(float(l_sh[0]) - float(r_sh[0])) > 40.0 * px_per_mm and abs(yaw_deg) < 48.0:
        assert l_sh is not None and r_sh is not None
        sh_lo = min(float(l_sh[0]), float(r_sh[0]))
        sh_hi = max(float(l_sh[0]), float(r_sh[0]))
        sh_w = sh_hi - sh_lo
        w_front_slv = float(1.0 - _smoothstep(abs(yaw_deg), 30.0, 48.0))
        w_pin_l = float(1.0 - _smoothstep(-yaw_deg, 5.0, 20.0))
        w_pin_r = float(1.0 - _smoothstep(yaw_deg, 5.0, 20.0))
        p_l = (1.0 - w_pin_l) + w_pin_l * _smoothstep(xs_grid, sh_lo + 0.02 * sh_w, sh_lo + 0.16 * sh_w)
        p_r = (1.0 - w_pin_r) + w_pin_r * (1.0 - _smoothstep(xs_grid, sh_hi - 0.16 * sh_w, sh_hi - 0.02 * sh_w))
        slv_pin = ((1.0 - w_front_slv) + w_front_slv * (p_l * p_r)).astype(np.float32)
    else:
        slv_pin = np.ones(tps.gw, dtype=np.float32)
    return (collar_pin[:, None] * slv_pin[None, :]).astype(np.float32)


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
    joint_basis: _SingleSideTPSBasis | None = None,
    shoulder_xy: tuple[tuple[float, float, float] | None, tuple[float, float, float] | None] | None = None,
    min_det_j_target: float = 0.26,
) -> tuple[int, int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, bool] | None:
    h, w = frame_img.shape[:2]
    active_sides = [sd for sd in ("L", "R") if side_weights.get(sd, 0.0) > 1e-6 and sd in side_bases]
    if not active_sides:
        return None

    use_joint = (
        len(active_sides) == 2
        and joint_basis is not None
        and "L" in deltas_by_side_mm
        and "R" in deltas_by_side_mm
    )
    if use_joint:
        assert joint_basis is not None
        u_min, u_max = joint_basis.u_min, joint_basis.u_max
        v_min, v_max = joint_basis.v_min, joint_basis.v_max
    else:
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

    if use_joint:
        assert joint_basis is not None
        w_L = np.float32(side_weights["L"])
        w_R = np.float32(side_weights["R"])
        du_all = np.concatenate([deltas_by_side_mm["L"][0] * w_L, deltas_by_side_mm["R"][0] * w_R], axis=0).astype(np.float32)
        dv_all = np.concatenate([deltas_by_side_mm["L"][1] * w_L, deltas_by_side_mm["R"][1] * w_R], axis=0).astype(np.float32)
        pin_coarse = _build_anatomical_pin_coarse(joint_basis, origin_x, origin_y, px_per_mm, yaw_rad, shoulder_xy)
        du_inv_mm, dv_inv_mm, clamped_j = _solve_single_side_coarse_field(
            joint_basis,
            du_all,
            dv_all,
            occ_coarse_soft=None,
            min_det_j_target=min_det_j_target,
            anatomical_pin_coarse=pin_coarse,
        )
        if clamped_j:
            det_j_clamped = True

        gx = (u_mm_vec - np.float32(joint_basis.u_min)) * np.float32(
            (joint_basis.gw - 1) / max(joint_basis.u_max - joint_basis.u_min, 1e-6)
        )
        gy = (v_mm_vec - np.float32(joint_basis.v_min)) * np.float32(
            (joint_basis.gh - 1) / max(joint_basis.v_max - joint_basis.v_min, 1e-6)
        )
        valid_x = np.flatnonzero((gx > np.float32(-1.0)) & (gx < np.float32(joint_basis.gw)))
        valid_y = np.flatnonzero((gy > np.float32(-1.0)) & (gy < np.float32(joint_basis.gh)))
        if valid_x.size > 0 and valid_y.size > 0:
            ix0, ix1 = int(valid_x[0]), int(valid_x[-1]) + 1
            iy0, iy1 = int(valid_y[0]), int(valid_y[-1]) + 1
            map_x, map_y = np.meshgrid(gx[ix0:ix1], gy[iy0:iy1])
            n_ch = 4 if compute_latent_mask else 3
            packed = np.empty((joint_basis.gh, joint_basis.gw, n_ch), dtype=np.float32)
            packed[..., 0] = du_inv_mm
            packed[..., 1] = dv_inv_mm
            packed[..., 2] = joint_basis.chest_mask_coarse
            if compute_latent_mask:
                packed[..., 3] = joint_basis.latent_core_coarse
            sampled = cv2.remap(packed, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            dx_roi[iy0:iy1, ix0:ix1] = sampled[..., 0] * ppm_f32
            dy_roi[iy0:iy1, ix0:ix1] = sampled[..., 1] * ppm_f32
            w_joint = np.float32(max(float(w_L), float(w_R)))
            chest_roi[iy0:iy1, ix0:ix1] = np.clip(sampled[..., 2], np.float32(0.0), np.float32(1.0)) * w_joint
            if compute_latent_mask:
                latent_roi[iy0:iy1, ix0:ix1] = np.clip(sampled[..., 3], np.float32(0.0), np.float32(1.0)) * w_joint
        return (x0, y0, x1, y1, dx_roi, dy_roi, chest_roi, latent_roi, det_j_clamped, False)

    w_both = float(min(side_weights.get("L", 0.0), side_weights.get("R", 0.0))) if len(active_sides) == 2 else 0.0

    for sd in active_sides:
        sw = float(side_weights[sd])
        sw_f32 = np.float32(sw)
        tps = side_bases[sd]
        du_s_mm, dv_s_mm = deltas_by_side_mm[sd]
        pin_coarse = _build_anatomical_pin_coarse(tps, origin_x, origin_y, px_per_mm, yaw_rad, shoulder_xy)

        du_inv_mm, dv_inv_mm, clamped_s = _solve_single_side_coarse_field(
            tps,
            du_s_mm * sw,
            dv_s_mm * sw,
            occ_coarse_soft=None,
            min_det_j_target=min_det_j_target,
            anatomical_pin_coarse=pin_coarse,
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

        if w_both > 1e-6:
            sgn_u = np.float32(1.0) if sd == "L" else np.float32(-1.0)
            half_w = _smoothstep(sgn_u * u_mm_vec[ix0:ix1], -12.0, 12.0).astype(np.float32)
            mid_taper = (np.float32(1.0 - w_both) + np.float32(w_both) * half_w)[None, :]
            dx_roi[iy0:iy1, ix0:ix1] += sampled[..., 0] * ppm_f32 * mid_taper
            dy_roi[iy0:iy1, ix0:ix1] += sampled[..., 1] * ppm_f32 * mid_taper
        else:
            dx_roi[iy0:iy1, ix0:ix1] += sampled[..., 0] * ppm_f32
            dy_roi[iy0:iy1, ix0:ix1] += sampled[..., 1] * ppm_f32
        cm_s = np.clip(sampled[..., 2], np.float32(0.0), np.float32(1.0)) * sw_f32
        np.maximum(chest_roi[iy0:iy1, ix0:ix1], cm_s, out=chest_roi[iy0:iy1, ix0:ix1])
        if compute_latent_mask:
            lm_s = np.clip(sampled[..., 3], np.float32(0.0), np.float32(1.0)) * sw_f32
            np.maximum(latent_roi[iy0:iy1, ix0:ix1], lm_s, out=latent_roi[iy0:iy1, ix0:ix1])

    # Profile tear is evaluated post-clamp inside _finalize_and_remap_roi when tear_ctx is passed.
    return (x0, y0, x1, y1, dx_roi, dy_roi, chest_roi, latent_roi, det_j_clamped, False)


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
    silhouette_alpha_full: np.ndarray | None = None,
    silhouette_matte: Any = None,
    tear_ctx: tuple[dict[str, _SingleSideTPSBasis], float, float, float, float] | None = None,
    zero_fallback_out: list[bool] | None = None,
) -> tuple[np.ndarray, np.ndarray, bool, float, bool, float, float, tuple[np.ndarray, np.ndarray] | None]:
    h, w = frame_img.shape[:2]
    rh, rw = y1 - y0, x1 - x0
    frame_is_u8 = frame_img.dtype == np.uint8
    out_is_u8 = out_frame.dtype == np.uint8

    has_occ, occ_roi = _extract_occ_roi(occ_frame, occ_patch, x0, y0, x1, y1, occ_is_u8=occ_is_u8)

    use_silhouette_plate = (silhouette_alpha_full is not None) or (silhouette_matte is not None)
    if (not has_external_matte) and (not use_silhouette_plate) and has_occ and occ_roi is not None:
        occ_dil = cv2.dilate((occ_roi > 0.35).astype(np.uint8), _ELLIPSE_5X5)
        dist_o = cv2.distanceTransform((occ_dil == 0).astype(np.uint8), cv2.DIST_L2, 5)
        ramp_o = float(np.clip(0.08 * min(rh, rw), 10.0, 18.0))
        keep_px = _smoothstep(dist_o / np.float32(ramp_o), 0.0, 1.0).astype(np.float32)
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

    dx_roi, dy_roi, clamped_now, min_det_j_px, zero_fb = _clamp_pixel_det_j_roi_with_status(
        dx_roi, dy_roi, floor=0.20, target=0.205
    )
    if clamped_now:
        det_j_clamped = True
    if zero_fb and zero_fallback_out is not None:
        zero_fallback_out.append(True)

    if tear_ctx is not None:
        profile_tear = _check_profile_tear_from_roi(frame_img, dx_roi, dy_roi, x0, y0, *tear_ctx)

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

    # Resolve optional silhouette alpha crop for shape-first premultiplied compositing
    a0_src: np.ndarray | None = None
    if silhouette_alpha_full is not None and silhouette_alpha_full.shape[:2] == (h, w):
        cand_a = silhouette_alpha_full[sy0:sy1, sx0:sx1]
        if cand_a.size and bool(np.all(np.isfinite(cand_a))):
            a0_src = np.clip(cand_a.astype(np.float32, copy=False), np.float32(0.0), np.float32(1.0))
    elif silhouette_matte is not None:
        a0_src = _sample_alpha_roi_crop(silhouette_matte, sx0, sy0, sx1, sy1)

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

        a0_roi = a0_src[y0 - sy0 : y1 - sy0, x0 - sx0 : x1 - sx0]
        a1_roi = cv2.remap(a0_src, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        a1_roi = np.clip(a1_roi, np.float32(0.0), np.float32(1.0))

        if has_occ and occ_roi is not None:
            _, occ_src = _extract_occ_roi(occ_frame, occ_patch, sx0, sy0, sx1, sy1, occ_is_u8=occ_is_u8)
            if occ_src is None:
                occ_src = np.zeros((sy1 - sy0, sx1 - sx0), dtype=np.float32)
            occ_dil_src = cv2.dilate((occ_src > 0.25).astype(np.uint8), _ELLIPSE_5X5).astype(np.float32)
            w_src = a0_src * np.clip(np.float32(1.0) - occ_dil_src, np.float32(0.0), np.float32(1.0))
            w_den = cv2.remap(w_src, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        else:
            w_src = a0_src
            w_den = a1_roi

        w_premul = cv2.remap(
            src_crop * w_src[..., None], map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        fg_w = np.where(
            w_den[..., None] >= np.float32(0.05),
            np.clip(w_premul / np.maximum(w_den[..., None], np.float32(0.05)), np.float32(0.0), np.float32(1.0)),
            orig_roi,
        )

        moved_sil = (mag2 > np.float32(1e-6)) if mag2 is not None else np.zeros((rh, rw), dtype=bool)
        if has_external_matte and has_occ and occ_roi is not None:
            interior_holes = (w_den < np.float32(0.05)) & (chest_roi > np.float32(0.20)) & (occ_roi < np.float32(0.99)) & moved_sil
            chest_area = max(float((chest_roi > np.float32(0.20)).sum()), 1.0)
            hole_frac = float(interior_holes.sum()) / chest_area

        vacated = (a0_roi > np.float32(0.02)) & (a1_roi < np.float32(0.98)) & moved_sil
        bg_plate_roi = orig_roi
        if vacated.any():
            ys_v, xs_v = np.nonzero(vacated)
            oy_off, ox_off = y0 - sy0, x0 - sx0
            sh_c, sw_c = src_crop.shape[:2]
            ty0 = max(0, int(ys_v.min()) + oy_off - 18)
            ty1 = min(sh_c, int(ys_v.max()) + oy_off + 19)
            tx0 = max(0, int(xs_v.min()) + ox_off - 18)
            tx1 = min(sw_c, int(xs_v.max()) + ox_off + 19)
            a0_tight = a0_src[ty0:ty1, tx0:tx1]
            fg_tight = cv2.dilate((a0_tight > 0.08).astype(np.uint8), _ELLIPSE_5X5)
            if (fg_tight == 0).any():
                rgb_tight = src_crop[ty0:ty1, tx0:tx1]
                th_t, tw_t = rgb_tight.shape[:2]
                rgb_u8 = np.clip(np.rint(rgb_tight * np.float32(255.0)), 0.0, 255.0).astype(np.uint8)
                mask_u8 = (fg_tight > 0).astype(np.uint8) * 255
                if max(th_t, tw_t) > 96:
                    sc_t = 96.0 / float(max(th_t, tw_t))
                    dw_t = max(4, int(round(tw_t * sc_t)))
                    dh_t = max(4, int(round(th_t * sc_t)))
                    rgb_s = cv2.resize(rgb_u8, (dw_t, dh_t), interpolation=cv2.INTER_AREA)
                    mask_s = cv2.resize(mask_u8, (dw_t, dh_t), interpolation=cv2.INTER_NEAREST)
                    if (mask_s == 0).any():
                        inp_s = cv2.inpaint(rgb_s, mask_s, 3, cv2.INPAINT_TELEA)
                        inp_u8 = cv2.resize(inp_s, (tw_t, th_t), interpolation=cv2.INTER_LINEAR)
                    else:
                        inp_u8 = cv2.inpaint(rgb_u8, mask_u8, 3, cv2.INPAINT_TELEA)
                else:
                    inp_u8 = cv2.inpaint(rgb_u8, mask_u8, 3, cv2.INPAINT_TELEA)
                inp_f32 = inp_u8.astype(np.float32) * np.float32(1.0 / 255.0)
                bg_plate_roi = orig_roi.copy()
                # Paste overlapping slice into destination ROI coordinates
                iy0_p = max(0, ty0 - oy_off)
                iy1_p = min(rh, ty1 - oy_off)
                ix0_p = max(0, tx0 - ox_off)
                ix1_p = min(rw, tx1 - ox_off)
                if iy1_p > iy0_p and ix1_p > ix0_p:
                    sy0_p = iy0_p + oy_off - ty0
                    sy1_p = iy1_p + oy_off - ty0
                    sx0_p = ix0_p + ox_off - tx0
                    sx1_p = ix1_p + ox_off - tx0
                    bg_plate_roi[iy0_p:iy1_p, ix0_p:ix1_p] = inp_f32[sy0_p:sy1_p, sx0_p:sx1_p]

        bg_use = np.where((a0_roi < np.float32(0.02))[..., None], orig_roi, bg_plate_roi)
        comp = fg_w * a1_roi[..., None] + bg_use * (np.float32(1.0) - a1_roi[..., None])
        if has_occ and occ_roi is not None:
            occ_a = np.clip(occ_roi, np.float32(0.0), np.float32(1.0))[..., None]
            comp = comp * (np.float32(1.0) - occ_a) + orig_roi * occ_a

        write_mask = (
            moved_sil
            & ((a0_roi > np.float32(0.01)) | (a1_roi > np.float32(0.01)))
            & ((cm_roi > np.float32(1e-4)) | (a1_roi > np.float32(0.01)))
        )
        if has_occ and occ_roi is not None:
            write_mask = write_mask & (occ_roi < np.float32(0.999))

        out_roi = np.where(write_mask[..., None], np.clip(comp, np.float32(0.0), np.float32(1.0)), orig_roi)
        cm_roi = np.where(
            write_mask,
            np.clip(np.maximum(cm_roi, np.maximum(a0_roi, a1_roi)), np.float32(0.0), np.float32(1.0)),
            np.float32(0.0),
        )

        if out_is_u8:
            cm_roi_u8 = np.clip(np.rint(cm_roi * np.float32(255.0)), np.float32(0.0), np.float32(255.0)).astype(np.uint8)
            roi_u8_out = np.clip(np.rint(out_roi * np.float32(255.0)), np.float32(0.0), np.float32(255.0)).astype(np.uint8)
            if write_mask.any():
                out_roi_view = out_frame[y0:y1, x0:x1]
                if out_frame.flags.c_contiguous and out_roi_view.strides[-1] == 1:
                    cv2.copyTo(roi_u8_out, write_mask.view(np.uint8), out_roi_view)
                else:
                    out_roi_view[write_mask] = roi_u8_out[write_mask]
            if comp_mask_dst is not None:
                np.maximum(comp_mask_dst[y0:y1, x0:x1], cm_roi_u8, out=comp_mask_dst[y0:y1, x0:x1])
        else:
            out_frame[y0:y1, x0:x1] = out_roi
            if comp_mask_dst is not None:
                np.maximum(comp_mask_dst[y0:y1, x0:x1], cm_roi, out=comp_mask_dst[y0:y1, x0:x1])
    elif frame_is_u8 and out_is_u8 and not (has_external_matte and has_occ):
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
        tear_ctx=(side_bases, origin_x, origin_y, px_per_mm, yaw_rad),
    )
