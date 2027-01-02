"""Occlusion geometry: COCO-17 depth-ordered forearm+hand capsules, DIS outlier blobs, sparse patches, mask normalization."""

from __future__ import annotations

import math

import cv2
import numpy as np

from ..perception.protocol import _safe_cast_to_f32


def rasterize_pose_capsules_patch(
    kp: dict[str, tuple[float, float, float]] | None,
    yaw_rad: float,
    sternum_x: float,
    px_per_mm: float,
    h: int,
    w: int,
    *,
    compact_u8: bool = False,
) -> tuple[int, int, int, int, np.ndarray] | None:
    """Rasterize yaw depth-ordered forearm+hand capsules & palm disks into a tight analytical bbox patch."""
    if not kp:
        return None
    yaw_deg = math.degrees(math.atan2(math.sin(yaw_rad), math.cos(yaw_rad)))
    cap_r = max(8.0, 38.0 * px_per_mm)
    r = max(3, int(round(cap_r)))
    hand_r = max(r, max(12, int(round(46.0 * px_per_mm))))

    arms_to_draw: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]] = []

    def _collect_arm(elb_k: str, wri_k: str) -> None:
        e, wr = kp[elb_k], kp[wri_k]
        if e[2] >= 0.25 and wr[2] >= 0.25:
            dvx = wr[0] - e[0]
            dvy = wr[1] - e[1]
            hx = wr[0] + 0.45 * dvx
            hy = wr[1] + 0.45 * dvy
            palm_x = wr[0] + 0.30 * dvx
            palm_y = wr[1] + 0.30 * dvy
            arms_to_draw.append(((e[0], e[1]), (hx, hy), (palm_x, palm_y)))

    if yaw_deg > 20.0:
        _collect_arm("r_elb", "r_wri")
        if kp["l_wri"][2] >= 0.25 and kp["l_wri"][0] > sternum_x:
            _collect_arm("l_elb", "l_wri")
    elif yaw_deg < -20.0:
        _collect_arm("l_elb", "l_wri")
        if kp["r_wri"][2] >= 0.25 and kp["r_wri"][0] < sternum_x:
            _collect_arm("r_elb", "r_wri")
    else:
        _collect_arm("r_elb", "r_wri")
        _collect_arm("l_elb", "l_wri")

    if not arms_to_draw:
        return None

    pad = max(r, hand_r) + 2  # +2 accounts for LINE_AA anti-aliased fringe
    min_x = min(min(int(round(p0[0])), int(round(p1[0]))) for p0, p1, _ in arms_to_draw)
    max_x = max(max(int(round(p0[0])), int(round(p1[0]))) for p0, p1, _ in arms_to_draw)
    min_y = min(min(int(round(p0[1])), int(round(p1[1]))) for p0, p1, _ in arms_to_draw)
    max_y = max(max(int(round(p0[1])), int(round(p1[1]))) for p0, p1, _ in arms_to_draw)
    x0 = max(0, min_x - pad)
    y0 = max(0, min_y - pad)
    x1 = min(w, max_x + pad + 1)
    y1 = min(h, max_y + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return None

    patch = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8 if compact_u8 else np.float32)
    col: float | int = 255 if compact_u8 else 1.0
    for p0, p1, palm in arms_to_draw:
        cv2.line(
            patch,
            (int(round(p0[0])) - x0, int(round(p0[1])) - y0),
            (int(round(p1[0])) - x0, int(round(p1[1])) - y0),
            col,
            thickness=2 * r,
            lineType=cv2.LINE_AA,
        )
        cv2.circle(
            patch,
            (int(round(palm[0])) - x0, int(round(palm[1])) - y0),
            hand_r,
            col,
            thickness=-1,
            lineType=cv2.LINE_AA,
        )
    if patch.max() <= 0:
        return None
    return (x0, y0, x1, y1, patch)


def rasterize_pose_capsules(
    kp: dict[str, tuple[float, float, float]] | None,
    yaw_rad: float,
    sternum_x: float,
    px_per_mm: float,
    h: int,
    w: int,
    *,
    compact_u8: bool = False,
) -> np.ndarray | None:
    """Explicitly rasterize yaw depth-ordered forearm+hand capsules for one frame (None when no arms drawn)."""
    p = rasterize_pose_capsules_patch(kp, yaw_rad, sternum_x, px_per_mm, h, w, compact_u8=compact_u8)
    if p is None:
        return None
    x0, y0, x1, y1, patch = p
    occ = np.zeros((h, w), dtype=patch.dtype)
    occ[y0:y1, x0:x1] = patch
    return occ


def merge_occ_patch(
    p_a: tuple[int, int, int, int, np.ndarray] | None,
    p_b: tuple[int, int, int, int, np.ndarray] | None,
) -> tuple[int, int, int, int, np.ndarray] | None:
    """Merge two sparse per-frame uint8 occlusion patches into their bounding-box maximum."""
    if p_a is None:
        return p_b
    if p_b is None:
        return p_a
    ax0, ay0, ax1, ay1, ma = p_a
    bx0, by0, bx1, by1, mb = p_b
    ux0, uy0 = min(ax0, bx0), min(ay0, by0)
    ux1, uy1 = max(ax1, bx1), max(ay1, by1)
    out = np.zeros((uy1 - uy0, ux1 - ux0), dtype=ma.dtype)
    out[ay0 - uy0 : ay1 - uy0, ax0 - ux0 : ax1 - ux0] = ma
    sub = out[by0 - uy0 : by1 - uy0, bx0 - ux0 : bx1 - ux0]
    np.maximum(sub, mb, out=sub)
    return (ux0, uy0, ux1, uy1, out)


def _chest_roi_bounds(
    anchor_x: float,
    anchor_y: float,
    anchor_type: str,
    yaw_rad: float,
    px_per_mm: float,
    h: int,
    w: int,
) -> tuple[float, float, float, float, int, int, int, int]:
    cx = anchor_x + (100.0 * math.sin(yaw_rad) * px_per_mm if anchor_type == "thorax_midline" else 0.0)
    cy = anchor_y
    if abs(math.degrees(math.atan2(math.sin(yaw_rad), math.cos(yaw_rad)))) < 62.0:
        rx = max(36.0, 175.0 * px_per_mm)
        ry = max(32.0, 105.0 * px_per_mm)
    else:
        rx = max(28.0, 95.0 * px_per_mm)
        ry = max(32.0, 105.0 * px_per_mm)
    x0 = max(0, int(math.floor(cx - rx * 1.1)))
    x1 = min(w, int(math.ceil(cx + rx * 1.1)))
    y0 = max(0, int(math.floor(cy - ry * 1.1)))
    y1 = min(h, int(math.ceil(cy + ry * 1.1)))
    return (cx, cy, rx, ry, x0, y0, x1, y1)


def compute_chest_occ_coverage_fast(
    occ_frame: np.ndarray | None,
    anchor_x: float,
    anchor_y: float,
    anchor_type: str,
    yaw_rad: float,
    px_per_mm: float,
    *,
    occ_is_u8_255: bool = False,
    occ_patch: tuple[int, int, int, int, np.ndarray] | None = None,
    frame_shape: tuple[int, int] | None = None,
) -> float:
    """Fast ROI-local chest occlusion coverage fraction (supports both dense frames and sparse patches)."""
    if occ_frame is not None:
        h, w = occ_frame.shape[:2]
    elif frame_shape is not None:
        h, w = frame_shape
    else:
        return 0.0
    cx, cy, rx, ry, x0, y0, x1, y1 = _chest_roi_bounds(anchor_x, anchor_y, anchor_type, yaw_rad, px_per_mm, h, w)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return 0.0

    inv_rx = np.float32(1.0 / max(rx, 1.0))
    inv_ry = np.float32(1.0 / max(ry, 1.0))
    r2_thr = np.float32(0.96 * 0.96)

    if occ_patch is not None:
        # Intersect sparse patch directly with chest ellipse without allocating full-ROI zeros
        px0, py0, px1, py1, p_arr = occ_patch
        ix0, iy0 = max(x0, px0), max(y0, py0)
        ix1, iy1 = min(x1, px1), min(y1, py1)
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        use_u8_scale = bool(occ_is_u8_255 and p_arr.dtype == np.uint8)
        sub_p = p_arr[iy0 - py0 : iy1 - py0, ix0 - px0 : ix1 - px0]
        if use_u8_scale:
            if int(sub_p.max()) < 3:
                return 0.0
        else:
            if float(sub_p.max()) < 0.01:
                return 0.0

        sub_dx = (np.arange(ix0, ix1, dtype=np.float32) - np.float32(cx)) * inv_rx
        sub_dy = (np.arange(iy0, iy1, dtype=np.float32) - np.float32(cy)) * inv_ry
        sub_active = (sub_dx[None, :] * sub_dx[None, :] + sub_dy[:, None] * sub_dy[:, None]) < r2_thr
        if not sub_active.any():
            return 0.0
        occ_sum = float(np.sum(sub_p[sub_active], dtype=np.float64))

        # Exact 1D ellipse pixel count over [y0:y1, x0:x1] without allocating a 2D full-ROI array
        dx_full = (np.arange(x0, x1, dtype=np.float32) - np.float32(cx)) * inv_rx
        dy_full = (np.arange(y0, y1, dtype=np.float32) - np.float32(cy)) * inv_ry
        rem_y = r2_thr - dy_full * dy_full
        rem_pos = rem_y[rem_y > np.float32(0.0)]
        if rem_pos.size == 0:
            return 0.0
        half_dx = np.sqrt(rem_pos)
        lo_i = np.searchsorted(dx_full, -half_dx, side="right")
        hi_i = np.searchsorted(dx_full, half_dx, side="left")
        total_active = int(np.sum(np.maximum(0, hi_i - lo_i)))
        if total_active <= 0:
            return 0.0
        mean_v = occ_sum / float(total_active)
        return mean_v * (1.0 / 255.0) if use_u8_scale else mean_v

    if occ_frame is None:
        return 0.0
    roi = occ_frame[y0:y1, x0:x1]
    use_u8_scale = bool(occ_is_u8_255 and roi.dtype == np.uint8)
    if use_u8_scale:
        if int(roi.max()) < 3:
            return 0.0
    else:
        if float(roi.max()) < 0.01:
            return 0.0

    dx_n = (np.arange(x0, x1, dtype=np.float32) - np.float32(cx)) * inv_rx
    dy_n = (np.arange(y0, y1, dtype=np.float32) - np.float32(cy)) * inv_ry
    active = (dx_n[None, :] * dx_n[None, :] + dy_n[:, None] * dy_n[:, None]) < r2_thr
    if not active.any():
        return 0.0
    mean_v = float(np.mean(roi[active]))
    return mean_v * (1.0 / 255.0) if use_u8_scale else mean_v


def compute_occ_metrics_for_shot(
    occ_shot: np.ndarray,
    anchor_x: np.ndarray,
    anchor_y: np.ndarray,
    anchor_type: str,
    yaw_rad: np.ndarray,
    px_per_mm: float,
    subj_vx: np.ndarray | None = None,
    subj_vy: np.ndarray | None = None,
    *,
    has_occ_frame: np.ndarray | None = None,
    occ_bboxes: list[tuple[int, int, int, int] | None] | None = None,
    occ_is_u8_255: bool = False,
    occ_patches: list[tuple[int, int, int, int, np.ndarray] | None] | None = None,
    frame_shape: tuple[int, int] | None = None,
    fps: float = 24.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-frame (occ_coverage, is_quasi_static_occ) for a shot occlusion mask."""
    n = len(anchor_x)
    occ_coverage = np.zeros(n, dtype=np.float32)
    is_quasi_static = np.zeros(n, dtype=bool)
    occ_centroids: list[tuple[float, float] | None] = [None] * n

    if subj_vx is None:
        subj_vx = np.concatenate([[0.0], np.diff(anchor_x)])
    if subj_vy is None:
        subj_vy = np.concatenate([[0.0], np.diff(anchor_y)])

    use_patches = occ_patches is not None and len(occ_patches) == n
    use_u8_scale = bool(occ_is_u8_255 and (use_patches or occ_shot.dtype == np.uint8))
    if frame_shape is not None:
        fh, fw = frame_shape
    elif occ_shot.ndim >= 3 and occ_shot.shape[1] > 0 and occ_shot.shape[2] > 0:
        fh, fw = int(occ_shot.shape[1]), int(occ_shot.shape[2])
    else:
        fh, fw = 0, 0

    for t in range(n):
        if has_occ_frame is not None and not bool(has_occ_frame[t]):
            continue
        if use_patches:
            assert occ_patches is not None
            patch_t = occ_patches[t]
            if patch_t is None:
                continue
            occ_coverage[t] = compute_chest_occ_coverage_fast(
                None,
                float(anchor_x[t]),
                float(anchor_y[t]),
                anchor_type,
                float(yaw_rad[t]),
                px_per_mm,
                occ_is_u8_255=use_u8_scale,
                occ_patch=patch_t,
                frame_shape=(fh, fw) if fh > 0 and fw > 0 else frame_shape,
            )
            if occ_coverage[t] > 0.005 and fh > 0 and fw > 0:
                _, _, _, _, rx0, ry0, rx1, ry1 = _chest_roi_bounds(
                    float(anchor_x[t]), float(anchor_y[t]), anchor_type, float(yaw_rad[t]), px_per_mm, fh, fw
                )
                px0, py0, px1, py1, p_arr = patch_t
                ix0, iy0 = max(rx0, px0), max(ry0, py0)
                ix1, iy1 = min(rx1, px1), min(ry1, py1)
                if ix1 > ix0 and iy1 > iy0:
                    sub = p_arr[iy0 - py0 : iy1 - py0, ix0 - px0 : ix1 - px0]
                    occ_pix = (sub > 89) if (use_u8_scale and sub.dtype == np.uint8) else (sub > 0.35)
                    mom = cv2.moments(occ_pix.view(np.uint8), binaryImage=True)
                    m00 = mom["m00"]
                    if m00 >= 16.0:
                        occ_centroids[t] = (float(ix0) + float(mom["m10"] / m00), float(iy0) + float(mom["m01"] / m00))
            continue

        occ_coverage[t] = compute_chest_occ_coverage_fast(
            occ_shot[t],
            float(anchor_x[t]),
            float(anchor_y[t]),
            anchor_type,
            float(yaw_rad[t]),
            px_per_mm,
            occ_is_u8_255=use_u8_scale,
        )
        if occ_coverage[t] > 0.005 and fh > 0 and fw > 0:
            _, _, _, _, rx0, ry0, rx1, ry1 = _chest_roi_bounds(
                float(anchor_x[t]), float(anchor_y[t]), anchor_type, float(yaw_rad[t]), px_per_mm, fh, fw
            )
            bb = occ_bboxes[t] if (occ_bboxes is not None and t < len(occ_bboxes)) else None
            if bb is not None:
                ix0, iy0 = max(rx0, bb[0]), max(ry0, bb[1])
                ix1, iy1 = min(rx1, bb[2]), min(ry1, bb[3])
            else:
                ix0, iy0, ix1, iy1 = rx0, ry0, rx1, ry1
            if ix1 > ix0 and iy1 > iy0:
                sub = occ_shot[t, iy0:iy1, ix0:ix1]
                occ_pix = (sub > 89) if use_u8_scale else (sub > 0.35)
                mom = cv2.moments(occ_pix.view(np.uint8), binaryImage=True)
                m00 = mom["m00"]
                if m00 >= 16.0:
                    occ_centroids[t] = (float(ix0) + float(mom["m10"] / m00), float(iy0) + float(mom["m01"] / m00))

    # Scale velocity and streak thresholds consistently with px_per_mm and fps
    # (at reference ppm=0.5, fps=24.0 -> vel_thr=1.5 px/f, streak=4 frames)
    eff_fps = max(float(fps), 1.0)
    eff_ppm = max(float(px_per_mm), 0.15)
    vel_thr_px = max(0.5, 72.0 * eff_ppm / eff_fps)
    streak_frames = max(3, int(round(4.0 * eff_fps / 24.0)))

    consec_slow = 0
    for t in range(n):
        if occ_coverage[t] > 0.02 and t > 0 and occ_centroids[t] is not None and occ_centroids[t - 1] is not None:
            vox = occ_centroids[t][0] - occ_centroids[t - 1][0]
            voy = occ_centroids[t][1] - occ_centroids[t - 1][1]
            rel_v = math.hypot(vox - float(subj_vx[t]), voy - float(subj_vy[t]))
            if rel_v < vel_thr_px:
                consec_slow += 1
            else:
                consec_slow = 0
            if consec_slow >= streak_frames:
                is_quasi_static[t] = True
                for k_prev in range(max(0, t - (streak_frames - 1)), t):
                    if occ_coverage[k_prev] > 0.02:
                        is_quasi_static[k_prev] = True
        elif occ_coverage[t] <= 0.02:
            consec_slow = 0

    return (occ_coverage, is_quasi_static)


def normalize_external_occlusion_mask(mask: np.ndarray | None, b: int, h: int, w: int) -> np.ndarray | None:
    """Normalize external occlusion_mask preserving legacy binary {0, 1} uint8 vs [0..255] uint8 mattes."""
    if mask is None:
        return None
    raw_m = np.asarray(mask)
    if raw_m.dtype == np.uint8 and raw_m.size > 0 and int(raw_m.max()) > 1:
        m = raw_m.astype(np.float32) * (1.0 / 255.0)
    else:
        m = np.nan_to_num(_safe_cast_to_f32(raw_m, copy=False), nan=0.0, posinf=1.0, neginf=0.0)
    if m.ndim == 2:
        m = np.repeat(m[None, ...], b, axis=0)
    elif m.ndim == 4 and m.shape[-1] == 1:
        m = m[..., 0]
    if m.ndim != 3:
        raise ValueError(f"Expected occlusion_mask shape (B, H, W) or (H, W), got {m.shape}.")
    if m.shape[0] == 1 and b > 1:
        m = np.repeat(m, b, axis=0)
    elif m.shape[0] != b:
        raise ValueError(
            f"occlusion_mask batch length ({m.shape[0]}) does not match video frame count ({b}); "
            "expected singleton (1 frame or 2D) or exact match B."
        )
    if m.shape[1] != h or m.shape[2] != w:
        out = np.empty((b, h, w), dtype=np.float32)
        for t in range(b):
            out[t] = cv2.resize(m[t], (w, h), interpolation=cv2.INTER_LINEAR)
        m = out
    return np.clip(m, 0.0, 1.0)
