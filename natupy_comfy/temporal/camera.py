"""Camera motion compensation: Shi-Tomasi + FB-LK + quadrant-balanced RANSAC similarity + zero-phase bandpass."""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.signal import butter, sosfiltfilt


def zero_phase_bandpass(x: np.ndarray, fps: float, low_hz: float = 0.75, high_hz: float = 4.5) -> np.ndarray:
    """Zero-phase Butterworth bandpass removing DC/drift and high-freq jitter with linear detrend for short shots."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    if n < 6 or fps <= 0.0:
        return arr - float(np.mean(arr)) if n > 0 else arr
    nyq = 0.5 * float(fps)
    hi = min(high_hz, nyq * 0.92)
    lo = min(low_hz, hi * 0.5)
    if hi <= lo or n < 9:
        t = np.arange(n, dtype=np.float64)
        return arr - np.polyval(np.polyfit(t, arr, 1), t)
    sos = butter(2, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
    padlen = min(n - 1, 15)
    try:
        return sosfiltfilt(sos, arr, padlen=padlen)
    except ValueError:
        t = np.arange(n, dtype=np.float64)
        return arr - np.polyval(np.polyfit(t, arr, 1), t)


def estimate_high_freq_noise_px(
    dx: np.ndarray, dy: np.ndarray, fps: float, cutoff_hz: float = 6.0
) -> float:
    """Estimate tracker high-frequency noise (px RMS) from residual above 6 Hz."""
    n = len(dx)
    if n < 5:
        return 0.0
    nyq = 0.5 * float(fps)
    if nyq > cutoff_hz * 1.08 and n >= 9:
        sos = butter(2, cutoff_hz / nyq, btype="highpass", output="sos")
        padlen = min(n - 1, 12)
        try:
            hx = sosfiltfilt(sos, dx, padlen=padlen)
            hy = sosfiltfilt(sos, dy, padlen=padlen)
            sl = slice(1, -1) if n >= 8 else slice(None)
            return float(math.hypot(float(np.std(hx[sl])), float(np.std(hy[sl]))))
        except ValueError:
            pass
    if n >= 6:
        d3x = np.diff(dx, n=3)
        d3y = np.diff(dy, n=3)
        sx = float(np.median(np.abs(d3x))) / (0.6745 * math.sqrt(20.0)) if len(d3x) else 0.0
        sy = float(np.median(np.abs(d3y))) / (0.6745 * math.sqrt(20.0)) if len(d3y) else 0.0
        return float(math.hypot(sx, sy))
    d2x = np.diff(dx, n=2)
    d2y = np.diff(dy, n=2)
    sx = float(np.median(np.abs(d2x))) / (0.6745 * math.sqrt(6.0)) if len(d2x) else 0.0
    sy = float(np.median(np.abs(d2y))) / (0.6745 * math.sqrt(6.0)) if len(d2y) else 0.0
    return float(math.hypot(sx, sy))


def compute_camera_similarity_step(
    prev_gray_s: np.ndarray,
    curr_gray_s: np.ndarray,
    subj_boxes_s: list[tuple[int, int, int, int]],
    scale_inv: float,
) -> tuple[bool, np.ndarray | None]:
    """Estimate background 4-DOF similarity matrix M via Shi-Tomasi + FB-checked LK + quadrant-balanced RANSAC.

    Excludes ALL detected subjects' bounding boxes so other people are never mistaken for static background.
    Thresholds scale consistently with `scale_inv` for 1080p/4K video.
    """
    hs, ws = prev_gray_s.shape[:2]
    bg_mask = np.full((hs, ws), 255, dtype=np.uint8)
    for bx0, by0, bx1, by1 in subj_boxes_s:
        bx0_c, by0_c = max(0, min(ws, bx0)), max(0, min(hs, by0))
        bx1_c, by1_c = max(bx0_c, min(ws, bx1)), max(by0_c, min(hs, by1))
        bg_mask[by0_c:by1_c, bx0_c:bx1_c] = 0

    pts0 = cv2.goodFeaturesToTrack(
        prev_gray_s,
        maxCorners=200,
        qualityLevel=0.01,
        minDistance=max(8, int(round(min(hs, ws) * 0.03))),
        mask=bg_mask,
    )
    if pts0 is None or len(pts0) < 16:
        return (False, None)

    lk_params = dict(
        winSize=(15, 15),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.02),
    )
    pts1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(prev_gray_s, curr_gray_s, pts0, None, **lk_params)
    if pts1 is None or st_fwd is None:
        return (False, None)
    pts0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(curr_gray_s, prev_gray_s, pts1, None, **lk_params)
    if pts0_back is None or st_bwd is None:
        return (False, None)

    si = max(float(scale_inv), 1.0)
    fb_thr = max(1.5, 0.55 * si)
    fb_err_px = np.linalg.norm((pts0 - pts0_back).reshape(-1, 2), axis=1) * scale_inv
    good = (st_fwd.ravel() == 1) & (st_bwd.ravel() == 1) & (fb_err_px < fb_thr)
    p0 = pts0.reshape(-1, 2)[good]
    p1 = pts1.reshape(-1, 2)[good]
    if len(p0) < 16:
        return (False, None)

    M, inliers = cv2.estimateAffinePartial2D(
        p0,
        p1,
        method=cv2.RANSAC,
        ransacReprojThreshold=max(0.35, 2.0 / si),
        maxIters=500,
        confidence=0.99,
    )
    if M is None or inliers is None:
        return (False, None)

    inl_mask = inliers.ravel().astype(bool)
    if int(inl_mask.sum()) < 16:
        return (False, None)

    p0_i = p0[inl_mask]
    p1_i = p1[inl_mask]

    qx = p0_i[:, 0] >= (0.5 * ws)
    qy = p0_i[:, 1] >= (0.5 * hs)
    if len(set(zip(qx.tolist(), qy.tolist()))) < 3:
        return (False, None)

    pred = (p0_i @ M[:, :2].T) + M[:, 2]
    res_px = np.linalg.norm(pred - p1_i, axis=1) * scale_inv
    med_res_thr = max(1.2, 0.45 * si)
    if float(np.median(res_px)) >= med_res_thr:
        return (False, None)

    return (True, M)


def eval_camera_motion_at(
    M: np.ndarray,
    eval_pt_s: tuple[float, float],
    scale_inv: float,
) -> tuple[float, float]:
    """Evaluate camera similarity matrix M at eval_pt_s in full-res pixels with static-camera deadband."""
    ex, ey = eval_pt_s
    nx = float(M[0, 0] * ex + M[0, 1] * ey + M[0, 2])
    ny = float(M[1, 0] * ex + M[1, 1] * ey + M[1, 2])
    dx_px = (nx - ex) * scale_inv
    dy_px = (ny - ey) * scale_inv
    if math.hypot(dx_px, dy_px) < 0.02:
        return (0.0, 0.0)
    return (dx_px, dy_px)


def compute_camera_motion_step(
    prev_gray_s: np.ndarray,
    curr_gray_s: np.ndarray,
    subj_boxes_s: list[tuple[int, int, int, int]],
    eval_pt_s: tuple[float, float],
    scale_inv: float,
) -> tuple[bool, float, float]:
    """Estimate background 4-DOF similarity motion via Shi-Tomasi + FB-checked LK + quadrant-balanced RANSAC.

    Excludes ALL detected subjects' bounding boxes so other people are never mistaken for static background.
    """
    ok, M = compute_camera_similarity_step(prev_gray_s, curr_gray_s, subj_boxes_s, scale_inv)
    if not ok or M is None:
        return (False, 0.0, 0.0)
    dx_px, dy_px = eval_camera_motion_at(M, eval_pt_s, scale_inv)
    return (True, dx_px, dy_px)


def repair_camera_steps(
    cam_dx: np.ndarray,
    cam_dy: np.ndarray,
    subj_vx: np.ndarray,
    subj_vy: np.ndarray,
    ransac_valid: np.ndarray,
) -> None:
    """Linearly fill isolated RANSAC gaps and clamp uncorroborated single-frame spikes in-place."""
    n = len(cam_dx)
    if n <= 1:
        return
    valid_step_idx = np.nonzero(ransac_valid)[0] + 1
    if len(valid_step_idx) < (n - 1) and len(valid_step_idx) >= 1:
        all_steps = np.arange(1, n, dtype=np.float64)
        cam_dx[1:] = np.interp(all_steps, valid_step_idx.astype(np.float64), cam_dx[valid_step_idx])
        cam_dy[1:] = np.interp(all_steps, valid_step_idx.astype(np.float64), cam_dy[valid_step_idx])

    if n >= 6:
        for cam_arr, subj_arr in ((cam_dx, subj_vx), (cam_dy, subj_vy)):
            cam_src = cam_arr.copy()
            rel_src = subj_arr - cam_src
            for t_s in range(1, n):
                nb_idx = [k for k in range(max(1, t_s - 2), min(n, t_s + 3)) if k != t_s]
                if len(nb_idx) < 2:
                    continue
                corroborated = abs(float(subj_arr[t_s] - cam_src[t_s])) <= max(6.0, 0.35 * abs(float(cam_src[t_s])))
                if corroborated:
                    continue
                nb_cam = cam_src[nb_idx]
                nb_rel = rel_src[nb_idx]
                med_cam = float(np.median(nb_cam))
                mad_cam = float(np.median(np.abs(nb_cam - med_cam)))
                med_rel = float(np.median(nb_rel))
                mad_rel = float(np.median(np.abs(nb_rel - med_rel)))
                if (
                    abs(float(cam_src[t_s]) - med_cam) > max(12.0, 4.0 * mad_cam)
                    and abs(float(rel_src[t_s]) - med_rel) > max(10.0, 4.0 * mad_rel)
                ):
                    if 1 < t_s < n - 1:
                        cam_arr[t_s] = 0.5 * (cam_src[t_s - 1] + cam_src[t_s + 1])
                    else:
                        cam_arr[t_s] = med_cam
