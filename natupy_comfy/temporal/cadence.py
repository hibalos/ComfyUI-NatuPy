"""Foreground 2s/3s stepped animation detection and continuous active-drawing drive interpolation."""

from __future__ import annotations

import math

import cv2
import numpy as np


def measure_fg_cadence(
    shot_u8: np.ndarray,
    anchor_x: np.ndarray,
    anchor_y: np.ndarray,
    yaw_rad: np.ndarray,
    anchor_type: str,
    ppm: float,
    step_px: np.ndarray | None = None,
) -> tuple[str, np.ndarray]:
    """Detect foreground-specific limited animation (2s / 3s / irregular mixed holds) independent of background panning."""
    n, h, w = shot_u8.shape[:3]
    hold_mask = np.zeros(n, dtype=bool)
    if n < 12 or min(h, w) < 64 or ppm <= 0.05:
        return ("continuous", hold_mask)

    cw = max(24, min(w - 4, 2 * int(round(70.0 * ppm))))
    ch = max(24, min(h - 4, 2 * int(round(80.0 * ppm))))
    if cw < 16 or ch < 16:
        return ("continuous", hold_mask)

    fg_diff = np.zeros(n, dtype=np.float64)
    prev_xy: tuple[float, float] | None = None
    prev_crop: np.ndarray | None = None
    for t in range(n):
        yt = float(yaw_rad[t])
        if anchor_type == "chest_apex":
            cx = float(anchor_x[t]) - 100.0 * math.sin(yt) * ppm
        else:
            cx = float(anchor_x[t]) + 50.0 * math.sin(yt) * ppm
        cy = float(anchor_y[t]) - 25.0 * ppm
        cx_c = float(np.clip(cx, 0.5 * cw, w - 0.5 * cw))
        cy_c = float(np.clip(cy, 0.5 * ch, h - 0.5 * ch))
        patch_rgb = cv2.getRectSubPix(shot_u8[t], (cw, ch), (cx_c, cy_c))
        patch_g = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2GRAY)
        if prev_crop is not None and prev_xy is not None:
            d_aligned = float(cv2.absdiff(patch_g, prev_crop).mean())
            if math.hypot(cx_c - prev_xy[0], cy_c - prev_xy[1]) > 0.15:
                prev_same_rgb = cv2.getRectSubPix(shot_u8[t - 1], (cw, ch), (cx_c, cy_c))
                prev_same_g = cv2.cvtColor(prev_same_rgb, cv2.COLOR_RGB2GRAY)
                d_same = float(cv2.absdiff(patch_g, prev_same_g).mean())
                base_diff = min(d_aligned, d_same)
            else:
                d_same = d_aligned
                base_diff = d_aligned
            if step_px is not None and t < len(step_px):
                fg_diff[t] = max(base_diff, min(d_same, 2.5 * float(step_px[t])))
            else:
                fg_diff[t] = base_diff
        prev_crop = patch_g
        prev_xy = (cx_c, cy_c)

    p75_fg = float(np.percentile(fg_diff[1:], 75))
    if p75_fg < 6.0:
        return ("continuous", hold_mask)

    hold_thr = min(2.8, max(2.2, 0.25 * p75_fg))
    is_hold = fg_diff[1:] < hold_thr
    hold_frac = float(np.mean(is_hold))
    active_cnt = int(np.sum(~is_hold))
    if hold_frac < 0.30 or active_cnt < 3:
        return ("continuous", hold_mask)

    med_hold = float(np.median(fg_diff[1:][is_hold]))
    med_active = float(np.median(fg_diff[1:][~is_hold]))
    if med_hold > 2.2 or (med_active / max(med_hold, 0.3)) < 2.5:
        return ("continuous", hold_mask)

    hold_runs: list[int] = []
    cur_run = 0
    for hv in is_hold:
        if bool(hv):
            cur_run += 1
        elif cur_run > 0:
            hold_runs.append(cur_run)
            cur_run = 0
    if cur_run > 0:
        hold_runs.append(cur_run)

    if len(hold_runs) < 2:
        return ("continuous", hold_mask)
    max_run = max(hold_runs)
    med_run = float(np.median(hold_runs))
    short_run_frac = sum(1 for r in hold_runs if r <= 3) / float(len(hold_runs))
    if med_run > 2.5 or short_run_frac < 0.75 or max_run >= int(math.ceil(0.65 * (n - 1))):
        return ("continuous", hold_mask)

    hold_mask[1:] = is_hold
    return ("stepped_foreground", hold_mask)
