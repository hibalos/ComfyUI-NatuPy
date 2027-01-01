"""Foreground 2s/3s stepped animation detection and continuous active-drawing drive interpolation."""

from __future__ import annotations

import math

import cv2
import numpy as np

from ..perception.protocol import AlphaROI

_ERODE_3X3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_ERODE_5X5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def _sample_eroded_matte_patch(
    matte: AlphaROI | None,
    cx_c: float,
    cy_c: float,
    cw: int,
    ch: int,
    pw: int,
    ph: int,
) -> np.ndarray | None:
    """Sample person_matte onto the (ph, pw) foreground patch and erode to exclude panning background edges."""
    if matte is None or matte.mask_f32.size == 0 or not bool(np.all(np.isfinite(matte.mask_f32))):
        return None
    mh, mw = matte.mask_f32.shape[:2]
    rw = max(float(matte.x1 - matte.x0), 1.0)
    rh = max(float(matte.y1 - matte.y0), 1.0)
    x_start = cx_c - 0.5 * float(cw)
    y_start = cy_c - 0.5 * float(ch)
    xs_img = x_start + (np.arange(pw, dtype=np.float32) + np.float32(0.5)) * np.float32(cw / float(pw)) - np.float32(0.5)
    ys_img = y_start + (np.arange(ph, dtype=np.float32) + np.float32(0.5)) * np.float32(ch / float(ph)) - np.float32(0.5)
    mx = (xs_img - np.float32(matte.x0) + np.float32(0.5)) * np.float32(mw / rw) - np.float32(0.5)
    my = (ys_img - np.float32(matte.y0) + np.float32(0.5)) * np.float32(mh / rh) - np.float32(0.5)
    gx, gy = np.meshgrid(mx, my)
    alpha_p = cv2.remap(
        matte.mask_f32.astype(np.float32, copy=False),
        gx,
        gy,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    fg = (alpha_p >= np.float32(0.5)).astype(np.uint8)
    kern = _ERODE_5X5 if min(pw, ph) >= 40 else _ERODE_3X3
    fg_er = cv2.erode(fg, kern) > 0
    if int(fg_er.sum()) < max(32, int(0.10 * pw * ph)):
        return None
    return fg_er


def _refined_patch_absdiff(
    cur_g: np.ndarray,
    prev_g: np.ndarray,
    cur_mask: np.ndarray | None,
    prev_mask: np.ndarray | None,
    max_shift: int = 3,
) -> float:
    """Compute foreground patch mean absdiff with +/-max_shift px translation refinement."""
    ph, pw = cur_g.shape[:2]
    min_valid = max(32, int(0.08 * pw * ph))

    use_mask = cur_mask is not None and prev_mask is not None
    if use_mask:
        assert cur_mask is not None and prev_mask is not None
        m0 = cur_mask & prev_mask
        if int(m0.sum()) >= min_valid:
            d0 = float(cv2.absdiff(cur_g, prev_g)[m0].mean())
        else:
            use_mask = False
            d0 = float(cv2.absdiff(cur_g, prev_g).mean())
    else:
        d0 = float(cv2.absdiff(cur_g, prev_g).mean())

    # Fast exit: already well below hold threshold -> no translation search needed
    if d0 < 1.8 or max_shift <= 0 or min(ph, pw) < (2 * max_shift + 12):
        return d0

    rad = max_shift
    core_cur = cur_g[rad : ph - rad, rad : pw - rad]
    if not use_mask:
        res = cv2.matchTemplate(prev_g, core_cur, cv2.TM_SQDIFF)
        _, _, (bx, by), _ = cv2.minMaxLoc(res)
        prev_best = prev_g[by : by + core_cur.shape[0], bx : bx + core_cur.shape[1]]
        return min(d0, float(cv2.absdiff(core_cur, prev_best).mean()))

    assert cur_mask is not None and prev_mask is not None
    core_m = cur_mask[rad : ph - rad, rad : pw - rad]
    ch_c, cw_c = core_cur.shape[:2]
    best_d = d0

    # Coarse-to-fine +/-3px masked search (covers all shifts cleanly while staying fast)
    best_dx, best_dy = 0, 0
    for dy in (-2, 0, 2):
        py0 = rad + dy
        for dx in (-2, 0, 2):
            if dx == 0 and dy == 0:
                continue
            px0 = rad + dx
            mm = core_m & prev_mask[py0 : py0 + ch_c, px0 : px0 + cw_c]
            if int(mm.sum()) < min_valid:
                continue
            dv = float(cv2.absdiff(core_cur, prev_g[py0 : py0 + ch_c, px0 : px0 + cw_c])[mm].mean())
            if dv < best_d:
                best_d = dv
                best_dx, best_dy = dx, dy

    for dy in range(max(-rad, best_dy - 1), min(rad, best_dy + 1) + 1):
        py0 = rad + dy
        for dx in range(max(-rad, best_dx - 1), min(rad, best_dx + 1) + 1):
            if (dx, dy) == (0, 0) or (dx, dy) == (best_dx, best_dy):
                continue
            px0 = rad + dx
            mm = core_m & prev_mask[py0 : py0 + ch_c, px0 : px0 + cw_c]
            if int(mm.sum()) < min_valid:
                continue
            dv = float(cv2.absdiff(core_cur, prev_g[py0 : py0 + ch_c, px0 : px0 + cw_c])[mm].mean())
            if dv < best_d:
                best_d = dv
    return best_d


def measure_fg_cadence(
    shot_u8: np.ndarray,
    anchor_x: np.ndarray,
    anchor_y: np.ndarray,
    yaw_rad: np.ndarray,
    anchor_type: str,
    ppm: float,
    step_px: np.ndarray | None = None,
    person_mattes: list[AlphaROI | None] | None = None,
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

    # Cap patch resolution <= 128x128 for fast 1080p/4K execution
    max_patch = max(cw, ch)
    if max_patch > 128:
        ds = 128.0 / float(max_patch)
        pw = max(16, int(round(cw * ds)))
        ph = max(16, int(round(ch * ds)))
    else:
        pw, ph = cw, ch

    fg_diff = np.zeros(n, dtype=np.float64)
    prev_xy: tuple[float, float] | None = None
    prev_crop: np.ndarray | None = None
    prev_mask: np.ndarray | None = None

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
        if pw != cw or ph != ch:
            patch_rgb = cv2.resize(patch_rgb, (pw, ph), interpolation=cv2.INTER_AREA)
        patch_g = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2GRAY)

        matte_t = person_mattes[t] if (person_mattes is not None and t < len(person_mattes)) else None
        cur_mask = _sample_eroded_matte_patch(matte_t, cx_c, cy_c, cw, ch, pw, ph)

        if prev_crop is not None and prev_xy is not None:
            d_aligned = _refined_patch_absdiff(patch_g, prev_crop, cur_mask, prev_mask, max_shift=3)
            if math.hypot(cx_c - prev_xy[0], cy_c - prev_xy[1]) > 0.15:
                prev_same_rgb = cv2.getRectSubPix(shot_u8[t - 1], (cw, ch), (cx_c, cy_c))
                if pw != cw or ph != ch:
                    prev_same_rgb = cv2.resize(prev_same_rgb, (pw, ph), interpolation=cv2.INTER_AREA)
                prev_same_g = cv2.cvtColor(prev_same_rgb, cv2.COLOR_RGB2GRAY)
                if cur_mask is not None:
                    d_same = float(cv2.absdiff(patch_g, prev_same_g)[cur_mask].mean())
                else:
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
        prev_mask = cur_mask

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
    active_runs: list[int] = []
    cur_h = 0
    cur_a = 0
    for hv in is_hold:
        if bool(hv):
            cur_h += 1
            if cur_a > 0:
                active_runs.append(cur_a)
                cur_a = 0
        else:
            cur_a += 1
            if cur_h > 0:
                hold_runs.append(cur_h)
                cur_h = 0
    if cur_h > 0:
        hold_runs.append(cur_h)
    if cur_a > 0:
        active_runs.append(cur_a)

    if len(hold_runs) < 2 or len(active_runs) < 2:
        return ("continuous", hold_mask)
    max_run = max(hold_runs)
    med_run = float(np.median(hold_runs))
    short_run_frac = sum(1 for r in hold_runs if r <= 3) / float(len(hold_runs))
    if med_run > 2.5 or short_run_frac < 0.75 or max_run >= int(math.ceil(0.65 * (n - 1))):
        return ("continuous", hold_mask)

    # Isolated active-impulse check: genuine 2s/3s stepped animation updates on isolated 1-frame impulses,
    # whereas live-action motion with occasional pauses produces multi-frame continuous active runs.
    isolated_active_frac = sum(1 for r in active_runs if r == 1) / float(len(active_runs))
    if isolated_active_frac < 0.55 or float(np.median(active_runs)) > 1.5:
        return ("continuous", hold_mask)

    hold_mask[1:] = is_hold
    return ("stepped_foreground", hold_mask)
