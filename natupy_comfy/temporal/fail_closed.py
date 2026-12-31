"""Low-Confidence Frame Zero-Decay (fail-closed) state machine implementing all 6 Step-1 triggers."""

from __future__ import annotations

import math

import cv2
import numpy as np

from ..perception.protocol import AlphaROI
from .kinematics import smoothstep
from .tracklet import PersonObs, box_iou

TAU_DOWN_FRAMES: float = 4.0
TAU_UP_FRAMES: float = 6.0
RECOVERY_CLEAN_STREAK: int = 2
ZERO_CLAMP_EPS: float = 0.02


def evaluate_matte_health(
    matte: AlphaROI | None,
    kpts_xy: np.ndarray | None = None,
    kpts_conf: np.ndarray | None = None,
    *,
    min_area_frac: float = 0.004,
    max_area_frac: float = 0.96,
    min_torso_core_cov: float = 0.55,
) -> tuple[bool, str, dict[str, float]]:
    """Check segmentation matte health (Trigger #3); NEVER silently falls back to unmasked warp."""
    if matte is None or matte.mask_f32.size == 0:
        return (False, "matte_missing", {"area_frac": 0.0, "core_cov": 0.0})
    m = matte.mask_f32
    if not np.isfinite(m).all():
        return (False, "matte_non_finite", {"area_frac": 0.0, "core_cov": 0.0})
    area_frac = float(np.mean(m >= 0.5))
    if area_frac < min_area_frac:
        return (False, "matte_empty", {"area_frac": area_frac, "core_cov": 0.0})
    if area_frac > max_area_frac:
        return (False, "matte_flood", {"area_frac": area_frac, "core_cov": 1.0})

    core_cov = 1.0
    if kpts_xy is not None and kpts_conf is not None and kpts_xy.shape == (17, 2) and kpts_conf.shape == (17,):
        pts_idx = (5, 6, 12, 11)
        if all(float(kpts_conf[i]) >= 0.25 for i in pts_idx):
            mh, mw = m.shape[:2]
            rw = max(float(matte.x1 - matte.x0), 1.0)
            rh = max(float(matte.y1 - matte.y0), 1.0)
            poly = kpts_xy[list(pts_idx)].astype(np.float32).copy()
            ctr = poly.mean(axis=0)
            poly = ctr + 0.72 * (poly - ctr)
            poly_m = np.empty_like(poly)
            poly_m[:, 0] = (poly[:, 0] - float(matte.x0)) * (mw / rw)
            poly_m[:, 1] = (poly[:, 1] - float(matte.y0)) * (mh / rh)
            pm = np.zeros((mh, mw), dtype=np.uint8)
            cv2.fillPoly(pm, [np.rint(poly_m).astype(np.int32)], 1)
            if int(pm.sum()) >= 12:
                core_cov = float(np.mean(m[pm > 0] >= 0.5))
                if core_cov < min_torso_core_cov:
                    return (False, "matte_torso_collapse", {"area_frac": area_frac, "core_cov": core_cov})

    return (True, "ok", {"area_frac": area_frac, "core_cov": core_cov})


def _chest_roi_box(obs: PersonObs) -> tuple[float, float, float, float]:
    ax, ay = obs.torso_xy
    ppm = max(obs.px_per_mm, 0.15)
    rx = 165.0 * ppm
    ry = 115.0 * ppm
    cx = ax + 90.0 * math.sin(obs.yaw_rad) * ppm
    return (cx - rx, ay - ry, cx + rx, ay + ry)


def detect_ambiguous_crossing(
    selected_obs: list[PersonObs | None],
    other_tracks: list[list[PersonObs]],
    ppm_series: np.ndarray,
) -> np.ndarray:
    """Trigger #4: flag crossing/overlap frames across chest ROI IoU, close proximity, and jump-past intervals.

    Checks (all view-independent in native coordinates):
    - Chest ROI IoU >= 0.20 against any other person's bbox.
    - Close 2D proximity `dist < max(45 * ppm, 0.75 * mean_bbox_w)` for similar-scale people (0.80..1.25).
    - Segment crossing interval between `t-1` (or `t-2`) and `t` where two similar-scale tracks pass closer than
      `max(45 * ppm, 0.75 * mean_bbox_w)` or swap horizontal order while vertically overlapping.
    """
    n = len(selected_obs)
    flags = np.zeros(n, dtype=bool)
    if not other_tracks:
        return flags

    other_by_frame: list[list[tuple[int, PersonObs]]] = [[] for _ in range(n)]
    other_lookup: dict[tuple[int, int], PersonObs] = {}
    for tr_idx, tr in enumerate(other_tracks):
        for o in tr:
            if 0 <= o.frame_idx < n:
                other_by_frame[o.frame_idx].append((tr_idx, o))
                other_lookup[(tr_idx, o.frame_idx)] = o

    for t in range(n):
        obs = selected_obs[t]
        others = other_by_frame[t]
        if obs is None or not others:
            continue
        chest_a = _chest_roi_box(obs)
        ppm_a = max(float(ppm_series[t]), 0.15)
        bw_a = max(1.0, float(obs.bbox[2] - obs.bbox[0]))
        bh_a = max(1.0, float(obs.bbox[3] - obs.bbox[1]))

        for tr_idx, o_b in others:
            iou_chest = box_iou(chest_a, o_b.bbox)
            if iou_chest >= 0.20:
                flags[t] = True
                continue
            ppm_b = max(float(o_b.px_per_mm), 0.15)
            scale_ratio = ppm_a / ppm_b
            similar_scale = 0.80 <= scale_ratio <= 1.25
            if not similar_scale:
                continue

            bw_b = max(1.0, float(o_b.bbox[2] - o_b.bbox[0]))
            bh_b = max(1.0, float(o_b.bbox[3] - o_b.bbox[1]))
            mean_bw = 0.5 * (bw_a + bw_b)
            mean_bh = 0.5 * (bh_a + bh_b)
            prox_thr = max(45.0 * ppm_a, 0.75 * mean_bw)

            dist = math.hypot(obs.torso_xy[0] - o_b.torso_xy[0], obs.torso_xy[1] - o_b.torso_xy[1])
            if dist < prox_thr:
                flags[t] = True
                continue

            # Check predicted-crossing interval against the most recent shared step (1..2 frames back)
            for back in (1, 2):
                tp = t - back
                if tp < 0:
                    break
                obs_p = selected_obs[tp]
                ob_p = other_lookup.get((tr_idx, tp))
                if obs_p is None or ob_p is None:
                    continue
                p0x = float(obs_p.torso_xy[0] - ob_p.torso_xy[0])
                p0y = float(obs_p.torso_xy[1] - ob_p.torso_xy[1])
                p1x = float(obs.torso_xy[0] - o_b.torso_xy[0])
                p1y = float(obs.torso_xy[1] - o_b.torso_xy[1])
                dvx = p1x - p0x
                dvy = p1y - p0y
                denom = dvx * dvx + dvy * dvy
                u = 0.0 if denom < 1e-6 else max(0.0, min(1.0, -(p0x * dvx + p0y * dvy) / denom))
                closest = math.hypot(p0x + u * dvx, p0y + u * dvy)
                dy_mid = abs(0.5 * (p0y + p1y))
                if closest < prox_thr or (p0x * p1x <= 0.0 and dy_mid < 0.75 * mean_bh):
                    flags[tp : t + 1] = True
                break
    return flags


def compute_fail_closed_w_track(
    *,
    selected_obs: list[PersonObs | None],
    anchor_x: np.ndarray,
    anchor_y: np.ndarray,
    ppm_series: np.ndarray,
    yaw_rad: np.ndarray,
    width: int,
    height: int,
    det_method: str,
    matte_required: bool = False,
    person_mattes: list[AlphaROI | None] | None = None,
    crossing_flags: np.ndarray | None = None,
    manual_lost_flags: np.ndarray | None = None,
    is_single_frame_pose: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Compute asymmetric fail-closed w_track[t] (tau_down=4f, tau_up=6f after clean_streak>=2, clamp <0.02->0.0).

    Returns (w_track[n], matte_collapse_flags[n], crossing_flags_out[n], trigger_reasons[n]).
    """
    n = len(selected_obs)
    w_track_raw = np.ones(n, dtype=np.float32)
    matte_collapse = np.zeros(n, dtype=bool)
    cross_out = crossing_flags.copy() if (crossing_flags is not None and len(crossing_flags) == n) else np.zeros(n, dtype=bool)
    reasons: list[str] = ["ok"] * n

    valid_ppms = [float(p) for p in ppm_series if math.isfinite(float(p)) and float(p) > 0.0]
    med_ppm = float(np.median(valid_ppms)) if valid_ppms else max(height / 620.0, 0.20)
    is_pose_method = det_method not in ("manual",)
    missing_run = 0

    for t in range(n):
        obs = selected_obs[t]
        ppm_t = max(float(ppm_series[t]), 0.15)
        yaw_deg = abs(math.degrees(math.atan2(math.sin(float(yaw_rad[t])), math.cos(float(yaw_rad[t])))))

        # Manual mode uses reference-anchored loss latch + matte collapse + crossing
        if not is_pose_method:
            if manual_lost_flags is not None and t < len(manual_lost_flags) and bool(manual_lost_flags[t]):
                w_track_raw[t] = 0.0
                reasons[t] = "manual_tracking_lost"
                continue
            if matte_required:
                matte_t = person_mattes[t] if (person_mattes is not None and t < len(person_mattes)) else None
                ok_m, m_reason, _ = evaluate_matte_health(matte_t)
                if not ok_m:
                    matte_collapse[t] = True
                    w_track_raw[t] = 0.0
                    reasons[t] = m_reason
                    continue
            if bool(cross_out[t]):
                w_track_raw[t] = 0.0
                reasons[t] = "ambiguous_crossing"
                continue
            continue

        # ---- Trigger #1: Keypoint confidence collapse ----
        if obs is None:
            missing_run += 1
            if is_single_frame_pose:
                # Single-frame static pose provided at t=0: DIS bridges rest cleanly
                w_track_raw[t] = 1.0
            elif missing_run == 1:
                # Single 1-frame detector blip bridged by DIS @ 0.5x decay
                w_track_raw[t] = 0.5
                reasons[t] = "single_frame_blip_bridged"
            else:
                w_track_raw[t] = 0.0
                reasons[t] = "missing_consecutive"
        else:
            missing_run = 0
            if obs.kpts_conf is not None and obs.kpts_conf.shape == (17,):
                l_sh_c = float(obs.kpts_conf[5])
                r_sh_c = float(obs.kpts_conf[6])
                if max(l_sh_c, r_sh_c) < 0.30:
                    w_track_raw[t] = 0.0
                    reasons[t] = "shoulder_conf_collapse"
                elif yaw_deg < 50.0 and min(l_sh_c, r_sh_c) < 0.25:
                    w_track_raw[t] = 0.0
                    reasons[t] = "frontal_shoulder_missing"
                else:
                    vis_sh = [c for c in (l_sh_c, r_sh_c) if c >= 0.25]
                    mean_sh = float(np.mean(vis_sh)) if vis_sh else 0.0
                    c_frame = 0.6 * mean_sh + 0.4 * float(obs.confidence)
                    w_track_raw[t] = float(smoothstep(c_frame, 0.30, 0.55))

            # ---- Trigger #2: Anatomical geometry sanity violation ----
            if w_track_raw[t] > 0.0 and obs.kpts_xy is not None and obs.kpts_conf is not None:
                xy = obs.kpts_xy
                cf = obs.kpts_conf
                # Inverted torso (when hips confident & unclipped)
                if cf[5] >= 0.25 or cf[6] >= 0.25:
                    sh_ys = [float(xy[k, 1]) for k in (5, 6) if cf[k] >= 0.25]
                    sh_y = float(np.mean(sh_ys))
                    hip_ys = [
                        float(xy[k, 1])
                        for k in (11, 12)
                        if cf[k] >= 0.45 and float(xy[k, 1]) <= 0.92 * float(height)
                    ]
                    if hip_ys and float(np.mean(hip_ys)) <= sh_y + 15.0 * ppm_t:
                        w_track_raw[t] = 0.0
                        reasons[t] = "inverted_torso"
                # Implausible shoulder span
                if w_track_raw[t] > 0.0 and cf[5] >= 0.25 and cf[6] >= 0.25:
                    if abs(float(xy[5, 0]) - float(xy[6, 0])) > 550.0 * ppm_t:
                        w_track_raw[t] = 0.0
                        reasons[t] = "implausible_shoulder_span"

        # Teleport & scale jump checks (apply inside non-cut shot)
        if w_track_raw[t] > 0.0 and t > 0:
            step_d = math.hypot(float(anchor_x[t]) - float(anchor_x[t - 1]), float(anchor_y[t]) - float(anchor_y[t - 1]))
            tele_thr = max(90.0 * ppm_t, 0.14 * float(max(width, height)))
            if step_d > tele_thr:
                w_track_raw[t] = 0.0
                reasons[t] = "anchor_teleport"
        if w_track_raw[t] > 0.0 and med_ppm > 0.0:
            ratio = ppm_t / med_ppm
            if ratio < 0.55 or ratio > 1.85:
                w_track_raw[t] = 0.0
                reasons[t] = "scale_jump"

        # ---- Trigger #3: Segmentation matte collapse (no silent fallback to unmasked warp!) ----
        if matte_required:
            matte_t = person_mattes[t] if (person_mattes is not None and t < len(person_mattes)) else None
            ok_m, m_reason, _ = evaluate_matte_health(
                matte_t,
                obs.kpts_xy if obs is not None else None,
                obs.kpts_conf if obs is not None else None,
            )
            if not ok_m:
                matte_collapse[t] = True
                w_track_raw[t] = 0.0
                reasons[t] = m_reason

        # ---- Trigger #4: Ambiguous multi-person crossing ----
        if bool(cross_out[t]):
            w_track_raw[t] = 0.0
            reasons[t] = "ambiguous_crossing"

    # ---- Asymmetric fail-closed temporal ramp (tau_down=4f, tau_up=6f after clean_streak>=2, unconditional clamp <0.02 -> 0.0) ----
    w_track = np.zeros(n, dtype=np.float32)
    clean_streak = 0
    if n > 0:
        w_cur = float(w_track_raw[0])
        if w_cur < ZERO_CLAMP_EPS:
            w_cur = 0.0
        clean_streak = 1 if float(w_track_raw[0]) >= 0.5 else 0
        w_track[0] = np.float32(w_cur)
        for t in range(1, n):
            raw_t = float(w_track_raw[t])
            if raw_t >= 0.5:
                clean_streak += 1
            else:
                clean_streak = 0
            if raw_t < w_cur:
                w_cur = max(raw_t, w_cur - (1.0 / TAU_DOWN_FRAMES))
            elif raw_t > w_cur and clean_streak >= RECOVERY_CLEAN_STREAK:
                w_cur = min(raw_t, w_cur + (1.0 / TAU_UP_FRAMES))
            if w_cur < ZERO_CLAMP_EPS:
                w_cur = 0.0
            w_track[t] = np.float32(w_cur)

    # Hard-clamp immediate matte collapse & ambiguous crossing strictly to 0.0 (never warp ambiguous/unmasked frames!)
    w_track[matte_collapse] = 0.0
    w_track[cross_out] = 0.0
    w_track[w_track < ZERO_CLAMP_EPS] = 0.0
    return (w_track, matte_collapse, cross_out, reasons)
