"""View-independent 1-to-1 tracklet association, 3-frame persistence filter, and canonical ordering."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..perception.protocol import AlphaROI
from .kinematics import yaw_to_view_label

_EXTERNAL_POSE_SOURCES = frozenset({"openpose_keypoints", "openpose_partial", "external_pose"})
_HEAD_SH_HIP_COCO17 = (0, 1, 2, 3, 4, 5, 6, 11, 12)
_UNMATCHED_COST = 3.6
_INVALID_PAIR_COST = 1e6


@dataclass
class PersonObs:
    """Single-frame person observation normalized to image pixel coordinates (Layer 2 internal contract)."""

    frame_idx: int
    bbox: tuple[float, float, float, float]
    torso_xy: tuple[float, float]
    anchor_type: str  # "thorax_midline" | "chest_apex"
    px_per_mm: float
    yaw_rad: float
    confidence: float
    keypoints: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    kpts_xy: np.ndarray | None = None
    kpts_conf: np.ndarray | None = None
    method: str = ""
    has_torso_anchor: bool = True
    person_matte: AlphaROI | None = None
    c_yaw: float = 0.0
    face_conf: float = 0.0
    w_yaw: float = 1.0
    w_pose: float = 1.0
    native_view: str = ""
    native_px_per_mm: float = 0.0


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aa = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(aa + ab - inter, 1e-6)


def _predict_track_state(
    tr: list[PersonObs],
    target_frame: int,
) -> tuple[float, float, tuple[float, float, float, float], float, float]:
    """Constant-velocity torso/bbox prediction + recent scale estimate for one tracklet.

    Falls back to (vx=0, vy=0) when the track has only 1 observation.
    Returns (pred_cx, pred_cy, pred_bbox, med_ppm, med_bw).
    """
    last = tr[-1]
    dt = float(target_frame - last.frame_idx)
    vx = 0.0
    vy = 0.0
    if len(tr) >= 2:
        vxs: list[float] = []
        vys: list[float] = []
        start_i = max(1, len(tr) - 4)
        for i in range(start_i, len(tr)):
            gap = tr[i].frame_idx - tr[i - 1].frame_idx
            if gap > 0:
                vxs.append((tr[i].torso_xy[0] - tr[i - 1].torso_xy[0]) / float(gap))
                vys.append((tr[i].torso_xy[1] - tr[i - 1].torso_xy[1]) / float(gap))
        if vxs:
            vx = float(np.median(vxs))
            vy = float(np.median(vys))

    eff_dt = min(dt, 5.0)
    dx = vx * eff_dt
    dy = vy * eff_dt
    pred_cx = last.torso_xy[0] + dx
    pred_cy = last.torso_xy[1] + dy
    pred_bbox = (last.bbox[0] + dx, last.bbox[1] + dy, last.bbox[2] + dx, last.bbox[3] + dy)
    recent = tr[-3:]
    med_ppm = float(np.median([o.native_px_per_mm if o.native_px_per_mm > 0 else o.px_per_mm for o in recent]))
    med_bw = float(np.median([max(1.0, o.bbox[2] - o.bbox[0]) for o in recent]))
    return (pred_cx, pred_cy, pred_bbox, max(med_ppm, 1e-4), max(med_bw, 1.0))


def match_tracklets(
    obs_by_frame: list[list[PersonObs]],
    width: int,
    height: int,
    *,
    max_stale_frames: int = 30,
) -> list[list[PersonObs]]:
    """Optimal 1-to-1 Hungarian tracklet linking with constant-velocity prediction, scale gate, staleness & yaw cost.

    - Uses `scipy.optimize.linear_sum_assignment` on an `(n_tracks, n_obs + n_tracks)` cost matrix
      with constant-velocity motion prediction (`pred_c = last_c + v * dt`, `v=0` on first step),
      predicted-box IoU, scale-ratio gate, staleness penalty, and circular yaw consistency.
    - Partitions active vs retired tracks to avoid scanning expired tracklets on every frame.
    - Immediately reserves newly created track IDs so two same-frame observations NEVER merge.
    - Enforces `max_stale_frames` expiration.
    """
    active_tracks: list[list[PersonObs]] = []
    retired_tracks: list[list[PersonObs]] = []
    max_dist = max(0.25 * max(width, height), 1.0)
    max_seen_frame = -1

    for frame_obs in obs_by_frame:
        if not frame_obs:
            continue
        ordered = sorted(frame_obs, key=lambda o: (round(o.torso_xy[0], 3), round(o.torso_xy[1], 3)))
        cur_frame = ordered[0].frame_idx

        # Partition expired tracks into retired_tracks when frame indices advance monotonically
        if cur_frame >= max_seen_frame and active_tracks:
            still_active: list[list[PersonObs]] = []
            for tr in active_tracks:
                if (cur_frame - tr[-1].frame_idx) > max_stale_frames:
                    retired_tracks.append(tr)
                else:
                    still_active.append(tr)
            active_tracks = still_active
        if cur_frame > max_seen_frame:
            max_seen_frame = cur_frame

        eligible_tids = [
            tid
            for tid, tr in enumerate(active_tracks)
            if 0 < (cur_frame - tr[-1].frame_idx) <= max_stale_frames
        ]

        assigned_obs: dict[int, int] = {}
        if eligible_tids:
            n_t = len(eligible_tids)
            n_o = len(ordered)
            cost = np.full((n_t, n_o + n_t), _INVALID_PAIR_COST, dtype=np.float64)
            for ti_idx in range(n_t):
                cost[ti_idx, n_o + ti_idx] = _UNMATCHED_COST

            preds = [_predict_track_state(active_tracks[tid], cur_frame) for tid in eligible_tids]
            for ti_idx, tid in enumerate(eligible_tids):
                last = active_tracks[tid][-1]
                dt = cur_frame - last.frame_idx
                stale_pen = min(1.2, 0.05 * float(max(0, dt - 1)))
                pred_cx, pred_cy, pred_bbox, med_ppm, med_bw = preds[ti_idx]
                for oi, obs in enumerate(ordered):
                    pred_iou = box_iou(pred_bbox, obs.bbox)
                    last_iou = box_iou(last.bbox, obs.bbox)
                    pred_dist = math.hypot(pred_cx - obs.torso_xy[0], pred_cy - obs.torso_xy[1])
                    last_dist = math.hypot(last.torso_xy[0] - obs.torso_xy[0], last.torso_xy[1] - obs.torso_xy[1])
                    if pred_iou > 0.15 or last_iou > 0.15 or pred_dist < max_dist or last_dist < max_dist:
                        o_ppm = max(obs.native_px_per_mm if obs.native_px_per_mm > 0 else obs.px_per_mm, 1e-4)
                        o_bw = max(1.0, obs.bbox[2] - obs.bbox[0])
                        ppm_ratio = max(o_ppm, med_ppm) / min(o_ppm, med_ppm)
                        bw_ratio = max(o_bw, med_bw) / min(o_bw, med_bw)
                        # Hard scale-ratio gate prevents swapping foreground/background crossing subjects
                        if ppm_ratio > 1.85 or bw_ratio > 2.40:
                            continue
                        scale_pen = min(2.0, (0.5 * (ppm_ratio + bw_ratio) - 1.0) * 1.5)
                        dist_cost = (pred_dist / max_dist) * 2.5
                        iou_cost = (1.0 - pred_iou) * 2.0
                        dyaw = abs(math.atan2(math.sin(obs.yaw_rad - last.yaw_rad), math.cos(obs.yaw_rad - last.yaw_rad)))
                        yaw_pen = 0.45 * (dyaw / math.pi)
                        cost[ti_idx, oi] = dist_cost + iou_cost + scale_pen + stale_pen + yaw_pen

            row_ind, col_ind = linear_sum_assignment(cost)
            for ti_idx, oi in zip(row_ind.tolist(), col_ind.tolist()):
                if oi < n_o and cost[ti_idx, oi] < _UNMATCHED_COST:
                    assigned_obs[oi] = eligible_tids[ti_idx]

        for oi, obs in enumerate(ordered):
            if oi in assigned_obs:
                active_tracks[assigned_obs[oi]].append(obs)
            else:
                active_tracks.append([obs])

    return canonical_track_order(retired_tracks + active_tracks)


def _is_credible_onnx_secondary_obs(obs: PersonObs, same_frame_obs: list[PersonObs]) -> bool:
    """True when an ONNX secondary detection has credible upper-body evidence (not an arm hallucination)."""
    if obs.confidence < 0.55:
        return False
    if obs.kpts_conf is None or obs.kpts_conf.shape != (17,):
        return False
    n_upper = sum(1 for k in _HEAD_SH_HIP_COCO17 if float(obs.kpts_conf[k]) >= 0.45)
    if n_upper < 2:
        return False
    # Reject tiny duplicate/arm boxes almost wholly contained inside a higher-confidence person's box
    # unless they carry >= 3 confident head/shoulder/hip keypoints.
    if n_upper < 3 and len(same_frame_obs) >= 2:
        ax0, ay0, ax1, ay1 = obs.bbox
        area_a = max(1.0, (ax1 - ax0) * (ay1 - ay0))
        for other in same_frame_obs:
            if other is obs:
                continue
            ox0, oy0, ox1, oy1 = other.bbox
            ix0, iy0 = max(ax0, ox0), max(ay0, oy0)
            ix1, iy1 = min(ax1, ox1), min(ay1, oy1)
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            area_o = max(1.0, (ox1 - ox0) * (oy1 - oy0))
            if area_o > area_a and (inter / area_a) >= 0.85 and other.confidence > obs.confidence:
                return False
    return True


def filter_safety_tracklets(
    raw_tracks: list[list[PersonObs]],
    obs_by_frame: list[list[PersonObs]],
    persistent_tracks: list[list[PersonObs]],
    *,
    is_single_frame_pose: bool = False,
    is_manual: bool = False,
) -> list[list[PersonObs]]:
    """Conservative multi-person safety evidence separated from 3-frame target persistence.

    - Preserves all `persistent_tracks`.
    - For external pose (`openpose_keypoints` / `openpose_partial` / `external_pose`): ANY frame with >= 2
      simultaneous valid people (even `[5, 6]` or intermittent `[0, 5, 10, 15, 20]`) adds those tracks.
    - For ONNX CPU (`onnx_yolox_rtmpose` / `onnx_cpu`): ANY secondary tracklet appearing on >= 2 distinct
      frames (consecutive OR intermittent) with `det_score >= 0.55` and >= 2 confident head/shoulder/hip
      keypoints (`conf >= 0.45`) adds that track so `skip_if_multiple` fails closed while rejecting
      low-anatomy arm hallucinations (e.g. `S3_Hand_Occlude`).
    """
    if not raw_tracks:
        return []
    if is_manual or is_single_frame_pose:
        return list(persistent_tracks)

    pers_ids = {id(tr) for tr in persistent_tracks}
    obs_frame_map: dict[int, list[PersonObs]] = {}
    has_external = False
    for fo in obs_by_frame:
        if not fo:
            continue
        fidx = fo[0].frame_idx
        obs_frame_map[fidx] = fo
        if any(o.method in _EXTERNAL_POSE_SOURCES for o in fo):
            has_external = True

    safety: list[list[PersonObs]] = []
    for tr in raw_tracks:
        if not tr:
            continue
        if id(tr) in pers_ids:
            safety.append(tr)
            continue
        if has_external:
            if any(len(obs_frame_map.get(o.frame_idx, ())) >= 2 for o in tr):
                safety.append(tr)
        else:
            credible_frames = {
                o.frame_idx
                for o in tr
                if _is_credible_onnx_secondary_obs(o, obs_frame_map.get(o.frame_idx, ()))
            }
            if len(credible_frames) >= 2:
                safety.append(tr)
    return canonical_track_order(safety)


def _max_cluster_size(track: list[PersonObs], max_gap: int = 4) -> int:
    """Largest count of observations separated by at most `max_gap` frames."""
    if not track:
        return 0
    fids = sorted(o.frame_idx for o in track)
    best = 1
    cur = 1
    for i in range(1, len(fids)):
        if (fids[i] - fids[i - 1]) <= max_gap:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return best


def filter_persistent_tracklets(
    tracks: list[list[PersonObs]],
    shot_len: int,
    *,
    min_frames: int = 3,
    max_gap: int = 4,
    is_single_frame_pose: bool = False,
) -> list[list[PersonObs]]:
    """Apply 3-frame temporal persistence filter (clustered within `max_gap` frames) to drop isolated blips."""
    if not tracks:
        return []
    if is_single_frame_pose or shot_len < min_frames:
        return canonical_track_order(tracks)
    pers = [tr for tr in tracks if len(tr) >= min_frames and _max_cluster_size(tr, max_gap=max_gap) >= min_frames]
    return canonical_track_order(pers)


def canonical_track_order(tracks: list[list[PersonObs]]) -> list[list[PersonObs]]:
    """Selection-independent canonical left-to-right ordering using native unprojected coordinates."""
    return sorted(
        tracks,
        key=lambda tr: (
            round(float(np.median([o.torso_xy[0] for o in tr])), 3),
            round(float(np.median([o.torso_xy[1] for o in tr])), 3),
            round(float(np.median([o.native_px_per_mm if o.native_px_per_mm > 0 else o.px_per_mm for o in tr])), 4),
            min(o.frame_idx for o in tr),
        ),
    )


def summarize_detected_people(track_lists: list[list[PersonObs]]) -> list[dict[str, Any]]:
    """Produce stable left-to-right #0, #1, ... summary records for debug labels & track_json."""
    out: list[dict[str, Any]] = []
    for tid, tr in enumerate(track_lists):
        if not tr:
            continue
        obs0 = next((o for o in tr if o.has_torso_anchor), tr[0])
        out.append(
            {
                "track_id": tid,
                "bbox": [round(float(v), 1) for v in obs0.bbox],
                "anchor_xy": [round(float(obs0.torso_xy[0]), 1), round(float(obs0.torso_xy[1]), 1)],
                "view_angle": yaw_to_view_label(obs0.yaw_rad),
                "px_per_mm": round(float(obs0.px_per_mm), 3),
                "has_torso_anchor": bool(obs0.has_torso_anchor),
            }
        )
    return out
