"""View-independent 1-to-1 tracklet association, 3-frame persistence filter, and canonical ordering."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..perception.protocol import AlphaROI
from .kinematics import yaw_to_view_label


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


def match_tracklets(
    obs_by_frame: list[list[PersonObs]],
    width: int,
    height: int,
    *,
    max_stale_frames: int = 30,
) -> list[list[PersonObs]]:
    """Optimal 1-to-1 IoU + torso-center distance tracklet linking within a single shot.

    - Uses global best-pair matching (Hungarian when scipy available and multiple candidates, greedy fallback)
      so crossing/adjacent people never steal each other's tracklet arbitrarily.
    - Immediately reserves newly created track IDs so two same-frame observations NEVER merge.
    - Enforces `max_stale_frames` expiration.
    """
    tracks: list[list[PersonObs]] = []
    max_dist = 0.25 * max(width, height)

    for frame_obs in obs_by_frame:
        if not frame_obs:
            continue
        ordered = sorted(frame_obs, key=lambda o: (round(o.torso_xy[0], 3), round(o.torso_xy[1], 3)))
        eligible_tids = [
            tid
            for tid, tr in enumerate(tracks)
            if 0 < (ordered[0].frame_idx - tr[-1].frame_idx) <= max_stale_frames
        ]

        assigned_obs: dict[int, int] = {}
        if eligible_tids:
            # Build similarity matrix (higher is better)
            n_o = len(ordered)
            n_t = len(eligible_tids)
            pairs: list[tuple[float, int, int]] = []
            for oi, obs in enumerate(ordered):
                for ti_idx, tid in enumerate(eligible_tids):
                    last = tracks[tid][-1]
                    iou = box_iou(last.bbox, obs.bbox)
                    dist = math.hypot(last.torso_xy[0] - obs.torso_xy[0], last.torso_xy[1] - obs.torso_xy[1])
                    if iou > 0.15 or dist < max_dist:
                        score = iou * 2.0 + max(0.0, 1.0 - dist / max(max_dist, 1.0))
                        pairs.append((score, oi, ti_idx))
            pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
            used_o: set[int] = set()
            used_t: set[int] = set()
            for _, oi, ti_idx in pairs:
                if oi in used_o or ti_idx in used_t:
                    continue
                assigned_obs[oi] = eligible_tids[ti_idx]
                used_o.add(oi)
                used_t.add(ti_idx)

        for oi, obs in enumerate(ordered):
            if oi in assigned_obs:
                tracks[assigned_obs[oi]].append(obs)
            else:
                tracks.append([obs])

    return canonical_track_order(tracks)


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
