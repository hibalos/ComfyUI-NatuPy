"""R2 audit regression tests for Lane B (temporal/pipeline, temporal/occlusion, warp/pipeline, warp/still)."""

from __future__ import annotations

import math
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from natupy_comfy.advisor import AdvisorResult, ShotAdvice
from natupy_comfy.perception.protocol import AlphaROI, FramePerception, PersonPerception
from natupy_comfy.physics import simulate_from_activity
from natupy_comfy.temporal import occlusion
from natupy_comfy.temporal.pipeline import analyze_video_track
from natupy_comfy.warp.pipeline import warp_video_self_refine
from natupy_comfy.warp.still import warp_still_image_canvas


def _coco17_front_person(
    cx: float = 192.0,
    cy: float = 190.0,
    scale: float = 0.85,
) -> tuple[np.ndarray, np.ndarray]:
    xy = np.zeros((17, 2), dtype=np.float32)
    cf = np.full(17, 0.92, dtype=np.float32)
    sh_y = cy - 50.0 * scale
    hy = cy + 110.0 * scale
    xy[0] = [cx, cy - 110.0 * scale]
    xy[1] = [cx + 12.0 * scale, cy - 120.0 * scale]
    xy[2] = [cx - 12.0 * scale, cy - 120.0 * scale]
    xy[3] = [cx + 24.0 * scale, cy - 115.0 * scale]
    xy[4] = [cx - 24.0 * scale, cy - 115.0 * scale]
    xy[5] = [cx + 55.0 * scale, sh_y]
    xy[6] = [cx - 55.0 * scale, sh_y]
    xy[7] = [cx + 75.0 * scale, sh_y + 60.0 * scale]
    xy[8] = [cx - 75.0 * scale, sh_y + 60.0 * scale]
    xy[9] = [cx + 80.0 * scale, sh_y + 120.0 * scale]
    xy[10] = [cx - 80.0 * scale, sh_y + 120.0 * scale]
    xy[11] = [cx + 40.0 * scale, hy]
    xy[12] = [cx - 40.0 * scale, hy]
    xy[13] = [cx + 40.0 * scale, hy + 80.0 * scale]
    xy[14] = [cx - 40.0 * scale, hy + 80.0 * scale]
    xy[15] = [cx + 40.0 * scale, hy + 150.0 * scale]
    xy[16] = [cx - 40.0 * scale, hy + 150.0 * scale]
    return xy, cf


def _coco17_entry(xy: np.ndarray, cf: np.ndarray) -> dict:
    flat: list[float] = []
    for i in range(17):
        flat.extend([float(xy[i, 0]), float(xy[i, 1]), float(cf[i])])
    return {"pose_keypoints_2d": flat}


def _draw_textured_person(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    mask_out: np.ndarray | None = None,
    scale: float = 0.85,
) -> None:
    yy, xx = np.mgrid[0 : canvas.shape[0], 0 : canvas.shape[1]]
    ly = yy.astype(np.float32) - float(cy)
    lx = xx.astype(np.float32) - float(cx)
    tex_r = (145 + 55 * np.sin(lx * 0.22) * np.cos(ly * 0.19)).astype(np.uint8)
    tex_g = (110 + 45 * np.cos(lx * 0.17 + ly * 0.13)).astype(np.uint8)
    tex_b = (125 + 50 * np.sin((lx - ly) * 0.21)).astype(np.uint8)
    fg_mask = np.zeros(canvas.shape[:2], dtype=np.uint8)
    cv2.circle(fg_mask, (int(round(cx)), int(round(cy - 108 * scale))), int(round(34 * scale)), 1, -1)
    cv2.ellipse(
        fg_mask,
        (int(round(cx)), int(round(cy + 30 * scale))),
        (int(round(68 * scale)), int(round(125 * scale))),
        0,
        0,
        360,
        1,
        -1,
    )
    cv2.rectangle(
        fg_mask,
        (int(round(cx - 56 * scale)), int(round(cy - 65 * scale))),
        (int(round(cx + 56 * scale)), int(round(cy + 150 * scale))),
        1,
        -1,
    )
    sel = fg_mask > 0
    canvas[sel, 0] = tex_r[sel]
    canvas[sel, 1] = tex_g[sel]
    canvas[sel, 2] = tex_b[sel]
    if mask_out is not None:
        mask_out[sel] = 1.0


def _make_bg(h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    bg[..., 0] = (185 + 20 * np.sin(xx * 0.10)).astype(np.uint8)
    bg[..., 1] = (175 + 20 * np.cos(yy * 0.10)).astype(np.uint8)
    bg[..., 2] = (160 + 18 * np.sin((xx + yy) * 0.08)).astype(np.uint8)
    return bg


def _make_single_person_clip(
    n: int = 18,
    h: int = 384,
    w: int = 384,
    hop_amp: float = 14.0,
    cx: float = 192.0,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    frames = np.zeros((n, h, w, 3), dtype=np.uint8)
    masks = np.zeros((n, h, w), dtype=np.float32)
    bg = _make_bg(h, w)
    poses = []
    for f in range(n):
        dy = hop_amp * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))
        canvas = bg.copy()
        _draw_textured_person(canvas, cx, 190.0 + dy, masks[f], scale=0.85)
        frames[f] = canvas
        xy, cf = _coco17_front_person(cx=cx, cy=190.0 + dy, scale=0.85)
        poses.append({"canvas_width": w, "canvas_height": h, "people": [_coco17_entry(xy, cf)]})
    return frames.astype(np.float32) / 255.0, masks, poses


def _make_two_person_clip(
    n: int = 18,
    h: int = 320,
    w: int = 560,
    hop_amp: float = 12.0,
    *,
    left_frames: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    frames = np.zeros((n, h, w, 3), dtype=np.uint8)
    masks = np.zeros((n, h, w), dtype=np.float32)
    bg = _make_bg(h, w)
    poses = []
    for f in range(n):
        dy = hop_amp * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))
        canvas = bg.copy()
        ppl = []
        if left_frames is None or f in left_frames:
            _draw_textured_person(canvas, 140.0, 155.0 + dy, masks[f], scale=0.68)
            xy0, cf0 = _coco17_front_person(cx=140.0, cy=155.0 + dy, scale=0.68)
            ppl.append(_coco17_entry(xy0, cf0))
        _draw_textured_person(canvas, 420.0, 155.0 + dy, masks[f], scale=0.68)
        xy1, cf1 = _coco17_front_person(cx=420.0, cy=155.0 + dy, scale=0.68)
        ppl.append(_coco17_entry(xy1, cf1))
        frames[f] = canvas
        poses.append({"canvas_width": w, "canvas_height": h, "people": ppl})
    return frames.astype(np.float32) / 255.0, masks, poses


class _FnBackend:
    def __init__(self, fn):
        self._fn = fn

    def perceive_shot(self, frames_u8_rgb, *, run_segmentation=True, external_person_mask=None):
        return [FramePerception(t, self._fn(t)) for t in range(frames_u8_rgb.shape[0])]

    def close(self):
        return None


def test_unified_canonical_track_id_transient_left_persistent_right():
    """Devin P0-2 / Astra P0-1: transient left #0 on [4,5] + persistent right #1 on 0..17."""
    frames, _, poses = _make_two_person_clip(n=18, left_frames={4, 5})

    # 1) skip_if_multiple / auto detects 2 canonical people with persistent flags
    tr_auto = analyze_video_track(frames, fps=24.0, pose_keypoints=poses, bg_lock_mode="off")
    assert tr_auto.has_eligible_subject is False
    sh_auto = tr_auto.shots[0]
    assert sh_auto.person_count == 2
    assert "SKIPPED_MULTI_PERSON_NO_TARGET" in sh_auto.reason
    assert [(p["track_id"], p["persistent"]) for p in sh_auto.detected_people_f0] == [
        (0, False),
        (1, True),
    ]

    # 2) target_track=0 (transient left) MUST be rejected, NEVER resolved onto right #1!
    tr_t0 = analyze_video_track(frames, fps=24.0, pose_keypoints=poses, target_track=0, bg_lock_mode="off")
    assert tr_t0.has_eligible_subject is False
    assert "SKIPPED_TARGET_TRACK_TRANSIENT" in tr_t0.shots[0].reason
    assert tr_t0.shots[0].selected_track == 0
    assert tr_t0.shots[0].person_count == 2

    # 3) target_track=1 (persistent right) MUST select right WITHOUT IndexError!
    tr_t1 = analyze_video_track(frames, fps=24.0, pose_keypoints=poses, target_track=1, bg_lock_mode="off")
    assert tr_t1.has_eligible_subject is True
    sh_t1 = tr_t1.shots[0]
    assert sh_t1.selected_track == 1
    assert sh_t1.person_count == 2
    assert float(np.median(sh_t1.anchor_x_px)) > 350.0
    assert sh_t1.observed_frame_indices == tuple(range(18))
    assert sorted(c for c, *_ in sh_t1.all_people_boxes_by_frame[4]) == [0, 1]
    assert sorted(c for c, *_ in sh_t1.all_people_boxes_by_frame[5]) == [0, 1]
    assert [c for c, *_ in sh_t1.all_people_boxes_by_frame[0]] == [1]

    # 4) target_track=2 (out of range) returns clean ineligible shot, NEVER IndexError!
    tr_t2 = analyze_video_track(frames, fps=24.0, pose_keypoints=poses, target_track=2, bg_lock_mode="off")
    assert tr_t2.has_eligible_subject is False
    assert "SKIPPED_TARGET_TRACK_OUT_OF_RANGE" in tr_t2.shots[0].reason

    # 5) analyze_all_people=True stamps sub_tracks with canonical ID [1], so {"0": 650, "1": 0} = 0 changed px!
    tr_all = analyze_video_track(
        frames, fps=24.0, pose_keypoints=poses, analyze_all_people=True, bg_lock_mode="off"
    )
    assert tr_all.has_eligible_subject is True
    sh_all = tr_all.shots[0]
    assert sh_all.selected_track == -1
    assert sh_all.person_count == 2
    assert [s.selected_track for s in sh_all.sub_tracks] == [1]
    assert sh_all.sub_tracks[0].observed_frame_indices == tuple(range(18))
    assert sorted(c for c, *_ in sh_all.all_people_boxes_by_frame[4]) == [0, 1]

    # Reuse tr_all directly (no pose_keypoints resupplied!) -> must NOT retrack or warp right #1
    wr_zero = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=400.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_all,
        bg_lock_mode="off",
        warp_mode="additive",
        multi_person_mode="all_confirmed_adults",
        per_track_volumes_json='{"0": 650, "1": 0}',
    )
    assert wr_zero.applied is False
    assert np.array_equal(wr_zero.images_rgb, frames)
    assert float(np.max(np.abs(wr_zero.images_rgb - frames))) == 0.0

    # Conversely {"0": 0, "1": 650} MUST warp right #1 only!
    wr_right = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=400.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_all,
        bg_lock_mode="off",
        warp_mode="additive",
        multi_person_mode="all_confirmed_adults",
        per_track_volumes_json='{"0": 0, "1": 650}',
    )
    assert wr_right.applied is True
    assert np.array_equal(wr_right.images_rgb[:, :, :280, :], frames[:, :, :280, :])
    assert float(np.max(np.abs(wr_right.images_rgb[:, :, 280:, :] - frames[:, :, 280:, :]))) > 0.02

    # 6) All-transient shot: lone transient -> SKIPPED_TRANSIENT_DETECTION; 2 simultaneous transient -> SKIPPED_TARGET_TRACK_TRANSIENT
    frames_only_t, _, poses_only_t = _make_two_person_clip(n=10, left_frames={4, 5})
    for f in range(10):
        poses_only_t[f]["people"] = poses_only_t[f]["people"][:1] if f in (4, 5) else []
    tr_only_t = analyze_video_track(
        frames_only_t, fps=24.0, pose_keypoints=poses_only_t, target_track=0, bg_lock_mode="off"
    )
    assert tr_only_t.has_eligible_subject is False
    assert "SKIPPED_TRANSIENT_DETECTION" in tr_only_t.shots[0].reason

    frames_two_t, _, poses_two_t = _make_two_person_clip(n=10, left_frames={4, 5})
    for f in range(10):
        if f not in (4, 5):
            poses_two_t[f]["people"] = []
    tr_two_t = analyze_video_track(
        frames_two_t, fps=24.0, pose_keypoints=poses_two_t, target_track=0, bg_lock_mode="off"
    )
    assert tr_two_t.has_eligible_subject is False
    assert "SKIPPED_TARGET_TRACK_TRANSIENT" in tr_two_t.shots[0].reason


def test_track_only_cached_external_mask_1px_hole_without_resupplying_mask():
    """Devin P1-4 / Astra P1: cached track without resupplied person_mask preserves native 1-px hole."""
    frames, masks, poses = _make_single_person_clip(n=18, h=384, w=384, hop_amp=14.0, cx=192.0)

    # First locate a guaranteed high-displacement pixel inside the chest region
    r_ref = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=650.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints=poses,
        person_mask=masks,
        bg_lock_mode="external_only",
        warp_mode="additive",
    )
    assert r_ref.applied is True
    diff_map = np.max(np.abs(r_ref.images_rgb - frames), axis=(0, 3))
    fg_interior = cv2.erode((masks[0] > 0.5).astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0
    cand = np.where(fg_interior, diff_map, 0.0)
    hy, hx = np.unravel_index(int(np.argmax(cand)), cand.shape)
    assert float(diff_map[hy, hx]) > 0.02

    # Punch a 1-pixel zero hole at that exact high-displacement pixel
    masks_hole = masks.copy()
    masks_hole[:, hy, hx] = 0.0
    assert masks_hole[0, hy - 1, hx] == 1.0 and masks_hole[0, hy + 1, hx] == 1.0

    # Cache track WITH masks_hole (bbox > 220px > 192px)
    tr = analyze_video_track(
        frames, fps=24.0, pose_keypoints=poses, person_mask=masks_hole, bg_lock_mode="external_only"
    )
    pm0 = tr.shots[0].person_mattes[0]
    assert pm0 is not None
    assert pm0.is_external is True
    assert pm0.mask_f32.shape == (pm0.y1 - pm0.y0, pm0.x1 - pm0.x0)
    assert max(pm0.mask_f32.shape) > 192
    assert float(pm0.mask_f32[hy - pm0.y0, hx - pm0.x0]) == 0.0

    # Render using ONLY track=tr (person_mask=None!)
    r_cached = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=650.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr,
        person_mask=None,
        bg_lock_mode="external_only",
        warp_mode="additive",
    )
    assert r_cached.applied is True
    assert r_cached.telemetry["bg_lock_applied"] is True
    # Exact 0.0 RGB difference and 0.0 bust mask at the 1-px hole!
    assert float(np.max(np.abs(r_cached.images_rgb[:, hy, hx, :] - frames[:, hy, hx, :]))) == 0.0
    assert float(np.max(np.abs(r_cached.bust_mask[:, hy, hx]))) == 0.0
    # Outside mask is also bit-identical
    outside = masks_hole <= 0.0
    assert np.array_equal(r_cached.images_rgb[outside], frames[outside])
    assert np.all(r_cached.bust_mask[outside] == 0.0)
    # And the subject DID actually warp elsewhere!
    assert float(np.max(np.abs(r_cached.images_rgb - frames))) > 0.02


def test_strict_advisor_spatial_anchor_mismatch_video_and_still():
    """Astra P0-2 / Devin P1-3: strict advisor verifies spatial anchor identity after retracking on video & still."""
    frames, _, poses = _make_two_person_clip(n=12)
    tr_left = analyze_video_track(frames, fps=24.0, pose_keypoints=poses, target_track=0, bg_lock_mode="off")
    assert tr_left.has_eligible_subject is True
    assert float(np.median(tr_left.shots[0].anchor_x_px)) < 200.0

    # Helper: advisor inspected left person (#0 at x=140, y=155)
    def _adv_with_anchor(end_f: int, tids: tuple[int, ...], anchors: tuple[tuple[int, float, float], ...], pc: int = 2) -> AdvisorResult:
        ins_f = (0,) if end_f <= 1 else (0, max(0, end_f // 2), end_f - 1)
        subj_f = tuple((tid, ins_f) for tid in tids if tid >= 0)
        sa = ShotAdvice(
            shot_idx=0,
            start=0,
            end=end_f,
            available=True,
            status="OK_SYSTEMONE",
            allow=True,
            inspected_frames=ins_f,
            inspected_subject_frames=subj_f,
        )
        setattr(sa, "start_frame", 0)
        setattr(sa, "end_frame", end_f)
        setattr(sa, "person_count", pc)
        setattr(sa, "inspected_track_ids", tids)
        setattr(sa, "inspected_anchors", anchors)
        return AdvisorResult(available=True, status="OK_SYSTEMONE", allow=True, per_shot={0: sa}, safety_strict=True)

    # Video case 1: retrack assigns right person (x=420) to track_id=0 while advisor inspected (0, 140, 155)!
    poses_right_only_as_0 = []
    for f in range(12):
        poses_right_only_as_0.append(
            {"canvas_width": 560, "canvas_height": 320, "people": [poses[f]["people"][1]]}
        )
    adv_left_anchor = _adv_with_anchor(12, (0,), ((0, 140.0, 155.0),), pc=1)
    tr_left_pc1 = analyze_video_track(frames, fps=24.0, pose_keypoints=poses, target_track=0, bg_lock_mode="off")
    tr_left_pc1.shots[0].person_count = 1
    tr_left_pc1.shots[0].selected_track = 99  # force retrack in _validate_or_retrack_target
    r_vid_mismatch = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=600.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_left_pc1,
        pose_keypoints=poses_right_only_as_0,
        target_track=0,
        advisor_result=adv_left_anchor,
        bg_lock_mode="off",
        warp_mode="additive",
    )
    assert r_vid_mismatch.applied is False
    assert "ADVISOR_STRICT_COVERAGE_INCOMPLETE" in r_vid_mismatch.reason
    assert np.array_equal(r_vid_mismatch.images_rgb, frames)

    # Video case 2: legacy ShotAdvice WITHOUT inspected_anchors, retrack shifts anchor #0 from x=140 -> x=420 (> 48 px)!
    tr_all_2p = analyze_video_track(
        frames, fps=24.0, pose_keypoints=poses, analyze_all_people=True, bg_lock_mode="off"
    )
    assert [s.selected_track for s in tr_all_2p.shots[0].sub_tracks] == [0, 1]
    adv_no_anchor = _adv_with_anchor(12, (0,), (), pc=2)
    # Simulate retrack assigning right person (x=420) to #0 while person_count stays 2
    tr_right_as_0_pc2 = analyze_video_track(frames, fps=24.0, pose_keypoints=poses, target_track=1, bg_lock_mode="off")
    tr_right_as_0_pc2.shots[0].selected_track = 0  # simulates retrack assigning right person (x=420) to #0
    with patch("natupy_comfy.warp.pipeline._validate_or_retrack_target", return_value=(tr_right_as_0_pc2, False, None)):
        r_vid_shift = warp_video_self_refine(
            frames,
            fps=24.0,
            volume_ml=600.0,
            condition="none",
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            track=tr_all_2p,
            pose_keypoints=poses,
            target_track=0,
            advisor_result=adv_no_anchor,
            bg_lock_mode="off",
            warp_mode="additive",
        )
    assert r_vid_shift.applied is False
    assert "ADVISOR_STRICT_COVERAGE_INCOMPLETE" in r_vid_shift.reason
    assert np.array_equal(r_vid_shift.images_rgb, frames)

    # Video case 3: legacy ShotAdvice WITHOUT inspected_anchors, retrack changes person_count (2 -> 1) even at same anchor!
    poses_left_only = [
        {"canvas_width": 560, "canvas_height": 320, "people": [poses[f]["people"][0]]}
        for f in range(12)
    ]
    adv_pc2 = _adv_with_anchor(12, (0,), (), pc=2)
    r_vid_pc = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=600.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_all_2p,
        pose_keypoints=poses_left_only,
        target_track=0,
        advisor_result=adv_pc2,
        bg_lock_mode="off",
        warp_mode="additive",
    )
    assert r_vid_pc.applied is False
    assert "ADVISOR_STRICT_COVERAGE_INCOMPLETE" in r_vid_pc.reason
    assert np.array_equal(r_vid_pc.images_rgb, frames)

    # Video case 4: matching anchor passes cleanly!
    adv_match = _adv_with_anchor(12, (0,), ((0, 140.0, 155.0),), pc=2)
    r_vid_ok = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=600.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_left,
        target_track=0,
        advisor_result=adv_match,
        bg_lock_mode="off",
        warp_mode="additive",
    )
    assert r_vid_ok.applied is True

    # Still case 1: retracking from inspected #0 (x=140) to uninspected #1 (x=420) MUST fail closed!
    sim = simulate_from_activity(600.0, "none", "jump_rope", 10, 24.0, confirm_adult_character=True)
    tr_still_0 = analyze_video_track(frames[:1], fps=24.0, pose_keypoints=poses[:1], target_track=0, bg_lock_mode="off")
    adv_still_0 = _adv_with_anchor(1, (0,), ((0, 140.0, 155.0),), pc=2)
    rs_retrack_block = warp_still_image_canvas(
        frames[:1],
        sim,
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_still_0,
        pose_keypoints=poses[:1],
        target_track=1,
        advisor_result=adv_still_0,
        bg_lock_mode="off",
    )
    assert rs_retrack_block.applied is False
    assert "ADVISOR_STRICT_COVERAGE_INCOMPLETE" in rs_retrack_block.reason
    assert np.array_equal(rs_retrack_block.images_rgb, frames[:1])

    # Still case 2: retracking assigns right person (x=420) to #0 while inspected anchor was (0, 140, 155)
    tr_still_force = analyze_video_track(frames[:1], fps=24.0, pose_keypoints=poses[:1], target_track=0, bg_lock_mode="off")
    tr_still_force.shots[0].selected_track = 99
    adv_still_anc = _adv_with_anchor(1, (0,), ((0, 140.0, 155.0),), pc=1)
    rs_anc_block = warp_still_image_canvas(
        frames[:1],
        sim,
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_still_force,
        pose_keypoints=poses_right_only_as_0[:1],
        target_track=0,
        advisor_result=adv_still_anc,
        bg_lock_mode="off",
    )
    assert rs_anc_block.applied is False
    assert "ADVISOR_STRICT_COVERAGE_INCOMPLETE" in rs_anc_block.reason
    assert np.array_equal(rs_anc_block.images_rgb, frames[:1])

    # Still case 3: matching inspected anchor applies cleanly!
    rs_ok = warp_still_image_canvas(
        frames[:1],
        sim,
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_still_0,
        target_track=0,
        advisor_result=adv_still_0,
        bg_lock_mode="off",
    )
    assert rs_ok.applied is True


def test_cached_collapsed_matte_track_with_bg_lock_off_video_and_still():
    """Astra P2: cached collapsed-matte track + bg_lock_mode='off' applies on both video & still."""
    frames, masks, poses = _make_single_person_clip(n=12, h=384, w=384, hop_amp=14.0, cx=192.0)
    collapsed_masks = np.zeros_like(masks)

    tr_col = analyze_video_track(
        frames, fps=24.0, pose_keypoints=poses, person_mask=collapsed_masks, bg_lock_mode="external_only"
    )
    sh = tr_col.shots[0]
    assert sh.eligible is True
    assert bool(np.all(sh.matte_collapse_flags))
    assert float(np.max(sh.w_track)) == 0.0
    assert sh.w_track_no_matte is not None
    assert float(np.min(sh.w_track_no_matte)) > 0.5

    # Video with bg_lock_mode != "off" still fails closed!
    r_on = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=600.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_col,
        bg_lock_mode="external_only",
        warp_mode="additive",
    )
    assert r_on.applied is False
    assert np.array_equal(r_on.images_rgb, frames)

    # Video with bg_lock_mode="off" uses w_track_no_matte and applies!
    r_off = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=600.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_col,
        bg_lock_mode="off",
        warp_mode="additive",
    )
    assert r_off.applied is True
    assert r_off.telemetry["bg_lock_applied"] is False
    assert float(np.max(np.abs(r_off.images_rgb - frames))) > 0.02

    # Still with collapsed matte cache: external_only fails closed, off applies!
    sim = simulate_from_activity(600.0, "none", "jump_rope", 10, 24.0, confirm_adult_character=True)
    tr_still_col = analyze_video_track(
        frames[:1], fps=24.0, pose_keypoints=poses[:1], person_mask=collapsed_masks[:1], bg_lock_mode="external_only"
    )
    assert tr_still_col.shots[0].w_track_no_matte is not None
    rs_on = warp_still_image_canvas(
        frames[:1],
        sim,
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_still_col,
        bg_lock_mode="external_only",
    )
    assert rs_on.applied is False
    rs_off = warp_still_image_canvas(
        frames[:1],
        sim,
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_still_col,
        bg_lock_mode="off",
    )
    assert rs_off.applied is True
    assert rs_off.telemetry["still_matte_source"] == "off"
    assert float(np.max(np.abs(rs_off.images_rgb[1:] - frames[:1]))) > 0.01


def test_occlusion_mask_batch_length_validation():
    """Devin P2-8: allow 2D / singleton broadcast or exact match B; raise ValueError on mismatched length."""
    # Singleton 2D and (1, H, W) broadcast to B=10
    m2d = np.full((32, 32), 0.5, dtype=np.float32)
    out2d = occlusion.normalize_external_occlusion_mask(m2d, 10, 32, 32)
    assert out2d is not None and out2d.shape == (10, 32, 32)
    assert np.allclose(out2d, 0.5)

    m1 = np.full((1, 32, 32), 0.75, dtype=np.float32)
    out1 = occlusion.normalize_external_occlusion_mask(m1, 10, 32, 32)
    assert out1 is not None and out1.shape == (10, 32, 32)
    assert np.allclose(out1, 0.75)

    # Exact length match B=10 succeeds
    m10 = np.ones((10, 32, 32), dtype=np.float32)
    out10 = occlusion.normalize_external_occlusion_mask(m10, 10, 32, 32)
    assert out10 is not None and out10.shape == (10, 32, 32)

    # Mismatched shorter (2 frames on 10f clip) and longer (12 frames on 10f clip) raise ValueError!
    with pytest.raises(ValueError, match="batch length"):
        occlusion.normalize_external_occlusion_mask(np.ones((2, 32, 32), dtype=np.float32), 10, 32, 32)

    with pytest.raises(ValueError, match="batch length"):
        occlusion.normalize_external_occlusion_mask(np.ones((12, 32, 32), dtype=np.float32), 10, 32, 32)
