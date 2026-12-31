"""R3 audit regression tests (Lane 1: advisor temporal coverage, anchor consistency, external_only retargeting, still 1-px exclusion)."""

from __future__ import annotations

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from natupy_comfy.advisor import (
    AdvisorResult,
    ShotAdvice,
    _inspected_anchors_for_shot,
    query_semantic_advisor,
)
from natupy_comfy.physics import simulate_from_activity
from natupy_comfy.temporal.pipeline import ShotTrack, TrackAnalysisResult, analyze_video_track
from natupy_comfy.warp.pipeline import (
    _check_strict_advisor_coverage,
    _subtrack_median_anchor,
    warp_video_self_refine,
)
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


def _coco17_entry(xy: np.ndarray, cf: np.ndarray) -> dict[str, list[float]]:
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
    n: int = 36,
    h: int = 384,
    w: int = 384,
    hop_amp: float = 14.0,
    cx: float = 192.0,
    cy: float = 190.0,
    *,
    present_frames: set[int] | None = None,
    x_fn: Any = None,
    scale: float = 0.85,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    frames = np.zeros((n, h, w, 3), dtype=np.uint8)
    masks = np.zeros((n, h, w), dtype=np.float32)
    bg = _make_bg(h, w)
    poses: list[dict[str, Any]] = []
    for f in range(n):
        dy = hop_amp * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))
        cur_x = float(x_fn(f)) if x_fn is not None else float(cx)
        canvas = bg.copy()
        ppl: list[dict[str, list[float]]] = []
        if present_frames is None or f in present_frames:
            _draw_textured_person(canvas, cur_x, cy + dy, masks[f], scale=scale)
            xy, cf = _coco17_front_person(cx=cur_x, cy=cy + dy, scale=scale)
            ppl.append(_coco17_entry(xy, cf))
        frames[f] = canvas
        poses.append({"canvas_width": w, "canvas_height": h, "people": ppl})
    return frames.astype(np.float32) / 255.0, masks, poses


def _make_two_person_clip(
    n: int = 18,
    h: int = 320,
    w: int = 560,
    hop_amp: float = 14.0,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    frames = np.zeros((n, h, w, 3), dtype=np.uint8)
    masks = np.zeros((n, h, w), dtype=np.float32)
    bg = _make_bg(h, w)
    poses: list[dict[str, Any]] = []
    for f in range(n):
        dy = hop_amp * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))
        canvas = bg.copy()
        _draw_textured_person(canvas, 140.0, 155.0 + dy, masks[f], scale=0.68)
        _draw_textured_person(canvas, 420.0, 155.0 + dy, masks[f], scale=0.68)
        frames[f] = canvas
        xy0, cf0 = _coco17_front_person(cx=140.0, cy=155.0 + dy, scale=0.68)
        xy1, cf1 = _coco17_front_person(cx=420.0, cy=155.0 + dy, scale=0.68)
        poses.append(
            {
                "canvas_width": w,
                "canvas_height": h,
                "people": [_coco17_entry(xy0, cf0), _coco17_entry(xy1, cf1)],
            }
        )
    return frames.astype(np.float32) / 255.0, masks, poses


def _make_mock_shot(
    start: int,
    end: int,
    *,
    selected_track: int = 0,
    person_count: int = 1,
    anchor_x: float | np.ndarray = 140.0,
    anchor_y: float | np.ndarray = 160.0,
    observed_frame_indices: tuple[int, ...] = (),
) -> ShotTrack:
    n = max(1, end - start)
    ax = np.asarray(anchor_x, dtype=np.float64) if isinstance(anchor_x, np.ndarray) else np.full(n, float(anchor_x))
    ay = np.asarray(anchor_y, dtype=np.float64) if isinstance(anchor_y, np.ndarray) else np.full(n, float(anchor_y))
    return ShotTrack(
        start=start,
        end=end,
        eligible=True,
        reason="ELIGIBLE",
        detection_method="mock",
        person_count=person_count,
        selected_track=selected_track,
        px_per_mm=0.35,
        anchor_type="thorax_midline",
        anchor_x_px=ax,
        anchor_y_px=ay,
        drive_x_m=np.zeros(n, dtype=np.float64),
        drive_y_m=np.zeros(n, dtype=np.float64),
        drive_z_m=np.zeros(n, dtype=np.float64),
        yaw_rad=np.zeros(n, dtype=np.float64),
        view_angle="front",
        chest_tilt_deg=0.0,
        camera_comp_method="none",
        tracker_noise_px=0.0,
        observed_rel_y_px=np.zeros(n, dtype=np.float64),
        observed_conf=np.ones(n, dtype=np.float32),
        occ_coverage=np.zeros(n, dtype=np.float32),
        is_quasi_static_occ=np.zeros(n, dtype=bool),
        has_external_matte=False,
        w_track=np.ones(n, dtype=np.float32),
        w_yaw=np.ones(n, dtype=np.float32),
        w_pose=np.ones(n, dtype=np.float32),
        w_visible=np.ones(n, dtype=np.float32),
        observed_frame_indices=tuple(observed_frame_indices),
    )


def _make_mock_track(shot: ShotTrack) -> TrackAnalysisResult:
    return TrackAnalysisResult(
        frames=shot.end,
        height=320,
        width=560,
        fps=24.0,
        shots=[shot],
        occlusion_mask=np.zeros((shot.end, 320, 560), dtype=np.float32),
        has_external_matte=False,
        has_eligible_subject=True,
        reason="ELIGIBLE",
    )


class _MockServer:
    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, Any]]] = []
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                ln = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(ln).decode("utf-8") if ln else "{}"
                parent.requests.append((self.path, json.loads(raw_body)))
                payload = {
                    "answers": {
                        "rigid_armor_or_heavy_coat": {"noul": 0.05},
                        "non_living_subject": {"noul": 0.05},
                        "resting_contact_occlusion": {"noul": 0.05},
                        "possible_under_18": {"noul": 0.01},
                        "garment_support": {"choice": "bra"},
                    }
                }
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: Any) -> None:
                return

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self._srv.server_address[1]}"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def start(self) -> "_MockServer":
        self._thread.start()
        return self

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()


def test_p0_1_trackless_strict_advisor_populates_inspected_frames_and_blocks_unseen_subject():
    """R3 P0-1: track=None strict advisor records inspected_frames [0,12,18,23,35] and blocks 2..10 target."""
    sa_def = ShotAdvice(shot_idx=0, start=0, end=10, available=True, status="OK")
    assert sa_def.inspected_frames == ()
    assert sa_def.inspected_subject_frames == ()
    assert sa_def.to_dict()["inspected_frames"] == []
    assert sa_def.to_dict()["inspected_subject_frames"] == []

    frames, _, poses_2_10 = _make_single_person_clip(
        n=36, h=320, w=560, hop_amp=14.0, cx=140.0, cy=155.0, present_frames=set(range(2, 11)), scale=0.68
    )
    _, _, poses_full = _make_single_person_clip(
        n=36, h=320, w=560, hop_amp=14.0, cx=140.0, cy=155.0, present_frames=None, scale=0.68
    )
    tr_2_10 = analyze_video_track(frames, fps=24.0, pose_keypoints=poses_2_10, target_track=0, bg_lock_mode="off")
    assert tr_2_10.has_eligible_subject is True
    assert tr_2_10.shots[0].observed_frame_indices == tuple(range(2, 11))

    srv = _MockServer().start()
    try:
        adv_trackless = query_semantic_advisor(
            frames, base_url=srv.url, track=None, enabled=True, backend="systemone", safety_strict=True
        )
        assert adv_trackless.allow is True
        sa = adv_trackless.per_shot[0]
        assert sa.person_count == 0
        assert sa.inspected_track_ids == ()
        assert sa.inspected_anchors == ()
        assert sa.inspected_frames == (0, 12, 18, 23, 35)
        assert sa.inspected_subject_frames == ()
        d = sa.to_dict()
        assert d["inspected_frames"] == [0, 12, 18, 23, 35]
        assert d["inspected_subject_frames"] == []

        # Downstream warp of target observed ONLY on 2..10 MUST fail closed (0 changed px)!
        r_block = warp_video_self_refine(
            frames,
            fps=24.0,
            volume_ml=650.0,
            condition="none",
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            track=tr_2_10,
            target_track=0,
            advisor_result=adv_trackless,
            bg_lock_mode="off",
            warp_mode="additive",
        )
        assert r_block.applied is False
        assert "ADVISOR_STRICT_COVERAGE_INCOMPLETE" in r_block.reason
        assert np.array_equal(r_block.images_rgb, frames)

        # Full-length track observed on 0..35 overlaps [0,12,18,23,35] and passes cleanly!
        tr_full = analyze_video_track(frames, fps=24.0, pose_keypoints=poses_full, target_track=0, bg_lock_mode="off")
        r_ok = warp_video_self_refine(
            frames,
            fps=24.0,
            volume_ml=650.0,
            condition="none",
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            track=tr_full,
            target_track=0,
            advisor_result=adv_trackless,
            bg_lock_mode="off",
            warp_mode="additive",
        )
        assert r_ok.applied is True
    finally:
        srv.close()

    # Completely empty inspection metadata MUST hard fail closed on BOTH video and still!
    sa_empty = ShotAdvice(shot_idx=0, start=0, end=36, start_frame=0, end_frame=36, available=True, status="OK_SYSTEMONE", allow=True)
    adv_empty = AdvisorResult(available=True, status="OK_SYSTEMONE", allow=True, per_shot={0: sa_empty}, safety_strict=True)
    r_empty_vid = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=650.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_2_10,
        target_track=0,
        advisor_result=adv_empty,
        bg_lock_mode="off",
        warp_mode="additive",
    )
    assert r_empty_vid.applied is False
    assert "ADVISOR_STRICT_COVERAGE_INCOMPLETE" in r_empty_vid.reason
    assert np.array_equal(r_empty_vid.images_rgb, frames)

    sa_empty_still = ShotAdvice(shot_idx=0, start=0, end=1, start_frame=0, end_frame=1, available=True, status="OK_SYSTEMONE", allow=True)
    adv_empty_still = AdvisorResult(available=True, status="OK_SYSTEMONE", allow=True, per_shot={0: sa_empty_still}, safety_strict=True)
    sim = simulate_from_activity(600.0, "none", "jump_rope", 8, 24.0, confirm_adult_character=True)
    rs_empty = warp_still_image_canvas(
        frames[:1],
        sim,
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints=poses_full[:1],
        advisor_result=adv_empty_still,
        bg_lock_mode="off",
    )
    assert rs_empty.applied is False
    assert "ADVISOR_STRICT_COVERAGE_INCOMPLETE" in rs_empty.reason
    assert np.array_equal(rs_empty.images_rgb, frames[:1])

    # Malformed / out-of-bounds / inconsistent inspected_frames & inspected_subject_frames fail closed
    for bad_sa in (
        ShotAdvice(shot_idx=0, start=0, end=36, start_frame=0, end_frame=36, available=True, status="OK", allow=True, inspected_frames=(99,)),
        ShotAdvice(shot_idx=0, start=0, end=36, start_frame=0, end_frame=36, available=True, status="OK", allow=True, inspected_frames=(6,), inspected_subject_frames=((0, (12,)),)),
        ShotAdvice(shot_idx=0, start=0, end=36, start_frame=0, end_frame=36, available=True, status="OK", allow=True, inspected_frames=(6,), inspected_subject_frames=((0, (6,)), (0, (6,)))),
    ):
        err = _check_strict_advisor_coverage(
            tr_2_10,
            AdvisorResult(available=True, status="OK", allow=True, per_shot={0: bad_sa}, safety_strict=True),
            want_all_people=False,
        )
        assert err is not None and "ADVISOR_STRICT_COVERAGE_INCOMPLETE" in err


def test_p0_2_temporally_disjoint_same_id_same_position_retrack_fails_closed():
    """R3 P0-2: advisor inspected #0 on 2..10 (sampled [0,6,18,23,35]); retrack produces #0 at same (x,y) on 25..33 or 25..35."""
    frames, _, poses_2_10 = _make_single_person_clip(
        n=36, h=320, w=560, hop_amp=14.0, cx=140.0, cy=155.0, present_frames=set(range(2, 11)), scale=0.68
    )
    _, _, poses_25_33 = _make_single_person_clip(
        n=36, h=320, w=560, hop_amp=14.0, cx=140.0, cy=155.0, present_frames=set(range(25, 34)), scale=0.68
    )
    _, _, poses_25_35 = _make_single_person_clip(
        n=36, h=320, w=560, hop_amp=14.0, cx=140.0, cy=155.0, present_frames=set(range(25, 36)), scale=0.68
    )
    tr_2_10 = analyze_video_track(frames, fps=24.0, pose_keypoints=poses_2_10, target_track=0, bg_lock_mode="off")
    tr_2_10_force = analyze_video_track(frames, fps=24.0, pose_keypoints=poses_2_10, target_track=0, bg_lock_mode="off")
    tr_2_10_force.shots[0].selected_track = 99  # force retrack path

    srv = _MockServer().start()
    try:
        adv = query_semantic_advisor(
            frames, base_url=srv.url, track=tr_2_10, enabled=True, backend="systemone", safety_strict=True
        )
        assert adv.allow is True
        sa = adv.per_shot[0]
        assert sa.inspected_frames == (0, 6, 18, 23, 35)
        assert sa.inspected_subject_frames == ((0, (6,)),)
        assert sa.inspected_track_ids == (0,)
        assert sa.to_dict()["inspected_subject_frames"] == [[0, [6]]]

        # Both 25..33 (zero overlap with inspected_frames) AND 25..35 (frame 35 in inspected_frames, NOT in subject_frames!) fail closed!
        for label, bad_poses in (("25..33", poses_25_33), ("25..35", poses_25_35)):
            r_block = warp_video_self_refine(
                frames,
                fps=24.0,
                volume_ml=650.0,
                condition="none",
                confirm_adult_character=True,
                confirm_generated_or_cg=True,
                track=tr_2_10_force,
                pose_keypoints=bad_poses,
                target_track=0,
                advisor_result=adv,
                bg_lock_mode="off",
                warp_mode="additive",
            )
            assert r_block.applied is False, f"{label} should fail closed"
            assert "ADVISOR_STRICT_COVERAGE_INCOMPLETE" in r_block.reason, f"{label}: {r_block.reason}"
            assert np.array_equal(r_block.images_rgb, frames), f"{label} modified pixels"
    finally:
        srv.close()

    # Shared-frame spatial swap on retrack (full median unchanged, frame 6 & 28 swapped) MUST fail closed!
    ax_pre = np.full(36, 200.0, dtype=np.float64)
    ax_pre[6], ax_pre[28] = 140.0, 260.0
    ax_post = np.full(36, 200.0, dtype=np.float64)
    ax_post[6], ax_post[28] = 360.0, 40.0
    pre_shot = _make_mock_shot(0, 36, anchor_x=ax_pre, anchor_y=160.0, observed_frame_indices=(6, 18, 28))
    post_shot = _make_mock_shot(0, 36, anchor_x=ax_post, anchor_y=160.0, observed_frame_indices=(6, 18, 28))
    sa_swap = ShotAdvice(
        shot_idx=0,
        start=0,
        end=36,
        start_frame=0,
        end_frame=36,
        person_count=1,
        inspected_track_ids=(0,),
        inspected_anchors=((0, 200.0, 160.0),),
        inspected_frames=(0, 6, 18, 28, 35),
        inspected_subject_frames=((0, (6, 28)),),
        available=True,
        status="OK_SYSTEMONE",
        allow=True,
    )
    swap_err = _check_strict_advisor_coverage(
        _make_mock_track(post_shot),
        AdvisorResult(available=True, status="OK_SYSTEMONE", allow=True, per_shot={0: sa_swap}, safety_strict=True),
        want_all_people=False,
        retracked=True,
        pre_track=_make_mock_track(pre_shot),
    )
    assert swap_err is not None and "ADVISOR_STRICT_COVERAGE_INCOMPLETE" in swap_err


def test_p1_3_observation_filtered_median_anchor_matches_advisor_exactly():
    """R3 P1-3: moving track observed only on 2..10 of a 36f shot yields 0.0 px diff between advisor and warp anchors."""
    frames, _, poses_moving = _make_single_person_clip(
        n=36,
        h=320,
        w=560,
        hop_amp=14.0,
        cy=155.0,
        present_frames=set(range(2, 11)),
        x_fn=lambda f: 110.0 + 10.0 * float(f),
        scale=0.68,
    )
    tr_mov = analyze_video_track(frames, fps=24.0, pose_keypoints=poses_moving, target_track=0, bg_lock_mode="off")
    sh = tr_mov.shots[0]
    assert sh.observed_frame_indices == tuple(range(2, 11))

    # Strongly drift extrapolated frames (0..1 and 11..35) so naive all-frame median shifts > 60 px!
    sh.anchor_x_px[0:2] = 350.0
    sh.anchor_x_px[11:36] = 350.0
    raw_all_median_x = float(np.median(sh.anchor_x_px))
    obs_median = _subtrack_median_anchor(sh, sh)
    assert obs_median is not None
    adv_anchors = _inspected_anchors_for_shot(sh, [0, 6, 18, 23, 35])
    assert len(adv_anchors) == 1
    assert abs(raw_all_median_x - adv_anchors[0][1]) > 60.0
    assert math.hypot(obs_median[0] - adv_anchors[0][1], obs_median[1] - adv_anchors[0][2]) == 0.0

    srv = _MockServer().start()
    try:
        adv = query_semantic_advisor(
            frames, base_url=srv.url, track=tr_mov, enabled=True, backend="systemone", safety_strict=True
        )
        assert adv.allow is True
        r_ok = warp_video_self_refine(
            frames,
            fps=24.0,
            volume_ml=650.0,
            condition="none",
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            track=tr_mov,
            target_track=0,
            advisor_result=adv,
            bg_lock_mode="off",
            warp_mode="additive",
        )
        assert r_ok.applied is True, r_ok.reason
        assert float(np.max(np.abs(r_ok.images_rgb - frames))) > 0.02
    finally:
        srv.close()


def test_p1_1_retarget_all_person_cached_track_external_only_preserves_mattes():
    """R3 P1-1: retargeting cached all-person track under external_only extracts sub-track with 0 excluded px changed."""
    frames, masks, poses = _make_two_person_clip(n=18, h=320, w=560, hop_amp=14.0)

    # Find a high-displacement interior chest pixel on person #0 (left half)
    r_ref = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=650.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints=poses,
        person_mask=masks,
        target_track=0,
        bg_lock_mode="external_only",
        warp_mode="additive",
    )
    assert r_ref.applied is True
    diff_map = np.max(np.abs(r_ref.images_rgb - frames), axis=(0, 3))
    fg_int = cv2.erode((masks[0] > 0.5).astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0
    left_only = np.zeros_like(fg_int)
    left_only[:, :280] = True
    cand = np.where(fg_int & left_only, diff_map, 0.0)
    hy, hx = np.unravel_index(int(np.argmax(cand)), cand.shape)
    assert float(diff_map[hy, hx]) > 0.02

    masks_hole = masks.copy()
    masks_hole[:, hy, hx] = 0.0

    tr_all = analyze_video_track(
        frames,
        fps=24.0,
        pose_keypoints=poses,
        person_mask=masks_hole,
        analyze_all_people=True,
        bg_lock_mode="external_only",
    )
    assert tr_all.has_eligible_subject is True
    assert len(tr_all.shots[0].sub_tracks) == 2
    assert all(m is not None and m.is_external for m in tr_all.shots[0].sub_tracks[0].person_mattes)

    # Retarget to target_track=0 both WITHOUT and WITH pose_keypoints (and person_mask=None!) -> zero re-inference, bg_lock intact!
    for label, kp in (("no_poses", None), ("with_poses", poses)):
        with patch("natupy_comfy.warp.pipeline.analyze_video_track") as mock_analyze:
            r_ret = warp_video_self_refine(
                frames,
                fps=24.0,
                volume_ml=650.0,
                condition="none",
                confirm_adult_character=True,
                confirm_generated_or_cg=True,
                track=tr_all,
                pose_keypoints=kp,
                person_mask=None,
                target_track=0,
                bg_lock_mode="external_only",
                warp_mode="additive",
            )
            mock_analyze.assert_not_called()
        assert r_ret.applied is True, f"{label}: {r_ret.reason}"
        assert r_ret.telemetry["bg_lock_applied"] is True, label
        outside = masks_hole <= 0.0
        assert np.array_equal(r_ret.images_rgb[outside], frames[outside]), f"{label} modified excluded pixels"
        assert np.all(r_ret.bust_mask[outside] == 0.0), f"{label} non-zero bust_mask outside mask"
        assert float(np.max(np.abs(r_ret.images_rgb[:, hy, hx, :] - frames[:, hy, hx, :]))) == 0.0
        assert float(np.max(np.abs(r_ret.bust_mask[:, hy, hx]))) == 0.0
        assert np.array_equal(r_ret.images_rgb[:, :, 280:, :], frames[:, :, 280:, :])
        assert float(np.max(np.abs(r_ret.images_rgb[:, :, :280, :] - frames[:, :, :280, :]))) > 0.02

    # Missing target_track=99 under external_only with person_mask=None MUST fail closed (never drop bg_lock)!
    with patch("natupy_comfy.warp.pipeline.analyze_video_track") as mock_analyze:
        r_miss = warp_video_self_refine(
            frames,
            fps=24.0,
            volume_ml=650.0,
            condition="none",
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            track=tr_all,
            pose_keypoints=poses,
            person_mask=None,
            target_track=99,
            bg_lock_mode="external_only",
            warp_mode="additive",
        )
        mock_analyze.assert_not_called()
    assert r_miss.applied is False
    assert r_miss.reason == "SKIPPED_MATTE_COLLAPSE: external_only_retrack_missing_mask"
    assert np.array_equal(r_miss.images_rgb, frames)

    # needs_retrack_all under external_only with person_mask=None MUST fail closed!
    tr_t0 = analyze_video_track(
        frames, fps=24.0, pose_keypoints=poses, person_mask=masks_hole, target_track=0, bg_lock_mode="external_only"
    )
    with patch("natupy_comfy.warp.pipeline.analyze_video_track") as mock_analyze:
        r_all_miss = warp_video_self_refine(
            frames,
            fps=24.0,
            volume_ml=650.0,
            condition="none",
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            track=tr_t0,
            pose_keypoints=poses,
            person_mask=None,
            multi_person_mode="all_confirmed_adults",
            bg_lock_mode="external_only",
            warp_mode="additive",
        )
        mock_analyze.assert_not_called()
    assert r_all_miss.applied is False
    assert r_all_miss.reason == "SKIPPED_MATTE_COLLAPSE: external_only_retrack_missing_mask"
    assert np.array_equal(r_all_miss.images_rgb, frames)


def test_p1_2_still_external_zero_mask_1px_hole_exact_zero_diff_thorax_scale_zero():
    """R3 P1-2: still rendering with thorax_scale=0 preserves exact 0.0 RGB diff & 0.0 bust mask at 1-px hole (all 12f)."""
    frames, masks, poses = _make_single_person_clip(n=1, h=384, w=384, hop_amp=0.0, cx=192.0, cy=190.0, scale=0.85)
    sim = simulate_from_activity(650.0, "none", "jump_rope", 12, 24.0, confirm_adult_character=True)

    # Locate a guaranteed high-displacement interior chest pixel with thorax_scale=0
    rs_ref = warp_still_image_canvas(
        frames,
        sim,
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints=poses,
        person_mask=masks,
        bg_lock_mode="external_only",
        thorax_scale=0.0,
    )
    assert rs_ref.applied is True
    assert rs_ref.images_rgb.shape[0] == 12
    diff_map = np.max(np.abs(rs_ref.images_rgb - frames[0][None, ...]), axis=(0, 3))
    fg_int = cv2.erode((masks[0] > 0.5).astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0
    cand = np.where(fg_int, diff_map, 0.0)
    hy, hx = np.unravel_index(int(np.argmax(cand)), cand.shape)
    assert float(diff_map[hy, hx]) > 0.02

    masks_hole = masks.copy()
    masks_hole[0, hy, hx] = 0.0
    assert masks_hole[0, hy - 1, hx] == 1.0 and masks_hole[0, hy + 1, hx] == 1.0

    tr_hole = analyze_video_track(
        frames, fps=24.0, pose_keypoints=poses, person_mask=masks_hole, bg_lock_mode="external_only"
    )
    pm0 = tr_hole.shots[0].person_mattes[0]
    assert pm0 is not None and pm0.is_external is True

    # Verify BOTH cached track-only external mask AND resupplied person_mask!
    for label, pm_arg in (("cached_track_only", None), ("resupplied_mask", masks_hole)):
        rs = warp_still_image_canvas(
            frames,
            sim,
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            track=tr_hole,
            person_mask=pm_arg,
            bg_lock_mode="external_only",
            thorax_scale=0.0,
        )
        assert rs.applied is True, f"{label}: {rs.reason}"
        assert rs.images_rgb.shape[0] == 12
        # Exact 0.0 RGB diff and exact 0.0 bust mask at the 1-px hole on ALL 12 frames!
        assert float(np.max(np.abs(rs.images_rgb[:, hy, hx, :] - frames[0, hy, hx, :]))) == 0.0, label
        assert float(np.max(np.abs(rs.bust_mask[:, hy, hx]))) == 0.0, label
        # Every external zero-mask pixel is bit-identical with 0.0 bust mask on ALL 12 frames!
        zero_hw = masks_hole[0] <= 0.0
        assert np.array_equal(rs.images_rgb[:, zero_hw, :], np.broadcast_to(frames[0, zero_hw, :][None, ...], (12, int(zero_hw.sum()), 3))), label
        assert float(np.max(np.abs(rs.bust_mask[:, zero_hw]))) == 0.0, label
        # And the subject DID actually warp elsewhere!
        assert float(np.max(np.abs(rs.images_rgb - frames[0][None, ...]))) > 0.02, label
