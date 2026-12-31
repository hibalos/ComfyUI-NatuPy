"""Regression tests for ComfyUI-NatuPy v0.3.0 R4 shape-first silhouette, damped Picard inverse,
condition/softness/damping ordering, P0 fail-closed guards, still-canvas outside_mask==0,
multi-person attribution, and CLI guide truthfulness."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from natupy_comfy import cli, tracker, warp
from natupy_comfy.physics import simulate_from_activity
from natupy_comfy.temporal.kinematics import compute_thorax_kinematics
from natupy_comfy.perception.protocol import PersonPerception
from natupy_comfy.warp.jacobian import compute_pixel_det_j_min
from natupy_comfy.warp.still import warp_still_image_canvas
from natupy_comfy.warp.tps import get_canonical_rest

SMOKE_VIDEO = os.environ.get("NATUPY_SMOKE_VIDEO", "").strip()
HAS_REAL_O1 = bool(SMOKE_VIDEO and Path(SMOKE_VIDEO).is_file())


def _make_coco17_pose(cx: float, cy: float, *, scale: float = 0.9, nose_dx: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    xy = np.zeros((17, 2), dtype=np.float32)
    cf = np.full(17, 0.92, dtype=np.float32)
    sh_y = cy - 55.0 * scale
    hy = cy + 125.0 * scale
    xy[0] = [cx + nose_dx, sh_y - 75.0 * scale]
    xy[1] = [cx + nose_dx + 12.0 * scale, sh_y - 84.0 * scale]
    xy[2] = [cx + nose_dx - 12.0 * scale, sh_y - 84.0 * scale]
    xy[3] = [cx + 24.0 * scale, sh_y - 78.0 * scale]
    xy[4] = [cx - 24.0 * scale, sh_y - 78.0 * scale]
    xy[5] = [cx + 62.0 * scale, sh_y]
    xy[6] = [cx - 62.0 * scale, sh_y]
    xy[7] = [cx + 85.0 * scale, sh_y + 70.0 * scale]
    xy[8] = [cx - 85.0 * scale, sh_y + 70.0 * scale]
    xy[9] = [cx + 95.0 * scale, sh_y + 135.0 * scale]
    xy[10] = [cx - 95.0 * scale, sh_y + 135.0 * scale]
    xy[11] = [cx + 42.0 * scale, hy]
    xy[12] = [cx - 42.0 * scale, hy]
    xy[13] = [cx + 42.0 * scale, hy + 80.0 * scale]
    xy[14] = [cx - 42.0 * scale, hy + 80.0 * scale]
    xy[15] = [cx + 42.0 * scale, hy + 150.0 * scale]
    xy[16] = [cx - 42.0 * scale, hy + 150.0 * scale]
    return xy, cf


def _make_synthetic_person_clip(
    n: int = 24,
    h: int = 384,
    w: int = 384,
    hop_amp: float = 16.0,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    rng = np.random.default_rng(123)
    bg = rng.integers(90, 170, size=(h, w, 3), dtype=np.uint8)
    frames = np.empty((n, h, w, 3), dtype=np.uint8)
    masks = np.zeros((n, h, w), dtype=np.float32)
    poses: list[dict] = []
    yy, xx = np.mgrid[0:h, 0:w]
    for f in range(n):
        dy = hop_amp * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))
        cx, cy = w * 0.5, h * 0.5 + dy
        xy, cf = _make_coco17_pose(cx, cy, scale=0.85)
        flat: list[float] = []
        for i in range(17):
            flat.extend([float(xy[i, 0]), float(xy[i, 1]), float(cf[i])])
        poses.append({"canvas_width": w, "canvas_height": h, "people": [{"pose_keypoints_2d": flat}]})
        fr = bg.copy()
        fg = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(fg, (int(round(cx)), int(round(cy - 105))), 28, 1, -1)
        cv2.ellipse(fg, (int(round(cx)), int(round(cy + 20))), (64, 118), 0, 0, 360, 1, -1)
        m = fg > 0
        tex = np.clip(140 + 55 * np.sin((xx - cx) * 0.22) * np.cos((yy - cy) * 0.22), 35, 235).astype(np.uint8)
        fr[m] = np.stack([tex[m], np.clip(tex[m] // 2 + 30, 0, 255).astype(np.uint8), tex[m]], axis=-1)
        frames[f] = fr
        masks[f] = fg.astype(np.float32)
    return frames, masks, poses


def test_p0_external_only_and_cached_off_track_fail_closed():
    """P0: external_only without person_mask and cached bg_lock=off tracks under auto MUST fail closed."""
    frames, masks, poses = _make_synthetic_person_clip(n=16)

    # 1) Fresh video run with external_only and person_mask=None -> fail closed
    r_fresh = warp.warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=600.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints=poses,
        bg_lock_mode="external_only",
        warp_mode="additive",
        compact_output=True,
    )
    assert r_fresh.applied is False
    assert "SKIPPED_MATTE_COLLAPSE" in r_fresh.reason
    assert np.array_equal(r_fresh.images_rgb, frames)

    # 2) Cached bg_lock=off track passed into auto / strict_interior / external_only -> fail closed
    tr_off = tracker.analyze_video_track(frames, fps=24.0, pose_keypoints=poses, bg_lock_mode="off")
    assert tr_off.has_eligible_subject is True
    for mode in ("auto", "strict_interior", "external_only"):
        r_cached = warp.warp_video_self_refine(
            frames,
            fps=24.0,
            volume_ml=600.0,
            condition="none",
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            track=tr_off,
            bg_lock_mode=mode,
            warp_mode="additive",
            compact_output=True,
        )
        assert r_cached.applied is False, f"Expected fail-closed for cached off track under bg_lock_mode={mode}"
        assert "SKIPPED_MATTE_COLLAPSE" in r_cached.reason
        assert np.array_equal(r_cached.images_rgb, frames)

    # 3) Still canvas external_only without person_mask -> fail closed
    sim = simulate_from_activity(600.0, "none", "jump_rope", 12, 24.0, confirm_adult_character=True)
    r_still_ext = warp_still_image_canvas(
        frames[:1].astype(np.float32) / 255.0,
        sim,
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints=poses[:1],
        bg_lock_mode="external_only",
    )
    assert r_still_ext.applied is False
    assert "SKIPPED_MATTE_COLLAPSE" in r_still_ext.reason


def test_p0_still_canvas_outside_mask_zero_for_all_thorax_scales():
    """P0: still_image_canvas must strictly preserve out == orig outside bust_mask AND caller's explicit
    external exclusion mask (including 1-px interior holes) for thorax_scale 0.0 and 0.72 across all protected modes."""
    frames, masks, poses = _make_synthetic_person_clip(n=1, h=384, w=384)
    # Punch a 1-px exclusion hole directly inside the bust area to prove exact native-resolution exclusion
    masks_hole = masks.copy()
    hole_y, hole_x = 192, 192
    assert masks_hole[0, hole_y, hole_x] > 0.5
    masks_hole[0, hole_y, hole_x] = 0.0
    ref_f32 = frames.astype(np.float32) / 255.0
    sim = simulate_from_activity(743.54, "none", "jump_rope", 12, 24.0, confirm_adult_character=True)
    bg_ext = masks_hole[0] <= 0.0

    for mode in ("external_only", "auto", "strict_interior"):
        for th_sc in (0.0, 0.72):
            res = warp_still_image_canvas(
                ref_f32,
                sim,
                confirm_adult_character=True,
                confirm_generated_or_cg=True,
                pose_keypoints=poses,
                person_mask=masks_hole,
                bg_lock_mode=mode,
                thorax_scale=th_sc,
            )
            assert res.applied is True
            assert res.telemetry["min_det_j"] >= 0.20
            for f in range(res.images_rgb.shape[0]):
                outside = res.bust_mask[f] <= 1e-6
                assert outside.sum() > 1000
                max_out_diff = float(np.max(np.abs(res.images_rgb[f] - ref_f32[0])[outside]))
                assert max_out_diff == 0.0, f"mode={mode} thorax_scale={th_sc} f={f}: outside_mask diff={max_out_diff}"
                max_excl_diff = float(np.max(np.abs(res.images_rgb[f] - ref_f32[0])[bg_ext]))
                assert max_excl_diff == 0.0, f"mode={mode} thorax_scale={th_sc} f={f}: excluded mask diff={max_excl_diff}"
                assert float(res.bust_mask[f, hole_y, hole_x]) == 0.0
                assert float(res.latent_mask[f, hole_y, hole_x]) == 0.0


def test_r5_still_cached_off_track_fails_closed_under_auto():
    """R5 P1: Cached single-frame bg_lock='off' track passed into still auto/strict_interior must fail closed."""
    frames, _, poses = _make_synthetic_person_clip(n=1, h=384, w=384)
    ref_f32 = frames.astype(np.float32) / 255.0
    tr_off = tracker.analyze_video_track(frames, fps=24.0, pose_keypoints=poses, bg_lock_mode="off")
    assert tr_off.has_eligible_subject is True
    sim = simulate_from_activity(600.0, "none", "jump_rope", 12, 24.0, confirm_adult_character=True)
    for mode in ("auto", "strict_interior", "external_only"):
        res = warp_still_image_canvas(
            ref_f32,
            sim,
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            track=tr_off,
            bg_lock_mode=mode,
        )
        assert res.applied is False, f"Cached off still track should fail closed under {mode}"
        assert "SKIPPED_MATTE_COLLAPSE" in res.reason


def test_r5_trackless_strict_advisor_sends_full_frames_for_off_center_subject():
    """R5 P0-1: Trackless safety_strict=True requests must send full uncropped frames so off-center
    transient subjects at x<15% are genuinely present in submitted JPEGs."""
    import base64
    from natupy_comfy.advisor import _build_advisor_image_payloads_for_shot

    bg_frames = {fid: np.full((320, 1024, 3), 0.25, dtype=np.float32) for fid in (0, 12, 18, 23, 35)}
    subj_frames = {fid: fr.copy() for fid, fr in bg_frames.items()}
    # Off-center transient red subject strictly left of 15% width (x in [60..120]) on frame 0 only
    subj_frames[0][80:240, 60:120, :] = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    bg_strict = _build_advisor_image_payloads_for_shot(bg_frames, [0, 12, 23, 35], 18, None, safety_strict=True)
    sub_strict = _build_advisor_image_payloads_for_shot(subj_frames, [0, 12, 23, 35], 18, None, safety_strict=True)
    assert sub_strict[0] != bg_strict[0], "Trackless strict advisor cropped out off-center subject on frame 0!"
    dec = cv2.imdecode(np.frombuffer(base64.b64decode(sub_strict[0]), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert dec is not None and int(dec[:, :, 2].max()) > 200


def test_r5_external_only_enforces_per_frame_provenance():
    """R5 P1-2: Mixed cached matte provenance (only f0 external, f1..N internal) must skip internal frames."""
    from dataclasses import replace

    frames, masks, poses = _make_synthetic_person_clip(n=12, h=384, w=384, hop_amp=16.0)
    tr_ext = tracker.analyze_video_track(
        frames, fps=24.0, pose_keypoints=poses, person_mask=masks, bg_lock_mode="external_only"
    )
    sh0 = tr_ext.shots[0]
    mixed_mattes = [sh0.person_mattes[0]] + [
        replace(m, is_external=False) if m is not None else None for m in sh0.person_mattes[1:]
    ]
    sh0.person_mattes = mixed_mattes
    r = warp.warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=600.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_ext,
        bg_lock_mode="external_only",
        warp_mode="additive",
        compact_output=True,
    )
    # Frames 1..11 (marked internal) MUST remain bit-exact unmodified!
    assert np.array_equal(r.images_rgb[1:], frames[1:]), "Internal matte frames were warped under external_only!"


def test_r5_deterministic_n3_lobe_and_strict_solver_bounds_residual():
    """R5 P1-3: Front-view N3 lobe selection must be pose-deterministic (zero horizontal jump across displacements)
    and solve_rendered_n3_displacement must converge on detJ~0.21 affine fields and reject out-of-ROI destinations."""
    from natupy_comfy.warp.tps import evaluate_rendered_n3_lobes, solve_rendered_n3_displacement

    # 1) Affine vertical field with min detJ ≈ 0.21: dx = 0.79 * (x - ref_x) + 7.0 -> exact q - ref = 7.0 / 0.21 = 33.3333
    rw, rh = 160, 160
    xs = np.arange(rw, dtype=np.float32)[None, :]
    ref_x, ref_y = 40.0, 80.0
    dx_aff = np.broadcast_to((0.79 * (xs - ref_x) + 7.0).astype(np.float32), (rh, rw)).copy()
    dy_aff = np.zeros((rh, rw), dtype=np.float32)
    dx_s, dy_s, ok_s = solve_rendered_n3_displacement(ref_x, ref_y, 0, 0, rw, rh, dx_aff, dy_aff)
    assert ok_s is True
    assert abs(dx_s - (7.0 / 0.21)) < 0.25, f"Affine N3 solver error too large: {dx_s:.3f} vs {7.0/0.21:.3f}"
    assert abs(dy_s) < 1e-3

    # 2) Constant +10 px displacement near right ROI edge -> destination past ROI -> must be invalid!
    dx_oob = np.full((32, 32), 10.0, dtype=np.float32)
    dy_oob = np.zeros((32, 32), dtype=np.float32)
    _, _, ok_oob = solve_rendered_n3_displacement(26.0, 16.0, 0, 0, 32, 32, dx_oob, dy_oob)
    assert ok_oob is False

    # 3) Front-view evaluate_rendered_n3_lobes must NOT flip L <-> R when R displacement exceeds L
    rest_L, rest_R = get_canonical_rest()
    dx0 = np.zeros((320, 320), dtype=np.float32)
    dy_L_big = np.zeros((320, 320), dtype=np.float32)
    dy_L_big[:, 160:] = -15.0
    dy_R_big = np.zeros((320, 320), dtype=np.float32)
    dy_R_big[:, :160] = -25.0
    apx1, apy1, _, _, ok1 = evaluate_rendered_n3_lobes(160.0, 160.0, rest_L, rest_R, {"L": 1.0, "R": 1.0}, 0.0, 0.0, 0.8, 0, 0, 320, 320, dx0, dy_L_big)
    apx2, apy2, _, _, ok2 = evaluate_rendered_n3_lobes(160.0, 160.0, rest_L, rest_R, {"L": 1.0, "R": 1.0}, 0.0, 0.0, 0.8, 0, 0, 320, 320, dx0, dy_R_big)
    assert ok1 is True and ok2 is True
    assert apx1 == apx2 and apy1 == apy2, f"Front-view REF flipped lobes: ({apx1},{apy1}) vs ({apx2},{apy2})"


def test_r5_front_view_collar_pinned_and_multiperson_disjoint_isolation():
    """R5: Front views pin collar/neckline cleanly (<5 px) and disjoint multi-person tracks isolate
    det_j_clamped + select primary_tid from active plans (so {0:0, 1:743} emits valid apex_valid_mask)."""
    import json

    # Two clearly separated adults in a wide 640x384 frame
    n, h, w = 16, 384, 640
    rng = np.random.default_rng(77)
    bg = rng.integers(85, 165, size=(h, w, 3), dtype=np.uint8)
    frames = np.empty((n, h, w, 3), dtype=np.uint8)
    masks = np.zeros((n, h, w), dtype=np.float32)
    poses: list[dict] = []
    yy, xx = np.mgrid[0:h, 0:w]
    for f in range(n):
        dy = 15.0 * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))
        people = []
        fr = bg.copy()
        fg = np.zeros((h, w), dtype=np.uint8)
        for cx in (170.0, 470.0):
            cy = 195.0 + dy
            xy, cf = _make_coco17_pose(cx, cy, scale=0.82)
            flat = [float(v) for i in range(17) for v in (xy[i, 0], xy[i, 1], cf[i])]
            people.append({"pose_keypoints_2d": flat})
            cv2.circle(fg, (int(cx), int(round(cy - 100))), 26, 1, -1)
            cv2.ellipse(fg, (int(cx), int(round(cy + 18))), (60, 112), 0, 0, 360, 1, -1)
        m = fg > 0
        tex = np.clip(140 + 50 * np.sin(xx * 0.20) * np.cos((yy - 195.0 - dy) * 0.20), 40, 230).astype(np.uint8)
        fr[m] = np.stack([tex[m], np.clip(tex[m] // 2 + 30, 0, 255).astype(np.uint8), tex[m]], axis=-1)
        frames[f] = fr
        masks[f] = fg.astype(np.float32)
        poses.append({"canvas_width": w, "canvas_height": h, "people": people})

    tr = tracker.analyze_video_track(
        frames, fps=24.0, pose_keypoints=poses, person_mask=masks, bg_lock_mode="external_only", analyze_all_people=True
    )
    assert tr.has_eligible_subject is True and tr.shots[0].person_count == 2

    # 1) Track 0 disabled (0 mL), Track 1 active (743.54 mL) -> apex_valid_mask MUST be populated for Track 1!
    r_t1 = warp.warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=400.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr,
        multi_person_mode="all_confirmed_adults",
        per_track_volumes_json=json.dumps({"0": 0.0, "1": 743.54}),
        bg_lock_mode="external_only",
        warp_mode="additive",
        compact_output=True,
    )
    assert r_t1.applied is True
    assert sum(1 for v in r_t1.telemetry["apex_valid_mask"] if v) >= 8
    assert max(abs(v) for v in r_t1.telemetry["rendered_n3_dy_series_px"]) > 1.0
    # Left half (Track 0 = 0 mL) must remain bit-exact unmodified!
    assert np.array_equal(r_t1.images_rgb[:, :, :300], frames[:, :, :300])

    # 2) Track 0 gentle (300 mL) + Track 1 extreme (984.55 mL) -> Track 0 det_j_clamped must NOT inherit Track 1!
    r_mix = warp.warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=400.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr,
        multi_person_mode="all_confirmed_adults",
        per_track_volumes_json=json.dumps({"0": 300.0, "1": 984.55}),
        bg_lock_mode="external_only",
        warp_mode="additive",
        compact_output=True,
    )
    assert r_mix.applied is True
    p_tel = {int(p["track_id"]): p for p in r_mix.telemetry["shots"][0]["persons"]}
    assert p_tel[0]["det_j_clamped"] is False, f"Track 0 (300 mL) inherited Track 1 clamp: {p_tel}"
    assert p_tel[0]["min_det_j"] > 0.50
    assert p_tel[1]["effective_disp_px"] > p_tel[0]["effective_disp_px"]


def test_kinematics_head_turn_resistant_and_yaw_continuous():
    """Front-facing shoulders with turned nose stay front; no 39.4 deg jump across |c_yaw|==0.22."""
    xy_front, cf_front = _make_coco17_pose(360.0, 500.0, scale=1.5, nose_dx=-75.0)
    p_front = PersonPerception(
        bbox_xyxy=(180.0, 200.0, 540.0, 900.0),
        det_score=0.95,
        kpts_xy=xy_front,
        kpts_conf=cf_front,
        source="onnx_yolox_rtmpose",
    )
    k_front = compute_thorax_kinematics(p_front, img_h=1280)
    assert abs(k_front["yaw_deg"]) < 30.0, f"Head turn misclassified front torso as yaw={k_front['yaw_deg']:.1f} deg"

    # Continuity sweep across |c_yaw| = 0.22 (formerly jumped 34.3 -> 73.7 deg!)
    prev_yaw = None
    for sh_half in np.linspace(52.0, 14.0, 25):
        xy_s, cf_s = _make_coco17_pose(300.0, 260.0, scale=1.0, nose_dx=22.0)
        xy_s[5, 0] = 300.0 + float(sh_half)
        xy_s[6, 0] = 300.0 - float(sh_half)
        ps = PersonPerception((180.0, 60.0, 420.0, 480.0), 0.95, xy_s, cf_s, source="onnx_yolox_rtmpose")
        y_deg = compute_thorax_kinematics(ps, img_h=544)["yaw_deg"]
        if prev_yaw is not None:
            assert abs(y_deg - prev_yaw) < 12.0, f"Discontinuous yaw jump: {prev_yaw:.1f} -> {y_deg:.1f}"
        prev_yaw = y_deg


def test_conditions_softness_damping_and_canonical_ref_stability():
    """Verify sports < bra < bikini < none, softness/damping ordering, and 0.000 px REF drift across settings."""
    frames, masks, poses = _make_synthetic_person_clip(n=24, h=384, w=384, hop_amp=16.0)
    tr = tracker.analyze_video_track(frames, fps=24.0, pose_keypoints=poses, person_mask=masks, bg_lock_mode="external_only")

    ref_xy = None
    cond_eff: dict[str, float] = {}
    for cond in ("sports", "bra", "bikini", "none"):
        r = warp.warp_video_self_refine(
            frames,
            fps=24.0,
            volume_ml=743.54,
            condition=cond,
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            track=tr,
            bg_lock_mode="external_only",
            warp_mode="additive",
            compact_output=True,
        )
        assert r.applied is True
        assert r.telemetry["min_det_j"] >= 0.20
        cur_ref_all = [
            (r.telemetry["apex_x_series_px"][fi], r.telemetry["apex_y_series_px"][fi])
            for fi, ok in enumerate(r.telemetry["apex_valid_mask"])
            if ok
        ]
        assert len(cur_ref_all) >= 12
        if ref_xy is None:
            ref_xy = cur_ref_all
        else:
            assert cur_ref_all == ref_xy, f"Canonical REF drifted across frames for condition={cond}"
        cond_eff[cond] = float(r.telemetry["effective_disp_px"])

    assert cond_eff["sports"] < cond_eff["bra"] < cond_eff["bikini"] < cond_eff["none"], f"Condition order broken: {cond_eff}"

    soft_eff = []
    for soft in (1.0, 1.4, 1.8):
        r = warp.warp_video_self_refine(
            frames, fps=24.0, volume_ml=534.21, condition="bra", softness=soft,
            confirm_adult_character=True, confirm_generated_or_cg=True,
            track=tr, bg_lock_mode="external_only", warp_mode="additive", compact_output=True,
        )
        assert r.applied is True and r.telemetry["min_det_j"] >= 0.20
        soft_eff.append(float(r.telemetry["effective_disp_px"]))
    assert soft_eff[0] < soft_eff[1] < soft_eff[2], f"Softness order broken: {soft_eff}"

    damp_eff = []
    for damp in (1.0, 0.6, 0.35):
        r = warp.warp_video_self_refine(
            frames, fps=24.0, volume_ml=534.21, condition="bra", damping=damp,
            confirm_adult_character=True, confirm_generated_or_cg=True,
            track=tr, bg_lock_mode="external_only", warp_mode="additive", compact_output=True,
        )
        assert r.applied is True and r.telemetry["min_det_j"] >= 0.20
        damp_eff.append(float(r.telemetry["effective_disp_px"]))
    assert damp_eff[0] < damp_eff[1] < damp_eff[2], f"Damping order broken: {damp_eff}"


def test_cli_extract_signed_dy_aligns_with_frame_indices_and_no_mask():
    """CLI _extract_signed_dy_series aligns via pixel_field_frame_indices even with bust_mask=None or zero-mask frames."""
    f1 = (np.zeros((16, 16), dtype=np.float32), np.full((16, 16), -8.0, dtype=np.float32))
    f2 = (np.zeros((16, 16), dtype=np.float32), np.full((16, 16), +12.0, dtype=np.float32))
    s = cli._extract_signed_dy_series([f1, f2], None, frame_indices=[2, 5], num_frames=8)
    assert s.shape == (8,)
    assert abs(float(s[2]) - (-8.0)) < 1e-3
    assert abs(float(s[5]) - 12.0) < 1e-3
    assert float(s[0]) == 0.0 and float(s[3]) == 0.0


def test_view_angle_override_honored_on_cached_track():
    """Passing view_angle != 'auto' with a precomputed track applies yaw override without mutating cached track."""
    frames, masks, poses = _make_synthetic_person_clip(n=12)
    tr = tracker.analyze_video_track(frames, fps=24.0, pose_keypoints=poses, person_mask=masks, bg_lock_mode="external_only")
    yaw_before = tr.shots[0].yaw_rad.copy()
    r = warp.warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=534.21,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr,
        view_angle="side_right",
        bg_lock_mode="external_only",
        warp_mode="additive",
        compact_output=True,
    )
    assert r.applied is True
    assert r.telemetry["view_angle"] == "side_right"
    assert np.array_equal(tr.shots[0].yaw_rad, yaw_before)


@pytest.mark.skipif(not HAS_REAL_O1, reason="NATUPY_SMOKE_VIDEO (O1_side) not set")
def test_real_o1_side_shape_first_monotonic_sweep_and_conditions():
    """End-to-end real O1_side check: monotonic 534 < 743 < 984.55 mL, sports < bra < bikini < none,
    real silhouette moves toward pink line, far wall 0/255, outside_mask==0, float64 detJ>=0.20, zero PyTorch."""
    cap = cv2.VideoCapture(SMOKE_VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    fs = []
    for _ in range(48):
        ok, bgr = cap.read()
        if not ok:
            break
        fs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    arr = np.stack(fs, axis=0)
    tr = tracker.analyze_video_track(arr, fps=fps, compact_output=True)
    assert tr.has_eligible_subject is True

    ref_y_seen = None
    eff_by_vol: dict[float, float] = {}
    n3_f10_by_vol: dict[float, float] = {}
    for vol in (534.21, 743.54, 984.55):
        r = warp.warp_video_self_refine(
            arr,
            fps=fps,
            volume_ml=vol,
            condition="none",
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            track=tr,
            warp_mode="additive",
            compact_output=True,
            capture_pixel_fields=True,
        )
        assert r.applied is True
        assert r.telemetry["bg_lock_strategy"] == "unified_3d_svf"
        assert r.telemetry["zero_field_fallback_frames"] == 0
        # Exact float64 4-corner Jacobian check on returned fields
        assert r.pixel_warp_fields is not None and len(r.pixel_warp_fields) > 0
        for dx, dy in r.pixel_warp_fields:
            assert compute_pixel_det_j_min(dx.astype(np.float64), dy.astype(np.float64)) >= 0.20
        # Bit-exact outside bust_mask AND untouched far wall (x >= 590)
        assert int(np.max(np.abs(r.images_rgb.astype(np.int16) - arr.astype(np.int16))[r.bust_mask == 0])) == 0
        assert int(np.max(np.abs(r.images_rgb[:, :, 590:].astype(np.int16) - arr[:, :, 590:].astype(np.int16)))) == 0
        # Canonical REF y identical across volumes
        y10 = r.telemetry["apex_y_series_px"][10]
        if ref_y_seen is None:
            ref_y_seen = y10
        else:
            assert y10 == ref_y_seen
        eff_by_vol[vol] = float(r.telemetry["effective_disp_px"])
        n3_f10_by_vol[vol] = abs(float(r.telemetry["rendered_n3_dy_series_px"][10]))

    assert eff_by_vol[534.21] < eff_by_vol[743.54] < eff_by_vol[984.55], f"Non-monotonic O1 eff: {eff_by_vol}"
    assert n3_f10_by_vol[534.21] < n3_f10_by_vol[743.54] < n3_f10_by_vol[984.55], f"Non-monotonic O1 f10 N3 dY: {n3_f10_by_vol}"

    # Verify real navy bust silhouette moves upward on frame 10 at 743.54 mL (not frozen at 0 px!)
    f10 = arr[10]
    wall_ref = f10[200:350, 620:720].mean(axis=(0, 1))
    r743 = warp.warp_video_self_refine(
        arr, fps=fps, volume_ml=743.54, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr, warp_mode="additive", compact_output=True,
    )
    def _sil_apex_y(img: np.ndarray) -> float:
        d = np.linalg.norm(img.astype(np.float32) - wall_ref[None, None, :], axis=2)
        jm = (d > 40.0) & (img[:, :, 0] < 110)
        xms = [350 + int(np.where(jm[y, 350:620])[0][-1]) if np.any(jm[y, 350:620]) else 0 for y in range(240, 440)]
        mx = max(xms)
        return 240.0 + float(np.mean([i for i, xx in enumerate(xms) if xx >= mx - 2]))

    sil_dy = _sil_apex_y(r743.images_rgb[10]) - _sil_apex_y(f10)
    assert sil_dy <= -6.0, f"Expected real O1_side silhouette to lift cleanly at 743.54 mL, got sil_dy={sil_dy:+.1f} px"
    assert n3_f10_by_vol[743.54] >= 25.0, f"Expected strong rendered N3 dY >= 25 px at 743.54 mL, got {n3_f10_by_vol[743.54]:.2f} px"

    # Verify condition ordering on real O1_side
    c_eff = {}
    for cond in ("sports", "bra", "bikini", "none"):
        rc = warp.warp_video_self_refine(
            arr, fps=fps, volume_ml=743.54, condition=cond,
            confirm_adult_character=True, confirm_generated_or_cg=True,
            track=tr, warp_mode="additive", compact_output=True,
        )
        assert rc.applied is True and rc.telemetry["min_det_j"] >= 0.20
        c_eff[cond] = float(rc.telemetry["effective_disp_px"])
    assert c_eff["sports"] < c_eff["bra"] < c_eff["bikini"] < c_eff["none"], f"O1 condition order broken: {c_eff}"
    assert "torch" not in sys.modules


def test_r6_strict_advisor_requires_temporal_evidence_across_all_tracking_paths():
    """R6 P0: safety_strict=True MUST require non-empty inspected_frames (all paths, independent of retracked)
    and non-empty per-subject inspected_subject_frames for tracked advice, rejecting empty inner sets too."""
    from dataclasses import replace as dc_replace
    from natupy_comfy.advisor import AdvisorResult, ShotAdvice

    n, h, w = 36, 320, 560
    rng = np.random.default_rng(91)
    bg = rng.integers(85, 165, size=(h, w, 3), dtype=np.uint8)
    frames = np.empty((n, h, w, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    poses_2_10: list[dict] = []
    poses_25_35: list[dict] = []
    for f in range(n):
        dy = 14.0 * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))
        cy = 155.0 + dy
        fr = bg.copy()
        fg = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(fg, (140, int(round(cy + 14))), (48, 86), 0, 0, 360, 1, -1)
        m = fg > 0
        tex = np.clip(140 + 55 * np.sin((xx - 140.0) * 0.22) * np.cos((yy - cy) * 0.22), 35, 235).astype(np.uint8)
        fr[m] = np.stack([tex[m], np.clip(tex[m] // 2 + 30, 0, 255).astype(np.uint8), tex[m]], axis=-1)
        frames[f] = fr
        xy, cf = _make_coco17_pose(140.0, cy, scale=0.68)
        flat = [float(v) for i in range(17) for v in (xy[i, 0], xy[i, 1], cf[i])]
        p_entry = [{"pose_keypoints_2d": flat}]
        poses_2_10.append({"canvas_width": w, "canvas_height": h, "people": p_entry if 2 <= f <= 10 else []})
        poses_25_35.append({"canvas_width": w, "canvas_height": h, "people": p_entry if 25 <= f <= 35 else []})

    tr_2_10 = tracker.analyze_video_track(frames, fps=24.0, pose_keypoints=poses_2_10, target_track=0, bg_lock_mode="off")
    tr_25_35 = tracker.analyze_video_track(frames, fps=24.0, pose_keypoints=poses_25_35, target_track=0, bg_lock_mode="off")
    assert tr_2_10.has_eligible_subject and tr_25_35.has_eligible_subject
    anc0 = (0, float(np.median(tr_2_10.shots[0].anchor_x_px[2:11])), float(np.median(tr_2_10.shots[0].anchor_y_px[2:11])))

    # Base strict ShotAdvice for #0 observed on 2..10
    sa_base = ShotAdvice(
        shot_idx=0, start=0, end=n, start_frame=0, end_frame=n,
        person_count=1, inspected_track_ids=(0,), inspected_anchors=(anc0,),
        inspected_frames=(0, 6, 18, 23, 35), inspected_subject_frames=((0, (6,)),),
        available=True, status="OK_SYSTEMONE", allow=True,
    )
    adv_no_temporal = AdvisorResult(
        available=True, status="OK_SYSTEMONE", allow=True, safety_strict=True,
        per_shot={0: dc_replace(sa_base, inspected_frames=(), inspected_subject_frames=())},
    )
    adv_no_subj_frames = AdvisorResult(
        available=True, status="OK_SYSTEMONE", allow=True, safety_strict=True,
        per_shot={0: dc_replace(sa_base, inspected_subject_frames=())},
    )
    adv_empty_inner = AdvisorResult(
        available=True, status="OK_SYSTEMONE", allow=True, safety_strict=True,
        per_shot={0: dc_replace(sa_base, inspected_frames=(0, 6, 35), inspected_subject_frames=((0, ()),))},
    )

    # 1) Fresh analysis (track=None) with missing temporal fields -> FAIL CLOSED
    r_fresh = warp.warp_video_self_refine(
        frames, fps=24.0, volume_ml=650.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=None, pose_keypoints=poses_25_35, target_track=0,
        advisor_result=adv_no_temporal, bg_lock_mode="off", warp_mode="additive", compact_output=True,
    )
    assert r_fresh.applied is False and "ADVISOR_STRICT_COVERAGE_INCOMPLETE" in r_fresh.reason
    assert np.array_equal(r_fresh.images_rgb, frames)

    # 2) Incompatible cached track (1-px width mismatch discarded -> fresh analysis) -> FAIL CLOSED
    tr_bad_w = dc_replace(tr_2_10, width=w - 1)
    r_bad_w = warp.warp_video_self_refine(
        frames, fps=24.0, volume_ml=650.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_bad_w, pose_keypoints=poses_25_35, target_track=0,
        advisor_result=adv_no_temporal, bg_lock_mode="off", warp_mode="additive", compact_output=True,
    )
    assert r_bad_w.applied is False and "ADVISOR_STRICT_COVERAGE_INCOMPLETE" in r_bad_w.reason
    assert np.array_equal(r_bad_w.images_rgb, frames)

    # 3) Separately cached track (retracked=False) with missing temporal fields -> FAIL CLOSED
    r_sep = warp.warp_video_self_refine(
        frames, fps=24.0, volume_ml=650.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_25_35, target_track=0,
        advisor_result=adv_no_temporal, bg_lock_mode="off", warp_mode="additive", compact_output=True,
    )
    assert r_sep.applied is False and "ADVISOR_STRICT_COVERAGE_INCOMPLETE" in r_sep.reason
    assert np.array_equal(r_sep.images_rgb, frames)

    # 4) Forced retrack with inspected_subject_frames stripped (only inspected_frames containing f=35) -> FAIL CLOSED
    tr_force = tracker.analyze_video_track(frames, fps=24.0, pose_keypoints=poses_2_10, target_track=0, bg_lock_mode="off")
    tr_force.shots[0].selected_track = 99
    r_no_sf = warp.warp_video_self_refine(
        frames, fps=24.0, volume_ml=650.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_force, pose_keypoints=poses_25_35, target_track=0,
        advisor_result=adv_no_subj_frames, bg_lock_mode="off", warp_mode="additive", compact_output=True,
    )
    assert r_no_sf.applied is False and "ADVISOR_STRICT_COVERAGE_INCOMPLETE" in r_no_sf.reason
    assert np.array_equal(r_no_sf.images_rgb, frames)

    # 5) Empty inner tuple in inspected_subject_frames -> FAIL CLOSED
    r_empty_in = warp.warp_video_self_refine(
        frames, fps=24.0, volume_ml=650.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_2_10, target_track=0,
        advisor_result=adv_empty_inner, bg_lock_mode="off", warp_mode="additive", compact_output=True,
    )
    assert r_empty_in.applied is False and "ADVISOR_STRICT_COVERAGE_INCOMPLETE" in r_empty_in.reason

    # 6) Positive controls: valid tracked advice AND valid trackless full-frame advice (person_count=0) apply cleanly!
    adv_ok = AdvisorResult(available=True, status="OK_SYSTEMONE", allow=True, safety_strict=True, per_shot={0: sa_base})
    r_ok = warp.warp_video_self_refine(
        frames, fps=24.0, volume_ml=650.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_2_10, target_track=0,
        advisor_result=adv_ok, bg_lock_mode="off", warp_mode="additive", compact_output=True,
    )
    assert r_ok.applied is True

    sa_trackless = ShotAdvice(
        shot_idx=0, start=0, end=n, start_frame=0, end_frame=n,
        person_count=0, inspected_track_ids=(), inspected_anchors=(),
        inspected_frames=(0, 6, 18, 23, 35), inspected_subject_frames=(),
        available=True, status="OK_SYSTEMONE", allow=True,
    )
    adv_tl = AdvisorResult(available=True, status="OK_SYSTEMONE", allow=True, safety_strict=True, per_shot={0: sa_trackless})
    r_tl = warp.warp_video_self_refine(
        frames, fps=24.0, volume_ml=650.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_2_10, target_track=0,
        advisor_result=adv_tl, bg_lock_mode="off", warp_mode="additive", compact_output=True,
    )
    assert r_tl.applied is True


def test_r6_cli_zero_ml_passthrough_ref_matches_active_render_exact_px():
    """R6 P1: CLI _prepare_guide_context 0 mL passthrough REF must match active 743.54 mL render
    to 0.00 px horizontally and vertically (including x_scale, lobe choice, and fractional rounding)."""
    frames, masks, poses = _make_synthetic_person_clip(n=16, h=384, w=384, hop_amp=16.0)
    # Apply subtle -0.102 px vertical pose offset to test half-pixel rounding parity
    poses_frac = []
    for pd in poses:
        p0 = list(pd["people"][0]["pose_keypoints_2d"])
        for i in range(1, len(p0), 3):
            p0[i] = float(p0[i]) - 0.102
        poses_frac.append({"canvas_width": pd["canvas_width"], "canvas_height": pd["canvas_height"], "people": [{"pose_keypoints_2d": p0}]})

    tr = tracker.analyze_video_track(frames, fps=24.0, pose_keypoints=poses_frac, person_mask=masks, bg_lock_mode="external_only")
    r0 = warp.warp_video_self_refine(
        frames, fps=24.0, volume_ml=0.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr, bg_lock_mode="external_only", warp_mode="additive", compact_output=True,
    )
    r743 = warp.warp_video_self_refine(
        frames, fps=24.0, volume_ml=743.54, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr, bg_lock_mode="external_only", warp_mode="additive", compact_output=True,
    )
    assert r0.applied is False and r743.applied is True

    ctx0 = cli._prepare_guide_context(frames, r0, tr, volume_ml=0.0, condition="none", fps=24.0)
    ctx743 = cli._prepare_guide_context(frames, r743, tr, volume_ml=743.54, condition="none", fps=24.0)
    valid = ctx743["apex_valid"]
    assert int(valid.sum()) >= 12
    dx_max = float(np.max(np.abs(ctx0["anchor_x"][valid] - ctx743["anchor_x"][valid])))
    dy_max = float(np.max(np.abs(ctx0["anchor_y"][valid] - ctx743["anchor_y"][valid])))
    assert dx_max == 0.0, f"0 mL vs 743 mL horizontal REF drift: {dx_max:.4f} px"
    assert dy_max == 0.0, f"0 mL vs 743 mL vertical REF drift: {dy_max:.4f} px"
    # Verify integer row parity too!
    rows0 = [int(round(float(v))) for v in ctx0["anchor_y"][valid]]
    rows743 = [int(round(float(v))) for v in ctx743["anchor_y"][valid]]
    assert rows0 == rows743

    # Multi-person (static #0 + moving #1):
    # - Ambiguous 0 mL all_confirmed_adults passthrough suppresses REF (no wrong-subject yellow line)
    # - Explicit target_track=1 matches 0 mL vs 743.54 mL to 0.00 px!
    n2, h2, w2 = 16, 384, 640
    rng2 = np.random.default_rng(109)
    bg2 = rng2.integers(85, 165, size=(h2, w2, 3), dtype=np.uint8)
    frames2 = np.empty((n2, h2, w2, 3), dtype=np.uint8)
    masks2 = np.zeros((n2, h2, w2), dtype=np.float32)
    poses2: list[dict] = []
    yy2, xx2 = np.mgrid[0:h2, 0:w2]
    for f in range(n2):
        dy1 = 15.0 * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))
        fr = bg2.copy()
        fg = np.zeros((h2, w2), dtype=np.uint8)
        people = []
        for cx, dy in ((170.0, 0.0), (470.0, dy1)):
            cy = 195.0 + dy
            xy, cf = _make_coco17_pose(cx, cy, scale=0.82)
            flat = [float(v) for i in range(17) for v in (xy[i, 0], xy[i, 1], cf[i])]
            people.append({"pose_keypoints_2d": flat})
            cv2.circle(fg, (int(cx), int(round(cy - 100))), 26, 1, -1)
            cv2.ellipse(fg, (int(cx), int(round(cy + 18))), (60, 112), 0, 0, 360, 1, -1)
        m = fg > 0
        tex = np.clip(140 + 50 * np.sin(xx2 * 0.20) * np.cos((yy2 - 195.0 - dy1) * 0.20), 40, 230).astype(np.uint8)
        fr[m] = np.stack([tex[m], np.clip(tex[m] // 2 + 30, 0, 255).astype(np.uint8), tex[m]], axis=-1)
        frames2[f] = fr
        masks2[f] = fg.astype(np.float32)
        poses2.append({"canvas_width": w2, "canvas_height": h2, "people": people})

    tr_all2 = tracker.analyze_video_track(
        frames2, fps=24.0, pose_keypoints=poses2, person_mask=masks2, bg_lock_mode="external_only", analyze_all_people=True
    )
    r0_all2 = warp.warp_video_self_refine(
        frames2, fps=24.0, volume_ml=0.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_all2, multi_person_mode="all_confirmed_adults",
        bg_lock_mode="external_only", warp_mode="additive", compact_output=True,
    )
    ctx0_all2 = cli._prepare_guide_context(frames2, r0_all2, tr_all2, volume_ml=0.0, condition="none", fps=24.0)
    assert not bool(np.any(ctx0_all2["apex_valid"])), "Ambiguous multi-person 0 mL passthrough should suppress REF!"

    tr_t1 = tracker.analyze_video_track(
        frames2, fps=24.0, pose_keypoints=poses2, person_mask=masks2, bg_lock_mode="external_only", target_track=1
    )
    r0_t1 = warp.warp_video_self_refine(
        frames2, fps=24.0, volume_ml=0.0, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_t1, target_track=1, bg_lock_mode="external_only", warp_mode="additive", compact_output=True,
    )
    r743_t1 = warp.warp_video_self_refine(
        frames2, fps=24.0, volume_ml=743.54, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_t1, target_track=1, bg_lock_mode="external_only", warp_mode="additive", compact_output=True,
    )
    assert r743_t1.applied is True
    ctx0_t1 = cli._prepare_guide_context(frames2, r0_t1, tr_t1, volume_ml=0.0, condition="none", fps=24.0)
    ctx743_t1 = cli._prepare_guide_context(frames2, r743_t1, tr_t1, volume_ml=743.54, condition="none", fps=24.0)
    v_t1 = ctx743_t1["apex_valid"]
    assert int(v_t1.sum()) >= 12
    assert float(np.max(np.abs(ctx0_t1["anchor_x"][v_t1] - ctx743_t1["anchor_x"][v_t1]))) == 0.0
    assert float(np.max(np.abs(ctx0_t1["anchor_y"][v_t1] - ctx743_t1["anchor_y"][v_t1]))) == 0.0
