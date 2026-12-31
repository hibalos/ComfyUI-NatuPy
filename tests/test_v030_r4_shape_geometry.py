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
    """P0: still_image_canvas must strictly preserve out == orig outside bust_mask for thorax_scale 0.0 and 0.72."""
    frames, masks, poses = _make_synthetic_person_clip(n=1, h=384, w=384)
    ref_f32 = frames.astype(np.float32) / 255.0
    sim = simulate_from_activity(743.54, "none", "jump_rope", 12, 24.0, confirm_adult_character=True)

    for th_sc in (0.0, 0.72):
        res = warp_still_image_canvas(
            ref_f32,
            sim,
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            pose_keypoints=poses,
            person_mask=masks,
            bg_lock_mode="external_only",
            thorax_scale=th_sc,
        )
        assert res.applied is True
        assert res.telemetry["min_det_j"] >= 0.20
        for f in range(res.images_rgb.shape[0]):
            outside = res.bust_mask[f] <= 1e-6
            assert outside.sum() > 1000
            max_out_diff = float(np.max(np.abs(res.images_rgb[f] - ref_f32[0])[outside]))
            assert max_out_diff == 0.0, f"thorax_scale={th_sc} f={f}: outside_mask diff={max_out_diff}"
        if th_sc == 0.0:
            bg_ext = masks[0] <= 0.0
            for f in range(res.images_rgb.shape[0]):
                assert float(np.max(np.abs(res.images_rgb[f] - ref_f32[0])[bg_ext])) == 0.0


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
        cur_ref = (r.telemetry["apex_x_series_px"][10], r.telemetry["apex_y_series_px"][10])
        if ref_xy is None:
            ref_xy = cur_ref
        else:
            assert cur_ref == ref_xy, f"Canonical REF drifted for condition={cond}: {cur_ref} != {ref_xy}"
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
    for _ in range(32):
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
    n3_by_vol: dict[float, float] = {}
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
        assert r.telemetry["bg_lock_strategy"] == "silhouette_plate"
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
        n3_by_vol[vol] = float(max(abs(v) for v in r.telemetry["rendered_n3_dy_series_px"]))

    assert eff_by_vol[534.21] < eff_by_vol[743.54] < eff_by_vol[984.55], f"Non-monotonic O1 eff: {eff_by_vol}"
    assert n3_by_vol[534.21] < n3_by_vol[743.54] < n3_by_vol[984.55], f"Non-monotonic O1 N3 dY: {n3_by_vol}"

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
    assert sil_dy < -18.0, f"Expected real O1_side silhouette to lift sharply at 743.54 mL, got sil_dy={sil_dy:+.1f} px"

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
