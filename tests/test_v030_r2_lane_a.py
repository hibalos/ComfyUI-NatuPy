"""R2 audit regression tests for Lane A (protocol.py, nodes.py, cli.py)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from natupy_comfy import cli
from natupy_comfy.perception.protocol import (
    AlphaROI,
    normalize_external_person_mask,
    person_matte_from_full_mask,
)
from natupy_comfy.physics import simulate_from_activity
from natupy_comfy.temporal.fail_closed import evaluate_matte_health
from natupy_comfy.temporal.pipeline import analyze_video_track
from nodes import NatuPyPhysicsWarpV2V, NatuPyTrackAndAnalyze, _mask_to_numpy


def _coco17_front_person(cx: float = 192.0, cy: float = 190.0, scale: float = 0.85) -> tuple[np.ndarray, np.ndarray]:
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


def _make_pose_clip(
    n: int = 8,
    h: int = 384,
    w: int = 384,
    hop_amp: float = 12.0,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    frames = np.full((n, h, w, 3), 175, dtype=np.uint8)
    masks = np.zeros((n, h, w), dtype=np.float32)
    poses: list[dict] = []
    yy, xx = np.mgrid[0:h, 0:w]
    for f in range(n):
        dy = hop_amp * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))
        cx, cy = 192.0, 190.0 + dy
        xy, cf = _coco17_front_person(cx=cx, cy=cy, scale=0.85)
        flat: list[float] = []
        for i in range(17):
            flat.extend([float(xy[i, 0]), float(xy[i, 1]), float(cf[i])])
        poses.append({"canvas_width": w, "canvas_height": h, "people": [{"pose_keypoints_2d": flat}]})
        fg = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(fg, (int(round(cx)), int(round(cy - 92))), 29, 1, -1)
        cv2.ellipse(fg, (int(round(cx)), int(round(cy + 25))), (58, 106), 0, 0, 360, 1, -1)
        m = fg > 0
        tex = np.clip(140 + 50 * np.sin((xx - cx) * 0.2) * np.cos((yy - cy) * 0.2), 40, 230).astype(np.uint8)
        frames[f][m] = np.stack([tex[m], np.clip(tex[m] // 2 + 40, 0, 255).astype(np.uint8), tex[m]], axis=-1)
        masks[f] = fg.astype(np.float32)
    return frames, masks, poses


def _make_synthetic_video(path: Path, frames: int, h: int = 128, w: int = 160, fps: float = 24.0, gray_val: int | None = None) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    wr = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    assert wr.isOpened()
    try:
        for f in range(frames):
            if gray_val is not None:
                img = np.full((h, w, 3), gray_val, dtype=np.uint8)
            else:
                img = np.full((h, w, 3), (185, 185, 190), dtype=np.uint8)
                dy = int(round(8.0 * math.sin(2.0 * math.pi * 2.0 * (f / fps))))
                cx, cy = w // 2, h // 2 + dy
                cv2.circle(img, (cx, cy - 28), 12, (215, 175, 150), -1)
                cv2.rectangle(img, (cx - 18, cy - 14), (cx + 18, cy + 32), (45, 65, 130), -1)
            wr.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    finally:
        wr.release()


def test_mask_to_numpy_preserves_non_finite_values():
    arr = np.array([[-0.5, 0.25, 1.8, np.inf, -np.inf, np.nan]], dtype=np.float32)
    out = _mask_to_numpy(arr)
    assert out is not None and out.dtype == np.float32
    assert float(out[0, 0]) == 0.0
    assert float(out[0, 1]) == 0.25
    assert float(out[0, 2]) == 1.0
    assert np.isposinf(out[0, 3])
    assert np.isneginf(out[0, 4])
    assert np.isnan(out[0, 5])

    # Float64 overflow into float32 +inf must stay non-finite
    arr64 = np.array([[1e300, -1e300, 0.5]], dtype=np.float64)
    out64 = _mask_to_numpy(arr64)
    assert out64 is not None and out64.dtype == np.float32
    assert np.isposinf(out64[0, 0])
    assert np.isneginf(out64[0, 1])
    assert float(out64[0, 2]) == 0.5

    # Torch tensor path (when torch is installed)
    try:
        import torch  # type: ignore

        t = torch.tensor([[-1.0, 0.5, 2.0, float("inf"), float("-inf"), float("nan")]], dtype=torch.float32)
        tout = _mask_to_numpy(t)
        assert tout is not None and tout.dtype == np.float32
        assert float(tout[0, 0]) == 0.0 and float(tout[0, 1]) == 0.5 and float(tout[0, 2]) == 1.0
        assert np.isposinf(tout[0, 3]) and np.isneginf(tout[0, 4]) and np.isnan(tout[0, 5])
    except ImportError:
        pass


@pytest.mark.parametrize("bad_val", [np.inf, -np.inf, np.nan])
def test_nodes_reject_non_finite_replacement_masks_and_ignore_when_bg_lock_off(bad_val: float):
    frames_u8, masks, poses = _make_pose_clip(n=8, h=384, w=384)
    frames_f32 = frames_u8.astype(np.float32) * np.float32(1.0 / 255.0)
    sim = simulate_from_activity(
        volume_ml=600.0, condition="none", activity="jump_rope", frames=8, fps=24.0, confirm_adult_character=True
    )

    bad_mask = masks.copy()
    bad_mask[0, 180, 192] = np.float32(bad_val)

    node_warp = NatuPyPhysicsWarpV2V()
    # 1. Video path (b=8): must reject non-finite replacement mask with SKIPPED_MATTE_COLLAPSE
    tr_vid = analyze_video_track(frames_u8, fps=24.0, pose_keypoints=poses, person_mask=masks, bg_lock_mode="external_only")
    out_v, _, _, applied_v, reason_v, _, _, _ = node_warp.warp(
        images=frames_f32,
        fps=24.0,
        volume_ml=600.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_vid,
        pose_keypoints=poses,
        person_mask=bad_mask,
        bg_lock_mode="external_only",
    )
    assert applied_v is False
    assert "SKIPPED_MATTE_COLLAPSE" in reason_v
    assert np.array_equal(np.asarray(out_v), frames_f32)

    # 2. Still path (b=1): must reject non-finite replacement mask with SKIPPED_MATTE_COLLAPSE
    tr_still = analyze_video_track(frames_u8[:1], fps=24.0, pose_keypoints=poses[:1], person_mask=masks[:1], bg_lock_mode="external_only")
    out_s, _, _, applied_s, reason_s, _, _, _ = node_warp.warp(
        images=frames_f32[:1],
        fps=24.0,
        volume_ml=600.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        motion_override=sim,
        track=tr_still,
        pose_keypoints=poses[:1],
        person_mask=bad_mask[:1],
        bg_lock_mode="external_only",
    )
    assert applied_s is False
    assert "SKIPPED_MATTE_COLLAPSE" in reason_s
    assert np.array_equal(np.asarray(out_s), frames_f32[:1])

    # 3. bg_lock_mode="off": must ignore non-finite person_mask on both video and still paths!
    _, _, _, applied_v_off, _, _, _, _ = node_warp.warp(
        images=frames_f32,
        fps=24.0,
        volume_ml=600.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints=poses,
        person_mask=bad_mask,
        bg_lock_mode="off",
        warp_mode="additive",
    )
    assert applied_v_off is True

    _, _, _, applied_s_off, _, _, _, _ = node_warp.warp(
        images=frames_f32[:1],
        fps=24.0,
        volume_ml=600.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        motion_override=sim,
        pose_keypoints=poses[:1],
        person_mask=bad_mask[:1],
        bg_lock_mode="off",
    )
    assert applied_s_off is True

    # 4. NatuPyTrackAndAnalyze node: bg_lock_mode="off" ignores non-finite person_mask
    node_trk = NatuPyTrackAndAnalyze()
    tr_off, _, _, ok_off, _ = node_trk.analyze(
        images=frames_f32,
        fps=24.0,
        pose_keypoints=poses,
        person_mask=bad_mask,
        bg_lock_mode="off",
    )
    assert ok_off is True and tr_off.has_eligible_subject is True


@pytest.mark.parametrize("bad_val", [np.inf, -np.inf, np.nan])
def test_protocol_preserves_non_finite_with_and_without_resize(bad_val: float):
    # AlphaROI.__post_init__ must not clip ±inf to [0, 1]
    roi = AlphaROI(0, 0, 4, 4, np.array([[-0.2, 0.5, 1.5, bad_val]] * 4, dtype=np.float32))
    assert float(roi.mask_f32[0, 0]) == 0.0
    assert float(roi.mask_f32[0, 1]) == 0.5
    assert float(roi.mask_f32[0, 2]) == 1.0
    assert not np.isfinite(roi.mask_f32[0, 3])
    ok_r, reason_r, _ = evaluate_matte_health(roi)
    assert not ok_r and reason_r == "matte_non_finite"

    # normalize_external_person_mask: same size
    m_same = np.full((3, 32, 32), 0.8, dtype=np.float32)
    m_same[1, 10, 12] = np.float32(bad_val)
    out_same = normalize_external_person_mask(m_same, 3, 32, 32)
    assert out_same is not None
    assert not np.isfinite(out_same[1, 10, 12])
    assert bool(np.all(np.isfinite(out_same[0]))) and bool(np.all(np.isfinite(out_same[2])))

    # normalize_external_person_mask: upscale (64x64 -> 256x256)
    m_up = np.full((2, 64, 64), 0.8, dtype=np.float32)
    m_up[0, 30, 30] = np.float32(bad_val)
    out_up = normalize_external_person_mask(m_up, 2, 256, 256)
    assert out_up is not None and out_up.shape == (2, 256, 256)
    assert not bool(np.all(np.isfinite(out_up[0])))
    assert bool(np.any(np.isnan(out_up[0])))
    assert bool(np.all(np.isfinite(out_up[1])))

    # normalize_external_person_mask: aggressive downsample (512x512 -> 32x32) with 1px non-finite pixel
    m_dn = np.full((1, 512, 512), 0.8, dtype=np.float32)
    m_dn[0, 17, 23] = np.float32(bad_val)
    out_dn = normalize_external_person_mask(m_dn, 4, 32, 32)
    assert out_dn is not None and out_dn.shape == (4, 32, 32)
    for t in range(4):
        assert bool(np.any(np.isnan(out_dn[t])))

    # person_matte_from_full_mask: resized (max_side=64), native res, and non-finite OUTSIDE bbox crop
    full = np.ones((512, 512), dtype=np.float32)
    full[0, 0] = np.float32(bad_val)  # Outside bbox crop!
    roi_out = person_matte_from_full_mask(full, (150.0, 150.0, 362.0, 362.0), max_side=64)
    assert roi_out is not None
    assert not bool(np.all(np.isfinite(roi_out.mask_f32)))
    assert evaluate_matte_health(roi_out)[:2] == (False, "matte_non_finite")

    full_in = np.ones((512, 512), dtype=np.float32)
    full_in[256, 256] = np.float32(bad_val)
    roi_in_rs = person_matte_from_full_mask(full_in, (100.0, 100.0, 412.0, 412.0), max_side=64)
    assert roi_in_rs is not None and bool(np.any(np.isnan(roi_in_rs.mask_f32)))
    assert evaluate_matte_health(roi_in_rs)[:2] == (False, "matte_non_finite")

    roi_in_ext = person_matte_from_full_mask(
        full_in, (100.0, 100.0, 412.0, 412.0), max_side=64, is_external=True, preserve_native_res=True
    )
    assert roi_in_ext is not None and not np.isfinite(roi_in_ext.mask_f32[256 - roi_in_ext.y0, 256 - roi_in_ext.x0])
    assert evaluate_matte_health(roi_in_ext)[:2] == (False, "matte_non_finite")


def test_protocol_finite_huge_float_clips_without_resize_overflow_and_f64_overflow_fails():
    huge_f32 = np.full((1, 32, 32), np.float32(3e38), dtype=np.float32)
    out_huge = normalize_external_person_mask(huge_f32, 1, 64, 64)
    assert out_huge is not None and bool(np.all(np.isfinite(out_huge)))
    assert float(out_huge.min()) == 1.0 and float(out_huge.max()) == 1.0

    over_f64 = np.full((1, 32, 32), 0.8, dtype=np.float64)
    over_f64[0, 5, 5] = 1e300
    out_over = normalize_external_person_mask(over_f64, 1, 64, 64)
    assert out_over is not None and bool(np.any(np.isnan(out_over)))

    full_f64 = np.ones((256, 256), dtype=np.float64)
    full_f64[128, 128] = 1e300
    roi_over = person_matte_from_full_mask(full_f64, (64.0, 64.0, 192.0, 192.0), max_side=64)
    assert roi_over is not None and evaluate_matte_health(roi_over)[:2] == (False, "matte_non_finite")


@pytest.mark.parametrize("bad_val", [np.inf, -np.inf])
@pytest.mark.parametrize("mask_hw", [(96, 96), (384, 384), (512, 512)])
def test_analyze_video_track_fails_closed_on_inf_person_mask_even_when_resized(
    bad_val: float, mask_hw: tuple[int, int]
):
    frames_u8, masks_384, poses = _make_pose_clip(n=6, h=384, w=384)
    mh, mw = mask_hw
    if (mh, mw) != (384, 384):
        pm = np.stack([cv2.resize(masks_384[t], (mw, mh), interpolation=cv2.INTER_LINEAR) for t in range(6)], axis=0)
    else:
        pm = masks_384.copy()
    pm[:, mh // 2, mw // 2] = np.float32(bad_val)

    tr = analyze_video_track(frames_u8, fps=24.0, pose_keypoints=poses, person_mask=pm, bg_lock_mode="external_only")
    shot = tr.shots[0]
    assert bool(np.all(shot.matte_collapse_flags))
    assert shot.fail_closed_reasons == ["matte_non_finite"] * 6
    assert float(shot.w_track.max()) == 0.0
    for matte_t in shot.person_mattes:
        assert matte_t is not None
        assert evaluate_matte_health(matte_t)[:2] == (False, "matte_non_finite")

    # Also verify downstream warp_video_self_refine rejects the non-finite mask end-to-end
    from natupy_comfy.warp.pipeline import warp_video_self_refine

    res_w = warp_video_self_refine(
        frames_u8,
        fps=24.0,
        volume_ml=600.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr,
        person_mask=pm,
        bg_lock_mode="external_only",
        compact_output=True,
    )
    assert res_w.applied is False
    assert "SKIPPED_MATTE_COLLAPSE" in res_w.reason
    assert np.array_equal(res_w.images_rgb, frames_u8)


def test_cli_bg_lock_off_skips_missing_person_mask_still_protects_collision(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    src = tmp_path / "clip.mp4"
    _make_synthetic_video(src, frames=10)
    missing_pm = tmp_path / "does_not_exist_person_mask.mp4"
    out_mp4 = tmp_path / "out.mp4"

    # Inspect with --bg-lock-mode off and nonexistent --person-mask must succeed
    rc_i = cli.main(
        [
            str(src),
            "--inspect",
            "--roi-mode",
            "manual",
            "--bg-lock-mode",
            "off",
            "--person-mask",
            str(missing_pm),
            "--print-json",
        ]
    )
    assert rc_i == 0
    assert json.loads(capsys.readouterr().out)["mode"] == "inspect"

    # Warp with --bg-lock-mode off and nonexistent --person-mask must succeed
    rc_w = cli.main(
        [
            str(src),
            "-o",
            str(out_mp4),
            "--roi-mode",
            "manual",
            "--view-angle",
            "side_right",
            "--bg-lock-mode",
            "off",
            "--person-mask",
            str(missing_pm),
            "--volume",
            "400",
            "--condition",
            "none",
            "--warp-mode",
            "additive",
            "--confirm-adult",
            "--confirm-cg",
            "--print-json",
        ]
    )
    assert rc_w == 0
    assert json.loads(capsys.readouterr().out)["applied"] is True
    assert out_mp4.is_file()

    # Collision protection MUST still refuse overwriting --person-mask even with --bg-lock-mode off!
    existing_pm = tmp_path / "keep_me.mp4"
    _make_synthetic_video(existing_pm, frames=2, gray_val=200)
    orig_bytes = existing_pm.read_bytes()
    rc_col = cli.main(
        [
            str(src),
            "-o",
            str(existing_pm),
            "--roi-mode",
            "manual",
            "--bg-lock-mode",
            "off",
            "--person-mask",
            str(existing_pm),
            "--confirm-adult",
            "--confirm-cg",
        ]
    )
    assert rc_col == 2
    assert existing_pm.read_bytes() == orig_bytes


def test_cli_mask_length_validation_and_no_abbrev(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    src_10 = tmp_path / "clip10.mp4"
    _make_synthetic_video(src_10, frames=10)
    mask_2 = tmp_path / "mask2.mp4"
    _make_synthetic_video(mask_2, frames=2, gray_val=255)
    mask_1 = tmp_path / "mask1.mp4"
    _make_synthetic_video(mask_1, frames=1, gray_val=255)
    mask_10 = tmp_path / "mask10.mp4"
    _make_synthetic_video(mask_10, frames=10, gray_val=255)
    mask_12 = tmp_path / "mask12.mp4"
    _make_synthetic_video(mask_12, frames=12, gray_val=255)
    mask_png = tmp_path / "mask.png"
    assert cv2.imwrite(str(mask_png), np.full((128, 160), 255, dtype=np.uint8))

    # Mismatched 2-frame --person-mask and --occlusion-mask on 10-frame clip MUST exit 2 (no silent padding!)
    assert cli.main([str(src_10), "--inspect", "--roi-mode", "manual", "--person-mask", str(mask_2)]) == 2
    assert cli.main([str(src_10), "--inspect", "--roi-mode", "manual", "--occlusion-mask", str(mask_2)]) == 2

    # Untrimmed 10-frame clip with 12-frame mask video MUST exit 2
    assert cli.main([str(src_10), "--inspect", "--roi-mode", "manual", "--person-mask", str(mask_12)]) == 2
    assert cli.main([str(src_10), "--inspect", "--roi-mode", "manual", "--occlusion-mask", str(mask_12)]) == 2

    # Singleton 1-frame mask video, single PNG image, and exact 10-frame mask video all succeed
    assert cli.main([str(src_10), "--inspect", "--roi-mode", "manual", "--person-mask", str(mask_1)]) == 0
    assert cli.main([str(src_10), "--inspect", "--roi-mode", "manual", "--person-mask", str(mask_png)]) == 0
    assert cli.main([str(src_10), "--inspect", "--roi-mode", "manual", "--person-mask", str(mask_10)]) == 0

    # Trimmed slice [2:7] (5 frames) with 10-frame mask video succeeds; [7:12] (short clip / 10-frame mask has only 3 left) fails!
    assert (
        cli.main(
            [
                str(src_10),
                "--inspect",
                "--roi-mode",
                "manual",
                "--start-frame",
                "2",
                "--end-frame",
                "7",
                "--person-mask",
                str(mask_10),
            ]
        )
        == 0
    )
    src_12 = tmp_path / "clip12.mp4"
    _make_synthetic_video(src_12, frames=12)
    assert (
        cli.main(
            [
                str(src_12),
                "--inspect",
                "--roi-mode",
                "manual",
                "--start-frame",
                "7",
                "--end-frame",
                "12",
                "--person-mask",
                str(mask_10),
            ]
        )
        == 2
    )

    # allow_abbrev=False: --mode additive MUST exit 2 instead of silently setting --model-dir additive!
    with pytest.raises(SystemExit) as exc_info:
        cli.main([str(src_10), "--inspect", "--mode", "additive"])
    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert "unrecognized arguments" in err and "--mode" in err
