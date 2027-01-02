"""Comprehensive v0.3.0 tests: 4-layer architecture, model registry, zero-DL passthrough, 6 fail-closed triggers, multi-shot advisor, AlphaROI bg_lock, and legacy deletion audit."""

from __future__ import annotations

import io
import json
import math
import pathlib
import stat
import sys
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
import threading

import cv2
import numpy as np
import pytest

import natupy_comfy
from natupy_comfy import advisor as adv_mod
from natupy_comfy.perception import (
    MODEL_MANIFEST,
    AlphaROI,
    FramePerception,
    ModelUnavailableError,
    PersonPerception,
    ensure_model,
    extract_pose_per_frame_coco17,
    resolve_model_dir,
    safe_extract_onnx_from_zip,
    verify_model_file,
)
from natupy_comfy.perception.model_registry import _validate_https_url, compute_sha256
from natupy_comfy.physics import simulate_from_activity
from natupy_comfy.temporal import (
    compute_fail_closed_w_track,
    compute_thorax_kinematics,
    detect_ambiguous_crossing,
    evaluate_matte_health,
    filter_persistent_tracklets,
    match_tracklets,
)
from natupy_comfy.temporal.tracklet import PersonObs
from natupy_comfy.tracker import analyze_video_track
from natupy_comfy.warp import (
    compute_bg_lock_from_alpha_roi,
    warp_still_image_canvas,
    warp_video_self_refine,
)


def _coco17_front_person(cx: float = 192.0, cy: float = 180.0, scale: float = 1.0, *, sh_conf: float = 0.9, hip_y: float | None = None, elbow_rise: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Build realistic front-facing COCO-17 keypoints (anatomical left shoulder on image RIGHT)."""
    xy = np.zeros((17, 2), dtype=np.float32)
    cf = np.full(17, sh_conf, dtype=np.float32)
    sh_y = cy - 50.0 * scale
    hy = (cy + 110.0 * scale) if hip_y is None else float(hip_y)
    xy[0] = [cx, cy - 110.0 * scale]          # nose
    xy[1] = [cx + 12.0 * scale, cy - 120.0 * scale]  # l_eye
    xy[2] = [cx - 12.0 * scale, cy - 120.0 * scale]  # r_eye
    xy[3] = [cx + 24.0 * scale, cy - 115.0 * scale]  # l_ear
    xy[4] = [cx - 24.0 * scale, cy - 115.0 * scale]  # r_ear
    xy[5] = [cx + 55.0 * scale, sh_y]         # l_sh (image right for front view)
    xy[6] = [cx - 55.0 * scale, sh_y]         # r_sh (image left for front view)
    xy[7] = [cx + 75.0 * scale, sh_y + 60.0 * scale - elbow_rise]  # l_elb
    xy[8] = [cx - 75.0 * scale, sh_y + 60.0 * scale - elbow_rise]  # r_elb
    xy[9] = [cx + 80.0 * scale, sh_y + 120.0 * scale - elbow_rise] # l_wri
    xy[10] = [cx - 80.0 * scale, sh_y + 120.0 * scale - elbow_rise]# r_wri
    xy[11] = [cx + 40.0 * scale, hy]          # l_hip
    xy[12] = [cx - 40.0 * scale, hy]          # r_hip
    xy[13] = [cx + 40.0 * scale, hy + 80.0 * scale]
    xy[14] = [cx - 40.0 * scale, hy + 80.0 * scale]
    xy[15] = [cx + 40.0 * scale, hy + 150.0 * scale]
    xy[16] = [cx - 40.0 * scale, hy + 150.0 * scale]
    return xy, cf


def _make_pose_json_coco17(n_frames: int, w: int = 384, h: int = 384, cx: float = 192.0, cy_base: float = 190.0, hop_amp: float = 12.0, *, shot_split: int | None = None, cx_b: float = 192.0) -> list[dict]:
    frames = []
    for f in range(n_frames):
        dy = hop_amp * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))
        use_cx = cx_b if (shot_split is not None and f >= shot_split) else cx
        xy, cf = _coco17_front_person(cx=use_cx, cy=cy_base + dy, scale=0.85)
        flat: list[float] = []
        for i in range(17):
            flat.extend([float(xy[i, 0]), float(xy[i, 1]), float(cf[i])])
        frames.append({"canvas_width": w, "canvas_height": h, "people": [{"pose_keypoints_2d": flat}]})
    return frames


def _make_hopping_person_clip(n: int = 24, h: int = 384, w: int = 384, hop_amp: float = 12.0) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic textured hopping avatar + exact ground-truth person mask."""
    frames = np.zeros((n, h, w, 3), dtype=np.uint8)
    masks = np.zeros((n, h, w), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    bg[..., 0] = (190 + 18 * np.sin(xx * 0.08)).astype(np.uint8)
    bg[..., 1] = (165 + 18 * np.cos(yy * 0.08)).astype(np.uint8)
    bg[..., 2] = (140 + 12 * np.sin((xx + yy) * 0.06)).astype(np.uint8)
    for f in range(n):
        im = bg.copy()
        m = np.zeros((h, w), dtype=np.uint8)
        dy = int(round(hop_amp * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))))
        cx, cy = w // 2, h // 2 + dy
        cv2.circle(im, (cx, cy - 92), 28, (220, 180, 155), -1)
        cv2.circle(m, (cx, cy - 92), 28, 255, -1)
        cv2.rectangle(im, (cx - 52, cy - 58), (cx + 52, cy + 100), (40, 75, 130), -1)
        cv2.rectangle(m, (cx - 52, cy - 58), (cx + 52, cy + 100), 255, -1)
        # Add chest texture stripes for clear warp observability
        for sy in range(cy - 35, cy + 55, 12):
            cv2.line(im, (cx - 48, sy), (cx + 48, sy), (225, 230, 240), 3)
        frames[f] = im
        masks[f] = (m > 0).astype(np.float32)
    return frames, masks


def test_version_and_legacy_deletion_audit():
    assert natupy_comfy.__version__ == "0.4.2"
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    pkg_dir = repo_root / "natupy_comfy"
    assert not (pkg_dir / "data" / "lbpcascade_animeface.xml").exists()
    assert not (pkg_dir / "data").exists()
    assert not (pkg_dir / "warp.py").exists()

    banned = ("CascadeClassifier", "HOGDescriptor", "grabCut", "lbpcascade_animeface", "_skin_mask_ycrcb")
    for py_file in pkg_dir.rglob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        for token in banned:
            assert token not in src, f"Forbidden legacy token {token!r} found in {py_file}"


def test_model_registry_resolution_sha256_zipslip_https_and_offline(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    # Resolution priority
    explicit = tmp_path / "explicit"
    env_dir = tmp_path / "env_dir"
    xdg_dir = tmp_path / "xdg"
    monkeypatch.setenv("NATUPY_MODEL_DIR", str(env_dir))
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_dir))
    assert resolve_model_dir(explicit) == explicit.resolve()
    assert resolve_model_dir(None) == env_dir.resolve()
    monkeypatch.delenv("NATUPY_MODEL_DIR")
    assert resolve_model_dir(None) == (xdg_dir / "natupy" / "models").resolve()

    # HTTPS-only validation
    with pytest.raises(ModelUnavailableError):
        _validate_https_url("http://example.com/model.onnx")
    with pytest.raises(ModelUnavailableError):
        _validate_https_url("https://user:pass@example.com/model.onnx")
    _validate_https_url("https://huggingface.co/example/model.onnx")

    # Corrupted cache rejected & offline mode fails closed without touching network!
    spec = MODEL_MANIFEST["pphumanseg_v2_lite"]
    cache = tmp_path / "cache"
    cache.mkdir()
    bad_file = cache / spec.filename
    bad_file.write_bytes(b"corrupted bytes")
    ok, reason = verify_model_file(bad_file, spec)
    assert not ok and "sha256_mismatch" in reason

    monkeypatch.setenv("NATUPY_OFFLINE", "1")
    with pytest.raises(ModelUnavailableError) as exc_info:
        ensure_model("pphumanseg_v2_lite", model_dir=cache)
    msg = str(exc_info.value)
    assert str(bad_file) in msg
    assert spec.urls[0] in msg
    assert spec.sha256 in msg

    # Zip-slip traversal & symlink rejection
    dst = tmp_path / "extracted.onnx"
    zip_slip = tmp_path / "slip.zip"
    with zipfile.ZipFile(zip_slip, "w") as zf:
        zf.writestr("../escape.onnx", b"evil")
    with pytest.raises(ModelUnavailableError, match="zip-slip"):
        safe_extract_onnx_from_zip(zip_slip, dst, spec)

    zip_abs = tmp_path / "abs.zip"
    with zipfile.ZipFile(zip_abs, "w") as zf:
        zf.writestr("/etc/evil.onnx", b"evil")
    with pytest.raises(ModelUnavailableError, match="unsafe zip"):
        safe_extract_onnx_from_zip(zip_abs, dst, spec)

    zip_sym = tmp_path / "sym.zip"
    with zipfile.ZipFile(zip_sym, "w") as zf:
        zi = zipfile.ZipInfo("link.onnx")
        zi.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(zi, "/etc/passwd")
    with pytest.raises(ModelUnavailableError, match="symlink"):
        safe_extract_onnx_from_zip(zip_sym, dst, spec)

    # Valid zip member matching spec SHA-256 extracts atomically
    fake_payload = b"valid-onnx-bytes"
    fake_sha = compute_sha256((tmp_path / "tmp_ok").with_suffix(".bin")) if False else __import__("hashlib").sha256(fake_payload).hexdigest()
    from natupy_comfy.perception.model_registry import ModelSpec
    fake_spec = ModelSpec(
        key="test",
        filename="ok.onnx",
        sha256=fake_sha,
        expected_bytes=len(fake_payload),
        license_id="Apache-2.0",
        urls=("https://example.com/ok.zip",),
        archive_type="zip",
    )
    zip_ok = tmp_path / "ok.zip"
    with zipfile.ZipFile(zip_ok, "w") as zf:
        zf.writestr("sub/end2end.onnx", fake_payload)
    safe_extract_onnx_from_zip(zip_ok, dst, fake_spec)
    assert dst.read_bytes() == fake_payload


def test_external_passthrough_strict_zero_ort_import_and_zero_download(monkeypatch: pytest.MonkeyPatch):
    # Hard-block onnxruntime import AND network!
    orig_ort = sys.modules.pop("onnxruntime", None)
    monkeypatch.setitem(sys.modules, "onnxruntime", None)  # type: ignore[arg-type]

    def _forbid_net(*a, **k):
        raise AssertionError("Network must NEVER be touched in external passthrough mode!")

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", _forbid_net)

    try:
        frames_u8, pmask_f32 = _make_hopping_person_clip(n=24, h=384, w=384, hop_amp=14.0)
        pose_json = json.dumps(_make_pose_json_coco17(24, w=384, h=384, hop_amp=14.0))

        # 1) External COCO-17 pose + external float32 person_mask
        tr = analyze_video_track(frames_u8, fps=24.0, pose_keypoints_json=pose_json, person_mask=pmask_f32)
        assert tr.has_eligible_subject is True
        assert tr.shots[0].detection_method == "openpose_keypoints"
        assert tr.shots[0].matte_active is True

        wr = warp_video_self_refine(
            frames_u8,
            fps=24.0,
            volume_ml=500.0,
            condition="none",
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            track=tr,
            warp_mode="additive",
            compact_output=True,
        )
        assert wr.applied is True
        assert wr.telemetry["bg_lock_applied"] is True
        assert wr.telemetry["min_det_j"] >= 0.20

        # Background outside person_mask stays strictly untouched!
        outside = (pmask_f32 == 0.0) & (wr.bust_mask == 0)
        assert outside.sum() > 1000
        assert int(np.max(np.abs(wr.images_rgb.astype(np.int16) - frames_u8.astype(np.int16))[outside])) == 0

        # 2) External bool and uint8 person_mask + bg_lock_mode="external_only" / "off" with zero ORT
        tr_off = analyze_video_track(frames_u8, fps=24.0, pose_keypoints_json=pose_json, bg_lock_mode="off")
        assert tr_off.has_eligible_subject is True
        tr_ext = analyze_video_track(frames_u8, fps=24.0, pose_keypoints_json=pose_json, bg_lock_mode="external_only")
        assert tr_ext.has_eligible_subject is True
        tr_bool = analyze_video_track(frames_u8, fps=24.0, pose_keypoints_json=pose_json, person_mask=(pmask_f32 > 0.5))
        assert tr_bool.has_eligible_subject is True
        tr_u8 = analyze_video_track(frames_u8, fps=24.0, pose_keypoints_json=pose_json, person_mask=(pmask_f32 * 255).astype(np.uint8))
        assert tr_u8.has_eligible_subject is True

        # 3) Still-image canvas with external person_mask (zero GrabCut, zero ORT)
        sim = simulate_from_activity(400.0, "none", "jump_rope", 12, 24.0, confirm_adult_character=True)
        swr = warp_still_image_canvas(
            frames_u8[:1].astype(np.float32) / 255.0,
            sim,
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            pose_keypoints_json=json.dumps(_make_pose_json_coco17(1, w=384, h=384, hop_amp=0.0)[0]),
            person_mask=pmask_f32[:1],
        )
        assert swr.applied is True
        assert swr.telemetry["still_matte_source"] == "external_person_mask"

        # 4) Verify Body-25 and WholeBody-133 keypoint parsing into COCO-17
        b25 = [0.0] * (25 * 3)
        for idx, (x, y, c) in {0: (192, 80, 0.9), 1: (192, 125, 0.9), 2: (140, 130, 0.9), 5: (244, 130, 0.9), 9: (155, 270, 0.9), 12: (229, 270, 0.9)}.items():
            b25[3 * idx : 3 * idx + 3] = [float(x), float(y), float(c)]
        ok_b25, _, ppl_b25, err_b25 = extract_pose_per_frame_coco17({"canvas_width": 384, "canvas_height": 384, "people": [{"pose_keypoints_2d": b25}]}, "", 1, 384, 384)
        assert ok_b25 and err_b25 is None and len(ppl_b25[0]) == 1 and ppl_b25[0][0].kpts_xy.shape == (17, 2)

        wb133 = [0.0] * (133 * 3)
        xy17, cf17 = _coco17_front_person()
        for i in range(17):
            wb133[3 * i : 3 * i + 3] = [float(xy17[i, 0]), float(xy17[i, 1]), float(cf17[i])]
        ok_wb, _, ppl_wb, err_wb = extract_pose_per_frame_coco17({"canvas_width": 384, "canvas_height": 384, "people": [{"pose_keypoints_2d": wb133}]}, "", 1, 384, 384)
        assert ok_wb and err_wb is None and len(ppl_wb[0]) == 1
    finally:
        if orig_ort is not None:
            sys.modules["onnxruntime"] = orig_ort
        else:
            sys.modules.pop("onnxruntime", None)


def test_fail_closed_all_six_triggers_and_asymmetric_ramp():
    n = 16
    # Helper to construct clean obs list
    def _clean_obs(t: int, *, ax: float = 200.0, ay: float = 200.0, ppm: float = 0.5, sh_c: float = 0.9, hip_y: float | None = None, elbow_rise: float = 0.0) -> PersonObs:
        xy, cf = _coco17_front_person(cx=ax, cy=ay, scale=1.0, sh_conf=sh_c, hip_y=hip_y, elbow_rise=elbow_rise)
        return PersonObs(
            frame_idx=t,
            bbox=(ax - 80, ay - 140, ax + 80, ay + 160),
            torso_xy=(ax, ay),
            anchor_type="thorax_midline",
            px_per_mm=ppm,
            yaw_rad=0.0,
            confidence=0.9,
            kpts_xy=xy,
            kpts_conf=cf,
            method="onnx_yolox_rtmpose",
        )

    # Asymmetric ramp exact check: 4f down (1.0 -> 0.75 -> 0.50 -> 0.25 -> 0.0), clean_streak>=2 before 6f up
    obs_ramp = [_clean_obs(t) for t in range(n)]
    for t in (1, 2, 3, 4):
        obs_ramp[t].kpts_conf[5] = 0.10  # frontal missing shoulder -> raw 0.0
    ax_a = np.full(n, 200.0)
    ay_a = np.full(n, 200.0)
    ppm_a = np.full(n, 0.5)
    yaw_a = np.zeros(n)
    wt, _, _, reasons = compute_fail_closed_w_track(
        selected_obs=obs_ramp, anchor_x=ax_a, anchor_y=ay_a, ppm_series=ppm_a, yaw_rad=yaw_a, width=400, height=400, det_method="onnx_yolox_rtmpose"
    )
    assert math.isclose(float(wt[0]), 1.0, abs_tol=1e-5)
    assert math.isclose(float(wt[1]), 0.75, abs_tol=1e-5)
    assert math.isclose(float(wt[2]), 0.50, abs_tol=1e-5)
    assert math.isclose(float(wt[3]), 0.25, abs_tol=1e-5)
    assert float(wt[4]) == 0.0
    assert float(wt[5]) == 0.0  # clean_streak == 1 (< 2) -> stays 0.0!
    assert math.isclose(float(wt[6]), 1.0 / 6.0, abs_tol=1e-4)  # clean_streak == 2 -> recovers!
    assert math.isclose(float(wt[11]), 1.0, abs_tol=1e-4)

    # Trigger 1: 1f blip @ 0.5x vs >=2f missing -> 0.0
    obs_blip: list[PersonObs | None] = [_clean_obs(t) for t in range(8)]
    obs_blip[2] = None
    obs_blip[5] = None
    obs_blip[6] = None
    wt_b, _, _, rs_b = compute_fail_closed_w_track(
        selected_obs=obs_blip, anchor_x=ax_a[:8], anchor_y=ay_a[:8], ppm_series=ppm_a[:8], yaw_rad=yaw_a[:8], width=400, height=400, det_method="onnx_yolox_rtmpose"
    )
    assert rs_b[2] == "single_frame_blip_bridged"
    assert rs_b[6] == "missing_consecutive"
    assert float(wt_b[2]) > 0.0
    assert float(wt_b[6]) < float(wt_b[2])

    # Trigger 2: inverted torso, shoulder span > 550*ppm, teleport, scale jump
    obs_inv = [_clean_obs(t) for t in range(4)]
    obs_inv[1] = _clean_obs(1, hip_y=120.0)  # hip above shoulder!
    _, _, _, rs_i = compute_fail_closed_w_track(
        selected_obs=obs_inv, anchor_x=ax_a[:4], anchor_y=ay_a[:4], ppm_series=ppm_a[:4], yaw_rad=yaw_a[:4], width=400, height=400, det_method="onnx_yolox_rtmpose"
    )
    assert rs_i[1] == "inverted_torso"

    obs_span = [_clean_obs(t) for t in range(4)]
    obs_span[1].kpts_xy[5, 0] = 600.0
    obs_span[1].kpts_xy[6, 0] = 100.0  # 500px > 550*0.5 = 275px
    _, _, _, rs_sp = compute_fail_closed_w_track(
        selected_obs=obs_span, anchor_x=ax_a[:4], anchor_y=ay_a[:4], ppm_series=ppm_a[:4], yaw_rad=yaw_a[:4], width=400, height=400, det_method="onnx_yolox_rtmpose"
    )
    assert rs_sp[1] == "implausible_shoulder_span"

    ax_tele = ax_a[:4].copy()
    ax_tele[2] = 350.0  # 150px jump > max(45, 56) = 56px
    _, _, _, rs_t = compute_fail_closed_w_track(
        selected_obs=[_clean_obs(t) for t in range(4)], anchor_x=ax_tele, anchor_y=ay_a[:4], ppm_series=ppm_a[:4], yaw_rad=yaw_a[:4], width=400, height=400, det_method="onnx_yolox_rtmpose"
    )
    assert rs_t[2] == "anchor_teleport"

    ppm_jmp = np.array([0.5, 0.5, 1.2, 0.5])  # 1.2/0.5 = 2.4 > 1.85
    _, _, _, rs_pj = compute_fail_closed_w_track(
        selected_obs=[_clean_obs(t) for t in range(4)], anchor_x=ax_a[:4], anchor_y=ay_a[:4], ppm_series=ppm_jmp, yaw_rad=yaw_a[:4], width=400, height=400, det_method="onnx_yolox_rtmpose"
    )
    assert rs_pj[2] == "scale_jump"

    # Trigger 3: matte collapse (empty, flood, torso core < 0.55) -> IMMEDIATE w_track == 0.0 & NEVER unmasked warp!
    m_empty = AlphaROI(0, 0, 200, 200, np.zeros((64, 64), dtype=np.float32))
    m_flood = AlphaROI(0, 0, 200, 200, np.ones((64, 64), dtype=np.float32))
    assert not evaluate_matte_health(m_empty)[0]
    assert not evaluate_matte_health(m_flood)[0]
    m_hole = np.ones((64, 64), dtype=np.float32) * 0.6
    m_hole[10:54, 10:54] = 0.0
    xy_m, cf_m = _coco17_front_person(cx=100, cy=100, scale=0.45)
    ok_h, r_h, _ = evaluate_matte_health(AlphaROI(0, 0, 200, 200, m_hole), xy_m, cf_m)
    assert not ok_h and r_h == "matte_torso_collapse"

    # End-to-end check: collapsed person_mask causes warp_video_self_refine to skip (zero unmasked warp!)
    frames_u8, pmask_f32 = _make_hopping_person_clip(n=12, h=384, w=384)
    pose_json = json.dumps(_make_pose_json_coco17(12, w=384, h=384))
    pmask_bad = np.zeros_like(pmask_f32)
    wr_bad = warp_video_self_refine(
        frames_u8,
        fps=24.0,
        volume_ml=500.0,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints_json=pose_json,
        person_mask=pmask_bad,
        compact_output=True,
    )
    assert wr_bad.applied is False
    assert np.array_equal(wr_bad.images_rgb, frames_u8)

    # Trigger 4: ambiguous multi-person crossing
    sel_c = [_clean_obs(0, ax=200.0, ay=200.0, ppm=0.5)]
    other_c = [[_clean_obs(0, ax=215.0, ay=200.0, ppm=0.5)]]
    cf_out = detect_ambiguous_crossing(sel_c, other_c, np.array([0.5]))
    assert bool(cf_out[0]) is True

    # Trigger 5: 180° back-view shoulder swap (l_sh.x < r_sh.x + low face conf)
    xy_back, cf_back = _coco17_front_person(cx=200, cy=200, scale=0.8)
    xy_back[5, 0], xy_back[6, 0] = 140.0, 260.0  # swapped!
    cf_back[0] = cf_back[1] = cf_back[2] = 0.10
    p_back = PersonPerception((100, 50, 300, 360), 0.9, xy_back, cf_back, source="onnx_yolox_rtmpose")
    kin_back = compute_thorax_kinematics(p_back, img_h=400)
    assert kin_back["w_yaw"] == 0.0

    # Trigger 6: raised-arm w_pose -> 0.0
    xy_up, cf_up = _coco17_front_person(cx=200, cy=200, scale=0.8, elbow_rise=90.0)
    p_up = PersonPerception((100, 50, 300, 360), 0.9, xy_up, cf_up, source="onnx_yolox_rtmpose")
    kin_up = compute_thorax_kinematics(p_up, img_h=400)
    assert kin_up["w_pose"] == 0.0


def test_boundary_safe_ppm_and_3frame_persistence():
    # Clipped bottom hips (hip_y > 0.92 * H) must fall back to head_neck scale cleanly
    xy_clip, cf_clip = _coco17_front_person(cx=200, cy=200, scale=0.8, hip_y=395.0)
    p_clip = PersonPerception((100, 50, 300, 400), 0.9, xy_clip, cf_clip, source="onnx_yolox_rtmpose")
    kin_clip = compute_thorax_kinematics(p_clip, img_h=400)
    xy_low, cf_low = _coco17_front_person(cx=200, cy=200, scale=0.8, hip_y=395.0)
    cf_low[11] = cf_low[12] = 0.20  # low-conf hips -> identical fallback!
    p_low = PersonPerception((100, 50, 300, 400), 0.9, xy_low, cf_low, source="onnx_yolox_rtmpose")
    kin_low = compute_thorax_kinematics(p_low, img_h=400)
    assert math.isclose(kin_clip["ppm"], kin_low["ppm"], rel_tol=1e-4)

    # 3-frame persistence removes 1-2f blip while keeping 2 real tracks
    def _o(t: int, x: float) -> PersonObs:
        xy, cf = _coco17_front_person(cx=x, cy=200, scale=0.7)
        return PersonObs(t, (x - 40, 80, x + 40, 320), (x, 200), "thorax_midline", 0.5, 0.0, 0.9, kpts_xy=xy, kpts_conf=cf, method="onnx_yolox_rtmpose")

    obs_f = [[_o(t, 100), _o(t, 300)] for t in range(6)]
    obs_f[2].append(_o(2, 500))  # 1-frame detector blip!
    obs_f[3].append(_o(3, 502))  # 2-frame detector blip!
    linked = match_tracklets(obs_f, 640, 400)
    pers = filter_persistent_tracklets(linked, 6, min_frames=3)
    assert len(pers) == 2

    # Non-consecutive isolated blips (e.g. S3 outstretched arm at f=96,118,120) must be dropped,
    # while a genuine 3-frame clustered track (e.g. f=31,32,33) is preserved fail-closed.
    iso_tr = [_o(96, 700), _o(118, 700), _o(120, 700)]
    cls_tr = [_o(31, 60), _o(32, 62), _o(33, 64)]
    main_tr = [_o(t, 460) for t in range(124)]
    pers_iso = filter_persistent_tracklets([main_tr, iso_tr], 124, min_frames=3)
    assert len(pers_iso) == 1
    pers_cls = filter_persistent_tracklets([main_tr, cls_tr], 124, min_frames=3)
    assert len(pers_cls) == 2


def test_deterministic_bg_lock_alpha_roi_zero_rng_jitter():
    # Synthetic beige-wall & stripe mask test: repeated runs are bit-identical with bg == 0.0
    m = np.zeros((192, 192), dtype=np.float32)
    m[30:170, 55:135] = 1.0
    roi = AlphaROI(100, 50, 292, 242, m)
    k1 = compute_bg_lock_from_alpha_roi(roi, 100, 50, 292, 242, 0.0)
    k2 = compute_bg_lock_from_alpha_roi(roi, 100, 50, 292, 242, 0.0)
    assert np.array_equal(k1, k2)
    assert float(k1[:, :40].max()) == 0.0
    assert float(k1[100, 96]) > 0.5


def test_multishot_advisor_escalation_isolation_and_safety_strict():
    # Build 2-shot video with distinct scene colors (hard shot cut at frame 12)
    f0, m0 = _make_hopping_person_clip(n=12, h=384, w=384, hop_amp=14.0)
    f1, m1 = _make_hopping_person_clip(n=12, h=384, w=384, hop_amp=14.0)
    f1 = np.clip(f1.astype(np.int16) + np.array([-120, 60, 120]), 0, 255).astype(np.uint8)
    frames = np.concatenate([f0, f1], axis=0)
    pmask = np.concatenate([m0, m1], axis=0)
    pose_json = json.dumps(_make_pose_json_coco17(24, w=384, h=384, hop_amp=14.0))
    tr = analyze_video_track(frames, fps=24.0, pose_keypoints_json=pose_json, person_mask=pmask)
    assert len(tr.shots) == 2 and all(s.eligible for s in tr.shots)

    # Mock loopback /v1/systemone server with programmable per-call responses
    responses: list[tuple[int, dict | str]] = []
    call_idx = [0]

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(ln)
            i = call_idx[0]
            call_idx[0] += 1
            code, payload = responses[min(i, len(responses) - 1)]
            body = payload.encode("utf-8") if isinstance(payload, str) else json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            return

    def _sysone(armor=0.05, non_living=0.05, contact=0.05, minor=0.01, garment="bra"):
        return {
            "answers": {
                "rigid_armor_or_heavy_coat": {"noul": armor},
                "non_living_subject": {"noul": non_living},
                "resting_contact_occlusion": {"noul": contact},
                "possible_under_18": {"noul": minor},
                "garment_support": {"choice": garment},
            }
        }

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    url = f"http://127.0.0.1:{port}"
    frames_f32 = frames.astype(np.float32) / 255.0

    try:
        # Case A: Shot 0 clean + Shot 1 under-18 veto -> ENTIRE video vetoed!
        call_idx[0] = 0
        responses[:] = [(200, _sysone()), (200, _sysone(minor=0.35))]
        adv_a = adv_mod.query_semantic_advisor(frames_f32, base_url=url, track=tr, enabled=True, backend="systemone")
        assert adv_a.allow is False
        assert "ADVISOR_SAFETY_VETO" in adv_a.veto_reason
        wr_a = warp_video_self_refine(
            frames, fps=24.0, volume_ml=500.0, condition="none", confirm_adult_character=True, confirm_generated_or_cg=True, track=tr, advice=adv_a, warp_mode="additive", compact_output=True
        )
        assert wr_a.applied is False
        assert np.array_equal(wr_a.images_rgb, frames)

        # Case B: Shot 0 clean + Shot 1 rigid armor -> Shot 0 warped & Shot 1 vetoed!
        call_idx[0] = 0
        responses[:] = [(200, _sysone(garment="uncertain")), (200, _sysone(armor=0.92))]
        adv_b = adv_mod.query_semantic_advisor(frames_f32, base_url=url, track=tr, enabled=True, backend="systemone")
        assert adv_b.allow is True
        assert adv_b.per_shot[0].allow is True
        assert adv_b.per_shot[1].allow is False
        wr_b = warp_video_self_refine(
            frames, fps=24.0, volume_ml=650.0, condition="none", confirm_adult_character=True, confirm_generated_or_cg=True, track=tr, advisor_result=adv_b, warp_mode="additive", compact_output=True
        )
        assert wr_b.applied is True
        assert wr_b.telemetry["shots"][0]["applied"] is True
        assert wr_b.telemetry["shots"][1]["applied"] is False
        assert "RIGID_ARMOR" in wr_b.telemetry["shots"][1]["reason"]
        assert np.array_equal(wr_b.images_rgb[12:], frames[12:])

        # Case B2: Shot 0 garment="bra" cap isolates to Shot 0 without touching Shot 1!
        call_idx[0] = 0
        responses[:] = [(200, _sysone(garment="bra")), (200, _sysone(garment="uncertain"))]
        adv_b2 = adv_mod.query_semantic_advisor(frames_f32, base_url=url, track=tr, enabled=True, backend="systemone")
        assert adv_mod.apply_monotonic_advice_for_shot(0, "none", 1.0, adv_b2)[2] == "bra"
        assert adv_mod.apply_monotonic_advice_for_shot(1, "none", 1.0, adv_b2)[2] == "none"

        # Case C: safety_strict=True on malformed JSON in Shot 1 -> ALL shots fail closed!
        call_idx[0] = 0
        responses[:] = [(200, _sysone()), (200, "{malformed")]
        adv_c = adv_mod.query_semantic_advisor(
            frames_f32, base_url=url, track=tr, enabled=True, backend="systemone", safety_strict=True, on_unavailable="use_rules"
        )
        assert adv_c.allow is False
        assert adv_c.safety_strict is True

        # Case D: safety_strict=True tightens under-18 threshold (0.15 passes default 0.20, vetoed at 0.10!)
        call_idx[0] = 0
        responses[:] = [(200, _sysone(minor=0.15)), (200, _sysone(minor=0.01))]
        adv_d_def = adv_mod.query_semantic_advisor(frames_f32, base_url=url, track=tr, enabled=True, backend="systemone", safety_strict=False)
        assert adv_d_def.allow is True
        call_idx[0] = 0
        adv_d_str = adv_mod.query_semantic_advisor(frames_f32, base_url=url, track=tr, enabled=True, backend="systemone", safety_strict=True)
        assert adv_d_str.allow is False

        # Case E: safety_strict=True + max_shots_budget=1 (uninspected shot 1) -> ALL shots fail closed!
        call_idx[0] = 0
        responses[:] = [(200, _sysone())]
        adv_e = adv_mod.query_semantic_advisor(
            frames_f32, base_url=url, track=tr, enabled=True, backend="systemone", safety_strict=True, max_shots_budget=1
        )
        assert adv_e.allow is False
        assert "over_budget_shots" in adv_e.veto_reason

        # Case F: safety_strict=True sets cautious_occlusion=True on garment_support == "uncertain"
        call_idx[0] = 0
        responses[:] = [(200, _sysone(garment="uncertain")), (200, _sysone(garment="bra"))]
        adv_f = adv_mod.query_semantic_advisor(
            frames_f32, base_url=url, track=tr, enabled=True, backend="systemone", safety_strict=True
        )
        assert adv_f.allow is True
        assert adv_f.per_shot[0].cautious_occlusion is True
        assert adv_f.per_shot[1].cautious_occlusion is False
    finally:
        srv.shutdown()
        srv.server_close()
