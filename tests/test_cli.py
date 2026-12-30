"""Comprehensive tests for the standalone CLI (natupy_comfy.cli / natupy-warp)."""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from natupy_comfy import cli


def _make_synthetic_video(path: Path, frames: int = 18, h: int = 240, w: int = 320, fps: float = 24.0) -> None:
    """Create a synthetic oscillating side-view avatar MP4 via OpenCV (no ffmpeg required)."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    wr = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    assert wr.isOpened()
    try:
        for f in range(frames):
            img = np.full((h, w, 3), (195, 190, 185), dtype=np.uint8)
            dy = int(round(10.0 * math.sin(2.0 * math.pi * 2.0 * (f / fps))))
            cx, cy = w // 2, h // 2 + dy
            # Head + torso + striped top so optical flow & TPS have strong texture
            cv2.circle(img, (cx, cy - 55), 20, (215, 175, 150), -1)
            cv2.rectangle(img, (cx - 26, cy - 30), (cx + 26, cy + 55), (45, 65, 130), -1)
            cv2.ellipse(img, (cx + 22, cy + 6), (20, 18), 0, 0, 360, (45, 65, 130), -1)
            cv2.line(img, (cx - 10, cy - 28), (cx - 10, cy + 50), (235, 235, 235), 4)
            wr.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    finally:
        wr.release()


def _make_synthetic_still(path: Path, h: int = 241, w: int = 321) -> None:
    """Create an odd-dimension still PNG to verify even-padding H.264 safety."""
    img = np.full((h, w, 3), (195, 190, 185), dtype=np.uint8)
    cx, cy = w // 2, h // 2
    cv2.circle(img, (cx, cy - 55), 22, (215, 175, 150), -1)
    cv2.rectangle(img, (cx - 32, cy - 30), (cx + 32, cy + 60), (45, 65, 130), -1)
    cv2.line(img, (cx, cy - 25), (cx, cy + 55), (235, 235, 235), 4)
    assert cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def test_cli_prompt_only_adult_male_and_minor_guard(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    json_out = tmp_path / "prompt.json"
    rc = cli.main(
        [
            "--prompt-only",
            "--prompt",
            "An adult woman in her twenties jumping rope in a gym.",
            "--volume",
            "534.21",
            "--condition",
            "none",
            "--confirm-adult",
            "--print-json",
            "--json-out",
            str(json_out),
        ]
    )
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["applied"] is True
    assert data["gate_status"] == "APPLIED"
    assert json.loads(json_out.read_text(encoding="utf-8"))["applied"] is True

    # Male opt-in vs default skip
    rc_m_skip = cli.main(
        [
            "--prompt-only",
            "--prompt",
            "A muscular adult bearded man in his thirties jogging in a gym.",
            "--confirm-adult",
            "--print-json",
            "--fail-on-skip",
        ]
    )
    assert rc_m_skip == 3
    assert json.loads(capsys.readouterr().out)["gate_status"] == "SKIPPED_MALE_ONLY_SUBJECT"

    rc_m_ok = cli.main(
        [
            "--prompt-only",
            "--prompt",
            "A muscular adult bearded man in his thirties jogging in a gym.",
            "--confirm-adult",
            "--allow-male",
            "--print-json",
        ]
    )
    assert rc_m_ok == 0
    d_m = json.loads(capsys.readouterr().out)
    assert d_m["applied"] is True and "pectoral" in d_m["physics_clause"].lower()

    # Hard minor guard blocks even with --confirm-adult and --allow-male!
    rc_min = cli.main(
        [
            "--prompt-only",
            "--prompt",
            "A 16-year-old woman jumping rope in a gym.",
            "--confirm-adult",
            "--allow-male",
            "--print-json",
            "--fail-on-skip",
        ]
    )
    assert rc_min == 3
    d_min = json.loads(capsys.readouterr().out)
    assert d_min["applied"] is False and d_min["gate_status"] == "BLOCKED_MINOR_OR_AMBIGUOUS_AGE"


def test_cli_safety_gates_path_collisions_and_minor_block_on_video(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    src = tmp_path / "in.mp4"
    _make_synthetic_video(src, frames=12)

    # 1. Refuses in-place overwrite (input == output) and colliding outputs and directory output
    assert cli.main([str(src), "-o", str(src), "--confirm-adult", "--confirm-cg"]) == 2
    out_a = tmp_path / "dup.mp4"
    assert cli.main([str(src), "-o", str(out_a), "--debug-out", str(out_a), "--confirm-adult", "--confirm-cg"]) == 2
    assert cli.main([str(src), "-o", str(tmp_path), "--confirm-adult", "--confirm-cg"]) == 2

    # 2. Invalid numeric flags fail cleanly with exit code 2
    assert cli.main([str(src), "-o", str(tmp_path / "bad.mp4"), "--volume", "-1"]) == 2
    assert cli.main([str(src), "-o", str(tmp_path / "bad.mp4"), "--start-frame", "10", "--end-frame", "5"]) == 2
    assert cli.main([str(src), "-o", str(tmp_path / "bad.mp4"), "--crf", "99"]) == 2

    # 3. Missing --confirm-adult / --confirm-cg fails closed (applied=False, exit 3 with --fail-on-skip)
    out_nc = tmp_path / "noconfirm.mp4"
    rc_nc = cli.main([str(src), "-o", str(out_nc), "--print-json", "--fail-on-skip"])
    assert rc_nc == 3
    d_nc = json.loads(capsys.readouterr().out)
    assert d_nc["applied"] is False and "ADULT_NOT_CONFIRMED" in d_nc["reason"]

    # 4. Minor prompt blocks BEFORE writing ANY output file (even with --confirm-adult --confirm-cg, and even --inspect!)
    out_blk = tmp_path / "should_not_exist.mp4"
    rc_blk = cli.main(
        [
            str(src),
            "-o",
            str(out_blk),
            "--prompt",
            "高校2年生の女性が体育館で縄跳びをしている",
            "--confirm-adult",
            "--confirm-cg",
            "--print-json",
            "--fail-on-skip",
        ]
    )
    assert rc_blk == 3
    assert not out_blk.exists()
    assert json.loads(capsys.readouterr().out)["status"] == "BLOCKED_MINOR_OR_AMBIGUOUS_AGE"

    rc_insp_blk = cli.main([str(src), "--inspect", "--prompt", "a 17-year-old dancer", "--fail-on-skip"])
    assert rc_insp_blk == 3


def test_cli_video_warp_inspect_guide_mask_and_opencv_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    src = tmp_path / "avatar.mp4"
    _make_synthetic_video(src, frames=18, h=240, w=320)

    # 1. Inspect mode
    dbg_insp = tmp_path / "inspect_dbg.mp4"
    rc_i = cli.main(
        [
            str(src),
            "--inspect",
            "--roi-mode",
            "manual",
            "--view-angle",
            "side_right",
            "--debug-out",
            str(dbg_insp),
            "--print-json",
        ]
    )
    assert rc_i == 0
    di = json.loads(capsys.readouterr().out)
    assert di["mode"] == "inspect" and di["frames"] == 18 and dbg_insp.is_file()

    # 2. Full warp with video + debug + mask + scientific guide overlay
    out_vid = tmp_path / "warped.mp4"
    out_dbg = tmp_path / "warped_dbg.mp4"
    out_msk = tmp_path / "warped_msk.mp4"
    out_gde = tmp_path / "warped_guide.mp4"
    rc_w = cli.main(
        [
            str(src),
            "-o",
            str(out_vid),
            "--debug-out",
            str(out_dbg),
            "--mask-out",
            str(out_msk),
            "--guide-out",
            str(out_gde),
            "--roi-mode",
            "manual",
            "--view-angle",
            "side_right",
            "--volume",
            "534.21",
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
    dw = json.loads(capsys.readouterr().out)
    assert dw["applied"] is True
    assert dw["outside_mask_max_diff"] == 0.0
    assert dw["telemetry"]["min_det_j"] >= 0.20
    for p in (out_vid, out_dbg, out_msk, out_gde):
        assert p.is_file() and p.stat().st_size > 1000
    # Verify guide video decodes cleanly with expected frame count
    cap = cv2.VideoCapture(str(out_gde))
    cnt = 0
    while cap.read()[0]:
        cnt += 1
    cap.release()
    assert cnt == 18

    # 3. Verify OpenCV mp4v fallback when ffmpeg is absent from PATH
    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    out_cv = tmp_path / "fallback_cv.mp4"
    rc_cv = cli.main(
        [
            str(src),
            "-o",
            str(out_cv),
            "--roi-mode",
            "manual",
            "--view-angle",
            "side_right",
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
    assert rc_cv == 0
    dcv = json.loads(capsys.readouterr().out)
    assert dcv["outputs"]["video"]["encoder"] == "opencv_mp4v"
    assert dcv["outputs"]["video"]["audio_muxed"] is False
    assert out_cv.is_file() and out_cv.stat().st_size > 500


def test_cli_still_image_odd_dimensions_and_guide_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    still = tmp_path / "char_odd.png"
    _make_synthetic_still(still, h=241, w=321)

    out_mp4 = tmp_path / "still_bounce.mp4"
    out_gde = tmp_path / "still_guide.mp4"
    rc = cli.main(
        [
            str(still),
            "-o",
            str(out_mp4),
            "--guide-out",
            str(out_gde),
            "--roi-mode",
            "manual",
            "--view-angle",
            "front",
            "--volume",
            "400",
            "--condition",
            "none",
            "--activity",
            "jump_rope",
            "--frames",
            "16",
            "--fps",
            "24",
            "--confirm-adult",
            "--confirm-cg",
            "--print-json",
        ]
    )
    assert rc == 0
    ds = json.loads(capsys.readouterr().out)
    assert ds["mode"] == "still_image_canvas"
    assert ds["applied"] is True
    assert ds["telemetry"]["min_det_j"] >= 0.20
    assert out_mp4.is_file() and out_gde.is_file()


def test_cli_real_video_audio_passthrough_and_guide(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    smoke = os.environ.get("NATUPY_SMOKE_VIDEO", "").strip()
    if not smoke or not os.path.isfile(smoke):
        pytest.skip("Set NATUPY_SMOKE_VIDEO to run real-video CLI end-to-end smoke test.")

    out_mp4 = tmp_path / "real_warped.mp4"
    out_gde = tmp_path / "real_guide.mp4"
    rc = cli.main(
        [
            smoke,
            "-o",
            str(out_mp4),
            "--guide-out",
            str(out_gde),
            "--start-frame",
            "0",
            "--end-frame",
            "36",
            "--view-angle",
            "side_right",
            "--volume",
            "743.54",
            "--condition",
            "none",
            "--warp-mode",
            "additive",
            "--confirm-adult",
            "--confirm-cg",
            "--print-json",
        ]
    )
    assert rc == 0
    dr = json.loads(capsys.readouterr().out)
    assert dr["applied"] is True
    assert dr["outside_mask_max_diff"] == 0.0
    assert dr["telemetry"]["min_det_j"] >= 0.20
    assert out_mp4.is_file() and out_gde.is_file()
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        assert dr["outputs"]["video"]["audio_muxed"] is True
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(out_mp4)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert "audio" in probe.stdout
