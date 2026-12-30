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


def _count_frames(p: Path) -> int:
    cap = cv2.VideoCapture(str(p))
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return n


def test_cli_r1_short_audio_no_truncation_aux_overwrite_and_nan_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """Regression tests for R1 P1-1 (short audio truncation), P1-2 (auxiliary input overwrite), and Carbon P1-1 (NaN/inf/bounds)."""
    # 1. P1-2: Auxiliary inputs (--pose-json, --occlusion-mask) MUST NEVER be overwritten in-place!
    src = tmp_path / "src.mp4"
    _make_synthetic_video(src, frames=12)
    occ = tmp_path / "occ.mp4"
    _make_synthetic_video(occ, frames=12)
    occ_bytes = occ.read_bytes()
    assert cli.main([str(src), "--occlusion-mask", str(occ), "-o", str(occ), "--confirm-adult", "--confirm-cg"]) == 2
    assert cli.main([str(src), "--occlusion-mask", str(occ), "--mask-out", str(occ), "--confirm-adult", "--confirm-cg"]) == 2
    assert occ.read_bytes() == occ_bytes

    pose = tmp_path / "pose.json"
    pose.write_text("[]", encoding="utf-8")
    assert cli.main([str(src), "--inspect", "--pose-json", str(pose), "--json-out", str(pose)]) == 2
    assert pose.read_text(encoding="utf-8") == "[]"

    # --prompt-only --json-out <dir> and non-UTF-8 --pose-json and parent-is-file must exit 2 cleanly (no traceback!)
    assert cli.main(["--prompt-only", "--prompt", "An adult woman jogging.", "--confirm-adult", "--json-out", str(tmp_path)]) == 2
    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x01")
    assert cli.main([str(src), "--inspect", "--pose-json", str(bad_utf8)]) == 2
    parent_file = tmp_path / "not_a_dir"
    parent_file.write_text("x", encoding="utf-8")
    assert cli.main([str(src), "-o", str(parent_file / "out.mp4"), "--confirm-adult", "--confirm-cg"]) == 2

    # 2. Carbon P1-1: NaN / inf / out-of-range numeric flags + --frames 2 + still multi-person must all exit 2!
    for bad_flags in (
        ["--strength", "nan"],
        ["--strength", "inf"],
        ["--volume", "nan"],
        ["--volume", "inf"],
        ["--fps", "nan"],
        ["--fps", "inf"],
        ["--fps", "0.0001"],
        ["--manual-chest-x", "nan"],
        ["--manual-px-per-mm", "-1.0"],
        ["--chest-tilt-deg", "inf"],
        ["--frames", "2"],
    ):
        assert cli.main([str(src), "-o", str(tmp_path / "o.mp4"), *bad_flags]) == 2, f"Expected exit 2 for {bad_flags}"

    still = tmp_path / "s.png"
    _make_synthetic_still(still, h=240, w=320)
    assert (
        cli.main(
            [
                str(still),
                "-o",
                str(tmp_path / "still_bad.mp4"),
                "--per-track-volumes",
                '{"0": 0}',
                "--confirm-adult",
                "--confirm-cg",
            ]
        )
        == 2
    )

    # 3. P1-1: Short audio (0.5 s AAC on a 48-frame 2.0 s video) MUST preserve ALL 48 frames (and all 28 when --start-frame 20)!
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        raw_48 = tmp_path / "raw_48.mp4"
        _make_synthetic_video(raw_48, frames=48, h=240, w=320, fps=24.0)
        short_aud_mp4 = tmp_path / "short_audio_48f.mp4"
        mk = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(raw_48),
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=0.5",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                str(short_aud_mp4),
            ],
            capture_output=True,
            check=False,
        )
        assert mk.returncode == 0, mk.stderr.decode("utf-8", errors="replace")

        # Full 48-frame clip with 0.5 s audio -> MUST keep all 48 video frames!
        out_48 = tmp_path / "out_short_aud_48.mp4"
        rc_48 = cli.main(
            [
                str(short_aud_mp4),
                "-o",
                str(out_48),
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
        assert rc_48 == 0
        d48 = json.loads(capsys.readouterr().out)
        assert _count_frames(out_48) == 48
        assert d48["outputs"]["video"]["audio_muxed"] is True
        # Non-0600 permissions (readable by group/others per standard umask)
        assert (out_48.stat().st_mode & 0o444) == 0o444

        # --start-frame 20 (0.833 s, past 0.5 s audio EOF) -> MUST keep all 28 video frames!
        out_28 = tmp_path / "out_past_aud_28.mp4"
        rc_28 = cli.main(
            [
                str(short_aud_mp4),
                "-o",
                str(out_28),
                "--start-frame",
                "20",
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
        assert rc_28 == 0
        d28 = json.loads(capsys.readouterr().out)
        assert _count_frames(out_28) == 28
        assert d28["outputs"]["video"]["audio_muxed"] is False

        # Silent video (no audio stream) -> MUST accurately report audio_muxed == False!
        out_silent = tmp_path / "out_silent.mp4"
        rc_sil = cli.main(
            [
                str(raw_48),
                "-o",
                str(out_silent),
                "--end-frame",
                "16",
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
        assert rc_sil == 0
        dsil = json.loads(capsys.readouterr().out)
        assert _count_frames(out_silent) == 16
        assert dsil["outputs"]["video"]["audio_muxed"] is False


def test_v023_n3_apex_telemetry_lowmem_compact_and_cli_hardening(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    """Verify v0.2.3 N3 apex REF telemetry, compact uint8 CLI path, MKV duration parsing, frame bounds, and extension checks."""
    src = tmp_path / "src24.mp4"
    _make_synthetic_video(src, frames=24)

    # 1. Huge frame args and unsupported video output extension must exit 2 cleanly (never OverflowError or writing video to .txt!)
    assert cli.main([str(src), "-o", str(tmp_path / "out.mp4"), "--start-frame", "9" * 400]) == 2
    assert cli.main([str(src), "-o", str(tmp_path / "out.mp4"), "--start-frame", "100000000"]) == 2
    assert cli.main([str(src), "-o", str(tmp_path / "bad.txt"), "--confirm-adult", "--confirm-cg"]) == 2
    assert cli.main([str(src), "--guide-out", str(tmp_path / "bad.log"), "--confirm-adult", "--confirm-cg"]) == 2

    # 2. MKV HH:MM:SS.ffffff DURATION tag parser
    assert abs((cli._parse_ffprobe_duration_sec("00:00:01.500000000") or 0.0) - 1.5) < 1e-6
    assert abs((cli._parse_ffprobe_duration_sec("01:02:03.25") or 0.0) - 3723.25) < 1e-6
    assert cli._parse_ffprobe_duration_sec("N/A") is None

    # 3. End-to-end compact uint8 CLI warp + streaming guide must emit N3 apex & signed dY series with zero outside-mask diff
    out_mp4 = tmp_path / "v023_out.mp4"
    out_gde = tmp_path / "v023_guide.mp4"
    rc = cli.main(
        [
            str(src),
            "-o",
            str(out_mp4),
            "--guide-out",
            str(out_gde),
            "--roi-mode",
            "manual",
            "--view-angle",
            "front",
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
    d = json.loads(capsys.readouterr().out)
    assert d["applied"] is True
    assert d["outside_mask_max_diff"] == 0.0
    assert len(d["telemetry"]["signed_dy_series_px"]) == 24
    assert len(d["telemetry"]["apex_y_series_px"]) == 24
    assert len(d["telemetry"]["apex_x_series_px"]) == 24
    assert _count_frames(out_mp4) == 24
    assert _count_frames(out_gde) == 24

    # 4. Real MKV with 0.5 s audio + --start-frame 20 (past audio EOF) -> MUST report audio_muxed == False and keep all 28 frames!
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        raw_48 = tmp_path / "raw_48_mkv.mp4"
        _make_synthetic_video(raw_48, frames=48, h=240, w=320, fps=24.0)
        short_mkv = tmp_path / "short_audio_48f.mkv"
        mk = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(raw_48),
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=0.5",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                str(short_mkv),
            ],
            capture_output=True,
            check=False,
        )
        assert mk.returncode == 0, mk.stderr.decode("utf-8", errors="replace")
        out_mkv_28 = tmp_path / "out_mkv_28.mp4"
        rc_mkv = cli.main(
            [
                str(short_mkv),
                "-o",
                str(out_mkv_28),
                "--start-frame",
                "20",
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
        assert rc_mkv == 0
        dmkv = json.loads(capsys.readouterr().out)
        assert _count_frames(out_mkv_28) == 28
        assert dmkv["outputs"]["video"]["audio_muxed"] is False


def test_v023_haar_ear_ponytail_dedup_preserves_two_adults(monkeypatch: pytest.MonkeyPatch):
    """Tiny ear/hair ghost beside a large primary face is suppressed while two similar-scale adults remain distinct."""
    from natupy_comfy import tracker

    # Synthetic grayscale clip (skips skin check) 720x1280 with 6 frames
    frames_u8 = np.full((6, 1280, 720, 3), 120, dtype=np.uint8)

    class _FakeCascade:
        def __init__(self, xml_path: str):
            self.is_frontal = "frontal" in xml_path

        def detectMultiScale(self, gray, *args, **kwargs):
            if not self.is_frontal:
                return np.zeros((0, 4), dtype=np.int32)
            return np.asarray(self._boxes, dtype=np.int32)

    monkeypatch.setattr(tracker, "_find_haarcascade_dir", lambda: Path("/fake_haar"))
    monkeypatch.setattr(tracker.cv2, "CascadeClassifier", _FakeCascade)

    # Case A: Primary face (211x211) + ear/ponytail ghost (56x56) directly to the right -> MUST collapse to 1!
    _FakeCascade._boxes = [[237, 332, 211, 211], [478, 389, 56, 56]]
    obs_a, _ = tracker._detect_haar_shot(frames_u8, view_hint="auto")
    assert obs_a and len(obs_a[0]) == 1
    assert abs(obs_a[0][0].px_per_mm - (211.0 / 185.0)) < 1e-3

    # Case B: Two real adults standing side by side (140x140 and 136x136, ~280px apart) -> MUST keep 2!
    _FakeCascade._boxes = [[120, 300, 140, 140], [400, 305, 136, 136]]
    obs_b, _ = tracker._detect_haar_shot(frames_u8, view_hint="auto")
    assert obs_b and len(obs_b[0]) == 2
