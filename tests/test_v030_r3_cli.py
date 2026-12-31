"""R3 audit regression tests for CLI `_load_occlusion_mask` singleton vs truncated mask detection."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from natupy_comfy import cli


def _make_synthetic_video(
    path: Path,
    frames: int,
    h: int = 128,
    w: int = 160,
    fps: float = 24.0,
    gray_val: int | None = None,
) -> None:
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


def _make_ramp_mask_video(path: Path, values: list[int], h: int = 128, w: int = 160, fps: float = 24.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    wr = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    assert wr.isOpened()
    try:
        for val in values:
            img = np.full((h, w, 3), int(val), dtype=np.uint8)
            wr.write(img)
    finally:
        wr.release()


def _make_fake_cap_factory(frames_bgr: list[np.ndarray]):
    class _FakeCap:
        def __init__(self, _path: str):
            self._idx = 0

        def isOpened(self) -> bool:
            return True

        def set(self, *_args) -> bool:
            # Intentionally no-op to verify forward-reading does not rely on cap.set seek accuracy.
            return True

        def read(self) -> tuple[bool, np.ndarray | None]:
            if self._idx >= len(frames_bgr):
                return (False, None)
            frm = frames_bgr[self._idx]
            self._idx += 1
            return (True, frm)

        def release(self) -> None:
            return None

    return _FakeCap


@pytest.mark.parametrize("mask_flag", ["--person-mask", "--occlusion-mask"])
def test_cli_10f_start3_singleton_truncated_aligned_and_excess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mask_flag: str
):
    src_10 = tmp_path / "clip10.mp4"
    _make_synthetic_video(src_10, frames=10)
    mask_1 = tmp_path / "mask1.mp4"
    mask_4 = tmp_path / "mask4.mp4"
    mask_10 = tmp_path / "mask10.mp4"
    mask_12 = tmp_path / "mask12.mp4"
    _make_synthetic_video(mask_1, frames=1, gray_val=255)
    _make_synthetic_video(mask_4, frames=4, gray_val=255)
    _make_synthetic_video(mask_10, frames=10, gray_val=255)
    _make_synthetic_video(mask_12, frames=12, gray_val=255)

    captured: list[dict[str, object]] = []

    def _fake_track(frames_u8, **kwargs):
        captured.append(kwargs)
        return SimpleNamespace(
            frames=int(frames_u8.shape[0]),
            height=int(frames_u8.shape[1]),
            width=int(frames_u8.shape[2]),
            shots=[],
            has_eligible_subject=False,
            reason="FAKE_TRACK",
            to_summary_dict=lambda: {},
        )

    monkeypatch.setattr(cli, "analyze_video_track", _fake_track)
    mask_key = "person_mask" if mask_flag == "--person-mask" else "occlusion_mask"

    # 1. 1-frame singleton mask video with --start-frame 3: MUST exit 0 and broadcast to 7 frames.
    captured.clear()
    rc_1 = cli.main([str(src_10), "--inspect", "--roi-mode", "manual", "--start-frame", "3", mask_flag, str(mask_1)])
    assert rc_1 == 0
    m1 = captured[-1][mask_key]
    assert isinstance(m1, np.ndarray) and m1.shape == (7, 128, 160)
    assert float(m1.min()) > 0.98
    assert all(np.array_equal(m1[0], m1[k]) for k in range(1, m1.shape[0]))

    # 2. 4-frame truncated mask video with --start-frame 3 (1 frame left): MUST exit 2 (never broadcast!).
    assert (
        cli.main([str(src_10), "--inspect", "--roi-mode", "manual", "--start-frame", "3", mask_flag, str(mask_4)]) == 2
    )

    # 3. 10-frame aligned mask video with --start-frame 3: MUST exit 0 with 7 frames.
    captured.clear()
    rc_10 = cli.main([str(src_10), "--inspect", "--roi-mode", "manual", "--start-frame", "3", mask_flag, str(mask_10)])
    assert rc_10 == 0
    m10 = captured[-1][mask_key]
    assert isinstance(m10, np.ndarray) and m10.shape == (7, 128, 160)

    # 4. 12-frame untrimmed excess mask video with --start-frame 3: MUST exit 2.
    assert (
        cli.main([str(src_10), "--inspect", "--roi-mode", "manual", "--start-frame", "3", mask_flag, str(mask_12)]) == 2
    )

    # 5. 12-frame mask video with --start-frame 3 --end-frame 8 (trimmed, 5 frames): MUST exit 0.
    captured.clear()
    rc_trim = cli.main(
        [
            str(src_10),
            "--inspect",
            "--roi-mode",
            "manual",
            "--start-frame",
            "3",
            "--end-frame",
            "8",
            mask_flag,
            str(mask_12),
        ]
    )
    assert rc_trim == 0
    mt = captured[-1][mask_key]
    assert isinstance(mt, np.ndarray) and mt.shape == (5, 128, 160)


@pytest.mark.parametrize("mask_flag", ["--person-mask", "--occlusion-mask"])
def test_cli_9f_start4_singleton_truncated_and_aligned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mask_flag: str
):
    src_9 = tmp_path / "clip9.mp4"
    _make_synthetic_video(src_9, frames=9)
    mask_1 = tmp_path / "mask1.mp4"
    mask_5 = tmp_path / "mask5.mp4"
    mask_9 = tmp_path / "mask9.mp4"
    _make_synthetic_video(mask_1, frames=1, gray_val=255)
    _make_synthetic_video(mask_5, frames=5, gray_val=255)
    _make_synthetic_video(mask_9, frames=9, gray_val=255)

    captured: list[dict[str, object]] = []

    def _fake_track(frames_u8, **kwargs):
        captured.append(kwargs)
        return SimpleNamespace(
            frames=int(frames_u8.shape[0]),
            height=int(frames_u8.shape[1]),
            width=int(frames_u8.shape[2]),
            shots=[],
            has_eligible_subject=False,
            reason="FAKE_TRACK",
            to_summary_dict=lambda: {},
        )

    monkeypatch.setattr(cli, "analyze_video_track", _fake_track)
    mask_key = "person_mask" if mask_flag == "--person-mask" else "occlusion_mask"

    # 1. 1-frame singleton mask video with --start-frame 4: MUST exit 0 and broadcast to 5 frames.
    captured.clear()
    rc_1 = cli.main([str(src_9), "--inspect", "--roi-mode", "manual", "--start-frame", "4", mask_flag, str(mask_1)])
    assert rc_1 == 0
    m1 = captured[-1][mask_key]
    assert isinstance(m1, np.ndarray) and m1.shape == (5, 128, 160)
    assert float(m1.min()) > 0.98
    assert all(np.array_equal(m1[0], m1[k]) for k in range(1, m1.shape[0]))

    # 2. 5-frame truncated mask video with --start-frame 4 (1 frame left): MUST exit 2.
    assert (
        cli.main([str(src_9), "--inspect", "--roi-mode", "manual", "--start-frame", "4", mask_flag, str(mask_5)]) == 2
    )

    # 3. 9-frame aligned mask video with --start-frame 4: MUST exit 0 with 5 frames.
    captured.clear()
    rc_9 = cli.main([str(src_9), "--inspect", "--roi-mode", "manual", "--start-frame", "4", mask_flag, str(mask_9)])
    assert rc_9 == 0
    m9 = captured[-1][mask_key]
    assert isinstance(m9, np.ndarray) and m9.shape == (5, 128, 160)


def test_load_occlusion_mask_frame_alignment_and_edge_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Real video frame-slice alignment check (verifies frames 3..7 are selected, not shifted by 1).
    ramp_vid = tmp_path / "ramp12.mp4"
    _make_ramp_mask_video(ramp_vid, [i * 20 for i in range(12)], h=32, w=32)
    loaded = cli._load_occlusion_mask(ramp_vid, num_frames=5, height=32, width=32, start_frame=3, allow_longer=True)
    assert loaded.shape == (5, 32, 32)
    for k in range(5):
        expected = ((3 + k) * 20) / 255.0
        assert abs(float(loaded[k].mean()) - expected) < 0.03

    # PNG single-image mask broadcast still works identically with start_frame > 0.
    png_bin = tmp_path / "bin.png"
    assert cv2.imwrite(str(png_bin), np.full((16, 16), 1, dtype=np.uint8))
    loaded_png = cli._load_occlusion_mask(png_bin, num_frames=4, height=16, width=16, start_frame=3)
    assert loaded_png.shape == (4, 16, 16)
    assert float(loaded_png.min()) == 1.0 and float(loaded_png.max()) == 1.0

    # Placeholder video file for exact deterministic _FakeCap edge-case tests.
    fake_vid = tmp_path / "fake.mp4"
    fake_vid.write_bytes(b"placeholder")

    # 0-frame mask video raises ValueError.
    monkeypatch.setattr(cli.cv2, "VideoCapture", _make_fake_cap_factory([]))
    with pytest.raises(ValueError, match="0 frames"):
        cli._load_occlusion_mask(fake_vid, num_frames=3, height=4, width=4, start_frame=0)

    # 1-frame binary {0, 1} singleton broadcasts as 1.0 regardless of start_frame.
    monkeypatch.setattr(cli.cv2, "VideoCapture", _make_fake_cap_factory([np.full((4, 4, 3), 1, dtype=np.uint8)]))
    s_bin = cli._load_occlusion_mask(fake_vid, num_frames=7, height=4, width=4, start_frame=5)
    assert s_bin.shape == (7, 4, 4)
    assert float(s_bin.min()) == 1.0 and float(s_bin.max()) == 1.0

    # 2-frame mask video with start_frame=0, num_frames=1: allow_longer=False rejects (peeked frame 1 is excess).
    two_frames = [
        np.full((4, 4, 3), 1, dtype=np.uint8),
        np.full((4, 4, 3), 255, dtype=np.uint8),
    ]
    monkeypatch.setattr(cli.cv2, "VideoCapture", _make_fake_cap_factory(two_frames))
    with pytest.raises(ValueError, match="more than 1"):
        cli._load_occlusion_mask(fake_vid, num_frames=1, height=4, width=4, start_frame=0, allow_longer=False)

    # Same 2-frame video with allow_longer=True succeeds with frame 0 only.
    monkeypatch.setattr(cli.cv2, "VideoCapture", _make_fake_cap_factory(two_frames))
    one_ok = cli._load_occlusion_mask(fake_vid, num_frames=1, height=4, width=4, start_frame=0, allow_longer=True)
    assert one_ok.shape == (1, 4, 4) and float(one_ok[0, 0, 0]) == 1.0

    # 2-frame video with start_frame=1, num_frames=1, allow_longer=False succeeds with frame 1 only.
    monkeypatch.setattr(cli.cv2, "VideoCapture", _make_fake_cap_factory(two_frames))
    one_s1 = cli._load_occlusion_mask(fake_vid, num_frames=1, height=4, width=4, start_frame=1, allow_longer=False)
    assert one_s1.shape == (1, 4, 4) and float(one_s1[0, 0, 0]) == 1.0

    # 3-frame video with start_frame=1, num_frames=1, allow_longer=False rejects (frame 2 is excess).
    three_frames = [
        np.full((4, 4, 3), 10, dtype=np.uint8),
        np.full((4, 4, 3), 128, dtype=np.uint8),
        np.full((4, 4, 3), 250, dtype=np.uint8),
    ]
    monkeypatch.setattr(cli.cv2, "VideoCapture", _make_fake_cap_factory(three_frames))
    with pytest.raises(ValueError, match="more than 1"):
        cli._load_occlusion_mask(fake_vid, num_frames=1, height=4, width=4, start_frame=1, allow_longer=False)

    # 2-frame video with start_frame=4, num_frames=5 rejects (0 readable frames past start_frame).
    monkeypatch.setattr(cli.cv2, "VideoCapture", _make_fake_cap_factory(two_frames))
    with pytest.raises(ValueError, match="0 readable frame"):
        cli._load_occlusion_mask(fake_vid, num_frames=5, height=4, width=4, start_frame=4, allow_longer=False)

    # global_max scaling on sliced multi-frame video: frame 1 has max=1, frame 2 has max=255.
    mixed_frames = [
        np.full((4, 4, 3), 200, dtype=np.uint8),
        np.full((4, 4, 3), 1, dtype=np.uint8),
        np.full((4, 4, 3), 255, dtype=np.uint8),
    ]
    monkeypatch.setattr(cli.cv2, "VideoCapture", _make_fake_cap_factory(mixed_frames))
    sliced = cli._load_occlusion_mask(fake_vid, num_frames=2, height=4, width=4, start_frame=1, allow_longer=False)
    assert math.isclose(float(sliced[0, 0, 0]), 1.0 / 255.0, abs_tol=1e-6)
    assert math.isclose(float(sliced[1, 0, 0]), 1.0, abs_tol=1e-6)

    # Invalid non-positive num_frames raises ValueError.
    with pytest.raises(ValueError, match="positive num_frames"):
        cli._load_occlusion_mask(fake_vid, num_frames=0, height=4, width=4)
