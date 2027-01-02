"""Standalone CLI for ComfyUI-NatuPy (no ComfyUI or PyTorch required).

Supports:
- Adult-only video-to-video physics warp (MP4/MOV/MKV/WEBM -> MP4 with lossless audio passthrough via ffmpeg)
- Still-image to animated canvas MP4 generation
- Read-only multi-person / shot inspection (`--inspect`) with `#0/#1` labels
- Scientific verification guide video export (`--guide-out`: ruler grid, REF/live dY lines, |Diff|x6 PiP, live waveform)
- Prompt-only NatuPy physics clause translation (`--prompt-only`)
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Sequence

import cv2
import numpy as np

from . import __version__
from .advisor import AdvisorResult, query_semantic_advisor, select_advisor_frame_indices_by_shot
from .perception.protocol import _safe_cast_to_f32
from .physics import ACTIVITIES, CONDITIONS, simulate_from_activity
from .prompt_gate import check_minor_guard, evaluate_and_inject_prompt, evaluate_prompt_gate
from .temporal.pipeline import analyze_video_track_streaming, iter_track_debug_frames_u8
from .tracker import BG_LOCK_MODES, TrackAnalysisResult, analyze_video_track
from .warp import WARP_MODES, WarpResult, warp_still_image_canvas, warp_video_self_refine
from .warp.pipeline import StreamWarpResult, _tilt_rad_for_yaw, stream_warp_video_self_refine
from .warp.tps import (
    _side_visibility_weights_for_yaw,
    _signed_dy_from_roi,
    _thorax_origin_from_anchor,
    compute_frontal_x_scale,
    get_canonical_rest,
    project_primary_n3_lobe_xy,
    select_primary_n3_side,
)

_BG_LOCK_CHOICES: tuple[str, ...] = tuple(
    dict.fromkeys(("auto", "external_only", "strict_interior", "off", *BG_LOCK_MODES))
)

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
_VIDEO_OUT_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".m4v"}
_FFMPEG_PRESETS = ("ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow")
_CONTAINER_COPY_AUDIO_CODECS: dict[str, frozenset[str]] = {
    ".mp4": frozenset({"aac", "mp3", "ac3", "eac3", "alac"}),
    ".m4v": frozenset({"aac", "mp3", "ac3", "eac3", "alac"}),
    ".mov": frozenset({"aac", "mp3", "ac3", "eac3", "alac", "pcm_s16le", "pcm_s24le", "pcm_s16be", "pcm_s24be", "pcm_f32le"}),
    ".avi": frozenset({"mp3", "ac3", "pcm_s16le", "aac"}),
}
_FASTSTART_EXTS = frozenset({".mp4", ".mov", ".m4v"})
_MAX_POSE_JSON_BYTES = 50 * 1024 * 1024  # 50 MiB safety cap
_MAX_FRAME_ARG = 10_000_000


_ORIG_ANALYZE_VIDEO_TRACK = analyze_video_track
_ORIG_WARP_VIDEO_SELF_REFINE = warp_video_self_refine


def _trim_process_heap() -> None:
    """Release freed glibc arena pages back to the OS on Linux (safe no-op elsewhere)."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def _is_image_path(path: Path) -> bool:
    return path.suffix.lower() in _IMAGE_EXTS


def _load_media_u8(
    path: Path,
    *,
    start_frame: int = 0,
    end_frame: int | None = None,
    max_frames: int = 600,
    fps_override: float | None = None,
) -> tuple[np.ndarray, float, float, bool]:
    """Load an image or video directly into uint8 RGB [0, 255] shape (B, H, W, 3) with minimal peak RAM.

    Returns (frames_rgb_u8, fps, src_fps, is_still_image).
    """
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    path_abs = str(path.resolve())
    if _is_image_path(path):
        bgr = cv2.imread(path_abs, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to decode image file: {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        fps = float(fps_override) if (fps_override is not None and fps_override > 0.0) else 24.0
        return (rgb[None, ...], fps, fps, True)

    cap = cv2.VideoCapture(path_abs)
    if not cap.isOpened():
        raise ValueError(f"Failed to open video file: {path}")
    try:
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(src_fps) or src_fps <= 0.1 or src_fps > 240.0:
            src_fps = 24.0
        fps = float(fps_override) if (fps_override is not None and fps_override > 0.0) else src_fps

        start_idx = max(0, int(start_frame))
        # Estimate target frame count BEFORE seeking to preallocate a single contiguous buffer (avoids 2x peak RAM spike!)
        total_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        rem_est = max(0, total_est - start_idx) if total_est > 0 else 0
        if end_frame is not None:
            end_rem = max(0, int(end_frame) - start_idx)
            rem_est = min(rem_est, end_rem) if rem_est > 0 else end_rem
        if max_frames > 0:
            rem_est = min(rem_est, int(max_frames)) if rem_est > 0 else int(max_frames)

        # Frame-exact start_frame seeking (prevents keyframe snap desync with sequential mask readers!)
        seek_eof = False
        if start_idx > 0:
            def _grab_advance(c: Any, n_skip: int) -> bool:
                has_grab = hasattr(c, "grab")
                for _ in range(n_skip):
                    if has_grab:
                        if not c.grab():
                            return False
                    else:
                        ok_s, _ = c.read()
                        if not ok_s:
                            return False
                return True

            if start_idx <= 300:
                if not _grab_advance(cap, start_idx):
                    seek_eof = True
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_idx))
                pos = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES) or 0))
                if pos == start_idx:
                    pass
                elif 0 <= pos < start_idx:
                    if not _grab_advance(cap, start_idx - pos):
                        seek_eof = True
                else:
                    # Backend overshot or misreported seek -> reopen cleanly from 0 and grab exact frames
                    cap.release()
                    cap = cv2.VideoCapture(path_abs)
                    if not cap.isOpened():
                        raise ValueError(f"Failed to reopen video file for exact seek: {path}")
                    if not _grab_advance(cap, start_idx):
                        seek_eof = True

        arr_u8: np.ndarray | None = None
        extra_frames: list[np.ndarray] = []
        count = 0
        cur_idx = start_idx
        while not seek_eof:
            if end_frame is not None and cur_idx >= end_frame:
                break
            if max_frames > 0 and count >= max_frames:
                break
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            if arr_u8 is None:
                h_f, w_f, c_f = bgr.shape
                if 1 <= rem_est <= 10000:
                    arr_u8 = np.empty((rem_est, h_f, w_f, c_f), dtype=np.uint8)
                    cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB, dst=arr_u8[0])
                    count = 1
                else:
                    extra_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    count = 1
            elif count < arr_u8.shape[0]:
                cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB, dst=arr_u8[count])
                count += 1
            else:
                extra_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                count += 1
            cur_idx += 1
    finally:
        cap.release()

    if count == 0:
        raise ValueError(f"No readable video frames in {path} (start_frame={start_frame}, end_frame={end_frame}).")
    if arr_u8 is None:
        h, w, c = extra_frames[0].shape
        arr_u8 = np.empty((count, h, w, c), dtype=np.uint8)
        for idx in range(count):
            arr_u8[idx] = extra_frames[idx]
            extra_frames[idx] = None  # type: ignore[assignment]
        extra_frames.clear()
    elif extra_frames:
        n_base = arr_u8.shape[0]
        full = np.empty((count, arr_u8.shape[1], arr_u8.shape[2], arr_u8.shape[3]), dtype=np.uint8)
        full[:n_base] = arr_u8
        del arr_u8
        for k_e, fr_e in enumerate(extra_frames):
            full[n_base + k_e] = fr_e
            extra_frames[k_e] = None  # type: ignore[assignment]
        extra_frames.clear()
        arr_u8 = full
    elif count < arr_u8.shape[0]:
        # Shrink view (untouched tail pages remain demand-paged zero unless heavily oversized)
        arr_u8 = arr_u8[:count].copy() if count * 4 < arr_u8.shape[0] * 3 else arr_u8[:count]
    return (arr_u8, fps, src_fps, False)


class _SequentialVideoReader:
    """Frame-exact sequential RGB uint8 video reader (same start/end/max_frames semantics as _load_media_u8)."""

    def __init__(
        self,
        path: Path,
        *,
        start_frame: int = 0,
        end_frame: int | None = None,
        max_frames: int = 0,
    ) -> None:
        self.path = path
        self.path_abs = str(path.resolve())
        self.start_frame = max(0, int(start_frame))
        self.end_frame = int(end_frame) if end_frame is not None else None
        self.max_frames = int(max_frames)
        self._cap: Any = None
        self._cur_idx = self.start_frame
        self._count = 0
        self._exhausted = False

    def _grab_advance(self, cap: Any, n_skip: int) -> bool:
        has_grab = hasattr(cap, "grab")
        for _ in range(n_skip):
            if has_grab:
                if not cap.grab():
                    return False
            else:
                ok_s, _ = cap.read()
                if not ok_s:
                    return False
        return True

    def _open(self) -> None:
        if not self.path.is_file():
            raise FileNotFoundError(f"Input file not found: {self.path}")
        cap = cv2.VideoCapture(self.path_abs)
        if not cap.isOpened():
            raise ValueError(f"Failed to open video file: {self.path}")
        start_idx = self.start_frame
        seek_eof = False
        # Frame-exact sequential grab advance from frame 0 (safe on BOTH CFR and VFR videos;
        # CAP_PROP_POS_FRAMES can land on wrong timestamps on VFR containers while misreporting pos).
        if start_idx > 0:
            if not self._grab_advance(cap, start_idx):
                seek_eof = True
        self._cap = cap
        self._cur_idx = start_idx
        self._count = 0
        self._exhausted = bool(seek_eof)

    def __iter__(self) -> "_SequentialVideoReader":
        return self

    def __next__(self) -> np.ndarray:
        if self._exhausted:
            self.close()
            raise StopIteration
        if self._cap is None:
            self._open()
        if self._exhausted:
            self.close()
            raise StopIteration
        if self.end_frame is not None and self._cur_idx >= self.end_frame:
            self.close()
            raise StopIteration
        if self.max_frames > 0 and self._count >= self.max_frames:
            self.close()
            raise StopIteration
        ok, bgr = self._cap.read()
        if not ok or bgr is None:
            self.close()
            raise StopIteration
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self._cur_idx += 1
        self._count += 1
        return rgb

    def close(self) -> None:
        cap = self._cap
        if cap is not None:
            self._cap = None
            try:
                cap.release()
            except Exception:
                pass
        self._exhausted = True

    def __del__(self) -> None:
        self.close()


def _probe_video_stream_info(
    path: Path,
    *,
    start_frame: int = 0,
    end_frame: int | None = None,
    max_frames: int = 600,
) -> tuple[int, int, int, float]:
    """Return (num_frames, height, width, src_fps) using frame-exact seeking + grab counting (zero frame buffering)."""
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    path_abs = str(path.resolve())
    cap = cv2.VideoCapture(path_abs)
    if not cap.isOpened():
        raise ValueError(f"Failed to open video file: {path}")
    try:
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(src_fps) or src_fps <= 0.1 or src_fps > 240.0:
            src_fps = 24.0
        start_idx = max(0, int(start_frame))

        def _grab_advance(c: Any, n_skip: int) -> bool:
            has_grab = hasattr(c, "grab")
            for _ in range(n_skip):
                if has_grab:
                    if not c.grab():
                        return False
                else:
                    ok_s, _ = c.read()
                    if not ok_s:
                        return False
            return True

        seek_eof = False
        if start_idx > 0:
            if not _grab_advance(cap, start_idx):
                seek_eof = True

        count = 0
        cur_idx = start_idx
        h_f = w_f = 0
        has_grab = hasattr(cap, "grab")
        while not seek_eof:
            if end_frame is not None and cur_idx >= int(end_frame):
                break
            if max_frames > 0 and count >= int(max_frames):
                break
            if count == 0:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                h_f, w_f = int(bgr.shape[0]), int(bgr.shape[1])
                count = 1
            else:
                if has_grab:
                    if not cap.grab():
                        break
                else:
                    ok_s, _ = cap.read()
                    if not ok_s:
                        break
                count += 1
            cur_idx += 1
    finally:
        cap.release()
    if count == 0:
        raise ValueError(f"No readable video frames in {path} (start_frame={start_frame}, end_frame={end_frame}).")
    return (count, h_f, w_f, src_fps)


def _mask_video_is_singleton(mask_path: Path) -> bool:
    """Detect true 1-frame mask videos (must not misclassify truncated multi-frame masks as singleton)."""
    cap = cv2.VideoCapture(str(mask_path.resolve()))
    if not cap.isOpened():
        return False
    try:
        ok0, _ = cap.read()
        if not ok0:
            return False
        ok1, _ = cap.read()
        return not bool(ok1)
    finally:
        cap.release()


def _load_mask_for_streaming(
    mask_path: Path,
    *,
    num_frames: int,
    height: int,
    width: int,
    start_frame: int = 0,
    allow_longer: bool = False,
) -> np.ndarray:
    """Load mask as 2D uint8 for singleton image/1-frame video (zero broadcast RAM) or (B,H,W) uint8 for multi-frame."""
    if not mask_path.is_file():
        raise FileNotFoundError(f"Occlusion mask file not found: {mask_path}")
    if _is_image_path(mask_path):
        arr1 = _load_occlusion_mask(
            mask_path,
            num_frames=1,
            height=height,
            width=width,
            start_frame=0,
            allow_longer=True,
            as_uint8=True,
        )
        return arr1[0]
    if _mask_video_is_singleton(mask_path):
        arr1 = _load_occlusion_mask(
            mask_path,
            num_frames=1,
            height=height,
            width=width,
            start_frame=0,
            allow_longer=True,
            as_uint8=True,
        )
        return arr1[0]
    return _load_occlusion_mask(
        mask_path,
        num_frames=num_frames,
        height=height,
        width=width,
        start_frame=start_frame,
        allow_longer=allow_longer,
        as_uint8=True,
    )


def _normalize_gray_mask_u8(gray: np.ndarray) -> np.ndarray:
    """Normalize uint8 grayscale mask: {0, 1} stays binary {0.0, 1.0}; max > 1 scales by 1/255."""
    if gray.dtype == np.uint8 and int(gray.max()) <= 1:
        return gray.astype(np.float32)
    return np.clip(gray.astype(np.float32) / 255.0, 0.0, 1.0)


def _load_occlusion_mask(
    mask_path: Path,
    *,
    num_frames: int,
    height: int,
    width: int,
    start_frame: int = 0,
    allow_longer: bool = False,
    as_uint8: bool = False,
) -> np.ndarray:
    """Stream-load an external grayscale occlusion/person mask (image or video) aligned to (B, H, W).

    Streams directly into a single preallocated uint8 buffer (5x lower peak RAM than list + float32!).
    Returns uint8 (preserving {0, 1} binary when unresized and expanding {0, 1} to {0, 255} before
    resizing) when `as_uint8=True`, else float32 [0, 1].
    Permits a single image, a singleton (1-frame) mask video broadcast to `num_frames` regardless of
    `start_frame`, or a multi-frame mask video matching `num_frames` from `start_frame` (when
    `allow_longer=True`, reads the exact slice starting at `start_frame`).
    Mismatched multi-frame mask videos raise ValueError instead of silently padding with the last frame.
    """
    if not mask_path.is_file():
        raise FileNotFoundError(f"Occlusion mask file not found: {mask_path}")
    if num_frames <= 0:
        raise ValueError(f"Expected positive num_frames for occlusion mask, got {num_frames}.")

    mask_abs = str(mask_path.resolve())
    if _is_image_path(mask_path):
        gray = cv2.imread(mask_abs, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Failed to decode occlusion mask image: {mask_path}")
        if as_uint8:
            if gray.shape == (height, width):
                g_out = gray
            else:
                g_src = (
                    (gray > 0).astype(np.uint8) * np.uint8(255)
                    if (gray.dtype == np.uint8 and gray.size > 0 and int(gray.max()) <= 1)
                    else gray
                )
                g_out = cv2.resize(g_src, (width, height), interpolation=cv2.INTER_LINEAR)
            return np.repeat(g_out[None, ...], num_frames, axis=0)
        m0 = _normalize_gray_mask_u8(gray)
        if m0.shape != (height, width):
            m0 = cv2.resize(m0, (width, height), interpolation=cv2.INTER_LINEAR)
        return np.repeat(np.clip(m0, 0.0, 1.0)[None, ...], num_frames, axis=0)

    start_idx = max(0, int(start_frame))
    cap = cv2.VideoCapture(mask_abs)
    if not cap.isOpened():
        raise ValueError(f"Failed to open occlusion mask video: {mask_path}")

    buf_u8 = np.empty((num_frames, height, width), dtype=np.uint8)
    n_read = 0
    global_max = 0
    expanded_indices: list[int] = []
    is_singleton = False
    has_extra_frame = False
    try:
        # Read frame 0 and peek frame 1 BEFORE advancing to start_idx so truncated multi-frame
        # mask videos are never misclassified as singletons (and true 1-frame videos still broadcast).
        ok0, bgr0 = cap.read()
        if not ok0 or bgr0 is None:
            raise ValueError(f"Mask video has 0 frames: {mask_path}")
        ok1, bgr1 = cap.read()

        def _store_bgr(bgr_frame: np.ndarray) -> None:
            nonlocal n_read, global_max
            g = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
            g_max = int(g.max()) if g.size > 0 else 0
            needs_resize = g.shape != (height, width)
            if g_max > 1:
                if global_max <= 1 and expanded_indices:
                    # Earlier frames were provisionally expanded from {0, 1} -> {0, 255} for resizing,
                    # but this video actually uses [0..255] scale -> revert those frames.
                    for prev_i in expanded_indices:
                        buf_u8[prev_i] = (buf_u8[prev_i] >= np.uint8(128)).astype(np.uint8)
                    expanded_indices.clear()
                if g_max > global_max:
                    global_max = g_max
                g_src = g
            elif global_max <= 1 and g_max == 1 and (needs_resize or expanded_indices):
                if not expanded_indices and n_read > 0:
                    for prev_i in range(n_read):
                        if int(buf_u8[prev_i].max()) == 1:
                            buf_u8[prev_i] *= np.uint8(255)
                            expanded_indices.append(prev_i)
                global_max = 1
                g_src = (g > 0).astype(np.uint8) * np.uint8(255)
                expanded_indices.append(n_read)
            else:
                if g_max > global_max:
                    global_max = g_max
                g_src = g
            if needs_resize:
                cv2.resize(g_src, (width, height), dst=buf_u8[n_read], interpolation=cv2.INTER_LINEAR)
            else:
                buf_u8[n_read] = g_src
            n_read += 1

        if not ok1 or bgr1 is None:
            is_singleton = True
            _store_bgr(bgr0)
        else:
            if start_idx == 0:
                _store_bgr(bgr0)
            if start_idx <= 1 and n_read < num_frames:
                _store_bgr(bgr1)
            elif start_idx == 0 and num_frames == 1 and not allow_longer:
                has_extra_frame = True

            skip_eof = False
            for _ in range(2, start_idx):
                ok_skip, bgr_skip = cap.read()
                if not ok_skip or bgr_skip is None:
                    skip_eof = True
                    break

            if not skip_eof:
                while n_read < num_frames:
                    ok, bgr = cap.read()
                    if not ok or bgr is None:
                        break
                    _store_bgr(bgr)

            if n_read == num_frames and not allow_longer and not has_extra_frame:
                ok_extra, bgr_extra = cap.read()
                if ok_extra and bgr_extra is not None:
                    has_extra_frame = True
    finally:
        cap.release()

    if n_read == 0:
        raise ValueError(
            f"Mask video {mask_path} has 0 readable frame(s) from start_frame={start_idx}, "
            f"expected {num_frames} frames."
        )
    if not is_singleton and n_read != num_frames:
        raise ValueError(
            f"Mask video {mask_path} has {n_read} readable frame(s) from start_frame={start_idx}, "
            f"expected 1 (singleton) or {num_frames} frames."
        )
    if has_extra_frame:
        raise ValueError(
            f"Mask video {mask_path} has more than {num_frames} readable frames from start_frame={start_idx}; "
            f"expected 1 (singleton) or exactly {num_frames} frames for an untrimmed clip."
        )

    if is_singleton and num_frames > 1:
        buf_u8[1:] = buf_u8[0]

    if as_uint8:
        return buf_u8

    is_binary_u8 = (global_max <= 1) and (not expanded_indices)
    out = buf_u8.astype(np.float32)
    if not is_binary_u8:
        out *= np.float32(1.0 / 255.0)
    np.clip(out, np.float32(0.0), np.float32(1.0), out=out)
    return out


def _parse_ffprobe_duration_sec(val: Any) -> float | None:
    """Parse either float seconds or HH:MM:SS.ffffff (MKV/WebM DURATION tag) into finite seconds."""
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.upper() == "N/A":
        return None
    try:
        f = float(s)
        return f if math.isfinite(f) and f >= 0.0 else None
    except ValueError:
        pass
    parts = s.split(":")
    if len(parts) == 3:
        try:
            hh, mm, ss = float(parts[0]), float(parts[1]), float(parts[2])
            tot = hh * 3600.0 + mm * 60.0 + ss
            return tot if math.isfinite(tot) and tot >= 0.0 else None
        except ValueError:
            return None
    return None


def _probe_audio_stream(audio_source: Path, start_sec: float = 0.0) -> tuple[bool | None, str | None]:
    """Return (has_audio, codec_name) in a single ffprobe call: True if audio extends past start_sec, False if absent/EOF, None if unavailable."""
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin is None or not audio_source.is_file():
        return (None, None)
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=codec_type,codec_name,duration:stream_tags=DURATION,duration:format=duration",
                "-of",
                "json",
                str(audio_source.resolve()),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=15.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return (None, None)
    if proc.returncode != 0:
        return (None, None)
    try:
        info = json.loads(proc.stdout.decode("utf-8", errors="replace"))
    except ValueError:
        return (None, None)
    streams = info.get("streams") or []
    if not streams:
        return (False, None)
    st0 = streams[0]
    tags = st0.get("tags") or {}
    # Prefer stream duration, then MKV/WebM stream DURATION tag, then container format duration
    dur = (
        _parse_ffprobe_duration_sec(st0.get("duration"))
        or _parse_ffprobe_duration_sec(tags.get("DURATION"))
        or _parse_ffprobe_duration_sec(tags.get("duration"))
        or _parse_ffprobe_duration_sec((info.get("format") or {}).get("duration"))
    )
    if dur is not None and start_sec >= dur - 1e-3:
        return (False, None)
    raw_codec = st0.get("codec_name")
    codec_name = str(raw_codec).strip().lower() if isinstance(raw_codec, str) and raw_codec.strip() else None
    return (True, codec_name)


def _probe_audio_available(audio_source: Path, start_sec: float = 0.0) -> bool | None:
    """Return True if audio_source has an audio stream extending past start_sec, False if absent/past EOF, or None if ffprobe unavailable."""
    has_audio, _ = _probe_audio_stream(audio_source, start_sec=start_sec)
    return has_audio


def _probe_encoded_video_frames(video_path: Path) -> int:
    """Return encoded video frame count (0 if missing/empty/unreadable), using ffprobe then OpenCV grab() fallback."""
    if not video_path.is_file():
        return 0
    try:
        if video_path.stat().st_size <= 0:
            return 0
    except OSError:
        return 0

    src_abs = str(video_path.resolve())
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin is not None:
        for args_probe in (
            [ffprobe_bin, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames", "-of", "csv=p=0", src_abs],
            [ffprobe_bin, "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", src_abs],
        ):
            try:
                proc = subprocess.run(args_probe, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15.0, check=False)
            except (OSError, subprocess.TimeoutExpired):
                break
            if proc.returncode == 0:
                raw = proc.stdout.decode("utf-8", errors="replace").strip().splitlines()
                if raw:
                    val = raw[0].strip().rstrip(",")
                    if val.isdigit():
                        return int(val)

    # Independent OpenCV verification when ffprobe is unavailable or cannot read stream frame count
    cap = cv2.VideoCapture(src_abs)
    if not cap.isOpened():
        return 0
    n_cv = 0
    try:
        while cap.grab():
            n_cv += 1
    finally:
        cap.release()
    return n_cv


def _apply_umask_file_mode(path: Path) -> None:
    """Replace mkstemp's 0600 mode with standard process-umask permissions (typically 0644)."""
    try:
        cur_umask = os.umask(0o022)
        os.umask(cur_umask)
        os.chmod(str(path), 0o666 & ~cur_umask)
    except OSError:
        pass


def _frame_to_rgb_u8(frame: np.ndarray) -> np.ndarray:
    """Convert a single (H, W, 3) uint8 or float32 [0, 1] RGB frame to contiguous uint8 without RuntimeWarning."""
    if frame.dtype == np.uint8:
        return np.ascontiguousarray(frame)
    f32 = np.nan_to_num(_safe_cast_to_f32(frame), nan=0.0, posinf=1.0, neginf=0.0)
    return np.ascontiguousarray(
        np.clip(np.rint(np.clip(f32, np.float32(0.0), np.float32(1.0)) * np.float32(255.0)), 0.0, 255.0).astype(
            np.uint8
        )
    )


def _probe_video_trim_pts(
    video_path: Path,
    start_frame: int,
    num_frames: int,
) -> tuple[float | None, float | None]:
    """Return exact (start_sec, duration_sec) from sorted non-discarded video packet PTS relative to container start (VFR, edit lists, delayed video)."""
    sf = int(start_frame)
    b = int(num_frames)
    if sf < 0 or b <= 0 or not video_path.is_file():
        return (None, None)
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin is None:
        return (None, None)
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "format=start_time:packet=pts_time,dts_time,flags",
                "-of",
                "compact=p=1",
                str(video_path.resolve()),
            ],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return (None, None)
    if proc.returncode != 0 or not proc.stdout:
        return (None, None)
    fmt_start: float | None = None
    pts_vals: list[float] = []
    for line in proc.stdout.splitlines():
        s = line.strip()
        if not s:
            continue
        parts = s.split("|")
        section = parts[0].strip()
        kv: dict[str, str] = {}
        for part in parts[1:]:
            if "=" in part:
                k, val = part.split("=", 1)
                kv[k.strip()] = val.strip()
        if section == "format":
            st_tok = kv.get("start_time", "")
            if st_tok and st_tok != "N/A":
                try:
                    fv = float(st_tok)
                    if math.isfinite(fv):
                        fmt_start = fv
                except ValueError:
                    pass
            continue
        # Exclude MP4/MOV edit-list preroll/postroll discarded packets (AV_PKT_FLAG_DISCARD = 'D')
        if "D" in kv.get("flags", ""):
            continue
        tok = kv.get("pts_time", "")
        if not tok or tok == "N/A":
            tok = kv.get("dts_time", "")
        if not tok or tok == "N/A":
            continue
        try:
            v = float(tok)
        except ValueError:
            continue
        if math.isfinite(v):
            pts_vals.append(v)
    if len(pts_vals) <= sf:
        return (None, None)
    pts_vals.sort()
    if fmt_start is not None and math.isfinite(fmt_start) and fmt_start <= pts_vals[0]:
        # Ignore tiny negative AAC priming delay when video itself starts at >= 0.0
        base_start = 0.0 if (pts_vals[0] >= 0.0 and -0.1 < fmt_start < 0.0) else fmt_start
    else:
        base_start = pts_vals[0]
    t0 = max(0.0, pts_vals[sf] - base_start)
    if sf == 0 and t0 < 1e-3:
        t0 = 0.0
    end_idx = sf + b
    if end_idx < len(pts_vals):
        dur = pts_vals[end_idx] - pts_vals[sf]
    elif len(pts_vals) >= 2:
        last_dt = max(1e-3, pts_vals[-1] - pts_vals[-2])
        dur = (pts_vals[-1] - pts_vals[sf]) + last_dt
    else:
        dur = None
    if dur is not None and (not math.isfinite(dur) or dur <= 0.0):
        dur = None
    return (t0, dur)


def _audio_codec_copy_compatible(codec_name: str | None, out_suffix: str) -> bool:
    """Return True if `codec_name` can be losslessly stream-copied into `out_suffix`, False if transcode to AAC is safer."""
    if not codec_name:
        return True
    allowed = _CONTAINER_COPY_AUDIO_CODECS.get(out_suffix.lower())
    if allowed is None:
        return True
    return codec_name.lower() in allowed


def _write_video_stream_atomic(
    frame_iter_factory: Callable[[], Iterator[np.ndarray]],
    *,
    num_frames: int,
    width: int,
    height: int,
    out_path: Path,
    fps: float,
    audio_source: Path | None = None,
    crf: int = 18,
    preset: str = "medium",
    start_frame: int = 0,
    audio_fps: float | None = None,
    timeout_s_override: float | None = None,
) -> dict[str, Any]:
    """Stream uint8 RGB frames one-by-one into ffmpeg (or OpenCV fallback) atomically, avoiding multi-GB copies."""
    b, h, w = int(num_frames), int(height), int(width)
    if b <= 0 or h <= 0 or w <= 0:
        raise ValueError(f"Expected positive video dimensions, got ({b}, {h}, {w}).")

    out_abs = out_path.resolve()
    out_abs.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_abs.suffix or ".mp4"
    suffix_low = suffix.lower()

    fd, tmp_name = tempfile.mkstemp(prefix=".natupy_tmp_", suffix=suffix, dir=str(out_abs.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)

    ffmpeg_bin = shutil.which("ffmpeg")
    audio_muxed = False
    encoder_used = "opencv_mp4v"

    want_audio = audio_source is not None and audio_source.is_file()
    start_sec = (start_frame / audio_fps) if (start_frame > 0 and audio_fps and audio_fps > 0.0) else 0.0
    duration_sec = b / max(float(fps), 1e-3)
    if want_audio and audio_source is not None:
        pts_start, _ = _probe_video_trim_pts(audio_source, start_frame, b)
        if pts_start is not None:
            start_sec = pts_start
    audio_src_codec: str | None = None
    if want_audio and audio_source is not None:
        probed, audio_src_codec = _probe_audio_stream(audio_source, start_sec=start_sec)
        if probed is False:
            want_audio = False

    timeout_s = float(timeout_s_override) if timeout_s_override is not None else max(60.0, b * 0.5)
    prefer_aac_for_trim = start_sec > 0.0 and suffix_low in {".mkv", ".avi"}
    skip_audio_copy = prefer_aac_for_trim or not _audio_codec_copy_compatible(audio_src_codec, suffix_low)
    preset_eff = preset if preset in _FFMPEG_PRESETS else "medium"
    need_even_pad = (w % 2 != 0) or (h % 2 != 0)
    out_w = (w + 1) // 2 * 2 if need_even_pad else w
    out_h = (h + 1) // 2 * 2 if need_even_pad else h
    use_faststart = suffix_low in _FASTSTART_EXTS
    tag_bt709 = h >= 720

    try:
        if ffmpeg_bin is not None:
            vf_even = "pad=ceil(iw/2)*2:ceil(ih/2)*2"
            crf_clamped = max(0, min(51, int(crf)))

            def _run_ffmpeg_stream(with_audio: bool, audio_codec: str = "copy") -> tuple[int, str]:
                cmd: list[str] = [
                    ffmpeg_bin,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-vcodec",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{w}x{h}",
                    "-r",
                    f"{fps:.6f}",
                    "-i",
                    "-",
                ]
                if with_audio and audio_source is not None and audio_source.is_file():
                    src_abs = str(audio_source.resolve())
                    if start_sec > 0.0:
                        cmd.extend(["-ss", f"{start_sec:.6f}"])
                    # Apply -t strictly as an input option on the audio source (NEVER on output and NEVER -shortest)
                    # so piped rawvideo 0:v:0 is never truncated and audio matches CFR video duration b/fps!
                    cmd.extend(["-t", f"{duration_sec:.6f}", "-i", src_abs, "-map", "0:v:0", "-map", "1:a?"])
                else:
                    cmd.extend(["-map", "0:v:0", "-an"])
                if need_even_pad:
                    cmd.extend(["-vf", vf_even])
                cmd.extend(["-c:v", "libx264", "-preset", preset_eff, "-pix_fmt", "yuv420p", "-crf", str(crf_clamped)])
                if tag_bt709:
                    cmd.extend(["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"])
                if with_audio and audio_source is not None and audio_source.is_file():
                    if audio_codec == "copy":
                        cmd.extend(["-c:a", "copy"])
                    else:
                        cmd.extend(["-c:a", "aac", "-b:a", "192k"])
                        if prefer_aac_for_trim:
                            cmd.extend(["-avoid_negative_ts", "make_zero"])
                if use_faststart:
                    cmd.extend(["-movflags", "+faststart"])
                cmd.append(str(tmp_path))
                popen_kw: dict[str, Any] = {
                    "stdin": subprocess.PIPE,
                    "stdout": subprocess.DEVNULL,
                    "stderr": subprocess.PIPE,
                    "bufsize": 4 * 1024 * 1024,
                }
                if os.name == "posix":
                    popen_kw["start_new_session"] = True
                proc = subprocess.Popen(cmd, **popen_kw)
                stderr_chunks: list[bytes] = []

                def _kill_proc_tree() -> None:
                    try:
                        if os.name == "posix" and proc.pid > 0:
                            os.killpg(proc.pid, signal.SIGKILL)
                        else:
                            proc.kill()
                    except OSError:
                        try:
                            proc.kill()
                        except OSError:
                            pass

                def _drain_stderr() -> None:
                    if proc.stderr is not None:
                        try:
                            stderr_chunks.append(proc.stderr.read())
                        except OSError:
                            pass

                t_err = threading.Thread(target=_drain_stderr, daemon=True)
                t_err.start()
                timed_out = [False]
                io_lock = threading.Lock()
                io_state: dict[str, Any] = {
                    "active": False,
                    "start": 0.0,
                    "accum": 0.0,
                    "done": False,
                }
                stop_ev = threading.Event()

                def _watchdog_loop() -> None:
                    while not stop_ev.is_set():
                        with io_lock:
                            if io_state["done"]:
                                return
                            elapsed_io = float(io_state["accum"])
                            if io_state["active"]:
                                elapsed_io += time.monotonic() - float(io_state["start"])
                            active_now = bool(io_state["active"])
                        if active_now and elapsed_io >= timeout_s:
                            timed_out[0] = True
                            _kill_proc_tree()
                            return
                        wait_s = min(0.05, max(0.01, timeout_s - elapsed_io)) if active_now else 0.05
                        stop_ev.wait(wait_s)

                t_wd = threading.Thread(target=_watchdog_loop, daemon=True)
                t_wd.start()
                frames_written = 0
                write_error = False
                frame_it: Any = None
                try:
                    frame_it = iter(frame_iter_factory())
                    assert proc.stdin is not None
                    for frm in frame_it:
                        if timed_out[0]:
                            break
                        u8 = _frame_to_rgb_u8(frm)
                        if u8.shape != (h, w, 3):
                            raise RuntimeError(
                                f"ffmpeg frame shape mismatch: expected ({h}, {w}, 3), got {u8.shape}."
                            )
                        payload = memoryview(u8)
                        t_w0 = time.monotonic()
                        with io_lock:
                            io_state["active"] = True
                            io_state["start"] = t_w0
                        try:
                            proc.stdin.write(payload)
                            frames_written += 1
                        except (BrokenPipeError, OSError):
                            write_error = True
                            break
                        finally:
                            t_w1 = time.monotonic()
                            with io_lock:
                                io_state["active"] = False
                                io_state["accum"] = float(io_state["accum"]) + (t_w1 - t_w0)
                                if float(io_state["accum"]) >= timeout_s:
                                    timed_out[0] = True
                        if timed_out[0]:
                            break
                    t_c0 = time.monotonic()
                    with io_lock:
                        io_state["active"] = True
                        io_state["start"] = t_c0
                    try:
                        proc.stdin.close()
                    except OSError:
                        write_error = True
                    finally:
                        t_c1 = time.monotonic()
                        with io_lock:
                            io_state["active"] = False
                            io_state["accum"] = float(io_state["accum"]) + (t_c1 - t_c0)
                    if timed_out[0]:
                        _kill_proc_tree()
                        try:
                            proc.wait(timeout=5.0)
                        except subprocess.TimeoutExpired:
                            pass
                        t_err.join(timeout=2.0)
                        return (-1, "ffmpeg timed out")
                    with io_lock:
                        rem = max(0.5, timeout_s - float(io_state["accum"]))
                        io_state["active"] = True
                        io_state["start"] = time.monotonic()
                    try:
                        rc_wait = proc.wait(timeout=rem)
                    finally:
                        with io_lock:
                            io_state["active"] = False
                    t_err.join(timeout=2.0)
                    err_txt = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
                    if write_error or frames_written != b:
                        return (-1, err_txt or f"incomplete write ({frames_written}/{b} frames)")
                    if rc_wait == 0:
                        enc_frames = _probe_encoded_video_frames(tmp_path)
                        if enc_frames != b:
                            return (-1, f"encoded output frame count mismatch ({enc_frames}/{b})")
                        if tmp_path.is_file() and tmp_path.stat().st_size > 0:
                            cap_ff = cv2.VideoCapture(str(tmp_path))
                            try:
                                if cap_ff.isOpened():
                                    ok_ff, fr_ff = cap_ff.read()
                                    if ok_ff and fr_ff is not None and fr_ff.shape[:2] != (out_h, out_w):
                                        return (
                                            -1,
                                            f"encoded output dimension mismatch ({fr_ff.shape[1]}x{fr_ff.shape[0]} vs {out_w}x{out_h})",
                                        )
                            finally:
                                cap_ff.release()
                    return (rc_wait, err_txt)
                except subprocess.TimeoutExpired:
                    timed_out[0] = True
                    _kill_proc_tree()
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        pass
                    t_err.join(timeout=2.0)
                    return (-1, "ffmpeg timed out")
                finally:
                    with io_lock:
                        io_state["done"] = True
                        io_state["active"] = False
                    stop_ev.set()
                    t_wd.join(timeout=1.0)
                    if frame_it is not None:
                        close_it = getattr(frame_it, "close", None)
                        if callable(close_it):
                            try:
                                close_it()
                            except Exception:
                                pass
                    if proc.poll() is None:
                        _kill_proc_tree()
                        try:
                            proc.wait(timeout=5.0)
                        except subprocess.TimeoutExpired:
                            pass
                    t_err.join(timeout=1.0)
                    for pipe in (proc.stdin, proc.stderr):
                        if pipe is not None:
                            close_fn = getattr(pipe, "close", None)
                            if callable(close_fn):
                                try:
                                    close_fn()
                                except OSError:
                                    pass

            rc = 1
            if want_audio and audio_source is not None:
                if not skip_audio_copy:
                    rc, _ = _run_ffmpeg_stream(with_audio=True, audio_codec="copy")
                    if rc == 0:
                        audio_muxed = _probe_audio_available(tmp_path) is not False
                        encoder_used = "ffmpeg_libx264_audio_copy" if audio_muxed else "ffmpeg_libx264_video_only"
                if rc != 0:
                    rc, _ = _run_ffmpeg_stream(with_audio=True, audio_codec="aac")
                    if rc == 0:
                        audio_muxed = _probe_audio_available(tmp_path) is not False
                        encoder_used = "ffmpeg_libx264_audio_aac" if audio_muxed else "ffmpeg_libx264_video_only"
            if rc != 0:
                rc, _ = _run_ffmpeg_stream(with_audio=False)
                if rc == 0:
                    audio_muxed = False
                    encoder_used = "ffmpeg_libx264_video_only"
                else:
                    ffmpeg_bin = None  # fall through to OpenCV writer cleanly

        if ffmpeg_bin is None:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            pad_b = out_h - h
            pad_r = out_w - w
            writer = cv2.VideoWriter(str(tmp_path), fourcc, float(fps), (out_w, out_h))
            if not writer.isOpened():
                raise RuntimeError(f"OpenCV VideoWriter failed to open: {tmp_path}")
            written_cv = 0
            cv_it: Any = None
            try:
                cv_it = iter(frame_iter_factory())
                for frm in cv_it:
                    u8 = _frame_to_rgb_u8(frm)
                    if u8.shape != (h, w, 3):
                        raise RuntimeError(
                            f"OpenCV VideoWriter frame shape mismatch: expected ({h}, {w}, 3), got {u8.shape}."
                        )
                    bgr = cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)
                    if pad_b > 0 or pad_r > 0:
                        bgr = cv2.copyMakeBorder(bgr, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                    writer.write(bgr)
                    written_cv += 1
            finally:
                if cv_it is not None:
                    close_cv_it = getattr(cv_it, "close", None)
                    if callable(close_cv_it):
                        try:
                            close_cv_it()
                        except Exception:
                            pass
                writer.release()
            if written_cv != b:
                raise RuntimeError(f"OpenCV VideoWriter received {written_cv}/{b} frames.")
            cap_chk = cv2.VideoCapture(str(tmp_path))
            enc_frames_cv = 0
            dec_hw: tuple[int, int] | None = None
            try:
                if not cap_chk.isOpened():
                    raise RuntimeError(f"OpenCV VideoWriter produced unreadable output: {tmp_path}")
                while True:
                    ok_chk, fr_chk = cap_chk.read()
                    if not ok_chk or fr_chk is None:
                        break
                    if enc_frames_cv == 0:
                        dec_hw = (int(fr_chk.shape[0]), int(fr_chk.shape[1]))
                    enc_frames_cv += 1
            finally:
                cap_chk.release()
            if enc_frames_cv != b:
                raise RuntimeError(f"OpenCV VideoWriter encoded frame count mismatch ({enc_frames_cv}/{b}).")
            if dec_hw != (out_h, out_w):
                raise RuntimeError(
                    f"OpenCV VideoWriter encoded dimension mismatch ({dec_hw} vs expected {(out_h, out_w)})."
                )
            encoder_used = "opencv_mp4v"

        _apply_umask_file_mode(tmp_path)
        os.replace(str(tmp_path), str(out_abs))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    return {
        "path": str(out_abs),
        "frames": b,
        "width": out_w,
        "height": out_h,
        "fps": round(float(fps), 4),
        "encoder": encoder_used,
        "audio_muxed": audio_muxed,
    }


def _write_video_atomic(
    frames_rgb: np.ndarray,
    out_path: Path,
    *,
    fps: float,
    audio_source: Path | None = None,
    crf: int = 18,
    preset: str = "medium",
    start_frame: int = 0,
    audio_fps: float | None = None,
) -> dict[str, Any]:
    """Encode uint8 [0, 255] or float32 [0, 1] RGB frames (B, H, W, 3) to MP4 atomically via streaming pipe."""
    arr = np.asarray(frames_rgb)
    if arr.ndim != 4 or arr.shape[-1] != 3 or arr.shape[0] <= 0:
        raise ValueError(f"Expected non-empty (B, H, W, 3) frames, got {arr.shape}.")
    b, h, w, _ = arr.shape
    return _write_video_stream_atomic(
        lambda: (arr[f] for f in range(b)),
        num_frames=b,
        width=w,
        height=h,
        out_path=out_path,
        fps=fps,
        audio_source=audio_source,
        crf=crf,
        preset=preset,
        start_frame=start_frame,
        audio_fps=audio_fps,
    )


def _extract_signed_dy_series(
    pixel_fields: list[tuple[np.ndarray, np.ndarray]] | None,
    bust_mask: np.ndarray | None = None,
    *,
    frame_indices: Sequence[int] | None = None,
    num_frames: int | None = None,
) -> np.ndarray:
    """Align ROI-cropped pixel_warp_fields to frames 0..N-1 using explicit frame_indices or bust_mask."""
    mask_n = int(bust_mask.shape[0]) if (bust_mask is not None and bust_mask.ndim >= 1) else 0
    if num_frames is not None:
        n = max(0, int(num_frames))
    elif mask_n > 0:
        n = mask_n
    elif frame_indices:
        n = max((int(fi) + 1 for fi in frame_indices), default=0)
    else:
        n = len(pixel_fields) if pixel_fields else 0
    out = np.zeros(n, dtype=np.float32)
    if not pixel_fields or n <= 0:
        return out
    if frame_indices is not None and len(frame_indices) == len(pixel_fields):
        for fi_raw, (dx, dy) in zip(frame_indices, pixel_fields):
            fi = int(fi_raw)
            if 0 <= fi < n:
                val = _signed_dy_from_roi(dx, dy)
                if abs(val) >= abs(float(out[fi])):
                    out[fi] = np.float32(val)
        return out
    if frame_indices is not None or bust_mask is None or mask_n <= 0:
        return out
    it = iter(pixel_fields)
    for f in range(min(n, mask_n)):
        if float(bust_mask[f].max()) <= 1e-6:
            continue
        item = next(it, None)
        if item is None:
            break
        dx, dy = item
        out[f] = np.float32(_signed_dy_from_roi(dx, dy))
    return out


def _max_pool_2d_u8(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Exact 2D max-pooling of a uint8 image (H, W) into (out_h, out_w)."""
    h, w = arr.shape[:2]
    if h <= 0 or w <= 0 or out_h <= 0 or out_w <= 0:
        return np.zeros((max(0, out_h), max(0, out_w)), dtype=np.uint8)
    pooled = arr
    if out_h < h:
        y_starts = np.linspace(0, h, out_h + 1, dtype=np.intp)[:-1]
        pooled = np.maximum.reduceat(pooled, y_starts, axis=0)
    elif out_h > h:
        pooled = cv2.resize(pooled, (w, out_h), interpolation=cv2.INTER_NEAREST)
    if out_w < w:
        x_starts = np.linspace(0, w, out_w + 1, dtype=np.intp)[:-1]
        pooled = np.maximum.reduceat(pooled, x_starts, axis=1)
    elif out_w > w:
        pooled = cv2.resize(pooled, (out_w, pooled.shape[0]), interpolation=cv2.INTER_NEAREST)
    return pooled


def _draw_dashed_hline(
    img: np.ndarray, y: int, x0: int, x1: int, color: tuple[int, int, int], thickness: int = 2, dash: int = 10, gap: int = 6
) -> None:
    h, w = img.shape[:2]
    if not (0 <= y < h):
        return
    x = max(0, x0)
    end = min(w - 1, x1)
    while x < end:
        cv2.line(img, (x, y), (min(end, x + dash), y), color, thickness, cv2.LINE_AA)
        x += dash + gap


def _draw_ruler_grid(panel: np.ndarray, step_px: int = 36, y_top: int = 44) -> None:
    """Blend subtle ruler grid lines directly in-place (avoids copying the entire panel twice per frame)."""
    h, w = panel.shape[:2]
    grid_rgb = np.array([210, 235, 255], dtype=np.uint16)
    ys = range(y_top, h, step_px)
    xs = range(40, w, 64)
    # Blend vertical grid lines first, then horizontal (and ticks)
    if xs:
        x_idx = np.arange(40, w, 64)
        col_slice = panel[y_top:h, x_idx].astype(np.uint16)
        panel[y_top:h, x_idx] = ((col_slice * 4 + grid_rgb + 2) // 5).astype(np.uint8)
    if ys:
        y_idx = np.arange(y_top, h, step_px)
        row_slice = panel[y_idx, :].astype(np.uint16)
        panel[y_idx, :] = ((row_slice * 4 + grid_rgb + 2) // 5).astype(np.uint8)
        panel[y_idx, :9] = (180, 230, 255)


def _compute_outside_mask_max_diff(
    orig_rgb: np.ndarray,
    dst_rgb: np.ndarray,
    bust_mask: np.ndarray | None,
) -> float | None:
    """Compute max absolute RGB difference [0, 1] outside bust_mask frame-by-frame, or None if unmeasurable."""
    if orig_rgb is dst_rgb or bust_mask is None:
        return None
    b, h, w = dst_rgb.shape[:3]
    if orig_rgb.shape[:3] != (b, h, w) or bust_mask.shape[:3] != (b, h, w):
        return None
    src_u8 = orig_rgb.dtype == np.uint8
    dst_u8 = dst_rgb.dtype == np.uint8
    mask_u8 = bust_mask.dtype == np.uint8
    max_diff = 0.0
    for f in range(b):
        out_zone = (bust_mask[f] == 0) if mask_u8 else (bust_mask[f] <= 1e-6)
        if not out_zone.any():
            continue
        if src_u8 and dst_u8:
            ad = cv2.absdiff(dst_rgb[f], orig_rgb[f])
            ch_max = cv2.max(cv2.max(ad[..., 0], ad[..., 1]), ad[..., 2])
            _, mv_u8, _, _ = cv2.minMaxLoc(ch_max, mask=out_zone.view(np.uint8))
            mv = float(mv_u8) / 255.0
        else:
            sf = (orig_rgb[f].astype(np.float32) * (1.0 / 255.0)) if src_u8 else orig_rgb[f]
            df = (dst_rgb[f].astype(np.float32) * (1.0 / 255.0)) if dst_u8 else dst_rgb[f]
            mv = float(np.max(np.abs(df - sf)[out_zone]))
        if mv > max_diff:
            max_diff = mv
    return max_diff


def _prepare_guide_context(
    orig_rgb: np.ndarray | None,
    warp_res: Any,
    track: TrackAnalysisResult | None,
    *,
    volume_ml: float,
    condition: str,
    fps: float,
    video_shape: tuple[int, int, int] | None = None,
    out_mask_max_override: float | None = None,
) -> dict[str, Any]:
    """Precompute lightweight 1D guide geometry (N3 apex REF line, signed dY series, panel dimensions)."""
    src = orig_rgb
    dst = warp_res.images_rgb
    if video_shape is not None:
        b, h, w = int(video_shape[0]), int(video_shape[1]), int(video_shape[2])
    else:
        b, h, w, _ = dst.shape

    pw = min(640, max(320, int(round(w * min(1.0, 540.0 / max(w, 1)))) // 2 * 2))
    ph = max(240, int(round(h * (pw / max(w, 1)))) // 2 * 2)
    sx = pw / float(max(w, 1))
    sy = ph / float(max(h, 1))
    wave_h = 128

    tel = warp_res.telemetry if isinstance(warp_res.telemetry, dict) else {}
    is_still_mode = str(tel.get("mode", "")) == "still_image_canvas"

    # Prefer exact simulated N3 bust-apex coordinates recorded by warp.py so the yellow REF line
    # sits directly on the actual bust apex rather than the lower thorax origin!
    anchor_y = np.full(b, 0.50 * h, dtype=np.float32)
    anchor_x = np.full(b, 0.50 * w, dtype=np.float32)
    apex_valid = np.zeros(b, dtype=bool)
    tel_ay = tel.get("apex_y_series_px")
    tel_ax = tel.get("apex_x_series_px")
    tel_apex_valid = tel.get("apex_valid_mask")
    has_tel_valid = isinstance(tel_apex_valid, list) and len(tel_apex_valid) == b
    if isinstance(tel_ay, list) and len(tel_ay) == b and isinstance(tel_ax, list) and len(tel_ax) == b:
        raw_ay = np.asarray(tel_ay, dtype=np.float32)
        raw_ax = np.asarray(tel_ax, dtype=np.float32)
        finite_apex = np.isfinite(raw_ay) & np.isfinite(raw_ax)
        anchor_y = np.where(finite_apex, raw_ay, np.float32(0.50 * h)).astype(np.float32)
        anchor_x = np.where(finite_apex, raw_ax, np.float32(0.50 * w)).astype(np.float32)
        if has_tel_valid:
            apex_valid = np.asarray([bool(v) for v in tel_apex_valid], dtype=bool) & finite_apex
        else:
            apex_valid = finite_apex.copy()
    elif track is not None:
        canon_rest_pair: tuple[dict[str, tuple[float, float, float]], dict[str, tuple[float, float, float]]] | None = None
        try:
            canon_rest_pair = get_canonical_rest()
        except Exception:
            canon_rest_pair = None

        def _select_primary_subshot(sh: Any) -> Any | None:
            sel_tid = int(getattr(sh, "selected_track", -1))
            subs = getattr(sh, "sub_tracks", None) or ()
            if not subs:
                if sel_tid < 0 and int(getattr(sh, "person_count", 1) or 1) > 1:
                    return None
                return sh
            if sel_tid >= 0:
                for sub in subs:
                    if int(getattr(sub, "selected_track", -1)) == sel_tid and bool(getattr(sub, "eligible", True)):
                        return sub
                return sh if int(getattr(sh, "person_count", 1) or 1) <= 1 else None
            elig_subs = [sub for sub in subs if bool(getattr(sub, "eligible", False))]
            if len(elig_subs) == 1:
                return elig_subs[0]
            if len(elig_subs) > 1:
                # Multiple eligible people without a single selected target (e.g. 0 mL all_confirmed_adults
                # passthrough): suppress ambiguous fallback REF rather than pointing at a subject that may
                # be excluded by static deadband or per-track volume overrides in active renders.
                return None
            return None

        def _shot_n3_xy(
            sh: Any,
            lt: int,
            x_scale_val: float,
            preferred_side: str | None = None,
        ) -> tuple[float, float, str | None]:
            yaw_arr = getattr(sh, "yaw_rad", ())
            yaw_val = float(yaw_arr[lt]) if lt < len(yaw_arr) else 0.0
            if not math.isfinite(yaw_val):
                yaw_val = 0.0
            sw_map = _side_visibility_weights_for_yaw(yaw_val)
            next_side = preferred_side
            if canon_rest_pair is not None:
                rest_l, rest_r = canon_rest_pair
                next_side = select_primary_n3_side(
                    rest_l,
                    rest_r,
                    sw_map,
                    yaw_val,
                    x_scale=x_scale_val,
                    preferred_side=preferred_side,
                )
            ax_raw = float(sh.anchor_x_px[lt])
            ay_raw = float(sh.anchor_y_px[lt])
            if not (math.isfinite(ax_raw) and math.isfinite(ay_raw)):
                return (ax_raw, ay_raw, next_side)
            if canon_rest_pair is None:
                return (round(float(np.float32(ax_raw)), 2), round(float(np.float32(ay_raw)), 2), next_side)
            ppm_raw = getattr(sh, "px_per_mm", 0.0)
            try:
                ppm_val = float(ppm_raw)
            except (TypeError, ValueError):
                return (round(float(np.float32(ax_raw)), 2), round(float(np.float32(ay_raw)), 2), next_side)
            if not math.isfinite(ppm_val) or ppm_val <= 0.0:
                return (round(float(np.float32(ax_raw)), 2), round(float(np.float32(ay_raw)), 2), next_side)
            try:
                tilt_deg = float(getattr(sh, "chest_tilt_deg", 0.0) or 0.0)
            except (TypeError, ValueError):
                tilt_deg = 0.0
            if not math.isfinite(tilt_deg):
                tilt_deg = 0.0
            tilt_val = _tilt_rad_for_yaw(tilt_deg, yaw_val)
            anchor_type = str(getattr(sh, "anchor_type", "thorax_midline"))
            rest_l, rest_r = canon_rest_pair
            ox, oy = _thorax_origin_from_anchor(
                ax_raw, ay_raw, anchor_type, rest_l, rest_r, sw_map, yaw_val, tilt_val, ppm_val
            )
            px, py = project_primary_n3_lobe_xy(
                ox,
                oy,
                rest_l,
                rest_r,
                sw_map,
                yaw_val,
                tilt_val,
                ppm_val,
                x_scale=x_scale_val,
                preferred_side=next_side,
            )
            return (round(float(np.float32(px)), 2), round(float(np.float32(py)), 2), next_side)

        if track.frames == 1 and b > 1:
            elig_s = next((sh for sh in track.shots if sh.eligible and len(sh.anchor_y_px) >= 1 and len(sh.anchor_x_px) >= 1), None)
            if elig_s is not None:
                sub_s = _select_primary_subshot(elig_s)
                if sub_s is not None and len(sub_s.anchor_y_px) >= 1 and len(sub_s.anchor_x_px) >= 1:
                    xs_s = compute_frontal_x_scale(sub_s)
                    ax0, ay0, _ = _shot_n3_xy(sub_s, 0, xs_s, preferred_side=None)
                    if math.isfinite(ay0) and math.isfinite(ax0):
                        anchor_y[:] = ay0
                        anchor_x[:] = ax0
                        apex_valid[:] = True
        else:
            for sh in track.shots:
                if sh.eligible and sh.length > 0:
                    sub_s = _select_primary_subshot(sh)
                    if sub_s is None:
                        continue
                    s_end = min(b, sh.end)
                    n_s = s_end - sh.start
                    if n_s > 0 and len(sub_s.anchor_y_px) >= n_s and len(sub_s.anchor_x_px) >= n_s:
                        xs_s = compute_frontal_x_scale(sub_s)
                        shot_primary_side: str | None = None
                        proj_pts: list[tuple[float, float]] = []
                        for lt in range(n_s):
                            px_lt, py_lt, shot_primary_side = _shot_n3_xy(
                                sub_s, lt, xs_s, preferred_side=shot_primary_side
                            )
                            proj_pts.append((px_lt, py_lt))
                        raw_ax = np.asarray([p[0] for p in proj_pts], dtype=np.float32)
                        raw_ay = np.asarray([p[1] for p in proj_pts], dtype=np.float32)
                        finite_s = np.isfinite(raw_ay) & np.isfinite(raw_ax)
                        anchor_y[sh.start:s_end] = np.where(finite_s, raw_ay, np.float32(0.50 * h))
                        anchor_x[sh.start:s_end] = np.where(finite_s, raw_ax, np.float32(0.50 * w))
                        apex_valid[sh.start:s_end] = finite_s
        if has_tel_valid:
            apex_valid &= np.asarray([bool(v) for v in tel_apex_valid], dtype=bool)

    tel_eff = tel.get("frame_effective_disp_px")
    if isinstance(tel_eff, list) and len(tel_eff) == b:
        frame_eff: np.ndarray | None = np.nan_to_num(
            np.asarray(tel_eff, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
        )
    else:
        frame_eff = None

    tel_rendered_dy = tel.get("rendered_n3_dy_series_px")
    tel_dy = tel.get("signed_dy_series_px")
    if isinstance(tel_rendered_dy, list) and len(tel_rendered_dy) == b:
        dy_series = np.nan_to_num(
            np.asarray(tel_rendered_dy, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
        )
    elif isinstance(tel_dy, list) and len(tel_dy) == b:
        dy_series = np.nan_to_num(
            np.asarray(tel_dy, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
        )
    else:
        raw_fidx = tel.get("pixel_field_frame_indices")
        field_indices = raw_fidx if isinstance(raw_fidx, list) else None
        dy_series = _extract_signed_dy_series(
            warp_res.pixel_warp_fields,
            warp_res.bust_mask,
            frame_indices=field_indices,
            num_frames=b,
        )
        if (
            warp_res.applied
            and warp_res.pixel_warp_fields is None
            and warp_res.sim is not None
            and warp_res.sim.displacements
        ):
            ppm = float(tel.get("px_per_mm", 0.5))
            eff_str = float(
                tel.get("effective_strength", tel.get("warp_strength", 1.0))
            ) * float(tel.get("still_weight", 1.0))
            active_mask = apex_valid.copy()
            if track is not None:
                if is_still_mode and track.frames == 1:
                    elig_s = next((sh for sh in track.shots if sh.eligible), None)
                    if elig_s is None:
                        active_mask[:] = False
                    else:
                        for w_arr in (elig_s.w_yaw, elig_s.w_track, elig_s.w_pose):
                            if len(w_arr) >= 1 and float(w_arr[0]) <= 1e-6:
                                active_mask[:] = False
                elif not is_still_mode:
                    track_active = np.zeros(b, dtype=bool)
                    for sh in track.shots:
                        if not sh.eligible or sh.length <= 0:
                            continue
                        s_end = min(b, sh.end)
                        n_s = s_end - sh.start
                        if n_s <= 0:
                            continue
                        w_ok = np.ones(n_s, dtype=bool)
                        for w_arr in (sh.w_yaw, sh.w_track, sh.w_pose):
                            if len(w_arr) >= n_s:
                                w_ok &= np.asarray(w_arr[:n_s], dtype=np.float32) > 1e-6
                        track_active[sh.start:s_end] |= w_ok
                    active_mask &= track_active
            elif not is_still_mode and warp_res.bust_mask.shape[0] == b and warp_res.bust_mask.size > 0:
                mask_any = np.array([float(warp_res.bust_mask[fi].max()) > 1e-6 for fi in range(b)], dtype=bool)
                active_mask &= mask_any
            n_copy = min(b, len(warp_res.sim.displacements))
            for fi in range(n_copy):
                if not active_mask[fi]:
                    dy_series[fi] = 0.0
                    continue
                pt = warp_res.sim.displacements[fi].get("N3")
                if pt is not None:
                    dy_series[fi] = -float(pt[1]) * 1000.0 * ppm * eff_str

    det_j = float(tel.get("min_det_j", 1.0))
    eff_cond = str(tel.get("effective_condition", condition))
    # Keep REF line stationary on the static "Original (Reference)" panel in still-image mode!
    if is_still_mode and "apex_y_static_px" in tel:
        ay_static = float(tel["apex_y_static_px"])
        src_anchor_y = np.full(b, ay_static, dtype=np.float32) if math.isfinite(ay_static) else anchor_y
    elif is_still_mode and src is not None and src.shape[0] == 1:
        src_anchor_y = np.full(b, float(anchor_y[0]), dtype=np.float32)
    else:
        src_anchor_y = anchor_y
    if video_shape is not None:
        out_mask_max = out_mask_max_override
    else:
        out_mask_max = (
            _compute_outside_mask_max_diff(src, dst, warp_res.bust_mask)
            if (warp_res.applied and not is_still_mode and src is not None and src.shape[0] == b)
            else (0.0 if not warp_res.applied else None)
        )
    max_abs = max(10.0, float(np.max(np.abs(dy_series))) * 1.2)
    return {
        "b": b,
        "h": h,
        "w": w,
        "pw": pw,
        "ph": ph,
        "out_w": pw * 2,
        "out_h": ph + wave_h,
        "sx": sx,
        "sy": sy,
        "wave_h": wave_h,
        "anchor_x": anchor_x,
        "anchor_y": anchor_y,
        "src_anchor_y": src_anchor_y,
        "apex_valid": apex_valid,
        "frame_eff": frame_eff,
        "dy_series": dy_series,
        "det_j": det_j,
        "eff_cond": eff_cond,
        "out_mask_max": out_mask_max,
        "max_abs": max_abs,
        "volume_ml": volume_ml,
        "fps": fps,
    }


def _build_guide_renderer(
    ctx: dict[str, Any],
    *,
    applied: bool,
    reason: str,
    mask_is_u8: bool,
) -> Callable[[int, np.ndarray, np.ndarray, np.ndarray | None], np.ndarray]:
    """Build a single-frame scientific guide renderer reusing one canvas buffer across frames."""
    b = int(ctx["b"])
    pw, ph = int(ctx["pw"]), int(ctx["ph"])
    sx, sy = float(ctx["sx"]), float(ctx["sy"])
    wave_h = int(ctx["wave_h"])
    anchor_x = ctx["anchor_x"]
    anchor_y = ctx["anchor_y"]
    src_anchor_y = ctx.get("src_anchor_y", anchor_y)
    apex_valid = ctx.get("apex_valid")
    frame_eff = ctx.get("frame_eff")
    dy_series = ctx["dy_series"]
    det_j = float(ctx["det_j"])
    eff_cond = str(ctx["eff_cond"])
    out_mask_raw = ctx.get("out_mask_max")
    out_mask_str = f"{float(out_mask_raw):.4f}" if out_mask_raw is not None else "N/A"
    max_abs = float(ctx["max_abs"])
    volume_ml = float(ctx["volume_ml"])
    fps = float(ctx["fps"])

    out_w = pw * 2
    out_h = ph + wave_h
    pl, pr, pt, pb = 68, 20, 24, 20
    ww = out_w - pl - pr
    wh = wave_h - pt - pb
    yz = pt + wh // 2
    pts = []
    for fi in range(b):
        px = pl + int(round((fi / max(b - 1, 1)) * ww))
        py = int(round(yz + (float(dy_series[fi]) / max_abs) * (wh * 0.46)))
        py = max(pt + 1, min(pt + wh - 1, py))
        pts.append((px, py))
    pts_arr = np.array(pts, dtype=np.int32) if len(pts) >= 2 else None

    base_strip = np.full((wave_h, out_w, 3), (18, 22, 28), dtype=np.uint8)
    cv2.rectangle(base_strip, (pl, pt), (pl + ww, pt + wh), (45, 52, 62), 1)
    cv2.line(base_strip, (pl, yz), (pl + ww, yz), (90, 100, 115), 1)
    cv2.putText(base_strip, f"-{max_abs:.0f}px", (6, pt + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (185, 195, 210), 1, cv2.LINE_AA)
    cv2.putText(base_strip, "  0px", (6, yz + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (185, 195, 210), 1, cv2.LINE_AA)
    cv2.putText(base_strip, f"+{max_abs:.0f}px", (6, pt + wh), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (185, 195, 210), 1, cv2.LINE_AA)
    if pts_arr is not None:
        cv2.polylines(base_strip, [pts_arr], False, (255, 90, 210), 2, cv2.LINE_AA)

    pip_w = max(84, pw // 5)
    pip_h = max(56, int(round(pip_w * ph / max(pw, 1))))
    px0_pip, py0_pip = pw - pip_w - 8, ph - pip_h - 8
    hdr = f"NatuPy {volume_ml:g} mL ({eff_cond})" if applied else f"Skipped ({reason[:28]})"

    canvas = np.empty((out_h, out_w, 3), dtype=np.uint8)
    p_src_view = canvas[:ph, :pw]
    p_dst_view = canvas[:ph, pw:]
    strip_view = canvas[ph:, :]

    def _render(f: int, src_f_u8: np.ndarray, dst_f_u8: np.ndarray, bust_f: np.ndarray | None) -> np.ndarray:
        cv2.resize(src_f_u8, (pw, ph), dst=p_src_view, interpolation=cv2.INTER_AREA)
        cv2.resize(dst_f_u8, (pw, ph), dst=p_dst_view, interpolation=cv2.INTER_AREA)

        pip_img: np.ndarray | None = None
        if applied:
            diff_abs = cv2.absdiff(p_dst_view, p_src_view)
            diff_gray_u8 = cv2.max(cv2.max(diff_abs[..., 0], diff_abs[..., 1]), diff_abs[..., 2])
            diff_area = cv2.resize(diff_gray_u8, (pip_w, pip_h), interpolation=cv2.INTER_AREA).astype(np.float32)
            diff_max = _max_pool_2d_u8(diff_gray_u8, pip_h, pip_w).astype(np.float32)
            diff_blend = np.float32(0.5) * diff_area + np.float32(0.5) * diff_max
            diff_u8 = np.clip(diff_blend * np.float32(6.0), np.float32(0.0), np.float32(255.0)).astype(np.uint8)
            pip_img = cv2.cvtColor(cv2.applyColorMap(diff_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)

        _draw_ruler_grid(p_src_view, y_top=44)
        _draw_ruler_grid(p_dst_view, y_top=44)

        is_apex_valid = bool(apex_valid[f]) if (apex_valid is not None and len(apex_valid) > f) else True
        dy_f = float(dy_series[f])
        eff_f = float(frame_eff[f]) if (frame_eff is not None and len(frame_eff) > f) else None

        if applied and bust_f is not None:
            m_thr = 38 if mask_is_u8 else 0.15
            mc = cv2.resize((bust_f > m_thr).astype(np.uint8) * 255, (pw, ph), interpolation=cv2.INTER_NEAREST)
            cnts, _ = cv2.findContours(mc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                ov = p_dst_view.copy()
                cv2.drawContours(ov, cnts, -1, (100, 255, 140), 1, cv2.LINE_AA)
                cv2.addWeighted(ov, 0.45, p_dst_view, 0.55, 0.0, dst=p_dst_view)

        if is_apex_valid:
            y_ref_src = int(round(float(src_anchor_y[f]) * sy))
            y_ref = int(round(float(anchor_y[f]) * sy))
            x_ref = int(round(float(anchor_x[f]) * sx))
            y_cur = int(round(y_ref + dy_f * sy))
            _draw_dashed_hline(p_src_view, y_ref_src, 10, pw - 10, (255, 230, 80), 2)
            _draw_dashed_hline(p_dst_view, y_ref, 10, pw - 10, (255, 230, 80), 2)
            cv2.putText(p_src_view, "REF", (12, max(58, y_ref_src - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 230, 80), 1, cv2.LINE_AA)
            cv2.putText(p_dst_view, "REF", (12, max(58, y_ref - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 230, 80), 1, cv2.LINE_AA)
            if applied:
                cv2.line(p_dst_view, (10, y_cur), (pw - 10, y_cur), (255, 90, 210), 2, cv2.LINE_AA)
                xm = min(pw - 36, max(36, x_ref))
                if abs(y_cur - y_ref) >= 3:
                    cv2.arrowedLine(p_dst_view, (xm, y_ref), (xm, y_cur), (255, 90, 210), 2, cv2.LINE_AA, tipLength=0.35)
                cv2.circle(p_dst_view, (xm, y_cur), 4, (255, 90, 210), -1, cv2.LINE_AA)
        else:
            cv2.putText(p_src_view, "REF N/A (suppressed)", (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (185, 195, 210), 1, cv2.LINE_AA)
            cv2.putText(p_dst_view, "REF N/A (suppressed)", (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (185, 195, 210), 1, cv2.LINE_AA)

        if applied and pip_img is not None:
            p_dst_view[py0_pip : py0_pip + pip_h, px0_pip : px0_pip + pip_w] = pip_img
            cv2.rectangle(p_dst_view, (px0_pip, py0_pip), (px0_pip + pip_w, py0_pip + pip_h), (210, 220, 230), 1)
            cv2.putText(p_dst_view, "|Diff|x6", (px0_pip + 4, py0_pip + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.rectangle(p_src_view, (0, 0), (pw, 42), (14, 18, 24), -1)
        cv2.putText(p_src_view, "Original (Reference)", (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 230, 80), 1, cv2.LINE_AA)
        cv2.putText(p_src_view, f"f={f:03d}/{b-1:03d} ({f/max(fps,1.0):.2f}s)", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (210, 220, 230), 1, cv2.LINE_AA)

        cv2.rectangle(p_dst_view, (0, 0), (pw, 42), (14, 18, 24), -1)
        cv2.putText(p_dst_view, hdr, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 90, 210), 1, cv2.LINE_AA)
        if eff_f is not None:
            dst_meta = f"dY={dy_f:+5.1f}px | eff={eff_f:4.1f}px | detJ>={det_j:.2f} | outMask={out_mask_str}"
            meta_scale = 0.34 if pw < 420 else 0.38
        else:
            dst_meta = f"dY={dy_f:+5.1f}px | detJ>={det_j:.2f} | outMask={out_mask_str}"
            meta_scale = 0.38
        cv2.putText(
            p_dst_view,
            dst_meta,
            (10, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            meta_scale,
            (210, 220, 230),
            1,
            cv2.LINE_AA,
        )

        strip_view[:] = base_strip
        cv2.putText(
            strip_view,
            f"NatuPy Verified Bust dY (CLI standalone) | {volume_ml:g} mL {eff_cond} | dY={dy_f:+5.1f}px",
            (pl, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (235, 240, 248),
            1,
            cv2.LINE_AA,
        )
        px_cur, py_cur = pts[f]
        cv2.line(strip_view, (px_cur, pt), (px_cur, pt + wh), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(strip_view, (px_cur, py_cur), 4, (255, 90, 210), -1, cv2.LINE_AA)
        return canvas

    return _render


def _iter_guided_verification_frames_u8(
    orig_rgb: np.ndarray,
    warp_res: WarpResult,
    ctx: dict[str, Any],
) -> Iterator[np.ndarray]:
    """Yield one uint8 RGB scientific verification frame at a time (~15 MB peak RAM vs ~5 GB stacked float32)."""
    src = orig_rgb
    dst = warp_res.images_rgb
    b = int(ctx["b"])
    mask_is_u8 = warp_res.bust_mask.dtype == np.uint8
    render_frame = _build_guide_renderer(
        ctx,
        applied=bool(warp_res.applied),
        reason=str(warp_res.reason),
        mask_is_u8=mask_is_u8,
    )
    for f in range(b):
        src_f_u8 = _frame_to_rgb_u8(src[f if src.shape[0] == b else 0])
        dst_f_u8 = _frame_to_rgb_u8(dst[f])
        bust_f = warp_res.bust_mask[f] if warp_res.bust_mask.shape[0] > f else None
        yield render_frame(f, src_f_u8, dst_f_u8, bust_f)


def render_guided_verification_frames(
    orig_rgb_f32: np.ndarray,
    warp_res: WarpResult,
    track: TrackAnalysisResult | None,
    *,
    volume_ml: float,
    condition: str,
    fps: float,
) -> np.ndarray:
    """Render a side-by-side scientific verification video array (float32 [0, 1]) for programmatic callers/tests."""
    ctx = _prepare_guide_context(
        orig_rgb_f32, warp_res, track, volume_ml=volume_ml, condition=condition, fps=fps
    )
    out = np.empty((int(ctx["b"]), int(ctx["out_h"]), int(ctx["out_w"]), 3), dtype=np.float32)
    for fi, frm_u8 in enumerate(_iter_guided_verification_frames_u8(orig_rgb_f32, warp_res, ctx)):
        out[fi] = frm_u8.astype(np.float32) * (1.0 / 255.0)
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="natupy-warp",
        allow_abbrev=False,
        description=(
            "Standalone CPU CLI for ComfyUI-NatuPy (adult AI/CG characters only; no ComfyUI or PyTorch required). "
            "Apply FEM-fitted NatuPy secondary chest physics to MP4 videos or still images, inspect #0/#1 multi-person "
            "tracks, or translate prompts into physics prose."
        ),
    )
    p.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("input", nargs="?", help="Input video (.mp4/.mov/.mkv/.webm) or still image (.png/.jpg/.webp).")
    p.add_argument("-o", "--output", default="", help="Output video path (e.g. out.mp4). Never overwrites input in-place.")
    p.add_argument("--inspect", action="store_true", help="Read-only tracking & multi-person #0/#1 inspection (no warp applied).")
    p.add_argument("--prompt-only", action="store_true", help="Run prompt gate + NatuPy prose translation only (no input file needed).")

    # Core physics & garment parameters
    p.add_argument("--volume", "--ml", dest="volume_ml", type=float, default=400.0, help="Bust volume in mL (0.0 to 984.55; 0.0 is a bit-identical passthrough; default: 400.0).")
    p.add_argument(
        "--condition",
        choices=("auto", *CONDITIONS),
        default="auto",
        help="Garment support level: auto (from prompt or bra), sports, bra, bikini, none (default: auto).",
    )
    p.add_argument(
        "--activity",
        choices=("auto", *ACTIVITIES),
        default="auto",
        help="Activity preset for still-image or --prompt-only mode (default: auto).",
    )
    p.add_argument("--warp-mode", choices=WARP_MODES, default="residual", help="residual (subtracts/replaces Stage-1 bounce when volume > 0 mL) or additive; 0 mL is always a bit-identical passthrough (default: residual).")
    p.add_argument("--volume-mode", choices=("interpolate", "strict"), default="interpolate", help="Interpolate arbitrary mL or require exact NatuPy buckets (default: interpolate).")
    p.add_argument("--strength", type=float, default=1.0, help="Warp displacement strength multiplier (default: 1.0).")
    p.add_argument("--softness", type=float, default=1.0, help="Tissue softness multiplier in [1.0, 2.0] (default: 1.0).")
    p.add_argument("--damping", type=float, default=1.0, help="Damping multiplier in [0.25, 1.0] (default: 1.0).")

    # Mandatory fail-closed safety flags
    p.add_argument("--confirm-adult", action="store_true", help="REQUIRED to apply physics: confirm all depicted subjects are adults.")
    p.add_argument("--confirm-cg", action="store_true", help="REQUIRED to warp video/images: confirm input is AI-generated or CG (not real footage).")
    p.add_argument("--prompt", default="", help="Optional scene prompt (always checked by hard EN/JA minor guard; also drives auto condition/activity).")
    p.add_argument("--allow-male", action="store_true", help="Opt-in adult male pectoral humor mode for prompt gating (minor guard remains strict).")

    # Tracking, multi-person & external masks/poses
    p.add_argument("--view-angle", choices=("auto", "front", "side_right", "side_left"), default="auto", help="Camera view angle hint (default: auto).")
    p.add_argument("--roi-mode", choices=("auto", "manual"), default="auto", help="Chest ROI detection mode (default: auto).")
    p.add_argument("--no-camera-stabilize", action="store_true", help="Disable RANSAC camera motion compensation.")
    p.add_argument("--target-track", type=int, default=-1, help="Select specific person track index (#0, #1, ...) or -1 for single-person auto (default: -1).")
    p.add_argument(
        "--multi-person",
        choices=("skip_if_multiple", "all_confirmed_adults"),
        default="skip_if_multiple",
        help="Multi-person policy (default: skip_if_multiple fail-closed).",
    )
    p.add_argument("--per-track-volumes", default="", help='Optional per-track JSON map, e.g. \'{"0": 0, "1": {"volume_ml": 743.54, "condition": "none"}}\'.')
    p.add_argument(
        "--pose-json",
        default="",
        help="Optional path to OpenPose/DWPose/COCO-17 keypoints JSON file. With --start-frame > 0, full-length arrays (len >= start_frame + frames) are sliced to [start_frame : start_frame + frames], while clip-relative arrays (len == frames) are used directly.",
    )
    p.add_argument("--occlusion-mask", default="", help="Optional external grayscale occlusion mask image/video path.")
    p.add_argument("--person-mask", default="", help="Optional external grayscale person foreground mask image/video path (enables zero-download bg_lock).")
    p.add_argument("--bg-lock-mode", choices=_BG_LOCK_CHOICES, default="auto", help="Background-lock matte source: auto (external mask or PP-HumanSegV2-Lite), external_only, strict_interior, or off (default: auto).")
    p.add_argument("--model-dir", default="", help="Optional custom ONNX model cache directory (overrides $NATUPY_MODEL_DIR).")
    p.add_argument("--offline", action="store_true", help="Never download models from the network (equivalent to NATUPY_OFFLINE=1).")
    p.add_argument("--manual-chest-x", type=float, default=0.56, help="Normalized manual chest X [0..1] when --roi-mode manual.")
    p.add_argument("--manual-chest-y", type=float, default=0.74, help="Normalized manual chest Y [0..1] when --roi-mode manual.")
    p.add_argument("--manual-px-per-mm", type=float, default=0.0, help="Manual px/mm scale (0 = auto).")
    p.add_argument("--chest-tilt-deg", type=float, default=0.0, help="Forward thorax tilt in degrees (default: 0.0).")

    # Still-image & video slicing / encoding options
    p.add_argument("--frames", type=int, default=48, help="Output frame count when input is a still image (default: 48).")
    p.add_argument("--fps", type=float, default=0.0, help="Override FPS (0 = preserve input video FPS, or 24 for still images).")
    p.add_argument("--start-frame", type=int, default=0, help="First video frame index to read (default: 0).")
    p.add_argument("--end-frame", type=int, default=None, help="Exclusive end frame index to read (default: full clip up to --max-frames).")
    p.add_argument("--max-frames", type=int, default=600, help="Safety frame cap per run (0 = unlimited; default: 600).")
    p.add_argument("--crf", type=int, default=18, help="ffmpeg libx264 CRF quality when ffmpeg is available (default: 18).")
    p.add_argument("--preset", choices=_FFMPEG_PRESETS, default="medium", help="ffmpeg libx264 speed preset (default: medium).")
    p.add_argument("--no-audio", action="store_true", help="Do not copy audio stream from input video.")

    # Optional semantic advisor (disabled by default; loopback-only unless server env opt-in)
    p.add_argument("--advisor-url", default="", help="Optional loopback semantic advisor URL (e.g. http://127.0.0.1:8080 for d1-2B). Disabled when omitted.")
    p.add_argument("--advisor-model", default="d1-2B", help="Advisor model name (default: d1-2B).")
    p.add_argument("--advisor-backend", choices=("auto", "systemone", "chat_json"), default="auto", help="Advisor API backend (default: auto).")
    p.add_argument("--advisor-timeout", type=float, default=8.0, help="Advisor wall-clock timeout in seconds (default: 8.0).")
    p.add_argument("--advisor-on-unavailable", choices=("use_rules", "skip"), default="use_rules", help="Behavior when advisor is unreachable (default: use_rules).")
    p.add_argument("--advisor-safety-strict", action="store_true", help="Fail closed across ALL shots on advisor error/timeout/over-budget, tighten under-18 veto 0.20->0.10, and treat uncertain garments cautiously.")

    # Optional diagnostic / verification outputs
    p.add_argument("--debug-out", default="", help="Optional debug preview MP4 path (control points, #0/#1 labels, occlusion overlay).")
    p.add_argument("--guide-out", default="", help="Optional side-by-side scientific verification MP4 (ruler grid, REF/dY lines, |Diff|x6 PiP, live waveform).")
    p.add_argument("--mask-out", default="", help="Optional grayscale bust mask MP4 path for external compositing.")
    p.add_argument("--json-out", default="", help="Optional output path for structured JSON telemetry.")
    p.add_argument("--print-json", action="store_true", help="Print structured JSON result to stdout.")
    p.add_argument("--fail-on-skip", action="store_true", help="Exit with code 3 if safety/eligibility gating skips warping.")
    return p


def _validate_non_colliding_paths(
    protected_inputs: dict[str, Path | None],
    output_paths: dict[str, str],
    video_output_labels: set[str] | None = None,
) -> None:
    vid_labels = video_output_labels or set()
    seen: dict[Path, str] = {}
    for label, inp in protected_inputs.items():
        if inp is not None:
            seen[inp.resolve()] = label
    for label, raw in output_paths.items():
        if not raw:
            continue
        rp = Path(raw).resolve()
        if rp.exists() and rp.is_dir():
            raise ValueError(f"Output path --{label} ({rp}) is an existing directory.")
        if rp.parent.exists() and not rp.parent.is_dir():
            raise ValueError(f"Output parent for --{label} ({rp.parent}) is not a directory.")
        if label in vid_labels:
            ext = rp.suffix.lower()
            if ext and ext not in _VIDEO_OUT_EXTS:
                raise ValueError(
                    f"Unsupported video output extension '{ext}' for --{label}; expected one of {sorted(_VIDEO_OUT_EXTS)}."
                )
        if rp in seen:
            raise ValueError(f"Output path --{label} ({rp}) collides with {seen[rp]}; refusing in-place overwrite.")
        seen[rp] = f"--{label}"


def _validate_numeric_args(args: argparse.Namespace) -> None:
    """Validate all numeric CLI flags are finite and within safe physical/runtime bounds."""
    float_checks = [
        ("--volume", float(args.volume_ml), 0.0, 984.55),
        ("--strength", float(args.strength), 0.0, 2.0),
        ("--softness", float(args.softness), 1.0, 2.0),
        ("--damping", float(args.damping), 0.25, 1.0),
        ("--advisor-timeout", float(args.advisor_timeout), 0.1, 300.0),
        ("--manual-chest-x", float(args.manual_chest_x), 0.0, 1.0),
        ("--manual-chest-y", float(args.manual_chest_y), 0.0, 1.0),
        ("--manual-px-per-mm", float(args.manual_px_per_mm), 0.0, 20.0),
        ("--chest-tilt-deg", float(args.chest_tilt_deg), -60.0, 60.0),
    ]
    for name, val, lo, hi in float_checks:
        if not math.isfinite(val) or not (lo <= val <= hi):
            raise ValueError(f"{name} must be a finite number in [{lo}, {hi}], got {val}.")

    fps_val = float(args.fps)
    if not math.isfinite(fps_val) or not (fps_val == 0.0 or (1.0 <= fps_val <= 240.0)):
        raise ValueError(f"--fps must be 0 (auto) or a finite number in [1.0, 240.0], got {fps_val}.")
    sf, mf, fr = int(args.start_frame), int(args.max_frames), int(args.frames)
    if not (0 <= sf <= _MAX_FRAME_ARG) or not (0 <= mf <= _MAX_FRAME_ARG) or not (3 <= fr <= _MAX_FRAME_ARG):
        raise ValueError(
            f"--start-frame (0..{_MAX_FRAME_ARG}), --max-frames (0..{_MAX_FRAME_ARG}), and --frames (3..{_MAX_FRAME_ARG}) out of range."
        )
    if args.end_frame is not None:
        ef = int(args.end_frame)
        if not (sf < ef <= _MAX_FRAME_ARG):
            raise ValueError(f"--end-frame must be in ({sf}, {_MAX_FRAME_ARG}], got {ef}.")
    if not (0 <= int(args.crf) <= 51):
        raise ValueError(f"--crf must be in [0, 51], got {args.crf}.")


def _emit_json(data: dict[str, Any], json_out: str, print_json: bool) -> None:
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if json_out:
        out_p = Path(json_out).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".natupy_json_", suffix=".tmp", dir=str(out_p.parent))
        os.close(fd)
        tmp_p = Path(tmp_name)
        try:
            tmp_p.write_text(payload, encoding="utf-8")
            _apply_umask_file_mode(tmp_p)
            os.replace(str(tmp_p), str(out_p))
        finally:
            if tmp_p.exists():
                try:
                    tmp_p.unlink()
                except OSError:
                    pass
    if print_json:
        print(payload, end="")


def _align_pose_json_for_start_frame(pose_json_str: str, start_frame: int, num_frames: int) -> str:
    """Slice a full-length pose JSON array to [start_frame : start_frame + num_frames] when --start-frame > 0.

    Pre-sliced clip-relative arrays (len == num_frames), single-frame objects/1-element arrays, and
    malformed JSON strings are passed through unchanged so existing validation semantics stay intact.
    """
    sf = int(start_frame)
    b = int(num_frames)
    if sf <= 0 or b <= 0 or not (pose_json_str or "").strip():
        return pose_json_str
    try:
        parsed = json.loads(pose_json_str)
    except Exception:
        return pose_json_str
    if isinstance(parsed, list) and len(parsed) >= (sf + b):
        return json.dumps(parsed[sf : sf + b], ensure_ascii=False)
    return pose_json_str


def _run_streaming_video_main(
    args: argparse.Namespace,
    in_path: Path,
    pose_json_str: str,
    parser: argparse.ArgumentParser,
) -> int:
    """2-Pass streaming CLI pipeline for video inputs (zero full-clip (B,H,W,3) RAM)."""
    try:
        b, h, w, src_fps = _probe_video_stream_info(
            in_path,
            start_frame=int(args.start_frame),
            end_frame=args.end_frame,
            max_frames=int(args.max_frames),
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"[natupy-warp] ERROR: {exc}", file=sys.stderr)
        return 2

    pose_json_str = _align_pose_json_for_start_frame(pose_json_str, int(args.start_frame), b)

    fps = float(args.fps) if float(args.fps) > 0.0 else src_fps
    fps_changed = (float(args.fps) > 0.0) and (abs(fps - src_fps) > 0.05)
    if fps_changed and not args.no_audio:
        print(
            f"[natupy-warp] WARNING: --fps override ({src_fps:.3f} -> {fps:.3f}) drops audio passthrough to prevent A/V desync.",
            file=sys.stderr,
        )

    def _clip_iter() -> Any:
        return iter(
            _SequentialVideoReader(
                in_path,
                start_frame=int(args.start_frame),
                end_frame=args.end_frame,
                max_frames=int(args.max_frames),
            )
        )

    def _shot_iter(st: int, en: int) -> Any:
        s0 = int(args.start_frame) + int(st)
        e0 = int(args.start_frame) + int(en)
        return iter(_SequentialVideoReader(in_path, start_frame=s0, end_frame=e0, max_frames=0))

    mask_allow_longer = (args.end_frame is not None) or (
        int(args.max_frames) > 0 and b >= int(args.max_frames)
    )
    occ_mask: np.ndarray | None = None
    if args.occlusion_mask:
        try:
            occ_mask = _load_mask_for_streaming(
                Path(args.occlusion_mask),
                num_frames=b,
                height=h,
                width=w,
                start_frame=int(args.start_frame),
                allow_longer=mask_allow_longer,
            )
        except (FileNotFoundError, ValueError, OSError) as exc:
            print(f"[natupy-warp] ERROR: {exc}", file=sys.stderr)
            return 2

    bg_lock_mode_arg = str(args.bg_lock_mode)
    person_mask: np.ndarray | None = None
    if args.person_mask and bg_lock_mode_arg != "off":
        try:
            person_mask = _load_mask_for_streaming(
                Path(args.person_mask),
                num_frames=b,
                height=h,
                width=w,
                start_frame=int(args.start_frame),
                allow_longer=mask_allow_longer,
            )
        except (FileNotFoundError, ValueError, OSError) as exc:
            print(f"[natupy-warp] ERROR: {exc}", file=sys.stderr)
            return 2

    model_dir_arg = str(args.model_dir).strip() or None
    offline_arg = bool(args.offline)

    # ---- Mode 2: Read-only inspect ----
    if args.inspect:
        try:
            track = analyze_video_track_streaming(
                _clip_iter,
                num_frames=b,
                height=h,
                width=w,
                fps=fps,
                pose_keypoints_json=pose_json_str,
                occlusion_mask=occ_mask,
                person_mask=person_mask,
                bg_lock_mode=bg_lock_mode_arg,
                model_dir=model_dir_arg,
                offline=offline_arg,
                target_track=int(args.target_track),
                roi_mode=str(args.roi_mode),
                view_angle=str(args.view_angle),
                camera_stabilize=not bool(args.no_camera_stabilize),
                manual_chest_x=float(args.manual_chest_x),
                manual_chest_y=float(args.manual_chest_y),
                manual_px_per_mm=float(args.manual_px_per_mm),
                chest_tilt_deg=float(args.chest_tilt_deg),
                render_debug=False,
                analyze_all_people=(args.multi_person == "all_confirmed_adults"),
                compact_output=True,
                sparse_occlusion=(occ_mask is None),
                shot_frame_iter_factory=_shot_iter,
            )
            _trim_process_heap()
            outputs_written: dict[str, Any] = {}
            if args.debug_out:
                def _inspect_dbg_iter() -> Iterator[np.ndarray]:
                    return iter_track_debug_frames_u8(
                        _clip_iter, track, num_frames=b, height=h, width=w
                    )

                outputs_written["debug"] = _write_video_stream_atomic(
                    _inspect_dbg_iter,
                    num_frames=b,
                    width=w,
                    height=h,
                    out_path=Path(args.debug_out),
                    fps=fps,
                    audio_source=None if (args.no_audio or fps_changed) else in_path,
                    crf=int(args.crf),
                    preset=str(args.preset),
                    start_frame=int(args.start_frame),
                    audio_fps=src_fps,
                )
            summary = {
                "mode": "inspect",
                "input": str(in_path.resolve()),
                "is_still_image": False,
                "frames": b,
                "width": w,
                "height": h,
                "fps": round(fps, 4),
                "has_eligible_subject": bool(track.has_eligible_subject),
                "reason": track.reason,
                "track": track.to_summary_dict(),
                "outputs": outputs_written,
            }
            _emit_json(summary, args.json_out, args.print_json)
        except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
            print(f"[natupy-warp] ERROR: {exc}", file=sys.stderr)
            return 2

        if not args.print_json:
            print(f"[natupy-warp] INSPECT ({w}x{h}, {b}f @ {fps:.2f}fps): {track.reason}", file=sys.stderr)
            for sh in track.shots:
                ppl_str = ", ".join(
                    f"#{p['track_id']}@{p['anchor_xy']}({p['view_angle']})" for p in sh.detected_people_f0
                )
                print(
                    f"  shot [{sh.start}:{sh.end}] method={sh.detection_method} ppl={sh.person_count} "
                    f"eligible={sh.eligible} {('people=[' + ppl_str + ']') if ppl_str else ''}",
                    file=sys.stderr,
                )
        return 0

    # ---- Mode 3: Physics Warp ----
    if not (args.output or args.debug_out or args.guide_out or args.mask_out):
        parser.error("Specify at least one output (-o/--output, --debug-out, --guide-out, --mask-out) or --inspect.")

    enable_gate = True
    gate_block_reason: str | None = None
    eff_condition = str(args.condition)
    eff_activity = str(args.activity)
    if (args.prompt or "").strip():
        dec = evaluate_prompt_gate(
            args.prompt,
            confirm_adult_character=bool(args.confirm_adult),
            activity=eff_activity,
            condition=eff_condition,
            allow_male_subjects=bool(args.allow_male),
        )
        if not dec.eligible:
            enable_gate = False
            gate_block_reason = f"{dec.status_code}: {dec.reason}"
        else:
            if eff_condition == "auto":
                eff_condition = dec.inferred_condition
            if eff_activity == "auto":
                eff_activity = dec.inferred_activity
    if eff_condition == "auto":
        eff_condition = "bra"
    if eff_activity == "auto":
        eff_activity = "jump_rope"

    track: TrackAnalysisResult | None = None
    advice: AdvisorResult | None = None
    try:
        if enable_gate and args.confirm_adult and args.confirm_cg:
            # ---- Pass 1: streaming Layer 1 + Layer 2 track analysis (1 frame at a time) ----
            track = analyze_video_track_streaming(
                _clip_iter,
                num_frames=b,
                height=h,
                width=w,
                fps=fps,
                pose_keypoints_json=pose_json_str,
                occlusion_mask=occ_mask,
                person_mask=person_mask,
                bg_lock_mode=bg_lock_mode_arg,
                model_dir=model_dir_arg,
                offline=offline_arg,
                target_track=int(args.target_track),
                roi_mode=str(args.roi_mode),
                view_angle=str(args.view_angle),
                camera_stabilize=not bool(args.no_camera_stabilize),
                manual_chest_x=float(args.manual_chest_x),
                manual_chest_y=float(args.manual_chest_y),
                manual_px_per_mm=float(args.manual_px_per_mm),
                chest_tilt_deg=float(args.chest_tilt_deg),
                render_debug=False,
                analyze_all_people=(args.multi_person == "all_confirmed_adults"),
                compact_output=True,
                sparse_occlusion=(occ_mask is None),
                shot_frame_iter_factory=_shot_iter,
            )
            _trim_process_heap()
            if (args.advisor_url or "").strip():
                by_shot_spec, _ = select_advisor_frame_indices_by_shot(b, track)
                needed_ids: set[int] = set()
                for c_ids, m_id in by_shot_spec.values():
                    needed_ids.update(c_ids)
                    needed_ids.add(m_id)
                sampled_u8: dict[int, np.ndarray] = {}
                valid_needed = {fi for fi in needed_ids if 0 <= fi < b}
                if valid_needed:
                    max_need = max(valid_needed)
                    gen_adv = _clip_iter()
                    try:
                        for fi, fr in enumerate(gen_adv):
                            if fi in valid_needed:
                                sampled_u8[fi] = fr.copy()
                            if fi >= max_need:
                                break
                    finally:
                        close_adv = getattr(gen_adv, "close", None)
                        if callable(close_adv):
                            close_adv()
                advice = query_semantic_advisor(
                    sampled_u8,
                    base_url=str(args.advisor_url),
                    model=str(args.advisor_model),
                    backend=str(args.advisor_backend),
                    track=track,
                    prompt=str(args.prompt or ""),
                    enabled=True,
                    timeout_s=float(args.advisor_timeout),
                    on_unavailable=str(args.advisor_on_unavailable),
                    safety_strict=bool(args.advisor_safety_strict),
                    sampled_frame_spec=by_shot_spec,
                )

        audio_src = None if (args.no_audio or fps_changed) else in_path
        need_bust_mask = bool(args.mask_out or args.guide_out)
        common_kw: dict[str, Any] = {
            "fps": fps,
            "volume_ml": float(args.volume_ml),
            "condition": eff_condition,
            "confirm_adult_character": bool(args.confirm_adult),
            "confirm_generated_or_cg": bool(args.confirm_cg),
            "enable_gate": enable_gate,
            "prompt": str(args.prompt or ""),
            "track": track,
            "advice": advice,
            "softness": float(args.softness),
            "damping": float(args.damping),
            "volume_mode": str(args.volume_mode),
            "warp_strength": float(args.strength),
            "warp_mode": str(args.warp_mode),
            "roi_mode": str(args.roi_mode),
            "view_angle": str(args.view_angle),
            "pose_keypoints_json": pose_json_str,
            "occlusion_mask": None if track is not None else occ_mask,
            "person_mask": person_mask,
            "bg_lock_mode": bg_lock_mode_arg,
            "model_dir": model_dir_arg,
            "offline": offline_arg,
            "target_track": int(args.target_track),
            "camera_stabilize": not bool(args.no_camera_stabilize),
            "manual_chest_x": float(args.manual_chest_x),
            "manual_chest_y": float(args.manual_chest_y),
            "manual_px_per_mm": float(args.manual_px_per_mm),
            "chest_tilt_deg": float(args.chest_tilt_deg),
            "capture_pixel_fields": False,
            "multi_person_mode": str(args.multi_person),
            "per_track_volumes_json": str(args.per_track_volumes or ""),
            "compact_output": True,
            "compute_latent_mask": False,
            "in_place_compact": False,
            "shot_frame_iter_factory": _shot_iter,
        }

        def _new_stream_warp(render_dbg: bool, ret_bust: bool) -> tuple[Any, StreamWarpResult]:
            res_obj = StreamWarpResult()
            gen_obj = stream_warp_video_self_refine(
                _clip_iter,
                num_frames=b,
                height=h,
                width=w,
                render_debug=render_dbg,
                return_bust_mask=ret_bust,
                result_out=res_obj,
                **common_kw,
            )
            return gen_obj, res_obj

        outputs_written = {}
        primary_res_holder: list[StreamWarpResult | None] = [None]

        def _drive_primary(
            render_dbg: bool,
            ret_bust: bool,
            comp_idx: int,
            out_path: Path | None,
            out_w: int,
            out_h: int,
            out_audio: Path | None,
        ) -> None:
            def _iter_component() -> Iterator[np.ndarray]:
                gen_obj, res_obj = _new_stream_warp(render_dbg, ret_bust)
                primary_res_holder[0] = res_obj
                try:
                    for item in gen_obj:
                        yield item[comp_idx]
                finally:
                    close_fn = getattr(gen_obj, "close", None)
                    if callable(close_fn):
                        close_fn()

            if out_path is not None:
                outputs_written_key = "video" if comp_idx == 2 else ("debug" if comp_idx == 4 else "mask")
                if comp_idx == 3:
                    def _mask_iter() -> Iterator[np.ndarray]:
                        for g in _iter_component():
                            if g is None:
                                g = np.zeros((h, w), dtype=np.uint8)
                            yield np.repeat(g[..., None], 3, axis=-1)
                    outputs_written[outputs_written_key] = _write_video_stream_atomic(
                        _mask_iter,
                        num_frames=b,
                        width=out_w,
                        height=out_h,
                        out_path=out_path,
                        fps=fps,
                        audio_source=None,
                        crf=int(args.crf),
                        preset=str(args.preset),
                    )
                else:
                    outputs_written[outputs_written_key] = _write_video_stream_atomic(
                        _iter_component,
                        num_frames=b,
                        width=out_w,
                        height=out_h,
                        out_path=out_path,
                        fps=fps,
                        audio_source=out_audio,
                        crf=int(args.crf),
                        preset=str(args.preset),
                        start_frame=int(args.start_frame),
                        audio_fps=src_fps,
                    )
            else:
                for _ in _iter_component():
                    pass

        # Primary pass selection: -o, else --debug-out, else --mask-out, else telemetry-only for --guide-out
        if args.output:
            _drive_primary(False, need_bust_mask, 2, Path(args.output), w, h, audio_src)
        elif args.debug_out:
            _drive_primary(True, need_bust_mask, 4, Path(args.debug_out), w, h, audio_src)
        elif args.mask_out:
            _drive_primary(False, True, 3, Path(args.mask_out), w, h, None)
        elif args.guide_out:
            _drive_primary(False, True, 2, None, w, h, None)
        primary_res = primary_res_holder[0]
        assert primary_res is not None

        if args.debug_out and args.output:
            def _debug_iter() -> Iterator[np.ndarray]:
                gen_d, _ = _new_stream_warp(True, need_bust_mask)
                try:
                    for item in gen_d:
                        yield item[4]
                finally:
                    close_fn = getattr(gen_d, "close", None)
                    if callable(close_fn):
                        close_fn()

            outputs_written["debug"] = _write_video_stream_atomic(
                _debug_iter,
                num_frames=b,
                width=w,
                height=h,
                out_path=Path(args.debug_out),
                fps=fps,
                audio_source=audio_src,
                crf=int(args.crf),
                preset=str(args.preset),
                start_frame=int(args.start_frame),
                audio_fps=src_fps,
            )
        if args.mask_out and (args.output or args.debug_out):
            def _mask_iter2() -> Iterator[np.ndarray]:
                gen_m, _ = _new_stream_warp(False, True)
                try:
                    for item in gen_m:
                        g = item[3]
                        if g is None:
                            g = np.zeros((h, w), dtype=np.uint8)
                        yield np.repeat(g[..., None], 3, axis=-1)
                finally:
                    close_fn = getattr(gen_m, "close", None)
                    if callable(close_fn):
                        close_fn()

            outputs_written["mask"] = _write_video_stream_atomic(
                _mask_iter2,
                num_frames=b,
                width=w,
                height=h,
                out_path=Path(args.mask_out),
                fps=fps,
                audio_source=None,
                crf=int(args.crf),
                preset=str(args.preset),
            )

        guide_out_mask_checked = False
        guide_out_mask_max: float | None = None
        if args.guide_out:
            guide_proxy = SimpleNamespace(
                telemetry=primary_res.telemetry,
                images_rgb=None,
                bust_mask=np.zeros((0, 0, 0), dtype=np.uint8),
                applied=bool(primary_res.applied),
                reason=str(primary_res.reason),
                pixel_warp_fields=None,
                sim=primary_res.sim,
            )
            g_ctx = _prepare_guide_context(
                None,
                guide_proxy,
                track,
                volume_ml=float(args.volume_ml),
                condition=eff_condition,
                fps=fps,
                video_shape=(b, h, w),
                out_mask_max_override=primary_res.outside_mask_max_diff,
            )
            guide_out_mask_checked = True
            guide_out_mask_max = g_ctx["out_mask_max"]
            render_frame = _build_guide_renderer(
                g_ctx,
                applied=bool(primary_res.applied),
                reason=str(primary_res.reason),
                mask_is_u8=True,
            )

            def _guide_iter_stream() -> Iterator[np.ndarray]:
                gen_g, _ = _new_stream_warp(False, True)
                try:
                    for item in gen_g:
                        yield render_frame(item[0], item[1], item[2], item[3])
                finally:
                    close_fn = getattr(gen_g, "close", None)
                    if callable(close_fn):
                        close_fn()

            outputs_written["guide"] = _write_video_stream_atomic(
                _guide_iter_stream,
                num_frames=int(g_ctx["b"]),
                width=int(g_ctx["out_w"]),
                height=int(g_ctx["out_h"]),
                out_path=Path(args.guide_out),
                fps=fps,
                audio_source=audio_src,
                crf=int(args.crf),
                preset=str(args.preset),
                start_frame=int(args.start_frame),
                audio_fps=src_fps,
            )
            _trim_process_heap()

        if guide_out_mask_checked:
            out_mask_max = guide_out_mask_max
        elif not primary_res.applied:
            out_mask_max = 0.0
        elif need_bust_mask and primary_res.outside_mask_max_diff is not None:
            out_mask_max = primary_res.outside_mask_max_diff
        else:
            out_mask_max = None

        reason_str = gate_block_reason if (not enable_gate and gate_block_reason) else primary_res.reason
        summary = {
            "mode": "video_self_refine",
            "input": str(in_path.resolve()),
            "applied": bool(primary_res.applied),
            "reason": reason_str,
            "needs_stage2": bool(primary_res.needs_stage2),
            "outside_mask_checked": out_mask_max is not None,
            "outside_mask_max_diff": round(out_mask_max, 6) if out_mask_max is not None else None,
            "telemetry": primary_res.telemetry,
            "outputs": outputs_written,
        }
        _emit_json(summary, args.json_out, args.print_json)
    except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        print(f"[natupy-warp] ERROR: {exc}", file=sys.stderr)
        return 2

    if not args.print_json:
        status_tag = "APPLIED" if primary_res.applied else "SKIPPED"
        print(f"[natupy-warp] {status_tag}: {reason_str}", file=sys.stderr)
        if not primary_res.applied and (not args.confirm_adult or not args.confirm_cg):
            print(
                "[natupy-warp] Hint: pass both --confirm-adult and --confirm-cg to explicitly enable warping.",
                file=sys.stderr,
            )
        elif primary_res.applied:
            out_m_str = f"{out_mask_max:.4f}" if out_mask_max is not None else "unmeasured"
            print(
                f"[natupy-warp] detJ>={primary_res.telemetry.get('min_det_j', 1.0):.2f} | "
                f"eff_disp={primary_res.telemetry.get('effective_disp_px', 0.0):.1f}px | "
                f"outside_mask={out_m_str}",
                file=sys.stderr,
            )
        for k_out, info in outputs_written.items():
            print(
                f"[natupy-warp] wrote {k_out}: {info['path']} "
                f"({info['width']}x{info['height']}, {info['frames']}f @ {info['fps']}fps, {info['encoder']})",
                file=sys.stderr,
            )

    if args.fail_on_skip and not primary_res.applied:
        return 3
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        _validate_numeric_args(args)
    except ValueError as exc:
        print(f"[natupy-warp] ERROR: {exc}", file=sys.stderr)
        return 2

    # ---- Mode 1: Prompt-only translation (zero input media needed) ----
    if args.prompt_only:
        prompt_text = (args.prompt or "").strip()
        if not prompt_text and args.input:
            prompt_text = str(args.input).strip()
        if not prompt_text:
            parser.error("--prompt-only requires --prompt '...' (or a positional prompt string).")
        try:
            prompt_input_path: Path | None = None
            if args.input:
                if (args.prompt or "").strip():
                    prompt_input_path = Path(args.input)
                else:
                    try:
                        cand_in = Path(args.input)
                        if cand_in.exists():
                            prompt_input_path = cand_in
                    except (OSError, ValueError):
                        prompt_input_path = None
            _validate_non_colliding_paths(
                {
                    "input": prompt_input_path,
                    "--pose-json": Path(args.pose_json) if args.pose_json else None,
                    "--occlusion-mask": Path(args.occlusion_mask) if args.occlusion_mask else None,
                    "--person-mask": Path(args.person_mask) if args.person_mask else None,
                },
                {
                    "output": args.output,
                    "debug-out": args.debug_out,
                    "guide-out": args.guide_out,
                    "mask-out": args.mask_out,
                    "json-out": args.json_out,
                },
                video_output_labels={"output", "debug-out", "guide-out", "mask-out"},
            )
            res = evaluate_and_inject_prompt(
                prompt_text,
                volume_ml=float(args.volume_ml),
                condition=str(args.condition),
                activity=str(args.activity),
                confirm_adult_character=bool(args.confirm_adult),
                allow_male_subjects=bool(args.allow_male),
                softness=float(args.softness),
                damping=float(args.damping),
                volume_mode=str(args.volume_mode),
            )
            summary = {
                "mode": "prompt_only",
                "applied": bool(res["applied"]),
                "gate_status": res["gate_status"],
                "gate_reason": res["gate_reason"],
                "prompt": res["prompt"],
                "physics_clause": res["physics_clause"],
                "metrics": json.loads(res["metrics_json"]),
            }
            _emit_json(summary, args.json_out, args.print_json)
        except (ValueError, OSError) as exc:
            print(f"[natupy-warp] ERROR: {exc}", file=sys.stderr)
            return 2

        if not args.print_json:
            print(res["prompt"])
            print(f"[natupy-warp] {res['gate_status']}: {res['gate_reason']}", file=sys.stderr)
        if args.fail_on_skip and not res["applied"]:
            return 3
        return 0

    # ---- Modes 2 & 3 require an input video or image ----
    if not args.input:
        parser.error("An input video or image path is required (or pass --prompt-only).")

    if args.multi_person == "all_confirmed_adults" and int(args.target_track) >= 0:
        print(
            "[natupy-warp] ERROR: --multi-person all_confirmed_adults cannot be combined with --target-track >= 0; "
            "choose either --multi-person all_confirmed_adults (with --target-track -1) or --target-track <id>.",
            file=sys.stderr,
        )
        return 2

    in_path = Path(args.input)
    try:
        _validate_non_colliding_paths(
            {
                "input": in_path,
                "--pose-json": Path(args.pose_json) if args.pose_json else None,
                "--occlusion-mask": Path(args.occlusion_mask) if args.occlusion_mask else None,
                "--person-mask": Path(args.person_mask) if args.person_mask else None,
            },
            {
                "output": args.output,
                "debug-out": args.debug_out,
                "guide-out": args.guide_out,
                "mask-out": args.mask_out,
                "json-out": args.json_out,
            },
            video_output_labels={"output", "debug-out", "guide-out", "mask-out"},
        )
    except ValueError as exc:
        print(f"[natupy-warp] ERROR: {exc}", file=sys.stderr)
        return 2

    # Hard adult-only minor guard runs unconditionally BEFORE any media work when --prompt is supplied
    minor_hit = check_minor_guard(args.prompt or "")
    if minor_hit is not None:
        blocked = {
            "mode": "inspect" if args.inspect else "warp",
            "applied": False,
            "status": "BLOCKED_MINOR_OR_AMBIGUOUS_AGE",
            "reason": f"Hard adult-only guard triggered ({minor_hit}); refusing processing.",
        }
        try:
            _emit_json(blocked, args.json_out, args.print_json)
        except OSError as exc:
            print(f"[natupy-warp] ERROR: {exc}", file=sys.stderr)
            return 2
        print(f"[natupy-warp] BLOCKED_MINOR_OR_AMBIGUOUS_AGE: {blocked['reason']}", file=sys.stderr)
        return 3 if args.fail_on_skip else 0

    # Load optional pose JSON safely
    pose_json_str = ""
    if args.pose_json:
        pj_path = Path(args.pose_json)
        if not pj_path.is_file():
            print(f"[natupy-warp] ERROR: Pose JSON file not found: {pj_path}", file=sys.stderr)
            return 2
        if pj_path.stat().st_size > _MAX_POSE_JSON_BYTES:
            print(f"[natupy-warp] ERROR: Pose JSON exceeds {_MAX_POSE_JSON_BYTES} byte limit.", file=sys.stderr)
            return 2
        try:
            pose_json_str = pj_path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError) as exc:
            print(f"[natupy-warp] ERROR: Failed to read UTF-8 pose JSON ({pj_path}): {exc}", file=sys.stderr)
            return 2

    # Streaming 2-pass video pipeline (falls back to in-memory path for stills or monkeypatched tests)
    if (
        (not _is_image_path(in_path))
        and (analyze_video_track is _ORIG_ANALYZE_VIDEO_TRACK)
        and (warp_video_self_refine is _ORIG_WARP_VIDEO_SELF_REFINE)
    ):
        return _run_streaming_video_main(args, in_path, pose_json_str, parser)

    # Load input media directly as uint8 to keep RAM ~4-8x lower on long / high-res clips
    try:
        frames_u8, fps, src_fps, is_still = _load_media_u8(
            in_path,
            start_frame=int(args.start_frame),
            end_frame=args.end_frame,
            max_frames=int(args.max_frames),
            fps_override=float(args.fps) if float(args.fps) > 0.0 else None,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"[natupy-warp] ERROR: {exc}", file=sys.stderr)
        return 2
    _trim_process_heap()

    if is_still and not args.inspect:
        if args.multi_person == "all_confirmed_adults" or (args.per_track_volumes or "").strip():
            print(
                "[natupy-warp] ERROR: --multi-person all_confirmed_adults and --per-track-volumes are supported for "
                "video inputs only; for still images use --target-track <id> with --volume.",
                file=sys.stderr,
            )
            return 2

    fps_changed = (not is_still) and (float(args.fps) > 0.0) and (abs(fps - src_fps) > 0.05)
    if fps_changed and not args.no_audio:
        print(
            f"[natupy-warp] WARNING: --fps override ({src_fps:.3f} -> {fps:.3f}) drops audio passthrough to prevent A/V desync.",
            file=sys.stderr,
        )

    b, h, w, _ = frames_u8.shape
    if not is_still:
        pose_json_str = _align_pose_json_for_start_frame(pose_json_str, int(args.start_frame), b)
    model_dir_arg = str(args.model_dir).strip() or None
    offline_arg = bool(args.offline)
    bg_lock_mode_arg = str(args.bg_lock_mode)
    mask_allow_longer = (not is_still) and (
        args.end_frame is not None or (int(args.max_frames) > 0 and b >= int(args.max_frames))
    )

    occ_mask: np.ndarray | None = None
    if args.occlusion_mask:
        try:
            occ_mask = _load_occlusion_mask(
                Path(args.occlusion_mask),
                num_frames=b,
                height=h,
                width=w,
                start_frame=int(args.start_frame),
                allow_longer=mask_allow_longer,
                as_uint8=True,
            )
        except (FileNotFoundError, ValueError, OSError) as exc:
            print(f"[natupy-warp] ERROR: {exc}", file=sys.stderr)
            return 2

    person_mask: np.ndarray | None = None
    if args.person_mask and bg_lock_mode_arg != "off":
        try:
            person_mask = _load_occlusion_mask(
                Path(args.person_mask),
                num_frames=b,
                height=h,
                width=w,
                start_frame=int(args.start_frame),
                allow_longer=mask_allow_longer,
                as_uint8=True,
            )
        except (FileNotFoundError, ValueError, OSError) as exc:
            print(f"[natupy-warp] ERROR: {exc}", file=sys.stderr)
            return 2

    # ---- Mode 2: Read-only multi-person / shot inspection (`--inspect`) ----
    if args.inspect:
        try:
            track = analyze_video_track(
                frames_u8,
                fps=fps,
                pose_keypoints_json=pose_json_str,
                occlusion_mask=occ_mask,
                person_mask=person_mask,
                bg_lock_mode=bg_lock_mode_arg,
                model_dir=model_dir_arg,
                offline=offline_arg,
                target_track=int(args.target_track),
                roi_mode=str(args.roi_mode),
                view_angle=str(args.view_angle),
                camera_stabilize=not bool(args.no_camera_stabilize),
                manual_chest_x=float(args.manual_chest_x),
                manual_chest_y=float(args.manual_chest_y),
                manual_px_per_mm=float(args.manual_px_per_mm),
                chest_tilt_deg=float(args.chest_tilt_deg),
                render_debug=bool(args.debug_out),
                analyze_all_people=(not is_still and args.multi_person == "all_confirmed_adults"),
                compact_output=True,
            )
            outputs_written: dict[str, Any] = {}
            if args.debug_out and track.debug_rgb is not None:
                outputs_written["debug"] = _write_video_atomic(
                    track.debug_rgb,
                    Path(args.debug_out),
                    fps=fps,
                    audio_source=None if (is_still or args.no_audio or fps_changed) else in_path,
                    crf=int(args.crf),
                    preset=str(args.preset),
                    start_frame=int(args.start_frame),
                    audio_fps=src_fps,
                )
            summary = {
                "mode": "inspect",
                "input": str(in_path.resolve()),
                "is_still_image": is_still,
                "frames": b,
                "width": w,
                "height": h,
                "fps": round(fps, 4),
                "has_eligible_subject": bool(track.has_eligible_subject),
                "reason": track.reason,
                "track": track.to_summary_dict(),
                "outputs": outputs_written,
            }
            _emit_json(summary, args.json_out, args.print_json)
        except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
            print(f"[natupy-warp] ERROR: {exc}", file=sys.stderr)
            return 2

        if not args.print_json:
            print(f"[natupy-warp] INSPECT ({w}x{h}, {b}f @ {fps:.2f}fps): {track.reason}", file=sys.stderr)
            for sh in track.shots:
                ppl_str = ", ".join(
                    f"#{p['track_id']}@{p['anchor_xy']}({p['view_angle']})" for p in sh.detected_people_f0
                )
                print(
                    f"  shot [{sh.start}:{sh.end}] method={sh.detection_method} ppl={sh.person_count} "
                    f"eligible={sh.eligible} {('people=[' + ppl_str + ']') if ppl_str else ''}",
                    file=sys.stderr,
                )
        return 0

    # ---- Mode 3: Physics Warp (Video or Still Image) ----
    if not (args.output or args.debug_out or args.guide_out or args.mask_out):
        parser.error("Specify at least one output (-o/--output, --debug-out, --guide-out, --mask-out) or --inspect.")

    # Resolve prompt gating & auto condition/activity consistently with ComfyUI nodes
    enable_gate = True
    gate_block_reason: str | None = None
    eff_condition = str(args.condition)
    eff_activity = str(args.activity)
    if (args.prompt or "").strip():
        dec = evaluate_prompt_gate(
            args.prompt,
            confirm_adult_character=bool(args.confirm_adult),
            activity=eff_activity,
            condition=eff_condition,
            allow_male_subjects=bool(args.allow_male),
        )
        if not dec.eligible:
            enable_gate = False
            gate_block_reason = f"{dec.status_code}: {dec.reason}"
        else:
            if eff_condition == "auto":
                eff_condition = dec.inferred_condition
            if eff_activity == "auto":
                eff_activity = dec.inferred_activity
    if eff_condition == "auto":
        eff_condition = "bra"
    if eff_activity == "auto":
        eff_activity = "jump_rope"

    # Pre-track once so advisor (if enabled) and guide overlay share exact track metadata without duplicate work
    track: TrackAnalysisResult | None = None
    advice: AdvisorResult | None = None
    try:
        if enable_gate and args.confirm_adult and args.confirm_cg:
            track = analyze_video_track(
                frames_u8,
                fps=fps,
                pose_keypoints_json=pose_json_str,
                occlusion_mask=occ_mask,
                person_mask=person_mask,
                bg_lock_mode=bg_lock_mode_arg,
                model_dir=model_dir_arg,
                offline=offline_arg,
                target_track=int(args.target_track),
                roi_mode=str(args.roi_mode),
                view_angle=str(args.view_angle),
                camera_stabilize=not bool(args.no_camera_stabilize),
                manual_chest_x=float(args.manual_chest_x),
                manual_chest_y=float(args.manual_chest_y),
                manual_px_per_mm=float(args.manual_px_per_mm),
                chest_tilt_deg=float(args.chest_tilt_deg),
                render_debug=False,
                analyze_all_people=(not is_still and args.multi_person == "all_confirmed_adults"),
                compact_output=True,
                sparse_occlusion=(occ_mask is None),
            )
            _trim_process_heap()
            if (args.advisor_url or "").strip():
                by_shot_spec, _ = select_advisor_frame_indices_by_shot(b, track)
                needed_ids: set[int] = set()
                for c_ids, m_id in by_shot_spec.values():
                    needed_ids.update(c_ids)
                    needed_ids.add(m_id)
                sampled_u8 = {
                    fi: frames_u8[fi]
                    for fi in needed_ids
                    if 0 <= fi < b
                }
                advice = query_semantic_advisor(
                    sampled_u8,
                    base_url=str(args.advisor_url),
                    model=str(args.advisor_model),
                    backend=str(args.advisor_backend),
                    track=track,
                    prompt=str(args.prompt or ""),
                    enabled=True,
                    timeout_s=float(args.advisor_timeout),
                    on_unavailable=str(args.advisor_on_unavailable),
                    safety_strict=bool(args.advisor_safety_strict),
                    sampled_frame_spec=by_shot_spec,
                )

        if is_still:
            sim_frames = max(3, int(args.frames))
            if enable_gate and args.confirm_adult and args.confirm_cg:
                sim: Any = simulate_from_activity(
                    volume_ml=float(args.volume_ml),
                    condition=eff_condition,
                    activity=eff_activity,
                    frames=sim_frames,
                    fps=fps,
                    confirm_adult_character=True,
                    softness=float(args.softness),
                    damping=float(args.damping),
                    volume_mode=str(args.volume_mode),
                )
            else:
                # Gated-off still image: warp_still_image_canvas fails closed before accessing sim
                sim = None
            ref_f32 = frames_u8.astype(np.float32) * (1.0 / 255.0)
            warp_res = warp_still_image_canvas(
                ref_f32,
                sim,
                confirm_adult_character=bool(args.confirm_adult),
                confirm_generated_or_cg=bool(args.confirm_cg),
                enable_gate=enable_gate,
                prompt=str(args.prompt or ""),
                track=track,
                advice=advice,
                occlusion_mask=occ_mask,
                person_mask=person_mask,
                bg_lock_mode=bg_lock_mode_arg,
                model_dir=model_dir_arg,
                offline=offline_arg,
                target_track=int(args.target_track),
                warp_strength=float(args.strength),
                roi_mode=str(args.roi_mode),
                view_angle=str(args.view_angle),
                pose_keypoints_json=pose_json_str,
                manual_chest_x=float(args.manual_chest_x),
                manual_chest_y=float(args.manual_chest_y),
                manual_px_per_mm=float(args.manual_px_per_mm),
                chest_tilt_deg=float(args.chest_tilt_deg),
                render_debug=bool(args.debug_out),
            )
        else:
            need_orig_after_warp = bool(args.guide_out)
            need_bust_mask = bool(args.mask_out or args.guide_out)
            warp_res = warp_video_self_refine(
                frames_u8,
                fps=fps,
                volume_ml=float(args.volume_ml),
                condition=eff_condition,
                confirm_adult_character=bool(args.confirm_adult),
                confirm_generated_or_cg=bool(args.confirm_cg),
                enable_gate=enable_gate,
                prompt=str(args.prompt or ""),
                track=track,
                advice=advice,
                softness=float(args.softness),
                damping=float(args.damping),
                volume_mode=str(args.volume_mode),
                warp_strength=float(args.strength),
                warp_mode=str(args.warp_mode),
                roi_mode=str(args.roi_mode),
                view_angle=str(args.view_angle),
                pose_keypoints_json=pose_json_str,
                occlusion_mask=occ_mask,
                person_mask=person_mask,
                bg_lock_mode=bg_lock_mode_arg,
                model_dir=model_dir_arg,
                offline=offline_arg,
                target_track=int(args.target_track),
                camera_stabilize=not bool(args.no_camera_stabilize),
                manual_chest_x=float(args.manual_chest_x),
                manual_chest_y=float(args.manual_chest_y),
                manual_px_per_mm=float(args.manual_px_per_mm),
                chest_tilt_deg=float(args.chest_tilt_deg),
                render_debug=bool(args.debug_out),
                capture_pixel_fields=False,
                multi_person_mode=str(args.multi_person),
                per_track_volumes_json=str(args.per_track_volumes or ""),
                compact_output=True,
                compute_latent_mask=False,
                return_bust_mask=need_bust_mask,
                in_place_compact=(not need_orig_after_warp),
            )

        # Free occlusion & person_mask buffers immediately before streaming video outputs
        if track is not None:
            track.occlusion_mask = np.zeros((0, 0, 0), dtype=np.uint8)
            track.occ_patches = None
        occ_mask = None
        person_mask = None
        _trim_process_heap()

        reason_str = gate_block_reason if (not enable_gate and gate_block_reason) else warp_res.reason
        audio_src = None if (is_still or args.no_audio or fps_changed) else in_path
        outputs_written = {}
        guide_out_mask_checked = False
        guide_out_mask_max: float | None = None

        if args.output:
            outputs_written["video"] = _write_video_atomic(
                warp_res.images_rgb,
                Path(args.output),
                fps=fps,
                audio_source=audio_src,
                crf=int(args.crf),
                preset=str(args.preset),
                start_frame=int(args.start_frame),
                audio_fps=src_fps,
            )
        if args.debug_out:
            dbg_frames = warp_res.debug_rgb
            n_out = int(warp_res.images_rgb.shape[0])
            dh, dw = int(dbg_frames.shape[1]), int(dbg_frames.shape[2])
            if dbg_frames.shape[0] == 1 and n_out > 1:
                outputs_written["debug"] = _write_video_stream_atomic(
                    lambda: (dbg_frames[0] for _ in range(n_out)),
                    num_frames=n_out,
                    width=dw,
                    height=dh,
                    out_path=Path(args.debug_out),
                    fps=fps,
                    audio_source=audio_src,
                    crf=int(args.crf),
                    preset=str(args.preset),
                    start_frame=int(args.start_frame),
                    audio_fps=src_fps,
                )
            else:
                outputs_written["debug"] = _write_video_atomic(
                    dbg_frames,
                    Path(args.debug_out),
                    fps=fps,
                    audio_source=audio_src,
                    crf=int(args.crf),
                    preset=str(args.preset),
                    start_frame=int(args.start_frame),
                    audio_fps=src_fps,
                )
        if args.mask_out:
            bm = warp_res.bust_mask
            mb, mh, mw = int(bm.shape[0]), int(bm.shape[1]), int(bm.shape[2])
            bm_is_u8 = bm.dtype == np.uint8

            def _mask_frames() -> Iterator[np.ndarray]:
                for fi in range(mb):
                    g = bm[fi] if bm_is_u8 else np.clip(np.rint(np.clip(bm[fi], 0.0, 1.0) * 255.0), 0.0, 255.0).astype(np.uint8)
                    yield np.repeat(g[..., None], 3, axis=-1)

            outputs_written["mask"] = _write_video_stream_atomic(
                _mask_frames,
                num_frames=mb,
                width=mw,
                height=mh,
                out_path=Path(args.mask_out),
                fps=fps,
                audio_source=None,
                crf=int(args.crf),
                preset=str(args.preset),
            )
        if args.guide_out:
            g_ctx = _prepare_guide_context(
                frames_u8,
                warp_res,
                track,
                volume_ml=float(args.volume_ml),
                condition=eff_condition,
                fps=fps,
            )
            guide_out_mask_checked = True
            guide_out_mask_max = g_ctx["out_mask_max"]
            outputs_written["guide"] = _write_video_stream_atomic(
                lambda: _iter_guided_verification_frames_u8(frames_u8, warp_res, g_ctx),
                num_frames=int(g_ctx["b"]),
                width=int(g_ctx["out_w"]),
                height=int(g_ctx["out_h"]),
                out_path=Path(args.guide_out),
                fps=fps,
                audio_source=audio_src,
                crf=int(args.crf),
                preset=str(args.preset),
                start_frame=int(args.start_frame),
                audio_fps=src_fps,
            )

        if guide_out_mask_checked:
            out_mask_max = guide_out_mask_max
        elif not warp_res.applied:
            out_mask_max = 0.0
        elif not is_still and warp_res.bust_mask.size > 0 and warp_res.images_rgb is not frames_u8:
            out_mask_max = _compute_outside_mask_max_diff(frames_u8, warp_res.images_rgb, warp_res.bust_mask)
        else:
            out_mask_max = None

        summary = {
            "mode": "still_image_canvas" if is_still else "video_self_refine",
            "input": str(in_path.resolve()),
            "applied": bool(warp_res.applied),
            "reason": reason_str,
            "needs_stage2": bool(warp_res.needs_stage2),
            "outside_mask_checked": out_mask_max is not None,
            "outside_mask_max_diff": round(out_mask_max, 6) if out_mask_max is not None else None,
            "telemetry": warp_res.telemetry,
            "outputs": outputs_written,
        }
        _emit_json(summary, args.json_out, args.print_json)
    except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        print(f"[natupy-warp] ERROR: {exc}", file=sys.stderr)
        return 2

    if not args.print_json:
        status_tag = "APPLIED" if warp_res.applied else "SKIPPED"
        print(f"[natupy-warp] {status_tag}: {reason_str}", file=sys.stderr)
        if not warp_res.applied and (not args.confirm_adult or not args.confirm_cg):
            print(
                "[natupy-warp] Hint: pass both --confirm-adult and --confirm-cg to explicitly enable warping.",
                file=sys.stderr,
            )
        elif warp_res.applied:
            out_m_str = f"{out_mask_max:.4f}" if out_mask_max is not None else "unmeasured"
            print(
                f"[natupy-warp] detJ>={warp_res.telemetry.get('min_det_j', 1.0):.2f} | "
                f"eff_disp={warp_res.telemetry.get('effective_disp_px', 0.0):.1f}px | "
                f"outside_mask={out_m_str}",
                file=sys.stderr,
            )
        for k_out, info in outputs_written.items():
            print(
                f"[natupy-warp] wrote {k_out}: {info['path']} "
                f"({info['width']}x{info['height']}, {info['frames']}f @ {info['fps']}fps, {info['encoder']})",
                file=sys.stderr,
            )

    if args.fail_on_skip and not warp_res.applied:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
