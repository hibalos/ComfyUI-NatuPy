"""Shot-aware multi-person thorax tracker, camera motion compensator, yaw/pose analyzer, and occlusion estimator."""

from __future__ import annotations

import json
import math
import pathlib
import threading
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from scipy.signal import butter, medfilt, sosfiltfilt

_ORIG_CASCADE_CLASSIFIER = getattr(cv2, "CascadeClassifier", None)
_CASCADE_CACHE_LOCAL = threading.local()
_ELLIPSE_3X3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_ELLIPSE_5X5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_ELLIPSE_7X7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
_ELLIPSE_9X9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
_ELLIPSE_11X11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))


def _load_cascade_cached(xml_path: pathlib.Path) -> Any:
    """Load an OpenCV CascadeClassifier with thread-local mtime caching (thread-safe & respects monkeypatches)."""
    cls = getattr(cv2, "CascadeClassifier", None)
    if cls is None:
        return None
    p_str = str(xml_path)
    if cls is _ORIG_CASCADE_CLASSIFIER:
        try:
            st = xml_path.stat()
            key = (p_str, st.st_mtime_ns, st.st_size)
            cache: dict[tuple[str, int, int], Any] | None = getattr(_CASCADE_CACHE_LOCAL, "cache", None)
            if cache is None:
                cache = {}
                _CASCADE_CACHE_LOCAL.cache = cache
            cached = cache.get(key)
            if cached is not None:
                return cached
            inst = cls(p_str)
            if len(cache) >= 16:
                cache.clear()
            cache[key] = inst
            return inst
        except OSError:
            pass
    return cls(p_str)


def _smoothstep(x: float | np.ndarray, edge0: float, edge1: float):
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _find_haarcascade_dir() -> pathlib.Path | None:
    if not hasattr(cv2, "CascadeClassifier"):
        return None
    candidates: list[pathlib.Path] = []
    if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
        candidates.append(pathlib.Path(cv2.data.haarcascades))
    candidates.extend(
        [
            pathlib.Path(cv2.__file__).resolve().parent / "data",
            pathlib.Path("/usr/share/opencv4/haarcascades"),
            pathlib.Path("/usr/share/opencv/haarcascades"),
            pathlib.Path("/usr/local/share/opencv4/haarcascades"),
        ]
    )
    for p in candidates:
        if p.exists() and (p / "haarcascade_frontalface_default.xml").exists():
            return p
    return None


def _find_anime_cascade_path() -> pathlib.Path | None:
    if not hasattr(cv2, "CascadeClassifier"):
        return None
    p = pathlib.Path(__file__).resolve().parent / "data" / "lbpcascade_animeface.xml"
    if p.is_file():
        return p
    return None


def _zero_phase_bandpass(x: np.ndarray, fps: float, lo_hz: float, hi_hz: float) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter with safe handling for short clips."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    if n < 6 or fps <= 0:
        return arr - float(np.mean(arr)) if n > 0 else arr
    nyq = 0.5 * float(fps)
    hi = min(hi_hz, nyq * 0.92)
    lo = min(lo_hz, hi * 0.5)
    if hi <= lo or n < 9:
        t = np.arange(n, dtype=np.float64)
        return arr - np.polyval(np.polyfit(t, arr, 1), t)
    sos = butter(2, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
    padlen = min(n - 1, 15)
    try:
        return sosfiltfilt(sos, arr, padlen=padlen)
    except ValueError:
        t = np.arange(n, dtype=np.float64)
        return arr - np.polyval(np.polyfit(t, arr, 1), t)


def _estimate_high_freq_noise_px(dx: np.ndarray, dy: np.ndarray, fps: float, cutoff_hz: float = 6.0) -> float:
    """Estimate tracker high-frequency noise (px RMS) from residual above 6 Hz."""
    n = len(dx)
    if n < 5:
        return 0.0
    nyq = 0.5 * float(fps)
    if nyq > cutoff_hz * 1.08 and n >= 9:
        sos = butter(2, cutoff_hz / nyq, btype="highpass", output="sos")
        padlen = min(n - 1, 12)
        try:
            hx = sosfiltfilt(sos, dx, padlen=padlen)
            hy = sosfiltfilt(sos, dy, padlen=padlen)
            sl = slice(1, -1) if n >= 8 else slice(None)
            return float(math.hypot(float(np.std(hx[sl])), float(np.std(hy[sl]))))
        except ValueError:
            pass
    d2x = np.diff(dx, n=2)
    d2y = np.diff(dy, n=2)
    sx = float(np.median(np.abs(d2x))) / (0.6745 * math.sqrt(6.0)) if len(d2x) else 0.0
    sy = float(np.median(np.abs(d2y))) / (0.6745 * math.sqrt(6.0)) if len(d2y) else 0.0
    return float(math.hypot(sx, sy))


def detect_shot_cuts(frames_u8_rgb: np.ndarray) -> list[tuple[int, int]]:
    """Partition a video clip into independent shot segments [start, end).

    Uses 64x36 HSV histogram difference (> 0.45) confirmed by frame L1 jump so
    tracking, smoothing, and NatuPy physics NEVER cross shot cuts.
    """
    b = int(frames_u8_rgb.shape[0])
    if b <= 1:
        return [(0, b)]

    small_rgb = np.empty((b, 36, 64, 3), dtype=np.uint8)
    hs_hists: list[np.ndarray] = []
    v_hists: list[np.ndarray] = []
    h, w = int(frames_u8_rgb.shape[1]), int(frames_u8_rgb.shape[2])
    stride = 4 if (h >= 256 and w >= 256) else (2 if (h >= 128 and w >= 128) else 1)

    for t in range(b):
        src_t = frames_u8_rgb[t, ::stride, ::stride] if stride > 1 else frames_u8_rgb[t]
        sm = cv2.resize(src_t, (64, 36), interpolation=cv2.INTER_AREA)
        small_rgb[t] = sm
        hsv = cv2.cvtColor(sm, cv2.COLOR_RGB2HSV)
        hs = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256]).astype(np.float32).ravel()
        hs /= max(float(hs.sum()), 1e-6)
        vh = cv2.calcHist([hsv], [2], None, [16], [0, 256]).astype(np.float32).ravel()
        vh /= max(float(vh.sum()), 1e-6)
        hs_hists.append(hs)
        v_hists.append(vh)

    hist_diffs = np.zeros(b - 1, dtype=np.float64)
    l1_diffs = np.zeros(b - 1, dtype=np.float64)
    for t in range(b - 1):
        hs_l1 = 0.5 * float(np.sum(np.abs(hs_hists[t + 1] - hs_hists[t])))
        v_l1 = 0.5 * float(np.sum(np.abs(v_hists[t + 1] - v_hists[t])))
        hist_diffs[t] = max(hs_l1, 0.85 * v_l1)
        l1_diffs[t] = float(cv2.absdiff(small_rgb[t + 1], small_rgb[t]).mean()) / 255.0

    med_l1 = float(np.median(l1_diffs)) if len(l1_diffs) else 0.0
    l1_thr = max(0.08, min(0.22, med_l1 * 2.5 + 0.04))

    cuts = [0]
    for t in range(b - 1):
        if hist_diffs[t] > 0.45 and l1_diffs[t] > l1_thr:
            cuts.append(t + 1)
    cuts.append(b)

    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]


@dataclass
class _PersonObs:
    """Single-frame person detection normalized to pixel coordinates."""

    frame_idx: int
    bbox: tuple[float, float, float, float]
    torso_xy: tuple[float, float]
    anchor_type: str  # "thorax_midline" | "chest_apex"
    px_per_mm: float
    yaw_rad: float
    confidence: float
    keypoints: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    method: str = ""
    has_torso_anchor: bool = True
    face_box: tuple[float, float, float, float] | None = None
    native_view: str = ""
    native_px_per_mm: float = 0.0


def _obs_native_ppm(obs: _PersonObs) -> float:
    return float(obs.native_px_per_mm) if obs.native_px_per_mm > 0.0 else float(obs.px_per_mm)


def _project_obs_for_view(obs: _PersonObs, view_hint: str) -> _PersonObs:
    """Apply an explicit view_hint AFTER detection, tracking, and multi-person arbitration finish."""
    if view_hint == "auto" or obs.method in ("manual", "openpose_keypoints", "openpose_partial"):
        return obs
    yaw = math.pi * 0.5 if view_hint == "side_right" else (-math.pi * 0.5 if view_hint == "side_left" else 0.0)
    ppm = obs.px_per_mm
    torso_xy = obs.torso_xy
    bbox = obs.bbox

    if obs.method == "opencv_haar":
        if obs.face_box is not None:
            fx, fy, fw, fh = obs.face_box
        else:
            bx0, by0, bx1, by1 = obs.bbox
            fw = max(1.0, (bx1 - bx0) / 2.6)
            fh = max(1.0, (by1 - by0) / 3.4)
            fx = bx0 + 0.8 * fw
            fy = by0 + 0.2 * fh
        face_cx = fx + 0.5 * fw
        face_bot = fy + fh
        if view_hint == "side_right":
            ppm = float(np.clip(fh / 155.0, 0.25, 3.0))
            torso_xy = (face_cx - 0.65 * fw, face_bot + 1.85 * fh)
        elif view_hint == "side_left":
            ppm = float(np.clip(fh / 155.0, 0.25, 3.0))
            torso_xy = (face_cx + 0.65 * fw, face_bot + 1.85 * fh)
        else:
            ppm = float(np.clip(fh / 185.0, 0.25, 3.0))
            torso_xy = (face_cx, face_bot + 1.42 * fh)
        bbox = (fx - 0.8 * fw, fy - 0.2 * fh, fx + 1.8 * fw, face_bot + 2.2 * fh)
    elif obs.method == "opencv_anime_lbp":
        if obs.face_box is not None:
            fx, fy, fw, fh = obs.face_box
        else:
            bx0, by0, bx1, by1 = obs.bbox
            fw = max(1.0, (bx1 - bx0) / 2.1)
            fh = max(1.0, (by1 - by0) / 2.4)
            fx = bx0 + 0.55 * fw
            fy = by0 + 0.10 * fh
        face_cx = fx + 0.5 * fw
        ppm = float(np.clip(fh / 270.0, 0.25, 3.0))
        if view_hint == "side_right":
            thorax_x = face_cx - 0.35 * fw
        elif view_hint == "side_left":
            thorax_x = face_cx + 0.35 * fw
        else:
            thorax_x = face_cx
        torso_xy = (thorax_x, fy + 1.44 * fh)
        bbox = (fx - 0.55 * fw, fy - 0.10 * fh, fx + 1.55 * fw, fy + 2.30 * fh)
    elif obs.method == "skin_heuristic_fallback" and obs.face_box is not None:
        fx, fy, fw, fh = obs.face_box
        if abs(obs.torso_xy[1] - (fy + 1.56 * fh)) < 2.5:
            hcx = fx + 0.5 * fw
            if view_hint == "side_right":
                thorax_x = hcx - 0.28 * fh
            elif view_hint == "side_left":
                thorax_x = hcx + 0.28 * fh
            else:
                thorax_x = hcx
            torso_xy = (thorax_x, fy + 1.56 * fh)

    return _PersonObs(
        frame_idx=obs.frame_idx,
        bbox=bbox,
        torso_xy=torso_xy,
        anchor_type=obs.anchor_type,
        px_per_mm=ppm,
        yaw_rad=yaw,
        confidence=obs.confidence,
        keypoints=obs.keypoints,
        method=obs.method,
        has_torso_anchor=obs.has_torso_anchor,
        face_box=obs.face_box,
        native_view=obs.native_view,
        native_px_per_mm=_obs_native_ppm(obs),
    )


def _build_manual_ref_bank(
    frame_gray: np.ndarray,
    cx0: float,
    cy0: float,
    yaw0: float,
    ppm: float,
) -> list[tuple[np.ndarray, float, float, int, int]]:
    """Build spatially distributed textured reference patches around the manual upper-torso anchor."""
    h, w = frame_gray.shape[:2]
    if min(h, w) < 96 or ppm <= 0.05:
        return []
    pw = max(20, min(48, int(round(62.0 * ppm))))
    ph = pw
    if pw >= w - 8 or ph >= h - 8:
        return []
    cx_mid = cx0 - 100.0 * math.sin(yaw0) * ppm
    offsets_mm = (
        (-65.0, -145.0),
        (0.0, -145.0),
        (65.0, -145.0),
        (-60.0, -80.0),
        (0.0, -80.0),
        (60.0, -80.0),
        (0.0, -20.0),
    )
    bank: list[tuple[np.ndarray, float, float, int, int]] = []
    for dx_mm, dy_mm in offsets_mm:
        pcx = cx_mid + dx_mm * ppm
        pcy = cy0 + dy_mm * ppm
        x0 = int(round(pcx - 0.5 * pw))
        y0 = int(round(pcy - 0.5 * ph))
        if x0 < 0 or y0 < 0 or x0 + pw > w or y0 + ph > h:
            continue
        crop = frame_gray[y0 : y0 + ph, x0 : x0 + pw]
        if float(np.std(crop)) < 10.0:
            continue
        # Require genuine 2D corner texture (rejects 1D straight edges of solid synthetic rectangles!)
        crop_f = crop.astype(np.float32)
        if float(np.std(np.diff(crop_f, axis=1))) < 3.0 or float(np.std(np.diff(crop_f, axis=0))) < 3.0:
            continue
        bank.append((crop.copy(), float(x0) - cx0, float(y0) - cy0, pw, ph))
    return bank


def _register_manual_ref_patches(
    frame_gray: np.ndarray,
    bank: list[tuple[np.ndarray, float, float, int, int]],
    pred_x: float,
    pred_y: float,
    ppm: float,
    *,
    wide_search: bool = False,
    cur_scale: float = 1.0,
    multi_scale: bool = False,
) -> tuple[bool, float, float, float, float, int, float, float]:
    """Match a manual reference patch bank around (pred_x, pred_y) with consensus, margin & optional multi-scale zoom.

    Returns (accepted, corr_dx, corr_dy, max_ncc, med_ncc, n_inliers, min_margin, best_scale).
    """
    h, w = frame_gray.shape[:2]
    n_bank = len(bank)
    if n_bank < 2:
        return (False, 0.0, 0.0, 0.0, 0.0, 0, 0.0, cur_scale)
    min_agree = 3 if n_bank >= 4 else 2
    base_r = max(28, min(96, int(round(75.0 * ppm))))
    search_r = min(140, int(round(1.6 * base_r))) if wide_search else base_r

    if multi_scale:
        scales = sorted({round(float(np.clip(cur_scale * m, 0.65, 1.60)), 3) for m in (0.94, 0.97, 1.0, 1.03, 1.06, 1.09)})
    else:
        scales = [round(float(np.clip(cur_scale, 0.65, 1.60)), 3)]

    def _match_at_scale(sc: float) -> tuple[bool, float, float, float, float, int, float, float]:
        torso_w = max(80.0, 210.0 * ppm * sc)
        spread_thr = max(4.0, 0.04 * torso_w)
        max_step_disp = float(search_r) * 1.10
        all_peaks: list[float] = []
        votes: list[tuple[float, float, float, float]] = []
        for tmpl, rel_x, rel_y, pw, ph in bank:
            if abs(sc - 1.0) > 1e-3:
                pw_s = max(12, int(round(pw * sc)))
                ph_s = max(12, int(round(ph * sc)))
                if pw_s >= w - 4 or ph_s >= h - 4:
                    continue
                interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR
                tmpl_s = cv2.resize(tmpl, (pw_s, ph_s), interpolation=interp)
                rel_x_s = rel_x * sc
                rel_y_s = rel_y * sc
            else:
                pw_s, ph_s = pw, ph
                tmpl_s = tmpl
                rel_x_s, rel_y_s = rel_x, rel_y
            exp_x = pred_x + rel_x_s
            exp_y = pred_y + rel_y_s
            sx0 = max(0, int(math.floor(exp_x)) - search_r)
            sy0 = max(0, int(math.floor(exp_y)) - search_r)
            sx1 = min(w, int(math.ceil(exp_x)) + pw_s + search_r)
            sy1 = min(h, int(math.ceil(exp_y)) + ph_s + search_r)
            if sx1 - sx0 < pw_s + 2 or sy1 - sy0 < ph_s + 2:
                continue
            search = frame_gray[sy0:sy1, sx0:sx1]
            if float(np.std(search)) < 1.0:
                all_peaks.append(0.0)
                continue
            res = cv2.matchTemplate(search, tmpl_s, cv2.TM_CCOEFF_NORMED)
            _, best_v, _, best_loc = cv2.minMaxLoc(res)
            if not math.isfinite(best_v):
                continue
            all_peaks.append(float(best_v))
            bx, by = best_loc
            supp_r = max(6, min(pw_s, ph_s) // 3)
            res_supp = res.copy()
            ry0_s, ry1_s = max(0, by - supp_r), min(res.shape[0], by + supp_r + 1)
            rx0_s, rx1_s = max(0, bx - supp_r), min(res.shape[1], bx + supp_r + 1)
            res_supp[ry0_s:ry1_s, rx0_s:rx1_s] = -1.0
            second_v = float(res_supp.max()) if res_supp.size > 0 else -1.0
            margin_i = float(best_v) - max(second_v, -1.0)
            dx_i = (float(sx0 + bx) - pred_x) - rel_x_s
            dy_i = (float(sy0 + by) - pred_y) - rel_y_s
            if best_v >= 0.58 and margin_i >= 0.05 and math.hypot(dx_i, dy_i) <= max_step_disp:
                votes.append((dx_i, dy_i, float(best_v), margin_i))

        max_ncc = max(all_peaks) if all_peaks else 0.0
        med_ncc = float(np.median(all_peaks)) if all_peaks else 0.0
        if len(votes) < min_agree:
            return (False, 0.0, 0.0, max_ncc, med_ncc, 0, 0.0, sc)

        med_dx = float(np.median([v[0] for v in votes]))
        med_dy = float(np.median([v[1] for v in votes]))
        inliers = [v for v in votes if math.hypot(v[0] - med_dx, v[1] - med_dy) <= spread_thr]
        if len(inliers) < min_agree:
            return (False, 0.0, 0.0, max_ncc, med_ncc, len(inliers), 0.0, sc)
        corr_dx = float(np.median([v[0] for v in inliers]))
        corr_dy = float(np.median([v[1] for v in inliers]))
        min_margin = min(v[3] for v in inliers)
        return (True, corr_dx, corr_dy, max_ncc, med_ncc, len(inliers), min_margin, sc)

    best_acc: tuple[bool, float, float, float, float, int, float, float] | None = None
    best_rej: tuple[bool, float, float, float, float, int, float, float] | None = None
    for sc in scales:
        out = _match_at_scale(sc)
        if out[0]:
            if best_acc is None or (out[5], out[4]) > (best_acc[5], best_acc[4]):
                best_acc = out
        else:
            if best_rej is None or out[4] > best_rej[4]:
                best_rej = out
    return best_acc if best_acc is not None else (best_rej or (False, 0.0, 0.0, 0.0, 0.0, 0, 0.0, cur_scale))


def _measure_fg_cadence(
    shot_u8: np.ndarray,
    anchor_x: np.ndarray,
    anchor_y: np.ndarray,
    yaw_rad: np.ndarray,
    anchor_type: str,
    ppm: float,
    step_px: np.ndarray | None = None,
) -> tuple[str, np.ndarray]:
    """Detect foreground-specific limited animation (2s / 3s / irregular mixed holds) independent of background panning."""
    n, h, w = shot_u8.shape[:3]
    hold_mask = np.zeros(n, dtype=bool)
    if n < 12 or min(h, w) < 64 or ppm <= 0.05:
        return ("continuous", hold_mask)

    cw = max(24, min(w - 4, 2 * int(round(70.0 * ppm))))
    ch = max(24, min(h - 4, 2 * int(round(80.0 * ppm))))
    if cw < 16 or ch < 16:
        return ("continuous", hold_mask)

    fg_diff = np.zeros(n, dtype=np.float64)
    prev_xy: tuple[float, float] | None = None
    prev_crop: np.ndarray | None = None
    for t in range(n):
        yt = float(yaw_rad[t])
        if anchor_type == "chest_apex":
            cx = float(anchor_x[t]) - 100.0 * math.sin(yt) * ppm
        else:
            cx = float(anchor_x[t]) + 50.0 * math.sin(yt) * ppm
        cy = float(anchor_y[t]) - 25.0 * ppm
        cx_c = float(np.clip(cx, 0.5 * cw, w - 0.5 * cw))
        cy_c = float(np.clip(cy, 0.5 * ch, h - 0.5 * ch))
        patch_rgb = cv2.getRectSubPix(shot_u8[t], (cw, ch), (cx_c, cy_c))
        patch_g = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2GRAY)
        if prev_crop is not None and prev_xy is not None:
            d_aligned = float(cv2.absdiff(patch_g, prev_crop).mean())
            if math.hypot(cx_c - prev_xy[0], cy_c - prev_xy[1]) > 0.15:
                prev_same_rgb = cv2.getRectSubPix(shot_u8[t - 1], (cw, ch), (cx_c, cy_c))
                prev_same_g = cv2.cvtColor(prev_same_rgb, cv2.COLOR_RGB2GRAY)
                d_same = float(cv2.absdiff(patch_g, prev_same_g).mean())
                base_diff = min(d_aligned, d_same)
            else:
                d_same = d_aligned
                base_diff = d_aligned
            if step_px is not None and t < len(step_px):
                # Capture translation-only stepped drawings while keeping centered held cels on panning bg at ~0!
                fg_diff[t] = max(base_diff, min(d_same, 2.5 * float(step_px[t])))
            else:
                fg_diff[t] = base_diff
        prev_crop = patch_g
        prev_xy = (cx_c, cy_c)

    p75_fg = float(np.percentile(fg_diff[1:], 75))
    if p75_fg < 6.0:
        return ("continuous", hold_mask)

    hold_thr = min(2.8, max(2.2, 0.25 * p75_fg))
    is_hold = fg_diff[1:] < hold_thr
    hold_frac = float(np.mean(is_hold))
    active_cnt = int(np.sum(~is_hold))
    if hold_frac < 0.30 or active_cnt < 3:
        return ("continuous", hold_mask)

    # Require genuine low hold-frame MAD and strong hold/active contrast (prevents continuous 24 fps side clips like S3 from misclassifying!)
    med_hold = float(np.median(fg_diff[1:][is_hold]))
    med_active = float(np.median(fg_diff[1:][~is_hold]))
    if med_hold > 2.2 or (med_active / max(med_hold, 0.3)) < 2.5:
        return ("continuous", hold_mask)

    # Require repeated short hold runs (supports 2s=1, 3s=2, and irregular mixed 2s/3s runs without fixed parity,
    # while rejecting continuous 24 fps clips that merely contain long static pauses between hand waves!)
    hold_runs: list[int] = []
    cur_run = 0
    for hv in is_hold:
        if bool(hv):
            cur_run += 1
        elif cur_run > 0:
            hold_runs.append(cur_run)
            cur_run = 0
    if cur_run > 0:
        hold_runs.append(cur_run)

    if len(hold_runs) < 2:
        return ("continuous", hold_mask)
    max_run = max(hold_runs)
    med_run = float(np.median(hold_runs))
    short_run_frac = sum(1 for r in hold_runs if r <= 3) / float(len(hold_runs))
    if med_run > 2.5 or short_run_frac < 0.75 or max_run >= int(math.ceil(0.65 * (n - 1))):
        return ("continuous", hold_mask)

    hold_mask[1:] = is_hold
    return ("stepped_foreground", hold_mask)


def _safe_finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if not isinstance(val, (int, float, np.integer, np.floating)):
        return None
    try:
        f = float(val)
    except (OverflowError, ValueError, TypeError):
        return None
    return f if math.isfinite(f) else None


def _parse_single_pose_frame(
    frame_obj: dict[str, Any], width: int, height: int
) -> tuple[list[_PersonObs], str | None]:
    """Parse all people from one OpenPose/DWPose frame dict (COCO-18 or BODY_25).

    Validates canvas dimensions and numeric keypoints defensively, returning
    `(obs_list, error_reason_or_None)`. Also records partial face-only people
    with `has_torso_anchor=False` so multi-person fail-closed catches them.
    """
    if "people" in frame_obj and not isinstance(frame_obj["people"], list):
        return ([], "SKIPPED_MALFORMED_POSE_JSON: 'people' must be a list.")
    people = frame_obj.get("people", [])

    if "canvas_width" in frame_obj:
        cw = _safe_finite_float(frame_obj["canvas_width"])
        if cw is None or cw <= 0.0:
            return ([], "SKIPPED_MALFORMED_POSE_JSON: invalid canvas_width.")
        canvas_w = cw
    else:
        canvas_w = float(width)

    if "canvas_height" in frame_obj:
        ch = _safe_finite_float(frame_obj["canvas_height"])
        if ch is None or ch <= 0.0:
            return ([], "SKIPPED_MALFORMED_POSE_JSON: invalid canvas_height.")
        canvas_h = ch
    else:
        canvas_h = float(height)

    sx, sy = width / max(canvas_w, 1.0), height / max(canvas_h, 1.0)

    out: list[_PersonObs] = []
    for p in people:
        if not isinstance(p, dict):
            return ([], "SKIPPED_MALFORMED_POSE_JSON: person entry must be an object.")
        if "pose_keypoints_2d" not in p:
            continue
        kp_raw = p["pose_keypoints_2d"]
        if not isinstance(kp_raw, (list, tuple)) or (len(kp_raw) % 3 != 0):
            return ([], "SKIPPED_MALFORMED_POSE_JSON: pose_keypoints_2d must be a list of (x, y, c) triples.")
        if len(kp_raw) == 0:
            continue

        kp: list[float] = []
        for elem in kp_raw:
            fv = _safe_finite_float(elem)
            if fv is None:
                return ([], "SKIPPED_MALFORMED_POSE_JSON: keypoint contains non-numeric, null, or non-finite value.")
            kp.append(fv)

        n_pts = len(kp) // 3
        conf_xs = [kp[3 * i] for i in range(n_pts) if kp[3 * i + 2] > 0.05]
        conf_ys = [kp[3 * i + 1] for i in range(n_pts) if kp[3 * i + 2] > 0.05]
        is_norm = (
            bool(conf_xs)
            and min(conf_xs) >= -0.05
            and min(conf_ys) >= -0.05
            and max(conf_xs) <= 1.05
            and max(conf_ys) <= 1.05
            and canvas_w > 2.0
        )

        def get_pt(idx: int) -> tuple[float, float, float]:
            if 3 * idx + 2 >= len(kp):
                return (0.0, 0.0, 0.0)
            x, y, c = kp[3 * idx], kp[3 * idx + 1], kp[3 * idx + 2]
            if is_norm:
                x *= width
                y *= height
            else:
                x *= sx
                y *= sy
            return (x, y, c)

        is_body25 = len(kp) >= 75
        pts = {
            "nose": get_pt(0),
            "neck": get_pt(1),
            "r_sh": get_pt(2),
            "r_elb": get_pt(3),
            "r_wri": get_pt(4),
            "l_sh": get_pt(5),
            "l_elb": get_pt(6),
            "l_wri": get_pt(7),
            "mid_hip": get_pt(8) if is_body25 else (0.0, 0.0, 0.0),
            "r_hip": get_pt(9 if is_body25 else 8),
            "l_hip": get_pt(12 if is_body25 else 11),
            "r_eye": get_pt(15 if is_body25 else 14),
            "l_eye": get_pt(16 if is_body25 else 15),
            "r_ear": get_pt(17 if is_body25 else 16),
            "l_ear": get_pt(18 if is_body25 else 17),
        }

        neck = pts["neck"]
        r_sh = pts["r_sh"]
        l_sh = pts["l_sh"]
        nose = pts["nose"]
        has_torso = not (neck[2] < 0.15 and max(r_sh[2], l_sh[2]) < 0.15)

        if not has_torso:
            # Still record credible partial person observations (e.g. face-only 2nd person)
            # so multi-person fail-closed catches them accurately!
            face_pts = [q for q in (pts["nose"], pts["r_eye"], pts["l_eye"], pts["r_ear"], pts["l_ear"]) if q[2] >= 0.25]
            all_conf_pts = [get_pt(i) for i in range(n_pts) if kp[3 * i + 2] >= 0.25]
            if len(face_pts) >= 2 or nose[2] >= 0.45 or len(all_conf_pts) >= 3:
                ref_pts = face_pts if face_pts else all_conf_pts
                xs_p = [q[0] for q in ref_pts]
                ys_p = [q[1] for q in ref_pts]
                ppm_p = float(np.clip(height / 620.0, 0.25, 3.0))
                cx_p = float(np.mean(xs_p))
                cy_p = float(np.mean(ys_p)) + (165.0 * ppm_p if face_pts else 0.0)
                pad_x = 90.0 * ppm_p
                pad_y = 60.0 * ppm_p
                bbox_p = (min(xs_p) - pad_x, min(ys_p) - pad_y, max(xs_p) + pad_x, max(ys_p) + pad_y)
                conf_p = float(np.mean([q[2] for q in ref_pts]))
                out.append(
                    _PersonObs(
                        frame_idx=0,
                        bbox=bbox_p,
                        torso_xy=(cx_p, cy_p),
                        anchor_type="thorax_midline",
                        px_per_mm=ppm_p,
                        yaw_rad=0.0,
                        confidence=min(1.0, max(0.25, conf_p)),
                        keypoints=pts,
                        method="openpose_partial",
                        has_torso_anchor=False,
                    )
                )
            continue

        if neck[2] >= 0.15:
            nx, ny = neck[0], neck[1]
        elif r_sh[2] >= 0.15 and l_sh[2] >= 0.15:
            nx, ny = 0.5 * (r_sh[0] + l_sh[0]), 0.5 * (r_sh[1] + l_sh[1])
        else:
            sh = r_sh if r_sh[2] >= l_sh[2] else l_sh
            nx, ny = sh[0], sh[1]

        # Yaw-invariant vertical scale ONLY (never horizontal shoulder span!)
        hip_ys = [q[1] for q in (pts["mid_hip"], pts["r_hip"], pts["l_hip"]) if q[2] >= 0.15]
        spine_h = (float(np.mean(hip_ys)) - ny) if hip_ys else 0.0
        ear_ys = [q[1] for q in (pts["r_ear"], pts["l_ear"]) if q[2] >= 0.15]
        head_ref_y = nose[1] if nose[2] >= 0.15 else (float(np.mean(ear_ys)) if ear_ys else ny)
        head_neck = (ny - head_ref_y) if (nose[2] >= 0.15 or ear_ys) and ny > head_ref_y else 0.0

        if spine_h > 25.0:
            ppm = float(np.clip(spine_h / 440.0, 0.20, 4.0))
        elif head_neck > 12.0:
            ppm = float(np.clip(head_neck / 155.0, 0.20, 4.0))
        else:
            ppm = float(np.clip(height / 620.0, 0.25, 3.0))

        # Continuous yaw estimate: c = signed shoulder span, s = signed nose/ear offset
        if l_sh[2] >= 0.15 and r_sh[2] >= 0.15:
            c_yaw = float(np.clip((l_sh[0] - r_sh[0]) / max(340.0 * ppm, 1.0), -1.25, 1.25))
        else:
            c_yaw = 0.0

        s_yaw = 0.0
        if nose[2] >= 0.15:
            s_yaw = float(np.clip((nose[0] - nx) / max(95.0 * ppm, 1.0), -1.25, 1.25))
            if abs(c_yaw) < 0.22 and abs(s_yaw) > 0.15:
                s_yaw = math.copysign(max(abs(s_yaw), 0.75), s_yaw)
        else:
            r_ear_v = pts["r_ear"][2] >= 0.15
            l_ear_v = pts["l_ear"][2] >= 0.15
            face_vis = pts["r_eye"][2] >= 0.15 or pts["l_eye"][2] >= 0.15
            if not face_vis and c_yaw < -0.20:
                c_yaw = min(c_yaw, -0.85)
                s_yaw = 0.0
            elif r_ear_v and not l_ear_v:
                s_yaw = 0.85
            elif l_ear_v and not r_ear_v:
                s_yaw = -0.85

        yaw_rad = 0.0 if (abs(c_yaw) < 1e-4 and abs(s_yaw) < 1e-4) else math.atan2(s_yaw, c_yaw)

        thorax_x = nx
        thorax_y = ny + 165.0 * ppm

        valid_pts = [(v[0], v[1]) for v in pts.values() if v[2] >= 0.15]
        xs = [q[0] for q in valid_pts]
        ys = [q[1] for q in valid_pts]
        pad_x = 90.0 * ppm
        pad_y = 60.0 * ppm
        bbox = (min(xs) - pad_x, min(ys) - pad_y, max(xs) + pad_x, max(ys) + pad_y)
        conf = float(np.mean([q[2] for q in (neck, r_sh, l_sh) if q[2] >= 0.15]))

        out.append(
            _PersonObs(
                frame_idx=0,
                bbox=bbox,
                torso_xy=(thorax_x, thorax_y),
                anchor_type="thorax_midline",
                px_per_mm=ppm,
                yaw_rad=yaw_rad,
                confidence=min(1.0, max(0.3, conf)),
                keypoints=pts,
                method="openpose_keypoints",
                has_torso_anchor=True,
            )
        )
    return (out, None)


def _extract_pose_per_frame(
    pose_keypoints: Any,
    pose_keypoints_json: str,
    b: int,
    width: int,
    height: int,
) -> tuple[bool, bool, list[list[_PersonObs]], str | None]:
    """Return (pose_was_provided, is_per_frame_list, per_frame_obs_list, error_reason_or_None)."""
    raw: Any = None
    json_provided = False
    if pose_keypoints is not None:
        raw = pose_keypoints
    elif pose_keypoints_json and pose_keypoints_json.strip():
        json_provided = True
        try:
            raw = json.loads(pose_keypoints_json)
        except (json.JSONDecodeError, RecursionError, OverflowError, ValueError, TypeError):
            return (True, False, [], "SKIPPED_MALFORMED_POSE_JSON: pose_keypoints_json is not valid JSON.")

    if raw is None:
        if json_provided:
            return (True, False, [], "SKIPPED_MALFORMED_POSE_JSON: pose_keypoints_json must be an object or array, not null.")
        return (False, False, [], None)

    per_frame: list[list[_PersonObs]] = [[] for _ in range(b)]
    if isinstance(raw, dict):
        obs, err = _parse_single_pose_frame(raw, width, height)
        if err is not None:
            return (True, False, [], err)
        for o in obs:
            o.frame_idx = 0
        if b > 0:
            per_frame[0] = obs
        return (True, False, per_frame, None)

    if isinstance(raw, list):
        if len(raw) == 0:
            return (True, False, per_frame, None)
        if len(raw) == 1:
            if not isinstance(raw[0], dict):
                return (True, False, [], "SKIPPED_MALFORMED_POSE_JSON: frame entry must be an object.")
            obs, err = _parse_single_pose_frame(raw[0], width, height)
            if err is not None:
                return (True, False, [], err)
            for o in obs:
                o.frame_idx = 0
            if b > 0:
                per_frame[0] = obs
            return (True, False, per_frame, None)
        for t in range(min(b, len(raw))):
            item = raw[t]
            if not isinstance(item, dict):
                return (True, True, [], f"SKIPPED_MALFORMED_POSE_JSON: frame {t} entry must be an object.")
            obs, err = _parse_single_pose_frame(item, width, height)
            if err is not None:
                return (True, True, [], err)
            for o in obs:
                o.frame_idx = t
            per_frame[t] = obs
        return (True, True, per_frame, None)

    return (True, False, [], "SKIPPED_MALFORMED_POSE_JSON: expected dict or list of frame dicts.")


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(aa + ab - inter, 1e-6)


def _match_tracklets(
    obs_by_frame: list[list[_PersonObs]],
    width: int,
    height: int,
    *,
    max_stale_frames: int = 30,
) -> list[list[_PersonObs]]:
    """Greedy IoU + torso-center distance tracklet linking within a single shot.

    - Immediately marks newly created track IDs in `used_tracks` so two nearby observations
      in the SAME frame can NEVER be merged into one track.
    - Enforces `max_stale_frames` expiration to avoid stale re-association.
    """
    tracks: list[list[_PersonObs]] = []
    max_dist = 0.25 * max(width, height)

    for frame_obs in obs_by_frame:
        if not frame_obs:
            continue
        used_tracks: set[int] = set()
        ordered = sorted(frame_obs, key=lambda o: o.torso_xy[0])
        for obs in ordered:
            best_tid = -1
            best_score = -1.0
            for tid, tr in enumerate(tracks):
                if tid in used_tracks:
                    continue
                last = tr[-1]
                # Never match same-frame observations or stale tracks older than max_stale_frames
                gap = obs.frame_idx - last.frame_idx
                if gap <= 0 or gap > max_stale_frames:
                    continue
                iou = _box_iou(last.bbox, obs.bbox)
                dist = math.hypot(last.torso_xy[0] - obs.torso_xy[0], last.torso_xy[1] - obs.torso_xy[1])
                if iou > 0.15 or dist < max_dist:
                    score = iou * 2.0 + max(0.0, 1.0 - dist / max(max_dist, 1.0))
                    if score > best_score:
                        best_score = score
                        best_tid = tid
            if best_tid >= 0:
                tracks[best_tid].append(obs)
                used_tracks.add(best_tid)
            else:
                new_tid = len(tracks)
                tracks.append([obs])
                used_tracks.add(new_tid)

    tracks.sort(key=lambda tr: float(np.mean([o.torso_xy[0] for o in tr])))
    return tracks


def _detect_haar_shot(
    shot_frames_u8: np.ndarray,
    view_hint: str,
) -> tuple[list[list[_PersonObs]], int]:
    """Tier 2: OpenCV Haar frontal + profile cascades on sampled frames of a shot.

    ALWAYS runs all available cascades (frontal, profile, flipped profile) for reliable
    multi-person counting regardless of `view_angle`, filters obvious non-face false positives
    on color footage (e.g. gym racks, potted plants with near-zero skin fraction), merges
    overlapping frontal+profile hits on the same head, and returns `(obs_by_frame, sample_stride)`.
    """
    hc_dir = _find_haarcascade_dir()
    if hc_dir is None:
        return ([], 1)
    frontal = _load_cascade_cached(hc_dir / "haarcascade_frontalface_default.xml")
    profile_path = hc_dir / "haarcascade_profileface.xml"
    profile = _load_cascade_cached(profile_path) if profile_path.exists() else None
    alt2_path = hc_dir / "haarcascade_frontalface_alt2.xml"
    alt2 = _load_cascade_cached(alt2_path) if alt2_path.exists() else None
    eye_path = hc_dir / "haarcascade_eye.xml"
    eye = _load_cascade_cached(eye_path) if eye_path.exists() else None

    def _confirm_small_frontal_face(gray_img: np.ndarray, fx0: float, fy0: float, fw0: float, fh0: float) -> bool:
        """Fail-closed secondary verification for a tiny frontal hit inside a larger face's ear/hair zone.

        Returns True (keep as real person) if secondary cascades are unavailable OR if either
        native-scale frontalface_alt2 OR upscaled eye cascade confirms facial structure.
        """
        if alt2 is None or eye is None:
            return True
        pad = max(8, int(round(0.25 * max(fw0, fh0))))
        px0 = max(0, int(fx0) - pad)
        py0 = max(0, int(fy0) - pad)
        px1 = min(w, int(fx0 + fw0) + pad)
        py1 = min(h, int(fy0 + fh0) + pad)
        crop = gray_img[py0:py1, px0:px1]
        if crop.size == 0:
            return True
        a2_hits = alt2.detectMultiScale(crop, 1.10, 3)
        if len(a2_hits) > 0:
            return True
        eye_crop = crop
        if min(fw0, fh0) < 90.0:
            sc = 96.0 / max(min(fw0, fh0), 1.0)
            eye_crop = cv2.resize(
                crop,
                (max(16, int(round(crop.shape[1] * sc))), max(16, int(round(crop.shape[0] * sc)))),
                interpolation=cv2.INTER_LINEAR,
            )
        eye_hits = eye.detectMultiScale(eye_crop, 1.08, 3)
        return len(eye_hits) > 0

    n, h, w = shot_frames_u8.shape[:3]
    sample_ids = np.unique(np.linspace(0, n - 1, min(n, 8), dtype=int))
    sample_stride = int(np.max(np.diff(sample_ids))) if len(sample_ids) >= 2 else 1
    min_sz = (max(20, int(min(h, w) * 0.04)), max(20, int(min(h, w) * 0.04)))

    obs_by_frame: list[list[_PersonObs]] = [[] for _ in range(n)]
    any_found = False

    # Check if clip is genuinely color (skip skin-tone sanity check on monochrome/synthetic gray frames)
    f0 = shot_frames_u8[0]
    is_color_clip = bool(int(np.max(np.abs(f0[..., 0].astype(np.int16) - f0[..., 2].astype(np.int16)))) >= 18)

    for idx in sample_ids:
        frame = shot_frames_u8[int(idx)]
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        raw_boxes: list[tuple[str, float, float, float, float]] = []

        # Run ALL cascades unconditionally for accurate multi-person detection!
        fd = frontal.detectMultiScale(gray, 1.12, 5, minSize=min_sz)
        for fx, fy, fw, fh in fd:
            raw_boxes.append(("front", float(fx), float(fy), float(fw), float(fh)))
        if profile is not None:
            pl = profile.detectMultiScale(gray, 1.12, 5, minSize=min_sz)
            for fx, fy, fw, fh in pl:
                raw_boxes.append(("side_left", float(fx), float(fy), float(fw), float(fh)))
            pr = profile.detectMultiScale(cv2.flip(gray, 1), 1.12, 5, minSize=min_sz)
            for fx, fy, fw, fh in pr:
                raw_boxes.append(("side_right", float(w - fx - fw), float(fy), float(fw), float(fh)))

        # Reject obvious non-face false positives (gym racks, dark furniture, windows) on color footage
        # Convert ONLY each candidate box to YCrCb instead of the full HD frame!
        filtered_boxes: list[tuple[str, float, float, float, float]] = []
        for cand in raw_boxes:
            v_lbl, fx, fy, fw, fh = cand
            if is_color_clip:
                x0_c, y0_c = max(0, int(fx)), max(0, int(fy))
                x1_c, y1_c = min(w, int(fx + fw)), min(h, int(fy + fh))
                if x1_c > x0_c and y1_c > y0_c:
                    crop_yc = cv2.cvtColor(frame[y0_c:y1_c, x0_c:x1_c], cv2.COLOR_RGB2YCrCb)
                    sm = cv2.inRange(
                        crop_yc,
                        np.array([40, 133, 77], dtype=np.uint8),
                        np.array([245, 180, 130], dtype=np.uint8),
                    )
                    if float((sm > 0).mean()) < 0.20:
                        continue
            filtered_boxes.append(cand)

        # Deduplicate overlapping frontal/profile boxes on the SAME head (prefer frontal, then larger area).
        # Also suppress small contained boxes (IoMin >= 0.50) and secondary-cascade-rejected ear/hair ghosts
        # sitting directly beside a much larger primary face (real background adults pass alt2/eye verification).
        kept: list[tuple[str, float, float, float, float]] = []
        filtered_boxes.sort(key=lambda r: (1 if r[0] == "front" else 0, r[3] * r[4], -r[1], -r[2]), reverse=True)
        for cand in filtered_boxes:
            c_lbl, cx0, cy0, cw0, ch0 = cand
            cb = (cx0, cy0, cx0 + cw0, cy0 + ch0)
            ccx, ccy = cx0 + 0.5 * cw0, cy0 + 0.5 * ch0
            c_area = max(cw0 * ch0, 1e-6)
            is_dup = False
            for k in kept:
                _, kx0, ky0, kw0, kh0 = k
                kb = (kx0, ky0, kx0 + kw0, ky0 + kh0)
                kcx, kcy = kx0 + 0.5 * kw0, ky0 + 0.5 * kh0
                ix0, iy0 = max(cx0, kx0), max(cy0, ky0)
                ix1, iy1 = min(cx0 + cw0, kx0 + kw0), min(cy0 + ch0, ky0 + kh0)
                inter_a = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                io_min = inter_a / max(min(c_area, max(kw0 * kh0, 1e-6)), 1e-6)
                in_ear_hair_zone = (
                    c_lbl == "front"
                    and cw0 <= 0.45 * kw0
                    and ch0 <= 0.45 * kh0
                    and abs(ccx - kcx) <= 0.95 * kw0
                    and abs(ccy - kcy) <= 0.65 * kh0
                )
                is_verified_ear_ghost = in_ear_hair_zone and (not _confirm_small_frontal_face(gray, cx0, cy0, cw0, ch0))
                if (
                    _box_iou(cb, kb) >= 0.20
                    or io_min >= 0.50
                    or is_verified_ear_ghost
                    or (abs(ccx - kcx) <= 0.65 * max(cw0, kw0) and abs(ccy - kcy) <= 0.75 * max(ch0, kh0))
                ):
                    is_dup = True
                    break
            if not is_dup:
                kept.append(cand)

        for v_lbl, fx, fy, fw, fh in kept:
            any_found = True
            face_cx = fx + 0.5 * fw
            face_bot = fy + fh
            # View-independent native geometry for ALL tracking, relinking, subsumption, and cross-checks!
            if v_lbl == "side_right":
                yaw = math.pi * 0.5
                ppm = float(np.clip(fh / 155.0, 0.25, 3.0))
                thorax_x = face_cx - 0.65 * fw
                thorax_y = face_bot + 1.85 * fh
            elif v_lbl == "side_left":
                yaw = -math.pi * 0.5
                ppm = float(np.clip(fh / 155.0, 0.25, 3.0))
                thorax_x = face_cx + 0.65 * fw
                thorax_y = face_bot + 1.85 * fh
            else:
                yaw = 0.0
                ppm = float(np.clip(fh / 185.0, 0.25, 3.0))
                thorax_x = face_cx
                thorax_y = face_bot + 1.42 * fh
            bbox = (fx - 0.8 * fw, fy - 0.2 * fh, fx + 1.8 * fw, face_bot + 2.2 * fh)
            obs_by_frame[int(idx)].append(
                _PersonObs(
                    frame_idx=int(idx),
                    bbox=bbox,
                    torso_xy=(thorax_x, thorax_y),
                    anchor_type="thorax_midline",
                    px_per_mm=ppm,
                    yaw_rad=yaw,
                    confidence=0.80,
                    method="opencv_haar",
                    face_box=(fx, fy, fw, fh),
                    native_view=v_lbl,
                    native_px_per_mm=ppm,
                )
            )
    return (obs_by_frame if any_found else [], sample_stride)


def _detect_anime_face_shot(
    shot_frames_u8: np.ndarray,
    view_hint: str,
) -> tuple[list[list[_PersonObs]], int]:
    """Tier 2.2: Bundled MIT lbpcascade_animeface.xml detector for anime/stylized characters."""
    xml_path = _find_anime_cascade_path()
    if xml_path is None:
        return ([], 1)
    cascade = _load_cascade_cached(xml_path)
    if cascade is None or (hasattr(cascade, "empty") and cascade.empty()):
        return ([], 1)

    n, h, w = shot_frames_u8.shape[:3]
    sample_ids = np.unique(np.linspace(0, n - 1, min(n, 8), dtype=int))
    sample_stride = int(np.max(np.diff(sample_ids))) if len(sample_ids) >= 2 else 1
    min_sz = (max(24, int(min(h, w) * 0.05)), max(24, int(min(h, w) * 0.05)))

    f0 = shot_frames_u8[0]
    is_color_clip = bool(int(np.max(np.abs(f0[..., 0].astype(np.int16) - f0[..., 2].astype(np.int16)))) >= 18)

    obs_by_frame: list[list[_PersonObs]] = [[] for _ in range(n)]
    any_found = False

    for idx in sample_ids:
        frame = shot_frames_u8[int(idx)]
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        gray_eq = cv2.equalizeHist(gray)
        hits = cascade.detectMultiScale(gray_eq, scaleFactor=1.1, minNeighbors=5, minSize=min_sz)
        if len(hits) == 0:
            continue

        raw_boxes: list[tuple[float, float, float, float]] = []
        for fx_i, fy_i, fw_i, fh_i in hits:
            fx, fy, fw, fh = float(fx_i), float(fy_i), float(fw_i), float(fh_i)
            x0_c, y0_c = max(0, int(fx_i)), max(0, int(fy_i))
            x1_c, y1_c = min(w, int(fx_i + fw_i)), min(h, int(fy_i + fh_i))
            gray_crop = gray[y0_c:y1_c, x0_c:x1_c]
            if gray_crop.size < 400 or float(np.std(gray_crop)) < 16.0:
                continue
            gx = cv2.Sobel(gray_crop.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray_crop.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
            gmag = np.hypot(gx, gy)
            if float(np.percentile(gmag, 90)) < 28.0 or float((gmag >= 25.0).mean()) < 0.06:
                continue
            if is_color_clip:
                rgb_crop = frame[y0_c:y1_c, x0_c:x1_c]
                hsv_crop = cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2HSV)
                green_m = (hsv_crop[..., 0] >= 35) & (hsv_crop[..., 0] <= 88) & (hsv_crop[..., 1] >= 70) & (hsv_crop[..., 2] >= 35)
                blue_m = (hsv_crop[..., 0] >= 92) & (hsv_crop[..., 0] <= 130) & (hsv_crop[..., 1] >= 70) & (hsv_crop[..., 2] >= 60)
                ch, cw = hsv_crop.shape[:2]
                cy0, cy1 = int(0.30 * ch), max(int(0.30 * ch) + 1, int(0.85 * ch))
                cx0, cx1 = int(0.18 * cw), max(int(0.18 * cw) + 1, int(0.82 * cw))
                if float(green_m.mean()) > 0.72 and float(green_m[cy0:cy1, cx0:cx1].mean()) > 0.70:
                    continue
                if float(blue_m.mean()) > 0.80 and float(blue_m[cy0:cy1, cx0:cx1].mean()) > 0.80:
                    continue
            raw_boxes.append((fx, fy, fw, fh))

        if not raw_boxes:
            continue

        kept: list[tuple[float, float, float, float]] = []
        raw_boxes.sort(key=lambda r: (r[2] * r[3], -r[0], -r[1]), reverse=True)
        for cx0, cy0, cw0, ch0 in raw_boxes:
            cb = (cx0, cy0, cx0 + cw0, cy0 + ch0)
            ccx, ccy = cx0 + 0.5 * cw0, cy0 + 0.5 * ch0
            c_area = max(cw0 * ch0, 1e-6)
            is_dup = False
            for kx0, ky0, kw0, kh0 in kept:
                kb = (kx0, ky0, kx0 + kw0, ky0 + kh0)
                kcx, kcy = kx0 + 0.5 * kw0, ky0 + 0.5 * kh0
                ix0, iy0 = max(cx0, kx0), max(cy0, ky0)
                ix1, iy1 = min(cx0 + cw0, kx0 + kw0), min(cy0 + ch0, ky0 + kh0)
                inter_a = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                io_min = inter_a / max(min(c_area, max(kw0 * kh0, 1e-6)), 1e-6)
                if (
                    _box_iou(cb, kb) >= 0.25
                    or io_min >= 0.50
                    or (abs(ccx - kcx) <= 0.60 * max(cw0, kw0) and abs(ccy - kcy) <= 0.65 * max(ch0, kh0))
                ):
                    is_dup = True
                    break
            if not is_dup:
                kept.append((cx0, cy0, cw0, ch0))

        for fx, fy, fw, fh in kept:
            any_found = True
            face_cx = fx + 0.5 * fw
            ppm = float(np.clip(fh / 270.0, 0.25, 3.0))
            thorax_x = face_cx
            thorax_y = fy + 1.44 * fh
            bbox = (fx - 0.55 * fw, fy - 0.10 * fh, fx + 1.55 * fw, fy + 2.30 * fh)
            obs_by_frame[int(idx)].append(
                _PersonObs(
                    frame_idx=int(idx),
                    bbox=bbox,
                    torso_xy=(thorax_x, thorax_y),
                    anchor_type="thorax_midline",
                    px_per_mm=ppm,
                    yaw_rad=0.0,
                    confidence=0.80,
                    method="opencv_anime_lbp",
                    face_box=(fx, fy, fw, fh),
                    native_view="front",
                    native_px_per_mm=ppm,
                )
            )
    return (obs_by_frame if any_found else [], sample_stride)


def _detect_hog_people_shot(
    shot_frames_u8: np.ndarray,
    view_hint: str,
) -> tuple[list[list[_PersonObs]], int]:
    """Tier 2.5: Built-in OpenCV HOG standing full-body detector sampled across a shot.

    Uses zero external XMLs, links tracks across sampled frames so multi-person full-body shots
    and 180-degree turns stay drift-free, and requires temporal persistence on long shots so
    close-up / half-body shots cleanly fall through to Tier 3 skin/face tracking.
    """
    if not hasattr(cv2, "HOGDescriptor") or not hasattr(cv2, "HOGDescriptor_getDefaultPeopleDetector"):
        return ([], 1)
    n, h, w = shot_frames_u8.shape[:3]
    if h < 180 or w < 180:
        return ([], 1)

    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    # HOG only accepts standing bodies with bh >= 0.45 * h. On tall >= 720p portraits (h > 640),
    # downscaling to h_hog = 640 keeps min bh = 288 px >> 128 px HOG window while cutting CPU 4x
    # and eliminating ~180 MiB of OpenCV pyramid thread-arena RAM! 544p clips (h <= 640) run at 1.0x.
    hog_scale = min(1.0, 640.0 / float(h))
    hw_s = max(64, int(round(w * hog_scale)))
    hh_s = max(128, int(round(h * hog_scale)))
    inv_sx = float(w) / float(hw_s)
    inv_sy = float(h) / float(hh_s)

    sample_ids = np.unique(np.linspace(0, n - 1, min(n, 9), dtype=int))
    sample_stride = int(np.max(np.diff(sample_ids))) if len(sample_ids) >= 2 else 1
    obs_by_frame: list[list[_PersonObs]] = [[] for _ in range(n)]
    frames_with_hits = 0

    for idx in sample_ids:
        frame = shot_frames_u8[int(idx)]
        hog_in = cv2.resize(frame, (hw_s, hh_s), interpolation=cv2.INTER_AREA) if hog_scale < 0.999 else frame
        rects, weights = hog.detectMultiScale(hog_in, winStride=(8, 8), padding=(8, 8), scale=1.05)
        if len(rects) == 0:
            continue

        raw: list[tuple[float, int, int, int, int]] = []
        for r, wt in zip(rects, weights):
            score = float(wt)
            bx = int(round(float(r[0]) * inv_sx))
            by = int(round(float(r[1]) * inv_sy))
            bw = int(round(float(r[2]) * inv_sx))
            bh = int(round(float(r[3]) * inv_sy))
            if score < 0.85 or bh < int(0.45 * h):
                continue
            aspect = bw / max(bh, 1)
            if not (0.25 <= aspect <= 0.72):
                continue
            raw.append((score, bx, by, bw, bh))
        if not raw:
            continue

        # NMS by confidence score
        raw.sort(key=lambda t: t[0], reverse=True)
        kept: list[tuple[float, int, int, int, int]] = []
        for cand in raw:
            cb = (float(cand[1]), float(cand[2]), float(cand[1] + cand[3]), float(cand[2] + cand[4]))
            if all(_box_iou(cb, (float(k[1]), float(k[2]), float(k[1] + k[3]), float(k[2] + k[4]))) < 0.35 for k in kept):
                kept.append(cand)

        frame_cands: list[_PersonObs] = []
        for score, bx, by, bw, bh in kept:
            # Confirm upper body has real texture / head-region structure (rejects flat background false positives)
            uy0, uy1 = max(0, by), min(h, by + int(0.40 * bh))
            ux0, ux1 = max(0, bx), min(w, bx + bw)
            upper_gray = cv2.cvtColor(frame[uy0:uy1, ux0:ux1], cv2.COLOR_RGB2GRAY)
            if upper_gray.size < 400 or float(np.std(upper_gray)) < 14.0:
                continue

            # HOG pedestrian boxes include ~10% top/bottom padding around a standing adult (~1650 mm)
            ppm = float(np.clip((0.85 * bh) / 1650.0, 0.16, 2.2))
            thorax_x = float(bx + 0.50 * bw)
            thorax_y = float(by + 0.285 * bh)
            bbox = (float(bx), float(by), float(bx + bw), float(by + bh))
            frame_cands.append(
                _PersonObs(
                    frame_idx=int(idx),
                    bbox=bbox,
                    torso_xy=(thorax_x, thorax_y),
                    anchor_type="thorax_midline",
                    px_per_mm=ppm,
                    yaw_rad=0.0,
                    confidence=min(0.88, 0.65 + 0.15 * score),
                    method="opencv_hog",
                    native_view="front",
                    native_px_per_mm=ppm,
                )
            )
        if frame_cands:
            frames_with_hits += 1
            frame_cands.sort(key=lambda c: c.torso_xy[0])
            obs_by_frame[int(idx)] = frame_cands

    min_hit_frames = max(1, int(math.ceil(0.45 * len(sample_ids)))) if len(sample_ids) >= 4 else 1
    if frames_with_hits < min_hit_frames:
        return ([], sample_stride)
    return (obs_by_frame, sample_stride)


def _detect_outside_hog_skin_people(
    shot_frames_u8: np.ndarray,
    hog_tracks: list[list[_PersonObs]],
    view_hint: str,
) -> list[_PersonObs]:
    """Cross-check regions outside HOG standing boxes for seated/crouching/lower-framed extra people."""
    n, h, w = shot_frames_u8.shape[:3]
    frame = shot_frames_u8[0]
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_RGB2YCrCb)
    border_pixels = np.concatenate(
        [
            frame[: max(8, h // 12), : max(8, w // 6)].reshape(-1, 3),
            frame[: max(8, h // 12), w - max(8, w // 6) :].reshape(-1, 3),
            frame[:, : max(8, w // 12)].reshape(-1, 3),
            frame[:, w - max(8, w // 12) :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_med = np.median(border_pixels.astype(np.float32), axis=0)
    fg_color = (np.linalg.norm(frame.astype(np.float32) - bg_med[None, None, :], axis=2) > 26.0).astype(np.uint8) * 255
    b_yc = cv2.cvtColor(border_pixels.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2YCrCb).reshape(-1, 3)
    cr_lo = int(np.clip(max(138.0, float(np.percentile(b_yc[:, 1], 85)) + 2.0), 138.0, 148.0))
    skin = cv2.inRange(ycrcb, np.array([50, cr_lo, 80], dtype=np.uint8), np.array([245, 178, 128], dtype=np.uint8))

    if n >= 3:
        sids = np.unique(np.linspace(0, n - 1, min(n, 16), dtype=int))
        t_std = np.mean(np.std(shot_frames_u8[sids].astype(np.float32), axis=0), axis=2)
        mot_thr = max(10.0, min(22.0, float(np.percentile(t_std, 35)) * 3.0))
        fg_mot = cv2.morphologyEx(
            (t_std > mot_thr).astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )
        mf = float((fg_mot > 0).mean())
        fg_mask = fg_mot if (0.008 < mf < 0.65) else fg_color
    else:
        fg_mask = fg_color

    skin_fg = cv2.bitwise_and(skin, fg_mask)
    # Mask out all existing HOG person boxes (with slight horizontal padding)
    for tr_h in hog_tracks:
        for o in tr_h:
            bw_h = o.bbox[2] - o.bbox[0]
            x0_m = max(0, int(round(o.bbox[0] - 0.15 * bw_h)))
            x1_m = min(w, int(round(o.bbox[2] + 0.15 * bw_h)))
            y0_m = max(0, int(round(o.bbox[1] - 0.05 * h)))
            y1_m = min(h, int(round(o.bbox[3] + 0.05 * h)))
            skin_fg[y0_m:y1_m, x0_m:x1_m] = 0

    zone = np.zeros_like(skin_fg)
    zone[int(0.02 * h) : int(0.88 * h), int(0.04 * w) : int(0.96 * w)] = skin_fg[
        int(0.02 * h) : int(0.88 * h), int(0.04 * w) : int(0.96 * w)
    ]
    zone = cv2.morphologyEx(zone, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    zone = cv2.morphologyEx(zone, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    num_l, _, stats, centroids = cv2.connectedComponentsWithStats(zone, connectivity=8)
    extras: list[_PersonObs] = []
    for lbl in range(1, num_l):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        frac = area / float(h * w)
        if not (area >= 1200 and bw >= 24 and bh >= 24 and 0.0022 <= frac <= 0.25):
            continue
        crop_g = cv2.cvtColor(frame[max(0, by) : min(h, by + bh), max(0, bx) : min(w, bx + bw)], cv2.COLOR_RGB2GRAY)
        if crop_g.size < 250 or float(np.std(crop_g)) < 11.0:
            continue
        cx_e = float(centroids[lbl][0])
        cy_e = float(by + 0.55 * bh)
        ppm_e = float(np.clip(min(bh, 180) / 245.0, 0.20, 1.5))
        extras.append(
            _PersonObs(
                frame_idx=0,
                bbox=(float(bx), float(by), float(bx + bw), float(min(h, by + 1.8 * bh))),
                torso_xy=(cx_e, cy_e),
                anchor_type="thorax_midline",
                px_per_mm=ppm_e,
                yaw_rad=0.0,
                confidence=0.60,
                method="skin_heuristic_fallback",
                native_view="front",
                native_px_per_mm=ppm_e,
            )
        )
    return extras


def _detect_skin_heuristic_shot(
    shot_frames_u8: np.ndarray,
    view_hint: str,
) -> list[_PersonObs]:
    """Tier 3: Foreground-separated skin+torso heuristic on frame 0 of a shot (detects multiple heads!)."""
    n, h, w = shot_frames_u8.shape[:3]
    frame = shot_frames_u8[0]
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_RGB2YCrCb)

    border_pixels = np.concatenate(
        [
            frame[: max(8, h // 12), : max(8, w // 6)].reshape(-1, 3),
            frame[: max(8, h // 12), w - max(8, w // 6) :].reshape(-1, 3),
            frame[:, : max(8, w // 12)].reshape(-1, 3),
            frame[:, w - max(8, w // 12) :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_med = np.median(border_pixels.astype(np.float32), axis=0)
    bg_dist = np.linalg.norm(frame.astype(np.float32) - bg_med[None, None, :], axis=2)
    fg_color = (bg_dist > 26.0).astype(np.uint8) * 255

    border_ycrcb = cv2.cvtColor(border_pixels.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2YCrCb).reshape(-1, 3)
    bg_cr_p85 = float(np.percentile(border_ycrcb[:, 1], 85))
    cr_lo = int(np.clip(max(138.0, bg_cr_p85 + 2.0), 138.0, 148.0))
    skin = cv2.inRange(ycrcb, np.array([50, cr_lo, 80], dtype=np.uint8), np.array([245, 178, 128], dtype=np.uint8))

    if n >= 3:
        sample_ids = np.unique(np.linspace(0, n - 1, min(n, 16), dtype=int))
        sub = shot_frames_u8[sample_ids].astype(np.float32)
        t_std = np.mean(np.std(sub, axis=0), axis=2)
        # Use 35th percentile (background floor) so multi-person scenes (>30% moving area) don't suppress subjects!
        mot_thr = max(10.0, min(22.0, float(np.percentile(t_std, 35)) * 3.0))
        fg_motion = (t_std > mot_thr).astype(np.uint8) * 255
        fg_motion = cv2.morphologyEx(fg_motion, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        mot_frac = float((fg_motion > 0).mean())
        # Fall back to fg_color if static (<0.8% moving) OR heavy camera drift (>65% moving)
        fg_mask = fg_motion if (0.008 < mot_frac < 0.65) else fg_color
    else:
        fg_mask = fg_color

    skin_fg = cv2.bitwise_and(skin, fg_mask)
    head_zone = np.zeros_like(skin_fg)
    head_zone[int(0.02 * h) : int(0.58 * h), int(0.06 * w) : int(0.94 * w)] = skin_fg[
        int(0.02 * h) : int(0.58 * h), int(0.06 * w) : int(0.94 * w)
    ]
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    head_zone = cv2.morphologyEx(head_zone, cv2.MORPH_OPEN, k_open)
    head_zone = cv2.morphologyEx(head_zone, cv2.MORPH_CLOSE, k_close)

    num_l, cc_labels, stats, centroids = cv2.connectedComponentsWithStats(head_zone, connectivity=8)
    eval_comps: list[tuple[np.ndarray, int, int, int, int, int, float]] = []
    for lbl in range(1, num_l):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        hx = int(stats[lbl, cv2.CC_STAT_LEFT])
        hy = int(stats[lbl, cv2.CC_STAT_TOP])
        hw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        hh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        aspect = hh / max(hw, 1)
        frac = area / float(h * w)
        if not (area >= 1000 and hw >= 22 and hh >= 24):
            continue
        if frac > 0.14 or (hw > 0.55 * w and frac > 0.08):
            # Split warm brown hair/ponytail merged into a brighter anime/stylized face core ONLY when
            # the blob shows clear luminance bimodality AND the bright core has real internal facial structure.
            comp_mask = cc_labels[hy : hy + hh, hx : hx + hw] == lbl
            blob_y = ycrcb[hy : hy + hh, hx : hx + hw, 0][comp_mask]
            is_bimodal = bool(blob_y.size > 0 and float(np.percentile(blob_y, 90) - np.percentile(blob_y, 20)) >= 35.0)
            split_added = False
            if is_bimodal:
                y_thr = max(120, int(np.percentile(blob_y, 55)))
                sub_mask = ((ycrcb[hy : hy + hh, hx : hx + hw, 0] >= y_thr) & comp_mask).astype(np.uint8) * 255
                sub_mask = cv2.morphologyEx(sub_mask, cv2.MORPH_OPEN, k_open)
                sub_mask = cv2.morphologyEx(sub_mask, cv2.MORPH_CLOSE, k_close)
                s_num, s_cc, s_stats, s_centroids = cv2.connectedComponentsWithStats(sub_mask, connectivity=8)
                for slbl in range(1, s_num):
                    s_area = int(s_stats[slbl, cv2.CC_STAT_AREA])
                    sx = int(s_stats[slbl, cv2.CC_STAT_LEFT])
                    sy = int(s_stats[slbl, cv2.CC_STAT_TOP])
                    sw = int(s_stats[slbl, cv2.CC_STAT_WIDTH])
                    sh = int(s_stats[slbl, cv2.CC_STAT_HEIGHT])
                    s_aspect = sh / max(sw, 1)
                    s_frac = s_area / float(h * w)
                    if not (s_area >= 1000 and sw >= 22 and sh >= 24 and 0.0021 <= s_frac <= 0.14 and 0.50 <= s_aspect <= 4.5):
                        continue
                    # Require internal facial contrast & Sobel gradient structure (rejects uniform sofas/cushions/clouds)
                    core_mask = s_cc[sy : sy + sh, sx : sx + sw] == slbl
                    core_gray = cv2.cvtColor(frame[hy + sy : hy + sy + sh, hx + sx : hx + sx + sw], cv2.COLOR_RGB2GRAY)
                    core_vals = core_gray[core_mask]
                    if core_vals.size < 400 or float(np.std(core_vals)) < 14.0:
                        continue
                    cg_f = core_gray.astype(np.float32)
                    gx_c = cv2.Sobel(cg_f, cv2.CV_32F, 1, 0, ksize=3)
                    gy_c = cv2.Sobel(cg_f, cv2.CV_32F, 0, 1, ksize=3)
                    gmag_c = np.hypot(gx_c, gy_c)[core_mask]
                    if float(np.percentile(gmag_c, 90)) < 24.0 or float((gmag_c >= 20.0).mean()) < 0.05:
                        continue
                    eval_comps.append(
                        (
                            core_mask,
                            s_area,
                            hx + sx,
                            hy + sy,
                            sw,
                            sh,
                            float(hx + s_centroids[slbl][0]),
                        )
                    )
                    split_added = True
            # Preserve v0.2.4 detection for non-bimodal / dark-skin blobs with 0.08 < frac <= 0.14
            if (not split_added) and frac <= 0.14 and 0.50 <= aspect <= 4.5:
                eval_comps.append(
                    (
                        comp_mask,
                        area,
                        hx,
                        hy,
                        hw,
                        hh,
                        float(centroids[lbl][0]),
                    )
                )
        elif 0.0021 <= frac <= 0.14 and 0.50 <= aspect <= 4.5:
            eval_comps.append(
                (
                    cc_labels[hy : hy + hh, hx : hx + hw] == lbl,
                    area,
                    hx,
                    hy,
                    hw,
                    hh,
                    float(centroids[lbl][0]),
                )
            )

    raw_cands: list[tuple[int, int, int, int, int, _PersonObs]] = []
    for comp_box, area, hx, hy, hw, hh, cx_raw in eval_comps:
        aspect = hh / max(hw, 1)
        # Only slice the upper head crown when an elongated skin blob (aspect > 2.2) merges bare
        # chest/midriff below the face; normal faces/heads (aspect <= 2.2) keep their full height!
        if aspect > 2.2:
            top_n = max(4, min(hh, int(round(0.28 * hh))))
            top_widths = [int(np.count_nonzero(comp_mask_r)) for comp_mask_r in comp_box[:top_n] if np.any(comp_mask_r)]
            head_w = float(np.median(top_widths)) if top_widths else float(hw)
            hh_eff = min(hh, max(24, int(round(1.65 * max(head_w, 20.0)))))
            head_slice = comp_box[:hh_eff, :]
            _, xs_head = np.nonzero(head_slice)
            if len(xs_head) < 80:
                continue
            hcx = float(hx + float(np.mean(xs_head)))
            hx_eff = int(hx + int(np.min(xs_head)))
            hw_eff = max(20, int(np.max(xs_head) - np.min(xs_head) + 1))
        else:
            hh_eff = hh
            hw_eff = hw
            hx_eff = hx
            hcx = cx_raw

        torso_y0 = min(h - 10, hy + hh_eff)
        torso_y1 = min(h, hy + int(2.6 * hh_eff))
        torso_x0 = max(0, int(hcx - 1.6 * hw_eff))
        torso_x1 = min(w, int(hcx + 1.6 * hw_eff))
        torso_crop = cv2.cvtColor(frame[torso_y0:torso_y1, torso_x0:torso_x1], cv2.COLOR_RGB2GRAY)
        if torso_crop.size < 250 or float(np.std(torso_crop)) < 11.0:
            continue

        # Always infer native orientation strictly from foreground hair asymmetry (independent of view_hint!)
        by0 = max(0, hy - int(0.15 * hh_eff))
        by1 = min(h, hy + int(0.85 * hh_eff))
        lx0 = max(0, int(round(hx_eff - 1.05 * hw_eff)))
        lx1 = max(lx0 + 1, min(w, hx_eff + int(0.10 * hw_eff)))
        rx0 = max(0, min(w - 1, hx_eff + int(0.90 * hw_eff)))
        rx1 = max(rx0 + 1, min(w, int(round(hx_eff + 2.05 * hw_eff))))
        g_l = cv2.cvtColor(frame[by0:by1, lx0:lx1], cv2.COLOR_RGB2GRAY)
        g_r = cv2.cvtColor(frame[by0:by1, rx0:rx1], cv2.COLOR_RGB2GRAY)
        fg_l = fg_mask[by0:by1, lx0:lx1] > 0
        fg_r = fg_mask[by0:by1, rx0:rx1] > 0
        if g_l.size >= 40 and g_r.size >= 40:
            left_dark = float(((g_l < 85) & fg_l).mean())
            right_dark = float(((g_r < 85) & fg_r).mean())
            if left_dark - right_dark > 0.22 and left_dark > 0.28 and right_dark < 0.12:
                va = "side_right"
            elif right_dark - left_dark > 0.22 and right_dark > 0.28 and left_dark < 0.12:
                va = "side_left"
            else:
                va = "front"
        else:
            va = "front"

        yaw = math.pi * 0.5 if va == "side_right" else (-math.pi * 0.5 if va == "side_left" else 0.0)
        ppm = float(np.clip(hh_eff / 245.0, 0.22, 2.2))
        if va == "side_right":
            thorax_x = hcx - 0.28 * hh_eff
        elif va == "side_left":
            thorax_x = hcx + 0.28 * hh_eff
        else:
            thorax_x = hcx
        thorax_y = hy + 1.56 * hh_eff
        bbox = (float(hx_eff - hw_eff), float(hy), float(hx_eff + 2 * hw_eff), float(hy + 2.8 * hh_eff))
        obs = _PersonObs(
            frame_idx=0,
            bbox=bbox,
            torso_xy=(thorax_x, thorax_y),
            anchor_type="thorax_midline",
            px_per_mm=ppm,
            yaw_rad=yaw,
            confidence=0.65,
            method="skin_heuristic_fallback",
            face_box=(hcx - 0.5 * float(hw_eff), float(hy), float(hw_eff), float(hh_eff)),
            native_view=va,
            native_px_per_mm=ppm,
        )
        raw_cands.append((area, int(hcx), hy, hw_eff, hh_eff, obs))

    # Suppress bare forearms/midriffs/hair-tip fragments belonging to an already-kept upper head!
    # Sort by largest head area first (so true face wins over smaller forearm or wall blobs).
    raw_cands.sort(key=lambda r: r[0], reverse=True)
    kept_meta: list[tuple[int, int, int, int, int, _PersonObs]] = []
    for item in raw_cands:
        area_c, cx_c, hy_c, hw_c, hh_c, obs_c = item
        is_part_of_kept = False
        for area_k, cx_k, hy_k, hw_k, hh_k, obs_k in kept_meta:
            # 1) Nested inside kept person's upper-body bbox & smaller scale
            if (
                obs_k.bbox[0] <= cx_c <= obs_k.bbox[2]
                and obs_k.bbox[1] <= hy_c + 0.25 * hh_c <= obs_k.bbox[3]
                and obs_c.px_per_mm < 0.72 * obs_k.px_per_mm
            ):
                is_part_of_kept = True
                break
            # 2) Bare forearm / midriff below a kept person's head within their torso horizontal span
            if hy_c > hy_k + 0.55 * hh_k and abs(cx_c - cx_k) <= max(1.65 * hh_k, 1.8 * hw_k):
                is_part_of_kept = True
                break
            # 3) Smaller side hair/neck/background fragment directly flanking a dominant close-up head
            if area_c < 0.35 * area_k and abs(cx_c - cx_k) <= 1.25 * hh_k and abs(hy_c - hy_k) <= 0.85 * hh_k:
                is_part_of_kept = True
                break
        if not is_part_of_kept:
            kept_meta.append(item)

    kept_cands = [r[5] for r in kept_meta]
    kept_cands.sort(key=lambda c: c.torso_xy[0])
    return kept_cands


def _yaw_to_view_label(yaw_rad: float) -> str:
    deg = math.degrees(math.atan2(math.sin(yaw_rad), math.cos(yaw_rad)))
    adeg = abs(deg)
    if adeg >= 125.0:
        return "back"
    if adeg >= 62.0:
        return "side_right" if deg > 0 else "side_left"
    if adeg >= 25.0:
        return "three_quarter_right" if deg > 0 else "three_quarter_left"
    return "front"


def _compute_camera_motion_step(
    prev_gray_s: np.ndarray,
    curr_gray_s: np.ndarray,
    subj_boxes_s: list[tuple[int, int, int, int]],
    eval_pt_s: tuple[float, float],
    scale_inv: float,
) -> tuple[bool, float, float]:
    """Estimate background 4-DOF similarity motion via Shi-Tomasi + FB-checked LK + quadrant-balanced RANSAC.

    Excludes ALL detected subjects' bounding boxes so other people are never mistaken for static background.
    """
    hs, ws = prev_gray_s.shape[:2]
    bg_mask = np.full((hs, ws), 255, dtype=np.uint8)
    for bx0, by0, bx1, by1 in subj_boxes_s:
        bx0_c, by0_c = max(0, min(ws, bx0)), max(0, min(hs, by0))
        bx1_c, by1_c = max(bx0_c, min(ws, bx1)), max(by0_c, min(hs, by1))
        bg_mask[by0_c:by1_c, bx0_c:bx1_c] = 0

    pts0 = cv2.goodFeaturesToTrack(
        prev_gray_s,
        maxCorners=200,
        qualityLevel=0.01,
        minDistance=max(8, int(round(min(hs, ws) * 0.03))),
        mask=bg_mask,
    )
    if pts0 is None or len(pts0) < 16:
        return (False, 0.0, 0.0)

    lk_params = dict(winSize=(15, 15), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.02))
    pts1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(prev_gray_s, curr_gray_s, pts0, None, **lk_params)
    if pts1 is None or st_fwd is None:
        return (False, 0.0, 0.0)
    pts0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(curr_gray_s, prev_gray_s, pts1, None, **lk_params)
    if pts0_back is None or st_bwd is None:
        return (False, 0.0, 0.0)

    fb_err_px = np.linalg.norm((pts0 - pts0_back).reshape(-1, 2), axis=1) * scale_inv
    good = (st_fwd.ravel() == 1) & (st_bwd.ravel() == 1) & (fb_err_px < 1.5)
    p0 = pts0.reshape(-1, 2)[good]
    p1 = pts1.reshape(-1, 2)[good]
    if len(p0) < 16:
        return (False, 0.0, 0.0)

    M, inliers = cv2.estimateAffinePartial2D(
        p0,
        p1,
        method=cv2.RANSAC,
        ransacReprojThreshold=max(1.0, 2.0 / max(scale_inv, 1.0)),
        maxIters=500,
        confidence=0.99,
    )
    if M is None or inliers is None:
        return (False, 0.0, 0.0)

    inl_mask = inliers.ravel().astype(bool)
    n_inl = int(inl_mask.sum())
    if n_inl < 16:
        return (False, 0.0, 0.0)

    p0_i = p0[inl_mask]
    p1_i = p1[inl_mask]

    qx = p0_i[:, 0] >= (0.5 * ws)
    qy = p0_i[:, 1] >= (0.5 * hs)
    quads = set(zip(qx.tolist(), qy.tolist()))
    if len(quads) < 3:
        return (False, 0.0, 0.0)

    pred = (p0_i @ M[:, :2].T) + M[:, 2]
    res_px = np.linalg.norm(pred - p1_i, axis=1) * scale_inv
    if float(np.median(res_px)) >= 1.2:
        return (False, 0.0, 0.0)

    ex, ey = eval_pt_s
    nx = float(M[0, 0] * ex + M[0, 1] * ey + M[0, 2])
    ny = float(M[1, 0] * ex + M[1, 1] * ey + M[1, 2])
    return (True, (nx - ex) * scale_inv, (ny - ey) * scale_inv)


def _draw_capsule(
    mask: np.ndarray, p0: tuple[float, float], p1: tuple[float, float], radius_px: float, color: float | int = 1.0
) -> None:
    r = max(3, int(round(radius_px)))
    cv2.line(
        mask,
        (int(round(p0[0])), int(round(p0[1]))),
        (int(round(p1[0])), int(round(p1[1]))),
        color,
        thickness=2 * r,
        lineType=cv2.LINE_AA,
    )


def _rasterize_pose_capsules(
    kp: dict[str, tuple[float, float, float]] | None,
    yaw_rad: float,
    sternum_x: float,
    px_per_mm: float,
    h: int,
    w: int,
    *,
    compact_u8: bool = False,
) -> np.ndarray | None:
    """Explicitly rasterize yaw depth-ordered forearm+hand capsules for one frame (None when no arms drawn)."""
    if not kp:
        return None
    yaw_deg = math.degrees(math.atan2(math.sin(yaw_rad), math.cos(yaw_rad)))
    cap_r = max(8.0, 38.0 * px_per_mm)

    arms_to_draw: list[tuple[tuple[float, float], tuple[float, float]]] = []

    def _collect_arm(elb_k: str, wri_k: str) -> None:
        e, wr = kp[elb_k], kp[wri_k]
        if e[2] >= 0.25 and wr[2] >= 0.25:
            hx = wr[0] + 0.25 * (wr[0] - e[0])
            hy = wr[1] + 0.25 * (wr[1] - e[1])
            arms_to_draw.append(((e[0], e[1]), (hx, hy)))

    if yaw_deg > 20.0:
        _collect_arm("r_elb", "r_wri")
        if kp["l_wri"][2] >= 0.25 and kp["l_wri"][0] > sternum_x:
            _collect_arm("l_elb", "l_wri")
    elif yaw_deg < -20.0:
        _collect_arm("l_elb", "l_wri")
        if kp["r_wri"][2] >= 0.25 and kp["r_wri"][0] < sternum_x:
            _collect_arm("r_elb", "r_wri")
    else:
        _collect_arm("r_elb", "r_wri")
        _collect_arm("l_elb", "l_wri")

    if not arms_to_draw:
        return None
    occ = np.zeros((h, w), dtype=np.uint8 if compact_u8 else np.float32)
    col: float | int = 255 if compact_u8 else 1.0
    for p0, p1 in arms_to_draw:
        _draw_capsule(occ, p0, p1, cap_r, color=col)
    return occ


def _merge_occ_patch(
    p_a: tuple[int, int, int, int, np.ndarray] | None,
    p_b: tuple[int, int, int, int, np.ndarray] | None,
) -> tuple[int, int, int, int, np.ndarray] | None:
    """Merge two sparse per-frame uint8 occlusion patches into their bounding-box maximum."""
    if p_a is None:
        return p_b
    if p_b is None:
        return p_a
    ax0, ay0, ax1, ay1, ma = p_a
    bx0, by0, bx1, by1, mb = p_b
    ux0, uy0 = min(ax0, bx0), min(ay0, by0)
    ux1, uy1 = max(ax1, bx1), max(ay1, by1)
    out = np.zeros((uy1 - uy0, ux1 - ux0), dtype=ma.dtype)
    out[ay0 - uy0 : ay1 - uy0, ax0 - ux0 : ax1 - ux0] = ma
    sub = out[by0 - uy0 : by1 - uy0, bx0 - ux0 : bx1 - ux0]
    np.maximum(sub, mb, out=sub)
    return (ux0, uy0, ux1, uy1, out)


def compute_chest_occ_coverage_fast(
    occ_frame: np.ndarray | None,
    anchor_x: float,
    anchor_y: float,
    anchor_type: str,
    yaw_rad: float,
    px_per_mm: float,
    *,
    occ_is_u8_255: bool = False,
    occ_patch: tuple[int, int, int, int, np.ndarray] | None = None,
    frame_shape: tuple[int, int] | None = None,
) -> float:
    """Fast ROI-local chest occlusion coverage fraction (supports both dense frames and sparse patches)."""
    if occ_frame is not None:
        h, w = occ_frame.shape[:2]
    elif frame_shape is not None:
        h, w = frame_shape
    else:
        return 0.0
    cx = anchor_x + (100.0 * math.sin(yaw_rad) * px_per_mm if anchor_type == "thorax_midline" else 0.0)
    cy = anchor_y
    if abs(math.degrees(math.atan2(math.sin(yaw_rad), math.cos(yaw_rad)))) < 62.0:
        rx = max(36.0, 175.0 * px_per_mm)
        ry = max(32.0, 105.0 * px_per_mm)
    else:
        rx = max(28.0, 95.0 * px_per_mm)
        ry = max(32.0, 105.0 * px_per_mm)
    x0 = max(0, int(math.floor(cx - rx * 1.1)))
    x1 = min(w, int(math.ceil(cx + rx * 1.1)))
    y0 = max(0, int(math.floor(cy - ry * 1.1)))
    y1 = min(h, int(math.ceil(cy + ry * 1.1)))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return 0.0

    if occ_patch is not None:
        px0, py0, px1, py1, p_arr = occ_patch
        ix0, iy0 = max(x0, px0), max(y0, py0)
        ix1, iy1 = min(x1, px1), min(y1, py1)
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        use_u8_scale = bool(occ_is_u8_255 and p_arr.dtype == np.uint8)
        sub_p = p_arr[iy0 - py0 : iy1 - py0, ix0 - px0 : ix1 - px0]
        if use_u8_scale:
            if int(sub_p.max()) < 3:
                return 0.0
        else:
            if float(sub_p.max()) < 0.01:
                return 0.0
        roi = np.zeros((y1 - y0, x1 - x0), dtype=p_arr.dtype)
        roi[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = sub_p
    elif occ_frame is not None:
        roi = occ_frame[y0:y1, x0:x1]
        use_u8_scale = bool(occ_is_u8_255 and roi.dtype == np.uint8)
        if use_u8_scale:
            if int(roi.max()) < 3:
                return 0.0
        else:
            if float(roi.max()) < 0.01:
                return 0.0
    else:
        return 0.0

    dx_n = (np.arange(x0, x1, dtype=np.float32) - np.float32(cx)) * np.float32(1.0 / max(rx, 1.0))
    dy_n = (np.arange(y0, y1, dtype=np.float32) - np.float32(cy)) * np.float32(1.0 / max(ry, 1.0))
    active = (dx_n[None, :] * dx_n[None, :] + dy_n[:, None] * dy_n[:, None]) < np.float32(0.96 * 0.96)
    if not active.any():
        return 0.0
    mean_v = float(np.mean(roi[active]))
    return mean_v * (1.0 / 255.0) if use_u8_scale else mean_v


def compute_occ_metrics_for_shot(
    occ_shot: np.ndarray,
    anchor_x: np.ndarray,
    anchor_y: np.ndarray,
    anchor_type: str,
    yaw_rad: np.ndarray,
    px_per_mm: float,
    subj_vx: np.ndarray | None = None,
    subj_vy: np.ndarray | None = None,
    *,
    has_occ_frame: np.ndarray | None = None,
    occ_bboxes: list[tuple[int, int, int, int] | None] | None = None,
    occ_is_u8_255: bool = False,
    occ_patches: list[tuple[int, int, int, int, np.ndarray] | None] | None = None,
    frame_shape: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-frame (occ_coverage, is_quasi_static_occ) for a shot occlusion mask."""
    n = len(anchor_x)
    occ_coverage = np.zeros(n, dtype=np.float32)
    is_quasi_static = np.zeros(n, dtype=bool)
    occ_centroids: list[tuple[float, float] | None] = [None] * n

    if subj_vx is None:
        subj_vx = np.concatenate([[0.0], np.diff(anchor_x)])
    if subj_vy is None:
        subj_vy = np.concatenate([[0.0], np.diff(anchor_y)])

    use_patches = occ_patches is not None and len(occ_patches) == n
    use_u8_scale = bool(occ_is_u8_255 and (use_patches or occ_shot.dtype == np.uint8))
    for t in range(n):
        if has_occ_frame is not None and not bool(has_occ_frame[t]):
            continue
        if use_patches:
            assert occ_patches is not None
            patch_t = occ_patches[t]
            if patch_t is None:
                continue
            occ_coverage[t] = compute_chest_occ_coverage_fast(
                None,
                float(anchor_x[t]),
                float(anchor_y[t]),
                anchor_type,
                float(yaw_rad[t]),
                px_per_mm,
                occ_is_u8_255=use_u8_scale,
                occ_patch=patch_t,
                frame_shape=frame_shape,
            )
            if occ_coverage[t] > 0.005:
                bx0, by0, _, _, sub = patch_t
                occ_pix = (sub > 89) if (use_u8_scale and sub.dtype == np.uint8) else (sub > 0.35)
                mom = cv2.moments(occ_pix.view(np.uint8), binaryImage=True)
                m00 = mom["m00"]
                if m00 >= 16.0:
                    occ_centroids[t] = (float(bx0) + float(mom["m10"] / m00), float(by0) + float(mom["m01"] / m00))
            continue

        occ_coverage[t] = compute_chest_occ_coverage_fast(
            occ_shot[t],
            float(anchor_x[t]),
            float(anchor_y[t]),
            anchor_type,
            float(yaw_rad[t]),
            px_per_mm,
            occ_is_u8_255=use_u8_scale,
        )
        if occ_coverage[t] > 0.005:
            bb = occ_bboxes[t] if (occ_bboxes is not None and t < len(occ_bboxes)) else None
            if bb is not None:
                bx0, by0, bx1, by1 = bb
                sub = occ_shot[t, by0:by1, bx0:bx1]
                occ_pix = (sub > 89) if use_u8_scale else (sub > 0.35)
                mom = cv2.moments(occ_pix.view(np.uint8), binaryImage=True)
                m00 = mom["m00"]
                if m00 >= 16.0:
                    occ_centroids[t] = (float(bx0) + float(mom["m10"] / m00), float(by0) + float(mom["m01"] / m00))
            else:
                occ_pix = (occ_shot[t] > 89) if use_u8_scale else (occ_shot[t] > 0.35)
                mom = cv2.moments(occ_pix.view(np.uint8), binaryImage=True)
                m00 = mom["m00"]
                if m00 >= 16.0:
                    occ_centroids[t] = (float(mom["m10"] / m00), float(mom["m01"] / m00))

    consec_slow = 0
    for t in range(n):
        if occ_coverage[t] > 0.02 and t > 0 and occ_centroids[t] is not None and occ_centroids[t - 1] is not None:
            vox = occ_centroids[t][0] - occ_centroids[t - 1][0]
            voy = occ_centroids[t][1] - occ_centroids[t - 1][1]
            rel_v = math.hypot(vox - float(subj_vx[t]), voy - float(subj_vy[t]))
            if rel_v < 1.5:
                consec_slow += 1
            else:
                consec_slow = 0
            if consec_slow >= 4:
                is_quasi_static[t] = True
                for k_prev in range(max(0, t - 3), t):
                    if occ_coverage[k_prev] > 0.02:
                        is_quasi_static[k_prev] = True
        elif occ_coverage[t] <= 0.02:
            consec_slow = 0

    return (occ_coverage, is_quasi_static)


def _compute_framing_visibility(
    anchor_x: float,
    anchor_y: float,
    anchor_type: str,
    yaw_rad: float,
    px_per_mm: float,
    w: int,
    h: int,
    margin_px: float = 12.0,
) -> float:
    """Fraction of representative breast surface points strictly inside frame margin (unclipped!)."""
    pts_mm = [
        (57.0, 83.0, 73.0),
        (91.0, 71.0, 77.0),
        (99.0, 42.0, 97.0),
        (101.0, 14.0, 106.0),
        (97.0, -25.0, 99.0),
        (65.0, 14.0, 102.0),
    ]
    abs_deg = abs(math.degrees(math.atan2(math.sin(yaw_rad), math.cos(yaw_rad))))
    cyaw, syaw = math.cos(yaw_rad), math.sin(yaw_rad)

    if abs_deg >= 62.0:
        sides = [-1.0] if syaw >= 0 else [1.0]
    else:
        sides = [1.0, -1.0]

    ox = anchor_x - (100.0 * syaw * px_per_mm if anchor_type == "chest_apex" else 0.0)
    oy = anchor_y

    inside = 0
    total = 0
    for sgn in sides:
        for xm, ym, zm in pts_mm:
            u = (sgn * xm * cyaw + zm * syaw) * px_per_mm + ox
            v = (-ym) * px_per_mm + oy
            total += 1
            if margin_px <= u <= (w - margin_px) and margin_px <= v <= (h - margin_px):
                inside += 1
    return inside / max(total, 1)


@dataclass
class ShotTrack:
    """Tracked geometry, camera-compensated drives, SNR-gated chest signal, and occlusion state for one shot."""

    start: int
    end: int
    eligible: bool
    reason: str
    detection_method: str
    person_count: int
    selected_track: int
    px_per_mm: float
    anchor_type: str
    anchor_x_px: np.ndarray
    anchor_y_px: np.ndarray
    drive_x_m: np.ndarray
    drive_y_m: np.ndarray
    drive_z_m: np.ndarray
    yaw_rad: np.ndarray
    view_angle: str
    chest_tilt_deg: float
    camera_comp_method: str
    tracker_noise_px: float
    observed_rel_y_px: np.ndarray
    observed_conf: np.ndarray
    occ_coverage: np.ndarray
    is_quasi_static_occ: np.ndarray
    has_external_matte: bool
    w_track: np.ndarray
    w_yaw: np.ndarray
    w_pose: np.ndarray
    w_visible: np.ndarray
    thorax_roi_f0: tuple[int, int, int, int] = (0, 0, 0, 0)
    pose_per_frame: list[dict[str, tuple[float, float, float]] | None] = field(default_factory=list)
    detected_people_f0: list[dict[str, Any]] = field(default_factory=list)
    sub_tracks: list["ShotTrack"] = field(default_factory=list)
    manual_tracking_lost_frames: int = 0
    cadence_mode: str = "continuous"
    fg_hold_mask: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass
class TrackAnalysisResult:
    """Full-clip tracking payload (`NATUPY_TRACK`) passed from NatuPyTrackAndAnalyze to Warp/Advisor."""

    frames: int
    height: int
    width: int
    fps: float
    shots: list[ShotTrack]
    occlusion_mask: np.ndarray  # (B, H, W) float32 in [0, 1] or compact uint8 [0, 255] (or (0,0,0) when occ_patches used)
    has_external_matte: bool
    has_eligible_subject: bool
    reason: str
    debug_rgb: np.ndarray | None = None
    occ_patches: list[tuple[int, int, int, int, np.ndarray] | None] | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "frames": self.frames,
            "height": self.height,
            "width": self.width,
            "fps": float(self.fps),
            "shot_count": len(self.shots),
            "has_eligible_subject": bool(self.has_eligible_subject),
            "has_external_matte": bool(self.has_external_matte),
            "reason": self.reason,
            "shots": [
                {
                    "start": s.start,
                    "end": s.end,
                    "eligible": bool(s.eligible),
                    "reason": s.reason,
                    "detection_method": s.detection_method,
                    "person_count": s.person_count,
                    "selected_track": s.selected_track,
                    "view_angle": s.view_angle,
                    "px_per_mm": round(float(s.px_per_mm), 3),
                    "camera_comp_method": s.camera_comp_method,
                    "tracker_noise_px": round(float(s.tracker_noise_px), 3),
                    "mean_yaw_deg": round(float(math.degrees(float(np.mean(s.yaw_rad)))), 1) if len(s.yaw_rad) else 0.0,
                    "mean_occ_coverage": round(float(np.mean(s.occ_coverage)), 3) if len(s.occ_coverage) else 0.0,
                    "quasi_static_occ_frames": int(np.sum(s.is_quasi_static_occ)),
                    "mean_observed_conf": round(float(np.mean(s.observed_conf)), 3) if len(s.observed_conf) else 0.0,
                    "mean_w_visible": round(float(np.mean(s.w_visible)), 3) if len(s.w_visible) else 0.0,
                    "manual_tracking_lost_frames": int(s.manual_tracking_lost_frames),
                    "cadence_mode": s.cadence_mode,
                    "fg_hold_frames": int(np.sum(s.fg_hold_mask)),
                    "detected_people": s.detected_people_f0,
                    "sub_track_count": len(s.sub_tracks),
                }
                for s in self.shots
            ],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_summary_dict(), indent=2, ensure_ascii=False)


def normalize_external_occlusion_mask(mask: np.ndarray | None, b: int, h: int, w: int) -> np.ndarray | None:
    if mask is None:
        return None
    raw_m = np.asarray(mask)
    # Preserve legacy binary {0, 1} uint8 masks as [0.0, 1.0], while scaling [0..255] uint8 mattes by 1/255.0.
    if raw_m.dtype == np.uint8 and raw_m.size > 0 and int(raw_m.max()) > 1:
        m = raw_m.astype(np.float32) * (1.0 / 255.0)
    else:
        m = np.asarray(raw_m, dtype=np.float32)
    if m.ndim == 2:
        m = np.repeat(m[None, ...], b, axis=0)
    elif m.ndim == 4 and m.shape[-1] == 1:
        m = m[..., 0]
    if m.ndim != 3:
        raise ValueError(f"Expected occlusion_mask shape (B, H, W) or (H, W), got {m.shape}.")
    if m.shape[0] == 1 and b > 1:
        m = np.repeat(m, b, axis=0)
    elif m.shape[0] < b:
        m = np.concatenate([m, np.repeat(m[-1:], b - m.shape[0], axis=0)], axis=0)
    elif m.shape[0] > b:
        m = m[:b]
    if m.shape[1] != h or m.shape[2] != w:
        out = np.empty((b, h, w), dtype=np.float32)
        for t in range(b):
            out[t] = cv2.resize(m[t], (w, h), interpolation=cv2.INTER_LINEAR)
        m = out
    return np.clip(m, 0.0, 1.0)


def _make_ineligible_shot(
    start: int,
    end: int,
    reason: str,
    method: str,
    person_count: int,
    target_track: int,
    has_external_matte: bool,
    detected_people_f0: list[dict[str, Any]] | None = None,
) -> ShotTrack:
    n = end - start
    z = np.zeros(n, dtype=np.float64)
    zf = np.zeros(n, dtype=np.float32)
    zb = np.zeros(n, dtype=bool)
    return ShotTrack(
        start=start,
        end=end,
        eligible=False,
        reason=reason,
        detection_method=method,
        person_count=person_count,
        selected_track=target_track,
        px_per_mm=0.5,
        anchor_type="thorax_midline",
        anchor_x_px=z.copy(),
        anchor_y_px=z.copy(),
        drive_x_m=z.copy(),
        drive_y_m=z.copy(),
        drive_z_m=z.copy(),
        yaw_rad=z.copy(),
        view_angle="front",
        chest_tilt_deg=0.0,
        camera_comp_method="disabled",
        tracker_noise_px=0.0,
        observed_rel_y_px=z.copy(),
        observed_conf=zf.copy(),
        occ_coverage=zf.copy(),
        is_quasi_static_occ=zb,
        has_external_matte=has_external_matte,
        w_track=zf.copy(),
        w_yaw=zf.copy(),
        w_pose=zf.copy(),
        w_visible=zf.copy(),
        pose_per_frame=[None] * n,
        detected_people_f0=list(detected_people_f0) if detected_people_f0 else [],
        manual_tracking_lost_frames=0,
        cadence_mode="continuous",
        fg_hold_mask=zb.copy(),
    )


def _summarize_detected_people(track_lists: list[list[_PersonObs]]) -> list[dict[str, Any]]:
    """Produce stable left-to-right #0, #1, ... summary records for debug labels & track_json."""
    out: list[dict[str, Any]] = []
    for tid, tr in enumerate(track_lists):
        if not tr:
            continue
        obs0 = next((o for o in tr if o.has_torso_anchor), tr[0])
        out.append(
            {
                "track_id": tid,
                "bbox": [round(float(v), 1) for v in obs0.bbox],
                "anchor_xy": [round(float(obs0.torso_xy[0]), 1), round(float(obs0.torso_xy[1]), 1)],
                "view_angle": _yaw_to_view_label(obs0.yaw_rad),
                "px_per_mm": round(float(obs0.px_per_mm), 3),
                "has_torso_anchor": bool(obs0.has_torso_anchor),
            }
        )
    return out


def _analyze_single_shot(
    shot_u8: np.ndarray,
    start: int,
    end: int,
    fps: float,
    *,
    pose_provided: bool,
    pose_per_frame_flag: bool,
    shot_pose_obs: list[list[_PersonObs]],
    ext_occ_shot: np.ndarray | None,
    target_track: int,
    roi_mode: str,
    view_angle: str,
    camera_stabilize: bool,
    manual_chest_x: float,
    manual_chest_y: float,
    manual_px_per_mm: float,
    chest_tilt_deg: float,
    analyze_all_people: bool = False,
    compact_occ: bool = False,
    occ_out: np.ndarray | None = None,
    sparse_occ: bool = False,
    occ_patches_out: list[tuple[int, int, int, int, np.ndarray] | None] | None = None,
    precomputed_detect: tuple[list[list[_PersonObs]], str, int, list[dict[str, Any]], list[list[_PersonObs]] | None] | None = None,
    shared_grays: list[np.ndarray] | None = None,
    out_has_occ: np.ndarray | None = None,
) -> tuple[ShotTrack, np.ndarray]:
    """Run full tracking & analysis strictly inside one shot [start, end)."""
    n, h, w = shot_u8.shape[:3]
    has_ext_matte = ext_occ_shot is not None
    use_sparse_occ = bool(sparse_occ and not has_ext_matte)
    occ_dtype = np.uint8 if (compact_occ or use_sparse_occ) else np.float32
    if use_sparse_occ:
        shot_occ = np.zeros((0, 0, 0), dtype=np.uint8)
        shot_occ_patches: list[tuple[int, int, int, int, np.ndarray] | None] = (
            occ_patches_out if (occ_patches_out is not None and len(occ_patches_out) == n) else [None] * n
        )
    else:
        shot_occ_patches = []
        if occ_out is not None and occ_out.shape == (n, h, w) and occ_out.dtype == occ_dtype:
            shot_occ = occ_out
        else:
            shot_occ = np.zeros((n, h, w), dtype=occ_dtype)
    has_occ_frame = np.zeros(n, dtype=bool)
    if ext_occ_shot is not None:
        for t_e in range(n):
            if ext_occ_shot[t_e].any():
                if compact_occ:
                    shot_occ[t_e] = np.clip(np.rint(ext_occ_shot[t_e] * 255.0), 0.0, 255.0).astype(np.uint8)
                else:
                    shot_occ[t_e] = ext_occ_shot[t_e]
                has_occ_frame[t_e] = True

    default_ppm = float(np.clip(h / 605.0, 0.30, 2.5))
    selected_obs: list[_PersonObs | None] = [None] * n
    all_people_boxes: list[list[tuple[float, float, float, float]]] = [[] for _ in range(n)]
    detected_people_f0: list[dict[str, Any]] = []
    det_method = "none"
    person_count = 0
    selected_tid = 0
    anchor_type = "thorax_midline"
    hog_cross_obs_cached: list[list[_PersonObs]] | None = None
    native_other_tracks: list[list[_PersonObs]] = []

    def _build_all_people_shot(
        track_lists: list[list[_PersonObs]],
        method_name: str,
        p_cnt: int,
    ) -> tuple[ShotTrack, np.ndarray]:
        people_meta = _summarize_detected_people(track_lists)
        sub_list: list[ShotTrack] = []
        merged_occ = shot_occ

        # Build shared downscaled grays ONCE across all K people in this shot (avoids K-fold redundant resizes & detection!)
        s_flow_sh = min(1.0, 480.0 / float(max(h, w)))
        ws_sh = max(32, int(round(w * s_flow_sh)))
        hs_sh = max(32, int(round(h * s_flow_sh)))
        grays_shared = [
            cv2.cvtColor(
                cv2.resize(shot_u8[t_g], (ws_sh, hs_sh), interpolation=cv2.INTER_AREA) if s_flow_sh < 0.999 else shot_u8[t_g],
                cv2.COLOR_RGB2GRAY,
            )
            for t_g in range(n)
        ]

        pre_det = (track_lists, method_name, p_cnt, people_meta, hog_cross_obs_cached)
        for tid in range(len(track_lists)):
            sub_has_occ = np.zeros(n, dtype=bool)
            sub_patches: list[tuple[int, int, int, int, np.ndarray] | None] | None = [None] * n if use_sparse_occ else None
            sub_s, sub_occ = _analyze_single_shot(
                shot_u8,
                start,
                end,
                fps,
                pose_provided=pose_provided,
                pose_per_frame_flag=pose_per_frame_flag,
                shot_pose_obs=shot_pose_obs,
                ext_occ_shot=ext_occ_shot,
                target_track=tid,
                roi_mode=roi_mode,
                view_angle=view_angle,
                camera_stabilize=camera_stabilize,
                manual_chest_x=manual_chest_x,
                manual_chest_y=manual_chest_y,
                manual_px_per_mm=manual_px_per_mm,
                chest_tilt_deg=chest_tilt_deg,
                analyze_all_people=False,
                compact_occ=compact_occ,
                occ_out=(merged_occ if has_ext_matte else None),
                sparse_occ=use_sparse_occ,
                occ_patches_out=sub_patches,
                precomputed_detect=pre_det,
                shared_grays=grays_shared,
                out_has_occ=sub_has_occ,
            )
            sub_s.detected_people_f0 = people_meta
            sub_list.append(sub_s)
            if not has_ext_matte:
                if use_sparse_occ and sub_patches is not None:
                    for t_m in np.flatnonzero(sub_has_occ):
                        t_mi = int(t_m)
                        shot_occ_patches[t_mi] = _merge_occ_patch(shot_occ_patches[t_mi], sub_patches[t_mi])
                        has_occ_frame[t_mi] = True
                else:
                    for t_m in np.flatnonzero(sub_has_occ):
                        t_mi = int(t_m)
                        merged_occ[t_mi] = np.maximum(merged_occ[t_mi], sub_occ[t_mi])
                        has_occ_frame[t_mi] = True
            del sub_occ
        grays_shared.clear()
        if out_has_occ is not None:
            out_has_occ[:] = has_occ_frame

        first_elig = next((s for s in sub_list if s.eligible), None)
        if first_elig is None:
            out_s = _make_ineligible_shot(
                start,
                end,
                sub_list[0].reason if sub_list else "SKIPPED_NO_ELIGIBLE_SUBJECT",
                method_name,
                p_cnt,
                -1,
                has_ext_matte,
                detected_people_f0=people_meta,
            )
            out_s.sub_tracks = sub_list
            return out_s, merged_occ
        primary = ShotTrack(
            start=first_elig.start,
            end=first_elig.end,
            eligible=True,
            reason=f"ELIGIBLE_MULTI_PERSON ({sum(1 for s in sub_list if s.eligible)}/{p_cnt} tracks, {method_name})",
            detection_method=method_name,
            person_count=p_cnt,
            selected_track=-1,
            px_per_mm=first_elig.px_per_mm,
            anchor_type=first_elig.anchor_type,
            anchor_x_px=first_elig.anchor_x_px,
            anchor_y_px=first_elig.anchor_y_px,
            drive_x_m=first_elig.drive_x_m,
            drive_y_m=first_elig.drive_y_m,
            drive_z_m=first_elig.drive_z_m,
            yaw_rad=first_elig.yaw_rad,
            view_angle=first_elig.view_angle,
            chest_tilt_deg=first_elig.chest_tilt_deg,
            camera_comp_method=first_elig.camera_comp_method,
            tracker_noise_px=first_elig.tracker_noise_px,
            observed_rel_y_px=first_elig.observed_rel_y_px,
            observed_conf=first_elig.observed_conf,
            occ_coverage=first_elig.occ_coverage,
            is_quasi_static_occ=first_elig.is_quasi_static_occ,
            has_external_matte=has_ext_matte,
            w_track=first_elig.w_track,
            w_yaw=first_elig.w_yaw,
            w_pose=first_elig.w_pose,
            w_visible=first_elig.w_visible,
            thorax_roi_f0=first_elig.thorax_roi_f0,
            pose_per_frame=first_elig.pose_per_frame,
            detected_people_f0=people_meta,
            sub_tracks=sub_list,
            manual_tracking_lost_frames=sum(int(s.manual_tracking_lost_frames) for s in sub_list),
            cadence_mode=first_elig.cadence_mode,
            fg_hold_mask=first_elig.fg_hold_mask.copy(),
        )
        return primary, merged_occ

    # ---- Step 1: Multi-source subject detection & fail-closed multi-person check ----
    if precomputed_detect is not None:
        pre_tracks, det_method, person_count, detected_people_f0, hog_cross_obs_cached = precomputed_detect
        selected_tid = max(0, target_track) if target_track >= 0 else 0
        if selected_tid >= len(pre_tracks):
            return (
                _make_ineligible_shot(
                    start,
                    end,
                    f"SKIPPED_TARGET_TRACK_OUT_OF_RANGE: requested target_track={selected_tid}, found {len(pre_tracks)}.",
                    det_method,
                    person_count,
                    selected_tid,
                    has_ext_matte,
                    detected_people_f0=detected_people_f0,
                ),
                shot_occ,
            )
        chosen = pre_tracks[selected_tid]
        if pose_provided:
            torso_chosen = [obs for obs in chosen if obs.has_torso_anchor]
            if not torso_chosen:
                return (
                    _make_ineligible_shot(
                        start,
                        end,
                        "SKIPPED_NO_UPPER_BODY_KEYPOINTS: selected track has no confident neck/shoulder keypoints.",
                        det_method,
                        person_count,
                        selected_tid,
                        has_ext_matte,
                        detected_people_f0=detected_people_f0,
                    ),
                    shot_occ,
                )
            chosen_iter = torso_chosen
        else:
            chosen_iter = chosen
        for obs in chosen_iter:
            if 0 <= obs.frame_idx < n:
                selected_obs[obs.frame_idx] = obs
        for tr_all in pre_tracks:
            for obs in tr_all:
                if 0 <= obs.frame_idx < n:
                    all_people_boxes[obs.frame_idx].append(obs.bbox)
        native_other_tracks = [tr_o for tid_o, tr_o in enumerate(pre_tracks) if tid_o != selected_tid]
        anchor_type = "thorax_midline"
    elif roi_mode == "manual":
        # Even in manual mode, still inspect supplied pose keypoints for multi-person ambiguity!
        manual_p_cnt = 1
        if pose_provided and shot_pose_obs:
            p_tracks = _match_tracklets(shot_pose_obs, w, h)
            max_same_f = max((len(lst) for lst in shot_pose_obs), default=0)
            min_persist = min(3, n) if pose_per_frame_flag else 1
            p_pers = [tr for tr in p_tracks if len(tr) >= min_persist]
            manual_p_cnt = max(len(p_pers), max_same_f, 1)
            if (len(p_pers) > 1 or max_same_f > 1) and target_track < 0:
                return (
                    _make_ineligible_shot(
                        start,
                        end,
                        f"SKIPPED_MULTI_PERSON_NO_TARGET: manual ROI with {manual_p_cnt} people in supplied pose; set target_track >= 0.",
                        "manual",
                        manual_p_cnt,
                        target_track,
                        has_ext_matte,
                    ),
                    shot_occ,
                )
            for tr_all in p_tracks:
                for obs in tr_all:
                    if 0 <= obs.frame_idx < n:
                        all_people_boxes[obs.frame_idx].append(obs.bbox)

        if target_track >= manual_p_cnt:
            return (
                _make_ineligible_shot(
                    start,
                    end,
                    f"SKIPPED_TARGET_TRACK_OUT_OF_RANGE: requested target_track={target_track}, found {manual_p_cnt} in manual mode.",
                    "manual",
                    manual_p_cnt,
                    target_track,
                    has_ext_matte,
                ),
                shot_occ,
            )

        va = "front" if view_angle == "auto" else view_angle
        yaw0 = math.pi * 0.5 if va == "side_right" else (-math.pi * 0.5 if va == "side_left" else 0.0)
        ppm = float(manual_px_per_mm) if manual_px_per_mm > 0.05 else default_ppm
        cx = float(np.clip(manual_chest_x, 0.05, 0.95) * w)
        cy = float(np.clip(manual_chest_y, 0.05, 0.95) * h)
        selected_obs[0] = _PersonObs(
            frame_idx=0,
            bbox=(cx - 120 * ppm, cy - 180 * ppm, cx + 120 * ppm, cy + 120 * ppm),
            torso_xy=(cx, cy),
            anchor_type="chest_apex",
            px_per_mm=ppm,
            yaw_rad=yaw0,
            confidence=1.0,
            method="manual",
        )
        det_method = "manual"
        person_count = manual_p_cnt
        selected_tid = max(0, target_track) if target_track >= 0 else 0
        anchor_type = "chest_apex"
    elif pose_provided:
        det_method = "openpose_keypoints"
        tracks = _match_tracklets(shot_pose_obs, w, h)
        max_same_f = max((len(lst) for lst in shot_pose_obs), default=0)
        min_persist = min(3, n) if pose_per_frame_flag else 1
        persistent = [tr for tr in tracks if len(tr) >= min_persist]
        detected_people_f0 = _summarize_detected_people(persistent if persistent else tracks)
        if not persistent and tracks and max_same_f > 1 and target_track < 0 and not analyze_all_people:
            return (
                _make_ineligible_shot(
                    start,
                    end,
                    f"SKIPPED_MULTI_PERSON_NO_TARGET: detected {max_same_f} people in same frame; set target_track >= 0.",
                    det_method,
                    max_same_f,
                    target_track,
                    has_ext_matte,
                    detected_people_f0=detected_people_f0,
                ),
                shot_occ,
            )
        person_count = max(len(persistent), max_same_f if len(persistent) > 0 else 0)
        if len(persistent) == 0:
            return (
                _make_ineligible_shot(
                    start, end, "SKIPPED_NO_POSE_DETECTED", det_method, 0, target_track, has_ext_matte
                ),
                shot_occ,
            )
        if analyze_all_people and len(persistent) > 1:
            return _build_all_people_shot(persistent, det_method, person_count)
        if (len(persistent) > 1 or max_same_f > 1) and target_track < 0:
            return (
                _make_ineligible_shot(
                    start,
                    end,
                    f"SKIPPED_MULTI_PERSON_NO_TARGET: detected {person_count} people in shot [{start}:{end}); set target_track >= 0.",
                    det_method,
                    person_count,
                    target_track,
                    has_ext_matte,
                    detected_people_f0=detected_people_f0,
                ),
                shot_occ,
            )
        selected_tid = max(0, target_track) if target_track >= 0 else 0
        if selected_tid >= len(persistent):
            return (
                _make_ineligible_shot(
                    start,
                    end,
                    f"SKIPPED_TARGET_TRACK_OUT_OF_RANGE: requested target_track={selected_tid}, found {len(persistent)}.",
                    det_method,
                    len(persistent),
                    selected_tid,
                    has_ext_matte,
                    detected_people_f0=detected_people_f0,
                ),
                shot_occ,
            )
        chosen = persistent[selected_tid]
        torso_chosen = [obs for obs in chosen if obs.has_torso_anchor]
        if not torso_chosen:
            return (
                _make_ineligible_shot(
                    start,
                    end,
                    "SKIPPED_NO_UPPER_BODY_KEYPOINTS: selected track has no confident neck/shoulder keypoints.",
                    det_method,
                    person_count,
                    selected_tid,
                    has_ext_matte,
                    detected_people_f0=detected_people_f0,
                ),
                shot_occ,
            )
        for obs in torso_chosen:
            if 0 <= obs.frame_idx < n:
                selected_obs[obs.frame_idx] = obs
        for tr_all in persistent:
            for obs in tr_all:
                if 0 <= obs.frame_idx < n:
                    all_people_boxes[obs.frame_idx].append(obs.bbox)
        anchor_type = "thorax_midline"
    else:
        def _link_and_relink_face_tracks(
            obs_by_f: list[list[_PersonObs]],
            stride_f: int,
        ) -> list[list[_PersonObs]]:
            if not obs_by_f:
                return []
            max_stale_f = max(30, stride_f * 2 + 2)
            raw_t = _match_tracklets(obs_by_f, w, h, max_stale_frames=max_stale_f)
            # Filter transient 1-frame flicker hits on long clips (n >= 16) when persistent tracks exist
            if n >= 16:
                pers_t = [tr for tr in raw_t if len(tr) >= 2]
                t_list = pers_t if pers_t else raw_t
            else:
                t_list = raw_t

            # Re-link temporally disjoint segments of the SAME person turning 180 deg away and back
            # (never merges co-occurring people; requires close spatial position and compatible scale!)
            if len(t_list) >= 2:
                t_list.sort(key=lambda tr: tr[0].frame_idx)
                relinked_t: list[list[_PersonObs]] = []
                for tr in t_list:
                    merged_into = False
                    for prev in relinked_t:
                        if prev[-1].frame_idx < tr[0].frame_idx:
                            dist = math.hypot(
                                prev[-1].torso_xy[0] - tr[0].torso_xy[0],
                                prev[-1].torso_xy[1] - tr[0].torso_xy[1],
                            )
                            scale_r = _obs_native_ppm(tr[0]) / max(_obs_native_ppm(prev[-1]), 1e-4)
                            if dist <= 0.14 * max(w, h) and 0.65 <= scale_r <= 1.55:
                                prev.extend(tr)
                                prev.sort(key=lambda o: o.frame_idx)
                                merged_into = True
                                break
                    if not merged_into:
                        relinked_t.append(list(tr))
                relinked_t.sort(key=lambda tr: float(np.mean([o.torso_xy[0] for o in tr])))
                t_list = relinked_t

            # Drop if only a 1-frame hit survived on a long clip so subsequent tiers can evaluate cleanly
            if n >= 16 and t_list and all(len(tr) < 2 for tr in t_list):
                return []
            return t_list

        def _haar_track_has_secondary_face(h_tr: list[_PersonObs]) -> bool:
            hc_dir = _find_haarcascade_dir()
            if hc_dir is None:
                return True
            alt2_p = hc_dir / "haarcascade_frontalface_alt2.xml"
            eye_p = hc_dir / "haarcascade_eye.xml"
            profile_p = hc_dir / "haarcascade_profileface.xml"
            if not alt2_p.exists() or not eye_p.exists():
                return True
            alt2_c = _load_cascade_cached(alt2_p)
            eye_c = _load_cascade_cached(eye_p)
            if (
                alt2_c is None
                or eye_c is None
                or (hasattr(alt2_c, "empty") and alt2_c.empty())
                or (hasattr(eye_c, "empty") and eye_c.empty())
            ):
                return True
            profile_c = _load_cascade_cached(profile_p) if profile_p.exists() else None
            profile_ok = profile_c is not None and not (hasattr(profile_c, "empty") and profile_c.empty())
            is_consistent_profile = bool(
                h_tr
                and all(abs(float(o.yaw_rad)) >= 0.5 for o in h_tr)
                and all(float(o.yaw_rad) * float(h_tr[0].yaw_rad) > 0.0 for o in h_tr)
            )
            profile_hits = 0
            valid_obs_cnt = 0
            for o in h_tr:
                if not (0 <= o.frame_idx < n):
                    continue
                if o.face_box is not None:
                    raw_x0, raw_y0, fw_r, fh_r = o.face_box
                    fw_r = max(16.0, fw_r)
                    fh_r = max(16.0, fh_r)
                else:
                    # Invert Haar bbox back to the raw face square:
                    # (fx - 0.8*fw, fy - 0.2*fh, fx + 1.8*fw, fy + 3.2*fh) -> bw=2.6*fw, bh=3.4*fh
                    bx0, by0, bx1, by1 = o.bbox
                    fw_r = max(16.0, (bx1 - bx0) / 2.6)
                    fh_r = max(16.0, (by1 - by0) / 3.4)
                    raw_x0 = bx0 + 0.8 * fw_r
                    raw_y0 = by0 + 0.2 * fh_r
                pad = max(8, int(round(0.25 * max(fw_r, fh_r))))
                fx0 = max(0, int(round(raw_x0)) - pad)
                fy0 = max(0, int(round(raw_y0)) - pad)
                fx1 = min(w, int(round(raw_x0 + fw_r)) + pad)
                fy1 = min(h, int(round(raw_y0 + fh_r)) + pad)
                if fx1 - fx0 < 16 or fy1 - fy0 < 16:
                    continue
                valid_obs_cnt += 1
                crop_g = cv2.cvtColor(shot_u8[o.frame_idx, fy0:fy1, fx0:fx1], cv2.COLOR_RGB2GRAY)
                if len(alt2_c.detectMultiScale(crop_g, 1.10, 3)) > 0:
                    return True
                eye_crop = crop_g
                if min(fw_r, fh_r) < 90.0:
                    sc = 96.0 / max(min(fw_r, fh_r), 1.0)
                    eye_crop = cv2.resize(
                        crop_g,
                        (max(16, int(round(crop_g.shape[1] * sc))), max(16, int(round(crop_g.shape[0] * sc)))),
                        interpolation=cv2.INTER_LINEAR,
                    )
                if len(eye_c.detectMultiScale(eye_crop, 1.08, 3)) > 0:
                    return True
                if is_consistent_profile:
                    if not profile_ok:
                        return True
                    assert profile_c is not None
                    if (
                        len(profile_c.detectMultiScale(crop_g, 1.08, 5)) > 0
                        or len(profile_c.detectMultiScale(cv2.flip(crop_g, 1), 1.08, 5)) > 0
                    ):
                        profile_hits += 1
            if is_consistent_profile and valid_obs_cnt > 0 and profile_hits >= valid_obs_cnt:
                return True
            return False

        def _haar_face_square(tr: list[_PersonObs]) -> tuple[float, float, float, float, float, float, float, float]:
            if tr and all(o.face_box is not None for o in tr):
                hfx0 = float(np.median([o.face_box[0] for o in tr if o.face_box is not None]))
                hfy0 = float(np.median([o.face_box[1] for o in tr if o.face_box is not None]))
                h_fw = max(1.0, float(np.median([o.face_box[2] for o in tr if o.face_box is not None])))
                h_fh = max(1.0, float(np.median([o.face_box[3] for o in tr if o.face_box is not None])))
                return (hfx0, hfy0, hfx0 + h_fw, hfy0 + h_fh, hfx0 + 0.5 * h_fw, hfy0 + 0.5 * h_fh, h_fw, h_fh)
            hx0 = float(np.median([o.bbox[0] for o in tr]))
            hy0 = float(np.median([o.bbox[1] for o in tr]))
            hx1 = float(np.median([o.bbox[2] for o in tr]))
            hy1 = float(np.median([o.bbox[3] for o in tr]))
            h_fw = max(1.0, (hx1 - hx0) / 2.6)
            h_fh = max(1.0, (hy1 - hy0) / 3.4)
            hfx0 = hx0 + 0.8 * h_fw
            hfy0 = hy0 + 0.2 * h_fh
            hfx1 = hfx0 + h_fw
            hfy1 = hfy0 + h_fh
            return (hfx0, hfy0, hfx1, hfy1, hfx0 + 0.5 * h_fw, hfy0 + 0.5 * h_fh, h_fw, h_fh)

        def _anime_face_square(tr: list[_PersonObs]) -> tuple[float, float, float, float, float, float, float, float]:
            if tr and all(o.face_box is not None for o in tr):
                afx0 = float(np.median([o.face_box[0] for o in tr if o.face_box is not None]))
                afy0 = float(np.median([o.face_box[1] for o in tr if o.face_box is not None]))
                a_fw = max(1.0, float(np.median([o.face_box[2] for o in tr if o.face_box is not None])))
                a_fh = max(1.0, float(np.median([o.face_box[3] for o in tr if o.face_box is not None])))
                return (afx0, afy0, afx0 + a_fw, afy0 + a_fh, afx0 + 0.5 * a_fw, afy0 + 0.5 * a_fh, a_fw, a_fh)
            ax0 = float(np.median([o.bbox[0] for o in tr]))
            ay0 = float(np.median([o.bbox[1] for o in tr]))
            ax1 = float(np.median([o.bbox[2] for o in tr]))
            ay1 = float(np.median([o.bbox[3] for o in tr]))
            a_fw = max(1.0, (ax1 - ax0) / 2.1)
            a_fh = max(1.0, (ay1 - ay0) / 2.4)
            afx0 = ax0 + 0.55 * a_fw
            afy0 = ay0 + 0.10 * a_fh
            afx1 = afx0 + a_fw
            afy1 = afy0 + a_fh
            return (afx0, afy0, afx1, afy1, afx0 + 0.5 * a_fw, afy0 + 0.5 * a_fh, a_fw, a_fh)

        def _is_haar_subsumed_by_anime(h_tr: list[_PersonObs], a_tr: list[_PersonObs]) -> bool:
            _, _, _, _, h_fcx, h_fcy, _, _ = _haar_face_square(h_tr)
            h_ppm = float(np.median([_obs_native_ppm(o) for o in h_tr]))
            afx0, afy0, afx1, afy1, a_fcx, _, a_fw, a_fh = _anime_face_square(a_tr)
            a_ppm = float(np.median([_obs_native_ppm(o) for o in a_tr]))

            # 1) Unconditional subsumption ONLY when Haar face center lies strictly inside the anime face square
            #    at compatible/smaller scale (same anime head duplicate or ear/eye/cheek FP inside the face).
            face_in_face = afx0 <= h_fcx <= afx1 and afy0 <= h_fcy <= afy1
            if face_in_face and h_ppm <= 1.40 * a_ppm:
                return True

            # 2) Outside the anime face square, NEVER subsume any persistent Haar track (len >= 3)
            #    or any detection on short/still clips (n < 16, where 1-2 hits is full-clip persistence)!
            if n < 16 or len(h_tr) >= 3:
                return False

            # 3) Short (<=2 hit) sporadic Haar FP strictly BELOW the anime face inside the character's
            #    lower-torso column (e.g. bare midriff / shirt fold) is subsumed ONLY when secondary
            #    face cascades (padded alt2/eye/profile) do NOT confirm a genuine face.
            in_tight_torso_col = (
                abs(h_fcx - a_fcx) <= 0.75 * a_fw
                and afy1 <= h_fcy <= afy1 + 1.8 * a_fh
            )
            if in_tight_torso_col and not _haar_track_has_secondary_face(h_tr):
                return True
            return False

        def _is_anime_distinct_from_haar(a_tr: list[_PersonObs], h_tr: list[_PersonObs]) -> bool:
            afx0, afy0, afx1, afy1, a_fcx, a_fcy, a_fw, a_fh = _anime_face_square(a_tr)
            hfx0, hfy0, hfx1, hfy1, h_fcx, h_fcy, h_fw, h_fh = _haar_face_square(h_tr)
            # Non-overlapping face squares are always spatially distinct regardless of scale ratio.
            if min(afx1, hfx1) <= max(afx0, hfx0) or min(afy1, hfy1) <= max(afy0, hfy0):
                return True
            center_in_haar = hfx0 <= a_fcx <= hfx1 and hfy0 <= a_fcy <= hfy1
            center_in_anime = afx0 <= h_fcx <= afx1 and afy0 <= h_fcy <= afy1
            face_iou = _box_iou((afx0, afy0, afx1, afy1), (hfx0, hfy0, hfx1, hfy1))
            far_apart = (
                abs(a_fcx - h_fcx) > 0.75 * max(a_fw, h_fw)
                or abs(a_fcy - h_fcy) > 0.80 * max(a_fh, h_fh)
            )
            return (not center_in_haar) and (not center_in_anime) and (face_iou < 0.15) and far_apart

        # Tier 2: OpenCV Haar cascades (ALWAYS view-independent native coordinates!)
        haar_obs, haar_stride = _detect_haar_shot(shot_u8, view_hint="auto")
        tracks = _link_and_relink_face_tracks(haar_obs, haar_stride)
        det_method = "opencv_haar"

        # Tier 2.2: Always cross-check bundled MIT lbpcascade_animeface.xml in view-independent coordinates
        n_samp_face = len(np.unique(np.linspace(0, n - 1, min(n, 8), dtype=int)))
        min_strong_len = max(3, math.ceil(0.5 * n_samp_face)) if n >= 16 else max(1, math.ceil(0.5 * n_samp_face))
        max_haar_len = max((len(tr) for tr in tracks), default=0)
        anime_obs, anime_stride = _detect_anime_face_shot(shot_u8, view_hint="auto")
        anime_tracks = _link_and_relink_face_tracks(anime_obs, anime_stride)

        if not tracks and anime_tracks:
            tracks = anime_tracks
            det_method = "opencv_anime_lbp"
        elif tracks and anime_tracks:
            max_anime_len = max((len(tr) for tr in anime_tracks), default=0)
            max_haar_ppm = max((float(np.median([_obs_native_ppm(o) for o in tr])) for tr in tracks), default=0.0)
            max_anime_ppm = max((float(np.median([_obs_native_ppm(o) for o in tr])) for tr in anime_tracks), default=0.0)
            promote_long = (
                n >= 16
                and (max_haar_len < min_strong_len or len(tracks) >= 2)
                and max_anime_len >= min_strong_len
            )
            promote_short = (
                n < 16
                and max_anime_len >= min_strong_len
                and (max_haar_len < max_anime_len or len(tracks) >= 2 or max_haar_ppm <= 0.85 * max_anime_ppm)
                and all(any(_is_haar_subsumed_by_anime(h_tr, a_tr) for a_tr in anime_tracks) for h_tr in tracks)
            )
            if promote_long or promote_short:
                independent_haar = [
                    h_tr for h_tr in tracks if not any(_is_haar_subsumed_by_anime(h_tr, a_tr) for a_tr in anime_tracks)
                ]
                tracks = anime_tracks + independent_haar
                tracks.sort(key=lambda tr: float(np.mean([o.torso_xy[0] for o in tr])))
                det_method = "opencv_anime_lbp"
            else:
                # Haar stays primary: append any spatially distinct surviving anime LBP track as an extra person!
                min_extra_len = 2 if n >= 16 else 1
                extra_anime = [
                    a_tr
                    for a_tr in anime_tracks
                    if len(a_tr) >= min_extra_len and all(_is_anime_distinct_from_haar(a_tr, h_tr) for h_tr in tracks)
                ]
                if extra_anime:
                    tracks = tracks + extra_anime
                    tracks.sort(key=lambda tr: float(np.mean([o.torso_xy[0] for o in tr])))

        # Recompute same-frame peak strictly on surviving filtered tracks (never on discarded 1-frame ghosts!)
        frame_counts: dict[int, int] = {}
        for tr in tracks:
            for o in tr:
                frame_counts[o.frame_idx] = frame_counts.get(o.frame_idx, 0) + 1
        max_same_f = max(frame_counts.values(), default=0)

        if tracks:
            # Cross-check with persistent HOG standing people outside accepted face tracks so a 2nd person
            # under blue/neon/desaturated lighting (or facing away, or standing shoulder-to-shoulder)
            # is NEVER hidden by the skin check or absorbed by a single face track!
            hog_cross_obs, hog_cross_stride = _detect_hog_people_shot(shot_u8, view_hint="auto")
            hog_cross_obs_cached = hog_cross_obs
            if hog_cross_obs:
                hc_max_stale = max(30, hog_cross_stride * 2 + 2)
                raw_hc = _match_tracklets(hog_cross_obs, w, h, max_stale_frames=hc_max_stale)
                pers_hc = [tr for tr in raw_hc if len(tr) >= 2]
                hc_tracks = pers_hc if n >= 16 else raw_hc
                # Re-link temporally disjoint HOG segments of the same stationary/turning person
                if len(hc_tracks) >= 2:
                    hc_tracks.sort(key=lambda tr: tr[0].frame_idx)
                    hc_relinked: list[list[_PersonObs]] = []
                    for tr_h in hc_tracks:
                        merged_h = False
                        for prev_h in hc_relinked:
                            if prev_h[-1].frame_idx < tr_h[0].frame_idx:
                                d_h = math.hypot(
                                    prev_h[-1].torso_xy[0] - tr_h[0].torso_xy[0],
                                    prev_h[-1].torso_xy[1] - tr_h[0].torso_xy[1],
                                )
                                if d_h <= 0.08 * max(w, h):
                                    prev_h.extend(tr_h)
                                    prev_h.sort(key=lambda o: o.frame_idx)
                                    merged_h = True
                                    break
                        if not merged_h:
                            hc_relinked.append(list(tr_h))
                    hc_tracks = hc_relinked

                # Greedy 1-to-1 temporal matching: each face track may cover AT MOST ONE co-occurring HOG track,
                # so two shoulder-to-shoulder adults within one distance threshold are NEVER collapsed into one!
                face_fx = [float(np.median([o.torso_xy[0] for o in tr_f])) for tr_f in tracks]
                hog_spans = [(tr_h[0].frame_idx, tr_h[-1].frame_idx) for tr_h in hc_tracks]
                pairs: list[tuple[float, int, int]] = []
                for hi, tr_h in enumerate(hc_tracks):
                    hx_med = float(np.median([o.torso_xy[0] for o in tr_h]))
                    bw_med = float(np.median([o.bbox[2] - o.bbox[0] for o in tr_h]))
                    thresh = max(0.60 * bw_med, 0.14 * w)
                    for fi, fx_med in enumerate(face_fx):
                        dist_x = abs(hx_med - fx_med)
                        if dist_x <= thresh:
                            pairs.append((dist_x, hi, fi))
                pairs.sort(key=lambda item: item[0])
                matched_hog: set[int] = set()
                face_covered_spans: list[list[tuple[int, int]]] = [[] for _ in tracks]
                for _, hi, fi in pairs:
                    if hi in matched_hog:
                        continue
                    hs, he = hog_spans[hi]
                    if any(not (he < cs or hs > ce) for cs, ce in face_covered_spans[fi]):
                        continue
                    matched_hog.add(hi)
                    face_covered_spans[fi].append((hs, he))

                extra_hog = [tr_h for hi, tr_h in enumerate(hc_tracks) if hi not in matched_hog]
                if extra_hog:
                    tracks = tracks + extra_hog
                    tracks.sort(key=lambda tr: float(np.mean([o.torso_xy[0] for o in tr])))

            detected_people_f0 = _summarize_detected_people(tracks)
            if analyze_all_people and len(tracks) > 1:
                return _build_all_people_shot(tracks, det_method, max(max_same_f, len(tracks)))
            if (max_same_f >= 2 or len(tracks) > 1) and target_track < 0:
                p_cnt = max(max_same_f, len(tracks))
                return (
                    _make_ineligible_shot(
                        start,
                        end,
                        f"SKIPPED_MULTI_PERSON_NO_TARGET: detected {p_cnt} faces in shot [{start}:{end}); set target_track >= 0.",
                        det_method,
                        p_cnt,
                        target_track,
                        has_ext_matte,
                        detected_people_f0=detected_people_f0,
                    ),
                    shot_occ,
                )
            person_count = len(tracks)
            selected_tid = max(0, target_track) if target_track >= 0 else 0
            if selected_tid >= person_count:
                return (
                    _make_ineligible_shot(
                        start, end, "SKIPPED_TARGET_TRACK_OUT_OF_RANGE", det_method, person_count, selected_tid, has_ext_matte,
                        detected_people_f0=detected_people_f0,
                    ),
                    shot_occ,
                )
            for obs in tracks[selected_tid]:
                selected_obs[obs.frame_idx] = obs
            for tr_all in tracks:
                for obs in tr_all:
                    all_people_boxes[obs.frame_idx].append(obs.bbox)
            native_other_tracks = [tr_o for tid_o, tr_o in enumerate(tracks) if tid_o != selected_tid]
            anchor_type = "thorax_midline"
        else:
            # Tier 2.5: Built-in OpenCV HOG full-body standing detector (zero external files; excels on wide full-body shots!)
            hog_obs, hog_stride = _detect_hog_people_shot(shot_u8, view_hint="auto")
            if hog_obs:
                det_method = "opencv_hog"
                hog_max_stale = max(30, hog_stride * 2 + 2)
                raw_hog_tracks = _match_tracklets(hog_obs, w, h, max_stale_frames=hog_max_stale)
                pers_hog = [tr for tr in raw_hog_tracks if len(tr) >= 2]
                tracks = pers_hog if pers_hog else raw_hog_tracks
                # Cross-check outside HOG boxes so a 2nd seated/crouching/lower-framed adult is NEVER hidden by HOG!
                extra_skin = _detect_outside_hog_skin_people(shot_u8, tracks, view_hint="auto")
                if extra_skin:
                    tracks = tracks + [[sc] for sc in extra_skin]
                    tracks.sort(key=lambda tr: float(np.mean([o.torso_xy[0] for o in tr])))

                max_same_f = max((len(lst) for lst in hog_obs), default=0)
                person_count = max(len(tracks), max_same_f)
                detected_people_f0 = _summarize_detected_people(tracks)
                if analyze_all_people and len(tracks) > 1:
                    return _build_all_people_shot(tracks, det_method, person_count)
                if (len(tracks) > 1 or max_same_f > 1) and target_track < 0:
                    return (
                        _make_ineligible_shot(
                            start,
                            end,
                            f"SKIPPED_MULTI_PERSON_NO_TARGET: detected {person_count} people (HOG) in shot [{start}:{end}); set target_track >= 0.",
                            det_method,
                            person_count,
                            target_track,
                            has_ext_matte,
                            detected_people_f0=detected_people_f0,
                        ),
                        shot_occ,
                    )
                selected_tid = max(0, target_track) if target_track >= 0 else 0
                if selected_tid >= len(tracks):
                    return (
                        _make_ineligible_shot(
                            start, end, "SKIPPED_TARGET_TRACK_OUT_OF_RANGE", det_method, len(tracks), selected_tid, has_ext_matte,
                            detected_people_f0=detected_people_f0,
                        ),
                        shot_occ,
                    )
                for obs in tracks[selected_tid]:
                    selected_obs[obs.frame_idx] = obs
                for tr_all in tracks:
                    for obs in tr_all:
                        all_people_boxes[obs.frame_idx].append(obs.bbox)
                anchor_type = "thorax_midline"
            else:
                # Tier 3: Foreground-separated skin + torso heuristic
                det_method = "skin_heuristic_fallback"
                skin_cands = _detect_skin_heuristic_shot(shot_u8, view_hint="auto")
                person_count = len(skin_cands)
                detected_people_f0 = _summarize_detected_people([[c] for c in skin_cands])
                if person_count == 0:
                    return (
                        _make_ineligible_shot(
                            start,
                            end,
                            "SKIPPED_NO_UPPER_BODY_DETECTED: no coherent head/skin subject cluster found.",
                            det_method,
                            0,
                            target_track,
                            has_ext_matte,
                        ),
                        shot_occ,
                    )
                if analyze_all_people and person_count > 1:
                    return _build_all_people_shot([[c] for c in skin_cands], det_method, person_count)
                if person_count > 1 and target_track < 0:
                    return (
                        _make_ineligible_shot(
                            start,
                            end,
                            f"SKIPPED_MULTI_PERSON_NO_TARGET: detected {person_count} subjects in shot [{start}:{end}); set target_track >= 0.",
                            det_method,
                            person_count,
                            target_track,
                            has_ext_matte,
                            detected_people_f0=detected_people_f0,
                        ),
                        shot_occ,
                    )
                selected_tid = max(0, target_track) if target_track >= 0 else 0
                if selected_tid >= person_count:
                    return (
                        _make_ineligible_shot(
                            start, end, "SKIPPED_TARGET_TRACK_OUT_OF_RANGE", det_method, person_count, selected_tid, has_ext_matte,
                            detected_people_f0=detected_people_f0,
                        ),
                        shot_occ,
                    )
                selected_obs[0] = skin_cands[selected_tid]
                for c_obs in skin_cands:
                    all_people_boxes[0].append(c_obs.bbox)
                anchor_type = "thorax_midline"

    valid_obs = [o for o in selected_obs if o is not None]
    if not valid_obs:
        return (
            _make_ineligible_shot(
                start, end, "SKIPPED_NO_SUBJECT_OBSERVATIONS", det_method, person_count, selected_tid, has_ext_matte
            ),
            shot_occ,
        )

    # Preserve view-independent native selected observations for identity-preserving HOG gap bridging!
    native_valid_obs = list(valid_obs)

    # Apply explicit view_angle projection strictly AFTER identity selection & multi-person arbitration!
    if view_angle != "auto" and roi_mode != "manual" and not pose_provided:
        selected_obs = [_project_obs_for_view(o, view_angle) if o is not None else None for o in selected_obs]
        valid_obs = [o for o in selected_obs if o is not None]

    # ---- Step 2: Yaw-invariant vertical scale (shot median) & continuous yaw(t) ----
    if manual_px_per_mm > 0.05:
        px_per_mm = float(manual_px_per_mm)
    else:
        px_per_mm = float(np.median([o.px_per_mm for o in valid_obs]))

    obs_indices = np.array([o.frame_idx for o in valid_obs], dtype=np.float64)
    obs_yaws = np.unwrap(np.array([o.yaw_rad for o in valid_obs], dtype=np.float64))
    if view_angle != "auto":
        fixed_yaw = math.pi * 0.5 if view_angle == "side_right" else (-math.pi * 0.5 if view_angle == "side_left" else 0.0)
        yaw_rad = np.full(n, fixed_yaw, dtype=np.float64)
    elif len(valid_obs) == 1:
        yaw_rad = np.full(n, float(obs_yaws[0]), dtype=np.float64)
    else:
        yaw_interp = np.interp(np.arange(n, dtype=np.float64), obs_indices, obs_yaws)
        cy = np.cos(yaw_interp)
        sy = np.sin(yaw_interp)
        k_med = min(5, n if n % 2 == 1 else max(1, n - 1))
        if k_med >= 3:
            cy = medfilt(cy, kernel_size=k_med)
            sy = medfilt(sy, kernel_size=k_med)
        yaw_rad = np.unwrap(np.arctan2(sy, cy))

    rep_view = _yaw_to_view_label(float(np.median(yaw_rad)))
    tilt_deg = float(chest_tilt_deg) if abs(math.degrees(float(np.median(yaw_rad)))) >= 55.0 else 0.0

    # Back-view weight w_yaw(t): 1.0 for |yaw| <= 100 deg, smoothstep to 0.0 at >= 125 deg
    wrapped_deg = np.abs(np.degrees(np.arctan2(np.sin(yaw_rad), np.cos(yaw_rad))))
    w_yaw = (1.0 - _smoothstep(wrapped_deg, 100.0, 125.0)).astype(np.float32)

    # Raised-arm guard w_pose(t): smoothly fade -> 0 when elbow_y < shoulder_y with confident keypoints
    w_pose = np.ones(n, dtype=np.float32)
    for t in range(n):
        obs = selected_obs[t]
        if obs is not None and obs.keypoints:
            kp = obs.keypoints
            raises: list[float] = []
            if kp["r_sh"][2] >= 0.25 and kp["r_elb"][2] >= 0.25:
                raises.append(kp["r_sh"][1] - kp["r_elb"][1])
            if kp["l_sh"][2] >= 0.25 and kp["l_elb"][2] >= 0.25:
                raises.append(kp["l_sh"][1] - kp["l_elb"][1])
            if raises:
                max_raise = max(raises)
                w_pose[t] = float(1.0 - _smoothstep(max_raise, -8.0 * px_per_mm, 16.0 * px_per_mm))
        elif t > 0 and not pose_per_frame_flag:
            w_pose[t] = w_pose[t - 1]

    # ---- Step 3: DIS Optical Flow (<= 480 px) + Placement vs. Drive Split ----
    max_side = max(h, w)
    s_flow = min(1.0, 480.0 / float(max_side))
    ws = max(32, int(round(w * s_flow)))
    hs = max(32, int(round(h * s_flow)))
    scale_x = ws / float(w)
    scale_y = hs / float(h)
    scale_inv = float(w) / float(ws)

    if shared_grays is not None and len(shared_grays) == n:
        grays_s = shared_grays
        owns_grays = False
    else:
        grays_s = [
            cv2.cvtColor(
                cv2.resize(shot_u8[t], (ws, hs), interpolation=cv2.INTER_AREA) if s_flow < 0.999 else shot_u8[t],
                cv2.COLOR_RGB2GRAY,
            )
            for t in range(n)
        ]
        owns_grays = True

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    dis.setPatchStride(3)

    first_obs = valid_obs[0]
    anchor_x = np.zeros(n, dtype=np.float64)
    anchor_y = np.zeros(n, dtype=np.float64)
    anchor_x[first_obs.frame_idx] = first_obs.torso_xy[0]
    anchor_y[first_obs.frame_idx] = first_obs.torso_xy[1]

    subj_vx = np.zeros(n, dtype=np.float64)
    subj_vy = np.zeros(n, dtype=np.float64)
    cam_dx = np.zeros(n, dtype=np.float64)
    cam_dy = np.zeros(n, dtype=np.float64)
    ransac_valid = np.zeros(max(n - 1, 1), dtype=bool)
    obs_rel_vy = np.zeros(n, dtype=np.float64)
    obs_conf = np.zeros(n, dtype=np.float32)

    def _upper_sternum_box_px(ax: float, ay: float, yaw: float) -> tuple[int, int, int, int]:
        cx = ax - (100.0 * math.sin(yaw) * px_per_mm if anchor_type == "chest_apex" else 0.0)
        x0 = max(0, int(round(cx - 105.0 * px_per_mm)))
        x1 = min(w, int(round(cx + 105.0 * px_per_mm)))
        y0 = max(0, int(round(ay - 230.0 * px_per_mm)))
        y1 = min(h, int(round(ay - 72.0 * px_per_mm)))
        if x1 - x0 < 20:
            x0 = max(0, int(round(cx - 24)))
            x1 = min(w, x0 + 48)
        if y1 - y0 < 20:
            y0 = max(0, int(round(ay - 64)))
            y1 = min(h, y0 + 44)
        return (x0, y0, x1, y1)

    thorax_roi_f0 = _upper_sternum_box_px(first_obs.torso_xy[0], first_obs.torso_xy[1], float(yaw_rad[0]))

    # Stream DIS optical flow one step at a time (eliminates storing ~200 MB of dense flow frames!).
    # Back-propagate anchor if first_obs.frame_idx > 0:
    for t in range(first_obs.frame_idx, 0, -1):
        fl = dis.calc(grays_s[t - 1], grays_s[t], None)
        bx0, by0, bx1, by1 = _upper_sternum_box_px(anchor_x[t], anchor_y[t], float(yaw_rad[t]))
        sx0, sy0 = max(0, int(bx0 * scale_x)), max(0, int(by0 * scale_y))
        sx1, sy1 = min(ws, max(sx0 + 4, int(bx1 * scale_x))), min(hs, max(sy0 + 4, int(by1 * scale_y)))
        if sx1 > sx0 and sy1 > sy0:
            patch = fl[sy0:sy1, sx0:sx1]
            vx_m = float(np.median(patch[..., 0])) / scale_x
            vy_m = float(np.median(patch[..., 1])) / scale_y
        else:
            vx_m = vy_m = 0.0
        anchor_x[t - 1] = anchor_x[t] - vx_m
        anchor_y[t - 1] = anchor_y[t] - vy_m

    # Explicitly rasterize frame-0 pose capsules from frame-0 keypoints (never copy frame 1!)
    occ_bboxes: list[tuple[int, int, int, int] | None] = [None] * n
    if not has_ext_matte and selected_obs[0] is not None and selected_obs[0].keypoints:
        occ_0 = _rasterize_pose_capsules(
            selected_obs[0].keypoints,
            float(yaw_rad[0]),
            float(anchor_x[0]),
            px_per_mm,
            h,
            w,
            compact_u8=(compact_occ or use_sparse_occ),
        )
        if occ_0 is not None:
            if use_sparse_occ:
                ny0, nx0 = np.nonzero(occ_0)
                if ny0.size > 0:
                    px0, px1 = int(nx0.min()), int(nx0.max()) + 1
                    py0, py1 = int(ny0.min()), int(ny0.max()) + 1
                    shot_occ_patches[0] = (px0, py0, px1, py1, occ_0[py0:py1, px0:px1].copy())
                    has_occ_frame[0] = True
            else:
                shot_occ[0] = occ_0
                has_occ_frame[0] = True

    # Reference-anchored manual ROI tracking bank (immutable f=0 patches + lazy unique face relative anchor)
    use_manual_ref = roi_mode == "manual" and n >= 4
    manual_ref_bank_0: list[tuple[np.ndarray, float, float, int, int]] = []
    manual_kf_banks: list[tuple[int, list[tuple[np.ndarray, float, float, int, int]]]] = []
    manual_loss_guard = False
    manual_loss_frames_thr = 12
    manual_face_obs: dict[int, tuple[float, float]] = {}
    manual_face_ref_idx = -1
    manual_face_ref_xy: tuple[float, float] = (0.0, 0.0)
    manual_face_checked = False
    cx0_m, cy0_m = float(anchor_x[0]), float(anchor_y[0])

    def _lazy_find_manual_face_obs() -> None:
        nonlocal manual_face_checked, manual_face_ref_idx, manual_face_ref_xy, manual_face_obs
        if manual_face_checked or pose_provided or n < 12:
            return
        manual_face_checked = True
        n_samp_mf = len(np.unique(np.linspace(0, n - 1, min(n, 8), dtype=int)))
        min_mf_len = max(2, math.ceil(0.5 * n_samp_mf))

        def _link_simple_face(obs_f: list[list[_PersonObs]], stride_f: int) -> list[list[_PersonObs]]:
            if not obs_f:
                return []
            raw_mf = _match_tracklets(obs_f, w, h, max_stale_frames=max(30, stride_f * 2 + 2))
            pers_mf = [tr for tr in raw_mf if len(tr) >= 2]
            return pers_mf if pers_mf else raw_mf

        h_mf_obs, h_mf_stride = _detect_haar_shot(shot_u8, view_hint="auto")
        a_mf_obs, a_mf_stride = _detect_anime_face_shot(shot_u8, view_hint="auto")
        h_mf_tr = _link_simple_face(h_mf_obs, h_mf_stride)
        a_mf_tr = _link_simple_face(a_mf_obs, a_mf_stride)

        def _face_center_and_h(o_f: _PersonObs) -> tuple[float, float, float] | None:
            if o_f.face_box is None:
                return None
            fx_f, fy_f, fw_f, fh_f = o_f.face_box
            return (fx_f + 0.5 * fw_f, fy_f + 0.5 * fh_f, max(12.0, fh_f))

        chosen_mf: list[_PersonObs] | None = None
        if len(a_mf_tr) == 1 and len(a_mf_tr[0]) >= min_mf_len and len(h_mf_tr) <= 1:
            if not h_mf_tr:
                chosen_mf = a_mf_tr[0]
            else:
                ac = _face_center_and_h(a_mf_tr[0][0])
                hc = _face_center_and_h(h_mf_tr[0][0])
                if ac is not None and hc is not None and math.hypot(ac[0] - hc[0], ac[1] - hc[1]) <= 0.75 * max(ac[2], hc[2]):
                    chosen_mf = a_mf_tr[0]
        elif len(h_mf_tr) == 1 and len(h_mf_tr[0]) >= min_mf_len and len(a_mf_tr) <= 1:
            if not a_mf_tr:
                chosen_mf = h_mf_tr[0]
            else:
                ac = _face_center_and_h(a_mf_tr[0][0])
                hc = _face_center_and_h(h_mf_tr[0][0])
                if ac is not None and hc is not None and math.hypot(ac[0] - hc[0], ac[1] - hc[1]) <= 0.75 * max(ac[2], hc[2]):
                    chosen_mf = h_mf_tr[0]

        if chosen_mf is not None:
            o_ref = chosen_mf[0]
            ref_fch = _face_center_and_h(o_ref)
            if ref_fch is not None:
                rfx, rfy, rfh = ref_fch
                dy_above = cy0_m - rfy
                if 0.4 * rfh <= dy_above <= 3.6 * rfh and abs(rfx - cx0_m) <= 1.8 * rfh and o_ref.frame_idx <= 16:
                    manual_face_ref_idx = int(o_ref.frame_idx)
                    manual_face_ref_xy = (rfx, rfy)
                    for o_i in chosen_mf:
                        fch_i = _face_center_and_h(o_i)
                        if fch_i is not None:
                            manual_face_obs[int(o_i.frame_idx)] = (fch_i[0], fch_i[1])

    if use_manual_ref:
        gray0_full = cv2.cvtColor(shot_u8[0], cv2.COLOR_RGB2GRAY)
        manual_ref_bank_0 = _build_manual_ref_bank(gray0_full, cx0_m, cy0_m, float(yaw_rad[0]), px_per_mm)
        # Store compact f=0 RGB patches + self-ambiguity flag for tight zero-loophole periodic exemption
        manual_rgb_bank_0: list[tuple[np.ndarray, int, int, int, int]] = []
        manual_f0_is_periodic = False
        if len(manual_ref_bank_0) >= 3:
            r_self = max(28, min(96, int(round(75.0 * px_per_mm))))
            self_margins: list[float] = []
            for tmpl_s, rel_xs, rel_ys, pws, phs in manual_ref_bank_0:
                rx0_i = int(round(cx0_m + rel_xs))
                ry0_i = int(round(cy0_m + rel_ys))
                manual_rgb_bank_0.append(
                    (shot_u8[0, ry0_i : ry0_i + phs, rx0_i : rx0_i + pws].copy(), rx0_i, ry0_i, pws, phs)
                )
                sx0_s, sy0_s = max(0, rx0_i - r_self), max(0, ry0_i - r_self)
                sx1_s, sy1_s = min(w, rx0_i + pws + r_self), min(h, ry0_i + phs + r_self)
                if sx1_s - sx0_s >= pws + 2 and sy1_s - sy0_s >= phs + 2:
                    res_self = cv2.matchTemplate(gray0_full[sy0_s:sy1_s, sx0_s:sx1_s], tmpl_s, cv2.TM_CCOEFF_NORMED)
                    _, bv_s, _, (bx_s, by_s) = cv2.minMaxLoc(res_self)
                    sr_s = max(6, min(pws, phs) // 3)
                    res_self[
                        max(0, by_s - sr_s) : min(res_self.shape[0], by_s + sr_s + 1),
                        max(0, bx_s - sr_s) : min(res_self.shape[1], bx_s + sr_s + 1),
                    ] = -1.0
                    sv_s = float(res_self.max()) if res_self.size > 0 else -1.0
                    self_margins.append(float(bv_s) - max(sv_s, -1.0))
            if self_margins and float(np.median(self_margins)) <= 0.12:
                manual_f0_is_periodic = True
        # Engage sustained-loss guard for n >= 12 when initial f=0 reference has strong texture (>= 3 patches)
        manual_loss_guard = len(manual_ref_bank_0) >= 3 and n >= 12
        manual_loss_frames_thr = 12 if n > 16 else min(10, max(6, n // 2))
        # Only run supplementary Haar/LBP face detection eagerly if chest lacks textured f=0 patches!
        if len(manual_ref_bank_0) < 3:
            _lazy_find_manual_face_obs()
    else:
        manual_rgb_bank_0 = []
        manual_f0_is_periodic = False

    manual_k_idx: list[int] = [0]
    manual_k_err_x: list[float] = [0.0]
    manual_k_err_y: list[float] = [0.0]
    manual_last_err_x = 0.0
    manual_last_err_y = 0.0
    manual_last_good_xy: tuple[float, float] = (cx0_m, cy0_m)
    manual_last_good_t = 0
    manual_last_check_t = 0
    manual_prev_check_cur_xy: tuple[float, float] = (cx0_m, cy0_m)
    manual_last_kf_t = 0
    manual_lost_run = 0
    manual_unval_checks = 0
    manual_in_miss = False
    manual_in_lost = False
    manual_search_frozen_xy: tuple[float, float] | None = None
    manual_lost_flags = np.zeros(n, dtype=bool)
    manual_patch_matched_cnt = 0
    manual_cur_scale = 1.0

    cur_x = float(anchor_x[0])
    cur_y = float(anchor_y[0])
    for t in range(1, n):
        fl = dis.calc(grays_s[t - 1], grays_s[t], None)  # Flow defined on frame (t-1) pixel coordinates mapping (t-1) -> t
        yaw_prev = float(yaw_rad[t - 1])
        track_box_x = cur_x + manual_last_err_x if (use_manual_ref and not manual_in_lost) else cur_x
        track_box_y = cur_y + manual_last_err_y if (use_manual_ref and not manual_in_lost) else cur_y
        if use_manual_ref and manual_in_lost and manual_search_frozen_xy is not None:
            track_box_x, track_box_y = manual_search_frozen_xy
        bx0, by0, bx1, by1 = _upper_sternum_box_px(track_box_x, track_box_y, yaw_prev)
        sx0, sy0 = max(0, int(round(bx0 * scale_x))), max(0, int(round(by0 * scale_y)))
        sx1, sy1 = min(ws, int(round(bx1 * scale_x))), min(hs, int(round(by1 * scale_y)))

        # Guard empty/tiny patch before cv2.Sobel!
        strong_count = 0
        if sx1 - sx0 >= 4 and sy1 - sy0 >= 4:
            g_patch = grays_s[t - 1][sy0:sy1, sx0:sx1].astype(np.float32)
            gx = cv2.Sobel(g_patch, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(g_patch, cv2.CV_32F, 0, 1, ksize=3)
            gmag = np.hypot(gx, gy)
            fl_patch = fl[sy0:sy1, sx0:sx1]
            thr_g = max(8.0, float(np.percentile(gmag, 60)))
            strong = gmag >= thr_g
            strong_count = int(strong.sum())
            if strong_count >= 12:
                vx = float(np.median(fl_patch[..., 0][strong])) / scale_x
                vy = float(np.median(fl_patch[..., 1][strong])) / scale_y
            else:
                vx = float(np.median(fl_patch[..., 0])) / scale_x
                vy = float(np.median(fl_patch[..., 1])) / scale_y
        else:
            vx = vy = 0.0

        subj_vx[t] = vx
        subj_vy[t] = vy

        # Raw placement track (NEVER linearly detrended!)
        if selected_obs[t] is not None and (pose_per_frame_flag or selected_obs[t].method == "openpose_keypoints"):
            cur_x = float(selected_obs[t].torso_xy[0])
            cur_y = float(selected_obs[t].torso_xy[1])
            if selected_obs[t - 1] is not None and strong_count < 12:
                subj_vx[t] = cur_x - float(selected_obs[t - 1].torso_xy[0])
                subj_vy[t] = cur_y - float(selected_obs[t - 1].torso_xy[1])
        else:
            cur_x += vx
            cur_y += vy

        anchor_x[t] = cur_x
        anchor_y[t] = cur_y

        # Periodic reference-anchored registration for manual ROI (zero drift onto wrist/distractor, pure velocity kept!)
        if use_manual_ref and (len(manual_ref_bank_0) >= 2 or manual_face_obs):
            if manual_in_miss or manual_in_lost:
                check_stride = 2
            elif n <= 16:
                check_stride = 3
            else:
                check_stride = 6
            if t == n - 1 or (t - manual_last_check_t) >= check_stride:
                if (manual_in_lost or manual_in_miss) and manual_search_frozen_xy is not None:
                    pred_x, pred_y = manual_search_frozen_xy
                else:
                    pred_x, pred_y = cur_x + manual_last_err_x, cur_y + manual_last_err_y
                accepted = False
                corr_dx = 0.0
                corr_dy = 0.0
                best_ncc = 0.0
                best_med_ncc = 0.0
                best_inliers = 0
                best_margin = 0.0
                best_scale = manual_cur_scale
                matched_f0 = False

                if len(manual_ref_bank_0) >= 2:
                    gray_t_full = cv2.cvtColor(shot_u8[t], cv2.COLOR_RGB2GRAY)
                    # Fast single-scale attempt at current zoom scale first; expand to multi-scale only when struggling!
                    acc_0, dx_0, dy_0, ncc_0, med_0, inl_0, mar_0, sc_0 = _register_manual_ref_patches(
                        gray_t_full,
                        manual_ref_bank_0,
                        pred_x,
                        pred_y,
                        px_per_mm,
                        wide_search=manual_in_lost,
                        cur_scale=manual_cur_scale,
                        multi_scale=False,
                    )
                    if (not acc_0) or med_0 < 0.88:
                        acc_ms, dx_ms, dy_ms, ncc_ms, med_ms, inl_ms, mar_ms, sc_ms = _register_manual_ref_patches(
                            gray_t_full,
                            manual_ref_bank_0,
                            pred_x,
                            pred_y,
                            px_per_mm,
                            wide_search=manual_in_lost,
                            cur_scale=manual_cur_scale,
                            multi_scale=True,
                        )
                        if acc_ms and (not acc_0 or (inl_ms, med_ms) > (inl_0, med_0)):
                            acc_0, dx_0, dy_0, ncc_0, med_0, inl_0, mar_0, sc_0 = (
                                acc_ms, dx_ms, dy_ms, ncc_ms, med_ms, inl_ms, mar_ms, sc_ms
                            )
                        elif not acc_0 and med_ms > med_0:
                            ncc_0, med_0 = ncc_ms, med_ms
                    best_ncc = ncc_0
                    best_med_ncc = med_0
                    if acc_0:
                        accepted, corr_dx, corr_dy, best_inliers, best_margin, best_scale, matched_f0 = (
                            True, dx_0, dy_0, inl_0, mar_0, sc_0, True
                        )
                    elif manual_kf_banks:
                        for _, kf_bank in reversed(manual_kf_banks):
                            acc_k, dx_k, dy_k, ncc_k, med_k, inl_k, mar_k, _ = _register_manual_ref_patches(
                                gray_t_full, kf_bank, pred_x, pred_y, px_per_mm, wide_search=manual_in_lost
                            )
                            if ncc_k > best_ncc:
                                best_ncc = ncc_k
                            if med_k > best_med_ncc:
                                best_med_ncc = med_k
                            if acc_k:
                                accepted, corr_dx, corr_dy, best_inliers, best_margin, best_scale = (
                                    True, dx_k, dy_k, inl_k, mar_k, manual_cur_scale
                                )
                                break

                    if accepted:
                        reacq_strong = (
                            manual_in_lost and best_inliers >= 3 and best_ncc >= 0.70 and best_margin >= 0.10
                        )
                        fb_ok = reacq_strong
                        if not fb_ok:
                            fl_bwd = dis.calc(grays_s[t], grays_s[t - 1], None)
                            cand_x_fb = pred_x + corr_dx
                            cand_y_fb = pred_y + corr_dy
                            fb_x0, fb_y0, fb_x1, fb_y1 = _upper_sternum_box_px(cand_x_fb, cand_y_fb, yaw_prev)
                            fsx0 = max(0, min(ws - 1, int(round(fb_x0 * scale_x))))
                            fsy0 = max(0, min(hs - 1, int(round(fb_y0 * scale_y))))
                            fsx1 = max(fsx0 + 1, min(ws, int(round(fb_x1 * scale_x))))
                            fsy1 = max(fsy0 + 1, min(hs, int(round(fb_y1 * scale_y))))
                            ff_p = fl[fsy0:fsy1, fsx0:fsx1]
                            if ff_p.size > 0:
                                yy_fb, xx_fb = np.mgrid[fsy0:fsy1, fsx0:fsx1]
                                qx_fb = np.clip(np.rint(xx_fb + ff_p[..., 0]).astype(np.int32), 0, ws - 1)
                                qy_fb = np.clip(np.rint(yy_fb + ff_p[..., 1]).astype(np.int32), 0, hs - 1)
                                fb_p = fl_bwd[qy_fb, qx_fb]
                                fb_err_px = float(
                                    np.median(np.hypot(ff_p[..., 0] + fb_p[..., 0], ff_p[..., 1] + fb_p[..., 1]))
                                ) * scale_inv
                                fb_ok = fb_err_px <= max(3.5, 2.5 * scale_inv)
                        if not fb_ok:
                            accepted = False

                if accepted:
                    reg_x = pred_x + corr_dx
                    reg_y = pred_y + corr_dy
                    manual_last_err_x = reg_x - cur_x
                    manual_last_err_y = reg_y - cur_y
                    manual_last_good_xy = (reg_x, reg_y)
                    manual_last_good_t = t
                    manual_k_idx.append(t)
                    manual_k_err_x.append(manual_last_err_x)
                    manual_k_err_y.append(manual_last_err_y)
                    manual_patch_matched_cnt += 1
                    manual_lost_run = 0
                    manual_unval_checks = 0
                    manual_in_miss = False
                    manual_in_lost = False
                    manual_search_frozen_xy = None
                    if matched_f0:
                        manual_cur_scale = float(np.clip(best_scale, 0.65, 1.60))
                    if (
                        matched_f0
                        and best_ncc >= 0.65
                        and (t - manual_last_kf_t) >= 18
                        and len(manual_kf_banks) < 3
                        and abs(manual_cur_scale - 1.0) <= 0.12
                    ):
                        kf_new = _build_manual_ref_bank(gray_t_full, reg_x, reg_y, float(yaw_rad[t]), px_per_mm)
                        if len(kf_new) >= 3:
                            manual_kf_banks.append((t, kf_new))
                            manual_last_kf_t = t
                else:
                    # Lazy face detection only when patch bank genuinely fails/struggles (saves >10x CPU on healthy clips!)
                    if not manual_face_checked and not manual_in_lost:
                        _lazy_find_manual_face_obs()
                    torso_w_cur = max(80.0, 210.0 * px_per_mm * manual_cur_scale)
                    unval_drift = math.hypot(
                        (cur_x + manual_last_err_x) - manual_last_good_xy[0],
                        (cur_y + manual_last_err_y) - manual_last_good_xy[1],
                    )
                    drift_exceeded = (unval_drift > max(36.0, 0.35 * torso_w_cur)) and (t - manual_last_good_t) >= 4
                    # NEVER allow supplementary face support to clear an already-latched manual_in_lost,
                    # and reject stale/future face hits > 2 frames away or spatially inconsistent!
                    face_match_t = False
                    if (not manual_in_lost) and manual_face_obs and 0 <= manual_face_ref_idx <= t:
                        f_base_x = float(anchor_x[manual_face_ref_idx])
                        f_base_y = float(anchor_y[manual_face_ref_idx])
                        rfx, rfy = manual_face_ref_xy
                        for fi, (fxi, fyi) in manual_face_obs.items():
                            if abs(fi - t) <= 2:
                                fp_x = f_base_x + (fxi - rfx)
                                fp_y = f_base_y + (fyi - rfy)
                                if math.hypot(fp_x - pred_x, fp_y - pred_y) <= 0.35 * torso_w_cur:
                                    face_match_t = True
                                    break

                    if manual_in_lost:
                        # Strict latch: stay lost until a positively validated accepted=True match reacquires!
                        manual_search_frozen_xy = manual_last_good_xy
                    elif len(manual_ref_bank_0) >= 3:
                        # Tight stationary repeating-pattern exemption (ALL must hold simultaneously!):
                        # 1) No active miss sequence (manual_lost_run == 0 — never erase an earlier disappearance!)
                        # 2) f=0 itself is genuinely self-periodic (med_self_margin <= 0.12; blocks unique-marker torsos!)
                        # 3) Truly stationary (<= 4.0 px from last confirmed anchor AND <= 2.5 px step since prev check)
                        # 4) Direct RGB appearance match against f=0 (median patch MAD <= 12.0) AND best_med_ncc >= 0.92
                        step_since_check = math.hypot(
                            cur_x - manual_prev_check_cur_xy[0], cur_y - manual_prev_check_cur_xy[1]
                        )
                        periodic_stationary_ok = False
                        if (
                            manual_lost_run == 0
                            and manual_f0_is_periodic
                            and unval_drift <= 4.0
                            and step_since_check <= 2.5
                            and best_med_ncc >= 0.92
                            and manual_rgb_bank_0
                        ):
                            rgb_mads: list[float] = []
                            for ref_rgb, rx0_i, ry0_i, pws, phs in manual_rgb_bank_0:
                                cur_rgb = shot_u8[t, ry0_i : ry0_i + phs, rx0_i : rx0_i + pws]
                                if cur_rgb.shape == ref_rgb.shape:
                                    rgb_mads.append(float(cv2.absdiff(cur_rgb, ref_rgb).mean()))
                            if rgb_mads and float(np.median(rgb_mads)) <= 12.0:
                                periodic_stationary_ok = True

                        if (face_match_t and (not drift_exceeded) and best_med_ncc >= 0.35) or periodic_stationary_ok:
                            manual_lost_run = 0
                            manual_unval_checks = 0
                        else:
                            if not manual_in_miss:
                                manual_search_frozen_xy = manual_last_good_xy
                            manual_in_miss = True
                            manual_unval_checks += 1
                            manual_lost_run += t - manual_last_check_t
                            if manual_loss_guard and (
                                manual_lost_run >= manual_loss_frames_thr
                                or manual_unval_checks >= 4
                                or drift_exceeded
                            ):
                                fade_start = max(1, t - 6)
                                manual_lost_flags[fade_start : t + 1] = True
                                manual_in_lost = True
                                manual_search_frozen_xy = manual_last_good_xy

                if manual_in_lost:
                    manual_lost_flags[manual_last_check_t + 1 : t + 1] = True
                manual_prev_check_cur_xy = (cur_x, cur_y)
                manual_last_check_t = t
            elif manual_in_lost:
                manual_lost_flags[t] = True

        # Camera motion compensation via background Shi-Tomasi + FB-LK + quadrant-balanced RANSAC similarity
        if camera_stabilize:
            subj_pad_x = int(round(260.0 * px_per_mm * scale_x))
            subj_pad_top = int(round(320.0 * px_per_mm * scale_y))
            subj_pad_bot = int(round(260.0 * px_per_mm * scale_y))
            cx_s = (track_box_x if use_manual_ref else anchor_x[t - 1]) * scale_x
            cy_s = (track_box_y if use_manual_ref else anchor_y[t - 1]) * scale_y
            sboxes: list[tuple[int, int, int, int]] = [
                (
                    int(round(cx_s - subj_pad_x)),
                    int(round(cy_s - subj_pad_top)),
                    int(round(cx_s + subj_pad_x)),
                    int(round(cy_s + subj_pad_bot)),
                )
            ]
            extra_boxes = all_people_boxes[t - 1] or all_people_boxes[0]
            for bx0_p, by0_p, bx1_p, by1_p in extra_boxes:
                sboxes.append(
                    (
                        int(round(bx0_p * scale_x)) - 8,
                        int(round(by0_p * scale_y)) - 8,
                        int(round(bx1_p * scale_x)) + 8,
                        int(round(by1_p * scale_y)) + 8,
                    )
                )
            ok_cam, cdx, cdy = _compute_camera_motion_step(grays_s[t - 1], grays_s[t], sboxes, (cx_s, cy_s), scale_inv)
            ransac_valid[t - 1] = ok_cam
            if ok_cam:
                cam_dx[t] = cdx
                cam_dy[t] = cdy

        # Built-in occlusion mask (frame t coords):
        # 1) Yaw depth-ordered forearm+hand capsules explicitly at frame t
        # 2) DIS residual outlier blobs shifted from frame (t-1) along flow into frame t coordinates!
        # Only writes non-zero bounding slices into shot_occ[t] so untouched rows stay demand-paged zero!
        ref_prev_x = track_box_x if use_manual_ref else anchor_x[t - 1]
        ref_prev_y = track_box_y if use_manual_ref else anchor_y[t - 1]
        chest_cx_prev = ref_prev_x + (100.0 * math.sin(yaw_prev) * px_per_mm if anchor_type == "thorax_midline" else 0.0)
        chest_cy_prev = ref_prev_y
        if not has_ext_matte:
            obs_t = selected_obs[t]
            occ_f = _rasterize_pose_capsules(
                obs_t.keypoints if obs_t is not None else None,
                float(yaw_rad[t]),
                float(anchor_x[t]),
                px_per_mm,
                h,
                w,
                compact_u8=(compact_occ or use_sparse_occ),
            )

            crx = int(round(190.0 * px_per_mm * scale_x))
            cry = int(round(145.0 * px_per_mm * scale_y))
            cx0 = max(0, int(round(chest_cx_prev * scale_x - crx)))
            cx1 = min(ws, int(round(chest_cx_prev * scale_x + crx)))
            cy0 = max(0, int(round(chest_cy_prev * scale_y - cry)))
            cy1 = min(hs, int(round(chest_cy_prev * scale_y + cry)))
            blob_s: np.ndarray | None = None
            if cx1 - cx0 >= 12 and cy1 - cy0 >= 12:
                fl_c = fl[cy0:cy1, cx0:cx1]
                res_x = fl_c[..., 0] / scale_x - subj_vx[t]
                res_y = fl_c[..., 1] / scale_y - subj_vy[t]
                res_mag = np.hypot(res_x, res_y)
                med_res = float(np.median(res_mag))
                mad_res = float(np.median(np.abs(res_mag - med_res)))
                out_thr = max(4.0, med_res + 3.0 * max(mad_res, 0.8))
                outliers = (res_mag > out_thr).astype(np.uint8)
                outliers = cv2.morphologyEx(outliers, cv2.MORPH_OPEN, _ELLIPSE_3X3)
                outliers = cv2.morphologyEx(outliers, cv2.MORPH_CLOSE, _ELLIPSE_5X5)
                num_c, lbls, st_c, _ = cv2.connectedComponentsWithStats(outliers, connectivity=8)
                box_area = float((cx1 - cx0) * (cy1 - cy0))
                for cid in range(1, num_c):
                    frac_c = float(st_c[cid, cv2.CC_STAT_AREA]) / max(box_area, 1.0)
                    if 0.015 <= frac_c <= 0.70:
                        if blob_s is None:
                            blob_s = np.zeros((hs, ws), dtype=np.uint8)
                        # Forward-splat outlier blob centroid shift into frame t coordinates
                        cm = lbls == cid
                        med_fx = float(np.median(fl_c[..., 0][cm]))
                        med_fy = float(np.median(fl_c[..., 1][cm]))
                        ys_b, xs_b = np.nonzero(cm)
                        dst_x = np.clip(np.round(xs_b + cx0 + med_fx).astype(np.int32), 0, ws - 1)
                        dst_y = np.clip(np.round(ys_b + cy0 + med_fy).astype(np.int32), 0, hs - 1)
                        blob_s[dst_y, dst_x] = 1
            if blob_s is not None:
                blob_s = cv2.morphologyEx(blob_s, cv2.MORPH_CLOSE, _ELLIPSE_3X3)
                by_nz, bx_nz = np.nonzero(blob_s)
                if by_nz.size > 0:
                    ry0 = max(0, int(math.floor((int(by_nz.min()) - 1) / scale_y)))
                    ry1 = min(h, int(math.ceil((int(by_nz.max()) + 2) / scale_y)))
                    rx0 = max(0, int(math.floor((int(bx_nz.min()) - 1) / scale_x)))
                    rx1 = min(w, int(math.ceil((int(bx_nz.max()) + 2) / scale_x)))
                    # Upsample ONLY the tight non-zero ROI matching cv2.resize(..., (w, h), INTER_LINEAR) exactly!
                    xs_b_up = (np.arange(rx0, rx1, dtype=np.float32) + np.float32(0.5)) * np.float32(ws / float(w)) - np.float32(0.5)
                    ys_b_up = (np.arange(ry0, ry1, dtype=np.float32) + np.float32(0.5)) * np.float32(hs / float(h)) - np.float32(0.5)
                    mx_b, my_b = np.meshgrid(xs_b_up, ys_b_up)
                    blob_roi_f = cv2.remap(
                        blob_s.astype(np.float32),
                        mx_b,
                        my_b,
                        cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                    if use_sparse_occ:
                        blob_sub_u8 = (blob_roi_f > np.float32(0.35)).astype(np.uint8) * np.uint8(255)
                        p_blob: tuple[int, int, int, int, np.ndarray] | None = (rx0, ry0, rx1, ry1, blob_sub_u8)
                        if occ_f is not None:
                            ny_f, nx_f = np.nonzero(occ_f)
                            if ny_f.size > 0:
                                fx0, fx1 = int(nx_f.min()), int(nx_f.max()) + 1
                                fy0, fy1 = int(ny_f.min()), int(ny_f.max()) + 1
                                p_blob = _merge_occ_patch((fx0, fy0, fx1, fy1, occ_f[fy0:fy1, fx0:fx1].copy()), p_blob)
                        shot_occ_patches[t] = p_blob
                        has_occ_frame[t] = True
                    elif occ_f is None:
                        if compact_occ:
                            shot_occ[t, ry0:ry1, rx0:rx1] = (blob_roi_f > np.float32(0.35)).astype(np.uint8) * np.uint8(255)
                        else:
                            shot_occ[t, ry0:ry1, rx0:rx1] = (blob_roi_f > np.float32(0.35)).astype(np.float32)
                        occ_bboxes[t] = (rx0, ry0, rx1, ry1)
                        has_occ_frame[t] = True
                    else:
                        if compact_occ:
                            blob_sub = (blob_roi_f > np.float32(0.35)).astype(np.uint8) * np.uint8(255)
                            np.maximum(occ_f[ry0:ry1, rx0:rx1], blob_sub, out=occ_f[ry0:ry1, rx0:rx1])
                        else:
                            blob_sub_f = (blob_roi_f > np.float32(0.35)).astype(np.float32)
                            np.maximum(occ_f[ry0:ry1, rx0:rx1], blob_sub_f, out=occ_f[ry0:ry1, rx0:rx1])
                        shot_occ[t] = occ_f
                        has_occ_frame[t] = True
            elif occ_f is not None:
                if use_sparse_occ:
                    ny_f, nx_f = np.nonzero(occ_f)
                    if ny_f.size > 0:
                        fx0, fx1 = int(nx_f.min()), int(nx_f.max()) + 1
                        fy0, fy1 = int(ny_f.min()), int(ny_f.max()) + 1
                        shot_occ_patches[t] = (fx0, fy0, fx1, fy1, occ_f[fy0:fy1, fx0:fx1].copy())
                        has_occ_frame[t] = True
                else:
                    shot_occ[t] = occ_f
                    has_occ_frame[t] = True

        # SNR-gated observed relative vertical chest motion aligned strictly in frame (t-1) coords!
        brx = int(round(140.0 * px_per_mm * scale_x))
        bry = int(round(100.0 * px_per_mm * scale_y))
        bx_0 = max(0, int(round(chest_cx_prev * scale_x - brx)))
        bx_1 = min(ws, int(round(chest_cx_prev * scale_x + brx)))
        by_0 = max(0, int(round(chest_cy_prev * scale_y - bry)))
        by_1 = min(hs, int(round(chest_cy_prev * scale_y + bry)))
        if bx_1 - bx_0 >= 8 and by_1 - by_0 >= 8:
            b_gray = grays_s[t - 1][by_0:by_1, bx_0:bx_1].astype(np.float32)
            bgx = cv2.Sobel(b_gray, cv2.CV_32F, 1, 0, ksize=3)
            bgy = cv2.Sobel(b_gray, cv2.CV_32F, 0, 1, ksize=3)
            bgmag = np.hypot(bgx, bgy)
            # Align occlusion mask from frame (t-1) to match grays_s[t-1] and fl (t-1 -> t)!
            if has_occ_frame[t - 1]:
                ox0 = max(0, int(math.floor(bx_0 / scale_x)))
                ox1 = min(w, int(math.ceil(bx_1 / scale_x)))
                oy0 = max(0, int(math.floor(by_0 / scale_y)))
                oy1 = min(h, int(math.ceil(by_1 / scale_y)))
                if use_sparse_occ:
                    p_prev = shot_occ_patches[t - 1]
                    if p_prev is not None and ox1 > ox0 and oy1 > oy0:
                        px0, py0, px1, py1, p_arr = p_prev
                        ix0, iy0 = max(ox0, px0), max(oy0, py0)
                        ix1, iy1 = min(ox1, px1), min(oy1, py1)
                        if ix1 > ix0 and iy1 > iy0:
                            occ_crop_f = np.zeros((oy1 - oy0, ox1 - ox0), dtype=np.float32)
                            occ_crop_f[iy0 - oy0 : iy1 - oy0, ix0 - ox0 : ix1 - ox0] = (
                                p_arr[iy0 - py0 : iy1 - py0, ix0 - px0 : ix1 - px0].astype(np.float32)
                                * np.float32(1.0 / 255.0)
                            )
                            occ_s = cv2.resize(occ_crop_f, (bx_1 - bx_0, by_1 - by_0), interpolation=cv2.INTER_AREA)
                            unocc = occ_s < 0.25
                        else:
                            unocc = np.ones_like(bgmag, dtype=bool)
                    else:
                        unocc = np.ones_like(bgmag, dtype=bool)
                else:
                    occ_crop = shot_occ[t - 1, oy0:oy1, ox0:ox1]
                    if occ_crop.size:
                        occ_crop_f = (
                            occ_crop.astype(np.float32) * np.float32(1.0 / 255.0)
                            if (compact_occ and occ_crop.dtype == np.uint8)
                            else occ_crop
                        )
                        occ_s = cv2.resize(occ_crop_f, (bx_1 - bx_0, by_1 - by_0), interpolation=cv2.INTER_AREA)
                        unocc = occ_s < 0.25
                    else:
                        unocc = np.ones_like(bgmag, dtype=bool)
            else:
                unocc = np.ones_like(bgmag, dtype=bool)
            if int(unocc.sum()) >= 16:
                p75 = float(np.percentile(bgmag[unocc], 75))
                hi_g = unocc & (bgmag >= max(p75, 14.0))
                if int(hi_g.sum()) >= 8:
                    vy_bust_vals = fl[by_0:by_1, bx_0:bx_1, 1][hi_g] / scale_y
                    vy_bust = float(np.median(vy_bust_vals))
                    obs_rel_vy[t] = vy_bust - subj_vy[t]
                    med_g = float(np.median(bgmag[hi_g]))
                    mad_v = float(np.median(np.abs(vy_bust_vals - vy_bust)))
                    edge_snr = float(np.clip((med_g - 14.0) / 40.0, 0.0, 1.0))
                    coherence = 1.0 / (1.0 + mad_v / 2.5)
                    obs_conf[t] = float(np.clip(edge_snr * coherence, 0.0, 1.0))

    if owns_grays:
        grays_s.clear()
    if out_has_occ is not None:
        out_has_occ[:] = has_occ_frame

    # Smooth drift-anchor correction for periodically sampled HOG / Haar / Anime LBP tracks:
    # preserves 100% frame-to-frame DIS smoothness (and pure DIS physics drive) while preventing
    # cumulative vertical/lateral flow drift during 180-degree turns or long clips!
    if det_method in ("opencv_hog", "opencv_haar", "opencv_anime_lbp") and len(valid_obs) >= 2:
        anchor_obs = list(valid_obs)
        # If a Haar track has a large interior gap (e.g. subject turned 180 deg away from camera),
        # bridge the gap strictly in NATIVE UNPROJECTED coordinates with 1-to-1 identity assignment
        # so view_angle overrides can NEVER steal another confirmed track's HOG anchor!
        if det_method == "opencv_haar":
            f_sorted = sorted(o.frame_idx for o in native_valid_obs)
            max_gap = max((f_sorted[i + 1] - f_sorted[i] for i in range(len(f_sorted) - 1)), default=0)
            if max_gap >= 36:
                if hog_cross_obs_cached is not None:
                    hog_bridge = hog_cross_obs_cached
                else:
                    hog_bridge, _ = _detect_hog_people_shot(shot_u8, view_hint="auto")
                if hog_bridge:
                    med_x = float(np.median([o.torso_xy[0] for o in native_valid_obs]))
                    med_y = float(np.median([o.torso_xy[1] for o in native_valid_obs]))
                    # Canonical selection-independent ordering across ALL confirmed tracks (native coordinates only!)
                    canon_entries: list[tuple[tuple[float, float, float, int, int], float, float, dict[int, tuple[float, float]], bool]] = []
                    for tr_obs, is_sel in [(native_valid_obs, True)] + [(otr, False) for otr in native_other_tracks if otr]:
                        cmx = float(np.median([o.torso_xy[0] for o in tr_obs]))
                        cmy = float(np.median([o.torso_xy[1] for o in tr_obs]))
                        cm_ppm = float(np.median([_obs_native_ppm(o) for o in tr_obs]))
                        first_fi = min(o.frame_idx for o in tr_obs)
                        ckey = (round(cmx, 3), round(cmy, 3), round(cm_ppm, 4), first_fi, len(tr_obs))
                        cmap = {o.frame_idx: o.torso_xy for o in tr_obs}
                        canon_entries.append((ckey, cmx, cmy, cmap, is_sel))
                    canon_entries.sort(key=lambda item: item[0])
                    sel_rank = next(i for i, item in enumerate(canon_entries) if item[4])

                    existing_f = {o.frame_idx for o in native_valid_obs}
                    bridge_cands: list[_PersonObs] = []
                    dist_thr = 0.14 * max(w, h)
                    for fi, flist in enumerate(hog_bridge):
                        if not flist or fi in existing_f:
                            continue
                        track_pts = [cmap.get(fi, (cmx, cmy)) for _, cmx, cmy, cmap, _ in canon_entries]
                        # Reject ambiguous HOG detections nearly equidistant between two confirmed tracks!
                        pairs_b: list[tuple[float, int, float, float, int]] = []
                        for hi, h_obs in enumerate(flist):
                            dists = sorted(
                                (math.hypot(h_obs.torso_xy[0] - tx_b, h_obs.torso_xy[1] - ty_b), ti)
                                for ti, (tx_b, ty_b) in enumerate(track_pts)
                            )
                            d1 = dists[0][0]
                            if d1 > dist_thr:
                                continue
                            if len(dists) >= 2:
                                d2 = dists[1][0]
                                if d2 <= 1.5 * dist_thr and d2 <= max(d1 * 1.25, d1 + 12.0):
                                    continue
                            hx_r, hy_r = round(h_obs.torso_xy[0], 3), round(h_obs.torso_xy[1], 3)
                            for d_b, ti in dists:
                                if d_b <= dist_thr:
                                    pairs_b.append((d_b, ti, hx_r, hy_r, hi))
                        pairs_b.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
                        used_h: set[int] = set()
                        used_t: set[int] = set()
                        assigned_sel: _PersonObs | None = None
                        for _, ti, _, _, hi in pairs_b:
                            if hi in used_h or ti in used_t:
                                continue
                            used_h.add(hi)
                            used_t.add(ti)
                            if ti == sel_rank:
                                assigned_sel = flist[hi]
                                break
                        if assigned_sel is not None:
                            bridge_cands.append(assigned_sel)
                    if bridge_cands:
                        # Filter HOG scale outliers against the HOG median itself, then carry the track's px_per_mm
                        # and native->projected anchor offset so side_left/side_right never dip back to native center!
                        proj_off_x = (
                            float(np.median([o.torso_xy[0] for o in valid_obs])) - med_x
                            if view_angle != "auto"
                            else 0.0
                        )
                        proj_off_y = (
                            float(np.median([o.torso_xy[1] for o in valid_obs])) - med_y
                            if view_angle != "auto"
                            else 0.0
                        )
                        hog_med_ppm = float(np.median([_obs_native_ppm(o) for o in bridge_cands]))
                        for bc in bridge_cands:
                            if 0.85 * hog_med_ppm <= _obs_native_ppm(bc) <= 1.18 * hog_med_ppm:
                                bc_proj = _project_obs_for_view(bc, view_angle) if view_angle != "auto" else bc
                                anchor_obs.append(
                                    _PersonObs(
                                        frame_idx=bc_proj.frame_idx,
                                        bbox=bc_proj.bbox,
                                        torso_xy=(bc_proj.torso_xy[0] + proj_off_x, bc_proj.torso_xy[1] + proj_off_y),
                                        anchor_type=bc_proj.anchor_type,
                                        px_per_mm=px_per_mm,
                                        yaw_rad=bc_proj.yaw_rad,
                                        confidence=bc_proj.confidence,
                                        method=bc_proj.method,
                                        native_view=bc.native_view,
                                        native_px_per_mm=_obs_native_ppm(bc),
                                    )
                                )
                    anchor_obs.sort(key=lambda o: o.frame_idx)

        # Reject single-frame head-cropped/outlier detector boxes while preserving smooth camera zooms
        # (e.g. subject walking closer or gentle 1.3-1.5x zoom over an 8-second shot).
        med_bh_anc = float(
            np.median([max(1.0, o.bbox[3] - o.bbox[1]) for o in anchor_obs if o.method == det_method] or [1.0])
        )
        clean_obs: list[_PersonObs] = []
        for idx_a, o in enumerate(anchor_obs):
            bh_o = max(1.0, o.bbox[3] - o.bbox[1])
            in_tight_med = (0.85 * px_per_mm <= o.px_per_mm <= 1.18 * px_per_mm) and (
                o.method != det_method or (0.82 * med_bh_anc <= bh_o <= 1.22 * med_bh_anc)
            )
            if in_tight_med:
                clean_obs.append(o)
                continue
            # Allow smooth zoom progression ONLY when supported by local interpolation/monotonic trend
            # (rejects isolated single-frame interior spikes AND isolated endpoint detector jumps!)
            in_zoom_med = (0.62 * px_per_mm <= o.px_per_mm <= 1.55 * px_per_mm) and (
                o.method != det_method or (0.60 * med_bh_anc <= bh_o <= 1.60 * med_bh_anc)
            )
            if not (in_zoom_med and len(anchor_obs) >= 3):
                continue
            if 0 < idx_a < len(anchor_obs) - 1:
                left, right = anchor_obs[idx_a - 1], anchor_obs[idx_a + 1]
                if left.method == o.method and right.method == o.method:
                    mid_ppm = 0.5 * (left.px_per_mm + right.px_per_mm)
                    mid_bh = 0.5 * (max(1.0, left.bbox[3] - left.bbox[1]) + max(1.0, right.bbox[3] - right.bbox[1]))
                    if (0.86 <= o.px_per_mm / max(mid_ppm, 1e-4) <= 1.16) and (0.84 <= bh_o / max(mid_bh, 1.0) <= 1.18):
                        clean_obs.append(o)
            else:
                # Endpoint: require penultimate pair to already trend monotonically in the same direction
                n1_idx = 1 if idx_a == 0 else len(anchor_obs) - 2
                n2_idx = 2 if idx_a == 0 else len(anchor_obs) - 3
                n1, n2 = anchor_obs[n1_idx], anchor_obs[n2_idx]
                if n1.method == o.method and n2.method == o.method:
                    d_end = o.px_per_mm - n1.px_per_mm
                    d_prev = n1.px_per_mm - n2.px_per_mm
                    bh1 = max(1.0, n1.bbox[3] - n1.bbox[1])
                    bh2 = max(1.0, n2.bbox[3] - n2.bbox[1])
                    dbh_end = bh_o - bh1
                    dbh_prev = bh1 - bh2
                    same_trend = (
                        d_end * d_prev > 0.0
                        and abs(d_prev) / max(n2.px_per_mm, 1e-4) >= 0.03
                        and dbh_end * dbh_prev > 0.0
                        and abs(dbh_prev) / max(bh2, 1.0) >= 0.03
                    )
                    if same_trend and (0.82 <= o.px_per_mm / max(n1.px_per_mm, 1e-4) <= 1.22) and (0.80 <= bh_o / bh1 <= 1.25):
                        clean_obs.append(o)
        if len(clean_obs) < 2:
            clean_obs = anchor_obs
        k_idx = np.array([o.frame_idx for o in clean_obs], dtype=np.float64)
        k_err_x = np.array([o.torso_xy[0] - anchor_x[o.frame_idx] for o in clean_obs], dtype=np.float64)
        k_err_y = np.array([o.torso_xy[1] - anchor_y[o.frame_idx] for o in clean_obs], dtype=np.float64)
        # Do NOT apply a global median filter to cumulative DIS drift k_err (a legitimate 180-deg turn causes
        # smooth drift > 24 px between start and mid-shot, which would falsely reject f=0!); instead reject only
        # isolated single-frame spikes whose raw torso_xy deviates sharply from both neighbors.
        if len(clean_obs) >= 4:
            raw_kx = np.array([o.torso_xy[0] for o in clean_obs], dtype=np.float64)
            raw_ky = np.array([o.torso_xy[1] for o in clean_obs], dtype=np.float64)
            keep = np.ones(len(clean_obs), dtype=bool)
            spike_thr = max(24.0, 0.08 * min(w, h))
            for idx_k in range(1, len(clean_obs) - 1):
                exp_x = 0.5 * (raw_kx[idx_k - 1] + raw_kx[idx_k + 1])
                exp_y = 0.5 * (raw_ky[idx_k - 1] + raw_ky[idx_k + 1])
                if math.hypot(raw_kx[idx_k] - exp_x, raw_ky[idx_k] - exp_y) > spike_thr:
                    keep[idx_k] = False
            if int(keep.sum()) >= 2:
                k_idx, k_err_x, k_err_y = k_idx[keep], k_err_x[keep], k_err_y[keep]
        all_t = np.arange(n, dtype=np.float64)
        anchor_x = anchor_x + np.interp(all_t, k_idx, k_err_x)
        anchor_y = anchor_y + np.interp(all_t, k_idx, k_err_y)
    elif use_manual_ref:
        # Fuse optional supplementary face relative anchor when patch bank couldn't match cleanly
        if manual_face_obs and manual_face_ref_idx >= 0 and manual_patch_matched_cnt == 0:
            base_fx = float(anchor_x[manual_face_ref_idx])
            base_fy = float(anchor_y[manual_face_ref_idx])
            rfx, rfy = manual_face_ref_xy
            for ft in sorted(manual_face_obs):
                if ft <= 0:
                    continue
                fx_t, fy_t = manual_face_obs[ft]
                err_fx = (base_fx + (fx_t - rfx)) - float(anchor_x[ft])
                err_fy = (base_fy + (fy_t - rfy)) - float(anchor_y[ft])
                if ft not in manual_k_idx:
                    manual_k_idx.append(ft)
                    manual_k_err_x.append(err_fx)
                    manual_k_err_y.append(err_fy)
        if len(manual_k_idx) >= 2:
            order_m = np.argsort(manual_k_idx)
            km_idx = np.asarray(manual_k_idx, dtype=np.float64)[order_m]
            km_ex = np.asarray(manual_k_err_x, dtype=np.float64)[order_m]
            km_ey = np.asarray(manual_k_err_y, dtype=np.float64)[order_m]
            all_t = np.arange(n, dtype=np.float64)
            anchor_x = anchor_x + np.interp(all_t, km_idx, km_ex)
            anchor_y = anchor_y + np.interp(all_t, km_idx, km_ey)

    # ---- Step 4: Camera-compensated drive track, corroborated RANSAC spike/gap repair, cadence & noise estimation ----
    use_ransac_comp = bool(camera_stabilize and (float(np.mean(ransac_valid)) if n > 1 else 0.0) >= 0.60 and n > 1)
    if use_ransac_comp:
        # Linearly interpolate camera motion across any isolated invalid RANSAC frame pairs!
        valid_step_idx = np.nonzero(ransac_valid)[0] + 1  # maps to cam_dx[1..n-1]
        if len(valid_step_idx) < (n - 1) and len(valid_step_idx) >= 1:
            all_steps = np.arange(1, n, dtype=np.float64)
            cam_dx[1:] = np.interp(all_steps, valid_step_idx.astype(np.float64), cam_dx[valid_step_idx])
            cam_dy[1:] = np.interp(all_steps, valid_step_idx.astype(np.float64), cam_dy[valid_step_idx])
        # Corroborated RANSAC spike clamp: ONLY clamp an isolated camera step when foreground motion
        # disagrees with background motion (preserves genuine coherent global camera translations!).
        if n >= 6:
            for cam_arr, subj_arr in ((cam_dx, subj_vx), (cam_dy, subj_vy)):
                cam_src = cam_arr.copy()
                rel_src = subj_arr - cam_src
                for t_s in range(1, n):
                    nb_idx = [k for k in range(max(1, t_s - 2), min(n, t_s + 3)) if k != t_s]
                    if len(nb_idx) < 2:
                        continue
                    corroborated = abs(float(subj_arr[t_s] - cam_src[t_s])) <= max(6.0, 0.35 * abs(float(cam_src[t_s])))
                    if corroborated:
                        continue
                    nb_cam = cam_src[nb_idx]
                    nb_rel = rel_src[nb_idx]
                    med_cam = float(np.median(nb_cam))
                    mad_cam = float(np.median(np.abs(nb_cam - med_cam)))
                    med_rel = float(np.median(nb_rel))
                    mad_rel = float(np.median(np.abs(nb_rel - med_rel)))
                    if (
                        abs(float(cam_src[t_s]) - med_cam) > max(12.0, 4.0 * mad_cam)
                        and abs(float(rel_src[t_s]) - med_rel) > max(10.0, 4.0 * mad_rel)
                    ):
                        if 1 < t_s < n - 1:
                            cam_arr[t_s] = 0.5 * (cam_src[t_s - 1] + cam_src[t_s + 1])
                        else:
                            cam_arr[t_s] = med_cam

    # Step 4a: Foreground-specific limited animation (2s / 3s / mixed cadence) detection (with camera-compensated step!)
    step_px_cad = np.hypot(subj_vx - cam_dx, subj_vy - cam_dy) if use_ransac_comp else np.hypot(subj_vx, subj_vy)
    cadence_mode, fg_hold_mask = _measure_fg_cadence(
        shot_u8, anchor_x, anchor_y, yaw_rad, anchor_type, px_per_mm, step_px=step_px_cad
    )
    active_idx = np.flatnonzero(~fg_hold_mask) if cadence_mode == "stepped_foreground" else np.zeros(0, dtype=np.int64)
    has_stepped_interp = cadence_mode == "stepped_foreground" and len(active_idx) >= 2
    all_t_c = np.arange(n, dtype=np.float64) if has_stepped_interp else np.zeros(0, dtype=np.float64)
    act_f = active_idx.astype(np.float64) if has_stepped_interp else np.zeros(0, dtype=np.float64)

    # Step 4b: Reconstruct continuous drives on active drawings BEFORE bandpassing & BEFORE tracker_noise_px!
    if not camera_stabilize:
        comp_method = "disabled"
        drive_x_px = np.cumsum(subj_vx)
        drive_y_px = np.cumsum(subj_vy)
        if has_stepped_interp:
            drive_x_px = np.interp(all_t_c, act_f, drive_x_px[active_idx])
            drive_y_px = np.interp(all_t_c, act_f, drive_y_px[active_idx])
        tracker_noise_px = _estimate_high_freq_noise_px(drive_x_px, drive_y_px, fps)
    elif use_ransac_comp:
        comp_method = "ransac_similarity"
        drive_x_px = np.cumsum(subj_vx - cam_dx)
        drive_y_px = np.cumsum(subj_vy - cam_dy)
        if has_stepped_interp:
            drive_x_px = np.interp(all_t_c, act_f, drive_x_px[active_idx])
            drive_y_px = np.interp(all_t_c, act_f, drive_y_px[active_idx])
        # Periodic-preserving horizontal pan drift stripping on lateral tracking pans:
        # strips DC / slow parallax drift via zero-phase bandpass WITHOUT attenuating genuine periodic 2 Hz sway!
        if n >= 12:
            med_abs_cam_x = abs(float(np.median(cam_dx[1:])))
            p75_abs_cam_x = float(np.percentile(np.abs(cam_dx[1:]), 75))
            med_abs_subj_x = float(np.median(np.abs(subj_vx[1:])))
            end_drift_x_mm = abs(float(drive_x_px[-1] - drive_x_px[0])) / max(px_per_mm, 1e-4)
            strong_pan = (med_abs_cam_x >= 2.0 or p75_abs_cam_x >= 3.0) and (
                med_abs_cam_x > 1.5 * max(med_abs_subj_x, 0.5)
            )
            drift_pan = end_drift_x_mm > 150.0 and p75_abs_cam_x >= 2.0
            if strong_pan or drift_pan:
                drive_x_px = _zero_phase_bandpass(drive_x_px, fps, 0.75, 4.5)
        tracker_noise_px = _estimate_high_freq_noise_px(drive_x_px, drive_y_px, fps)
    else:
        comp_method = "bandpass_fallback"
        raw_x = np.cumsum(subj_vx)
        raw_y = np.cumsum(subj_vy)
        if has_stepped_interp:
            raw_x = np.interp(all_t_c, act_f, raw_x[active_idx])
            raw_y = np.interp(all_t_c, act_f, raw_y[active_idx])
        tracker_noise_px = _estimate_high_freq_noise_px(raw_x, raw_y, fps)
        drive_x_px = _zero_phase_bandpass(raw_x, fps, 0.75, 4.5)
        drive_y_px = _zero_phase_bandpass(raw_y, fps, 0.75, 4.5)

    obs_rel_y_cum = np.cumsum(obs_rel_vy)
    if has_stepped_interp:
        obs_rel_y_cum = np.interp(all_t_c, act_f, obs_rel_y_cum[active_idx])

    drive_x_m = (drive_x_px / max(px_per_mm, 1e-4)) * 0.001
    drive_y_m = (-drive_y_px / max(px_per_mm, 1e-4)) * 0.001
    drive_z_m = np.zeros(n, dtype=np.float64)

    observed_rel_y_px = _zero_phase_bandpass(obs_rel_y_cum, fps, 0.8, 4.5) if n >= 6 else obs_rel_y_cum

    # ---- Step 5: Occlusion coverage & quasi-static contact velocity check ----
    occ_coverage, is_quasi_static = compute_occ_metrics_for_shot(
        shot_occ,
        anchor_x,
        anchor_y,
        anchor_type,
        yaw_rad,
        px_per_mm,
        subj_vx=subj_vx,
        subj_vy=subj_vy,
        has_occ_frame=has_occ_frame,
        occ_bboxes=occ_bboxes,
        occ_is_u8_255=(compact_occ or use_sparse_occ),
        occ_patches=(shot_occ_patches if use_sparse_occ else None),
        frame_shape=(h, w),
    )

    # ---- Step 6: Unclipped framing visibility w_visible(t) ----
    vis_raw = np.array(
        [
            _compute_framing_visibility(
                float(anchor_x[t]), float(anchor_y[t]), anchor_type, float(yaw_rad[t]), px_per_mm, w, h, margin_px=12.0
            )
            for t in range(n)
        ],
        dtype=np.float32,
    )
    if n >= 5:
        kern = np.array([0.15, 0.20, 0.30, 0.20, 0.15], dtype=np.float32)
        vis_smooth = np.convolve(np.pad(vis_raw, 2, mode="edge"), kern, mode="valid")
    else:
        vis_smooth = vis_raw
    w_visible = _smoothstep(vis_smooth, 0.25, 0.75).astype(np.float32)

    if float(np.max(vis_raw)) < 0.25:
        return (
            _make_ineligible_shot(
                start,
                end,
                "SKIPPED_CHEST_OUT_OF_FRAME: projected chest region lies outside frame boundaries.",
                det_method,
                person_count,
                selected_tid,
                has_ext_matte,
            ),
            shot_occ,
        )

    # ---- Step 6b: Non-pose mid-shot back-view turn detection via head-box face-skin continuity ----
    # When pose keypoints are absent, detect when the subject turns 180 deg away (face skin vanishes inside head box)
    # and hard-zero w_yaw during the back-view segment, smoothly recovering when they turn back!
    if det_method != "openpose_keypoints" and roi_mode != "manual" and n >= 12:
        hh_px = max(20.0, 245.0 * px_per_mm)
        # Bust apex (anchor_y) sits ~335 mm below face center for calibrated Haar/HOG (~136 mm face box),
        # vs ~260 mm for skin fallback.
        is_cal = det_method in ("opencv_haar", "opencv_hog", "opencv_anime_lbp")
        if det_method == "opencv_anime_lbp":
            hy_mult = 1.04
        elif is_cal:
            hy_mult = 1.37
        else:
            hy_mult = 1.05
        hx_off_mm = 65.0 if det_method == "opencv_haar" else 64.0
        r_face_x = 0.30 if is_cal else 0.38
        r_face_y = 0.30 if is_cal else 0.36
        face_skin = np.zeros(n, dtype=np.float32)
        for t in range(n):
            is_side_t = abs(float(yaw_rad[t])) > 0.5
            hx_c = float(anchor_x[t]) + hx_off_mm * px_per_mm * math.sin(float(yaw_rad[t]))
            hy_c = float(anchor_y[t]) - hy_mult * hh_px
            rx = max(8, int(round((0.38 if is_side_t else r_face_x) * hh_px)))
            ry = max(8, int(round((0.36 if is_side_t else r_face_y) * hh_px)))
            x0_h, x1_h = max(0, int(round(hx_c - rx))), min(w, int(round(hx_c + rx)))
            y0_h, y1_h = max(0, int(round(hy_c - ry))), min(h, int(round(hy_c + ry)))
            if x1_h - x0_h >= 8 and y1_h - y0_h >= 8:
                patch_ycrcb = cv2.cvtColor(shot_u8[t, y0_h:y1_h, x0_h:x1_h], cv2.COLOR_RGB2YCrCb)
                sm = cv2.inRange(
                    patch_ycrcb,
                    np.array([45, 138, 78], dtype=np.uint8),
                    np.array([245, 178, 128], dtype=np.uint8),
                )
                face_skin[t] = float((sm > 0).mean())
        ref_skin = float(np.percentile(face_skin, 90))
        if ref_skin >= 0.08:
            ratio = face_skin / max(ref_skin, 1e-6)
            k_med = min(7, n if n % 2 == 1 else n - 1)
            ratio_med = medfilt(ratio, kernel_size=max(3, k_med)).astype(np.float32) if k_med >= 3 else ratio
            w_turn = _smoothstep(ratio_med, 0.28, 0.52).astype(np.float32)
            w_turn[ratio_med < 0.28] = 0.0
            w_yaw = (w_yaw * w_turn).astype(np.float32)

    # Use detection confidence strictly as an eligibility gate (NEVER dim physics amplitude by 0.65x!)
    # In manual mode with sustained tracking loss (textured f=0 reference completely lost >= 12 frames),
    # smoothly fade w_track -> 0.0 so deformation suspends safely instead of warping background/wrist!
    w_track = np.ones(n, dtype=np.float32)
    manual_tracking_lost_frames = 0
    if manual_loss_guard and bool(np.any(manual_lost_flags)):
        target_wt = (~manual_lost_flags).astype(np.float32)
        wt_cur = 1.0
        for t_wt in range(n):
            tgt = float(target_wt[t_wt])
            if tgt < wt_cur:
                wt_cur = max(tgt, wt_cur - (1.0 / 6.0))
            elif tgt > wt_cur:
                wt_cur = min(tgt, wt_cur + (1.0 / 6.0))
            if tgt == 0.0 and wt_cur < 0.02:
                wt_cur = 0.0
            w_track[t_wt] = np.float32(wt_cur)
        manual_tracking_lost_frames = int(np.sum(w_track <= 0.05))
    if float(np.max(w_yaw)) < 0.05:
        return (
            _make_ineligible_shot(
                start,
                end,
                "SKIPPED_BACK_VIEW_ONLY: subject faces away from camera across entire shot.",
                det_method,
                person_count,
                selected_tid,
                has_ext_matte,
            ),
            shot_occ,
        )

    pose_list: list[dict[str, tuple[float, float, float]] | None] = [
        (o.keypoints if o is not None and o.keypoints else None) for o in selected_obs
    ]

    shot = ShotTrack(
        start=start,
        end=end,
        eligible=True,
        reason=f"ELIGIBLE ({det_method}, view={rep_view}, comp={comp_method}, px_per_mm={px_per_mm:.2f})",
        detection_method=det_method,
        person_count=person_count,
        selected_track=selected_tid,
        px_per_mm=px_per_mm,
        anchor_type=anchor_type,
        anchor_x_px=anchor_x,
        anchor_y_px=anchor_y,
        drive_x_m=drive_x_m,
        drive_y_m=drive_y_m,
        drive_z_m=drive_z_m,
        yaw_rad=yaw_rad,
        view_angle=rep_view,
        chest_tilt_deg=tilt_deg,
        camera_comp_method=comp_method,
        tracker_noise_px=tracker_noise_px,
        observed_rel_y_px=observed_rel_y_px,
        observed_conf=obs_conf,
        occ_coverage=occ_coverage,
        is_quasi_static_occ=is_quasi_static,
        has_external_matte=has_ext_matte,
        w_track=w_track,
        w_yaw=w_yaw,
        w_pose=w_pose,
        w_visible=w_visible,
        thorax_roi_f0=thorax_roi_f0,
        pose_per_frame=pose_list,
        manual_tracking_lost_frames=manual_tracking_lost_frames,
        cadence_mode=cadence_mode,
        fg_hold_mask=fg_hold_mask,
        detected_people_f0=detected_people_f0
        if detected_people_f0
        else [
            {
                "track_id": selected_tid,
                "bbox": [float(thorax_roi_f0[0]), float(thorax_roi_f0[1]), float(thorax_roi_f0[2]), float(thorax_roi_f0[3])],
                "anchor_xy": [round(float(anchor_x[0]), 1), round(float(anchor_y[0]), 1)],
                "view_angle": rep_view,
                "px_per_mm": round(float(px_per_mm), 3),
                "has_torso_anchor": True,
            }
        ],
    )
    return shot, shot_occ


def analyze_video_track(
    images_rgb_f32: np.ndarray,
    *,
    fps: float = 24.0,
    pose_keypoints: Any = None,
    pose_keypoints_json: str = "",
    occlusion_mask: np.ndarray | None = None,
    target_track: int = -1,
    roi_mode: str = "auto",
    view_angle: str = "auto",
    camera_stabilize: bool = True,
    manual_chest_x: float = 0.56,
    manual_chest_y: float = 0.74,
    manual_px_per_mm: float = 0.0,
    chest_tilt_deg: float = -12.0,
    render_debug: bool = False,
    analyze_all_people: bool = False,
    compact_output: bool = False,
    sparse_occlusion: bool = False,
) -> TrackAnalysisResult:
    """Analyze a video batch into shot-segmented tracks, yaw/pose weights, camera-compensated drives, and occlusion masks.

    Accepts either float32 [0, 1] RGB (ComfyUI default) or uint8 [0, 255] RGB (low-memory CLI path).
    When `compact_output=True`, `occlusion_mask` and `debug_rgb` are stored as uint8 [0, 255] to reduce RAM ~4x.
    """
    raw = np.asarray(images_rgb_f32)
    if raw.ndim == 3:
        raw = raw[None, ...]
    if raw.ndim != 4 or raw.shape[-1] < 3:
        raise ValueError(f"Expected images shape (B, H, W, 3), got {raw.shape}.")
    b, h, w = int(raw.shape[0]), int(raw.shape[1]), int(raw.shape[2])
    is_u8_in = raw.dtype == np.uint8

    def _first_frame_dbg() -> np.ndarray:
        if b == 0:
            return np.zeros((0, h, w, 3), dtype=np.uint8 if compact_output else np.float32)
        f0 = raw[:1, ..., :3]
        if compact_output:
            if is_u8_in:
                return np.ascontiguousarray(f0)
            return np.clip(np.rint(f0.astype(np.float32) * 255.0), 0, 255).astype(np.uint8)
        if is_u8_in:
            return f0.astype(np.float32) * (1.0 / 255.0)
        return np.clip(f0.astype(np.float32, copy=False), 0.0, 1.0)

    if b == 0 or h < 32 or w < 32:
        reason = "SKIPPED_EMPTY_VIDEO" if b == 0 else f"SKIPPED_FRAME_TOO_SMALL: minimum supported resolution is 32x32 (got {w}x{h})."
        return TrackAnalysisResult(
            frames=b,
            height=h,
            width=w,
            fps=float(fps),
            shots=[],
            occlusion_mask=np.zeros((b, h, w), dtype=np.uint8 if compact_output else np.float32),
            has_external_matte=False,
            has_eligible_subject=False,
            reason=reason,
            debug_rgb=_first_frame_dbg(),
        )
    if occlusion_mask is not None and np.asarray(occlusion_mask).size == 0:
        return TrackAnalysisResult(
            frames=b,
            height=h,
            width=w,
            fps=float(fps),
            shots=[_make_ineligible_shot(0, b, "SKIPPED_EMPTY_OCCLUSION_MASK", "none", 0, target_track, False)],
            occlusion_mask=np.zeros((b, h, w), dtype=np.uint8 if compact_output else np.float32),
            has_external_matte=False,
            has_eligible_subject=False,
            reason="SKIPPED_EMPTY_OCCLUSION_MASK",
            debug_rgb=_first_frame_dbg(),
        )

    ext_occ = normalize_external_occlusion_mask(occlusion_mask, b, h, w)
    has_ext_matte = ext_occ is not None

    pose_provided, pose_per_frame_flag, all_pose_obs, pose_err = _extract_pose_per_frame(
        pose_keypoints, pose_keypoints_json, b, w, h
    )
    if pose_err is not None:
        # Fail closed explicitly on malformed pose_keypoints_json (do NOT silently fall back!)
        inel_shot = _make_ineligible_shot(0, b, pose_err, "openpose_keypoints", 0, target_track, has_ext_matte)
        occ_fail = (
            ext_occ
            if ext_occ is not None
            else np.zeros((b, h, w), dtype=np.uint8 if compact_output else np.float32)
        )
        return TrackAnalysisResult(
            frames=b,
            height=h,
            width=w,
            fps=float(fps),
            shots=[inel_shot],
            occlusion_mask=occ_fail,
            has_external_matte=has_ext_matte,
            has_eligible_subject=False,
            reason=pose_err,
            debug_rgb=_first_frame_dbg(),
        )

    # Convert float32 -> uint8 frame-by-frame to avoid multi-GB intermediate float32 copies!
    if is_u8_in:
        frames_u8 = np.ascontiguousarray(raw[..., :3]) if raw.shape[-1] > 3 else raw
    else:
        frames_u8 = np.empty((b, h, w, 3), dtype=np.uint8)
        for fi in range(b):
            f_rgb = raw[fi, ..., :3]
            frames_u8[fi] = np.clip(np.rint(np.clip(f_rgb, 0.0, 1.0) * 255.0), 0.0, 255.0).astype(np.uint8)

    shot_bounds = detect_shot_cuts(frames_u8)
    shots: list[ShotTrack] = []
    use_sparse_occ = bool(sparse_occlusion and not has_ext_matte and not render_debug)
    # Single zero-paged occlusion array (or 0-byte placeholder when sparse per-frame patches are requested!)
    full_occ = (
        np.zeros((0, 0, 0), dtype=np.uint8)
        if use_sparse_occ
        else np.zeros((b, h, w), dtype=np.uint8 if compact_output else np.float32)
    )
    all_occ_patches: list[tuple[int, int, int, int, np.ndarray] | None] | None = (
        [None] * b if use_sparse_occ else None
    )

    for s_idx, (st, en) in enumerate(shot_bounds):
        if pose_provided:
            if pose_per_frame_flag:
                shot_pose = []
                for local_t, global_t in enumerate(range(st, en)):
                    cloned = [
                        _PersonObs(
                            frame_idx=local_t,
                            bbox=o.bbox,
                            torso_xy=o.torso_xy,
                            anchor_type=o.anchor_type,
                            px_per_mm=o.px_per_mm,
                            yaw_rad=o.yaw_rad,
                            confidence=o.confidence,
                            keypoints=o.keypoints,
                            method=o.method,
                            has_torso_anchor=o.has_torso_anchor,
                        )
                        for o in all_pose_obs[global_t]
                    ]
                    shot_pose.append(cloned)
                use_pose = True
            else:
                use_pose = s_idx == 0
                shot_pose = [all_pose_obs[0]] + [[] for _ in range(max(0, en - st - 1))] if use_pose else []
        else:
            use_pose = False
            shot_pose = []

        shot_patches: list[tuple[int, int, int, int, np.ndarray] | None] | None = (
            [None] * (en - st) if use_sparse_occ else None
        )
        shot, _ = _analyze_single_shot(
            frames_u8[st:en],
            st,
            en,
            fps,
            pose_provided=use_pose,
            pose_per_frame_flag=pose_per_frame_flag,
            shot_pose_obs=shot_pose,
            ext_occ_shot=ext_occ[st:en] if ext_occ is not None else None,
            target_track=target_track,
            roi_mode=roi_mode,
            view_angle=view_angle,
            camera_stabilize=camera_stabilize,
            manual_chest_x=manual_chest_x,
            manual_chest_y=manual_chest_y,
            manual_px_per_mm=manual_px_per_mm,
            chest_tilt_deg=chest_tilt_deg,
            analyze_all_people=analyze_all_people,
            compact_occ=compact_output,
            occ_out=(None if use_sparse_occ else full_occ[st:en]),
            sparse_occ=use_sparse_occ,
            occ_patches_out=shot_patches,
        )
        if use_sparse_occ and all_occ_patches is not None and shot_patches is not None:
            all_occ_patches[st:en] = shot_patches
        shots.append(shot)
    ext_occ = None

    eligible_shots = [s for s in shots if s.eligible]
    has_eligible = len(eligible_shots) > 0
    if has_eligible:
        reason = f"ELIGIBLE ({len(eligible_shots)}/{len(shots)} shots, first={eligible_shots[0].reason})"
    else:
        reason = shots[0].reason if shots else "SKIPPED_EMPTY_VIDEO"

    debug_rgb: np.ndarray | None = None
    if render_debug:
        dbg_u8 = frames_u8.copy()
        occ_is_u8 = full_occ.dtype == np.uint8
        for s_idx, shot in enumerate(shots):
            active_subs = shot.sub_tracks if shot.sub_tracks else ([shot] if shot.eligible else [])
            for local_t in range(shot.length):
                f = shot.start + local_t
                vis = dbg_u8[f]
                occ_thr = 25 if occ_is_u8 else 0.1
                occ_hi = 90 if occ_is_u8 else 0.35
                if shot.eligible and float(full_occ[f].max()) > occ_thr:
                    occ_tint = (full_occ[f] > occ_hi)[..., None]
                    vis[:] = np.where(
                        occ_tint,
                        np.clip(vis.astype(np.int32) * 0.65 + np.array([90, 25, 25]), 0, 255).astype(np.uint8),
                        vis,
                    )
                # Draw numbered #0, #1, ... boxes for EVERY detected person (even if multi-person skipped!)
                for p_meta in shot.detected_people_f0:
                    tid = int(p_meta.get("track_id", 0))
                    bx0, by0, bx1, by1 = [int(round(v)) for v in p_meta.get("bbox", [0, 0, 0, 0])]
                    bx0, by0 = max(0, min(w - 1, bx0)), max(0, min(h - 1, by0))
                    bx1, by1 = max(bx0 + 1, min(w - 1, bx1)), max(by0 + 1, min(h - 1, by1))
                    is_active = any(st.eligible and st.selected_track == tid for st in active_subs)
                    box_col = (70, 230, 255) if is_active else (255, 190, 60)
                    if bx1 - bx0 > 8 and by1 - by0 > 8 and (shot.person_count > 1 or not shot.eligible):
                        cv2.rectangle(vis, (bx0, by0), (bx1, by1), box_col, 2, cv2.LINE_AA)
                        badge = f"#{tid} ({p_meta.get('view_angle', '?')})"
                        by_txt = max(18, by0 + 18)
                        cv2.rectangle(vis, (bx0, by_txt - 15), (min(w - 1, bx0 + 140), by_txt + 4), (15, 18, 24), -1)
                        cv2.putText(vis, badge, (bx0 + 4, by_txt), cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_col, 1, cv2.LINE_AA)

                if shot.eligible:
                    for st_p in active_subs:
                        if not st_p.eligible:
                            continue
                        ax = int(round(st_p.anchor_x_px[local_t]))
                        ay = int(round(st_p.anchor_y_px[local_t]))
                        cv2.circle(vis, (ax, ay), 5, (70, 220, 255), -1, cv2.LINE_AA)
                        if len(active_subs) > 1 or shot.person_count > 1:
                            cv2.putText(
                                vis,
                                f"#{st_p.selected_track}",
                                (ax + 8, max(16, ay - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                (70, 240, 255),
                                2,
                                cv2.LINE_AA,
                            )
                    yaw_d = math.degrees(float(shot.yaw_rad[local_t]))
                    txt = (
                        f"Shot {s_idx} f={f:03d} | ppl={shot.person_count} {shot.view_angle} yaw={yaw_d:+.0f}deg | "
                        f"w_yaw={shot.w_yaw[local_t]:.2f} w_vis={shot.w_visible[local_t]:.2f} occ={shot.occ_coverage[local_t]:.2f}"
                    )
                    cv2.putText(vis, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 250, 255), 2, cv2.LINE_AA)
                else:
                    cv2.putText(
                        vis,
                        f"Shot {s_idx} SKIPPED: {shot.reason[:64]}",
                        (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (255, 110, 110),
                        2,
                        cv2.LINE_AA,
                    )
        if compact_output:
            debug_rgb = dbg_u8
        else:
            debug_rgb = np.empty((b, h, w, 3), dtype=np.float32)
            for fi in range(b):
                debug_rgb[fi] = dbg_u8[fi].astype(np.float32) * (1.0 / 255.0)
            del dbg_u8
    else:
        debug_rgb = _first_frame_dbg()

    return TrackAnalysisResult(
        frames=b,
        height=h,
        width=w,
        fps=float(fps),
        shots=shots,
        occlusion_mask=full_occ,
        has_external_matte=has_ext_matte,
        has_eligible_subject=has_eligible,
        reason=reason,
        debug_rgb=debug_rgb,
        occ_patches=all_occ_patches,
    )
