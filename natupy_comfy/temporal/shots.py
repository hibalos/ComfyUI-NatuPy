"""Shot-cut segmentation (HSV histogram + L1 jump)."""

from __future__ import annotations

import cv2
import numpy as np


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
