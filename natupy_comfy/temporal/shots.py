"""Shot-cut segmentation (2x2 spatial HSV histogram with S>=24 Hue mask + zero-mean NCC + 1f flash suppression)."""

from __future__ import annotations

import cv2
import numpy as np


class ShotCutAccumulator:
    """Incremental one-frame-at-a-time shot-cut feature accumulator (bit-identical to detect_shot_cuts)."""

    def __init__(self) -> None:
        self._n = 0
        self._h = 0
        self._w = 0
        self._stride = 1
        self._small: list[np.ndarray] = []
        self._hs: list[np.ndarray] = []
        self._vs: list[np.ndarray] = []
        self._zm: list[np.ndarray] = []
        self._zm_norm: list[np.float32] = []
        self._q_slices = (
            (slice(0, 18), slice(0, 32)),
            (slice(0, 18), slice(32, 64)),
            (slice(18, 36), slice(0, 32)),
            (slice(18, 36), slice(32, 64)),
        )
        self._q_area = float(18 * 32)
        self._inv_q_area = 1.0 / (4.0 * self._q_area)

    def add_frame(self, frame_u8_rgb: np.ndarray) -> None:
        if self._n == 0:
            self._h, self._w = int(frame_u8_rgb.shape[0]), int(frame_u8_rgb.shape[1])
            self._stride = 4 if (self._h >= 256 and self._w >= 256) else (2 if (self._h >= 128 and self._w >= 128) else 1)

        stride = self._stride
        src_t = frame_u8_rgb[::stride, ::stride] if stride > 1 else frame_u8_rgb
        sm = cv2.resize(src_t, (64, 36), interpolation=cv2.INTER_AREA)
        self._small.append(sm)
        hsv = cv2.cvtColor(sm, cv2.COLOR_RGB2HSV)

        hs_parts: list[np.ndarray] = []
        v_parts: list[np.ndarray] = []
        q_area = self._q_area
        inv_q_area = self._inv_q_area
        for ys, xs in self._q_slices:
            q_hsv = hsv[ys, xs]
            sat_m = (q_hsv[..., 1] >= 24).astype(np.uint8) * np.uint8(255)
            hs_q = cv2.calcHist([q_hsv], [0, 1], sat_m, [16, 8], [0, 180, 0, 256]).astype(np.float32).ravel()
            achrom = float(q_area - float(hs_q.sum()))
            hs_full = np.empty(16 * 8 + 1, dtype=np.float32)
            hs_full[:-1] = hs_q * inv_q_area
            hs_full[-1] = max(0.0, achrom) * inv_q_area
            hs_parts.append(hs_full)

            vq = cv2.calcHist([q_hsv], [2], None, [16], [0, 256]).astype(np.float32).ravel()
            v_parts.append(vq * inv_q_area)

        self._hs.append(np.concatenate(hs_parts))
        self._vs.append(np.concatenate(v_parts))

        flat = sm.astype(np.float32).ravel()
        zm = flat - np.float32(flat.mean())
        self._zm.append(zm)
        self._zm_norm.append(np.float32(np.linalg.norm(zm)))
        self._n += 1

    def finalize(self) -> list[tuple[int, int]]:
        b = self._n
        if b <= 1:
            return [(0, b)]

        small_rgb = np.stack(self._small, axis=0)
        hs_hists = np.stack(self._hs, axis=0)
        v_hists = np.stack(self._vs, axis=0)
        zm_vecs = np.stack(self._zm, axis=0)
        zm_norms = np.asarray(self._zm_norm, dtype=np.float32)

        def _pair_metrics(a: int, c: int) -> tuple[float, float, float]:
            hs_l1 = 0.5 * float(np.sum(np.abs(hs_hists[c] - hs_hists[a])))
            v_l1 = 0.5 * float(np.sum(np.abs(v_hists[c] - v_hists[a])))
            h_diff = max(hs_l1, 0.85 * v_l1)
            l1 = float(cv2.absdiff(small_rgb[c], small_rgb[a]).mean()) / 255.0
            na = float(zm_norms[a])
            nc = float(zm_norms[c])
            if na < 1e-3 and nc < 1e-3:
                ncc = 1.0 if l1 < 0.05 else 0.0
            elif na < 1e-3 or nc < 1e-3:
                ncc = 0.0
            else:
                ncc = float(np.dot(zm_vecs[a], zm_vecs[c]) / (na * nc))
            return (h_diff, l1, ncc)

        n_steps = b - 1
        hist_diffs = np.zeros(n_steps, dtype=np.float64)
        l1_diffs = np.zeros(n_steps, dtype=np.float64)
        ncc_vals = np.zeros(n_steps, dtype=np.float64)
        for t in range(n_steps):
            hist_diffs[t], l1_diffs[t], ncc_vals[t] = _pair_metrics(t, t + 1)

        global_med_l1 = float(np.median(l1_diffs)) if n_steps else 0.0
        global_med_h = float(np.median(hist_diffs)) if n_steps else 0.0

        # Local sliding-window pan threshold (excludes step t itself so true cuts remain crisp)
        cut_flags = np.zeros(n_steps, dtype=bool)
        win_rad = 5
        for t in range(n_steps):
            lo = max(0, t - win_rad)
            hi = min(n_steps, t + win_rad + 1)
            if (hi - lo) >= 3:
                nb_l1 = np.concatenate((l1_diffs[lo:t], l1_diffs[t + 1 : hi]))
                nb_h = np.concatenate((hist_diffs[lo:t], hist_diffs[t + 1 : hi]))
                loc_l1 = float(np.median(nb_l1))
                loc_h = float(np.median(nb_h))
            else:
                loc_l1 = global_med_l1 if n_steps >= 2 else 0.0
                loc_h = global_med_h if n_steps >= 2 else 0.0

            l1_thr = max(0.08, min(0.25, loc_l1 * 2.2 + 0.04))
            hist_thr = max(0.45, min(0.75, loc_h * 1.6 + 0.15))
            if hist_diffs[t] > hist_thr and l1_diffs[t] > l1_thr and (ncc_vals[t] < 0.75 or hist_diffs[t] > 0.70):
                cut_flags[t] = True

        # Suppress 1-frame flash / sakuga impact double cuts:
        # if cut at k-1->k AND cut at k->k+1, compare k-1 vs k+1 directly; suppress both if strongly matching.
        for k in range(1, b - 1):
            if cut_flags[k - 1] and cut_flags[k]:
                h_skip, l1_skip, ncc_skip = _pair_metrics(k - 1, k + 1)
                lo = max(0, (k - 1) - win_rad)
                hi = min(n_steps, k + win_rad + 1)
                nb_vals = [l1_diffs[j] for j in range(lo, hi) if j != (k - 1) and j != k]
                loc_l1_k = float(np.median(nb_vals)) if nb_vals else global_med_l1
                skip_l1_thr = max(0.12, min(0.25, loc_l1_k * 2.5 + 0.05))
                if h_skip < 0.38 and (ncc_skip > 0.72 or l1_skip < skip_l1_thr):
                    cut_flags[k - 1] = False
                    cut_flags[k] = False

        cuts = [0] + [t + 1 for t in range(n_steps) if cut_flags[t]] + [b]
        return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]


def detect_shot_cuts(frames_u8_rgb: np.ndarray) -> list[tuple[int, int]]:
    """Partition a video clip into independent shot segments [start, end).

    Uses 2x2 spatial HSV histograms (S>=24 Hue mask + achromatic bin) confirmed by
    zero-mean RGB NCC and local sliding-window pan thresholds, with 1-frame flash/sakuga
    double-cut suppression so tracking, smoothing, and NatuPy physics NEVER cross shot cuts.
    """
    acc = ShotCutAccumulator()
    for t in range(int(frames_u8_rgb.shape[0])):
        acc.add_frame(frames_u8_rgb[t])
    return acc.finalize()
