"""Pure-CPU ONNX Runtime perception backend: YOLOX-nano + RTMPose-s + Person-ROI PP-HumanSegV2-Lite FP32."""

from __future__ import annotations

import ctypes
from dataclasses import replace as _dc_replace
import gc
import inspect
import os
import pathlib
import sys
import threading
from typing import Any

import cv2
import numpy as np

from .external_passthrough import _accepts_kpts_kwargs
from .model_registry import ensure_model
from .protocol import (
    AlphaROI,
    FramePerception,
    PersonPerception,
    person_matte_from_full_mask,
)

_CC_DILATE_5X5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_RTMPOSE_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
_RTMPOSE_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
_RTMPOSE_INV_STD = (1.0 / _RTMPOSE_STD).astype(np.float32)
_SEG_LUT = (np.arange(256, dtype=np.float32) * np.float32(2.0 / 255.0) - np.float32(1.0)).astype(np.float32)


def trim_process_heap() -> None:
    """Release freed Python objects and glibc arena pages back to the OS on Linux (safe no-op elsewhere)."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def _default_intra_threads() -> int:
    n_cpus: int | None = None
    if hasattr(os, "sched_getaffinity"):
        try:
            n_cpus = len(os.sched_getaffinity(0))
        except OSError:
            n_cpus = None
    if not n_cpus:
        n_cpus = os.cpu_count() or 4
    return min(4, max(1, int(n_cpus) // 2))


def _ort_supports_provider_options(sess_cls: Any) -> bool:
    """Return True if InferenceSession exposes provider_options or **kwargs (ORT >= 1.9)."""
    try:
        sig = inspect.signature(sess_cls)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    return "provider_options" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _make_ort_session(model_path: pathlib.Path, intra_threads: int | None = None) -> Any:
    import onnxruntime as ort  # Lazy import so zero-DL external passthrough NEVER imports onnxruntime!

    so = ort.SessionOptions()
    so.intra_op_num_threads = int(intra_threads) if intra_threads is not None else _default_intra_threads()
    so.inter_op_num_threads = 1
    if hasattr(ort, "ExecutionMode") and hasattr(ort.ExecutionMode, "ORT_SEQUENTIAL"):
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    if not _ort_supports_provider_options(ort.InferenceSession):
        return ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
    try:
        return ort.InferenceSession(
            str(model_path),
            sess_options=so,
            providers=[("CPUExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})],
        )
    except ValueError as exc:
        msg = str(exc).lower()
        if "provider" in msg or "arena_extend_strategy" in msg:
            return ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
        raise


def _get_3rd_point(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = a - b
    return b + np.array([-d[1], d[0]], dtype=np.float32)


def _get_affine_mat(center: np.ndarray, scale: np.ndarray, out_wh: tuple[int, int]) -> np.ndarray:
    dst_w, dst_h = float(out_wh[0]), float(out_wh[1])
    src_w = float(scale[0])
    src = np.zeros((3, 2), dtype=np.float32)
    src[0] = center
    src[1] = center + np.array([0.0, -0.5 * src_w], dtype=np.float32)
    src[2] = _get_3rd_point(src[0], src[1])
    dst = np.zeros((3, 2), dtype=np.float32)
    dst[0] = [0.5 * dst_w, 0.5 * dst_h]
    dst[1] = [0.5 * dst_w, 0.5 * dst_h - 0.5 * dst_w]
    dst[2] = _get_3rd_point(dst[0], dst[1])
    return cv2.getAffineTransform(src, dst)


def _simcc_subpixel_argmax(simcc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (subpixel_idx_f32, max_val_f32) of shape (B, K) with 3-point quadratic peak refinement."""
    length = int(simcc.shape[2])
    idx = np.argmax(simcc, axis=2)
    v0 = np.take_along_axis(simcc, idx[..., None], axis=2)[..., 0].astype(np.float32, copy=False)
    sub = idx.astype(np.float32)
    if length >= 3:
        interior = (idx >= 1) & (idx <= length - 2)
        if bool(np.any(interior)):
            idx_m = np.clip(idx - 1, 0, length - 1)
            idx_p = np.clip(idx + 1, 0, length - 1)
            vm = np.take_along_axis(simcc, idx_m[..., None], axis=2)[..., 0].astype(np.float32, copy=False)
            vp = np.take_along_axis(simcc, idx_p[..., None], axis=2)[..., 0].astype(np.float32, copy=False)
            fin = interior & np.isfinite(vm) & np.isfinite(v0) & np.isfinite(vp)
            vm_s = np.where(fin, vm, np.float32(0.0))
            v0_s = np.where(fin, v0, np.float32(0.0))
            vp_s = np.where(fin, vp, np.float32(0.0))
            denom = np.float32(2.0) * (vm_s - np.float32(2.0) * v0_s + vp_s)
            valid = fin & (denom < np.float32(-1e-6))
            safe_denom = np.where(valid, denom, np.float32(-1.0))
            delta = np.where(valid, np.clip((vm_s - vp_s) / safe_denom, np.float32(-0.5), np.float32(0.5)), np.float32(0.0)).astype(np.float32)
            sub = sub + delta
    return sub, v0


def _guided_filter_gray(guide: np.ndarray, src: np.ndarray, *, radius: int = 4, eps: float = 2e-3) -> np.ndarray:
    """Pure-OpenCV fast grayscale guided filter using boxFilter (float32 inputs in [0, 1])."""
    k = 2 * int(radius) + 1
    ksize = (k, k)
    mean_i = cv2.boxFilter(guide, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT_101)
    mean_p = cv2.boxFilter(src, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT_101)
    corr_i = cv2.boxFilter(guide * guide, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT_101)
    corr_ip = cv2.boxFilter(guide * src, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT_101)
    var_i = np.maximum(corr_i - mean_i * mean_i, np.float32(0.0))
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + np.float32(eps))
    b = mean_p - a * mean_i
    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT_101)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT_101)
    return np.clip(mean_a * guide + mean_b, np.float32(0.0), np.float32(1.0)).astype(np.float32, copy=False)


def _pose_nms_items(
    items: list[tuple[tuple[float, float, float, float], float, np.ndarray, np.ndarray]],
) -> list[tuple[tuple[float, float, float, float], float, np.ndarray, np.ndarray]]:
    """Suppress duplicate person detections whose boxes overlap and upper-body keypoints agree."""
    if len(items) <= 1:
        return items
    order = sorted(range(len(items)), key=lambda i: float(items[i][1]), reverse=True)
    kept: list[int] = []
    for idx in order:
        bx0, by0, bx1, by1 = items[idx][0]
        xy_b, cf_b = items[idx][2], items[idx][3]
        area_b = max(1e-6, (bx1 - bx0) * (by1 - by0))
        suppressed = False
        for kidx in kept:
            ax0, ay0, ax1, ay1 = items[kidx][0]
            ix0 = max(ax0, bx0)
            iy0 = max(ay0, by0)
            ix1 = min(ax1, bx1)
            iy1 = min(ay1, by1)
            iw = max(0.0, ix1 - ix0)
            ih = max(0.0, iy1 - iy0)
            inter = iw * ih
            if inter <= 0.0:
                continue
            area_a = max(1e-6, (ax1 - ax0) * (ay1 - ay0))
            iou = inter / max(1e-6, area_a + area_b - inter)
            containment = inter / min(area_a, area_b)
            if iou < 0.45 and containment < 0.75:
                continue

            xy_a, cf_a = items[kidx][2], items[kidx][3]
            spans: list[float] = []
            torso_lens: list[float] = []
            for xy_p, cf_p in ((xy_a, cf_a), (xy_b, cf_b)):
                if float(cf_p[5]) >= 0.30 and float(cf_p[6]) >= 0.30:
                    spans.append(float(np.hypot(xy_p[5, 0] - xy_p[6, 0], xy_p[5, 1] - xy_p[6, 1])))
                sh_pts = [xy_p[k] for k in (5, 6) if float(cf_p[k]) >= 0.30]
                hip_pts = [xy_p[k] for k in (11, 12) if float(cf_p[k]) >= 0.30]
                if sh_pts and hip_pts:
                    sh_mid = np.mean(sh_pts, axis=0)
                    hip_mid = np.mean(hip_pts, axis=0)
                    torso_lens.append(float(np.hypot(float(hip_mid[0] - sh_mid[0]), float(hip_mid[1] - sh_mid[1]))))
            shoulder_span = max(spans) if spans else 0.0
            if torso_lens:
                torso_len = max(torso_lens)
            else:
                torso_len = 0.32 * min(max(1.0, ay1 - ay0), max(1.0, by1 - by0))
            ref_scale = max(shoulder_span, 0.5 * torso_len, 12.0)
            dist_thr = 0.18 * ref_scale

            agree = 0
            for k in (0, 5, 6):
                if float(cf_a[k]) >= 0.30 and float(cf_b[k]) >= 0.30:
                    if float(np.hypot(xy_a[k, 0] - xy_b[k, 0], xy_a[k, 1] - xy_b[k, 1])) < dist_thr:
                        agree += 1
            if agree >= 2:
                suppressed = True
                break
        if not suppressed:
            kept.append(idx)
    return [items[i] for i in kept]


_HELD_THUMB_MAD_THR: float = 0.6
_HELD_CHANGED_PX_THR: int = 3
_HELD_CHANGED_FRAC_THR: float = 0.0005
_HELD_LOCAL_WIN_PX: int = 16
_HELD_LOCAL_MAD_THR: float = 0.5


def _frame_gray_thumb(rgb_u8: np.ndarray) -> np.ndarray:
    h, w = rgb_u8.shape[:2]
    small = cv2.resize(rgb_u8, (64, 64), interpolation=cv2.INTER_AREA) if (h > 64 or w > 64) else rgb_u8
    return cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)


def _is_true_held_pair(cur_rgb: np.ndarray, other_rgb: np.ndarray) -> bool:
    """Confirm two full-res RGB frames are a true held duplicate (not a moving subject or entering region).

    Requires BOTH:
      1. Per-pixel max-channel changed fraction (|diff| >= 3) < 0.0005 (0.05% of pixels), AND
      2. Max overlapping fixed-pixel 16x16 boxFilter local MAD < 0.5 (resolution-invariant, zero tile-boundary dilution).
    """
    if cur_rgb.shape != other_rgb.shape:
        return False
    if cur_rgb.size == 0:
        return True
    if cur_rgb.dtype != other_rgb.dtype:
        cur_rgb = cur_rgb.astype(np.float32, copy=False)
        other_rgb = other_rgb.astype(np.float32, copy=False)

    # Zero-allocation C++ SIMD fast path for uint8 exact duplicate frames (and max |diff| upper bound)
    max_abs_diff: float | None = None
    if cur_rgb.dtype == np.uint8 and (cur_rgb.ndim == 2 or (cur_rgb.ndim == 3 and cur_rgb.shape[2] <= 4)):
        max_abs_diff = float(cv2.norm(cur_rgb, other_rgb, cv2.NORM_INF))
        if max_abs_diff == 0.0:
            return True
    elif cur_rgb.dtype != np.uint8:
        if not (bool(np.all(np.isfinite(cur_rgb))) and bool(np.all(np.isfinite(other_rgb)))):
            return False

    ab = cv2.absdiff(cur_rgb, other_rgb)
    if ab.ndim == 3:
        if ab.shape[2] == 3:
            diff_max = np.maximum(ab[..., 0], ab[..., 1])
            np.maximum(diff_max, ab[..., 2], out=diff_max)
        elif ab.shape[2] == 1:
            diff_max = ab[:, :, 0]
        else:
            diff_max = ab.max(axis=2)
    else:
        diff_max = ab

    if diff_max.dtype == np.uint8:
        if max_abs_diff is None and cv2.countNonZero(diff_max) == 0:
            return True
        if max_abs_diff is None or max_abs_diff >= float(_HELD_CHANGED_PX_THR):
            _, changed = cv2.threshold(diff_max, _HELD_CHANGED_PX_THR - 1, 255, cv2.THRESH_BINARY)
            if cv2.countNonZero(changed) / float(diff_max.size) >= _HELD_CHANGED_FRAC_THR:
                return False
    else:
        if max_abs_diff is None or max_abs_diff >= float(_HELD_CHANGED_PX_THR):
            if float(np.mean(diff_max >= _HELD_CHANGED_PX_THR)) >= _HELD_CHANGED_FRAC_THR:
                return False

    kh = min(_HELD_LOCAL_WIN_PX, int(diff_max.shape[0]))
    kw = min(_HELD_LOCAL_WIN_PX, int(diff_max.shape[1]))
    if diff_max.dtype == np.uint8 and (kw * kh) <= 256:
        # Exact unnormalized fixed-pixel 16x16 box sum in uint16 (max 255*256 = 65280 <= 65535):
        # mathematically identical to CV_32F normalize=True with half the memory bandwidth.
        local_sum = cv2.boxFilter(
            diff_max,
            cv2.CV_16U,
            (kw, kh),
            normalize=False,
            borderType=cv2.BORDER_REPLICATE,
        )
        _, max_sum, _, _ = cv2.minMaxLoc(local_sum)
        return (float(max_sum) / float(kw * kh)) < _HELD_LOCAL_MAD_THR

    src_f32 = diff_max if diff_max.dtype == np.float32 else diff_max.astype(np.float32, copy=False)
    local_mad = cv2.boxFilter(
        src_f32,
        cv2.CV_32F,
        (kw, kh),
        normalize=True,
        borderType=cv2.BORDER_REPLICATE,
    )
    _, max_mad, _, _ = cv2.minMaxLoc(local_mad)
    return float(max_mad) < _HELD_LOCAL_MAD_THR


def _clone_alpha_roi(roi: AlphaROI | None) -> AlphaROI | None:
    if roi is None:
        return None
    return _dc_replace(roi, mask_f32=roi.mask_f32.copy())


def _clone_person_perception(p: PersonPerception) -> PersonPerception:
    return _dc_replace(
        p,
        kpts_xy=p.kpts_xy.copy(),
        kpts_conf=p.kpts_conf.copy(),
        person_matte=_clone_alpha_roi(p.person_matte),
    )


class YoloxNanoDetector:
    """YOLOX-nano HumanArt ONNX person detector (BGR [0..255], top-left pad 114, built-in NMS)."""

    def __init__(
        self,
        model_path: pathlib.Path,
        *,
        input_hw: tuple[int, int] = (416, 416),
        score_thr: float = 0.45,
        intra_threads: int | None = None,
    ) -> None:
        self.sess: Any = _make_ort_session(model_path, intra_threads=intra_threads)
        self.in_name: str = self.sess.get_inputs()[0].name
        self.out_names: list[str] = [o.name for o in self.sess.get_outputs()]
        self.input_hw = (int(input_hw[0]), int(input_hw[1]))
        self.score_thr = float(score_thr)
        self._buf_lock = threading.Lock()
        self._blob_buf: np.ndarray | None = np.full(
            (1, 3, self.input_hw[0], self.input_hw[1]), 114.0, dtype=np.float32
        )
        self._last_nh_nw: tuple[int, int] = (0, 0)

    def detect_rgb(self, rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = rgb_u8.shape[:2]
        ih, iw = int(self.input_hw[0]), int(self.input_hw[1])
        ratio = min(ih / float(h), iw / float(w))
        nw, nh = max(1, int(round(w * ratio))), max(1, int(round(h * ratio)))
        interp = cv2.INTER_AREA if (nw < w or nh < h) else cv2.INTER_LINEAR
        rz_rgb = cv2.resize(rgb_u8, (nw, nh), interpolation=interp)
        rz_bgr = cv2.cvtColor(rz_rgb, cv2.COLOR_RGB2BGR)

        lock = getattr(self, "_buf_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._buf_lock = lock
        with lock:
            buf = getattr(self, "_blob_buf", None)
            if buf is None or buf.shape != (1, 3, ih, iw):
                buf = np.full((1, 3, ih, iw), 114.0, dtype=np.float32)
                self._blob_buf = buf
                self._last_nh_nw = (0, 0)
            elif getattr(self, "_last_nh_nw", (0, 0)) != (nh, nw):
                buf.fill(114.0)
            buf[0, 0, :nh, :nw] = rz_bgr[:, :, 0]
            buf[0, 1, :nh, :nw] = rz_bgr[:, :, 1]
            buf[0, 2, :nh, :nw] = rz_bgr[:, :, 2]
            self._last_nh_nw = (nh, nw)
            dets, labels = self.sess.run(self.out_names, {self.in_name: buf})

        sx = nw / float(w)
        sy = nh / float(h)
        boxes = dets[0, :, :4].astype(np.float32, copy=True)
        boxes[:, [0, 2]] /= np.float32(sx)
        boxes[:, [1, 3]] /= np.float32(sy)
        scores = dets[0, :, 4]
        cls = labels[0]
        keep = (cls == 0) & (scores >= self.score_thr)
        boxes = boxes[keep]
        scores = scores[keep]
        if len(boxes) > 0:
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(w))
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(h))
            bw = boxes[:, 2] - boxes[:, 0]
            bh = boxes[:, 3] - boxes[:, 1]
            valid = (bw >= 12.0) & (bh >= 16.0)
            boxes = boxes[valid]
            scores = scores[valid]
        return boxes.astype(np.float32), scores.astype(np.float32)

    def close(self) -> None:
        self.sess = None
        self._blob_buf = None
        self._last_nh_nw = (0, 0)


class RtmPoseSEstimator:
    """RTMPose-s Body7 SimCC ONNX pose estimator (192x256 WH, RGB ImageNet norm, padding=1.25)."""

    def __init__(self, model_path: pathlib.Path, *, intra_threads: int | None = None) -> None:
        self.sess: Any = _make_ort_session(model_path, intra_threads=intra_threads)
        self.in_name: str = self.sess.get_inputs()[0].name
        self.out_names: list[str] = [o.name for o in self.sess.get_outputs()]
        self.in_wh = (192, 256)
        self._buf_lock = threading.Lock()
        self._batch_buf: np.ndarray | None = np.empty((8, 3, self.in_wh[1], self.in_wh[0]), dtype=np.float32)

    def _prepare_crop_into(
        self,
        rgb_u8: np.ndarray,
        box: np.ndarray,
        dst_chw: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        w_in, h_in = self.in_wh
        aspect = w_in / float(h_in)
        x1, y1, x2, y2 = box
        center = np.array([0.5 * (x1 + x2), 0.5 * (y1 + y2)], dtype=np.float32)
        bw = max(1.0, (x2 - x1) * 1.25)
        bh = max(1.0, (y2 - y1) * 1.25)
        if bw > bh * aspect:
            bh = bw / aspect
        else:
            bw = bh * aspect
        scale = np.array([bw, bh], dtype=np.float32)
        mat = _get_affine_mat(center, scale, self.in_wh)
        crop = cv2.warpAffine(rgb_u8, mat, self.in_wh, flags=cv2.INTER_LINEAR).astype(np.float32)
        crop -= _RTMPOSE_MEAN
        crop *= _RTMPOSE_INV_STD
        dst_chw[0] = crop[:, :, 0]
        dst_chw[1] = crop[:, :, 1]
        dst_chw[2] = crop[:, :, 2]
        return center, scale

    def _run_chunk(
        self,
        items: list[tuple[np.ndarray, np.ndarray, float]],
    ) -> list[tuple[tuple[float, float, float, float], float, np.ndarray, np.ndarray]]:
        n_items = len(items)
        if n_items == 0:
            return []
        w_in, h_in = self.in_wh
        centers: list[np.ndarray] = []
        scales: list[np.ndarray] = []

        lock = getattr(self, "_buf_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._buf_lock = lock
        with lock:
            buf = getattr(self, "_batch_buf", None)
            if buf is not None and buf.shape[0] >= n_items and buf.shape[2:] == (h_in, w_in):
                batch = buf[:n_items]
            else:
                batch = np.empty((n_items, 3, h_in, w_in), dtype=np.float32)
                if n_items <= 16:
                    self._batch_buf = batch
            for i, (rgb_u8, box, _score) in enumerate(items):
                c, s = self._prepare_crop_into(rgb_u8, box, batch[i])
                centers.append(c)
                scales.append(s)
            simcc_x, simcc_y = self.sess.run(self.out_names, {self.in_name: batch})

        x_sub, max_x = _simcc_subpixel_argmax(simcc_x)
        y_sub, max_y = _simcc_subpixel_argmax(simcc_y)
        # Mean X/Y SimCC peak score (matching HEAD v0.4.0 / rtmlib threshold calibration across
        # downstream pose-capsule occlusion and thorax kinematics), while rejecting non-finite or
        # non-positive single-axis peaks so an invalid axis never fabricates a confident keypoint.
        valid_peak = np.isfinite(max_x) & np.isfinite(max_y) & (max_x > 0.0) & (max_y > 0.0)
        safe_x = np.where(valid_peak, max_x, np.float32(0.0))
        safe_y = np.where(valid_peak, max_y, np.float32(0.0))
        conf_c = np.where(
            valid_peak,
            np.clip(np.float32(0.5) * (safe_x + safe_y), np.float32(0.0), np.float32(1.0)),
            np.float32(0.0),
        ).astype(np.float32)
        out: list[tuple[tuple[float, float, float, float], float, np.ndarray, np.ndarray]] = []
        inv_w = np.float32(0.5 / float(w_in))
        inv_h = np.float32(0.5 / float(h_in))
        for i in range(n_items):
            kx = x_sub[i] * inv_w * scales[i][0] + centers[i][0] - np.float32(0.5) * scales[i][0]
            ky = y_sub[i] * inv_h * scales[i][1] + centers[i][1] - np.float32(0.5) * scales[i][1]
            xy = np.stack([kx, ky], axis=-1).astype(np.float32)
            box_f = items[i][1]
            out.append((tuple(float(v) for v in box_f), float(items[i][2]), xy, conf_c[i]))
        return out

    def estimate_rgb(
        self,
        rgb_u8: np.ndarray,
        boxes: np.ndarray,
        scores: np.ndarray,
    ) -> list[tuple[tuple[float, float, float, float], float, np.ndarray, np.ndarray]]:
        if len(boxes) == 0:
            return []
        chunk = [(rgb_u8, boxes[i], float(scores[i])) for i in range(len(boxes))]
        return self._run_chunk(chunk)

    def estimate_batch(
        self,
        frame_requests: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        *,
        batch_size: int = 8,
    ) -> list[list[tuple[tuple[float, float, float, float], float, np.ndarray, np.ndarray]]]:
        """Cross-frame mini-batched RTMPose inference over [(rgb_u8, boxes, scores), ...]."""
        per_req: list[list[tuple[tuple[float, float, float, float], float, np.ndarray, np.ndarray]]] = [
            [] for _ in range(len(frame_requests))
        ]
        flat_items: list[tuple[int, np.ndarray, np.ndarray, float]] = []
        for req_idx, (rgb_u8, boxes, scores) in enumerate(frame_requests):
            for i in range(len(boxes)):
                flat_items.append((req_idx, rgb_u8, boxes[i], float(scores[i])))
        if not flat_items:
            return per_req
        bs = max(1, int(batch_size))
        for start in range(0, len(flat_items), bs):
            sl = flat_items[start : start + bs]
            chunk_out = self._run_chunk([(fr, bx, sc) for _ridx, fr, bx, sc in sl])
            for (req_idx, _fr, _bx, _sc), pose_item in zip(sl, chunk_out):
                per_req[req_idx].append(pose_item)
        return per_req

    def close(self) -> None:
        self.sess = None
        self._batch_buf = None


class PPHumanSegRoi:
    """Person-ROI-Cropped PP-HumanSegV2-Lite FP32 (6.16 MB, 192x192, keypoint-guided CC + boundary guided filter)."""

    def __init__(
        self,
        model_path: pathlib.Path | None = None,
        *,
        model_dir: str | os.PathLike[str] | None = None,
        offline: bool = False,
        intra_threads: int | None = None,
    ) -> None:
        resolved = model_path if model_path is not None else ensure_model(
            "pphumanseg_v2_lite", model_dir=model_dir, offline=offline
        )
        self.sess: Any = _make_ort_session(resolved, intra_threads=intra_threads)
        self.in_name: str = self.sess.get_inputs()[0].name
        self.out_name: str = self.sess.get_outputs()[0].name
        self._buf_lock = threading.Lock()
        self._blob_buf: np.ndarray | None = np.empty((1, 3, 192, 192), dtype=np.float32)

    def segment_person_roi(
        self,
        rgb_u8: np.ndarray,
        bbox_xyxy: tuple[float, float, float, float],
        *,
        kpts_xy: np.ndarray | None = None,
        kpts_conf: np.ndarray | None = None,
    ) -> AlphaROI:
        """Run PP-HumanSegV2-Lite inside a 1.45x padded person box, returning native 192x192 AlphaROI."""
        h, w = rgb_u8.shape[:2]
        bx0, by0, bx1, by1 = bbox_xyxy
        bw = max(32.0, float(bx1 - bx0))
        bh = max(32.0, float(by1 - by0))
        cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
        pad_w = max(bw * 1.45, bh * 0.65)
        pad_h = bh * 1.25
        x0 = max(0, int(round(cx - 0.5 * pad_w)))
        x1 = min(w, int(round(cx + 0.5 * pad_w)))
        y0 = max(0, int(round(cy - 0.5 * pad_h)))
        y1 = min(h, int(round(cy + 0.5 * pad_h)))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return AlphaROI(x0=0, y0=0, x1=max(1, w), y1=max(1, h), mask_f32=np.zeros((192, 192), dtype=np.float32))

        crop = rgb_u8[y0:y1, x0:x1]
        interp = cv2.INTER_AREA if (crop.shape[1] > 192 or crop.shape[0] > 192) else cv2.INTER_LINEAR
        rz = cv2.resize(crop, (192, 192), interpolation=interp)
        im = _SEG_LUT[rz]

        lock = getattr(self, "_buf_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._buf_lock = lock
        with lock:
            buf = getattr(self, "_blob_buf", None)
            if buf is None or buf.shape != (1, 3, 192, 192):
                buf = np.empty((1, 3, 192, 192), dtype=np.float32)
                self._blob_buf = buf
            buf[0, 0] = im[:, :, 0]
            buf[0, 1] = im[:, :, 1]
            buf[0, 2] = im[:, :, 2]
            y = self.sess.run([self.out_name], {self.in_name: buf})[0][0]
        a192 = np.clip(y[1], 0.0, 1.0).astype(np.float32)

        # Keep 8-connected components containing person center and confident upper-body keypoints (0..12)
        bin_m = (a192 >= 0.5).astype(np.uint8)
        n_cc, labels = cv2.connectedComponents(bin_m, connectivity=8)
        if n_cc > 2:
            keep_labels: set[int] = set()
            roi_w = max(x1 - x0, 1)
            roi_h = max(y1 - y0, 1)
            px_c = int(np.clip(round((cx - x0) / roi_w * 192.0), 0, 191))
            py_c = int(np.clip(round((cy - y0) / roi_h * 192.0), 0, 191))
            lbl_c = int(labels[py_c, px_c])
            if lbl_c == 0:
                sub_l = labels[max(0, py_c - 24) : min(192, py_c + 24), max(0, px_c - 24) : min(192, px_c + 24)]
                nz = sub_l[sub_l > 0]
                lbl_c = int(np.argmax(np.bincount(nz))) if nz.size > 0 else 0
            if lbl_c > 0:
                keep_labels.add(lbl_c)
            if kpts_xy is not None and kpts_conf is not None:
                n_kp = min(13, int(len(kpts_conf)), int(kpts_xy.shape[0]))
                for k in range(n_kp):
                    if float(kpts_conf[k]) >= 0.30:
                        kx, ky = float(kpts_xy[k, 0]), float(kpts_xy[k, 1])
                        if x0 <= kx < x1 and y0 <= ky < y1:
                            pkx = int(np.clip(round((kx - x0) / roi_w * 192.0), 0, 191))
                            pky = int(np.clip(round((ky - y0) / roi_h * 192.0), 0, 191))
                            klbl = int(labels[pky, pkx])
                            if klbl > 0:
                                keep_labels.add(klbl)
            if keep_labels:
                if len(keep_labels) == 1:
                    only_lbl = next(iter(keep_labels))
                    keep_bin = (labels == only_lbl).astype(np.uint8)
                else:
                    keep_bin = np.isin(labels, list(keep_labels)).astype(np.uint8)
                keep_cc = cv2.dilate(keep_bin, _CC_DILATE_5X5)
                a192[keep_cc == 0] = 0.0

        # Boundary-band pure-OpenCV Fast Guided Filter strictly on the (0.05, 0.95) transition band
        # (never dilating into zero-alpha background, preventing skin-to-wall ghost halos).
        trans = (a192 > 0.05) & (a192 < 0.95)
        if bool(np.any(trans)) and bool(np.all(np.isfinite(a192))):
            guide = cv2.cvtColor(rz, cv2.COLOR_RGB2GRAY).astype(np.float32) * np.float32(1.0 / 255.0)
            q = _guided_filter_gray(guide, a192, radius=2, eps=1e-3)
            a192[trans] = q[trans]

        return AlphaROI(x0=x0, y0=y0, x1=x1, y1=y1, mask_f32=a192)

    def close(self) -> None:
        self.sess = None
        self._blob_buf = None


def segment_person_roi(
    img_rgb: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
    *,
    model_dir: str | os.PathLike[str] | None = None,
    offline: bool = False,
    intra_threads: int | None = None,
    kpts_xy: np.ndarray | None = None,
    kpts_conf: np.ndarray | None = None,
) -> AlphaROI:
    """One-shot Person-ROI PP-HumanSegV2-Lite segmentation helper (immediately closes ORT session)."""
    u8 = (
        np.ascontiguousarray(img_rgb[..., :3])
        if img_rgb.dtype == np.uint8
        else np.clip(np.rint(np.clip(img_rgb[..., :3], 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    )
    seg = PPHumanSegRoi(model_dir=model_dir, offline=offline, intra_threads=intra_threads)
    try:
        return seg.segment_person_roi(u8, bbox_xyxy, kpts_xy=kpts_xy, kpts_conf=kpts_conf)
    finally:
        seg.close()
        trim_process_heap()


class OnnxCpuBackend:
    """Pure-CPU ONNX perception backend: YOLOX-nano + RTMPose-s + optional Person-ROI PP-HumanSegV2-Lite."""

    def __init__(
        self,
        *,
        model_dir: str | os.PathLike[str] | None = None,
        offline: bool = False,
        score_thr: float = 0.45,
        intra_threads: int | None = None,
        load_segmentation: bool = True,
    ) -> None:
        self._model_dir = model_dir
        self._offline = offline
        self._score_thr = float(score_thr)
        self._intra_threads = intra_threads

        det_path = ensure_model("yolox_nano_humanart", model_dir=model_dir, offline=offline)
        pose_path = ensure_model("rtmpose_s_body7", model_dir=model_dir, offline=offline)
        self._det: YoloxNanoDetector | None = YoloxNanoDetector(
            det_path, input_hw=(416, 416), score_thr=self._score_thr, intra_threads=intra_threads
        )
        self._pose: RtmPoseSEstimator | None = RtmPoseSEstimator(pose_path, intra_threads=intra_threads)
        self._seg: PPHumanSegRoi | None = None
        self._seg_lock = threading.Lock()
        self._closed = False
        if load_segmentation:
            seg_path = ensure_model("pphumanseg_v2_lite", model_dir=model_dir, offline=offline)
            self._seg = PPHumanSegRoi(seg_path, intra_threads=intra_threads)

    def _ensure_seg(self) -> PPHumanSegRoi:
        seg = self._seg
        if seg is not None:
            return seg
        with self._seg_lock:
            if self._closed:
                raise RuntimeError("OnnxCpuBackend has been closed.")
            if self._seg is None:
                seg_path = ensure_model("pphumanseg_v2_lite", model_dir=self._model_dir, offline=self._offline)
                self._seg = PPHumanSegRoi(seg_path, intra_threads=self._intra_threads)
            return self._seg

    def segment_person_roi(
        self,
        rgb_u8: np.ndarray,
        bbox_xyxy: tuple[float, float, float, float],
        *,
        kpts_xy: np.ndarray | None = None,
        kpts_conf: np.ndarray | None = None,
    ) -> AlphaROI:
        seg = self._ensure_seg()
        if (kpts_xy is not None or kpts_conf is not None) and _accepts_kpts_kwargs(seg.segment_person_roi):
            return seg.segment_person_roi(rgb_u8, bbox_xyxy, kpts_xy=kpts_xy, kpts_conf=kpts_conf)
        return seg.segment_person_roi(rgb_u8, bbox_xyxy)

    def perceive_shot(
        self,
        frames_u8_rgb: np.ndarray,
        *,
        run_segmentation: bool = True,
        external_person_mask: np.ndarray | None = None,
    ) -> list[FramePerception]:
        if self._closed or self._det is None or self._pose is None:
            raise RuntimeError("OnnxCpuBackend has been closed.")
        n = int(frames_u8_rgb.shape[0])
        if n == 0:
            return []
        use_onnx_seg = bool(run_segmentation and external_person_mask is None)
        seg = self._ensure_seg() if use_onnx_seg else None
        seg_accepts_kpts = _accepts_kpts_kwargs(seg.segment_person_roi) if seg is not None else False

        # Step 1: Identify true held/duplicate frames.
        # Use 64x64 grayscale MAD < 0.6 strictly as a cheap pre-filter; when it passes, confirm
        # against BOTH prev_frame and ref_frame (last actually-detected frame) using full-res
        # changed-pixel fraction (< 0.05%) and overlapping fixed-pixel 16x16 boxFilter local MAD (< 0.5).
        is_singleton_mask = bool(
            external_person_mask is not None
            and external_person_mask.ndim == 3
            and external_person_mask.strides[0] == 0
        )
        unique_ts: list[int] = [0]
        src_for_frame: list[int] = [0] * n
        ref_t = 0
        ref_thumb = _frame_gray_thumb(frames_u8_rgb[0])
        prev_thumb = ref_thumb
        for t in range(1, n):
            cur_frame = frames_u8_rgb[t]
            thumb = _frame_gray_thumb(cur_frame)
            thumb_close = float(cv2.absdiff(thumb, ref_thumb).mean()) < _HELD_THUMB_MAD_THR
            if thumb_close and (t - 1) != ref_t:
                thumb_close = float(cv2.absdiff(thumb, prev_thumb).mean()) < _HELD_THUMB_MAD_THR
            if thumb_close:
                if external_person_mask is None or is_singleton_mask:
                    mask_same = True
                else:
                    mask_same = bool(np.array_equal(external_person_mask[t], external_person_mask[ref_t]))
                if mask_same:
                    held_ok = _is_true_held_pair(cur_frame, frames_u8_rgb[ref_t])
                    if held_ok and (t - 1) != ref_t:
                        held_ok = _is_true_held_pair(cur_frame, frames_u8_rgb[t - 1])
                    if held_ok:
                        src_for_frame[t] = ref_t
                        prev_thumb = thumb
                        continue
            unique_ts.append(t)
            src_for_frame[t] = t
            ref_t = t
            ref_thumb = thumb
            prev_thumb = thumb

        # Step 2: YOLOX person detection on unique frames
        frame_requests: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for t in unique_ts:
            frame = frames_u8_rgb[t]
            boxes, scores = self._det.detect_rgb(frame)
            frame_requests.append((frame, boxes, scores))

        # Step 3: Cross-frame mini-batched RTMPose-s inference
        if hasattr(self._pose, "estimate_batch"):
            batched_poses = self._pose.estimate_batch(frame_requests, batch_size=8)
        else:
            batched_poses = [self._pose.estimate_rgb(fr, b, s) for fr, b, s in frame_requests]

        # Step 4: Post-RTMPose Pose-NMS + ROI segmentation on unique frames
        unique_fps: dict[int, FramePerception] = {}
        for req_idx, t in enumerate(unique_ts):
            frame = frames_u8_rgb[t]
            pose_items = _pose_nms_items(batched_poses[req_idx])
            people: list[PersonPerception] = []
            for bbox, det_score, xy, cf in pose_items:
                matte: AlphaROI | None = None
                if external_person_mask is not None:
                    matte = person_matte_from_full_mask(
                        external_person_mask[t],
                        bbox,
                        is_external=True,
                        preserve_native_res=True,
                    )
                elif seg is not None:
                    if seg_accepts_kpts:
                        matte = seg.segment_person_roi(frame, bbox, kpts_xy=xy, kpts_conf=cf)
                    else:
                        matte = seg.segment_person_roi(frame, bbox)
                people.append(
                    PersonPerception(
                        bbox_xyxy=bbox,
                        det_score=det_score,
                        kpts_xy=xy,
                        kpts_conf=cf,
                        person_matte=matte,
                        source="onnx_yolox_rtmpose",
                        has_torso_anchor=True,
                    )
                )
            unique_fps[t] = FramePerception(frame_idx=t, people=people)

        # Step 5: Assemble full shot, deep-copying mutable NumPy arrays on held frames
        results: list[FramePerception] = []
        for t in range(n):
            src_t = src_for_frame[t]
            if src_t == t:
                results.append(unique_fps[t])
            else:
                ref_fp = unique_fps[src_t]
                results.append(
                    FramePerception(
                        frame_idx=t,
                        people=[_clone_person_perception(p) for p in ref_fp.people],
                        bg_alpha_override=_clone_alpha_roi(ref_fp.bg_alpha_override),
                    )
                )
        return results

    def close(self) -> None:
        had_session = False
        with self._seg_lock:
            self._closed = True
            if self._det is not None:
                self._det.close()
                self._det = None
                had_session = True
            if self._pose is not None:
                self._pose.close()
                self._pose = None
                had_session = True
            if self._seg is not None:
                self._seg.close()
                self._seg = None
                had_session = True
        if had_session:
            trim_process_heap()
