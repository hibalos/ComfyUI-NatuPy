"""Pure-CPU ONNX Runtime perception backend: YOLOX-nano + RTMPose-s + Person-ROI PP-HumanSegV2-Lite FP32."""

from __future__ import annotations

import ctypes
import gc
import os
import pathlib
import sys
import threading
from typing import Any

import cv2
import numpy as np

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


def trim_process_heap() -> None:
    """Release freed Python objects and glibc arena pages back to the OS on Linux (safe no-op elsewhere)."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def _default_intra_threads() -> int:
    return min(4, max(1, (os.cpu_count() or 4) // 2))


def _make_ort_session(model_path: pathlib.Path, intra_threads: int | None = None) -> Any:
    import onnxruntime as ort  # Lazy import so zero-DL external passthrough NEVER imports onnxruntime!

    so = ort.SessionOptions()
    so.intra_op_num_threads = int(intra_threads) if intra_threads is not None else _default_intra_threads()
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    return ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])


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
        self.input_hw = input_hw
        self.score_thr = float(score_thr)

    def detect_rgb(self, rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        ih, iw = self.input_hw
        ratio = min(ih / float(h), iw / float(w))
        nw, nh = max(1, int(round(w * ratio))), max(1, int(round(h * ratio)))
        rz = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        pad = np.full((ih, iw, 3), 114, dtype=np.uint8)
        pad[:nh, :nw] = rz
        blob = np.ascontiguousarray(pad.transpose(2, 0, 1)[None], dtype=np.float32)
        dets, labels = self.sess.run(self.out_names, {self.in_name: blob})
        boxes = dets[0, :, :4] / ratio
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


class RtmPoseSEstimator:
    """RTMPose-s Body7 SimCC ONNX pose estimator (192x256 WH, RGB ImageNet norm, padding=1.25)."""

    def __init__(self, model_path: pathlib.Path, *, intra_threads: int | None = None) -> None:
        self.sess: Any = _make_ort_session(model_path, intra_threads=intra_threads)
        self.in_name: str = self.sess.get_inputs()[0].name
        self.out_names: list[str] = [o.name for o in self.sess.get_outputs()]
        self.in_wh = (192, 256)

    def estimate_rgb(
        self,
        rgb_u8: np.ndarray,
        boxes: np.ndarray,
        scores: np.ndarray,
    ) -> list[tuple[tuple[float, float, float, float], float, np.ndarray, np.ndarray]]:
        if len(boxes) == 0:
            return []
        w_in, h_in = self.in_wh
        aspect = w_in / float(h_in)
        crops: list[np.ndarray] = []
        centers: list[np.ndarray] = []
        scales: list[np.ndarray] = []
        for box in boxes:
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
            crop = (crop - _RTMPOSE_MEAN) / _RTMPOSE_STD
            crops.append(crop.transpose(2, 0, 1))
            centers.append(center)
            scales.append(scale)
        batch = np.ascontiguousarray(np.stack(crops, axis=0), dtype=np.float32)
        simcc_x, simcc_y = self.sess.run(self.out_names, {self.in_name: batch})
        x_idx = np.argmax(simcc_x, axis=2)
        y_idx = np.argmax(simcc_y, axis=2)
        conf_c = np.clip(0.5 * (np.max(simcc_x, axis=2) + np.max(simcc_y, axis=2)), 0.0, 1.0).astype(np.float32)
        out: list[tuple[tuple[float, float, float, float], float, np.ndarray, np.ndarray]] = []
        for i in range(len(crops)):
            kx = (x_idx[i].astype(np.float32) / 2.0) / float(w_in) * scales[i][0] + centers[i][0] - 0.5 * scales[i][0]
            ky = (y_idx[i].astype(np.float32) / 2.0) / float(h_in) * scales[i][1] + centers[i][1] - 0.5 * scales[i][1]
            xy = np.stack([kx, ky], axis=-1).astype(np.float32)
            out.append((tuple(float(v) for v in boxes[i]), float(scores[i]), xy, conf_c[i]))
        return out

    def close(self) -> None:
        self.sess = None


class PPHumanSegRoi:
    """Person-ROI-Cropped PP-HumanSegV2-Lite FP32 (6.16 MB, 192x192, center CC isolation)."""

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

    def segment_person_roi(
        self,
        rgb_u8: np.ndarray,
        bbox_xyxy: tuple[float, float, float, float],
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
        im = cv2.resize(crop, (192, 192), interpolation=cv2.INTER_LINEAR).astype(np.float32) * np.float32(1.0 / 255.0)
        im = (im - np.float32(0.5)) / np.float32(0.5)
        blob = np.ascontiguousarray(im.transpose(2, 0, 1)[None], dtype=np.float32)
        y = self.sess.run([self.out_name], {self.in_name: blob})[0][0]
        a192 = np.clip(y[1], 0.0, 1.0).astype(np.float32)

        # Keep connected component containing person center (eliminates stray corner / neon-sign blobs)
        bin_m = (a192 >= 0.5).astype(np.uint8)
        n_cc, labels = cv2.connectedComponents(bin_m, connectivity=4)
        if n_cc > 2:
            px_c = int(np.clip(round((cx - x0) / max(x1 - x0, 1) * 192.0), 0, 191))
            py_c = int(np.clip(round((cy - y0) / max(y1 - y0, 1) * 192.0), 0, 191))
            lbl_c = int(labels[py_c, px_c])
            if lbl_c == 0:
                sub_l = labels[max(0, py_c - 24) : min(192, py_c + 24), max(0, px_c - 24) : min(192, px_c + 24)]
                nz = sub_l[sub_l > 0]
                lbl_c = int(np.argmax(np.bincount(nz))) if nz.size > 0 else 0
            if lbl_c > 0:
                keep_cc = cv2.dilate((labels == lbl_c).astype(np.uint8), _CC_DILATE_5X5)
                a192 = a192 * keep_cc.astype(np.float32)

        return AlphaROI(x0=x0, y0=y0, x1=x1, y1=y1, mask_f32=a192)

    def close(self) -> None:
        self.sess = None


def segment_person_roi(
    img_rgb: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
    *,
    model_dir: str | os.PathLike[str] | None = None,
    offline: bool = False,
    intra_threads: int | None = None,
) -> AlphaROI:
    """One-shot Person-ROI PP-HumanSegV2-Lite segmentation helper (immediately closes ORT session)."""
    u8 = (
        np.ascontiguousarray(img_rgb[..., :3])
        if img_rgb.dtype == np.uint8
        else np.clip(np.rint(np.clip(img_rgb[..., :3], 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    )
    seg = PPHumanSegRoi(model_dir=model_dir, offline=offline, intra_threads=intra_threads)
    try:
        return seg.segment_person_roi(u8, bbox_xyxy)
    finally:
        seg.close()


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

    def segment_person_roi(self, rgb_u8: np.ndarray, bbox_xyxy: tuple[float, float, float, float]) -> AlphaROI:
        return self._ensure_seg().segment_person_roi(rgb_u8, bbox_xyxy)

    def perceive_shot(
        self,
        frames_u8_rgb: np.ndarray,
        *,
        run_segmentation: bool = True,
        external_person_mask: np.ndarray | None = None,
    ) -> list[FramePerception]:
        assert self._det is not None and self._pose is not None, "OnnxCpuBackend has been closed."
        n = int(frames_u8_rgb.shape[0])
        use_onnx_seg = bool(run_segmentation and external_person_mask is None)
        seg = self._ensure_seg() if use_onnx_seg else None

        results: list[FramePerception] = []
        for t in range(n):
            frame = frames_u8_rgb[t]
            boxes, scores = self._det.detect_rgb(frame)
            pose_items = self._pose.estimate_rgb(frame, boxes, scores)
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
            results.append(FramePerception(frame_idx=t, people=people))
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
