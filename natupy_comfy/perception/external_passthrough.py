"""First-class zero-download external pose & mask passthrough backend (ZERO onnxruntime import!)."""

from __future__ import annotations

import json
import math
import threading
from typing import Any, Callable

import numpy as np

from .protocol import (
    AlphaROI,
    FramePerception,
    PersonPerception,
    person_matte_from_full_mask,
)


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


def _map_external_keypoints_to_coco17(
    kp: list[float],
    width: int,
    height: int,
    canvas_w: float,
) -> tuple[np.ndarray, np.ndarray, bool, str]:
    """Convert COCO-17, OpenPose-18, Body-25, or WholeBody-133 flat (x,y,c) list into canonical COCO-17.

    Returns (kpts_xy[17,2], kpts_conf[17], has_torso_anchor, layout_name).
    """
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

    def _pt(idx: int) -> tuple[float, float, float]:
        if 3 * idx + 2 >= len(kp):
            return (0.0, 0.0, 0.0)
        x, y, c = kp[3 * idx], kp[3 * idx + 1], kp[3 * idx + 2]
        if is_norm:
            return (x * width, y * height, c)
        return (x, y, c)

    xy = np.zeros((17, 2), dtype=np.float32)
    cf = np.zeros(17, dtype=np.float32)

    def _set(dst: int, pt: tuple[float, float, float]) -> None:
        xy[dst, 0] = float(pt[0])
        xy[dst, 1] = float(pt[1])
        cf[dst] = float(max(0.0, min(1.0, pt[2])))

    if n_pts == 17:
        # Native COCO-17 layout
        layout = "coco17"
        for i in range(17):
            _set(i, _pt(i))
        has_torso = max(float(cf[5]), float(cf[6])) >= 0.15
    elif n_pts >= 133:
        # COCO-WholeBody-133: first 17 keypoints are exact COCO-17 body keypoints
        layout = "wholebody133"
        for i in range(17):
            _set(i, _pt(i))
        has_torso = max(float(cf[5]), float(cf[6])) >= 0.15
    elif n_pts >= 25:
        # OpenPose BODY_25 -> COCO-17
        layout = "body25"
        mapping = {
            0: 0,   # nose
            1: 16,  # l_eye
            2: 15,  # r_eye
            3: 18,  # l_ear
            4: 17,  # r_ear
            5: 5,   # l_sh
            6: 2,   # r_sh
            7: 6,   # l_elb
            8: 3,   # r_elb
            9: 7,   # l_wri
            10: 4,  # r_wri
            11: 12, # l_hip
            12: 9,  # r_hip
            13: 13, # l_knee
            14: 10, # r_knee
            15: 14, # l_ank
            16: 11, # r_ank
        }
        for dst, src in mapping.items():
            _set(dst, _pt(src))
        neck = _pt(1)
        mid_hip = _pt(8)
        # If shoulders missing but neck present, seed shoulders symmetrically only as anchor fallback
        has_torso = (neck[2] >= 0.15) or (max(float(cf[5]), float(cf[6])) >= 0.15)
        if neck[2] >= 0.15 and float(cf[5]) < 0.15 and float(cf[6]) < 0.15:
            _set(5, neck)
            _set(6, neck)
        if mid_hip[2] >= 0.15 and float(cf[11]) < 0.15 and float(cf[12]) < 0.15:
            _set(11, mid_hip)
            _set(12, mid_hip)
    else:
        # OpenPose COCO-18 -> COCO-17 (index 1 is neck)
        layout = "openpose18"
        mapping18 = {
            0: 0,   # nose
            1: 15,  # l_eye
            2: 14,  # r_eye
            3: 17,  # l_ear
            4: 16,  # r_ear
            5: 5,   # l_sh
            6: 2,   # r_sh
            7: 6,   # l_elb
            8: 3,   # r_elb
            9: 7,   # l_wri
            10: 4,  # r_wri
            11: 11, # l_hip
            12: 8,  # r_hip
            13: 12, # l_knee
            14: 9,  # r_knee
            15: 13, # l_ank
            16: 10, # r_ank
        }
        for dst, src in mapping18.items():
            _set(dst, _pt(src))
        neck = _pt(1)
        has_torso = (neck[2] >= 0.15) or (max(float(cf[5]), float(cf[6])) >= 0.15)
        if neck[2] >= 0.15 and float(cf[5]) < 0.15 and float(cf[6]) < 0.15:
            _set(5, neck)
            _set(6, neck)

    return (xy, cf, has_torso, layout)


def parse_single_pose_frame_coco17(
    frame_obj: dict[str, Any],
    width: int,
    height: int,
) -> tuple[list[PersonPerception], str | None]:
    """Parse one OpenPose/DWPose/COCO-17/Body-25/WholeBody-133 frame dict into PersonPerception list."""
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

    sx = width / max(canvas_w, 1.0)
    sy = height / max(canvas_h, 1.0)

    out: list[PersonPerception] = []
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

        # Normalize pixel scaling for non-normalized coords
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
        if not is_norm and (abs(sx - 1.0) > 1e-6 or abs(sy - 1.0) > 1e-6):
            kp_scaled = list(kp)
            for i in range(n_pts):
                kp_scaled[3 * i] *= sx
                kp_scaled[3 * i + 1] *= sy
        else:
            kp_scaled = kp

        xy, cf, has_torso, _ = _map_external_keypoints_to_coco17(kp_scaled, width, height, canvas_w)

        if not has_torso:
            face_idxs = [0, 1, 2, 3, 4]
            face_pts = [(float(xy[i, 0]), float(xy[i, 1]), float(cf[i])) for i in face_idxs if cf[i] >= 0.25]
            all_conf = [(float(xy[i, 0]), float(xy[i, 1]), float(cf[i])) for i in range(17) if cf[i] >= 0.25]
            if len(face_pts) >= 2 or float(cf[0]) >= 0.45 or len(all_conf) >= 3:
                ref = face_pts if face_pts else all_conf
                xs_p = [q[0] for q in ref]
                ys_p = [q[1] for q in ref]
                ppm_p = float(np.clip(height / 620.0, 0.25, 3.0))
                pad_x = 90.0 * ppm_p
                pad_y = 60.0 * ppm_p
                bbox_p = (
                    float(max(0.0, min(xs_p) - pad_x)),
                    float(max(0.0, min(ys_p) - pad_y)),
                    float(min(float(width), max(xs_p) + pad_x)),
                    float(min(float(height), max(ys_p) + pad_y)),
                )
                conf_p = float(np.mean([q[2] for q in ref]))
                out.append(
                    PersonPerception(
                        bbox_xyxy=bbox_p,
                        det_score=min(1.0, max(0.25, conf_p)),
                        kpts_xy=xy,
                        kpts_conf=cf,
                        person_matte=None,
                        source="openpose_partial",
                        has_torso_anchor=False,
                    )
                )
            continue

        valid_mask = cf >= 0.15
        xs = xy[valid_mask, 0]
        ys = xy[valid_mask, 1]
        ppm_est = float(np.clip(height / 620.0, 0.25, 3.0))
        if cf[5] >= 0.15 and cf[6] >= 0.15 and (cf[11] >= 0.15 or cf[12] >= 0.15):
            sh_y = 0.5 * (float(xy[5, 1]) + float(xy[6, 1]))
            hip_ys = [float(xy[k, 1]) for k in (11, 12) if cf[k] >= 0.15]
            spine = float(np.mean(hip_ys)) - sh_y
            if spine > 25.0:
                ppm_est = float(np.clip(spine / 440.0, 0.20, 4.0))
        pad_x = 95.0 * ppm_est
        pad_y = 65.0 * ppm_est
        bbox = (
            float(max(0.0, float(xs.min()) - pad_x)),
            float(max(0.0, float(ys.min()) - pad_y)),
            float(min(float(width), float(xs.max()) + pad_x)),
            float(min(float(height), float(ys.max()) + pad_y)),
        )
        sh_confs = [float(cf[k]) for k in (5, 6) if cf[k] >= 0.15]
        det_score = float(np.mean(sh_confs)) if sh_confs else 0.5
        out.append(
            PersonPerception(
                bbox_xyxy=bbox,
                det_score=min(1.0, max(0.30, det_score)),
                kpts_xy=xy,
                kpts_conf=cf,
                person_matte=None,
                source="openpose_keypoints",
                has_torso_anchor=True,
            )
        )
    return (out, None)


def extract_pose_per_frame_coco17(
    pose_keypoints: Any,
    pose_keypoints_json: str,
    b: int,
    width: int,
    height: int,
) -> tuple[bool, bool, list[list[PersonPerception]], str | None]:
    """Return (pose_was_provided, is_per_frame_list, per_frame_people, error_reason_or_None)."""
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

    per_frame: list[list[PersonPerception]] = [[] for _ in range(b)]
    if isinstance(raw, dict):
        ppl, err = parse_single_pose_frame_coco17(raw, width, height)
        if err is not None:
            return (True, False, [], err)
        if b > 0:
            per_frame[0] = ppl
        return (True, False, per_frame, None)

    if isinstance(raw, list):
        if len(raw) == 0:
            return (True, False, per_frame, None)
        if len(raw) == 1:
            if not isinstance(raw[0], dict):
                return (True, False, [], "SKIPPED_MALFORMED_POSE_JSON: frame entry must be an object.")
            ppl, err = parse_single_pose_frame_coco17(raw[0], width, height)
            if err is not None:
                return (True, False, [], err)
            if b > 0:
                per_frame[0] = ppl
            return (True, False, per_frame, None)
        for t in range(min(b, len(raw))):
            item = raw[t]
            if not isinstance(item, dict):
                return (True, True, [], f"SKIPPED_MALFORMED_POSE_JSON: frame {t} entry must be an object.")
            ppl, err = parse_single_pose_frame_coco17(item, width, height)
            if err is not None:
                return (True, True, [], err)
            per_frame[t] = ppl
        return (True, True, per_frame, None)

    return (True, False, [], "SKIPPED_MALFORMED_POSE_JSON: expected dict or list of frame dicts.")


class ExternalPassthroughBackend:
    """Zero-download passthrough for ComfyUI POSE_KEYPOINT + optional external MASK.

    - NEVER imports `onnxruntime` and NEVER downloads YOLOX or RTMPose.
    - When `external_person_mask` is supplied (or `run_segmentation=False` / `bg_lock_mode in ("off", "external_only")`),
      performs ZERO ONNX imports and ZERO model downloads end-to-end.
    - Only when `run_segmentation=True` AND `external_person_mask is None` AND `bg_lock_mode == "auto"`
      does it lazily load ONLY PP-HumanSegV2-Lite (6.16 MB) via `seg_factory`.
    """

    def __init__(
        self,
        shot_people: list[list[PersonPerception]],
        *,
        bg_lock_mode: str = "auto",
        seg_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._shot_people = shot_people
        self._bg_lock_mode = bg_lock_mode
        self._seg_factory = seg_factory
        self._seg_fn: Any = None
        self._seg_lock = threading.Lock()

    def _get_seg(self) -> Any:
        seg = self._seg_fn
        if seg is not None:
            return seg
        with self._seg_lock:
            if self._seg_fn is None:
                if self._seg_factory is not None:
                    self._seg_fn = self._seg_factory()
                else:
                    from .onnx_cpu import PPHumanSegRoi

                    self._seg_fn = PPHumanSegRoi()
            return self._seg_fn

    def perceive_shot(
        self,
        frames_u8_rgb: np.ndarray,
        *,
        run_segmentation: bool = True,
        external_person_mask: np.ndarray | None = None,
    ) -> list[FramePerception]:
        n = int(frames_u8_rgb.shape[0])
        need_onnx_seg = (
            bool(run_segmentation)
            and external_person_mask is None
            and self._bg_lock_mode == "auto"
        )
        out: list[FramePerception] = []
        for t in range(n):
            raw_people = self._shot_people[t] if t < len(self._shot_people) else []
            people_out: list[PersonPerception] = []
            for p in raw_people:
                matte: AlphaROI | None = p.person_matte
                if matte is None and external_person_mask is not None and p.has_torso_anchor:
                    matte = person_matte_from_full_mask(
                        external_person_mask[t],
                        p.bbox_xyxy,
                        is_external=True,
                        preserve_native_res=True,
                    )
                elif matte is None and need_onnx_seg and p.has_torso_anchor:
                    seg = self._get_seg()
                    matte = seg.segment_person_roi(frames_u8_rgb[t], p.bbox_xyxy)
                people_out.append(
                    PersonPerception(
                        bbox_xyxy=p.bbox_xyxy,
                        det_score=p.det_score,
                        kpts_xy=p.kpts_xy,
                        kpts_conf=p.kpts_conf,
                        person_matte=matte,
                        source=p.source,
                        has_torso_anchor=p.has_torso_anchor,
                    )
                )
            out.append(FramePerception(frame_idx=t, people=people_out))
        return out

    def close(self) -> None:
        with self._seg_lock:
            if self._seg_fn is not None:
                close_fn = getattr(self._seg_fn, "close", None)
                if callable(close_fn):
                    close_fn()
                self._seg_fn = None
