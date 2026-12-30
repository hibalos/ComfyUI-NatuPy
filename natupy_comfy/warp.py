"""Prompt-preserving 2D TPS physics warp engine for ComfyUI-NatuPy (Video Self-Refine & Still Canvas)."""

from __future__ import annotations

import json
import math
import pathlib
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator

from .physics import (
    MOVING_CONTROL_POINTS,
    MotionSimulationResult,
    simulate_from_thorax_track,
)


@dataclass
class SubjectDetection:
    """Detected upper-body geometry for thorax tracking and bust TPS warping."""

    detected: bool
    method: str
    reason: str
    view_angle: str  # "side_right" | "side_left" | "front"
    chest_xy: tuple[float, float]  # N3 apex (side view) or chest midline (front view) in px
    px_per_mm: float
    thorax_track_roi: tuple[int, int, int, int]  # (x0, y0, x1, y1)
    chest_tilt_deg: float = -10.0
    confidence: float = 0.0


@dataclass
class WarpResult:
    """Output of video self-refine or still-image canvas warping."""

    images_rgb: np.ndarray  # (B, H, W, 3) float32 in [0, 1]
    bust_mask: np.ndarray  # (B, H, W) float32 in [0, 1]
    debug_rgb: np.ndarray  # (B, H, W, 3) float32 in [0, 1]
    applied: bool
    reason: str
    telemetry: dict[str, Any]
    sim: MotionSimulationResult | None = None

    def to_telemetry_json(self) -> str:
        return json.dumps(self.telemetry, indent=2, ensure_ascii=False)


def _find_haarcascade_dir() -> pathlib.Path | None:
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


def _parse_openpose_keypoints(pose_json: str, width: int, height: int) -> SubjectDetection | None:
    """Parse standard OpenPose / DWPose POSE_KEYPOINT JSON (COCO-18 or BODY_25)."""
    if not pose_json or not pose_json.strip():
        return None
    try:
        data = json.loads(pose_json)
    except json.JSONDecodeError:
        return None

    # Accept single frame dict or list of frame dicts
    frame_obj = data[0] if isinstance(data, list) and data else data
    if not isinstance(frame_obj, dict):
        return None
    people = frame_obj.get("people", [])
    if not people:
        return SubjectDetection(
            detected=False,
            method="openpose_json",
            reason="SKIPPED_NO_POSE_DETECTED: pose_keypoints_json contains 0 people.",
            view_angle="front",
            chest_xy=(width * 0.5, height * 0.6),
            px_per_mm=0.8,
            thorax_track_roi=(0, 0, width, height),
            confidence=0.0,
        )

    kp = people[0].get("pose_keypoints_2d", [])
    if len(kp) < 36:  # need at least COCO-12
        return SubjectDetection(
            detected=False,
            method="openpose_json",
            reason="SKIPPED_INCOMPLETE_POSE: fewer than 12 keypoints.",
            view_angle="front",
            chest_xy=(width * 0.5, height * 0.6),
            px_per_mm=0.8,
            thorax_track_roi=(0, 0, width, height),
            confidence=0.0,
        )

    canvas_w = float(frame_obj.get("canvas_width", width) or width)
    canvas_h = float(frame_obj.get("canvas_height", height) or height)
    sx, sy = width / max(canvas_w, 1.0), height / max(canvas_h, 1.0)

    def get_pt(idx: int) -> tuple[float, float, float]:
        x, y, c = float(kp[3 * idx]), float(kp[3 * idx + 1]), float(kp[3 * idx + 2])
        # Support normalized [0..1] or pixel coordinates
        if 0.0 <= x <= 1.05 and 0.0 <= y <= 1.05 and canvas_w > 2:
            x *= width
            y *= height
        else:
            x *= sx
            y *= sy
        return x, y, c

    nose = get_pt(0)
    neck = get_pt(1)
    r_sh = get_pt(2)
    l_sh = get_pt(5)
    # BODY_25 uses 8=MidHip, 9=RHip, 12=LHip; COCO-18 uses 8=RHip, 11=LHip
    is_body25 = len(kp) >= 75
    r_hip = get_pt(9 if is_body25 else 8)
    l_hip = get_pt(12 if is_body25 else 11)

    if neck[2] < 0.15 and max(r_sh[2], l_sh[2]) < 0.15:
        return SubjectDetection(
            detected=False,
            method="openpose_json",
            reason="SKIPPED_NO_UPPER_BODY_KEYPOINTS: neck and shoulders low confidence.",
            view_angle="front",
            chest_xy=(width * 0.5, height * 0.6),
            px_per_mm=0.8,
            thorax_track_roi=(0, 0, width, height),
            confidence=0.0,
        )

    nx = neck[0] if neck[2] >= 0.15 else 0.5 * (r_sh[0] + l_sh[0])
    ny = neck[1] if neck[2] >= 0.15 else 0.5 * (r_sh[1] + l_sh[1])

    sh_span = abs(l_sh[0] - r_sh[0]) if (l_sh[2] >= 0.15 and r_sh[2] >= 0.15) else 0.0
    hip_ys = [p[1] for p in (r_hip, l_hip) if p[2] >= 0.15]
    torso_h = (float(np.mean(hip_ys)) - ny) if hip_ys else 0.0
    head_neck = (ny - nose[1]) if (nose[2] >= 0.15 and ny > nose[1]) else 0.0

    # Estimate scale (px per mm) using anthropometric averages: neck-to-hip ~460mm, nose-to-neck ~145mm, shoulder width ~340mm
    if torso_h > 40:
        px_per_mm = float(np.clip(torso_h / 460.0, 0.25, 3.0))
    elif head_neck > 20:
        px_per_mm = float(np.clip(head_neck / 145.0, 0.25, 3.0))
    elif sh_span > 40:
        px_per_mm = float(np.clip(sh_span / 340.0, 0.25, 3.0))
    else:
        px_per_mm = float(np.clip(height / 620.0, 0.35, 2.0))

    # Determine facing view_angle
    nose_dx = (nose[0] - nx) if nose[2] >= 0.15 else 0.0
    ref_len = max(torso_h, head_neck * 3.0, 120.0)
    if sh_span > 0.38 * ref_len and abs(nose_dx) < 0.22 * sh_span:
        view_angle = "front"
        chest_x = nx
        chest_y = ny + 155.0 * px_per_mm
    elif nose_dx >= 0:
        view_angle = "side_right"
        chest_x = nx + 115.0 * px_per_mm
        chest_y = ny + 160.0 * px_per_mm
    else:
        view_angle = "side_left"
        chest_x = nx - 115.0 * px_per_mm
        chest_y = ny + 160.0 * px_per_mm

    chest_x = float(np.clip(chest_x, 0.08 * width, 0.92 * width))
    chest_y = float(np.clip(chest_y, 0.15 * height, 0.92 * height))

    roi_hw = int(round(115.0 * px_per_mm))
    roi_h = int(round(165.0 * px_per_mm))
    tx0 = max(0, int(round(nx - roi_hw)))
    tx1 = min(width, int(round(nx + roi_hw)))
    ty0 = max(0, int(round(ny - roi_h * 0.85)))
    ty1 = min(height, int(round(ny + roi_h * 0.35)))

    return SubjectDetection(
        detected=True,
        method="openpose_json",
        reason=f"Detected via pose_keypoints_json (view={view_angle}, px_per_mm={px_per_mm:.2f}).",
        view_angle=view_angle,
        chest_xy=(chest_x, chest_y),
        px_per_mm=px_per_mm,
        thorax_track_roi=(tx0, ty0, max(tx0 + 32, tx1), max(ty0 + 32, ty1)),
        chest_tilt_deg=-12.0 if view_angle != "front" else 0.0,
        confidence=0.95,
    )


def _detect_via_haarcascades(frames_u8_rgb: np.ndarray, view_hint: str) -> SubjectDetection | None:
    hc_dir = _find_haarcascade_dir()
    if hc_dir is None:
        return None
    frontal = cv2.CascadeClassifier(str(hc_dir / "haarcascade_frontalface_default.xml"))
    profile_path = hc_dir / "haarcascade_profileface.xml"
    profile = cv2.CascadeClassifier(str(profile_path)) if profile_path.exists() else None

    b, h, w = frames_u8_rgb.shape[:3]
    sample_ids = np.unique(np.linspace(0, b - 1, min(b, 8), dtype=int))
    dets: list[tuple[str, float, float, float, float]] = []

    min_sz = (max(32, int(min(h, w) * 0.07)), max(32, int(min(h, w) * 0.07)))
    for idx in sample_ids:
        gray = cv2.cvtColor(frames_u8_rgb[idx], cv2.COLOR_RGB2GRAY)
        if view_hint in ("auto", "front"):
            fd = frontal.detectMultiScale(gray, 1.12, 4, minSize=min_sz)
            if len(fd):
                fx, fy, fw, fh = max(fd, key=lambda r: r[2] * r[3])
                dets.append(("front", float(fx), float(fy), float(fw), float(fh)))
                continue
        if profile is not None and view_hint in ("auto", "side_left", "side_right"):
            if view_hint in ("auto", "side_left"):
                pl = profile.detectMultiScale(gray, 1.12, 4, minSize=min_sz)
                if len(pl):
                    fx, fy, fw, fh = max(pl, key=lambda r: r[2] * r[3])
                    dets.append(("side_left", float(fx), float(fy), float(fw), float(fh)))
                    continue
            if view_hint in ("auto", "side_right"):
                pr = profile.detectMultiScale(cv2.flip(gray, 1), 1.12, 4, minSize=min_sz)
                if len(pr):
                    fx, fy, fw, fh = max(pr, key=lambda r: r[2] * r[3])
                    dets.append(("side_right", float(w - fx - fw), float(fy), float(fw), float(fh)))

    if not dets:
        return None

    # Majority view + median face box
    views = [d[0] for d in dets]
    best_view = max(set(views), key=views.count) if view_hint == "auto" else view_hint
    v_dets = [d for d in dets if d[0] == best_view] or dets
    fx = float(np.median([d[1] for d in v_dets]))
    fy = float(np.median([d[2] for d in v_dets]))
    fw = float(np.median([d[3] for d in v_dets]))
    fh = float(np.median([d[4] for d in v_dets]))

    # Adult head height ~215 mm
    px_per_mm = float(np.clip(fh / 215.0, 0.25, 3.0))
    face_cx = fx + 0.5 * fw
    face_bot = fy + fh

    if best_view == "front":
        chest_x = face_cx
        chest_y = face_bot + 1.05 * fh
    elif best_view == "side_right":
        chest_x = face_cx + 0.42 * fw
        chest_y = face_bot + 1.05 * fh
    else:
        chest_x = face_cx - 0.42 * fw
        chest_y = face_bot + 1.05 * fh

    # Verify chest is actually within frame (not an extreme face-only closeup!)
    if chest_y > h * 0.96:
        return SubjectDetection(
            detected=False,
            method="opencv_haar",
            reason="SKIPPED_CHEST_BELOW_FRAME: face detected near bottom edge; torso out of view.",
            view_angle=best_view,
            chest_xy=(chest_x, chest_y),
            px_per_mm=px_per_mm,
            thorax_track_roi=(0, 0, w, h),
            confidence=0.0,
        )

    tx0 = max(0, int(round(fx - 0.5 * fw)))
    tx1 = min(w, int(round(fx + 1.5 * fw)))
    ty0 = max(0, int(round(fy)))
    ty1 = min(h, int(round(face_bot + 0.65 * fh)))
    return SubjectDetection(
        detected=True,
        method="opencv_haar",
        reason=f"Detected via OpenCV Haar cascade ({len(v_dets)}/{len(sample_ids)} frames, view={best_view}).",
        view_angle=best_view,
        chest_xy=(float(np.clip(chest_x, 0.08 * w, 0.92 * w)), float(np.clip(chest_y, 0.15 * h, 0.92 * h))),
        px_per_mm=px_per_mm,
        thorax_track_roi=(tx0, ty0, max(tx0 + 32, tx1), max(ty0 + 32, ty1)),
        chest_tilt_deg=-12.0 if best_view != "front" else 0.0,
        confidence=min(0.9, 0.4 + 0.5 * (len(v_dets) / max(len(sample_ids), 1))),
    )


def _detect_via_skin_foreground_fallback(frames_u8_rgb: np.ndarray, view_hint: str) -> SubjectDetection:
    """Zero-dependency fallback when OpenPose & Haar XMLs are unavailable.

    Separates the foreground subject from warm/beige background walls using temporal motion
    (when B>=3) and border-background color distance (for still or low-motion frames), then
    checks for a coherent human skin-tone head cluster above a contrasting upper-torso region.
    """
    b, h, w = frames_u8_rgb.shape[:3]
    frame = frames_u8_rgb[0]
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_RGB2YCrCb)
    skin = cv2.inRange(ycrcb, np.array([50, 134, 80], dtype=np.uint8), np.array([245, 175, 128], dtype=np.uint8))

    # Build foreground mask to prevent warm beige walls from merging with skin tones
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

    # Adaptive skin Cr floor: keep skin strictly warmer/redder than warm beige background walls
    border_ycrcb = cv2.cvtColor(border_pixels.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2YCrCb).reshape(-1, 3)
    bg_cr_p85 = float(np.percentile(border_ycrcb[:, 1], 85))
    cr_lo = int(np.clip(max(138.0, bg_cr_p85 + 2.0), 138.0, 148.0))
    skin = cv2.inRange(ycrcb, np.array([50, cr_lo, 80], dtype=np.uint8), np.array([245, 178, 128], dtype=np.uint8))

    if b >= 3:
        sample_ids = np.unique(np.linspace(0, b - 1, min(b, 16), dtype=int))
        sub = frames_u8_rgb[sample_ids].astype(np.float32)
        t_std = np.mean(np.std(sub, axis=0), axis=2)
        mot_thr = max(10.0, float(np.percentile(t_std, 70)) * 2.2)
        fg_motion = (t_std > mot_thr).astype(np.uint8) * 255
        fg_motion = cv2.morphologyEx(fg_motion, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        if int((fg_motion > 0).sum()) > int(0.01 * h * w):
            fg_mask = fg_motion
        else:
            fg_mask = fg_color
    else:
        fg_mask = fg_color

    skin_fg = cv2.bitwise_and(skin, fg_mask)

    # Restrict head search to upper 58% and central 76% of frame
    head_zone = np.zeros_like(skin_fg)
    head_zone[int(0.03 * h) : int(0.58 * h), int(0.12 * w) : int(0.88 * w)] = skin_fg[
        int(0.03 * h) : int(0.58 * h), int(0.12 * w) : int(0.88 * w)
    ]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    head_zone = cv2.morphologyEx(head_zone, cv2.MORPH_OPEN, k)
    head_zone = cv2.morphologyEx(head_zone, cv2.MORPH_CLOSE, k)

    num_l, labels, stats, centroids = cv2.connectedComponentsWithStats(head_zone, connectivity=8)
    best_idx = -1
    best_area = 0
    for lbl in range(1, num_l):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        aspect = bh / max(bw, 1)
        frac = area / float(h * w)
        if 0.003 <= frac <= 0.14 and 0.55 <= aspect <= 2.6 and area > best_area:
            best_area = area
            best_idx = lbl

    if best_idx < 0:
        return SubjectDetection(
            detected=False,
            method="skin_heuristic_fallback",
            reason="SKIPPED_NO_UPPER_BODY_DETECTED: no coherent head/skin subject cluster found.",
            view_angle="front" if view_hint == "auto" else view_hint,
            chest_xy=(w * 0.5, h * 0.65),
            px_per_mm=float(np.clip(h / 620.0, 0.35, 2.0)),
            thorax_track_roi=(int(0.25 * w), int(0.1 * h), int(0.75 * w), int(0.55 * h)),
            confidence=0.0,
        )

    hx = int(stats[best_idx, cv2.CC_STAT_LEFT])
    hy = int(stats[best_idx, cv2.CC_STAT_TOP])
    hw = int(stats[best_idx, cv2.CC_STAT_WIDTH])
    hh = int(stats[best_idx, cv2.CC_STAT_HEIGHT])
    hcx, _ = float(centroids[best_idx][0]), float(centroids[best_idx][1])

    # Verify meaningful torso structure beneath the head
    torso_y0 = min(h - 10, hy + hh)
    torso_y1 = min(h, hy + int(2.6 * hh))
    torso_x0 = max(0, int(hcx - 1.6 * hw))
    torso_x1 = min(w, int(hcx + 1.6 * hw))
    torso_crop = cv2.cvtColor(frame[torso_y0:torso_y1, torso_x0:torso_x1], cv2.COLOR_RGB2GRAY)
    if torso_crop.size < 400 or float(np.std(torso_crop)) < 12.0:
        return SubjectDetection(
            detected=False,
            method="skin_heuristic_fallback",
            reason="SKIPPED_NO_TORSO_CONTRAST: insufficient upper-torso region below candidate head.",
            view_angle="front" if view_hint == "auto" else view_hint,
            chest_xy=(hcx, min(h * 0.85, hy + 1.9 * hh)),
            px_per_mm=float(np.clip(hh / 195.0, 0.3, 2.5)),
            thorax_track_roi=(torso_x0, hy, torso_x1, min(h, hy + hh)),
            confidence=0.0,
        )

    # Infer side vs front orientation from horizontal asymmetry of dark hair/silhouette beside face
    view_angle = view_hint
    if view_angle == "auto":
        band = cv2.cvtColor(
            frame[max(0, hy - int(0.35 * hh)) : min(h, hy + hh), max(0, hx - int(1.4 * hw)) : min(w, hx + int(2.4 * hw))],
            cv2.COLOR_RGB2GRAY,
        )
        if band.size > 100:
            left_dark = float((band[:, : band.shape[1] // 2] < 75).mean())
            right_dark = float((band[:, band.shape[1] // 2 :] < 75).mean())
            if left_dark - right_dark > 0.12:
                view_angle = "side_right"
            elif right_dark - left_dark > 0.12:
                view_angle = "side_left"
            else:
                view_angle = "front"
        else:
            view_angle = "front"

    # Skin cluster typically spans face + neck (~245 mm tall in adult side/front view)
    px_per_mm = float(np.clip(hh / 245.0, 0.30, 2.2))
    chest_y = float(np.clip(hy + 1.56 * hh, 0.22 * h, 0.86 * h))
    if view_angle == "side_right":
        chest_x = float(np.clip(hcx + 0.55 * hw, 0.10 * w, 0.90 * w))
    elif view_angle == "side_left":
        chest_x = float(np.clip(hcx - 0.55 * hw, 0.10 * w, 0.90 * w))
    else:
        chest_x = float(np.clip(hcx, 0.15 * w, 0.85 * w))

    tx0 = max(0, int(round(hcx - 1.5 * hw)))
    tx1 = min(w, int(round(hcx + 1.2 * hw)))
    ty0 = max(0, int(round(hy - 0.2 * hh)))
    ty1 = min(h, int(round(hy + 1.3 * hh)))
    return SubjectDetection(
        detected=True,
        method="skin_heuristic_fallback",
        reason=f"Detected via foreground-separated skin+torso heuristic (view={view_angle}, px_per_mm={px_per_mm:.2f}).",
        view_angle=view_angle,
        chest_xy=(chest_x, chest_y),
        px_per_mm=px_per_mm,
        thorax_track_roi=(tx0, ty0, max(tx0 + 32, tx1), max(ty0 + 32, ty1)),
        chest_tilt_deg=-12.0 if view_angle != "front" else 0.0,
        confidence=0.65,
    )


def detect_subject_and_chest(
    frames_u8_rgb: np.ndarray,
    *,
    roi_mode: str = "auto",
    view_angle: str = "auto",
    pose_keypoints_json: str = "",
    manual_chest_x: float = 0.56,
    manual_chest_y: float = 0.74,
    manual_px_per_mm: float = 0.0,
    chest_tilt_deg: float = -12.0,
) -> SubjectDetection:
    """Detect human subject, facing direction, thorax ROI, and bust anchor."""
    _, h, w = frames_u8_rgb.shape[:3]
    default_ppm = float(np.clip(h / 605.0, 0.35, 2.5))

    if roi_mode == "manual":
        va = "side_right" if view_angle == "auto" else view_angle
        ppm = float(manual_px_per_mm) if manual_px_per_mm > 0.05 else default_ppm
        cx = float(np.clip(manual_chest_x, 0.05, 0.95) * w)
        cy = float(np.clip(manual_chest_y, 0.05, 0.95) * h)
        tx0 = max(0, int(round(cx - 190.0 * ppm)))
        tx1 = min(w, int(round(cx + 80.0 * ppm)))
        ty0 = max(0, int(round(cy - 280.0 * ppm)))
        ty1 = min(h, int(round(cy - 60.0 * ppm)))
        return SubjectDetection(
            detected=True,
            method="manual",
            reason=f"Manual ROI configured (view={va}, chest=({cx:.0f},{cy:.0f}), px_per_mm={ppm:.2f}).",
            view_angle=va,
            chest_xy=(cx, cy),
            px_per_mm=ppm,
            thorax_track_roi=(tx0, ty0, max(tx0 + 32, tx1), max(ty0 + 32, ty1)),
            chest_tilt_deg=float(chest_tilt_deg),
            confidence=1.0,
        )

    # Tier 1: External OpenPose / DWPose JSON
    if pose_keypoints_json and pose_keypoints_json.strip():
        det = _parse_openpose_keypoints(pose_keypoints_json, w, h)
        if det is not None:
            if view_angle != "auto":
                det.view_angle = view_angle
            if manual_px_per_mm > 0.05:
                det.px_per_mm = float(manual_px_per_mm)
            return det

    # Tier 2: OpenCV Haar frontal + profile cascade
    det = _detect_via_haarcascades(frames_u8_rgb, view_hint=view_angle)
    if det is not None:
        if manual_px_per_mm > 0.05:
            det.px_per_mm = float(manual_px_per_mm)
        return det

    # Tier 3: Zero-dependency skin + torso heuristic
    det = _detect_via_skin_foreground_fallback(frames_u8_rgb, view_hint=view_angle)
    if manual_px_per_mm > 0.05:
        det.px_per_mm = float(manual_px_per_mm)
    return det


def track_thorax_motion_px(
    frames_u8_rgb: np.ndarray,
    roi: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Track sub-pixel (dx, dy) thorax trajectory across frames via Hanning-windowed phase correlation."""
    b, h, w = frames_u8_rgb.shape[:3]
    x0, y0, x1, y1 = roi
    x0, y0 = max(0, min(w - 24, x0)), max(0, min(h - 24, y0))
    x1, y1 = max(x0 + 24, min(w, x1)), max(y0 + 24, min(h, y1))

    rh, rw = y1 - y0, x1 - x0
    hann = cv2.createHanningWindow((rw, rh), cv2.CV_64F)

    # Estimate static background from temporal median so walls don't pin correlation to zero
    med_roi = np.median(frames_u8_rgb[:, y0:y1, x0:x1].astype(np.float32), axis=0)
    grays = [cv2.cvtColor(frames_u8_rgb[i, y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float64) for i in range(b)]

    # Build foreground-weighted gradient images for sharp subject locking
    def prep(idx: int) -> np.ndarray:
        diff = np.linalg.norm(frames_u8_rgb[idx, y0:y1, x0:x1].astype(np.float32) - med_roi, axis=2)
        fg_w = np.clip((diff - 6.0) / 20.0, 0.15, 1.0).astype(np.float64)
        gx = cv2.Sobel(grays[idx], cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(grays[idx], cv2.CV_64F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy) * fg_w
        mag -= float(np.mean(mag))
        return mag * hann

    prev = prep(0)
    dx_cum = np.zeros(b, dtype=np.float64)
    dy_cum = np.zeros(b, dtype=np.float64)
    for i in range(1, b):
        curr = prep(i)
        (sx, sy), resp = cv2.phaseCorrelate(prev, curr)
        # Clamp per-frame jump outliers
        if resp < 0.04 or abs(sx) > rw * 0.25 or abs(sy) > rh * 0.25:
            sx, sy = 0.0, 0.0
        dx_cum[i] = dx_cum[i - 1] + sx
        dy_cum[i] = dy_cum[i - 1] + sy
        prev = curr

    # Remove slow linear drift while preserving periodic/transient motion
    t = np.arange(b, dtype=np.float64)
    if b >= 6:
        dx_cum -= np.polyval(np.polyfit(t, dx_cum, 1), t)
        dy_cum -= np.polyval(np.polyfit(t, dy_cum, 1), t)
    return dx_cum, dy_cum


def _project_points_2d(
    rest: dict[str, tuple[float, float, float]],
    chest_xy: tuple[float, float],
    px_per_mm: float,
    view_angle: str,
    tilt_rad: float,
    side_sign: float = 1.0,
) -> dict[str, np.ndarray]:
    """Project 3D NatuPy surface points onto 2D image coordinates for side or front views."""
    n3 = rest["N3"]
    ct, st = math.cos(tilt_rad), math.sin(tilt_rad)
    pts: dict[str, np.ndarray] = {}

    if view_angle in ("side_right", "side_left"):
        dir_sign = 1.0 if view_angle == "side_right" else -1.0
        for k, (_, y, z) in rest.items():
            dz_mm = (z - n3[2]) * 1000.0
            dy_mm = (y - n3[1]) * 1000.0
            dz_t = dz_mm * ct + dy_mm * st
            dy_t = -dz_mm * st + dy_mm * ct
            px = chest_xy[0] + dir_sign * dz_t * px_per_mm
            py = chest_xy[1] - dy_t * px_per_mm
            pts[k] = np.array([px, py], dtype=np.float64)
    else:
        # Front view: origin x=0 is torso midline; left breast has x > 0 (viewer's right), right breast has x < 0
        for k, (x, y, _) in rest.items():
            dx_mm = (x * side_sign) * 1000.0
            dy_mm = (y - n3[1]) * 1000.0
            px = chest_xy[0] + dx_mm * px_per_mm
            py = chest_xy[1] - dy_mm * px_per_mm
            pts[k] = np.array([px, py], dtype=np.float64)
    return pts


def _build_local_anchors_and_mask(
    src_pts: np.ndarray,
    h: int,
    w: int,
    px_per_mm: float,
) -> tuple[np.ndarray, tuple[int, int, int, int], np.ndarray]:
    """Construct 19 fixed boundary anchors around the bust control cluster + tight soft feathered mask."""
    cx, cy = float(np.mean(src_pts[:, 0])), float(np.mean(src_pts[:, 1]))
    rx = max(float(np.ptp(src_pts[:, 0])) * 0.65 + 34.0 * px_per_mm, 50.0 * px_per_mm)
    ry = max(float(np.ptp(src_pts[:, 1])) * 0.65 + 38.0 * px_per_mm, 56.0 * px_per_mm)

    # 15 ring anchors around outer ellipse + 4 box-corner anchors = 19 fixed anchors
    angles = np.linspace(0.0, 2.0 * math.pi, 15, endpoint=False)
    ring = np.stack([cx + rx * 1.25 * np.cos(angles), cy + ry * 1.25 * np.sin(angles)], axis=1)
    x0 = max(0, int(round(cx - rx * 1.40)))
    x1 = min(w, int(round(cx + rx * 1.40)))
    y0 = max(0, int(round(cy - ry * 1.40)))
    y1 = min(h, int(round(cy + ry * 1.40)))
    corners = np.array([[x0, y0], [x1 - 1, y0], [x0, y1 - 1], [x1 - 1, y1 - 1]], dtype=np.float64)
    anchors = np.vstack([ring, corners])

    # Soft feathered elliptical mask covering ONLY the bust/chest fabric area
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    norm_r = np.hypot((xx - cx) / max(rx * 1.0, 1.0), (yy - cy) / max(ry * 1.0, 1.0))
    # Smoothstep falloff: 1.0 inside r<=0.62, smoothly 0.0 by r>=1.05
    t = np.clip((norm_r - 0.62) / 0.43, 0.0, 1.0)
    mask = 1.0 - (t * t * (3.0 - 2.0 * t))
    return anchors, (x0, y0, x1, y1), mask.astype(np.float32)


def _apply_tps_warp_frame(
    frame_rgb_u8: np.ndarray,
    src_pts: np.ndarray,
    deltas: np.ndarray,
    anchors: np.ndarray,
    roi_box: tuple[int, int, int, int],
    soft_mask: np.ndarray,
    smoothing: float = 10.0,
) -> np.ndarray:
    """Apply fast localized TPS inverse warp inside roi_box and blend cleanly via soft_mask."""
    h, w = frame_rgb_u8.shape[:2]
    x0, y0, x1, y1 = roi_box
    if x1 - x0 < 16 or y1 - y0 < 16 or float(np.max(np.abs(deltas))) < 0.05:
        return frame_rgb_u8.copy()

    dst_ctrl = np.vstack([src_pts + deltas, anchors])
    delta_ctrl = np.vstack([deltas, np.zeros_like(anchors)])
    rbf = RBFInterpolator(dst_ctrl, delta_ctrl, kernel="thin_plate_spline", smoothing=smoothing)

    step = 4
    sx = np.arange(x0, x1, step, dtype=np.float64)
    sy = np.arange(y0, y1, step, dtype=np.float64)
    sgx, sgy = np.meshgrid(sx, sy)
    s_delta = rbf(np.stack([sgx.ravel(), sgy.ravel()], axis=1)).reshape(len(sy), len(sx), 2)

    dx_roi = cv2.resize(s_delta[:, :, 0].astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
    dy_roi = cv2.resize(s_delta[:, :, 1].astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)

    grid_x, grid_y = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
    map_x = np.clip(grid_x - dx_roi, 0, w - 1)
    map_y = np.clip(grid_y - dy_roi, 0, h - 1)

    warped_roi = cv2.remap(frame_rgb_u8, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = frame_rgb_u8.copy()
    m_roi = soft_mask[y0:y1, x0:x1, None]
    out[y0:y1, x0:x1] = np.clip(warped_roi * m_roi + frame_rgb_u8[y0:y1, x0:x1] * (1.0 - m_roi), 0, 255).astype(
        np.uint8
    )
    return out


def warp_video_self_refine(
    images_rgb_f32: np.ndarray,
    *,
    fps: float = 24.0,
    volume_ml: float = 400.0,
    condition: str = "bra",
    confirm_adult_character: bool = False,
    enable_gate: bool = True,
    softness: float = 1.0,
    damping: float = 1.0,
    volume_mode: str = "interpolate",
    warp_strength: float = 1.0,
    roi_mode: str = "auto",
    view_angle: str = "auto",
    pose_keypoints_json: str = "",
    manual_chest_x: float = 0.56,
    manual_chest_y: float = 0.74,
    manual_px_per_mm: float = 0.0,
    chest_tilt_deg: float = -12.0,
    motion_override: MotionSimulationResult | None = None,
    render_debug: bool = False,
) -> WarpResult:
    """Prompt-preserving Video Self-Refine: track Stage-1 video's thorax -> NatuPy -> localized bust TPS warp."""
    arr = np.asarray(images_rgb_f32, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[-1] != 3:
        raise ValueError(f"Expected images shape (B, H, W, 3), got {arr.shape}.")
    b, h, w, _ = arr.shape
    zero_mask = np.zeros((b, h, w), dtype=np.float32)

    if not enable_gate:
        return WarpResult(
            images_rgb=arr.copy(),
            bust_mask=zero_mask,
            debug_rgb=arr.copy(),
            applied=False,
            reason="SKIPPED_DISABLED_BY_UPSTREAM_GATE",
            telemetry={"applied": False, "reason": "SKIPPED_DISABLED_BY_UPSTREAM_GATE"},
        )

    if confirm_adult_character is not True:
        return WarpResult(
            images_rgb=arr.copy(),
            bust_mask=zero_mask,
            debug_rgb=arr.copy(),
            applied=False,
            reason="SKIPPED_ADULT_NOT_CONFIRMED: confirm_adult_character must be True.",
            telemetry={"applied": False, "reason": "SKIPPED_ADULT_NOT_CONFIRMED"},
        )

    if b < 3:
        return WarpResult(
            images_rgb=arr.copy(),
            bust_mask=zero_mask,
            debug_rgb=arr.copy(),
            applied=False,
            reason=f"SKIPPED_TOO_FEW_FRAMES: video self-refine requires >= 3 frames (got {b}).",
            telemetry={"applied": False, "reason": "SKIPPED_TOO_FEW_FRAMES", "frames": b},
        )

    frames_u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)

    # 1. Detect subject & chest anchor
    det = detect_subject_and_chest(
        frames_u8,
        roi_mode=roi_mode,
        view_angle=view_angle,
        pose_keypoints_json=pose_keypoints_json,
        manual_chest_x=manual_chest_x,
        manual_chest_y=manual_chest_y,
        manual_px_per_mm=manual_px_per_mm,
        chest_tilt_deg=chest_tilt_deg,
    )
    if not det.detected:
        return WarpResult(
            images_rgb=arr.copy(),
            bust_mask=zero_mask,
            debug_rgb=arr.copy(),
            applied=False,
            reason=det.reason,
            telemetry={"applied": False, "detection_method": det.method, "reason": det.reason},
        )

    # 2. Track Stage-1 video's actual thorax displacement (px)
    th_dx_px, th_dy_px = track_thorax_motion_px(frames_u8, det.thorax_track_roi)
    # Image +y is downward; NatuPy +y is upward
    th_x_m = (th_dx_px / max(det.px_per_mm, 1e-4)) * 0.001
    th_y_m = (-th_dy_px / max(det.px_per_mm, 1e-4)) * 0.001

    # 3. Run NatuPy driven by the video's actual thorax motion (or use motion_override)
    if motion_override is not None and motion_override.frames >= b:
        sim = motion_override
    else:
        sim = simulate_from_thorax_track(
            thorax_x_m=th_x_m,
            thorax_y_m=th_y_m,
            fps=fps,
            volume_ml=volume_ml,
            condition=condition,
            confirm_adult_character=True,
            side="L",
            softness=softness,
            damping=damping,
            volume_mode=volume_mode,
            sim_fps=max(120, int(round(fps * 4))),
        )

    # 4. Build localized TPS warp per frame following the tracked thorax position
    tilt_rad = math.radians(det.chest_tilt_deg)
    ct, st = math.cos(tilt_rad), math.sin(tilt_rad)
    strength = float(warp_strength)

    out_u8 = np.empty_like(frames_u8)
    out_masks = np.zeros((b, h, w), dtype=np.float32)
    dbg_u8 = frames_u8.copy() if render_debug else frames_u8[:1].copy()

    for f in range(b):
        disp = sim.displacements[f]
        # Shift chest base center by the tracked thorax motion of frame f
        curr_chest = (det.chest_xy[0] + float(th_dx_px[f]), det.chest_xy[1] + float(th_dy_px[f]))

        if det.view_angle in ("side_right", "side_left"):
            dir_sign = 1.0 if det.view_angle == "side_right" else -1.0
            rest_2d = _project_points_2d(sim.rest, curr_chest, det.px_per_mm, det.view_angle, tilt_rad)
            src_pts = np.array([rest_2d[k] for k in MOVING_CONTROL_POINTS], dtype=np.float64)
            deltas = np.zeros_like(src_pts)
            for j, k in enumerate(MOVING_CONTROL_POINTS):
                _, dy_m, dz_m = disp[k]
                dz_t = dz_m * ct + dy_m * st
                dy_t = -dz_m * st + dy_m * ct
                deltas[j, 0] = dir_sign * dz_t * 1000.0 * det.px_per_mm * strength
                deltas[j, 1] = -dy_t * 1000.0 * det.px_per_mm * strength
            anchors, roi_box, soft_mask = _build_local_anchors_and_mask(src_pts, h, w, det.px_per_mm)
            warped = _apply_tps_warp_frame(frames_u8[f], src_pts, deltas, anchors, roi_box, soft_mask)
            frame_mask = soft_mask
        else:
            # Front view: warp left (side_sign=+1) and right (side_sign=-1) breasts cleanly across midline
            rest_l = _project_points_2d(sim.rest, curr_chest, det.px_per_mm, "front", 0.0, side_sign=1.0)
            rest_r = _project_points_2d(sim.rest, curr_chest, det.px_per_mm, "front", 0.0, side_sign=-1.0)
            src_l = np.array([rest_l[k] for k in MOVING_CONTROL_POINTS], dtype=np.float64)
            src_r = np.array([rest_r[k] for k in MOVING_CONTROL_POINTS], dtype=np.float64)
            src_pts = np.vstack([src_l, src_r])
            deltas = np.zeros_like(src_pts)
            n_m = len(MOVING_CONTROL_POINTS)
            for j, k in enumerate(MOVING_CONTROL_POINTS):
                dx_m, dy_m, _ = disp[k]
                deltas[j, 0] = dx_m * 1000.0 * det.px_per_mm * strength
                deltas[j, 1] = -dy_m * 1000.0 * det.px_per_mm * strength
                deltas[n_m + j, 0] = -dx_m * 1000.0 * det.px_per_mm * strength
                deltas[n_m + j, 1] = -dy_m * 1000.0 * det.px_per_mm * strength
            anchors, roi_box, soft_mask = _build_local_anchors_and_mask(src_pts, h, w, det.px_per_mm)
            warped = _apply_tps_warp_frame(frames_u8[f], src_pts, deltas, anchors, roi_box, soft_mask)
            frame_mask = soft_mask

        out_u8[f] = warped
        out_masks[f] = frame_mask

        if render_debug:
            vis = warped.copy()
            tx0, ty0, tx1, ty1 = det.thorax_track_roi
            cv2.rectangle(vis, (tx0, ty0), (tx1, ty1), (80, 210, 255), 1)
            cv2.rectangle(vis, (roi_box[0], roi_box[1]), (roi_box[2], roi_box[3]), (100, 255, 140), 1)
            for p_src, p_d in zip(src_pts, deltas):
                px = int(round(p_src[0] + p_d[0]))
                py = int(round(p_src[1] + p_d[1]))
                cv2.circle(vis, (px, py), 3, (255, 225, 60), -1, cv2.LINE_AA)
            cv2.putText(
                vis,
                f"NatuPy {sim.volume_ml:g}mL {sim.condition} ({det.view_angle}) f={f:03d} | N3 dY={disp['N3'][1]*1000:+5.1f}mm",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            dbg_u8[f] = vis

    out_f32 = out_u8.astype(np.float32) / 255.0
    dbg_f32 = (dbg_u8.astype(np.float32) / 255.0) if render_debug else out_f32[:1].copy()

    telemetry = {
        "applied": True,
        "mode": "video_self_refine",
        "detection_method": det.method,
        "view_angle": det.view_angle,
        "px_per_mm": round(det.px_per_mm, 3),
        "chest_xy_frame0": [round(det.chest_xy[0], 1), round(det.chest_xy[1], 1)],
        "tracked_thorax_p2p_px": round(float(np.ptp(th_dy_px)), 2),
        "warp_strength": strength,
        "control_points_moving": len(MOVING_CONTROL_POINTS) * (2 if det.view_angle == "front" else 1),
        "control_points_fixed_anchors": 19,
        "physics": sim.metrics,
    }
    return WarpResult(
        images_rgb=out_f32,
        bust_mask=out_masks,
        debug_rgb=dbg_f32,
        applied=True,
        reason=f"APPLIED (video_self_refine, {det.method}, view={det.view_angle}, {sim.volume_ml:g}mL {sim.condition})",
        telemetry=telemetry,
        sim=sim,
    )


def warp_still_image_canvas(
    ref_image_rgb_f32: np.ndarray,
    sim: MotionSimulationResult,
    *,
    confirm_adult_character: bool = False,
    enable_gate: bool = True,
    warp_strength: float = 1.0,
    thorax_scale: float = 0.72,
    roi_mode: str = "auto",
    view_angle: str = "auto",
    pose_keypoints_json: str = "",
    manual_chest_x: float = 0.56,
    manual_chest_y: float = 0.74,
    manual_px_per_mm: float = 0.0,
    chest_tilt_deg: float = -12.0,
    render_debug: bool = False,
) -> WarpResult:
    """Build an N-frame physics-warped canvas video from a single still reference image + NATUPY_MOTION."""
    arr = np.asarray(ref_image_rgb_f32, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[None, ...]
    ref_batch = arr[:1]
    _, h, w, _ = ref_batch.shape
    zero_mask = np.zeros((1, h, w), dtype=np.float32)

    if not enable_gate or confirm_adult_character is not True:
        reason = "SKIPPED_DISABLED_BY_UPSTREAM_GATE" if not enable_gate else "SKIPPED_ADULT_NOT_CONFIRMED"
        return WarpResult(
            images_rgb=ref_batch.copy(),
            bust_mask=zero_mask,
            debug_rgb=ref_batch.copy(),
            applied=False,
            reason=reason,
            telemetry={"applied": False, "reason": reason},
        )

    ref_u8 = np.clip(np.round(ref_batch[0] * 255.0), 0, 255).astype(np.uint8)
    det = detect_subject_and_chest(
        ref_u8[None, ...],
        roi_mode=roi_mode,
        view_angle=view_angle,
        pose_keypoints_json=pose_keypoints_json,
        manual_chest_x=manual_chest_x,
        manual_chest_y=manual_chest_y,
        manual_px_per_mm=manual_px_per_mm,
        chest_tilt_deg=chest_tilt_deg,
    )
    if not det.detected:
        return WarpResult(
            images_rgb=ref_batch.copy(),
            bust_mask=zero_mask,
            debug_rgb=ref_batch.copy(),
            applied=False,
            reason=det.reason,
            telemetry={"applied": False, "detection_method": det.method, "reason": det.reason},
        )

    # Foreground matte via GrabCut centered on detected subject + inpainted background plate
    rect_x0 = max(4, int(det.thorax_track_roi[0] - 0.15 * w))
    rect_x1 = min(w - 4, int(det.thorax_track_roi[2] + 0.22 * w))
    rect_y0 = max(4, int(det.thorax_track_roi[1] - 0.08 * h))
    rect = (rect_x0, rect_y0, max(32, rect_x1 - rect_x0), max(32, h - rect_y0 - 2))
    gc_mask = np.zeros((h, w), dtype=np.uint8)
    bgd_m = np.zeros((1, 65), dtype=np.float64)
    fgd_m = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.grabCut(cv2.cvtColor(ref_u8, cv2.COLOR_RGB2BGR), gc_mask, rect, bgd_m, fgd_m, 5, cv2.GC_INIT_WITH_RECT)
        fg_bin = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
    except cv2.error:
        fg_bin = np.ones((h, w), dtype=np.float32)

    fg_alpha = cv2.GaussianBlur(fg_bin, (5, 5), 1.2)
    inpaint_m = cv2.dilate((fg_bin > 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    bg_plate = cv2.inpaint(ref_u8, inpaint_m * 255, 14, cv2.INPAINT_TELEA)

    # Downward-only hop shift so bottom edge never gaps & head never clips
    th_max = float(np.max(sim.thorax_y_mm))
    ty_px = (th_max - sim.thorax_y_mm) * det.px_per_mm * float(thorax_scale)
    tx_px = (sim.thorax_x_mm - float(np.mean(sim.thorax_x_mm))) * det.px_per_mm * float(thorax_scale)

    tilt_rad = math.radians(det.chest_tilt_deg)
    ct, st = math.cos(tilt_rad), math.sin(tilt_rad)
    strength = float(warp_strength)
    n = sim.frames

    out_u8 = np.empty((n, h, w, 3), dtype=np.uint8)
    out_masks = np.zeros((n, h, w), dtype=np.float32)
    dbg_u8 = np.empty((n, h, w, 3), dtype=np.uint8) if render_debug else np.empty((1, h, w, 3), dtype=np.uint8)

    # Pre-project rest points on static reference image
    if det.view_angle in ("side_right", "side_left"):
        rest_2d = _project_points_2d(sim.rest, det.chest_xy, det.px_per_mm, det.view_angle, tilt_rad)
        src_pts = np.array([rest_2d[k] for k in MOVING_CONTROL_POINTS], dtype=np.float64)
    else:
        rest_l = _project_points_2d(sim.rest, det.chest_xy, det.px_per_mm, "front", 0.0, side_sign=1.0)
        rest_r = _project_points_2d(sim.rest, det.chest_xy, det.px_per_mm, "front", 0.0, side_sign=-1.0)
        src_pts = np.vstack(
            [
                np.array([rest_l[k] for k in MOVING_CONTROL_POINTS], dtype=np.float64),
                np.array([rest_r[k] for k in MOVING_CONTROL_POINTS], dtype=np.float64),
            ]
        )
    anchors, roi_box, soft_mask = _build_local_anchors_and_mask(src_pts, h, w, det.px_per_mm)

    for f in range(n):
        disp = sim.displacements[f]
        deltas = np.zeros_like(src_pts)
        if det.view_angle in ("side_right", "side_left"):
            dir_sign = 1.0 if det.view_angle == "side_right" else -1.0
            for j, k in enumerate(MOVING_CONTROL_POINTS):
                _, dy_m, dz_m = disp[k]
                dz_t = dz_m * ct + dy_m * st
                dy_t = -dz_m * st + dy_m * ct
                deltas[j, 0] = dir_sign * dz_t * 1000.0 * det.px_per_mm * strength
                deltas[j, 1] = -dy_t * 1000.0 * det.px_per_mm * strength
        else:
            n_m = len(MOVING_CONTROL_POINTS)
            for j, k in enumerate(MOVING_CONTROL_POINTS):
                dx_m, dy_m, _ = disp[k]
                deltas[j, 0] = dx_m * 1000.0 * det.px_per_mm * strength
                deltas[j, 1] = -dy_m * 1000.0 * det.px_per_mm * strength
                deltas[n_m + j, 0] = -dx_m * 1000.0 * det.px_per_mm * strength
                deltas[n_m + j, 1] = -dy_m * 1000.0 * det.px_per_mm * strength

        warped_subj = _apply_tps_warp_frame(ref_u8, src_pts, deltas, anchors, roi_box, soft_mask)
        M = np.array([[1.0, 0.0, float(tx_px[f])], [0.0, 1.0, float(ty_px[f])]], dtype=np.float32)
        hopped_subj = cv2.warpAffine(warped_subj, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        hopped_alpha = cv2.warpAffine(fg_alpha, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)[..., None]
        hopped_mask = cv2.warpAffine(soft_mask, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        comp = np.clip(hopped_subj * hopped_alpha + bg_plate * (1.0 - hopped_alpha), 0, 255).astype(np.uint8)
        out_u8[f] = comp
        out_masks[f] = hopped_mask

        if render_debug:
            vis = comp.copy()
            for p_src, p_d in zip(src_pts, deltas):
                px = int(round(p_src[0] + p_d[0] + tx_px[f]))
                py = int(round(p_src[1] + p_d[1] + ty_px[f]))
                cv2.circle(vis, (px, py), 3, (255, 225, 60), -1, cv2.LINE_AA)
            dbg_u8[f] = vis

    out_f32 = out_u8.astype(np.float32) / 255.0
    dbg_f32 = (dbg_u8.astype(np.float32) / 255.0) if render_debug else out_f32[:1].copy()

    telemetry = {
        "applied": True,
        "mode": "still_image_canvas",
        "detection_method": det.method,
        "view_angle": det.view_angle,
        "px_per_mm": round(det.px_per_mm, 3),
        "thorax_scale": float(thorax_scale),
        "warp_strength": strength,
        "note": "Single-image 2D warp moves foreground cutout as a rigid torso plus localized bust TPS deformation.",
        "physics": sim.metrics,
    }
    return WarpResult(
        images_rgb=out_f32,
        bust_mask=out_masks,
        debug_rgb=dbg_f32,
        applied=True,
        reason=f"APPLIED (still_image_canvas, {n}f, {det.method}, view={det.view_angle}, {sim.volume_ml:g}mL {sim.condition})",
        telemetry=telemetry,
        sim=sim,
    )
