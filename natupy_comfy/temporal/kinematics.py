"""Kinematics: boundary-safe ppm(t), continuous yaw(t), true 180° back-view suppression, raised-arm w_pose, framing visibility."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..perception.protocol import PersonPerception


def smoothstep(x: float | np.ndarray, edge0: float, edge1: float):
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def yaw_to_view_label(yaw_rad: float) -> str:
    deg = math.degrees(math.atan2(math.sin(yaw_rad), math.cos(yaw_rad)))
    adeg = abs(deg)
    if adeg >= 125.0:
        return "back"
    if adeg >= 62.0:
        return "side_right" if deg > 0 else "side_left"
    if adeg >= 25.0:
        return "three_quarter_right" if deg > 0 else "three_quarter_left"
    return "front"


def coco17_to_obs_dict(xy: np.ndarray, cf: np.ndarray) -> dict[str, tuple[float, float, float]]:
    """Map canonical (17, 2)/(17,) COCO-17 arrays into named keypoint dict used by occlusion & telemetry."""
    def _t(i: int) -> tuple[float, float, float]:
        return (float(xy[i, 0]), float(xy[i, 1]), float(cf[i]))

    l_hip, r_hip = _t(11), _t(12)
    l_sh, r_sh = _t(5), _t(6)
    neck = (
        0.5 * (l_sh[0] + r_sh[0]),
        0.5 * (l_sh[1] + r_sh[1]),
        min(l_sh[2], r_sh[2]) if (l_sh[2] >= 0.15 and r_sh[2] >= 0.15) else max(l_sh[2], r_sh[2]),
    )
    mid_hip = (
        0.5 * (l_hip[0] + r_hip[0]),
        0.5 * (l_hip[1] + r_hip[1]),
        min(l_hip[2], r_hip[2]) if (l_hip[2] >= 0.15 and r_hip[2] >= 0.15) else max(l_hip[2], r_hip[2]),
    )
    return {
        "nose": _t(0),
        "neck": neck,
        "l_eye": _t(1),
        "r_eye": _t(2),
        "l_ear": _t(3),
        "r_ear": _t(4),
        "l_sh": l_sh,
        "r_sh": r_sh,
        "l_elb": _t(7),
        "r_elb": _t(8),
        "l_wri": _t(9),
        "r_wri": _t(10),
        "mid_hip": mid_hip,
        "l_hip": l_hip,
        "r_hip": r_hip,
    }


def compute_thorax_kinematics(person: PersonPerception, img_h: int) -> dict[str, Any]:
    """Compute thorax anchor, boundary-safe ppm(t), continuous yaw(t), true 180° back-view w_yaw, and raised-arm w_pose."""
    if person.source == "manual" and person.manual_anchor_xy is not None:
        ax, ay = person.manual_anchor_xy
        ppm = float(person.manual_px_per_mm) if person.manual_px_per_mm > 0.0 else float(np.clip(img_h / 620.0, 0.25, 3.0))
        yaw_rad = float(person.manual_yaw_rad)
        return {
            "has_torso": True,
            "sh_conf": 1.0,
            "anchor_x": float(ax),
            "anchor_y": float(ay),
            "ppm": ppm,
            "yaw_rad": yaw_rad,
            "yaw_deg": abs(math.degrees(yaw_rad)),
            "c_yaw": math.cos(yaw_rad),
            "face_conf": 1.0,
            "w_yaw": 1.0,
            "w_pose": 1.0,
        }

    xy = person.kpts_xy
    sc = person.kpts_conf
    nose = (float(xy[0, 0]), float(xy[0, 1]), float(sc[0]))
    l_eye, r_eye = (float(xy[1, 0]), float(xy[1, 1]), float(sc[1])), (float(xy[2, 0]), float(xy[2, 1]), float(sc[2]))
    l_ear, r_ear = (float(xy[3, 0]), float(xy[3, 1]), float(sc[3])), (float(xy[4, 0]), float(xy[4, 1]), float(sc[4]))
    l_sh, r_sh = (float(xy[5, 0]), float(xy[5, 1]), float(sc[5])), (float(xy[6, 0]), float(xy[6, 1]), float(sc[6]))
    l_elb, r_elb = (float(xy[7, 0]), float(xy[7, 1]), float(sc[7])), (float(xy[8, 0]), float(xy[8, 1]), float(sc[8]))
    l_hip, r_hip = (float(xy[11, 0]), float(xy[11, 1]), float(sc[11])), (float(xy[12, 0]), float(xy[12, 1]), float(sc[12]))

    sh_thr = 0.25 if person.source == "onnx_yolox_rtmpose" else 0.15
    has_l_sh = l_sh[2] >= sh_thr
    has_r_sh = r_sh[2] >= sh_thr
    has_torso = has_l_sh or has_r_sh
    if has_l_sh and has_r_sh:
        nx = 0.5 * (l_sh[0] + r_sh[0])
        ny = 0.5 * (l_sh[1] + r_sh[1])
        sh_conf = min(l_sh[2], r_sh[2])
    elif has_l_sh:
        nx, ny, sh_conf = l_sh[0], l_sh[1], l_sh[2]
    elif has_r_sh:
        nx, ny, sh_conf = r_sh[0], r_sh[1], r_sh[2]
    else:
        bx0, by0, bx1, by1 = person.bbox_xyxy
        nx, ny, sh_conf = 0.5 * (bx0 + bx1), by0 + 0.22 * (by1 - by0), 0.0

    # ---- Boundary-safe ppm(t) ----
    # Trust spine_h = hip_y - neck_y when (hip_conf >= 0.45 and hip_y <= 0.92 * img_h)
    # OR high-confidence visible hips near frame bottom (hip_conf >= 0.65 and hip_y <= 0.985 * img_h),
    # so S1/final keep valid spine scale while low-conf clipped close-ups (O1_side) still reject!
    hip_ys = [
        q[1]
        for q in (l_hip, r_hip)
        if (q[2] >= 0.45 and q[1] <= 0.92 * float(img_h))
        or (q[2] >= 0.65 and q[1] <= 0.985 * float(img_h))
    ]
    spine_h = (float(np.mean(hip_ys)) - ny) if hip_ys else 0.0
    ear_ys = [q[1] for q in (l_ear, r_ear) if q[2] >= 0.25]
    head_y = nose[1] if nose[2] >= 0.25 else (float(np.mean(ear_ys)) if ear_ys else ny)
    head_neck = (ny - head_y) if (nose[2] >= 0.25 or ear_ys) and ny > head_y else 0.0

    if spine_h > 25.0:
        ppm = float(np.clip(spine_h / 440.0, 0.15, 4.0))
    elif head_neck > 10.0:
        # COCO-17 ny is the shoulder-joint midpoint (below OpenPose Neck), ~190 mm below nose.
        ppm = float(np.clip(head_neck / 190.0, 0.15, 4.0))
    elif has_l_sh and has_r_sh and abs(l_sh[0] - r_sh[0]) > 25.0:
        ppm = float(np.clip(abs(l_sh[0] - r_sh[0]) / 320.0, 0.15, 4.0))
    else:
        ppm = float(np.clip(img_h / 620.0, 0.20, 3.0))

    # ---- Continuous yaw(t) & true 180° back-view suppression ----
    # Front-facing: subject's anatomical LEFT shoulder appears on image RIGHT -> (l_sh.x - r_sh.x) > 0
    # Back-facing : subject's anatomical LEFT shoulder appears on image LEFT  -> (l_sh.x - r_sh.x) < 0
    c_yaw = 0.0
    if has_l_sh and has_r_sh:
        # Calibrated female COCO shoulder-joint span ~280 mm (not 320 mm).
        c_yaw = float(np.clip((l_sh[0] - r_sh[0]) / max(280.0 * ppm, 1.0), -1.25, 1.25))

    face_front_conf = max(nose[2], l_eye[2], r_eye[2])
    s_yaw = 0.0
    nose_thr = 0.30 if person.source == "onnx_yolox_rtmpose" else 0.15
    if nose[2] >= nose_thr:
        s_yaw = float(np.clip((nose[0] - nx) / max(95.0 * ppm, 1.0), -1.25, 1.25))
        # C1 smoothstep profile boost (replaces discontinuous 39.4° jump at |c_yaw|=0.22 / |s_yaw|=0.15).
        w_side_boost = float(
            (1.0 - smoothstep(abs(c_yaw), 0.15, 0.35)) * smoothstep(abs(s_yaw), 0.10, 0.25)
        )
        if w_side_boost > 0.0 and abs(s_yaw) > 1e-6:
            s_boosted = math.copysign(max(abs(s_yaw), 0.75), s_yaw)
            s_yaw = (1.0 - w_side_boost) * s_yaw + w_side_boost * s_boosted
        # Head-turn-resistant bound: when both shoulders are visible and clearly front-facing,
        # constrain nose-derived |s_yaw| using torso geometry and damp nose weight as c_yaw -> 1.0.
        if has_l_sh and has_r_sh and c_yaw > 0.55:
            s_cap = math.sqrt(max(0.0, 1.0 - min(c_yaw, 1.0) ** 2)) + 0.18
            w_front = float(smoothstep(c_yaw, 0.55, 1.0))
            s_bounded = math.copysign(min(abs(s_yaw), s_cap), s_yaw) if abs(s_yaw) > 1e-6 else 0.0
            s_yaw = (1.0 - w_front) * s_yaw + w_front * (s_bounded * (1.0 - 0.55 * w_front))
    else:
        if face_front_conf < 0.30 and c_yaw < -0.15:
            c_yaw = min(c_yaw, -0.90)
            s_yaw = 0.0
        elif r_ear[2] >= 0.25 and l_ear[2] < 0.25:
            s_yaw = 0.85
        elif l_ear[2] >= 0.25 and r_ear[2] < 0.25:
            s_yaw = -0.85

    # Strong 180° back-view override: swapped shoulders + missing/low-conf face landmarks
    back_override = bool(has_l_sh and has_r_sh and c_yaw < -0.22 and face_front_conf < 0.45)
    if back_override:
        c_yaw = min(c_yaw, -0.90)

    yaw_rad = 0.0 if (abs(c_yaw) < 1e-4 and abs(s_yaw) < 1e-4) else math.atan2(s_yaw, c_yaw)
    yaw_deg = abs(math.degrees(yaw_rad))
    w_yaw = float(1.0 - smoothstep(yaw_deg, 100.0, 125.0))
    if yaw_deg >= 125.0 or back_override:
        w_yaw = 0.0

    # ---- Raised-arm suppression w_pose ----
    # When either elbow rises >= 16*ppm above its shoulder, suppress warp smoothly to 0.0.
    w_pose = 1.0
    for sh_pt, elb_pt in ((l_sh, l_elb), (r_sh, r_elb)):
        if sh_pt[2] >= 0.25 and elb_pt[2] >= 0.25:
            rise_px = sh_pt[1] - elb_pt[1]
            if rise_px >= 16.0 * ppm:
                w_pose = 0.0
                break
            if rise_px > 0.0:
                w_pose = min(w_pose, float(1.0 - smoothstep(rise_px, 0.0, 16.0 * ppm)))

    ax = nx
    # COCO-17 shoulder-joint midpoint ny -> thorax origin oy (~120 mm below shoulders;
    # actual NatuPy model.rest["N3"].y is ~0.0 mm, ranging -1.4..+1.2 mm across 100..985 mL).
    ay = ny + 120.0 * ppm

    return {
        "has_torso": has_torso,
        "sh_conf": sh_conf,
        "anchor_x": float(ax),
        "anchor_y": float(ay),
        "ppm": ppm,
        "yaw_rad": yaw_rad,
        "yaw_deg": yaw_deg,
        "c_yaw": c_yaw,
        "face_conf": face_front_conf,
        "w_yaw": w_yaw,
        "w_pose": w_pose,
    }


def apply_view_override_yaw(yaw_rad: np.ndarray, view_angle: str) -> np.ndarray:
    """Apply explicit view_angle hint strictly AFTER detection, tracking, and multi-person selection."""
    if view_angle == "auto":
        return yaw_rad
    if view_angle == "side_right":
        return np.full_like(yaw_rad, math.pi * 0.5)
    if view_angle == "side_left":
        return np.full_like(yaw_rad, -math.pi * 0.5)
    if view_angle == "front":
        return np.zeros_like(yaw_rad)
    return yaw_rad


def compute_framing_visibility(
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
