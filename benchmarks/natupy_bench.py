#!/usr/bin/env python3
"""Deterministic pure-CPU accuracy, fidelity, stability, latency, and RAM benchmark suite for ComfyUI-NatuPy."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Allow running directly as `python benchmarks/natupy_bench.py` without PYTHONPATH
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from natupy_comfy.composite import composite_stage2_frames
from natupy_comfy.perception.protocol import AlphaROI
from natupy_comfy.physics import (
    MOVING_CONTROL_POINTS,
    simulate_dual_from_thorax_drives,
    simulate_from_activity,
)
from natupy_comfy.tracker import analyze_video_track
from natupy_comfy.warp import (
    Surface3DGeometryCache,
    build_3d_svf_field,
    warp_still_image_canvas,
    warp_video_self_refine,
)
from natupy_comfy.warp.surface3d import rotation_matrix_3d
from natupy_comfy.warp.tps import compute_frontal_x_scale, get_canonical_rest_19


def _peak_rss_mib() -> float:
    """Return process peak RSS (VmHWM on Linux, else ru_maxrss) in MiB."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return float(int(parts[1])) / 1024.0
    except OSError:
        pass
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kB; macOS reports bytes
    return float(ru) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(ru) / 1024.0


def _coco17_person(
    cx: float,
    cy: float,
    *,
    scale: float = 0.85,
    view: str = "front",
    jitter_xy: np.ndarray | None = None,
) -> dict[str, list[float]]:
    xy = np.zeros((17, 2), dtype=np.float32)
    cf = np.full(17, 0.92, dtype=np.float32)
    sh_y = cy - 50.0 * scale
    hy = cy + 110.0 * scale
    if view == "side_right":
        xy[0] = [cx + 22.0 * scale, cy - 110.0 * scale]
        xy[1] = [cx + 18.0 * scale, cy - 118.0 * scale]
        xy[2] = [cx + 12.0 * scale, cy - 118.0 * scale]
        xy[3] = [cx - 2.0 * scale, cy - 112.0 * scale]
        xy[4] = [cx - 6.0 * scale, cy - 112.0 * scale]
        xy[5] = [cx + 6.0 * scale, sh_y]
        xy[6] = [cx - 6.0 * scale, sh_y]
        xy[7] = [cx + 2.0 * scale, sh_y + 70.0 * scale]
        xy[8] = [cx - 10.0 * scale, sh_y + 70.0 * scale]
        xy[9] = [cx - 8.0 * scale, sh_y + 135.0 * scale]
        xy[10] = [cx - 16.0 * scale, sh_y + 135.0 * scale]
        xy[11] = [cx + 4.0 * scale, hy]
        xy[12] = [cx - 4.0 * scale, hy]
    else:
        xy[0] = [cx, cy - 110.0 * scale]
        xy[1] = [cx + 12.0 * scale, cy - 118.0 * scale]
        xy[2] = [cx - 12.0 * scale, cy - 118.0 * scale]
        xy[3] = [cx + 24.0 * scale, cy - 112.0 * scale]
        xy[4] = [cx - 24.0 * scale, cy - 112.0 * scale]
        xy[5] = [cx + 56.0 * scale, sh_y]
        xy[6] = [cx - 56.0 * scale, sh_y]
        xy[7] = [cx + 80.0 * scale, sh_y + 68.0 * scale]
        xy[8] = [cx - 80.0 * scale, sh_y + 68.0 * scale]
        xy[9] = [cx + 92.0 * scale, sh_y + 130.0 * scale]
        xy[10] = [cx - 92.0 * scale, sh_y + 130.0 * scale]
        xy[11] = [cx + 40.0 * scale, hy]
        xy[12] = [cx - 40.0 * scale, hy]
    for i in (13, 14, 15, 16):
        xy[i] = [xy[11 + (i % 2), 0], hy + (80.0 if i < 15 else 150.0) * scale]
    if jitter_xy is not None:
        xy = xy + jitter_xy
    flat: list[float] = []
    for i in range(17):
        flat.extend([float(xy[i, 0]), float(xy[i, 1]), float(cf[i])])
    return {"pose_keypoints_2d": flat}


def _make_avatar_clip(
    n: int,
    h: int,
    w: int,
    *,
    fps: float = 24.0,
    hop_amp_px: float = 16.0,
    sway_x_px: float = 0.0,
    view: str = "front",
    anime_lineart: bool = False,
    jitter_sigma_px: float = 0.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], np.ndarray]:
    """Synthesize deterministic textured or crisp anime-lineart hopping avatar clip."""
    rng = np.random.default_rng(seed)
    scale = min(h, w) / 420.0
    cx_base = 0.5 * w
    cy_base = 0.52 * h
    yy, xx = np.mgrid[0:h, 0:w]

    bg = np.zeros((h, w, 3), dtype=np.uint8)
    bg[..., 0] = np.clip(182 + 24 * np.sin(xx * 0.09) + 12 * ((xx // 20) % 2), 0, 255).astype(np.uint8)
    bg[..., 1] = np.clip(192 + 22 * np.cos(yy * 0.09) + 10 * ((yy // 20) % 2), 0, 255).astype(np.uint8)
    bg[..., 2] = np.clip(210 + 18 * np.sin((xx + yy) * 0.07), 0, 255).astype(np.uint8)

    frames = np.empty((n, h, w, 3), dtype=np.uint8)
    masks = np.zeros((n, h, w), dtype=np.float32)
    poses: list[dict[str, Any]] = []
    injected_y_jitter = np.zeros(n, dtype=np.float64)

    for f in range(n):
        t = f / fps
        dx = sway_x_px * math.sin(2.0 * math.pi * 1.0 * t)
        dy = hop_amp_px * math.sin(2.0 * math.pi * 2.0 * t)
        cx = cx_base + dx
        cy = cy_base + dy
        canvas = bg.copy()
        fg = np.zeros((h, w), dtype=np.uint8)
        ix, iy = int(round(cx)), int(round(cy))
        head_r = max(12, int(round(32 * scale)))
        head_c = (ix + (int(round(10 * scale)) if view == "side_right" else 0), iy - int(round(108 * scale)))
        torso_rx = max(24, int(round((44 if view == "side_right" else 68) * scale)))
        torso_ry = max(48, int(round(118 * scale)))

        cv2.circle(fg, head_c, head_r, 1, -1)
        cv2.ellipse(fg, (ix, iy + int(round(18 * scale))), (torso_rx, torso_ry), 0, 0, 360, 1, -1)
        if view == "side_right":
            bx, by = ix + int(round(50 * scale)), iy + int(round(8 * scale))
            cv2.ellipse(fg, (bx, by), (max(20, int(round(36 * scale))), max(20, int(round(38 * scale)))), 0, 0, 360, 1, -1)
        sel = fg > 0
        masks[f, sel] = 1.0

        if anime_lineart:
            # Cel-shaded flat color + crisp 2px ink contours + specular band
            canvas[sel] = (62, 86, 152)
            cv2.circle(canvas, head_c, head_r, (242, 212, 194), -1)
            cv2.circle(canvas, head_c, head_r, (24, 20, 26), 2, cv2.LINE_AA)
            if view == "side_right":
                bx, by = ix + int(round(50 * scale)), iy + int(round(8 * scale))
                cv2.ellipse(canvas, (bx, by), (max(20, int(round(36 * scale))), max(20, int(round(38 * scale)))), 0, 0, 360, (242, 240, 246), -1)
                cv2.ellipse(canvas, (bx, by), (max(20, int(round(36 * scale))), max(20, int(round(38 * scale)))), 0, 0, 360, (22, 18, 28), 2, cv2.LINE_AA)
                cv2.line(canvas, (bx - int(round(20 * scale)), by), (bx + int(round(20 * scale)), by), (22, 18, 28), 2, cv2.LINE_AA)
            else:
                for sgn in (-1, 1):
                    bx = ix + sgn * int(round(34 * scale))
                    by = iy + int(round(6 * scale))
                    rx_b = max(12, int(round(24 * scale)))
                    ry_b = max(14, int(round(26 * scale)))
                    cv2.ellipse(canvas, (bx, by), (rx_b, ry_b), 0, 0, 360, (242, 240, 246), -1)
                    cv2.ellipse(canvas, (bx, by - int(round(6 * scale))), (max(6, rx_b // 2), max(4, ry_b // 4)), 0, 0, 360, (255, 255, 255), -1)
                    cv2.ellipse(canvas, (bx, by), (rx_b, ry_b), 0, 0, 360, (22, 18, 28), 2, cv2.LINE_AA)
                    cv2.line(canvas, (bx - rx_b + 3, by), (bx + rx_b - 3, by), (40, 48, 86), 2, cv2.LINE_AA)
            cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, cnts, -1, (22, 18, 28), 2, cv2.LINE_AA)
        else:
            ly = yy.astype(np.float32) - float(cy)
            lx = xx.astype(np.float32) - float(cx)
            canvas[sel, 0] = np.clip(145 + 55 * np.sin(lx[sel] * 0.22) * np.cos(ly[sel] * 0.19), 0, 255).astype(np.uint8)
            canvas[sel, 1] = np.clip(112 + 48 * np.cos(lx[sel] * 0.17 + ly[sel] * 0.13), 0, 255).astype(np.uint8)
            canvas[sel, 2] = np.clip(132 + 52 * np.sin((lx[sel] - ly[sel]) * 0.21), 0, 255).astype(np.uint8)
            cv2.circle(canvas, head_c, head_r, (222, 184, 158), -1)

        frames[f] = canvas
        jit = None
        if jitter_sigma_px > 0.0:
            jit = rng.normal(0.0, jitter_sigma_px, size=(17, 2)).astype(np.float32)
            injected_y_jitter[f] = float(0.5 * (jit[5, 1] + jit[6, 1]))
        poses.append({"canvas_width": w, "canvas_height": h, "people": [_coco17_person(cx, cy, scale=scale, view=view, jitter_xy=jit)]})

    return (frames, masks, poses, injected_y_jitter)


def _compute_ssim_gray(a_f32: np.ndarray, b_f32: np.ndarray) -> float:
    """Pure OpenCV/NumPy Gaussian-windowed SSIM on grayscale float32 [0, 1] images."""
    c1 = (0.01) ** 2
    c2 = (0.03) ** 2
    mu_a = cv2.GaussianBlur(a_f32, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(b_f32, (11, 11), 1.5)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sig_a2 = np.maximum(cv2.GaussianBlur(a_f32 * a_f32, (11, 11), 1.5) - mu_a2, 0.0)
    sig_b2 = np.maximum(cv2.GaussianBlur(b_f32 * b_f32, (11, 11), 1.5) - mu_b2, 0.0)
    sig_ab = cv2.GaussianBlur(a_f32 * b_f32, (11, 11), 1.5) - mu_ab
    num = (2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-8)))


def _sample_svf_uv(field_u: np.ndarray, field_v: np.ndarray, u_mm: float, v_mm: float, u_min: float, v_min: float, step_u: float, step_v: float) -> tuple[float, float]:
    gx = (u_mm - u_min) / max(step_u, 1e-6)
    gy = (v_mm - v_min) / max(step_v, 1e-6)
    mx = np.array([[gx]], dtype=np.float32)
    my = np.array([[gy]], dtype=np.float32)
    su = float(cv2.remap(field_u, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)[0, 0])
    sv = float(cv2.remap(field_v, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)[0, 0])
    return (su, sv)


def _build_internal_auto_mattes(masks: np.ndarray) -> list[AlphaROI]:
    """Build realistic soft-feathered 192x192 internal AlphaROI mattes (is_external=False) like PP-HumanSeg."""
    n, h, w = masks.shape
    mattes: list[AlphaROI] = []
    for f in range(n):
        m = masks[f]
        ys, xs = np.nonzero(m > 0.5)
        if ys.size == 0:
            mattes.append(AlphaROI(x0=0, y0=0, x1=w, y1=h, mask_f32=np.zeros((192, 192), dtype=np.float32), is_external=False))
            continue
        pad_x = max(16, int(round(0.22 * (int(xs.max()) - int(xs.min()) + 1))))
        pad_y = max(16, int(round(0.14 * (int(ys.max()) - int(ys.min()) + 1))))
        x0 = max(0, int(xs.min()) - pad_x)
        x1 = min(w, int(xs.max()) + 1 + pad_x)
        y0 = max(0, int(ys.min()) - pad_y)
        y1 = min(h, int(ys.max()) + 1 + pad_y)
        crop = m[y0:y1, x0:x1].astype(np.float32, copy=False)
        soft = cv2.GaussianBlur(crop, (5, 5), 1.2)
        m192 = cv2.resize(soft, (192, 192), interpolation=cv2.INTER_AREA).astype(np.float32)
        mattes.append(
            AlphaROI(
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                mask_f32=np.clip(m192, np.float32(0.0), np.float32(1.0)),
                is_external=False,
            )
        )
    return mattes


def _safe_series_corr(a: np.ndarray, b: np.ndarray, *, min_std: float = 1e-4) -> tuple[float, bool]:
    """Compute Pearson correlation rejecting degenerate constant/zero or non-finite series."""
    a_f = np.asarray(a, dtype=np.float64).ravel()
    b_f = np.asarray(b, dtype=np.float64).ravel()
    if a_f.size < 2 or a_f.size != b_f.size:
        return (float("nan"), False)
    if not (np.all(np.isfinite(a_f)) and np.all(np.isfinite(b_f))):
        return (float("nan"), False)
    std_a = float(np.std(a_f))
    std_b = float(np.std(b_f))
    if not (math.isfinite(std_a) and math.isfinite(std_b) and std_a > min_std and std_b > min_std):
        return (float("nan"), False)
    corr = float(np.corrcoef(a_f, b_f)[0, 1])
    if not math.isfinite(corr):
        return (float("nan"), False)
    return (corr, True)


def _sanitize_for_json(obj: Any) -> Any:
    """Convert non-finite floats (NaN/Inf) to None so --json-out always emits strictly valid RFC 8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def bench_fem_12pt_moving_fidelity() -> dict[str, Any]:
    """1. 12 moving FEM points (of 19 total) displacement EPE, U3/B3 amplitudes, and B3/U3 fidelity vs NatuPy GT."""
    sim = simulate_from_activity(
        volume_ml=534.21,
        condition="none",
        activity="jump_rope",
        frames=24,
        fps=24.0,
        confirm_adult_character=True,
    )
    # Evaluate at peak downward landing frame (canonical sag/load state where B3 > U3)
    peak_t = int(np.argmin([sim.displacements_L[t]["N3"][1] for t in range(sim.frames)]))
    disp_L_mm = {k: tuple(float(v) * 1000.0 for v in sim.displacements_L[peak_t][k]) for k in MOVING_CONTROL_POINTS}
    disp_R_mm = {k: tuple(float(v) * 1000.0 for v in sim.displacements_R[peak_t][k]) for k in MOVING_CONTROL_POINTS}
    rest_L, rest_R = get_canonical_rest_19()

    views_out: dict[str, Any] = {}
    for label, yaw_deg, sides in (
        ("frontal_0deg", 0.0, ("L", "R")),
        ("side_90deg", 90.0, ("R",)),
    ):
        yaw_rad = math.radians(yaw_deg)
        rot = rotation_matrix_3d(yaw_rad, 0.0).astype(np.float64)
        svf_res = build_3d_svf_field(
            disp_L_mm,
            disp_R_mm,
            yaw_rad,
            0.0,
            volume_ml=534.21,
            compute_latent=False,
        )
        epes: list[float] = []
        n3_epes: list[float] = []
        gt_b3_list: list[float] = []
        gt_u3_list: list[float] = []
        svf_b3_list: list[float] = []
        svf_u3_list: list[float] = []
        n3_gains: list[float] = []

        for sd in sides:
            r19 = rest_L if sd == "L" else rest_R
            d_mm = disp_L_mm if sd == "L" else disp_R_mm
            for k in MOVING_CONTROL_POINTS:
                p_rest = np.array(r19[k], dtype=np.float64) * 1000.0
                d_3d = np.array(d_mm[k], dtype=np.float64)
                p_uv = (rot @ p_rest)[:2]
                d_gt_uv = (rot @ d_3d)[:2]
                # Fixed-point forward solve: dst = p_rest + disp_inv(dst)
                su, sv = 0.0, 0.0
                for _ in range(8):
                    su, sv = _sample_svf_uv(
                        svf_res.du_inv_mm,
                        svf_res.dv_inv_mm,
                        float(p_uv[0]) + su,
                        float(p_uv[1]) + sv,
                        svf_res.u_min,
                        svf_res.v_min,
                        svf_res.step_u,
                        svf_res.step_v,
                    )
                epe = math.hypot(su - float(d_gt_uv[0]), sv - float(d_gt_uv[1]))
                epes.append(epe)
                if k == "N3":
                    n3_epes.append(epe)
                    n3_gains.append(abs(sv) / max(abs(float(d_gt_uv[1])), 1e-6))
                elif k == "B3":
                    gt_b3_list.append(abs(float(d_gt_uv[1])))
                    svf_b3_list.append(abs(sv))
                elif k == "U3":
                    gt_u3_list.append(abs(float(d_gt_uv[1])))
                    svf_u3_list.append(abs(sv))

        u3_gt_mm = float(np.mean(gt_u3_list))
        u3_svf_mm = float(np.mean(svf_u3_list))
        b3_gt_mm = float(np.mean(gt_b3_list))
        b3_svf_mm = float(np.mean(svf_b3_list))
        gt_b3_u3 = b3_gt_mm / max(u3_gt_mm, 1e-6)
        svf_b3_u3 = b3_svf_mm / max(u3_svf_mm, 1e-6)
        views_out[label] = {
            "n_moving_points": len(MOVING_CONTROL_POINTS),
            "n_total_fem_points": 19,
            "mean_epe_mm": round(float(np.mean(epes)), 3),
            "max_epe_mm": round(float(np.max(epes)), 3),
            "n3_epe_mm": round(float(np.mean(n3_epes)), 3),
            "n3_v_gain": round(float(np.mean(n3_gains)), 4),
            "u3_gt_mm": round(u3_gt_mm, 3),
            "u3_svf_mm": round(u3_svf_mm, 3),
            "b3_gt_mm": round(b3_gt_mm, 3),
            "b3_svf_mm": round(b3_svf_mm, 3),
            "gt_b3_over_u3": round(gt_b3_u3, 4),
            "svf_b3_over_u3": round(svf_b3_u3, 4),
            "b3_u3_rel_err": round(abs(svf_b3_u3 - gt_b3_u3) / max(gt_b3_u3, 1e-6), 4),
            "min_det_j": round(float(svf_res.svf_metrics.min_det_j), 4),
        }
    return views_out


bench_fem_19pt_fidelity = bench_fem_12pt_moving_fidelity


def bench_high_volume_dynamic_range(suite: str) -> dict[str, Any]:
    """2. High-volume dynamic range (200 / 534.21 / 743.54 / 984.55 mL): peak rendered N3 & strict monotonicity."""
    n = 16 if suite == "fast" else 32
    dim = 320 if suite == "fast" else 512
    frames, _, poses, _ = _make_avatar_clip(n, dim, dim, hop_amp_px=16.0, view="side_right", seed=101)
    tr = analyze_video_track(frames, fps=24.0, pose_keypoints=poses, bg_lock_mode="off")

    vols = (200.0, 534.21, 743.54, 984.55)
    per_vol: dict[str, dict[str, float]] = {}
    peaks: list[float] = []
    min_det_all = 1.0
    for v in vols:
        res = warp_video_self_refine(
            frames,
            fps=24.0,
            volume_ml=v,
            condition="none",
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            track=tr,
            warp_mode="additive",
            bg_lock_mode="off",
            compact_output=True,
        )
        tel = res.telemetry
        n3_series = tel.get("rendered_n3_dy_series_px") or [0.0]
        peak_n3 = float(max(abs(float(x)) for x in n3_series))
        eff_disp = float(tel.get("effective_disp_px", 0.0))
        det_j = float(tel.get("min_det_j", 1.0))
        min_det_all = min(min_det_all, det_j)
        peaks.append(peak_n3)
        per_vol[f"{v:g}"] = {
            "peak_rendered_n3_dy_px": round(peak_n3, 3),
            "effective_disp_px": round(eff_disp, 3),
            "min_det_j": round(det_j, 4),
        }

    monotonic = all(peaks[i] < peaks[i + 1] for i in range(len(peaks) - 1))
    return {
        "volumes_ml": list(vols),
        "per_volume": per_vol,
        "strictly_monotonic": bool(monotonic),
        "min_det_j_all": round(min_det_all, 4),
    }


def bench_anime_lineart_fidelity(suite: str) -> dict[str, Any]:
    """3. Anime lineart fidelity: PSNR, SSIM, Laplacian edge-sharpness ratio, and outside_mask max diff."""
    n = 12 if suite == "fast" else 24
    dim = 320 if suite == "fast" else 512
    frames, masks, poses, _ = _make_avatar_clip(n, dim, dim, hop_amp_px=15.0, view="front", anime_lineart=True, seed=202)
    res = warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=534.21,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints=poses,
        person_mask=masks,
        warp_mode="additive",
        bg_lock_mode="external_only",
        compact_output=True,
    )
    src_f = frames.astype(np.float32) * (1.0 / 255.0)
    dst_f = (res.images_rgb.astype(np.float32) * (1.0 / 255.0)) if res.images_rgb.dtype == np.uint8 else res.images_rgb
    bm = res.bust_mask
    bm_u8 = bm.dtype == np.uint8

    out_diff_max = 0.0
    psnrs: list[float] = []
    ssims: list[float] = []
    lap_ratios: list[float] = []

    for f in range(n):
        out_zone = (bm[f] == 0) if bm_u8 else (bm[f] <= 1e-6)
        if out_zone.any():
            d_out = float(np.max(np.abs(dst_f[f] - src_f[f])[out_zone]))
            out_diff_max = max(out_diff_max, d_out)

        mse = float(np.mean((dst_f[f] - src_f[f]) ** 2))
        psnr = 99.0 if mse <= 1e-12 else float(10.0 * math.log10(1.0 / mse))
        psnrs.append(psnr)

        g_src = cv2.cvtColor(src_f[f], cv2.COLOR_RGB2GRAY)
        g_dst = cv2.cvtColor(dst_f[f], cv2.COLOR_RGB2GRAY)
        ssims.append(_compute_ssim_gray(g_src, g_dst))

        in_zone = (bm[f] > 25) if bm_u8 else (bm[f] > 0.1)
        ys, xs = np.nonzero(in_zone)
        if len(ys) >= 32:
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            lap_src = float(np.var(cv2.Laplacian(g_src[y0:y1, x0:x1], cv2.CV_32F)))
            lap_dst = float(np.var(cv2.Laplacian(g_dst[y0:y1, x0:x1], cv2.CV_32F)))
            if lap_src > 1e-6:
                lap_ratios.append(lap_dst / lap_src)

    return {
        "mean_psnr_db": round(float(np.mean(psnrs)), 3),
        "mean_ssim": round(float(np.mean(ssims)), 4),
        "laplacian_sharpness_ratio": round(float(np.mean(lap_ratios)) if lap_ratios else 1.0, 4),
        "outside_mask_max_diff": round(out_diff_max, 6),
        "min_det_j": round(float(res.telemetry.get("min_det_j", 1.0)), 4),
    }


def bench_temporal_jitter_stability(suite: str) -> dict[str, Any]:
    """4. Temporal stability under synthetic L1 keypoint jitter (dynamic tracking + static deadband)."""
    n = 20 if suite == "fast" else 40
    dim = 320 if suite == "fast" else 448
    frames, masks, poses_clean, _ = _make_avatar_clip(n, dim, dim, hop_amp_px=15.0, view="front", seed=303)
    _, _, poses_jit, inj_y = _make_avatar_clip(n, dim, dim, hop_amp_px=15.0, view="front", jitter_sigma_px=2.0, seed=303)

    tr_clean = analyze_video_track(frames, fps=24.0, pose_keypoints=poses_clean, person_mask=masks, bg_lock_mode="external_only")
    tr_jit = analyze_video_track(frames, fps=24.0, pose_keypoints=poses_jit, person_mask=masks, bg_lock_mode="external_only")

    r_clean = warp_video_self_refine(
        frames, fps=24.0, volume_ml=534.21, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_clean, warp_mode="additive", bg_lock_mode="external_only", compact_output=True,
    )
    r_jit = warp_video_self_refine(
        frames, fps=24.0, volume_ml=534.21, condition="none",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        track=tr_jit, warp_mode="additive", bg_lock_mode="external_only", compact_output=True,
    )

    anc_clean = np.asarray(tr_clean.shots[0].anchor_y_px, dtype=np.float64)
    anc_jit = np.asarray(tr_jit.shots[0].anchor_y_px, dtype=np.float64)
    anchor_mae = float(np.mean(np.abs(anc_jit - anc_clean)))

    dy_clean = np.asarray(r_clean.telemetry.get("rendered_n3_dy_series_px", [0.0] * n), dtype=np.float64)
    dy_jit = np.asarray(r_jit.telemetry.get("rendered_n3_dy_series_px", [0.0] * n), dtype=np.float64)
    std_clean = float(np.std(dy_clean))
    std_jit = float(np.std(dy_jit))
    dy_mae = float(np.mean(np.abs(dy_jit - dy_clean)))
    corr, corr_valid = _safe_series_corr(dy_clean, dy_jit, min_std=1e-4)
    valid = bool(r_clean.applied and r_jit.applied and corr_valid)
    if not valid:
        corr = float("nan")
        accel_ratio = float("nan")
    else:
        acc_clean = float(np.sqrt(np.mean(np.diff(dy_clean, n=2) ** 2))) if n >= 4 else 0.0
        acc_jit = float(np.sqrt(np.mean(np.diff(dy_jit, n=2) ** 2))) if n >= 4 else 0.0
        accel_ratio = (acc_jit / acc_clean) if acc_clean > 1e-4 else float("nan")

    # Static clip with 1.5 px keypoint jitter -> deadband suppresses spurious bounce!
    f_stat, m_stat, p_stat_jit, _ = _make_avatar_clip(n, dim, dim, hop_amp_px=0.0, view="front", jitter_sigma_px=1.5, seed=304)
    r_stat = warp_video_self_refine(
        f_stat, fps=24.0, volume_ml=400.0, condition="bra",
        confirm_adult_character=True, confirm_generated_or_cg=True,
        pose_keypoints=p_stat_jit, person_mask=m_stat, bg_lock_mode="external_only", compact_output=True,
    )

    return {
        "valid": valid,
        "input_jitter_std_px": round(float(np.std(inj_y)), 3),
        "anchor_mae_px": round(anchor_mae, 3),
        "dy_clean_std_px": round(std_clean, 3),
        "dy_jit_std_px": round(std_jit, 3),
        "dy_mae_px": round(dy_mae, 4),
        "rendered_dy_corr": round(corr, 5) if math.isfinite(corr) else float("nan"),
        "rendered_dy_accel_rms_ratio": round(accel_ratio, 4) if math.isfinite(accel_ratio) else float("nan"),
        "static_jitter_passthrough": bool(not r_stat.applied),
    }


def bench_stage_latencies(suite: str) -> dict[str, Any]:
    """5. Exclusive & inclusive stage-by-stage ms/frame breakdown including real bg_lock_mode='auto' clean-plate path."""
    n = 20 if suite == "fast" else 48
    dim = 320 if suite == "fast" else 512
    frames_u8, masks, poses, _ = _make_avatar_clip(
        n, dim, dim, hop_amp_px=16.0, sway_x_px=12.0, view="front", seed=404
    )

    # Layer 2: Temporal tracking (exclusive)
    t0 = time.perf_counter()
    tr = analyze_video_track(
        frames_u8, fps=24.0, pose_keypoints=poses, person_mask=masks, bg_lock_mode="external_only", compact_output=True
    )
    t_l2 = (time.perf_counter() - t0) * 1000.0 / float(n)

    # Prepare realistic moving internal soft-edge AlphaROI mattes (is_external=False) for real bg_lock_mode="auto"
    tr_auto = copy.deepcopy(tr)
    tr_auto.has_external_matte = False
    sh_auto = tr_auto.shots[0]
    sh_auto.person_mattes = _build_internal_auto_mattes(masks)
    sh_auto.matte_active = True
    sh_auto.has_external_matte = False
    sh_auto.bg_lock_mode = "auto"
    sh_auto.cam_motion_known = True
    sh_auto.cam_cum_dx = np.zeros(n, dtype=np.float32)
    sh_auto.cam_cum_dy = np.zeros(n, dtype=np.float32)

    # Layer 3: Physics simulation (exclusive)
    t0 = time.perf_counter()
    sim = simulate_dual_from_thorax_drives(
        sh_auto.drive_x_m,
        sh_auto.drive_y_m,
        fps=24.0,
        volume_ml=534.21,
        condition="none",
        thorax_z_m=sh_auto.drive_z_m,
        yaw_rad=sh_auto.yaw_rad,
        confirm_adult_character=True,
    )
    t_l3 = (time.perf_counter() - t0) * 1000.0 / float(n)

    # Layer 4A: 3D SVF field generation only (exclusive; matches compute_latent=True used inside warp)
    cache = Surface3DGeometryCache()
    x_scale = compute_frontal_x_scale(sh_auto)
    t0 = time.perf_counter()
    for f in range(n):
        dL = {k: tuple(float(v) * 1000.0 for v in sim.displacements_L[f][k]) for k in MOVING_CONTROL_POINTS}
        dR = {k: tuple(float(v) * 1000.0 for v in sim.displacements_R[f][k]) for k in MOVING_CONTROL_POINTS}
        _ = build_3d_svf_field(
            dL,
            dR,
            float(sh_auto.yaw_rad[f]),
            0.0,
            x_scale=x_scale,
            volume_ml=534.21,
            cache=cache,
            compute_latent=True,
        )
    t_l4a = (time.perf_counter() - t0) * 1000.0 / float(n)

    # Layer 4 Total (4A + 4B inclusive) on real bg_lock_mode="auto" path
    # (exercises Tier-1 clean plate + bg_lock + foreground decontamination + fused 4-ch cubic remap!)
    t0 = time.perf_counter()
    wres = warp_video_self_refine(
        frames_u8,
        fps=24.0,
        volume_ml=534.21,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_auto,
        motion_override=sim,
        warp_mode="additive",
        bg_lock_mode="auto",
        compact_output=True,
    )
    t_l4_inc = (time.perf_counter() - t0) * 1000.0 / float(n)
    t_l4b_excl = max(0.0, t_l4_inc - t_l4a)

    # Still Canvas (inclusive)
    n_still = 16 if suite == "fast" else 32
    sim_still = simulate_from_activity(534.21, "none", "jump_rope", frames=n_still, fps=24.0, confirm_adult_character=True)
    ref_f32 = frames_u8[:1].astype(np.float32) * (1.0 / 255.0)
    t0 = time.perf_counter()
    _ = warp_still_image_canvas(
        ref_f32,
        sim_still,
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints=poses[:1],
        person_mask=masks[:1],
        bg_lock_mode="external_only",
    )
    t_still = (time.perf_counter() - t0) * 1000.0 / float(n_still)

    # Stage-2 Composite (exclusive)
    base_f32 = (wres.images_rgb.astype(np.float32) * (1.0 / 255.0)) if wres.images_rgb.dtype == np.uint8 else wres.images_rgb
    s2_f32 = np.clip(base_f32 * np.array([1.05, 0.96, 1.03], dtype=np.float32) + 0.02, 0.0, 1.0)
    mask_f32 = (wres.bust_mask.astype(np.float32) * (1.0 / 255.0)) if wres.bust_mask.dtype == np.uint8 else wres.bust_mask
    t0 = time.perf_counter()
    _ = composite_stage2_frames(base_f32, s2_f32, mask_f32, color_match=True)
    t_comp = (time.perf_counter() - t0) * 1000.0 / float(n)

    return {
        "frames": int(n),
        "resolution": f"{dim}x{dim}",
        "bg_lock_mode": "auto",
        "bg_lock_strategy": str(wres.telemetry.get("bg_lock_strategy", "")),
        "bg_lock_applied": bool(wres.telemetry.get("bg_lock_applied", False)),
        "layer2_temporal_ms_per_frame": round(t_l2, 3),
        "layer3_physics_ms_per_frame": round(t_l3, 3),
        "layer4a_svf_ms_per_frame": round(t_l4a, 3),
        "layer4b_warp_render_excl_auto_ms_per_frame": round(t_l4b_excl, 3),
        "layer4_total_incl_auto_ms_per_frame": round(t_l4_inc, 3),
        "still_canvas_ms_per_frame": round(t_still, 3),
        "stage2_composite_ms_per_frame": round(t_comp, 3),
    }


def _print_summary_table(report: dict[str, Any]) -> None:
    print("=" * 104)
    print(f"ComfyUI-NatuPy CPU Benchmark  |  suite={report['suite']}  |  elapsed={report['elapsed_s']:.2f}s  |  peak_rss={report['peak_rss_mib']:.1f} MiB")
    print("=" * 104)

    print("\n[1] 12 Moving FEM Points (of 19 total) EPE & B3/U3 Fidelity (534.21 mL none, mm)")
    print(
        f"  {'View':<13} {'MeanEPE':>8} {'MaxEPE':>8} {'N3Gain':>7} "
        f"{'U3_gt':>7} {'U3_svf':>7} {'B3_gt':>7} {'B3_svf':>7} "
        f"{'GT B3/U3':>9} {'SVF B3/U3':>10} {'minDetJ':>8}"
    )
    for view, d in report["fem_12pt_moving_fidelity"].items():
        print(
            f"  {view:<13} {d['mean_epe_mm']:8.3f} {d['max_epe_mm']:8.3f} {d['n3_v_gain']:7.4f} "
            f"{d['u3_gt_mm']:7.3f} {d['u3_svf_mm']:7.3f} {d['b3_gt_mm']:7.3f} {d['b3_svf_mm']:7.3f} "
            f"{d['gt_b3_over_u3']:9.4f} {d['svf_b3_over_u3']:10.4f} {d['min_det_j']:8.4f}"
        )

    hv = report["high_volume_dynamic_range"]
    print(f"\n[2] High-Volume Dynamic Range (monotonic={hv['strictly_monotonic']}, min_det_j={hv['min_det_j_all']:.4f})")
    print(f"  {'Volume(mL)':<12} {'PeakN3_dY(px)':>14} {'EffDisp(px)':>12} {'minDetJ':>9}")
    for v_str, d in hv["per_volume"].items():
        print(f"  {v_str:<12} {d['peak_rendered_n3_dy_px']:14.3f} {d['effective_disp_px']:12.3f} {d['min_det_j']:9.4f}")

    an = report["anime_lineart_fidelity"]
    print("\n[3] Anime Lineart Fidelity (534.21 mL none)")
    print(
        f"  PSNR={an['mean_psnr_db']:.2f} dB | SSIM={an['mean_ssim']:.4f} | "
        f"LapSharpRatio={an['laplacian_sharpness_ratio']:.4f} | outside_mask_max_diff={an['outside_mask_max_diff']:.4f}"
    )

    jt = report["temporal_jitter_stability"]
    corr_s = f"{jt['rendered_dy_corr']:.5f}" if math.isfinite(float(jt["rendered_dy_corr"])) else "NaN"
    acc_s = f"{jt['rendered_dy_accel_rms_ratio']:.4f}" if math.isfinite(float(jt["rendered_dy_accel_rms_ratio"])) else "NaN"
    print("\n[4] Temporal Stability under Synthetic L1 Keypoint Jitter")
    print(
        f"  valid={jt['valid']} | dy_clean_std={jt['dy_clean_std_px']:.3f} px | dy_jit_std={jt['dy_jit_std_px']:.3f} px | "
        f"dy_mae={jt['dy_mae_px']:.4f} px | dy_corr={corr_s} | accel_rms_ratio={acc_s}"
    )
    print(
        f"  in_jitter_std={jt['input_jitter_std_px']:.3f} px | anchor_mae={jt['anchor_mae_px']:.3f} px | "
        f"static_passthrough={jt['static_jitter_passthrough']}"
    )

    st = report["stage_latencies_ms_per_frame"]
    print(
        f"\n[5] Stage-by-Stage Latency ({st['frames']}f @ {st['resolution']} | "
        f"bg_lock_mode={st['bg_lock_mode']}, strategy={st['bg_lock_strategy']}, applied={st['bg_lock_applied']})"
    )
    print(f"  {'Stage':<60} {'ms/frame':>10}")
    for key, label in (
        ("layer2_temporal_ms_per_frame", "Layer 2 (Temporal) [exclusive]"),
        ("layer3_physics_ms_per_frame", "Layer 3 (Physics) [exclusive]"),
        ("layer4a_svf_ms_per_frame", "Layer 4A (3D SVF only) [exclusive]"),
        ("layer4b_warp_render_excl_auto_ms_per_frame", "Layer 4B (Warp/Render/CleanPlate, auto matte) [exclusive]"),
        ("layer4_total_incl_auto_ms_per_frame", "Layer 4 Total (4A + 4B, auto matte) [inclusive]"),
        ("still_canvas_ms_per_frame", "Still Canvas [inclusive]"),
        ("stage2_composite_ms_per_frame", "Stage-2 Composite [exclusive]"),
    ):
        print(f"  {label:<60} {st[key]:10.3f}")

    print(f"\n[6] Peak RSS: {report['peak_rss_mib']:.1f} MiB")
    print("=" * 104)


def run_benchmark(suite: str = "fast") -> dict[str, Any]:
    t_start = time.perf_counter()
    fem = bench_fem_12pt_moving_fidelity()
    hv = bench_high_volume_dynamic_range(suite)
    anime = bench_anime_lineart_fidelity(suite)
    jitter = bench_temporal_jitter_stability(suite)
    stages = bench_stage_latencies(suite)
    elapsed_s = time.perf_counter() - t_start
    return {
        "suite": suite,
        "elapsed_s": round(elapsed_s, 3),
        "peak_rss_mib": round(_peak_rss_mib(), 2),
        "fem_12pt_moving_fidelity": fem,
        "high_volume_dynamic_range": hv,
        "anime_lineart_fidelity": anime,
        "temporal_jitter_stability": jitter,
        "stage_latencies_ms_per_frame": stages,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ComfyUI-NatuPy pure-CPU deterministic benchmark harness.")
    parser.add_argument("--suite", choices=("fast", "full"), default="fast", help="Benchmark size preset (default: fast).")
    parser.add_argument("--json-out", default="", help="Optional path to write JSON benchmark report.")
    args = parser.parse_args(argv)

    report = run_benchmark(suite=args.suite)
    _print_summary_table(report)
    if args.json_out:
        out_p = Path(args.json_out).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
        tmp_p.write_text(json.dumps(_sanitize_for_json(report), indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(str(tmp_p), str(out_p))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
