"""Manual ROI perception backend & reference-anchored multi-patch tracker helpers (zero Haar/Anime LBP)."""

from __future__ import annotations

import math
import threading
from typing import Any, Callable

import cv2
import numpy as np

from .protocol import (
    AlphaROI,
    FramePerception,
    PersonPerception,
    person_matte_from_full_mask,
)


def build_manual_ref_bank(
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
        crop_f = crop.astype(np.float32)
        if float(np.std(np.diff(crop_f, axis=1))) < 3.0 or float(np.std(np.diff(crop_f, axis=0))) < 3.0:
            continue
        bank.append((crop.copy(), float(x0) - cx0, float(y0) - cy0, pw, ph))
    return bank


def register_manual_ref_patches(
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
        scales = sorted(
            {round(float(np.clip(cur_scale * m, 0.65, 1.60)), 3) for m in (0.94, 0.97, 1.0, 1.03, 1.06, 1.09)}
        )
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


def manual_chest_bbox(
    anchor_x: float,
    anchor_y: float,
    ppm: float,
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    """Construct a generous torso/person box centered around manual chest coordinates for ROI segmentation."""
    half_w = max(90.0, 260.0 * ppm)
    top_h = max(120.0, 420.0 * ppm)
    bot_h = max(90.0, 320.0 * ppm)
    x0 = max(0.0, anchor_x - half_w)
    x1 = min(float(width), anchor_x + half_w)
    y0 = max(0.0, anchor_y - top_h)
    y1 = min(float(height), anchor_y + bot_h)
    return (x0, y0, x1, y1)


class ManualPerceptionBackend:
    """Manual explicit chest_xy backend (zero Haar/Anime LBP cascades, optional PP-HumanSegV2-Lite ROI matte)."""

    def __init__(
        self,
        *,
        manual_chest_x: float = 0.56,
        manual_chest_y: float = 0.74,
        manual_px_per_mm: float = 0.0,
        view_angle: str = "auto",
        bg_lock_mode: str = "auto",
        seg_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._manual_chest_x = float(manual_chest_x)
        self._manual_chest_y = float(manual_chest_y)
        self._manual_px_per_mm = float(manual_px_per_mm)
        self._view_angle = view_angle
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
        n, h, w = frames_u8_rgb.shape[:3]
        ppm = float(self._manual_px_per_mm) if self._manual_px_per_mm > 0.0 else float(np.clip(h / 620.0, 0.25, 3.0))
        cx0 = float(self._manual_chest_x) * w
        cy0 = float(self._manual_chest_y) * h
        if self._view_angle == "side_right":
            yaw0 = math.pi * 0.5
        elif self._view_angle == "side_left":
            yaw0 = -math.pi * 0.5
        else:
            yaw0 = 0.0

        bbox0 = manual_chest_bbox(cx0, cy0, ppm, w, h)
        need_onnx_seg = (
            bool(run_segmentation)
            and external_person_mask is None
            and self._bg_lock_mode == "auto"
        )
        zero_xy = np.zeros((17, 2), dtype=np.float32)
        zero_cf = np.zeros(17, dtype=np.float32)

        # Return frame-0 manual observation; temporal/pipeline propagates via DIS + ref-anchored patches.
        # Optionally compute per-frame mattes here on demand (skipped if off/external_only).
        out: list[FramePerception] = []
        for t in range(n):
            matte: AlphaROI | None = None
            if external_person_mask is not None:
                matte = person_matte_from_full_mask(
                    external_person_mask[t],
                    bbox0,
                    is_external=True,
                    preserve_native_res=True,
                )
            elif need_onnx_seg and t == 0:
                seg = self._get_seg()
                matte = seg.segment_person_roi(frames_u8_rgb[t], bbox0)
            people = (
                [
                    PersonPerception(
                        bbox_xyxy=bbox0,
                        det_score=1.0,
                        kpts_xy=zero_xy,
                        kpts_conf=zero_cf,
                        person_matte=matte,
                        source="manual",
                        manual_anchor_xy=(cx0, cy0),
                        manual_px_per_mm=ppm,
                        manual_yaw_rad=yaw0,
                        has_torso_anchor=True,
                    )
                ]
                if t == 0
                else []
            )
            out.append(FramePerception(frame_idx=t, people=people, bg_alpha_override=matte))
        return out

    def segment_frame(self, frame_u8_rgb: np.ndarray, bbox_xyxy: tuple[float, float, float, float]) -> AlphaROI | None:
        if self._bg_lock_mode != "auto":
            return None
        seg = self._get_seg()
        return seg.segment_person_roi(frame_u8_rgb, bbox_xyxy)

    def close(self) -> None:
        with self._seg_lock:
            if self._seg_fn is not None:
                close_fn = getattr(self._seg_fn, "close", None)
                if callable(close_fn):
                    close_fn()
                self._seg_fn = None
