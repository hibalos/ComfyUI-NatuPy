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
    # Place rigid torso reference patches across 3 spatially distinct anatomical bands
    # strictly off the deforming breast domes:
    # - Band 0 (high clavicle / upper-shoulder, dy = -145 mm): well above bust; anchors low-chest framing (chest_y >= 0.80)
    # - Band 1 (upper sternum, dy = -82 mm): rigid mid-upper torso anchor
    # - Band 2 (lower ribcage below IMF, dy = +115 mm): strictly below breast domes
    offsets_mm = (
        (-36.0, -145.0),
        (0.0, -145.0),
        (36.0, -145.0),
        (-40.0, -82.0),
        (0.0, -82.0),
        (45.0, -82.0),
        (-40.0, 115.0),
        (0.0, 115.0),
        (45.0, 115.0),
    )
    bank: list[tuple[np.ndarray, float, float, int, int]] = []
    has_core_torso_patch = False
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
        if dy_mm > -115.0:
            has_core_torso_patch = True
        bank.append((crop.copy(), float(x0) - cx0, float(y0) - cy0, pw, ph))
    # Never rely solely on high-clavicle Band 0 (-145 mm) when neither core torso band
    # (-82 mm upper sternum or +115 mm lower ribcage) has any 2D texture: on flat/1D-textured
    # torsos, Band 0 alone can graze background above the shoulders and trigger false tracking loss.
    if not has_core_torso_patch:
        return []
    return bank


def _subpixel_peak_3x3(res: np.ndarray, bx: int, by: int) -> tuple[float, float]:
    """3x3 parabolic sub-pixel peak refinement around matchTemplate argmax (clamped to [-0.5, 0.5])."""
    rh, rw = res.shape[:2]
    if not (1 <= bx <= rw - 2 and 1 <= by <= rh - 2):
        return (0.0, 0.0)
    p = res[by - 1 : by + 2, bx - 1 : bx + 2]
    if not bool(np.all(np.isfinite(p))):
        return (0.0, 0.0)
    gx = float((p[0, 2] - p[0, 0]) + (p[1, 2] - p[1, 0]) + (p[2, 2] - p[2, 0])) / 6.0
    gy = float((p[2, 0] - p[0, 0]) + (p[2, 1] - p[0, 1]) + (p[2, 2] - p[0, 2])) / 6.0
    hxx = float(
        (p[0, 0] - 2.0 * p[0, 1] + p[0, 2])
        + (p[1, 0] - 2.0 * p[1, 1] + p[1, 2])
        + (p[2, 0] - 2.0 * p[2, 1] + p[2, 2])
    ) / 3.0
    hyy = float(
        (p[0, 0] - 2.0 * p[1, 0] + p[2, 0])
        + (p[0, 1] - 2.0 * p[1, 1] + p[2, 1])
        + (p[0, 2] - 2.0 * p[1, 2] + p[2, 2])
    ) / 3.0
    hxy = float(p[2, 2] - p[2, 0] - p[0, 2] + p[0, 0]) * 0.25
    det = hxx * hyy - hxy * hxy
    if hxx >= -1e-6 or hyy >= -1e-6 or det <= 1e-10:
        return (0.0, 0.0)
    dx = -(hyy * gx - hxy * gy) / det
    dy = -(hxx * gy - hxy * gx) / det
    if not (math.isfinite(dx) and math.isfinite(dy)):
        return (0.0, 0.0)
    return (max(-0.5, min(0.5, dx)), max(-0.5, min(0.5, dy)))


def _band_id_from_patch(rel_y: float, ph: int, ppm: float) -> int:
    """Infer anatomical band from a 5-tuple bank entry's vertical center offset (mm).

    0: high clavicle / upper-shoulder (dy <= -115 mm)
    1: upper sternum (-115 mm < dy < +20 mm)
    2: lower ribcage below IMF (dy >= +20 mm)
    """
    center_dy_mm = (float(rel_y) + 0.5 * float(ph)) / max(float(ppm), 1e-6)
    if center_dy_mm <= -115.0:
        return 0
    if center_dy_mm < 20.0:
        return 1
    return 2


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
    pred_is_dis: bool = True,
) -> tuple[bool, float, float, float, float, int, float, float]:
    """Match a manual reference patch bank around (pred_x, pred_y) with 3-band consensus, margin & optional zoom.

    Returns (accepted, corr_dx, corr_dy, max_ncc, med_ncc, n_inliers, min_margin, best_scale).
    """
    h, w = frame_gray.shape[:2]
    n_bank = len(bank)
    if n_bank < 2:
        return (False, 0.0, 0.0, 0.0, 0.0, 0, 0.0, cur_scale)
    min_agree = 3 if n_bank >= 4 else 2
    base_r = max(28, min(96, int(round(75.0 * ppm))))
    search_r = min(140, int(round(1.6 * base_r))) if wide_search else base_r

    base_scale = round(float(np.clip(cur_scale, 0.65, 1.60)), 3)
    if multi_scale:
        # Symmetric reciprocal scale sweep around cur_scale
        shifted_scales = sorted(
            {
                sc
                for sc in (
                    round(float(np.clip(cur_scale * m, 0.65, 1.60)), 3)
                    for m in (1.0 / 1.08, 1.0 / 1.04, 1.04, 1.08)
                )
                if sc != base_scale
            }
        )
    else:
        shifted_scales = []

    Vote = tuple[float, float, float, float, int, float]
    MatchOut = tuple[bool, float, float, float, float, int, float, float]

    def _match_at_scale(sc: float) -> tuple[MatchOut, float | None]:
        torso_w = max(80.0, 210.0 * ppm * sc)
        spread_thr = max(4.0, 0.04 * torso_w)
        tight_thr = min(spread_thr, max(1.2, min(1.6, 0.008 * torso_w)))
        band_rigid_spr = min(2.5, 0.5 * spread_thr)
        max_step_disp = float(search_r) * 1.10
        all_peaks: list[float] = []
        votes: list[Vote] = []
        searchable_by_band = {0: 0, 1: 0, 2: 0}
        for item in bank:
            tmpl, rel_x, rel_y, pw, ph = item[:5]
            band_id = int(item[5]) if len(item) >= 6 else _band_id_from_patch(rel_y, ph, ppm)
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
            if band_id in searchable_by_band:
                searchable_by_band[band_id] += 1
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
            sub_dx, sub_dy = _subpixel_peak_3x3(res, bx, by)
            supp_r = max(6, min(pw_s, ph_s) // 3)
            ry0_s, ry1_s = max(0, by - supp_r), min(res.shape[0], by + supp_r + 1)
            rx0_s, rx1_s = max(0, bx - supp_r), min(res.shape[1], bx + supp_r + 1)
            res[ry0_s:ry1_s, rx0_s:rx1_s] = -1.0
            second_v = float(res.max()) if res.size > 0 else -1.0
            margin_i = float(best_v) - max(second_v, -1.0)
            dx_i = (float(sx0 + bx) + sub_dx - pred_x) - rel_x_s
            dy_i = (float(sy0 + by) + sub_dy - pred_y) - rel_y_s
            if best_v >= 0.58 and margin_i >= 0.05 and math.hypot(dx_i, dy_i) <= max_step_disp:
                votes.append((dx_i, dy_i, float(best_v), margin_i, band_id, float(rel_x_s)))

        max_ncc = max(all_peaks) if all_peaks else 0.0
        med_ncc = float(np.median(all_peaks)) if all_peaks else 0.0
        if len(votes) < min_agree:
            return ((False, 0.0, 0.0, max_ncc, med_ncc, 0, 0.0, sc), None)

        by_band: dict[int, list[Vote]] = {}
        for v in votes:
            by_band.setdefault(v[4], []).append(v)

        # Compute per-band internal consensus: (bdx, bdy, med_ncc, min_margin, max_spread, inliers)
        band_reps: dict[int, tuple[float, float, float, float, float, list[Vote]]] = {}
        for b_id, b_votes in by_band.items():
            b_med_dx = float(np.median([v[0] for v in b_votes]))
            b_med_dy = float(np.median([v[1] for v in b_votes]))
            b_inl = [v for v in b_votes if math.hypot(v[0] - b_med_dx, v[1] - b_med_dy) <= spread_thr]
            if not b_inl:
                continue
            bdx = float(np.median([v[0] for v in b_inl]))
            bdy = float(np.median([v[1] for v in b_inl]))
            bncc = float(np.median([v[2] for v in b_inl]))
            bmar = min(v[3] for v in b_inl)
            bspr = max(math.hypot(v[0] - bdx, v[1] - bdy) for v in b_inl)
            band_reps[b_id] = (bdx, bdy, bncc, bmar, bspr, b_inl)

        if not band_reps:
            return ((False, 0.0, 0.0, max_ncc, med_ncc, 0, 0.0, sc), None)

        def _bdist(ba: int, bb: int) -> float:
            ra, rb = band_reps[ba], band_reps[bb]
            return math.hypot(ra[0] - rb[0], ra[1] - rb[1])

        def _combine(b_ids: list[int]) -> tuple[float, float, list[Vote]]:
            inl = [v for b in b_ids for v in band_reps[b][5]]
            if len(b_ids) >= 2 and all(len(band_reps[b][5]) >= 2 for b in b_ids):
                # Equal per-band weight: median across 3 bands or equal average across 2 bands
                # prevents a 3-patch band from outvoting a 2-patch rigid band.
                cdx = float(np.median([band_reps[b][0] for b in b_ids]))
                cdy = float(np.median([band_reps[b][1] for b in b_ids]))
                return (cdx, cdy, inl)
            return (float(np.median([v[0] for v in inl])), float(np.median([v[1] for v in inl])), inl)

        active = sorted(band_reps.keys())
        chosen_bands: list[int] | None = None

        if len(active) == 3:
            b0, b1, b2 = active
            d01 = _bdist(b0, b1)
            d02 = _bdist(b0, b2)
            d12 = _bdist(b1, b2)
            if d01 <= spread_thr and d02 <= spread_thr and d12 <= spread_thr:
                # If two bands agree tightly while the third drifted beyond tight_thr (e.g., mild bust bounce),
                # drop the single outlier band so it cannot pull the consensus.
                if d02 <= tight_thr and d01 > tight_thr and d12 > tight_thr and (
                    len(band_reps[b0][5]) + len(band_reps[b2][5]) >= min_agree
                ):
                    chosen_bands = [b0, b2]
                elif d12 <= tight_thr and d01 > tight_thr and d02 > tight_thr and (
                    len(band_reps[b1][5]) + len(band_reps[b2][5]) >= min_agree
                ):
                    chosen_bands = [b1, b2]
                elif d01 <= tight_thr and d02 > tight_thr and d12 > tight_thr and (
                    len(band_reps[b0][5]) + len(band_reps[b1][5]) >= min_agree
                ):
                    chosen_bands = [b0, b1]
                else:
                    chosen_bands = [b0, b1, b2]
            else:
                pairs: list[tuple[tuple[int, int, int, int, float, float], list[int]]] = []
                for pa, pb, dab in ((b0, b2, d02), (b0, b1, d01), (b1, b2, d12)):
                    n_pair = len(band_reps[pa][5]) + len(band_reps[pb][5])
                    if dab <= spread_thr and n_pair >= min_agree:
                        both_multi = int(len(band_reps[pa][5]) >= 2 and len(band_reps[pb][5]) >= 2)
                        is_tight = int(dab <= tight_thr)
                        outer_bonus = int(pa == 0 and pb == 2)
                        avg_ncc = 0.5 * (band_reps[pa][2] + band_reps[pb][2])
                        pairs.append(((both_multi, is_tight, outer_bonus, n_pair, -dab, avg_ncc), [pa, pb]))
                if pairs:
                    pairs.sort(key=lambda item: item[0], reverse=True)
                    chosen_bands = pairs[0][1]
        elif len(active) == 2:
            ba, bb = active
            dab = _bdist(ba, bb)
            if 1 in (ba, bb):
                # One outer rigid band (0: high clavicle or 2: lower ribcage) vs bust-adjacent band (1: upper sternum)
                b_outer = ba if bb == 1 else bb
                b_bust = 1
                r_out = band_reps[b_outer]
                r_bust = band_reps[b_bust]
                outer_rigid_ok = (
                    len(r_out[5]) >= 2
                    and r_out[4] <= band_rigid_spr
                    and r_out[2] >= 0.65
                    and r_out[3] >= 0.05
                )
                if dab <= tight_thr and (len(r_out[5]) + len(r_bust[5]) >= min_agree):
                    chosen_bands = [ba, bb]
                else:
                    # Reconcile conflicting bands using independent DIS sternum-flow prediction residuals
                    # (r_out[0:2] and r_bust[0:2] are corrections relative to pred_x, pred_y):
                    # Band 0 (-145 mm) can graze stationary background above a moving torso in low framing!
                    dist_out = math.hypot(r_out[0], r_out[1])
                    dist_bust = math.hypot(r_bust[0], r_bust[1])
                    bust_rigid_ok = (
                        len(r_bust[5]) >= 2
                        and r_bust[4] <= band_rigid_spr
                        and r_bust[2] >= 0.65
                        and r_bust[3] >= 0.05
                    )
                    # Band 0 (-145 mm) sits near the upper torso/background boundary; ONLY let Band 0
                    # override core upper-sternum Band 1 when pred_x/pred_y is an active, uninterrupted
                    # DIS sternum prediction (pred_is_dis=True and not wide_search) AND Band 0 agrees
                    # tightly with DIS while beating Band 1 cleanly (e.g. bust-bounce leaking into Band 1).
                    # During post-occlusion reacquisition (frozen search position or interrupted DIS),
                    # pred_x/pred_y is NOT independent DIS flow, so core torso Band 1 takes precedence!
                    pred_trusted = bool(pred_is_dis) and (not wide_search)
                    band0_wins_dis = (
                        b_outer == 0
                        and pred_trusted
                        and outer_rigid_ok
                        and dist_out <= tight_thr
                        and (dist_out + 0.5) < dist_bust
                    )
                    band1_wins_dis = (
                        b_outer == 0
                        and bust_rigid_ok
                        and not band0_wins_dis
                        and ((not pred_trusted) or dist_bust <= band_rigid_spr or dist_bust <= dist_out + 0.5)
                    )
                    if band1_wins_dis and (len(r_bust[5]) >= min_agree or len(r_out[5]) >= 2):
                        chosen_bands = [b_bust]
                    elif (
                        outer_rigid_ok
                        and (b_outer == 2 or band0_wins_dis)
                        and (len(r_out[5]) >= min_agree or len(r_bust[5]) >= 2)
                    ):
                        # Outer band is lower ribcage (Band 2, inside torso) or Band 0 tightly corroborated
                        # by DIS prediction while Band 1 drifted.
                        chosen_bands = [b_outer]
                    elif dab <= spread_thr and (len(r_out[5]) + len(r_bust[5]) >= min_agree):
                        chosen_bands = [ba, bb]
                    elif len(r_bust[5]) >= min_agree and r_bust[4] <= spread_thr:
                        chosen_bands = [b_bust]
                    elif outer_rigid_ok and len(r_out[5]) >= min_agree:
                        chosen_bands = [b_outer]
            else:
                # Both active bands are outer rigid bands (0 & 2)
                if dab <= spread_thr and (len(band_reps[ba][5]) + len(band_reps[bb][5]) >= min_agree):
                    chosen_bands = [ba, bb]
                else:
                    cands = [
                        (
                            (int(band_reps[b][4] <= band_rigid_spr), len(band_reps[b][5]), band_reps[b][2]),
                            [b],
                        )
                        for b in (ba, bb)
                        if len(band_reps[b][5]) >= min_agree
                    ]
                    if cands:
                        cands.sort(key=lambda item: item[0], reverse=True)
                        chosen_bands = cands[0][1]
        else:
            b_only = active[0]
            # Guard against static-background hijack by Band 0 alone when both core torso bands were
            # searchable in-frame with >= 4 textured patches and yielded zero valid votes.
            core_searchable = searchable_by_band[1] + searchable_by_band[2]
            if not (b_only == 0 and core_searchable >= 4) and len(band_reps[b_only][5]) >= min_agree:
                chosen_bands = [b_only]

        if not chosen_bands:
            best_n = max(len(r[5]) for r in band_reps.values())
            return ((False, 0.0, 0.0, max_ncc, med_ncc, best_n, 0.0, sc), None)

        corr_dx, corr_dy, inliers = _combine(chosen_bands)
        min_margin = min(v[3] for v in inliers)

        x_spread: float | None = None
        if len(inliers) >= 2:
            rxs = [v[5] for v in inliers]
            if (max(rxs) - min(rxs)) >= max(12.0, 20.0 * ppm * sc):
                dxs = [v[0] for v in inliers]
                x_spread = max(dxs) - min(dxs)

        return ((True, corr_dx, corr_dy, max_ncc, med_ncc, len(inliers), min_margin, sc), x_spread)

    base_out, base_x_spread = _match_at_scale(base_scale)
    if not multi_scale or not shifted_scales:
        return base_out

    best_acc: MatchOut | None = None
    best_rej: MatchOut | None = None
    for sc in shifted_scales:
        out, out_x_spread = _match_at_scale(sc)
        if out[0]:
            if base_out[0]:
                # Real isotropic zoom improves template NCC without inflating horizontal X spread,
                # or strictly reduces horizontal X spread without degrading NCC. Reject fake scale
                # shifts that only merge vertical inter-band bust shear on an unscaled frame.
                x_not_worse = (
                    out_x_spread is None
                    or base_x_spread is None
                    or out_x_spread <= base_x_spread + 1.0
                )
                ncc_improved = x_not_worse and (out[4] > base_out[4] + 0.015)
                x_improved = (
                    out_x_spread is not None
                    and base_x_spread is not None
                    and out[4] >= base_out[4] - 0.01
                    and out_x_spread < base_x_spread - 0.5
                )
                if not (ncc_improved or x_improved):
                    continue
            if best_acc is None or (out[5], out[4]) > (best_acc[5], best_acc[4]):
                best_acc = out
        else:
            if best_rej is None or out[4] > best_rej[4]:
                best_rej = out

    if best_acc is not None:
        return best_acc
    if base_out[0]:
        return base_out
    return best_rej or base_out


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
        self._closed = False

    def _get_seg(self) -> Any:
        seg = self._seg_fn
        if seg is not None:
            return seg
        with self._seg_lock:
            if self._closed:
                raise RuntimeError("ManualPerceptionBackend has been closed.")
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
        if self._closed:
            raise RuntimeError("ManualPerceptionBackend has been closed.")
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
            and self._bg_lock_mode in ("auto", "strict_interior")
        )
        zero_xy = np.zeros((17, 2), dtype=np.float32)
        zero_cf = np.zeros(17, dtype=np.float32)

        # Return frame-0 manual observation; temporal/pipeline propagates via DIS + ref-anchored patches.
        # Skip unread per-frame bg_alpha_override matte extraction for t > 0.
        out: list[FramePerception] = []
        for t in range(n):
            matte: AlphaROI | None = None
            if t == 0:
                if external_person_mask is not None:
                    matte = person_matte_from_full_mask(
                        external_person_mask[0],
                        bbox0,
                        is_external=True,
                        preserve_native_res=True,
                    )
                elif need_onnx_seg:
                    seg = self._get_seg()
                    matte = seg.segment_person_roi(frames_u8_rgb[0], bbox0)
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
        if self._closed:
            raise RuntimeError("ManualPerceptionBackend has been closed.")
        if self._bg_lock_mode not in ("auto", "strict_interior"):
            return None
        seg = self._get_seg()
        return seg.segment_person_roi(frame_u8_rgb, bbox_xyxy)

    def close(self) -> None:
        had_seg = False
        with self._seg_lock:
            self._closed = True
            if self._seg_fn is not None:
                close_fn = getattr(self._seg_fn, "close", None)
                if callable(close_fn):
                    close_fn()
                self._seg_fn = None
                had_seg = True
        if had_seg:
            from .onnx_cpu import trim_process_heap

            trim_process_heap()
