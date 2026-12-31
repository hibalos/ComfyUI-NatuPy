"""Still-image canvas warping (Layer 4) using AlphaROI / PP-HumanSegV2-Lite + Telea background plate inpaint."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from ..advisor import AdvisorResult, apply_monotonic_advice_for_shot
from ..perception.protocol import normalize_external_person_mask
from ..physics import MOVING_CONTROL_POINTS, MotionSimulationResult
from ..prompt_gate import check_minor_guard
from ..temporal.fail_closed import evaluate_matte_health
from ..temporal.occlusion import compute_chest_occ_coverage_fast, normalize_external_occlusion_mask
from ..temporal.pipeline import TrackAnalysisResult, analyze_video_track
from .bg_lock import alpha_roi_to_full_mask, compute_bg_lock_from_alpha_roi
from .pipeline import (
    BG_LOCK_MODES,
    WarpResult,
    _check_strict_advisor_coverage,
    _enforce_advisor_on_sim,
    _extract_external_alpha_roi,
    _native_person_matte_from_full_mask,
    _passthrough_result,
    _pose_dict_to_coco17,
    _raw_person_mask_has_non_finite,
    _tilt_rad_for_yaw,
    _validate_or_retrack_target,
)
from .render import (
    _build_person_field_roi,
    _compute_occlusion_weights_with_hysteresis,
    _finalize_and_remap_roi,
    _warp_single_frame_float32,
    group_latent_mask_temporal,
)
from .tps import (
    _SingleSideTPSBasis,
    _active_sides_for_weights,
    _build_single_side_tps_basis,
    _project_3d_to_canonical_mm,
    _project_n3_apex_xy,
    _side_visibility_weights_for_yaw,
    _thorax_origin_from_anchor,
    get_canonical_rest,
)


def warp_still_image_canvas(
    ref_image_rgb_f32: np.ndarray,
    sim: MotionSimulationResult,
    *,
    confirm_adult_character: bool = False,
    confirm_generated_or_cg: bool = False,
    enable_gate: bool = True,
    prompt: str = "",
    track: TrackAnalysisResult | None = None,
    advice: AdvisorResult | None = None,
    advisor_result: AdvisorResult | None = None,
    occlusion_mask: np.ndarray | None = None,
    person_mask: np.ndarray | None = None,
    bg_lock_mode: str = "auto",
    model_dir: str | None = None,
    offline: bool = False,
    target_track: int = -1,
    warp_strength: float = 1.0,
    thorax_scale: float = 0.72,
    video_vae_stride: str = "pixel_1x",
    roi_mode: str = "auto",
    view_angle: str = "auto",
    pose_keypoints: Any = None,
    pose_keypoints_json: str = "",
    manual_chest_x: float = 0.56,
    manual_chest_y: float = 0.74,
    manual_px_per_mm: float = 0.0,
    chest_tilt_deg: float = 0.0,
    render_debug: bool = False,
) -> WarpResult:
    """Build an N-frame physics-warped canvas video from a single still image + NATUPY_MOTION (ZERO GrabCut!)."""
    if bg_lock_mode not in BG_LOCK_MODES:
        raise ValueError(f"Unknown bg_lock_mode {bg_lock_mode!r}; expected one of {BG_LOCK_MODES}.")

    eff_advice = advisor_result if advisor_result is not None else advice
    arr = np.asarray(ref_image_rgb_f32, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[None, ...]
    ref_batch = arr[:1]
    _, h, w, _ = ref_batch.shape

    minor_hit = check_minor_guard(prompt or "")
    if minor_hit is not None:
        return _passthrough_result(ref_batch, f"BLOCKED_MINOR_OR_AMBIGUOUS_AGE ({minor_hit})")
    if not enable_gate:
        return _passthrough_result(ref_batch, "SKIPPED_DISABLED_BY_UPSTREAM_GATE")
    if confirm_adult_character is not True:
        return _passthrough_result(ref_batch, "SKIPPED_ADULT_NOT_CONFIRMED")
    if confirm_generated_or_cg is not True:
        return _passthrough_result(ref_batch, "SKIPPED_GENERATED_OR_CG_NOT_CONFIRMED")

    adv_allow, adv_veto, eff_condition, eff_strength, adv_cautious_occ = apply_monotonic_advice_for_shot(
        0, sim.condition, float(warp_strength), eff_advice
    )
    if not adv_allow:
        return _passthrough_result(ref_batch, f"SKIPPED_BY_ADVISOR: {adv_veto}")

    sim = _enforce_advisor_on_sim(sim, eff_condition)
    eff_person_mask = person_mask if bg_lock_mode != "off" else None
    if eff_person_mask is not None and _raw_person_mask_has_non_finite(eff_person_mask):
        return _passthrough_result(ref_batch, "SKIPPED_MATTE_COLLAPSE: matte_non_finite")
    ext_person_1 = normalize_external_person_mask(eff_person_mask, 1, h, w) if eff_person_mask is not None else None
    if ext_person_1 is not None and not bool(np.all(np.isfinite(ext_person_1))):
        return _passthrough_result(ref_batch, "SKIPPED_MATTE_COLLAPSE: matte_non_finite")

    supplied_track = track is not None and track.height == h and track.width == w and track.frames >= 1
    pre_track = track if supplied_track else None
    reused_track = False
    did_retrack = False
    if supplied_track:
        assert track is not None
        tr, reused_track, tt_err = _validate_or_retrack_target(
            track,
            target_track,
            arr=ref_batch,
            fps=sim.fps,
            pose_keypoints=pose_keypoints,
            pose_keypoints_json=pose_keypoints_json,
            occlusion_mask=occlusion_mask,
            person_mask=eff_person_mask,
            bg_lock_mode=bg_lock_mode,
            model_dir=model_dir,
            offline=offline,
            roi_mode=roi_mode,
            view_angle=view_angle,
            camera_stabilize=False,
            manual_chest_x=manual_chest_x,
            manual_chest_y=manual_chest_y,
            manual_px_per_mm=manual_px_per_mm,
            chest_tilt_deg=chest_tilt_deg,
        )
        if tt_err is not None or tr is None:
            return _passthrough_result(ref_batch, tt_err or "SKIPPED_INVALID_TARGET_TRACK")
        did_retrack = not reused_track
    else:
        tr = analyze_video_track(
            ref_batch,
            fps=sim.fps,
            pose_keypoints=pose_keypoints,
            pose_keypoints_json=pose_keypoints_json,
            occlusion_mask=occlusion_mask,
            person_mask=eff_person_mask,
            bg_lock_mode=bg_lock_mode,
            model_dir=model_dir,
            offline=offline,
            target_track=target_track,
            roi_mode=roi_mode,
            view_angle=view_angle,
            camera_stabilize=False,
            manual_chest_x=manual_chest_x,
            manual_chest_y=manual_chest_y,
            manual_px_per_mm=manual_px_per_mm,
            chest_tilt_deg=chest_tilt_deg,
            render_debug=False,
        )
    if not tr.has_eligible_subject:
        return _passthrough_result(ref_batch, tr.reason, {"track": tr.to_summary_dict()})

    strict_cov_err = _check_strict_advisor_coverage(
        tr,
        eff_advice,
        want_all_people=False,
        min_shot_len=1,
        retracked=did_retrack,
        pre_track=pre_track,
    )
    if strict_cov_err is not None:
        return _passthrough_result(
            ref_batch,
            strict_cov_err,
            {"advisor": eff_advice.to_dict() if eff_advice else None},
        )

    shot0 = next((s for s in tr.shots if s.start <= 0 < s.end), None)
    if shot0 is None or not shot0.eligible:
        reason = (
            shot0.reason if shot0 is not None else "SKIPPED_FRAME0_SHOT_INELIGIBLE"
        ) or "SKIPPED_FRAME0_SHOT_INELIGIBLE"
        return _passthrough_result(ref_batch, reason, {"track": tr.to_summary_dict()})
    if (shot0.person_count > 1 or len(shot0.sub_tracks) > 1) and shot0.selected_track < 0:
        return _passthrough_result(
            ref_batch,
            "SKIPPED_MULTI_PERSON_NO_TARGET: frame-0 shot contains multiple people; set target_track >= 0.",
            {"track": tr.to_summary_dict()},
        )
    shot = shot0

    if tr.occ_patches is not None and tr.occlusion_mask.size == 0:
        occ0 = np.zeros((h, w), dtype=np.float32)
        p0 = tr.occ_patches[0] if len(tr.occ_patches) > 0 else None
        if p0 is not None:
            px0, py0, px1, py1, pa = p0
            occ0[py0:py1, px0:px1] = pa.astype(np.float32) * np.float32(1.0 / 255.0) if pa.dtype == np.uint8 else pa
    else:
        occ0 = (
            tr.occlusion_mask[0].astype(np.float32) * (1.0 / 255.0)
            if tr.occlusion_mask.dtype == np.uint8
            else tr.occlusion_mask[0]
        )
    if occlusion_mask is not None:
        ext_m = normalize_external_occlusion_mask(occlusion_mask, 1, h, w)
        occ_ref = np.maximum(occ0, ext_m[0]) if ext_m is not None else occ0
        has_ext_occ = True
    else:
        occ_ref = occ0
        has_ext_occ = tr.has_external_matte

    ppm = float(shot.px_per_mm)
    yaw0 = float(shot.yaw_rad[0])
    cov0 = compute_chest_occ_coverage_fast(
        occ_ref, float(shot.anchor_x_px[0]), float(shot.anchor_y_px[0]), shot.anchor_type, yaw0, ppm
    )
    w_occ0 = float(
        _compute_occlusion_weights_with_hysteresis(
            np.array([cov0], dtype=np.float32),
            np.array([False], dtype=bool),
            has_external_matte=has_ext_occ,
            cautious_occlusion=adv_cautious_occ,
        )[0]
    )
    eff_w_track = (
        shot.w_track_no_matte
        if (
            bg_lock_mode == "off"
            and getattr(shot, "w_track_no_matte", None) is not None
            and len(shot.w_track_no_matte) > 0
        )
        else shot.w_track
    )
    w_still = float(eff_w_track[0]) * float(shot.w_yaw[0]) * float(shot.w_pose[0]) * float(shot.w_visible[0]) * w_occ0
    if w_still <= 1e-6:
        return _passthrough_result(
            ref_batch,
            (
                f"SKIPPED_STILL_EXCLUSION_GATE: frame-0 weight is zero "
                f"(w_yaw={shot.w_yaw[0]:.2f}, w_pose={shot.w_pose[0]:.2f}, w_vis={shot.w_visible[0]:.2f}, w_occ={w_occ0:.2f})."
            ),
            {"w_yaw": float(shot.w_yaw[0]), "w_pose": float(shot.w_pose[0]), "w_visible": float(shot.w_visible[0]), "w_occ": w_occ0},
        )

    # Resolve foreground alpha matte from AlphaROI / external person_mask / PP-HumanSegV2-Lite (ZERO GrabCut!)
    ref_u8 = np.clip(np.round(ref_batch[0] * 255.0), 0, 255).astype(np.uint8)
    matte_source = "none"
    matte0 = shot.person_mattes[0] if shot.person_mattes else None
    k_xy0, k_cf0 = _pose_dict_to_coco17(shot.pose_per_frame[0] if shot.pose_per_frame else None)
    ext_full_hw: np.ndarray | None = None
    if bg_lock_mode == "off":
        fg_bin = np.ones((h, w), dtype=np.float32)
        matte_source = "off"
    elif ext_person_1 is not None:
        ext_raw = ext_person_1[0]
        if not bool(np.all(np.isfinite(ext_raw))):
            return _passthrough_result(ref_batch, "SKIPPED_MATTE_COLLAPSE: matte_non_finite")
        ax0, ay0 = float(shot.anchor_x_px[0]), float(shot.anchor_y_px[0])
        ppm0 = max(ppm, 0.15)
        bb0 = (
            max(0.0, ax0 - 260.0 * ppm0),
            max(0.0, ay0 - 420.0 * ppm0),
            min(float(w), ax0 + 260.0 * ppm0),
            min(float(h), ay0 + 320.0 * ppm0),
        )
        ext_roi0 = _native_person_matte_from_full_mask(ext_raw, bb0, kpts_xy=k_xy0, kpts_conf=k_cf0)
        ok_m, m_reason, _ = evaluate_matte_health(ext_roi0, k_xy0, k_cf0)
        if not ok_m:
            return _passthrough_result(ref_batch, f"SKIPPED_MATTE_COLLAPSE: {m_reason}")
        fg_bin = ext_raw
        ext_full_hw = ext_raw
        matte_source = "external_person_mask"
    elif bg_lock_mode == "external_only":
        if matte0 is None or not bool(getattr(matte0, "is_external", False)):
            return _passthrough_result(ref_batch, "SKIPPED_MATTE_COLLAPSE: external_only_missing_person_mask")
        ok_m, m_reason, _ = evaluate_matte_health(matte0, k_xy0, k_cf0)
        if not ok_m:
            return _passthrough_result(ref_batch, f"SKIPPED_MATTE_COLLAPSE: {m_reason}")
        ext_full_hw = _extract_external_alpha_roi(matte0, 0, 0, w, h)
        fg_bin = ext_full_hw if ext_full_hw is not None else alpha_roi_to_full_mask(matte0, h, w)
        matte_source = "alpha_roi"
    elif matte0 is not None:
        ok_m, m_reason, _ = evaluate_matte_health(matte0, k_xy0, k_cf0)
        if not ok_m:
            return _passthrough_result(ref_batch, f"SKIPPED_MATTE_COLLAPSE: {m_reason}")
        if bool(getattr(matte0, "is_external", False)):
            ext_full_hw = _extract_external_alpha_roi(matte0, 0, 0, w, h)
        fg_bin = ext_full_hw if ext_full_hw is not None else alpha_roi_to_full_mask(matte0, h, w)
        matte_source = "alpha_roi"
    elif bg_lock_mode == "auto" and not reused_track:
        from ..perception.onnx_cpu import segment_person_roi

        ax0, ay0 = float(shot.anchor_x_px[0]), float(shot.anchor_y_px[0])
        bb = (
            max(0.0, ax0 - 260.0 * ppm),
            max(0.0, ay0 - 420.0 * ppm),
            min(float(w), ax0 + 260.0 * ppm),
            min(float(h), ay0 + 320.0 * ppm),
        )
        matte_s = segment_person_roi(ref_u8, bb, model_dir=model_dir, offline=offline)
        ok_m, m_reason, _ = evaluate_matte_health(matte_s, k_xy0, k_cf0)
        if not ok_m:
            return _passthrough_result(ref_batch, f"SKIPPED_MATTE_COLLAPSE: {m_reason}")
        matte0 = matte_s
        fg_bin = alpha_roi_to_full_mask(matte_s, h, w)
        matte_source = "pphumanseg_v2_lite"
    else:
        return _passthrough_result(ref_batch, "SKIPPED_MATTE_COLLAPSE: cached_track_missing_mattes")

    ext_zero_hw: np.ndarray | None = (ext_full_hw <= np.float32(0.0)) if ext_full_hw is not None else None
    if ext_zero_hw is not None:
        fg_bin = fg_bin.copy()
        fg_bin[ext_zero_hw] = np.float32(0.0)
    fg_alpha = cv2.GaussianBlur(fg_bin, (5, 5), 1.2)
    if ext_zero_hw is not None:
        fg_alpha[ext_zero_hw] = np.float32(0.0)
    inpaint_m = cv2.dilate((fg_bin > 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    bg_plate_f32 = cv2.inpaint(ref_u8, inpaint_m * 255, 14, cv2.INPAINT_TELEA).astype(np.float32) / 255.0

    canon_rest_L, canon_rest_R = get_canonical_rest()
    tilt_rad = _tilt_rad_for_yaw(shot.chest_tilt_deg, yaw0)
    sw_map = _side_visibility_weights_for_yaw(yaw0)
    side_bases: dict[str, _SingleSideTPSBasis] = {}
    for sd in ("L", "R"):
        if sw_map[sd] > 1e-6:
            rest_s = canon_rest_L if sd == "L" else canon_rest_R
            side_bases[sd] = _build_single_side_tps_basis(sd, rest_s, yaw0, tilt_rad)

    ox, oy = _thorax_origin_from_anchor(
        float(shot.anchor_x_px[0]),
        float(shot.anchor_y_px[0]),
        shot.anchor_type,
        canon_rest_L,
        canon_rest_R,
        sw_map,
        yaw0,
        tilt_rad,
        ppm,
    )
    apx0, apy0 = _project_n3_apex_xy(ox, oy, canon_rest_L, canon_rest_R, sw_map, yaw0, tilt_rad, ppm)

    th_max = float(np.max(sim.thorax_y_mm))
    ty_px = (th_max - sim.thorax_y_mm) * ppm * float(thorax_scale)
    tx_px = (sim.thorax_x_mm - float(np.mean(sim.thorax_x_mm))) * ppm * float(thorax_scale)
    apex_x_still = [round(float(apx0 + tx_px[f]), 2) for f in range(sim.frames)]
    apex_y_still = [round(float(apy0 + ty_px[f]), 2) for f in range(sim.frames)]

    n = sim.frames
    out_f32 = np.empty((n, h, w, 3), dtype=np.float32)
    comp_masks = np.zeros((n, h, w), dtype=np.float32)
    latent_masks = np.zeros((n, h, w), dtype=np.float32)
    dbg_u8 = np.empty((n, h, w, 3), dtype=np.uint8) if render_debug else np.empty((1, h, w, 3), dtype=np.uint8)

    any_clamped = False
    min_det_j_all = 1.0
    total_scale = eff_strength * w_still
    signed_dy_still: list[float] = []

    for f in range(n):
        per_side_d: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for sd in side_bases:
            disp_d = sim.displacements_L[f] if sd == "L" else sim.displacements_R[f]
            du_l: list[float] = []
            dv_l: list[float] = []
            for k in MOVING_CONTROL_POINTS:
                du_mm, dv_mm = _project_3d_to_canonical_mm(disp_d[k], yaw0, tilt_rad)
                du_l.append(du_mm * total_scale)
                dv_l.append(dv_mm * total_scale)
            per_side_d[sd] = (np.asarray(du_l, dtype=np.float32), np.asarray(dv_l, dtype=np.float32))

        warped_subj = ref_batch[0].copy()
        sdy_f: list[float] = []
        use_bg_lock_still = bool(
            ext_full_hw is not None
            or (bg_lock_mode in ("external_only", "strict_interior") and matte0 is not None)
        )
        if use_bg_lock_still:
            built_f = _build_person_field_roi(
                ref_batch[0],
                side_bases,
                per_side_d,
                sw_map,
                ox,
                oy,
                ppm,
                occ_ref,
                has_external_matte=has_ext_occ,
                yaw_rad=yaw0,
            )
            if built_f is None:
                sdy_f.append(0.0)
                cm_f = np.zeros((h, w), dtype=np.float32)
                lm_f = np.zeros((h, w), dtype=np.float32)
                clamped_f = False
                min_j_f = 1.0
            else:
                bx0, by0, bx1, by1, bdx, bdy, bcm, blm, bcl, btear = built_f
                if matte0 is not None:
                    nat_roi_s = ext_full_hw[by0:by1, bx0:bx1] if ext_full_hw is not None else None
                    keep_fg_s = compute_bg_lock_from_alpha_roi(
                        matte0,
                        bx0,
                        by0,
                        bx1,
                        by1,
                        yaw0,
                        dx_roi=bdx,
                        dy_roi=bdy,
                        native_mask_roi=nat_roi_s,
                        px_per_mm=ppm,
                    )
                    bdx *= keep_fg_s
                    bdy *= keep_fg_s
                cm_f, lm_f, clamped_f, _, _, min_j_f, _, _ = _finalize_and_remap_roi(
                    ref_batch[0],
                    warped_subj,
                    bx0,
                    by0,
                    bx1,
                    by1,
                    bdx,
                    bdy,
                    bcm,
                    blm,
                    occ_ref,
                    has_external_matte=has_ext_occ,
                    det_j_clamped=bcl,
                    profile_tear=btear,
                    signed_dy_out=sdy_f,
                    ext_person_roi=(ext_full_hw[by0:by1, bx0:bx1] if ext_full_hw is not None else None),
                    tear_ctx=(side_bases, ox, oy, ppm, yaw0),
                )
            if ext_zero_hw is not None:
                warped_subj[ext_zero_hw] = ref_batch[0][ext_zero_hw]
                cm_f[ext_zero_hw] = np.float32(0.0)
        else:
            cm_f, lm_f, clamped_f, _, _, min_j_f, _, _ = _warp_single_frame_float32(
                ref_batch[0],
                warped_subj,
                side_bases,
                per_side_d,
                sw_map,
                ox,
                oy,
                ppm,
                occ_ref,
                has_external_matte=has_ext_occ,
                yaw_rad=yaw0,
                signed_dy_out=sdy_f,
            )
        signed_dy_still.append(round(float(sdy_f[0]), 3) if sdy_f else 0.0)
        if clamped_f:
            any_clamped = True
        min_det_j_all = min(min_det_j_all, min_j_f)

        no_rigid_shift = float(thorax_scale) == 0.0 or (float(tx_px[f]) == 0.0 and float(ty_px[f]) == 0.0)
        if no_rigid_shift:
            hopped_subj = warped_subj
            hopped_alpha = fg_alpha[..., None]
            hopped_cm = cm_f
            hopped_lm = lm_f
        else:
            M = np.array([[1.0, 0.0, float(tx_px[f])], [0.0, 1.0, float(ty_px[f])]], dtype=np.float32)
            hopped_subj = cv2.warpAffine(warped_subj, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            hopped_alpha = cv2.warpAffine(
                fg_alpha, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
            )[..., None]
            hopped_cm = cv2.warpAffine(cm_f, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            hopped_lm = cv2.warpAffine(lm_f, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        comp = np.clip(hopped_subj * hopped_alpha + bg_plate_f32 * (1.0 - hopped_alpha), 0.0, 1.0)
        hopped_alpha_2d = hopped_alpha[..., 0]
        if no_rigid_shift:
            write_support = (hopped_cm > np.float32(1e-4)) | (np.abs(hopped_alpha_2d - fg_alpha) > np.float32(1e-4))
            mask_val = np.maximum(hopped_cm, hopped_alpha_2d)
        else:
            write_support = (
                (fg_alpha > np.float32(1e-4)) | (hopped_alpha_2d > np.float32(1e-4)) | (hopped_cm > np.float32(1e-4))
            )
            mask_val = np.maximum(np.maximum(hopped_cm, hopped_alpha_2d), fg_alpha)
        if ext_zero_hw is not None:
            write_support = write_support & (~ext_zero_hw)
        comp = np.where(write_support[..., None], comp, ref_batch[0])
        comp_mask_f = np.where(write_support, np.clip(mask_val, np.float32(0.0), np.float32(1.0)), np.float32(0.0))
        if ext_zero_hw is not None:
            comp[ext_zero_hw] = ref_batch[0][ext_zero_hw]
            comp_mask_f[ext_zero_hw] = np.float32(0.0)
            hopped_lm = hopped_lm.copy()
            hopped_lm[ext_zero_hw] = np.float32(0.0)
        out_f32[f] = comp
        comp_masks[f] = comp_mask_f
        latent_masks[f] = hopped_lm

        if render_debug:
            vis = np.clip(np.round(comp * 255.0), 0, 255).astype(np.uint8)
            for sd, (du_s, dv_s) in per_side_d.items():
                tps_s = side_bases[sd]
                for j in range(len(tps_s.ctrl_rest_mm)):
                    px = int(
                        round(ox + (float(tps_s.ctrl_rest_mm[j, 0]) + float(du_s[j]) * sw_map[sd]) * ppm + float(tx_px[f]))
                    )
                    py = int(
                        round(oy + (float(tps_s.ctrl_rest_mm[j, 1]) + float(dv_s[j]) * sw_map[sd]) * ppm + float(ty_px[f]))
                    )
                    if 0 <= px < w and 0 <= py < h:
                        cv2.circle(vis, (px, py), 3, (255, 225, 60), -1, cv2.LINE_AA)
            dbg_u8[f] = vis

    latent_masks = group_latent_mask_temporal(latent_masks, video_vae_stride, shot_bounds=[(0, n)])
    dbg_f32 = (dbg_u8.astype(np.float32) / 255.0) if render_debug else out_f32[:1]

    telemetry = {
        "applied": True,
        "mode": "still_image_canvas",
        "detection_method": shot.detection_method,
        "view_angle": shot.view_angle,
        "still_matte_source": matte_source,
        "bg_lock_mode": bg_lock_mode,
        "active_sides": list(_active_sides_for_weights(sw_map)),
        "px_per_mm": round(ppm, 3),
        "thorax_scale": float(thorax_scale),
        "effective_condition": sim.condition,
        "warp_strength": eff_strength,
        "still_weight": round(w_still, 3),
        "min_det_j": round(min_det_j_all, 3),
        "det_j_clamped": any_clamped,
        "needs_stage2": True,
        "video_vae_stride": video_vae_stride,
        "signed_dy_series_px": signed_dy_still,
        "apex_x_series_px": apex_x_still,
        "apex_y_series_px": apex_y_still,
        "apex_y_static_px": round(float(apy0), 2),
        "note": "Single-image 2D warp moves foreground cutout as a rigid torso plus localized bust TPS deformation.",
        "physics": sim.metrics,
    }
    return WarpResult(
        images_rgb=out_f32,
        bust_mask=comp_masks,
        debug_rgb=dbg_f32,
        applied=True,
        reason=(
            f"APPLIED (still_image_canvas, {n}f, {shot.detection_method}, "
            f"view={shot.view_angle}, {sim.volume_ml:g}mL {sim.condition})"
        ),
        telemetry=telemetry,
        sim=sim,
        latent_mask=latent_masks,
        needs_stage2=True,
    )
