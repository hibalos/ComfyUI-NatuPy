"""Still-image canvas warping (Layer 4) using unified 3D-projected diffeomorphic SVF + Tier-2 eroded pull-push clean plate."""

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
from .clean_plate import build_eroded_pull_push_plate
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
    _compute_occlusion_weights_with_hysteresis,
    _finalize_and_remap_roi,
    _sample_svf_field_to_roi,
    group_latent_mask_temporal,
)
from .surface3d import Surface3DGeometryCache, build_3d_svf_field
from .tps import (
    _active_sides_for_weights,
    _get_ellipse_kernel,
    _project_3d_to_canonical_mm,
    _side_visibility_weights_for_yaw,
    _smootherstep,
    _thorax_origin_from_anchor,
    compute_frontal_x_scale,
    get_canonical_rest,
    project_primary_n3_lobe_xy,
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
    """Build an N-frame physics-warped canvas video from a single still image + NATUPY_MOTION using unified 3D SVF."""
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
        matte0 = None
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
        matte0 = ext_roi0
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
    strict_bg_hw: np.ndarray | None = None
    if bg_lock_mode == "strict_interior" and ext_zero_hw is None and matte0 is not None:
        strict_fg_u8 = cv2.erode((fg_bin >= np.float32(0.50)).astype(np.uint8), _get_ellipse_kernel(3))
        strict_bg_hw = strict_fg_u8 == 0
    if ext_zero_hw is not None and strict_bg_hw is not None:
        bg_lock_zero_hw: np.ndarray | None = ext_zero_hw | strict_bg_hw
    else:
        bg_lock_zero_hw = ext_zero_hw if ext_zero_hw is not None else strict_bg_hw
    if ext_zero_hw is not None:
        fg_bin = fg_bin.copy()
        fg_bin[ext_zero_hw] = np.float32(0.0)
    fg_alpha = cv2.GaussianBlur(fg_bin, (5, 5), 1.2)
    if bg_lock_zero_hw is not None:
        fg_alpha[bg_lock_zero_hw] = np.float32(0.0)

    # Tier-2 eroded-exterior normalized pull-push background plate (ZERO foreground color bleed, ZERO Telea!)
    bg_plate_f32 = build_eroded_pull_push_plate(ref_batch[0], fg_bin)[0]

    canon_rest_L, canon_rest_R = get_canonical_rest()
    tilt_rad = _tilt_rad_for_yaw(shot.chest_tilt_deg, yaw0)
    sw_map = _side_visibility_weights_for_yaw(yaw0)
    x_scale = compute_frontal_x_scale(shot)
    svf_cache = Surface3DGeometryCache()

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
    apx0, apy0 = project_primary_n3_lobe_xy(
        ox, oy, canon_rest_L, canon_rest_R, sw_map, yaw0, tilt_rad, ppm, x_scale=x_scale
    )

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

    use_unified_still = bool(
        bg_lock_mode == "auto"
        and ext_full_hw is None
        and matte0 is not None
        and not bool(getattr(matte0, "is_external", False))
    )
    use_bg_lock_still = bool(
        (not use_unified_still)
        and (
            ext_full_hw is not None
            or (bg_lock_mode in ("external_only", "strict_interior") and matte0 is not None)
        )
    )

    any_clamped = False
    any_svf_strain_clamped = False
    min_det_j_all = 1.0
    peak_strain_all = 1.0
    min_sv_all = 1.0
    max_sv_all = 1.0
    max_d_over_l_all = 0.0
    total_scale = eff_strength * w_still
    signed_dy_still: list[float] = []
    scale_mm = 1000.0 * total_scale

    for f in range(n):
        raw_L = sim.displacements_L[f]
        raw_R = sim.displacements_R[f]
        disp_L_f: dict[str, tuple[float, float, float]] = {
            k: (float(raw_L[k][0]) * scale_mm, float(raw_L[k][1]) * scale_mm, float(raw_L[k][2]) * scale_mm)
            for k in MOVING_CONTROL_POINTS
        }
        disp_R_f: dict[str, tuple[float, float, float]] = {
            k: (float(raw_R[k][0]) * scale_mm, float(raw_R[k][1]) * scale_mm, float(raw_R[k][2]) * scale_mm)
            for k in MOVING_CONTROL_POINTS
        }

        svf_res = build_3d_svf_field(
            disp_L_f,
            disp_R_f,
            yaw0,
            tilt_rad,
            x_scale=x_scale,
            cache=svf_cache,
            compute_latent=True,
        )
        svm = svf_res.svf_metrics
        if svm.peak_strain_ratio > peak_strain_all:
            peak_strain_all = float(svm.peak_strain_ratio)
        if svm.min_singular_value < min_sv_all:
            min_sv_all = float(svm.min_singular_value)
        if svm.max_singular_value > max_sv_all:
            max_sv_all = float(svm.max_singular_value)
        if svm.d_over_l_ratio > max_d_over_l_all:
            max_d_over_l_all = float(svm.d_over_l_ratio)
        if svm.strain_clamped:
            any_svf_strain_clamped = True

        sampled_f = _sample_svf_field_to_roi(svf_res, ox, oy, ppm, h, w, compute_latent_mask=True)
        warped_subj = ref_batch[0].copy()
        sdy_f: list[float] = []
        fld_f: tuple[np.ndarray, np.ndarray] | None = None
        roi_box_f: tuple[int, int, int, int] | None = None

        if sampled_f is None:
            sdy_f.append(0.0)
            cm_f = np.zeros((h, w), dtype=np.float32)
            lm_f = np.zeros((h, w), dtype=np.float32)
            clamped_f = False
            min_j_f = 1.0
        else:
            bx0, by0, bx1, by1, bdx, bdy, bsup, blm = sampled_f
            roi_box_f = (bx0, by0, bx1, by1)
            if use_bg_lock_still and matte0 is not None:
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
                bdx = bdx * keep_fg_s
                bdy = bdy * keep_fg_s

            cm_f, lm_f, clamped_f, _, _, min_j_f, _, fld_f = _finalize_and_remap_roi(
                ref_batch[0],
                warped_subj,
                bx0,
                by0,
                bx1,
                by1,
                bdx,
                bdy,
                bsup,
                blm,
                occ_ref,
                has_external_matte=has_ext_occ,
                det_j_clamped=False,
                profile_tear=False,
                capture_field=use_unified_still,
                signed_dy_out=sdy_f,
                ext_person_roi=(ext_full_hw[by0:by1, bx0:bx1] if ext_full_hw is not None else None),
                compositor_matte=(matte0 if use_unified_still else None),
            )
            if bg_lock_zero_hw is not None:
                warped_subj[bg_lock_zero_hw] = ref_batch[0][bg_lock_zero_hw]
                cm_f[bg_lock_zero_hw] = np.float32(0.0)
                lm_f[bg_lock_zero_hw] = np.float32(0.0)

        signed_dy_still.append(round(float(sdy_f[0]), 3) if sdy_f else 0.0)
        if clamped_f:
            any_clamped = True
        min_det_j_all = min(min_det_j_all, min_j_f)

        def _compute_base_composite() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            if use_unified_still:
                ws_b = cm_f > np.float32(1e-4)
                c_b = np.where(ws_b[..., None], warped_subj, ref_batch[0])
                cm_b = np.where(ws_b, np.clip(cm_f, np.float32(0.0), np.float32(1.0)), np.float32(0.0))
                return (c_b, cm_b, lm_f)
            c_b = np.clip(
                warped_subj * fg_alpha[..., None] + bg_plate_f32 * (np.float32(1.0) - fg_alpha[..., None]),
                np.float32(0.0),
                np.float32(1.0),
            )
            ws_b = cm_f > np.float32(1e-4)
            mv_b = np.maximum(cm_f, fg_alpha)
            if bg_lock_zero_hw is not None:
                ws_b = ws_b & (~bg_lock_zero_hw)
            c_b = np.where(ws_b[..., None], c_b, ref_batch[0])
            cm_b = np.where(ws_b, np.clip(mv_b, np.float32(0.0), np.float32(1.0)), np.float32(0.0))
            return (c_b, cm_b, lm_f)

        def _compute_shifted_composite() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            eff_alpha = fg_alpha
            if use_unified_still and fld_f is not None and roi_box_f is not None:
                bx0, by0, bx1, by1 = roi_box_f
                post_dx, post_dy = fld_f
                rh_f, rw_f = by1 - by0, bx1 - bx0
                if rh_f > 0 and rw_f > 0 and post_dx.shape == (rh_f, rw_f):
                    mx_a = np.clip(
                        np.arange(bx0, bx1, dtype=np.float32)[None, :] - post_dx,
                        np.float32(0.0),
                        np.float32(w - 1),
                    )
                    my_a = np.clip(
                        np.arange(by0, by1, dtype=np.float32)[:, None] - post_dy,
                        np.float32(0.0),
                        np.float32(h - 1),
                    )
                    eff_alpha = fg_alpha.copy()
                    eff_alpha[by0:by1, bx0:bx1] = np.clip(
                        cv2.remap(
                            fg_alpha,
                            mx_a,
                            my_a,
                            interpolation=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT,
                            borderValue=0.0,
                        ),
                        np.float32(0.0),
                        np.float32(1.0),
                    )
            M = np.array([[1.0, 0.0, float(tx_px[f])], [0.0, 1.0, float(ty_px[f])]], dtype=np.float32)
            hopped_subj = cv2.warpAffine(warped_subj, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            hopped_alpha_2d = cv2.warpAffine(
                eff_alpha, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
            )
            hopped_cm = cv2.warpAffine(cm_f, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            s_lm = cv2.warpAffine(lm_f, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            c_s = np.clip(
                hopped_subj * hopped_alpha_2d[..., None] + bg_plate_f32 * (np.float32(1.0) - hopped_alpha_2d[..., None]),
                np.float32(0.0),
                np.float32(1.0),
            )
            ws_s = (
                (fg_alpha > np.float32(1e-4))
                | (eff_alpha > np.float32(1e-4))
                | (hopped_alpha_2d > np.float32(1e-4))
                | (hopped_cm > np.float32(1e-4))
            )
            mv_s = np.maximum(np.maximum(hopped_cm, hopped_alpha_2d), np.maximum(fg_alpha, eff_alpha))
            if bg_lock_zero_hw is not None:
                ws_s = ws_s & (~bg_lock_zero_hw)
            c_s = np.where(ws_s[..., None], c_s, ref_batch[0])
            cm_s = np.where(ws_s, np.clip(mv_s, np.float32(0.0), np.float32(1.0)), np.float32(0.0))
            return (c_s, cm_s, s_lm)

        shift_mag = math.hypot(float(tx_px[f]), float(ty_px[f]))
        shift_gate = 0.0 if float(thorax_scale) <= 0.0 else float(_smootherstep(shift_mag, 0.0, 0.25))
        if shift_gate <= 0.0:
            comp, comp_mask_f, hopped_lm = _compute_base_composite()
        elif shift_gate >= 1.0:
            comp, comp_mask_f, hopped_lm = _compute_shifted_composite()
        else:
            base_comp, base_cm, base_lm = _compute_base_composite()
            shifted_comp, shifted_cm, shifted_lm = _compute_shifted_composite()
            g_f32 = np.float32(shift_gate)
            comp = np.clip(base_comp + (shifted_comp - base_comp) * g_f32, np.float32(0.0), np.float32(1.0))
            comp_mask_f = np.clip(base_cm + (shifted_cm - base_cm) * g_f32, np.float32(0.0), np.float32(1.0))
            hopped_lm = np.clip(base_lm + (shifted_lm - base_lm) * g_f32, np.float32(0.0), np.float32(1.0))
            zero_cm = comp_mask_f <= np.float32(1e-6)
            if bool(zero_cm.any()):
                comp = np.where(zero_cm[..., None], ref_batch[0], comp)
                comp_mask_f = np.where(zero_cm, np.float32(0.0), comp_mask_f)

        if bg_lock_zero_hw is not None:
            comp[bg_lock_zero_hw] = ref_batch[0][bg_lock_zero_hw]
            comp_mask_f[bg_lock_zero_hw] = np.float32(0.0)
            hopped_lm = hopped_lm.copy()
            hopped_lm[bg_lock_zero_hw] = np.float32(0.0)
        out_f32[f] = comp
        comp_masks[f] = comp_mask_f
        latent_masks[f] = hopped_lm

        if render_debug:
            vis = np.clip(np.round(comp * 255.0), 0, 255).astype(np.uint8)
            xs_c = max(0.50, min(1.0, float(x_scale)))
            for sd, disp_s in (("L", disp_L_f), ("R", disp_R_f)):
                if sw_map[sd] <= 1e-6:
                    continue
                rest_s = canon_rest_L if sd == "L" else canon_rest_R
                col = (255, 225, 60) if sd == "L" else (90, 235, 255)
                for k in MOVING_CONTROL_POINTS:
                    rx, ry, rz = rest_s[k]
                    dx_mm, dy_mm, dz_mm = disp_s[k]
                    u_mm, v_mm = _project_3d_to_canonical_mm(
                        (rx * xs_c + dx_mm * 0.001, ry + dy_mm * 0.001, rz + dz_mm * 0.001),
                        yaw0,
                        tilt_rad,
                    )
                    px = int(round(ox + u_mm * ppm + float(tx_px[f])))
                    py = int(round(oy + v_mm * ppm + float(ty_px[f])))
                    if 0 <= px < w and 0 <= py < h:
                        cv2.circle(vis, (px, py), 3, col, -1, cv2.LINE_AA)
            dbg_u8[f] = vis

    latent_masks = group_latent_mask_temporal(latent_masks, video_vae_stride, shot_bounds=[(0, n)])
    if bg_lock_zero_hw is not None:
        latent_masks = latent_masks.copy()
        latent_masks[:, bg_lock_zero_hw] = np.float32(0.0)

    max_pix_diff = float(np.max(np.abs(out_f32 - ref_batch[0][None, ...]))) if out_f32.size > 0 else 0.0
    max_cm = float(comp_masks.max()) if comp_masks.size > 0 else 0.0
    max_lm = float(latent_masks.max()) if latent_masks.size > 0 else 0.0
    zero_motion = (max_cm <= 1e-6) and (max_lm <= 1e-6) and (max_pix_diff <= 1e-6)
    if zero_motion:
        out_f32[:] = ref_batch[0]
        comp_masks.fill(np.float32(0.0))
        latent_masks.fill(np.float32(0.0))
        applied_out = False
        needs_stage2_out = False
        reason_out = (
            f"SKIPPED_ZERO_MOTION: still_image_canvas produced zero pixel change "
            f"(strength={eff_strength:g}, thorax_scale={float(thorax_scale):g})."
        )
    else:
        applied_out = True
        needs_stage2_out = bool(
            float(thorax_scale) > 0.0
            or any_clamped
            or any_svf_strain_clamped
            or peak_strain_all > 2.8
            or max_lm > 0.05
        )
        reason_out = (
            f"APPLIED (still_image_canvas, {n}f, {shot.detection_method}, "
            f"view={shot.view_angle}, {sim.volume_ml:g}mL {sim.condition})"
        )

    dbg_f32 = (dbg_u8.astype(np.float32) / 255.0) if render_debug else out_f32[:1]

    if bg_lock_mode == "off":
        still_strategy = "off"
    elif use_unified_still:
        still_strategy = "unified_3d_svf"
    elif ext_full_hw is not None or bg_lock_mode == "external_only":
        still_strategy = "strict_external"
    else:
        still_strategy = "strict_interior"

    telemetry = {
        "applied": applied_out,
        "mode": "still_image_canvas",
        "warp_engine": "svf_3d_v040",
        "detection_method": shot.detection_method,
        "view_angle": shot.view_angle,
        "still_matte_source": matte_source,
        "bg_lock_mode": bg_lock_mode,
        "bg_lock_strategy": still_strategy,
        "active_sides": list(_active_sides_for_weights(sw_map)),
        "px_per_mm": round(ppm, 3),
        "thorax_scale": float(thorax_scale),
        "effective_condition": sim.condition,
        "warp_strength": eff_strength,
        "still_weight": round(w_still, 3),
        "min_det_j": round(min_det_j_all, 3),
        "det_j_clamped": any_clamped,
        "svf_strain_clamped": any_svf_strain_clamped,
        "peak_strain_ratio": round(peak_strain_all, 3),
        "min_singular_value": round(min_sv_all, 3),
        "max_singular_value": round(max_sv_all, 3),
        "d_over_l_ratio": round(max_d_over_l_all, 3),
        "needs_stage2": needs_stage2_out,
        "video_vae_stride": video_vae_stride,
        "signed_dy_series_px": signed_dy_still,
        "apex_x_series_px": apex_x_still,
        "apex_y_series_px": apex_y_still,
        "apex_y_static_px": round(float(apy0), 2),
        "note": "Single-image 2D warp moves foreground cutout as a rigid torso plus unified 3D-projected diffeomorphic SVF bust deformation.",
        "physics": sim.metrics,
    }
    return WarpResult(
        images_rgb=out_f32,
        bust_mask=comp_masks,
        debug_rgb=dbg_f32,
        applied=applied_out,
        reason=reason_out,
        telemetry=telemetry,
        sim=sim,
        latent_mask=latent_masks,
        needs_stage2=needs_stage2_out,
    )
