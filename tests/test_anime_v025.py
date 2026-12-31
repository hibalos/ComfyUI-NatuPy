"""Regression tests for ComfyUI-NatuPy v0.2.5: anime detection, Tier 3 hair split, and manual bg_lock."""

from __future__ import annotations

import importlib.resources
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

import natupy_comfy
from natupy_comfy import tracker, warp


def _make_nonhuman_clip(kind: str, n: int = 16, h: int = 384, w: int = 384) -> np.ndarray:
    rng = np.random.default_rng(123)
    if kind == "blank":
        return np.full((n, h, w, 3), 210, dtype=np.uint8)
    if kind == "green_park":
        base = np.zeros((h, w, 3), dtype=np.uint8)
        base[..., 0] = 62
        base[..., 1] = 152
        base[..., 2] = 56
        noise = rng.integers(-35, 36, size=(h, w, 3), dtype=np.int16)
        base = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        base = cv2.GaussianBlur(base, (5, 5), 1.4)
        # Add sky band at top
        base[: h // 4, :, :] = np.array([120, 175, 235], dtype=np.uint8)
        return np.repeat(base[None, ...], n, axis=0)
    if kind == "noise":
        return rng.integers(0, 256, size=(n, h, w, 3), dtype=np.uint8)
    if kind == "stripes":
        img = np.zeros((h, w, 3), dtype=np.uint8)
        for y in range(0, h, 16):
            img[y : y + 8] = (20, 35, 190)
            img[y + 8 : y + 16] = (230, 235, 240)
        return np.repeat(img[None, ...], n, axis=0)
    if kind == "shapes":
        img = np.full((h, w, 3), (32, 95, 165), dtype=np.uint8)
        cv2.rectangle(img, (40, 60), (160, 220), (20, 180, 70), -1)
        cv2.circle(img, (260, 150), 65, (230, 220, 40), -1)
        cv2.line(img, (0, 300), (w, 260), (245, 245, 245), 6)
        return np.repeat(img[None, ...], n, axis=0)
    raise ValueError(f"Unknown kind: {kind}")


def _make_textured_park_bg(h: int, w: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    bg[..., 0] = 58
    bg[..., 1] = 148
    bg[..., 2] = 52
    noise = rng.integers(-40, 41, size=(h, w, 3), dtype=np.int16)
    bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    bg = cv2.GaussianBlur(bg, (3, 3), 0.9)
    for cx, cy, r in ((60, 70, 38), (310, 65, 42), (48, 220, 32), (330, 245, 36)):
        cv2.circle(bg, (cx, cy), r, (38, 122, 34), -1)
    return bg


def _make_obs(
    frame_idx: int,
    bbox: tuple[float, float, float, float],
    torso_xy: tuple[float, float],
    ppm: float,
    method: str,
    yaw_rad: float = 0.0,
) -> tracker._PersonObs:
    return tracker._PersonObs(
        frame_idx=frame_idx,
        bbox=bbox,
        torso_xy=torso_xy,
        anchor_type="thorax_midline",
        px_per_mm=ppm,
        yaw_rad=yaw_rad,
        confidence=0.80,
        method=method,
    )


def test_version_and_anime_cascade_asset_discovery(monkeypatch):
    assert natupy_comfy.__version__ == "0.2.6"
    p = tracker._find_anime_cascade_path()
    assert p is not None and p.is_file()
    res_file = importlib.resources.files("natupy_comfy").joinpath("data", "lbpcascade_animeface.xml")
    assert res_file.is_file()
    assert Path(str(res_file)).read_bytes() == p.read_bytes()

    cascade = cv2.CascadeClassifier(str(p))
    assert not cascade.empty()

    # OpenCV 5.0 compatibility: missing CascadeClassifier returns None cleanly
    monkeypatch.delattr(cv2, "CascadeClassifier", raising=False)
    assert tracker._find_anime_cascade_path() is None
    assert tracker._detect_anime_face_shot(np.zeros((8, 240, 240, 3), dtype=np.uint8), "auto") == ([], 1)


@pytest.mark.parametrize("kind", ["blank", "green_park", "noise", "stripes", "shapes"])
def test_nonhuman_scenes_have_zero_false_positives(kind):
    clip = _make_nonhuman_clip(kind)
    res = tracker.analyze_video_track(clip, fps=24.0)
    assert res.has_eligible_subject is False
    assert len(res.shots) == 1
    assert res.shots[0].person_count == 0
    assert res.shots[0].eligible is False


def test_anime_arbitration_weak_haar_strong_haar_and_multiperson(monkeypatch):
    n, h, w = 64, 640, 480
    bg = _make_textured_park_bg(h, w, seed=11)
    clip = np.repeat(bg[None, ...], n, axis=0)
    sids = [int(i) for i in np.unique(np.linspace(0, n - 1, 8, dtype=int))]

    def _anime_single_obs() -> list[list[tracker._PersonObs]]:
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(n)]
        for i in sids:
            # fx=80, fy=160, fw=fh=240 -> bbox=(-52, 136, 452, 712), ppm=240/270=0.889
            obs[i].append(_make_obs(i, (-52.0, 136.0, 452.0, 712.0), (200.0, 505.6), 240.0 / 270.0, "opencv_anime_lbp"))
        return obs

    monkeypatch.setattr(tracker, "_detect_hog_people_shot", lambda *a, **k: ([], 1))

    # 1) Weak Haar tiny eye/cheek hit INSIDE anime face yields to 8/8 anime LBP -> 1 person
    def _weak_haar_eye(_frames, view_hint="auto"):
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(n)]
        # Small 48px eye hit inside anime face at (140..188, 220..268) on 2/8 frames
        for i in (sids[0], sids[2]):
            fx, fy, fw, fh = 140.0, 220.0, 48.0, 48.0
            obs[i].append(
                _make_obs(
                    i,
                    (fx - 0.8 * fw, fy - 0.2 * fh, fx + 1.8 * fw, fy + 3.2 * fh),
                    (fx + 0.5 * fw, fy + 2.42 * fh),
                    fh / 185.0,
                    "opencv_haar",
                )
            )
        return obs, sids[1] - sids[0]

    monkeypatch.setattr(tracker, "_detect_haar_shot", _weak_haar_eye)
    monkeypatch.setattr(tracker, "_detect_anime_face_shot", lambda *a, **k: (_anime_single_obs(), sids[1] - sids[0]))
    res_1 = tracker.analyze_video_track(clip, fps=24.0)
    assert res_1.has_eligible_subject is True
    assert res_1.shots[0].detection_method == "opencv_anime_lbp"
    assert res_1.shots[0].person_count == 1

    # 2) Strong photorealistic Haar (8/8) stays primary on single-person AND cross-checks anime LBP for extra people
    def _strong_haar(_frames, view_hint="auto"):
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(n)]
        for i in sids:
            obs[i].append(_make_obs(i, (120.0, 140.0, 320.0, 480.0), (220.0, 380.0), 0.55, "opencv_haar"))
        return obs, sids[1] - sids[0]

    monkeypatch.setattr(tracker, "_detect_haar_shot", _strong_haar)
    monkeypatch.setattr(tracker, "_detect_anime_face_shot", lambda *a, **k: (_anime_single_obs(), sids[1] - sids[0]))
    res_haar = tracker.analyze_video_track(clip, fps=24.0)
    assert res_haar.has_eligible_subject is True
    assert res_haar.shots[0].detection_method == "opencv_haar"
    assert res_haar.shots[0].person_count == 1

    # 2b) Mixed strong photorealistic Haar (left) + distinct anime adult (right) -> person_count == 2 fail-closed!
    clip_w = np.repeat(_make_textured_park_bg(480, 960, seed=13)[None, ...], n, axis=0)

    def _anime_right_only(*a, **k):
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(n)]
        for i in sids:
            obs[i].append(_make_obs(i, (520.0, 120.0, 820.0, 440.0), (670.0, 350.0), 0.70, "opencv_anime_lbp"))
        return obs, sids[1] - sids[0]

    monkeypatch.setattr(tracker, "_detect_haar_shot", _strong_haar)
    monkeypatch.setattr(tracker, "_detect_anime_face_shot", _anime_right_only)
    res_strong_mix = tracker.analyze_video_track(clip_w, fps=24.0)
    assert res_strong_mix.has_eligible_subject is False
    assert res_strong_mix.shots[0].person_count == 2
    assert "SKIPPED_MULTI_PERSON_NO_TARGET" in res_strong_mix.shots[0].reason

    # 3) Mixed scene: 1 anime face (left) + 1 weak separate Haar real human (right) -> person_count == 2 fail-closed

    def _mixed_weak_haar(_frames, view_hint="auto"):
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(n)]
        for i in (sids[0], sids[2]):
            # Separate adult far to the right (x=720..820)
            fx, fy, fw, fh = 720.0, 140.0, 90.0, 90.0
            obs[i].append(
                _make_obs(
                    i,
                    (fx - 0.8 * fw, fy - 0.2 * fh, fx + 1.8 * fw, fy + 3.2 * fh),
                    (fx + 0.5 * fw, fy + 2.42 * fh),
                    fh / 185.0,
                    "opencv_haar",
                )
            )
            # Also add a tiny eye FP inside the left anime face (must be subsumed, leaving total = 2)
            obs[i].append(_make_obs(i, (100.0, 200.0, 220.0, 360.0), (160.0, 310.0), 48.0 / 185.0, "opencv_haar"))
        return obs, sids[1] - sids[0]

    monkeypatch.setattr(tracker, "_detect_haar_shot", _mixed_weak_haar)
    monkeypatch.setattr(tracker, "_detect_anime_face_shot", lambda *a, **k: (_anime_single_obs(), sids[1] - sids[0]))
    res_mix = tracker.analyze_video_track(clip_w, fps=24.0)
    assert res_mix.has_eligible_subject is False
    assert res_mix.shots[0].person_count == 2
    assert "SKIPPED_MULTI_PERSON_NO_TARGET" in res_mix.shots[0].reason

    # 4) Two anime faces side-by-side -> person_count == 2 fail-closed
    def _two_anime(_frames, view_hint="auto"):
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(n)]
        for i in sids:
            obs[i].append(_make_obs(i, (20.0, 120.0, 320.0, 440.0), (170.0, 350.0), 0.70, "opencv_anime_lbp"))
            obs[i].append(_make_obs(i, (520.0, 120.0, 820.0, 440.0), (670.0, 350.0), 0.70, "opencv_anime_lbp"))
        return obs, sids[1] - sids[0]

    monkeypatch.setattr(tracker, "_detect_haar_shot", lambda *a, **k: ([], 1))
    monkeypatch.setattr(tracker, "_detect_anime_face_shot", _two_anime)
    res_2a = tracker.analyze_video_track(clip_w, fps=24.0)
    assert res_2a.has_eligible_subject is False
    assert res_2a.shots[0].person_count == 2
    assert "SKIPPED_MULTI_PERSON_NO_TARGET" in res_2a.shots[0].reason

    # 5) 1 anime face + 1 separate HOG standing person -> person_count == 2 fail-closed
    def _one_hog_right(_frames, view_hint="auto"):
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(n)]
        for i in sids:
            obs[i].append(_make_obs(i, (640.0, 40.0, 840.0, 460.0), (740.0, 160.0), 0.22, "opencv_hog"))
        return obs, sids[1] - sids[0]

    monkeypatch.setattr(tracker, "_detect_anime_face_shot", lambda *a, **k: (_anime_single_obs(), sids[1] - sids[0]))
    monkeypatch.setattr(tracker, "_detect_hog_people_shot", _one_hog_right)
    res_ah = tracker.analyze_video_track(clip_w, fps=24.0)
    assert res_ah.has_eligible_subject is False
    assert res_ah.shots[0].person_count == 2
    assert "SKIPPED_MULTI_PERSON_NO_TARGET" in res_ah.shots[0].reason

    # 6) anime2_jog pattern: strong Haar on anime face + ear FP + unconfirmed bare-midriff FP below chest
    # yields to 5/8 persistent anime LBP -> 1 person (opencv_anime_lbp)
    clip_tall = np.repeat(_make_textured_park_bg(1280, 720, seed=17)[None, ...], n, axis=0)

    def _anime2_lbp_5of8(*a, **k):
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(n)]
        for i in (sids[0], sids[1], sids[2], sids[6], sids[7]):
            obs[i].append(_make_obs(i, (-1.0, 303.0, 612.0, 1008.0), (300.0, 760.0), 1.07, "opencv_anime_lbp"))
        return obs, sids[1] - sids[0]

    def _anime2_noisy_haar(*a, **k):
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(n)]
        for i in (sids[0], sids[1], sids[2], sids[3], sids[5], sids[6]):
            obs[i].append(_make_obs(i, (7.0, 369.0, 609.0, 1123.0), (303.0, 947.0), 1.25, "opencv_haar"))
        for i in (sids[4], sids[6]):
            obs[i].append(_make_obs(i, (251.0, 413.0, 481.0, 714.0), (366.0, 645.0), 0.48, "opencv_haar"))
        for i in (sids[1], sids[3]):
            obs[i].append(_make_obs(i, (147.0, 1028.0, 388.0, 1343.0), (244.0, 1286.0), 0.54, "opencv_haar"))
        return obs, sids[1] - sids[0]

    monkeypatch.setattr(tracker, "_detect_hog_people_shot", lambda *a, **k: ([], 1))
    monkeypatch.setattr(tracker, "_detect_haar_shot", _anime2_noisy_haar)
    monkeypatch.setattr(tracker, "_detect_anime_face_shot", _anime2_lbp_5of8)
    res_a2 = tracker.analyze_video_track(clip_tall, fps=24.0)
    assert res_a2.has_eligible_subject is True
    assert res_a2.shots[0].detection_method == "opencv_anime_lbp"
    assert res_a2.shots[0].person_count == 1

    # Positive control: if a secondary face IS confirmed (missing alt2/eye XML -> fail-closed True), keep person_count == 2
    monkeypatch.setattr(tracker, "_find_haarcascade_dir", lambda: None)
    res_a2_fc = tracker.analyze_video_track(clip_tall, fps=24.0)
    assert res_a2_fc.has_eligible_subject is False
    assert res_a2_fc.shots[0].person_count == 2
    assert "SKIPPED_MULTI_PERSON_NO_TARGET" in res_a2_fc.shots[0].reason


def test_tier3_warm_brown_hair_merge_recovery_without_cascade(monkeypatch):
    # Simulate OpenCV 5.0 (no CascadeClassifier) AND disable HOG
    monkeypatch.delattr(cv2, "CascadeClassifier", raising=False)
    monkeypatch.setattr(tracker, "_detect_hog_people_shot", lambda *a, **k: ([], 1))

    n, h, w = 16, 640, 480
    base_bg = _make_textured_park_bg(h, w, seed=21)
    frames = np.empty((n, h, w, 3), dtype=np.uint8)
    for t in range(n):
        fr = base_bg.copy()
        dy = int(round(8.0 * math.sin(2.0 * math.pi * t / 12.0)))
        # Huge warm brown hair + ponytail (matches skin YCrCb at Y_lo=50, Y~90..108, Cr~150, Cb~108 -> frac > 0.14!)
        cv2.ellipse(fr, (245, 220 + dy), (175, 165), 0, 0, 360, (124, 82, 62), -1)
        cv2.ellipse(fr, (375, 290 + dy), (75, 175), -18, 0, 360, (120, 78, 58), -1)
        # Bright anime face core centered at (215, 215 + dy)
        cv2.ellipse(fr, (215, 215 + dy), (82, 96), 0, 0, 360, (242, 208, 190), -1)
        # Anime eyes/mouth for contrast
        cv2.circle(fr, (186, 205 + dy), 11, (48, 30, 24), -1)
        cv2.circle(fr, (244, 205 + dy), 11, (48, 30, 24), -1)
        cv2.ellipse(fr, (215, 248 + dy), (14, 7), 0, 0, 180, (185, 78, 88), 2)
        # Contrasting pink shirt torso with texture
        cv2.rectangle(fr, (110, 325 + dy), (320, 620 + dy), (232, 162, 178), -1)
        for sy in range(345, 610, 20):
            cv2.line(fr, (115, sy + dy), (315, sy + dy), (195, 112, 134), 3)
        frames[t] = fr

    # Sanity-check the raw skin blob really exceeds 0.14 of frame area before hair split
    yc0 = cv2.cvtColor(frames[0], cv2.COLOR_RGB2YCrCb)
    raw_skin = cv2.inRange(yc0, np.array([50, 138, 80], dtype=np.uint8), np.array([245, 178, 128], dtype=np.uint8))
    raw_skin[: int(0.02 * h), :] = 0
    raw_skin[int(0.58 * h) :, :] = 0
    assert float((raw_skin > 0).mean()) > 0.14

    res = tracker.analyze_video_track(frames, fps=24.0)
    assert res.has_eligible_subject is True
    assert res.shots[0].detection_method == "skin_heuristic_fallback"
    assert res.shots[0].person_count == 1
    assert 170.0 <= float(res.shots[0].anchor_x_px[0]) <= 260.0
    assert 350.0 <= float(res.shots[0].anchor_y_px[0]) <= 560.0


def test_manual_roi_defaults_front_and_locks_background():
    n, h, w = 16, 384, 384
    bg = _make_textured_park_bg(h, w, seed=31)
    frames = np.empty((n, h, w, 3), dtype=np.uint8)
    bg_mask = np.zeros((n, h, w), dtype=bool)
    torso_cx = 212
    anchor_y_base = 175.0
    manual_x_frac = 184.0 / w  # intentionally biased -28 px left of torso_cx to verify X preservation!
    for t in range(n):
        fr = bg.copy()
        dy = int(round(10.0 * math.sin(2.0 * math.pi * 2.0 * t / 24.0)))
        cy = int(round(anchor_y_base + dy))
        fg = np.zeros((h, w), dtype=np.uint8)
        cv2.rectangle(fg, (torso_cx - 90, cy - 100), (torso_cx + 90, cy + 140), 1, -1)
        m = fg > 0
        fr[m] = (232, 162, 178)
        for sy in range(cy - 86, cy + 126, 14):
            cv2.line(fr, (torso_cx - 86, sy), (torso_cx + 86, sy), (195, 112, 134), 2)
        frames[t] = fr
        bg_mask[t] = ~m

    # 1) manual + view_angle="auto" -> defaults to "front" (yaw == 0.0)
    tr_auto = tracker.analyze_video_track(
        frames, fps=24.0, roi_mode="manual", view_angle="auto",
        manual_chest_x=manual_x_frac, manual_chest_y=anchor_y_base / h, manual_px_per_mm=0.90,
    )
    assert tr_auto.has_eligible_subject is True
    assert tr_auto.shots[0].view_angle == "front"
    assert float(np.max(np.abs(tr_auto.shots[0].yaw_rad))) == 0.0

    # Explicit side_right / side_left still honored
    tr_sr = tracker.analyze_video_track(
        frames, fps=24.0, roi_mode="manual", view_angle="side_right",
        manual_chest_x=manual_x_frac, manual_chest_y=anchor_y_base / h, manual_px_per_mm=0.90,
    )
    assert tr_sr.shots[0].view_angle == "side_right"
    assert math.isclose(float(np.median(tr_sr.shots[0].yaw_rad)), math.pi * 0.5, abs_tol=1e-4)

    tr_sl = tracker.analyze_video_track(
        frames, fps=24.0, roi_mode="manual", view_angle="side_left",
        manual_chest_x=manual_x_frac, manual_chest_y=anchor_y_base / h, manual_px_per_mm=0.90,
    )
    assert tr_sl.shots[0].view_angle == "side_left"
    assert math.isclose(float(np.median(tr_sl.shots[0].yaw_rad)), -math.pi * 0.5, abs_tol=1e-4)

    # 2) manual warp locks textured park background (both compact uint8 & float32) AND preserves exact manual X
    for compact in (True, False):
        inp = frames if compact else (frames.astype(np.float32) / 255.0)
        res = warp.warp_video_self_refine(
            inp,
            fps=24.0,
            volume_ml=743.54,
            condition="none",
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            track=tr_auto,
            roi_mode="manual",
            warp_mode="additive",
            compact_output=compact,
        )
        assert res.applied is True
        assert res.telemetry["bg_lock_applied"] is True
        assert res.telemetry["bg_lock_coverage"] == 1.0
        assert res.telemetry["median_torso_recenter_px"] == 0.0
        assert res.telemetry["min_det_j"] >= 0.20
        diff = np.max(np.abs(res.images_rgb.astype(np.float32) - inp.astype(np.float32)), axis=-1)
        assert float(diff[bg_mask].max()) == 0.0
        assert float(diff[res.bust_mask == 0].max()) == 0.0


def test_compact_optional_masks_in_place_and_readonly_safety():
    """Verify return_bust_mask=False, compute_latent_mask=False, in_place_compact, and read-only safety."""
    n, h, w = 16, 384, 384
    bg = _make_textured_park_bg(h, w, seed=41)
    frames = np.empty((n, h, w, 3), dtype=np.uint8)
    torso_cx, anchor_y_base = 192, 175.0
    for t in range(n):
        fr = bg.copy()
        dy = int(round(10.0 * math.sin(2.0 * math.pi * 2.0 * t / 24.0)))
        cy = int(round(anchor_y_base + dy))
        cv2.rectangle(fr, (torso_cx - 90, cy - 110), (torso_cx + 90, cy + 140), (232, 162, 178), -1)
        for sy in range(cy - 100, cy + 126, 14):
            cv2.line(fr, (torso_cx - 86, sy), (torso_cx + 86, sy), (195, 112, 134), 2)
        frames[t] = fr

    tr_dense = tracker.analyze_video_track(
        frames,
        fps=24.0,
        roi_mode="manual",
        view_angle="front",
        manual_chest_x=torso_cx / w,
        manual_chest_y=anchor_y_base / h,
        manual_px_per_mm=0.90,
        compact_output=True,
        sparse_occlusion=False,
    )
    tr_sparse = tracker.analyze_video_track(
        frames,
        fps=24.0,
        roi_mode="manual",
        view_angle="front",
        manual_chest_x=torso_cx / w,
        manual_chest_y=anchor_y_base / h,
        manual_px_per_mm=0.90,
        compact_output=True,
        sparse_occlusion=True,
    )
    assert tr_sparse.occlusion_mask.shape == (0, 0, 0)
    assert tr_sparse.occ_patches is not None and len(tr_sparse.occ_patches) == n

    # 1) Default in_place_compact=False MUST NOT mutate caller's input buffer
    inp_keep = frames.copy()
    cv2.setRNGSeed(7)
    res_full = warp.warp_video_self_refine(
        inp_keep,
        fps=24.0,
        volume_ml=743.54,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_dense,
        roi_mode="manual",
        warp_mode="additive",
        compact_output=True,
        compute_latent_mask=True,
        return_bust_mask=True,
        in_place_compact=False,
    )
    assert res_full.applied is True
    assert np.array_equal(inp_keep, frames), "in_place_compact=False must never mutate input buffer"
    assert res_full.images_rgb is not inp_keep
    assert res_full.bust_mask.shape == (n, h, w) and res_full.bust_mask.dtype == np.uint8
    assert res_full.latent_mask.shape == (n, h, w) and res_full.latent_mask.dtype == np.uint8
    assert int(res_full.latent_mask.max()) > 0

    # 2) Optional mask skipping + in_place_compact=True + sparse_occlusion produces bit-identical pixels
    inp_ip = frames.copy()
    cv2.setRNGSeed(7)
    res_ip = warp.warp_video_self_refine(
        inp_ip,
        fps=24.0,
        volume_ml=743.54,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_sparse,
        roi_mode="manual",
        warp_mode="additive",
        compact_output=True,
        compute_latent_mask=False,
        return_bust_mask=False,
        in_place_compact=True,
    )
    assert res_ip.applied is True
    assert res_ip.images_rgb is inp_ip
    assert res_ip.bust_mask.shape == (0, 0, 0)
    assert res_ip.latent_mask.shape == (0, 0, 0)
    assert np.array_equal(res_ip.images_rgb, res_full.images_rgb)

    # 3) Read-only input with in_place_compact=True falls back cleanly to copy (never raises ValueError)
    inp_ro = frames.copy()
    inp_ro.setflags(write=False)
    cv2.setRNGSeed(7)
    res_ro = warp.warp_video_self_refine(
        inp_ro,
        fps=24.0,
        volume_ml=743.54,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_sparse,
        roi_mode="manual",
        warp_mode="additive",
        compact_output=True,
        compute_latent_mask=False,
        return_bust_mask=False,
        in_place_compact=True,
    )
    assert res_ro.applied is True
    assert res_ro.images_rgb is not inp_ro
    assert np.array_equal(res_ro.images_rgb, res_full.images_rgb)


def test_binary_u8_external_occ_vs_compact_and_sparse_internal_occ():
    """Preserve exact binary {0,1} uint8 external occlusion masks alongside compact [0..255] & sparse internal masks."""
    n, h, w = 16, 384, 384
    bg = _make_textured_park_bg(h, w, seed=47)
    frames = np.empty((n, h, w, 3), dtype=np.uint8)
    torso_cx, anchor_y_base = 192, 175.0
    for t in range(n):
        fr = bg.copy()
        dy = int(round(10.0 * math.sin(2.0 * math.pi * 2.0 * t / 24.0)))
        cy = int(round(anchor_y_base + dy))
        cv2.rectangle(fr, (torso_cx - 90, cy - 110), (torso_cx + 90, cy + 140), (232, 162, 178), -1)
        for sy in range(cy - 100, cy + 126, 14):
            cv2.line(fr, (torso_cx - 86, sy), (torso_cx + 86, sy), (195, 112, 134), 2)
        frames[t] = fr

    # Binary {0, 1} uint8 external occlusion covering right half of chest
    ext_occ_bin = np.zeros((n, h, w), dtype=np.uint8)
    ext_occ_bin[:, 120:260, 195:275] = 1

    tr_bin = tracker.analyze_video_track(
        frames,
        fps=24.0,
        occlusion_mask=ext_occ_bin,
        roi_mode="manual",
        view_angle="front",
        manual_chest_x=torso_cx / w,
        manual_chest_y=anchor_y_base / h,
        manual_px_per_mm=0.90,
        compact_output=True,
    )
    assert tr_bin.has_external_matte is True
    assert tr_bin.occlusion_mask.dtype == np.uint8
    assert int(tr_bin.occlusion_mask.max()) == 255
    assert float(np.mean(tr_bin.shots[0].occ_coverage)) > 0.15

    res_bin = warp.warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=743.54,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_bin,
        roi_mode="manual",
        warp_mode="additive",
        compact_output=True,
    )
    assert res_bin.applied is True
    occ_diff = np.max(np.abs(res_bin.images_rgb.astype(np.int16) - frames.astype(np.int16)), axis=-1)
    assert int(occ_diff[ext_occ_bin == 1].max()) == 0

    # Also verify merging an explicit binary {0, 1} occlusion_mask onto a sparse precomputed track
    tr_sparse = tracker.analyze_video_track(
        frames,
        fps=24.0,
        roi_mode="manual",
        view_angle="front",
        manual_chest_x=torso_cx / w,
        manual_chest_y=anchor_y_base / h,
        manual_px_per_mm=0.90,
        compact_output=True,
        sparse_occlusion=True,
    )
    res_merged = warp.warp_video_self_refine(
        frames,
        fps=24.0,
        volume_ml=743.54,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_sparse,
        occlusion_mask=ext_occ_bin,
        roi_mode="manual",
        warp_mode="additive",
        compact_output=True,
    )
    assert res_merged.applied is True
    merged_diff = np.max(np.abs(res_merged.images_rgb.astype(np.int16) - frames.astype(np.int16)), axis=-1)
    assert int(merged_diff[ext_occ_bin == 1].max()) == 0


def test_streamed_dis_flow_forward_and_back_propagation(monkeypatch):
    """Verify streamed DIS optical flow handles both first_obs.frame_idx == 0 and > 0 back-propagation."""
    n, h, w = 18, 320, 320
    frames = np.empty((n, h, w, 3), dtype=np.uint8)
    rng = np.random.default_rng(55)
    shirt_tex = rng.integers(90, 210, size=(120, 120, 3), dtype=np.uint8)
    for t in range(n):
        fr = np.full((h, w, 3), (45, 55, 65), dtype=np.uint8)
        dy = int(round(3.0 * t))  # steady downward motion 3 px/frame
        y0 = 80 + dy
        fr[y0 : y0 + 120, 100:220] = shirt_tex
        frames[t] = fr

    monkeypatch.setattr(tracker, "_detect_hog_people_shot", lambda *a, **k: ([], 1))
    monkeypatch.setattr(tracker, "_detect_anime_face_shot", lambda *a, **k: ([], 1))

    # Case A: first_obs.frame_idx == 0
    def _obs_f0(_f, view_hint="auto"):
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(n)]
        for i in (0, 6, 12, 17):
            cy = 180.0 + 3.0 * i
            obs[i].append(_make_obs(i, (90.0, cy - 110.0, 230.0, cy + 50.0), (160.0, cy), 0.50, "opencv_haar"))
        return obs, 6

    monkeypatch.setattr(tracker, "_detect_haar_shot", _obs_f0)
    tr0 = tracker.analyze_video_track(frames, fps=24.0, camera_stabilize=False, compact_output=True)
    assert tr0.has_eligible_subject is True
    ay0 = tr0.shots[0].anchor_y_px
    assert np.all(np.isfinite(ay0))
    assert ay0[-1] - ay0[0] > 35.0

    # Case B: first_obs.frame_idx == 6 > 0 (exercises backward DIS flow loop range(6, 0, -1)!)
    def _obs_f6(_f, view_hint="auto"):
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(n)]
        for i in (6, 12, 17):
            cy = 180.0 + 3.0 * i
            obs[i].append(_make_obs(i, (90.0, cy - 110.0, 230.0, cy + 50.0), (160.0, cy), 0.50, "opencv_haar"))
        return obs, 6

    monkeypatch.setattr(tracker, "_detect_haar_shot", _obs_f6)
    tr6 = tracker.analyze_video_track(frames, fps=24.0, camera_stabilize=False, compact_output=True)
    assert tr6.has_eligible_subject is True
    ay6 = tr6.shots[0].anchor_y_px
    assert np.all(np.isfinite(ay6))
    # Back-propagated frame 0 must track the true -18 px shift back from frame 6 cleanly!
    assert abs(float(ay6[0]) - 180.0) < 6.0
    assert float(ay6[6] - ay6[0]) > 12.0


def test_fast_natupy_stepper_matches_reference_and_fallback_guard():
    """Verify vectorized SwayModel stepper matches natupy.SwayModel.step to <1e-12 m and respects subclass guard."""
    from natupy_comfy import physics

    natupy = physics._import_natupy()
    n = 48
    dt = 1.0 / 120.0
    t = np.arange(n, dtype=np.float64) * dt
    drives = np.zeros((n, 9), dtype=np.float64)
    drives[:, 0] = 2.5 * np.sin(2.0 * np.pi * 2.1 * t)
    drives[:, 1] = 14.0 * np.cos(2.0 * np.pi * 2.7 * t)
    drives[:, 2] = 3.0 * np.sin(2.0 * np.pi * 1.4 * t)
    drives[:, 3] = 0.4 * np.sin(2.0 * np.pi * 1.8 * t)
    drives[:, 4] = 0.6 * np.cos(2.0 * np.pi * 1.2 * t)
    drives[:, 5] = 0.3 * np.sin(2.0 * np.pi * 2.3 * t)
    drives[:, 6:] = np.gradient(drives[:, 3:6], dt, axis=0)
    arms = 0.35 * np.sin(2.0 * np.pi * 2.0 * t)
    sample_idx = list(range(0, n, 4))
    pts = tuple(natupy.POINTS)

    for vol in (200.0, 400.0, 743.54, 984.55):
        for cond in ("none", "bra", "sports", "bikini"):
            for side in ("L", "R"):
                m_ref = natupy.SwayModel(vol, cond, adult=True, side=side, softness=1.15, damping=0.85)
                m_fast = natupy.SwayModel(vol, cond, adult=True, side=side, softness=1.15, damping=0.85)
                assert physics._can_use_fast_natupy_step(natupy, m_fast) is True

                ref_out = []
                sample_set = set(sample_idx)
                for i in range(n):
                    out = m_ref.step(dt, tuple(float(v) for v in drives[i]), arm=float(arms[i]))
                    if i in sample_set:
                        ref_out.append({k: tuple(float(c) for c in out[k]) for k in pts})
                fast_out = physics._fast_step_natupy_model(m_fast, dt, drives, arms, sample_idx, pts)
                assert len(fast_out) == len(ref_out)
                max_err = max(
                    abs(fast_out[fi][k][c] - ref_out[fi][k][c])
                    for fi in range(len(ref_out))
                    for k in pts
                    for c in range(3)
                )
                assert max_err < 1e-12, f"Fast stepper drift {max_err} on vol={vol} cond={cond} side={side}"

    # Subclassed/mocked SwayModel MUST bypass fast path and fall back to m.step()
    class _CustomSway(natupy.SwayModel):
        pass

    assert physics._can_use_fast_natupy_step(natupy, _CustomSway(400.0, "bra", adult=True)) is False


def test_multiperson_precomputed_detect_runs_detectors_once(monkeypatch):
    """analyze_all_people=True must reuse precomputed detections & grays instead of re-running detectors K+1 times."""
    n, h, w = 24, 480, 960
    clip = np.repeat(_make_textured_park_bg(h, w, seed=61)[None, ...], n, axis=0)
    sids = [int(i) for i in np.unique(np.linspace(0, n - 1, 8, dtype=int))]
    calls = {"haar": 0, "anime": 0, "hog": 0}

    def _spy_haar(_f, view_hint="auto"):
        calls["haar"] += 1
        return [], 1

    def _spy_anime(_f, view_hint="auto"):
        calls["anime"] += 1
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(n)]
        for i in sids:
            obs[i].append(_make_obs(i, (40.0, 120.0, 320.0, 440.0), (180.0, 340.0), 0.70, "opencv_anime_lbp"))
            obs[i].append(_make_obs(i, (540.0, 120.0, 820.0, 440.0), (680.0, 340.0), 0.70, "opencv_anime_lbp"))
        return obs, max(1, sids[1] - sids[0])

    def _spy_hog(_f, view_hint="auto"):
        calls["hog"] += 1
        return [], 1

    monkeypatch.setattr(tracker, "_detect_haar_shot", _spy_haar)
    monkeypatch.setattr(tracker, "_detect_anime_face_shot", _spy_anime)
    monkeypatch.setattr(tracker, "_detect_hog_people_shot", _spy_hog)

    tr = tracker.analyze_video_track(clip, fps=24.0, analyze_all_people=True, compact_output=True, sparse_occlusion=True)
    assert tr.has_eligible_subject is True
    assert tr.shots[0].person_count == 2
    assert len(tr.shots[0].sub_tracks) == 2
    assert calls["haar"] == 1 and calls["anime"] == 1 and calls["hog"] == 1


def test_closed_form_det_j_clamper_guarantees_floor():
    """Verify closed-form quadratic det J clamper preserves valid fields and clamps severe folds >= 0.20."""
    yy, xx = np.mgrid[0:80, 0:80].astype(np.float32)
    # 1) Mild valid field -> untouched
    dx_ok = 0.05 * np.sin(xx * 0.1)
    dy_ok = 0.05 * np.cos(yy * 0.1)
    dx_o, dy_o, cl_o, min_o = warp._clamp_pixel_det_j_roi(dx_ok, dy_ok, floor=0.20, target=0.205)
    assert cl_o is False and min_o >= 0.20
    assert dx_o is dx_ok and dy_o is dy_ok

    # 2) Severe folding field (det J < -1.0) -> clamped strictly >= 0.20 verified by compute_pixel_det_j_min
    dx_fold = 6.0 * np.exp(-((xx - 40.0) ** 2 + (yy - 40.0) ** 2) / 60.0)
    dy_fold = -8.0 * np.exp(-((xx - 38.0) ** 2 + (yy - 42.0) ** 2) / 50.0)
    assert warp.compute_pixel_det_j_min(dx_fold, dy_fold) < 0.0
    dx_c, dy_c, cl_c, min_c = warp._clamp_pixel_det_j_roi(dx_fold, dy_fold, floor=0.20, target=0.205)
    assert cl_c is True
    assert min_c >= 0.20
    assert warp.compute_pixel_det_j_min(dx_c, dy_c) >= 0.20

    # 3) Catastrophic float32 cancellation counterexample: dx = 128*(x+y), dy = -dx - y/128
    dx_cancel = 128.0 * (xx + yy)
    dy_cancel = -dx_cancel - yy / 128.0
    dx_cc, dy_cc, cl_cc, min_cc = warp._clamp_pixel_det_j_roi(dx_cancel, dy_cancel, floor=0.20, target=0.205)
    assert cl_cc is True
    assert math.isfinite(min_cc) and min_cc >= 0.20
    assert warp.compute_pixel_det_j_min(dx_cc, dy_cc) >= 0.20
    assert warp.compute_pixel_det_j_min(dx_cc.astype(np.float64), dy_cc.astype(np.float64)) >= 0.20

    # 4) Non-TL corner NaN MUST never be swallowed by Python min() and MUST zero-fill safely
    dx_nan = np.zeros((32, 32), dtype=np.float32)
    dy_nan = np.zeros((32, 32), dtype=np.float32)
    dx_nan[20, 20] = np.nan
    assert math.isnan(warp.compute_pixel_det_j_min(dx_nan, dy_nan))
    dx_nc, dy_nc, cl_nc, min_nc = warp._clamp_pixel_det_j_roi(dx_nan, dy_nan, floor=0.20, target=0.205)
    assert cl_nc is True and min_nc == 1.0
    assert np.isfinite(dx_nc).all() and float(np.max(np.abs(dx_nc))) == 0.0
    assert np.isfinite(dy_nc).all() and float(np.max(np.abs(dy_nc))) == 0.0

    # 5) Large DC offset (5e5) rounding stability in both float32 and float64 (both valid & clamped!)
    dx_dc = (5e5 + 1.5 * xx).astype(np.float32)
    dy_dc = (5e5 - 0.5 * yy).astype(np.float32)
    dx_dcc, dy_dcc, cl_dcc, min_dcc = warp._clamp_pixel_det_j_roi(dx_dc, dy_dc, floor=0.20, target=0.205)
    assert cl_dcc is True and math.isfinite(min_dcc) and min_dcc >= 0.20
    assert warp.compute_pixel_det_j_min(dx_dcc, dy_dcc) >= 0.20
    assert warp.compute_pixel_det_j_min(dx_dcc.astype(np.float64), dy_dcc.astype(np.float64)) >= 0.20


def test_r1_p0_1_subsumption_and_p1_1_short_clip_multiperson(monkeypatch):
    """P0-1 & P1-1: persistent/outside-face Haar tracks are NEVER subsumed; short clips discover extra anime people."""
    n, h, w = 32, 1280, 720
    clip = np.repeat(_make_textured_park_bg(h, w, seed=71)[None, ...], n, axis=0)
    sids = [int(i) for i in np.unique(np.linspace(0, n - 1, 8, dtype=int))]
    monkeypatch.setattr(tracker, "_detect_hog_people_shot", lambda *a, **k: ([], 1))

    # Dominant anime face at afx=160..450, afy=330..620 (bbox ~(-1, 300, 610, 1005), ppm=1.07)
    def _dom_anime(*a, **k):
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(n)]
        for i in sids:
            obs[i].append(_make_obs(i, (-1.0, 300.0, 610.0, 1005.0), (305.0, 760.0), 1.07, "opencv_anime_lbp"))
        return obs, max(1, sids[1] - sids[0])

    # 1) Persistent (3/8) smaller Haar adult beside/below anime head (inside old expanded a_bbox!) MUST NOT be subsumed!
    def _persistent_bg_adult(*a, **k):
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(n)]
        for i in (sids[0], sids[3], sids[6]):
            # Face at (540..640, 340..440) -> outside anime face square [160..450], small ppm=0.54 <= 0.65*1.07
            fx, fy, fw, fh = 540.0, 340.0, 100.0, 100.0
            obs[i].append(
                _make_obs(
                    i,
                    (fx - 0.8 * fw, fy - 0.2 * fh, fx + 1.8 * fw, fy + 3.2 * fh),
                    (fx + 0.5 * fw, fy + 2.42 * fh),
                    fh / 185.0,
                    "opencv_haar",
                )
            )
        return obs, max(1, sids[1] - sids[0])

    monkeypatch.setattr(tracker, "_detect_anime_face_shot", _dom_anime)
    monkeypatch.setattr(tracker, "_detect_haar_shot", _persistent_bg_adult)
    res_p = tracker.analyze_video_track(clip, fps=24.0)
    assert res_p.has_eligible_subject is False
    assert res_p.shots[0].person_count == 2
    assert "SKIPPED_MULTI_PERSON_NO_TARGET" in res_p.shots[0].reason

    # 2) Short (2/8) Haar adult beside anime face (outside tight torso column) MUST NOT be subsumed!
    def _short_beside_adult(*a, **k):
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(n)]
        for i in (sids[1], sids[4]):
            fx, fy, fw, fh = 560.0, 360.0, 100.0, 100.0
            obs[i].append(
                _make_obs(
                    i,
                    (fx - 0.8 * fw, fy - 0.2 * fh, fx + 1.8 * fw, fy + 3.2 * fh),
                    (fx + 0.5 * fw, fy + 2.42 * fh),
                    fh / 185.0,
                    "opencv_haar",
                )
            )
        return obs, max(1, sids[1] - sids[0])

    monkeypatch.setattr(tracker, "_detect_haar_shot", _short_beside_adult)
    res_sb = tracker.analyze_video_track(clip, fps=24.0)
    assert res_sb.has_eligible_subject is False
    assert res_sb.shots[0].person_count == 2

    # 3) Short clip (n = 3 < 16) where Haar finds 1 person and Anime LBP finds 2 -> person_count == 2 fail-closed!
    clip_short = np.repeat(_make_textured_park_bg(544, 960, seed=73)[None, ...], 3, axis=0)

    def _short_1_haar(*a, **k):
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(3)]
        for i in range(3):
            obs[i].append(_make_obs(i, (100.0, 140.0, 340.0, 450.0), (220.0, 360.0), 0.50, "opencv_haar"))
        return obs, 1

    def _short_2_anime(*a, **k):
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(3)]
        for i in range(3):
            obs[i].append(_make_obs(i, (97.0, 139.0, 343.0, 416.0), (220.0, 340.0), 0.43, "opencv_anime_lbp"))
            obs[i].append(_make_obs(i, (587.0, 129.0, 831.0, 409.0), (709.0, 330.0), 0.43, "opencv_anime_lbp"))
        return obs, 1

    monkeypatch.setattr(tracker, "_detect_haar_shot", _short_1_haar)
    monkeypatch.setattr(tracker, "_detect_anime_face_shot", _short_2_anime)
    res_sh2 = tracker.analyze_video_track(clip_short, fps=24.0)
    assert res_sh2.has_eligible_subject is False
    assert res_sh2.shots[0].person_count == 2
    assert "SKIPPED_MULTI_PERSON_NO_TARGET" in res_sh2.shots[0].reason

    # 4) Short clip (n = 3 < 16) with tiny Haar cheek FP inside dominant anime face -> promotes opencv_anime_lbp (ppl=1)
    clip_a1_s = np.repeat(_make_textured_park_bg(640, 480, seed=75)[None, ...], 3, axis=0)

    def _short_cheek_haar(*a, **k):
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(3)]
        obs[0].append(_make_obs(0, (130.0, 210.0, 250.0, 370.0), (190.0, 310.0), 0.25, "opencv_haar"))
        return obs, 1

    def _short_dom_anime(*a, **k):
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(3)]
        for i in range(3):
            obs[i].append(_make_obs(i, (-52.0, 136.0, 452.0, 712.0), (200.0, 505.0), 0.89, "opencv_anime_lbp"))
        return obs, 1

    monkeypatch.setattr(tracker, "_detect_haar_shot", _short_cheek_haar)
    monkeypatch.setattr(tracker, "_detect_anime_face_shot", _short_dom_anime)
    res_sh1 = tracker.analyze_video_track(clip_a1_s, fps=24.0)
    assert res_sh1.has_eligible_subject is True
    assert res_sh1.shots[0].detection_method == "opencv_anime_lbp"
    assert res_sh1.shots[0].person_count == 1


def test_r1_p0_2_thread_local_cascade_cache_concurrent_safety():
    """P0-2: Thread-local CascadeClassifier cache must isolate per-thread instances with 0 concurrent divergences."""
    import concurrent.futures

    xml_p = tracker._find_anime_cascade_path()
    assert xml_p is not None
    # Verify distinct CascadeClassifier objects per worker thread
    barrier = __import__("threading").Barrier(3)

    def _get_id(_):
        inst = tracker._load_cascade_cached(xml_p)
        barrier.wait(timeout=5.0)
        return id(inst)

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        ids = list(ex.map(_get_id, range(3)))
    assert len(set(ids)) == 3, f"Expected 3 isolated per-thread cascade instances, got {ids}"

    # Verify concurrent Haar + Anime detections match serial exactly across 3 distinct synthetic scenes
    clips = [
        _make_nonhuman_clip("green_park", n=8, h=320, w=320),
        _make_nonhuman_clip("shapes", n=8, h=320, w=320),
        _make_nonhuman_clip("stripes", n=8, h=320, w=320),
    ]

    def _sig(c: np.ndarray):
        ho, _ = tracker._detect_haar_shot(c, "auto")
        ao, _ = tracker._detect_anime_face_shot(c, "auto")
        return (
            [(i, [tuple(round(v, 1) for v in o.bbox) for o in fl]) for i, fl in enumerate(ho) if fl],
            [(i, [tuple(round(v, 1) for v in o.bbox) for o in fl]) for i, fl in enumerate(ao) if fl],
        )

    serial = [_sig(c) for c in clips]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(_sig, clips[i % 3]) for i in range(12)]
        for i, fut in enumerate(futs):
            assert fut.result() == serial[i % 3]


def test_r1_p1_2_non_contiguous_writable_views_and_float32_mask_gate():
    """P1-2 & P2-B: in_place_compact handles non-C-contiguous/negative-stride views cleanly; float32 gates sub-1e-6 mask."""
    n, h, w = 16, 384, 384
    bg = _make_textured_park_bg(h, w, seed=81)
    frames = np.empty((n, h, w, 3), dtype=np.uint8)
    torso_cx, anchor_y_base = 192, 175.0
    for t in range(n):
        fr = bg.copy()
        dy = int(round(10.0 * math.sin(2.0 * math.pi * 2.0 * t / 24.0)))
        cy = int(round(anchor_y_base + dy))
        cv2.rectangle(fr, (torso_cx - 90, cy - 110), (torso_cx + 90, cy + 140), (232, 162, 178), -1)
        for sy in range(cy - 100, cy + 126, 14):
            cv2.line(fr, (torso_cx - 86, sy), (torso_cx + 86, sy), (195, 112, 134), 2)
        frames[t] = fr

    ext_occ = np.zeros((n, h, w), dtype=np.uint8)
    ext_occ[:, 130:220, 210:260] = 1

    # Build 4 writable non-C-contiguous / negative-stride views of the exact same video
    wide_for_stride = np.empty((n, h, w * 2, 3), dtype=np.uint8)
    wide_for_stride[:, :, ::2, :] = frames
    layouts = {
        "flip_w": frames[:, :, ::-1, :].copy()[:, :, ::-1, :],
        "stride2_w": wide_for_stride[:, :, ::2, :],
        "flip_rgb": frames[..., ::-1].copy()[..., ::-1],
        "fortran": np.asfortranarray(frames),
    }
    for name, view in layouts.items():
        assert view.flags.writeable and not view.flags.c_contiguous, f"Layout {name} must be writable non-C-contiguous"
        for occ_arg in (None, ext_occ):
            tr = tracker.analyze_video_track(
                view,
                fps=24.0,
                occlusion_mask=occ_arg,
                roi_mode="manual",
                view_angle="front",
                manual_chest_x=torso_cx / w,
                manual_chest_y=anchor_y_base / h,
                manual_px_per_mm=0.90,
                compact_output=True,
            )
            res = warp.warp_video_self_refine(
                view,
                fps=24.0,
                volume_ml=743.54,
                condition="none",
                confirm_adult_character=True,
                confirm_generated_or_cg=True,
                track=tr,
                roi_mode="manual",
                warp_mode="additive",
                compact_output=True,
                in_place_compact=True,
            )
            assert res.applied is True, f"Layout {name} (occ={occ_arg is not None}) failed to apply"
            assert res.images_rgb is not view and res.images_rgb.flags.c_contiguous
            if occ_arg is not None:
                od = np.max(np.abs(res.images_rgb.astype(np.int16) - view.astype(np.int16)), axis=-1)
                assert int(od[occ_arg == 1].max()) == 0

    # P2-B: float32 _finalize_and_remap_roi must NOT modify pixels where cm_roi <= 1e-6
    src_f32 = np.linspace(0.1, 0.9, 64 * 64 * 3, dtype=np.float32).reshape(64, 64, 3)
    out_f32 = src_f32.copy()
    dx_r = np.full((32, 32), 2.0, dtype=np.float32)
    dy_r = np.full((32, 32), -2.0, dtype=np.float32)
    cm_r = np.full((32, 32), 5e-7, dtype=np.float32)  # strictly sub-threshold (<= 1e-6)
    lm_r = np.zeros((32, 32), dtype=np.float32)
    occ_z = np.zeros((64, 64), dtype=np.float32)
    warp._finalize_and_remap_roi(
        src_f32,
        out_f32,
        16,
        16,
        48,
        48,
        dx_r,
        dy_r,
        cm_r,
        lm_r,
        occ_z,
        has_external_matte=False,
        det_j_clamped=False,
        profile_tear=False,
        compute_latent_mask=False,
        return_full_masks=False,
    )
    assert np.array_equal(out_f32, src_f32), "Sub-1e-6 bust_mask pixels must not leak in float32 mode"


def test_r1_p1_4_tier3_dark_skin_preservation_and_warm_sofa_rejection(monkeypatch):
    """P1-4: Tier 3 preserves non-bimodal dark skin (Y<120, 0.08<frac<=0.14) and rejects uniform warm sofas."""
    monkeypatch.delattr(cv2, "CascadeClassifier", raising=False)
    monkeypatch.setattr(tracker, "_detect_hog_people_shot", lambda *a, **k: ([], 1))

    n, h, w = 12, 480, 360
    # 1) Dark-skin close-up face (Y ~= 94 < 120, hw > 0.55*w, frac ~= 0.086) -> MUST still be detected (p=1)!
    bg_cool = np.full((h, w, 3), (38, 92, 138), dtype=np.uint8)
    frames_dark = np.empty((n, h, w, 3), dtype=np.uint8)
    for t in range(n):
        fr = bg_cool.copy()
        # RGB (124, 82, 62) -> Y ~= 92, Cr ~= 151, Cb ~= 109 (valid skin YCrCb, dark-skin tone all Y < 120!)
        # Axes (102, 58) -> hw=205 > 0.55*w (198), aspect=0.57 >= 0.50, frac ~= 0.107 in (0.08, 0.14]
        cv2.ellipse(fr, (w // 2, 150), (102, 58), 0, 0, 360, (124, 82, 62), -1)
        # Subtle facial features keeping entire skin blob Y < 115 (non-bimodal, would fail y_thr=120 split!)
        cv2.circle(fr, (w // 2 - 32, 142), 7, (58, 38, 28), -1)
        cv2.circle(fr, (w // 2 + 32, 142), 7, (58, 38, 28), -1)
        cv2.ellipse(fr, (w // 2, 174), (16, 6), 0, 0, 180, (92, 52, 42), 2)
        # Textured torso below
        cv2.rectangle(fr, (60, 225), (300, 460), (210, 215, 225), -1)
        for sy in range(240, 450, 16):
            cv2.line(fr, (65, sy), (295, sy), (70, 85, 110), 3)
        frames_dark[t] = fr
    tr_dark = tracker.analyze_video_track(frames_dark, fps=24.0)
    assert tr_dark.has_eligible_subject is True
    assert tr_dark.shots[0].detection_method == "skin_heuristic_fallback"
    assert tr_dark.shots[0].person_count == 1

    # 2) Uniform warm brown sofa + smooth peach cushion (bimodal Y, frac > 0.14, ZERO facial edges) -> MUST reject (p=0)!
    frames_sofa = np.empty((n, h, w, 3), dtype=np.uint8)
    for t in range(n):
        fr = np.full((h, w, 3), (45, 70, 95), dtype=np.uint8)
        # Large warm brown sofa spanning upper half (frac > 0.14)
        cv2.rectangle(fr, (30, 30), (330, 260), (118, 78, 58), -1)
        # Smooth uniform peach cushion inside sofa (bimodal Y >= 190 vs ~88, zero eyes/mouth/edges!)
        cv2.ellipse(fr, (180, 140), (70, 75), 0, 0, 360, (236, 198, 178), -1)
        # Textured rug below so torso_std gate wouldn't mask a bad split
        cv2.rectangle(fr, (40, 265), (320, 460), (180, 185, 190), -1)
        for sy in range(275, 455, 16):
            cv2.line(fr, (45, sy), (315, sy), (60, 65, 75), 3)
        frames_sofa[t] = fr
    tr_sofa = tracker.analyze_video_track(frames_sofa, fps=24.0)
    assert tr_sofa.has_eligible_subject is False
    assert tr_sofa.shots[0].person_count == 0


def test_r1_p2_honest_outside_mask_and_physics_canonical_guard(tmp_path: Path, monkeypatch, capsys):
    """P2-A & P2-B: CLI reports unmeasured outside_mask as null; physics guard blocks monkeypatched/instance step."""
    import json
    from natupy_comfy import cli, physics

    # 1) _compute_outside_mask_max_diff returns None when unmeasurable and detects injected leaks
    a = np.full((4, 32, 32, 3), 100, dtype=np.uint8)
    b = a.copy()
    m = np.zeros((4, 32, 32), dtype=np.uint8)
    m[:, 8:24, 8:24] = 255
    assert cli._compute_outside_mask_max_diff(a, a, m) is None
    assert cli._compute_outside_mask_max_diff(a, b, np.zeros((0, 0, 0), dtype=np.uint8)) is None
    assert cli._compute_outside_mask_max_diff(a, b, m) == 0.0
    b[1, 2, 2, 0] = 151  # inject 51/255 = 0.2 leak outside mask!
    leak = cli._compute_outside_mask_max_diff(a, b, m)
    assert leak is not None and abs(leak - 51.0 / 255.0) < 1e-5

    # 2) CLI warp-only -> outside_mask_checked=False, outside_mask_max_diff=None; --guide-out -> True & 0.0
    vid = tmp_path / "p2_vid.mp4"
    wr = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (320, 240))
    for f in range(16):
        img = np.full((240, 320, 3), (195, 190, 185), dtype=np.uint8)
        dy = int(round(10.0 * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))))
        cx, cy = 160, 120 + dy
        cv2.circle(img, (cx, cy - 55), 20, (215, 175, 150), -1)
        cv2.rectangle(img, (cx - 26, cy - 30), (cx + 26, cy + 55), (45, 65, 130), -1)
        cv2.line(img, (cx - 10, cy - 28), (cx - 10, cy + 50), (235, 235, 235), 4)
        wr.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    wr.release()

    out_wo = tmp_path / "warp_only.mp4"
    rc_wo = cli.main(
        [
            str(vid), "-o", str(out_wo),
            "--roi-mode", "manual", "--view-angle", "side_right",
            "--volume", "534.21", "--condition", "none", "--warp-mode", "additive",
            "--confirm-adult", "--confirm-cg", "--print-json",
        ]
    )
    assert rc_wo == 0
    d_wo = json.loads(capsys.readouterr().out)
    assert d_wo["applied"] is True
    assert d_wo["outside_mask_checked"] is False
    assert d_wo["outside_mask_max_diff"] is None

    out_wg = tmp_path / "warp_g.mp4"
    out_g = tmp_path / "guide_g.mp4"
    rc_wg = cli.main(
        [
            str(vid), "-o", str(out_wg), "--guide-out", str(out_g),
            "--roi-mode", "manual", "--view-angle", "side_right",
            "--volume", "534.21", "--condition", "none", "--warp-mode", "additive",
            "--confirm-adult", "--confirm-cg", "--print-json",
        ]
    )
    assert rc_wg == 0
    d_wg = json.loads(capsys.readouterr().out)
    assert d_wg["applied"] is True
    assert d_wg["outside_mask_checked"] is True
    assert d_wg["outside_mask_max_diff"] == 0.0

    # 3) physics.py canonical SwayModel guard: monkeypatched natupy.SwayModel subclass AND instance m.step override
    natupy = physics._import_natupy()
    orig_sway = natupy.SwayModel

    # 3a) Instance-level m.step override must return False
    m_inst = orig_sway(400.0, "bra", adult=True, side="L")
    assert physics._can_use_fast_natupy_step(natupy, m_inst) is True
    m_inst.step = lambda *a, **k: orig_sway.step(m_inst, *a, **k)
    assert physics._can_use_fast_natupy_step(natupy, m_inst) is False

    # 3b) Replacing natupy.SwayModel with a subclass overriding step() must invoke subclass step() for BOTH L and R!
    calls_by_side = {"L": 0, "R": 0}

    class _SpySway(orig_sway):
        def step(self, dt, drive, *, arm=0.0):
            calls_by_side[self.side] += 1
            return super().step(dt, drive, arm=arm)

    monkeypatch.setattr(natupy, "SwayModel", _SpySway)
    sim = physics.simulate_from_activity(
        volume_ml=400.0,
        condition="bra",
        activity="jump_rope",
        frames=8,
        fps=24.0,
        confirm_adult_character=True,
    )
    assert sim.frames == 8
    assert calls_by_side["L"] > 0 and calls_by_side["R"] > 0, f"Expected both L & R custom step calls, got {calls_by_side}"

    # 3c) Mismatched arms_arr length raises ValueError
    m_chk = orig_sway(400.0, "bra", adult=True, side="L")
    with pytest.raises(ValueError):
        physics._fast_step_natupy_model(
            m_chk, 1.0 / 120.0, np.zeros((10, 9)), np.zeros((5,)), [0, 5], tuple(natupy.POINTS)
        )


def test_r2_non_overlapping_adjacent_faces_and_jacobian_cancellation_guard(monkeypatch):
    """Devin R2 P0 & P1: non-overlapping unequal-scale faces never collapse; fast Jacobian check catches cancellation."""
    monkeypatch.setattr(tracker, "_detect_hog_people_shot", lambda *a, **k: ([], 1))

    # 1) R2 P0: Adjacent non-overlapping faces (353 px anime face at x=[136..489] vs 75 px Haar face at x=[536..611],
    #    47 px horizontal gap, center dist 261 < 0.75 * 353 = 264.75) MUST fail closed for BOTH n=1 and n=16!
    for n_f in (1, 16):
        clip = np.repeat(_make_textured_park_bg(1280, 720, seed=91)[None, ...], n_f, axis=0)
        sids = [int(i) for i in np.unique(np.linspace(0, n_f - 1, min(n_f, 8), dtype=int))]

        def _adj_haar(*a, _n=n_f, _sids=sids, **k):
            obs: list[list[tracker._PersonObs]] = [[] for _ in range(_n)]
            fx, fy, fw, fh = 536.0, 434.0, 75.0, 75.0
            for i in _sids:
                obs[i].append(
                    _make_obs(
                        i,
                        (fx - 0.8 * fw, fy - 0.2 * fh, fx + 1.8 * fw, fy + 3.2 * fh),
                        (fx + 0.5 * fw, fy + 2.42 * fh),
                        fh / 185.0,
                        "opencv_haar",
                    )
                )
            return obs, max(1, _sids[1] - _sids[0]) if len(_sids) >= 2 else 1

        def _adj_anime(*a, _n=n_f, _sids=sids, **k):
            obs: list[list[tracker._PersonObs]] = [[] for _ in range(_n)]
            fx, fy, fw, fh = 136.0, 295.0, 353.0, 353.0
            for i in _sids:
                obs[i].append(
                    _make_obs(
                        i,
                        (fx - 0.55 * fw, fy - 0.10 * fh, fx + 1.55 * fw, fy + 2.30 * fh),
                        (fx + 0.5 * fw, fy + 1.44 * fh),
                        fh / 270.0,
                        "opencv_anime_lbp",
                    )
                )
            return obs, max(1, _sids[1] - _sids[0]) if len(_sids) >= 2 else 1

        monkeypatch.setattr(tracker, "_detect_haar_shot", _adj_haar)
        monkeypatch.setattr(tracker, "_detect_anime_face_shot", _adj_anime)
        res = tracker.analyze_video_track(clip, fps=24.0, compact_output=True)
        assert res.has_eligible_subject is False, f"n={n_f}: adjacent non-overlapping faces must fail closed!"
        assert res.shots[0].person_count == 2
        assert "SKIPPED_MULTI_PERSON_NO_TARGET" in res.shots[0].reason

    # 2) R2 P1a: Catastrophic float32 cancellation with |disp| <= 2048 (float32 det=+0.25, true float64 det=-0.0868)
    dx_cat = np.array([[303.1522, -1556.8373], [1855.0322, -500.0]], dtype=np.float32).repeat(8, 0).repeat(8, 1)
    dy_cat = np.array([[-184.31023, 1929.9857], [-1946.4226, -500.0]], dtype=np.float32).repeat(8, 0).repeat(8, 1)
    assert warp.compute_pixel_det_j_min(dx_cat, dy_cat) >= 0.24
    assert warp.compute_pixel_det_j_min(dx_cat.astype(np.float64), dy_cat.astype(np.float64)) < 0.0
    u_c, v_c, cl_c, rep_c = warp._clamp_pixel_det_j_roi(dx_cat, dy_cat, floor=0.20, target=0.205)
    assert cl_c is True and math.isfinite(rep_c) and rep_c >= 0.20
    assert warp.compute_pixel_det_j_min(u_c, v_c) >= 0.20
    assert warp.compute_pixel_det_j_min(u_c.astype(np.float64), v_c.astype(np.float64)) >= 0.20

    # 3) R2 P1b: Subpixel boundary field where float32 rounds to >= 0.20 while exact float64 det is 0.1999999927
    yy, xx = np.mgrid[:8, :8].astype(np.float32)
    dx_sub = np.float32(0.14) * xx
    dy_sub = np.float32(0.76744187) * yy
    assert warp.compute_pixel_det_j_min(dx_sub.astype(np.float64), dy_sub.astype(np.float64)) < 0.20
    u_s, v_s, cl_s, rep_s = warp._clamp_pixel_det_j_roi(dx_sub, dy_sub, floor=0.20, target=0.205)
    assert cl_s is True and math.isfinite(rep_s) and rep_s >= 0.20
    assert warp.compute_pixel_det_j_min(u_s, v_s) >= 0.20
    assert warp.compute_pixel_det_j_min(u_s.astype(np.float64), v_s.astype(np.float64)) >= 0.20
