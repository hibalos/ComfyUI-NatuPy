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
    assert natupy_comfy.__version__ == "0.2.5"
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

    # 2) Strong photorealistic Haar (8/8) NEVER triggers anime LBP override
    anime_called = []

    def _strong_haar(_frames, view_hint="auto"):
        obs: list[list[tracker._PersonObs]] = [[] for _ in range(n)]
        for i in sids:
            obs[i].append(_make_obs(i, (120.0, 140.0, 320.0, 480.0), (220.0, 380.0), 0.55, "opencv_haar"))
        return obs, sids[1] - sids[0]

    def _spy_anime(*a, **k):
        anime_called.append(True)
        return _anime_single_obs(), sids[1] - sids[0]

    monkeypatch.setattr(tracker, "_detect_haar_shot", _strong_haar)
    monkeypatch.setattr(tracker, "_detect_anime_face_shot", _spy_anime)
    res_haar = tracker.analyze_video_track(clip, fps=24.0)
    assert res_haar.shots[0].detection_method == "opencv_haar"
    assert res_haar.shots[0].person_count == 1
    assert not anime_called

    # 3) Mixed scene: 1 anime face (left) + 1 weak separate Haar real human (right) -> person_count == 2 fail-closed
    clip_w = np.repeat(_make_textured_park_bg(480, 960, seed=13)[None, ...], n, axis=0)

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
