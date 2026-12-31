"""R1 audit regression tests for Layer 2 Temporal (`natupy_comfy/temporal/*`)."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pytest

from natupy_comfy.perception.protocol import AlphaROI, FramePerception, PersonPerception
from natupy_comfy.temporal import camera, fail_closed, occlusion, pipeline, tracklet
from natupy_comfy.temporal.tracklet import PersonObs
from natupy_comfy.tracker import analyze_video_track


def _coco17_person(
    cx: float,
    cy: float = 200.0,
    scale: float = 0.7,
    *,
    conf: float = 0.90,
    back: bool = False,
    forearm_across_chest: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    xy = np.zeros((17, 2), dtype=np.float32)
    cf = np.full(17, conf, dtype=np.float32)
    sh_y = cy - 50.0 * scale
    hip_y = cy + 110.0 * scale
    if back:
        # Swapped shoulders (l_sh left of r_sh) + low face conf -> true 180° back-view
        xy[0] = [cx, cy - 110.0 * scale]
        cf[0] = cf[1] = cf[2] = 0.08
        xy[5] = [cx - 55.0 * scale, sh_y]
        xy[6] = [cx + 55.0 * scale, sh_y]
    else:
        xy[0] = [cx, cy - 110.0 * scale]
        xy[1] = [cx + 12.0 * scale, cy - 120.0 * scale]
        xy[2] = [cx - 12.0 * scale, cy - 120.0 * scale]
        xy[3] = [cx + 24.0 * scale, cy - 115.0 * scale]
        xy[4] = [cx - 24.0 * scale, cy - 115.0 * scale]
        xy[5] = [cx + 55.0 * scale, sh_y]
        xy[6] = [cx - 55.0 * scale, sh_y]
    if forearm_across_chest:
        xy[7] = [cx + 55.0 * scale, cy - 5.0 * scale]
        xy[8] = [cx - 60.0 * scale, cy + 5.0 * scale]
        xy[9] = [cx + 10.0 * scale, cy - 5.0 * scale]
        xy[10] = [cx + 15.0 * scale, cy + 5.0 * scale]
    else:
        xy[7] = [cx + 75.0 * scale, sh_y + 60.0 * scale]
        xy[8] = [cx - 75.0 * scale, sh_y + 60.0 * scale]
        xy[9] = [cx + 80.0 * scale, sh_y + 120.0 * scale]
        xy[10] = [cx - 80.0 * scale, sh_y + 120.0 * scale]
    xy[11] = [cx + 40.0 * scale, hip_y]
    xy[12] = [cx - 40.0 * scale, hip_y]
    xy[13] = [cx + 40.0 * scale, hip_y + 80.0 * scale]
    xy[14] = [cx - 40.0 * scale, hip_y + 80.0 * scale]
    xy[15] = [cx + 40.0 * scale, hip_y + 150.0 * scale]
    xy[16] = [cx - 40.0 * scale, hip_y + 150.0 * scale]
    return xy, cf


def _obs(
    t: int,
    cx: float,
    cy: float = 200.0,
    *,
    bw: float = 110.0,
    bh: float = 260.0,
    ppm: float = 0.5,
    conf: float = 0.90,
    method: str = "onnx_yolox_rtmpose",
    kpts_conf: np.ndarray | None = None,
) -> PersonObs:
    xy, cf = _coco17_person(cx, cy, scale=ppm / 0.7, conf=conf)
    if kpts_conf is not None:
        cf = kpts_conf.astype(np.float32)
    return PersonObs(
        frame_idx=t,
        bbox=(cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh),
        torso_xy=(cx, cy),
        anchor_type="thorax_midline",
        px_per_mm=ppm,
        native_px_per_mm=ppm,
        yaw_rad=0.0,
        confidence=conf,
        kpts_xy=xy,
        kpts_conf=cf,
        method=method,
    )


def _person_perc(
    cx: float,
    cy: float = 200.0,
    *,
    scale: float = 0.7,
    conf: float = 0.90,
    source: str = "onnx_yolox_rtmpose",
    back: bool = False,
    has_torso_anchor: bool = True,
    forearm_across_chest: bool = False,
    kpts_conf_override: np.ndarray | None = None,
    bbox_override: tuple[float, float, float, float] | None = None,
) -> PersonPerception:
    xy, cf = _coco17_person(cx, cy, scale=scale, conf=conf, back=back, forearm_across_chest=forearm_across_chest)
    if kpts_conf_override is not None:
        cf = kpts_conf_override.astype(np.float32)
    bbox = bbox_override or (cx - 58.0 * scale / 0.7, cy - 135.0 * scale / 0.7, cx + 58.0 * scale / 0.7, cy + 165.0 * scale / 0.7)
    return PersonPerception(
        bbox_xyxy=bbox,
        det_score=conf,
        kpts_xy=xy,
        kpts_conf=cf,
        source=source,
        has_torso_anchor=has_torso_anchor,
    )


class _FnBackend:
    def __init__(self, fn):
        self._fn = fn
        self.calls: list[tuple[bool, bool]] = []
        self.closed = False

    def perceive_shot(self, frames_u8_rgb, *, run_segmentation=True, external_person_mask=None):
        self.calls.append((bool(run_segmentation), external_person_mask is not None))
        return [FramePerception(t, self._fn(t)) for t in range(frames_u8_rgb.shape[0])]

    def close(self):
        self.closed = True


def _make_pose_json(frames_people: list[list[tuple[float, float, float]]], w: int = 640, h: int = 400) -> str:
    out = []
    for ppl in frames_people:
        entries = []
        for cx, cy, sc in ppl:
            xy, cf = _coco17_person(cx, cy, scale=sc)
            flat: list[float] = []
            for i in range(17):
                flat.extend([float(xy[i, 0]), float(xy[i, 1]), float(cf[i])])
            entries.append({"pose_keypoints_2d": flat})
        out.append({"canvas_width": w, "canvas_height": h, "people": entries})
    return json.dumps(out)


def test_crossing_hungarian_velocity_devin_24f_and_astra_6f():
    # 1. Astra 6f jump-past crossing fixture: [90,130,170,210,250,290] vs [310,270,230,190,150,110]
    p0_xs = [90.0, 130.0, 170.0, 210.0, 250.0, 290.0]
    p1_xs = [310.0, 270.0, 230.0, 190.0, 150.0, 110.0]
    obs_6 = [[_obs(t, p0_xs[t]), _obs(t, p1_xs[t])] for t in range(6)]
    tr_6 = tracklet.match_tracklets(obs_6, 400, 400)
    assert len(tr_6) == 2
    xs_pair = sorted([[o.torso_xy[0] for o in tr] for tr in tr_6], key=lambda arr: arr[0])
    assert xs_pair[0] == p0_xs
    assert xs_pair[1] == p1_xs

    # Crossing interval (t=2->3 jumps past midpoint x=200) MUST trigger ambiguous_crossing & w_track == 0.0
    cross_6 = fail_closed.detect_ambiguous_crossing(tr_6[0], [tr_6[1]], np.full(6, 0.5))
    assert bool(cross_6[2]) and bool(cross_6[3])
    wt_6, _, _, rs_6 = fail_closed.compute_fail_closed_w_track(
        selected_obs=tr_6[0],
        anchor_x=np.array(p0_xs),
        anchor_y=np.full(6, 200.0),
        ppm_series=np.full(6, 0.5),
        yaw_rad=np.zeros(6),
        width=400,
        height=400,
        det_method="onnx_yolox_rtmpose",
        crossing_flags=cross_6,
    )
    assert float(wt_6[2]) == 0.0 and float(wt_6[3]) == 0.0
    assert rs_6[2] == "ambiguous_crossing" and rs_6[3] == "ambiguous_crossing"

    # 2. Devin 24f crossing fixture: x: 192 -> 576 vs 576 -> 192 across ALL 4 views
    p0_24 = [float(v) for v in np.linspace(192.0, 576.0, 24)]
    p1_24 = [float(v) for v in np.linspace(576.0, 192.0, 24)]
    obs_24 = [[_obs(t, p0_24[t], bw=96.0), _obs(t, p1_24[t], bw=96.0)] for t in range(24)]
    tr_24 = tracklet.match_tracklets(obs_24, 768, 400)
    assert len(tr_24) == 2
    pair_24 = sorted([[o.torso_xy[0] for o in tr] for tr in tr_24], key=lambda arr: arr[0])
    assert np.allclose(pair_24[0], p0_24)
    assert np.allclose(pair_24[1], p1_24)

    frames_24 = np.full((24, 400, 768, 3), 0.65, dtype=np.float32)
    b_cross = _FnBackend(lambda t: [_person_perc(p0_24[t]), _person_perc(p1_24[t])])
    for view in ("auto", "front", "side_left", "side_right"):
        res = analyze_video_track(
            frames_24,
            fps=24.0,
            target_track=0,
            view_angle=view,
            camera_stabilize=False,
            bg_lock_mode="off",
            perception_backend=b_cross,
        )
        sh = res.shots[0]
        assert sh.eligible is True
        assert bool(np.any(sh.crossing_flags)), f"Crossing not flagged for view={view}"
        # Crossing frames MUST strictly zero w_track across all 4 views
        assert np.all(sh.w_track[sh.crossing_flags] == 0.0), f"Non-zero w_track on crossing frame for view={view}"
        # Confirm Track 0 stayed on Person 0 (192 -> 576), never swapped back onto Person 1!
        assert sh.anchor_x_px[-1] > 500.0 and sh.anchor_x_px[0] < 250.0

    # 3. Scale consistency keeps distinct-scale tracks aligned when crossing exactly
    obs_sc = [
        [_obs(0, 140.0, bw=140.0, ppm=0.7), _obs(0, 260.0, bw=70.0, ppm=0.35)],
        [_obs(1, 200.0, bw=140.0, ppm=0.7), _obs(1, 200.0, bw=70.0, ppm=0.35)],
        [_obs(2, 240.0, bw=140.0, ppm=0.7), _obs(2, 160.0, bw=70.0, ppm=0.35)],
    ]
    tr_sc = tracklet.match_tracklets(obs_sc, 400, 400)
    assert len(tr_sc) == 2
    by_ppm = sorted(tr_sc, key=lambda tr: tr[0].px_per_mm)
    assert [o.torso_xy[0] for o in by_ppm[0]] == [260.0, 200.0, 160.0]
    assert [o.torso_xy[0] for o in by_ppm[1]] == [140.0, 200.0, 240.0]


@pytest.mark.parametrize("second_frames", ([5, 6], [0, 5, 10, 15, 20]))
def test_brief_and_intermittent_second_adult_skip_if_multiple(second_frames: list[int]):
    n, h, w = 24, 400, 640
    frames = np.full((n, h, w, 3), 0.70, dtype=np.float32)

    # 1. External pose source
    pose_frames = [
        [(160.0, 200.0, 0.7), (480.0, 200.0, 0.7)] if t in second_frames else [(160.0, 200.0, 0.7)]
        for t in range(n)
    ]
    res_ext = analyze_video_track(
        frames,
        fps=24.0,
        pose_keypoints_json=_make_pose_json(pose_frames, w=w, h=h),
        bg_lock_mode="off",
        camera_stabilize=False,
    )
    assert res_ext.has_eligible_subject is False
    assert res_ext.shots[0].person_count == 2
    assert "SKIPPED_MULTI_PERSON_NO_TARGET" in res_ext.reason

    # 2. ONNX CPU source (credible 2nd adult: det_score=0.75, confident head/sh/hip)
    b_onnx = _FnBackend(
        lambda t: [_person_perc(160.0), _person_perc(480.0, conf=0.75)] if t in second_frames else [_person_perc(160.0)]
    )
    res_onnx = analyze_video_track(
        frames,
        fps=24.0,
        bg_lock_mode="off",
        camera_stabilize=False,
        perception_backend=b_onnx,
    )
    assert res_onnx.has_eligible_subject is False
    assert res_onnx.shots[0].person_count == 2
    assert "SKIPPED_MULTI_PERSON_NO_TARGET" in res_onnx.reason


def test_s3_style_arm_hallucination_stays_single_person():
    n, h, w = 124, 544, 960
    frames = np.full((n, h, w, 3), 0.60, dtype=np.float32)
    arm_cf = np.array([0.20, 0.18, 0.21, 0.19, 0.20, 0.25, 0.27, 0.51, 0.43, 0.48, 0.52, 0.20, 0.17, 0.1, 0.1, 0.1, 0.1], dtype=np.float32)

    def _fn(t: int):
        ppl = [_person_perc(450.0, 270.0, scale=1.0, conf=0.88, bbox_override=(66.0, 70.0, 850.0, 534.0))]
        if t in (96, 118, 120):
            score = 0.55 if t == 120 else 0.465
            ppl.append(
                _person_perc(
                    760.0,
                    390.0,
                    scale=0.6,
                    conf=score,
                    kpts_conf_override=arm_cf,
                    bbox_override=(580.0, 235.0, 950.0, 540.0),
                )
            )
        return ppl

    res = analyze_video_track(frames, fps=24.0, bg_lock_mode="off", camera_stabilize=False, perception_backend=_FnBackend(_fn))
    assert res.has_eligible_subject is True
    assert res.shots[0].person_count == 1


def test_all_confirmed_adults_preserves_canonical_track_ids():
    n, h, w = 8, 400, 800
    frames = np.full((n, h, w, 3), 0.70, dtype=np.float32)

    # Track #0 is back-facing (ineligible), Tracks #1 & #2 are eligible
    b_back_first = _FnBackend(
        lambda _t: [
            _person_perc(140.0, back=True),
            _person_perc(400.0),
            _person_perc(660.0),
        ]
    )
    res = analyze_video_track(
        frames,
        fps=24.0,
        analyze_all_people=True,
        bg_lock_mode="off",
        camera_stabilize=False,
        perception_backend=b_back_first,
    )
    sh = res.shots[0]
    assert sh.eligible is True
    assert sh.selected_track == -1
    assert sh.person_count == 3
    assert [s.selected_track for s in sh.sub_tracks] == [0, 1, 2]
    assert all(s is not sh for s in sh.sub_tracks)
    assert all(s.sub_tracks == [] for s in sh.sub_tracks)
    elig_subs = [s for s in sh.sub_tracks if s.eligible]
    assert [s.selected_track for s in elig_subs] == [1, 2]

    # Track #0 partial/face-only (no torso anchor), Tracks #1 & #2 eligible torso tracks
    b_partial_first = _FnBackend(
        lambda _t: [
            _person_perc(120.0, has_torso_anchor=False),
            _person_perc(400.0),
            _person_perc(680.0),
        ]
    )
    res_p = analyze_video_track(
        frames,
        fps=24.0,
        analyze_all_people=True,
        bg_lock_mode="off",
        camera_stabilize=False,
        perception_backend=b_partial_first,
    )
    sh_p = res_p.shots[0]
    assert sh_p.selected_track == -1
    assert sh_p.person_count == 3
    assert [s.selected_track for s in sh_p.sub_tracks] == [1, 2]
    assert all(s.eligible for s in sh_p.sub_tracks)


@pytest.mark.parametrize("sparse_occ", (False, True))
def test_all_confirmed_adults_occlusion_union(sparse_occ: bool):
    n, h, w = 8, 400, 768
    frames = np.full((n, h, w, 3), 0.70, dtype=np.float32)

    # Person 0 (left, x=180) has normal arms; Person 1 (right, x=560) has forearm crossing chest!
    b_occ = _FnBackend(
        lambda _t: [
            _person_perc(180.0, 200.0, forearm_across_chest=False),
            _person_perc(560.0, 200.0, forearm_across_chest=True),
        ]
    )
    res = analyze_video_track(
        frames,
        fps=24.0,
        analyze_all_people=True,
        bg_lock_mode="off",
        camera_stabilize=False,
        sparse_occlusion=sparse_occ,
        compact_output=sparse_occ,
        perception_backend=b_occ,
    )
    assert res.has_eligible_subject is True
    assert len(res.shots[0].sub_tracks) == 2

    if sparse_occ:
        assert res.occ_patches is not None
        p0 = res.occ_patches[0]
        assert p0 is not None
        px0, py0, px1, py1, arr = p0
        full = np.zeros((h, w), dtype=np.float32)
        full[py0:py1, px0:px1] = arr.astype(np.float32) / 255.0
    else:
        full = res.occlusion_mask[0]

    # Check Person 1's chest center (x=560, y=200) has preserved occlusion!
    p1_chest_max = float(full[180:220, 540:590].max())
    assert p1_chest_max > 0.5, f"Person 1 forearm-over-chest occlusion dropped (sparse={sparse_occ}): max={p1_chest_max}"
    # Check Person 0's arms are also still present on the left half
    p0_arm_max = float(full[:, :320].max())
    assert p0_arm_max > 0.5


def test_fail_closed_unconditional_zero_clamp():
    # Choose shoulder conf so c_frame = 0.6*sh + 0.4*conf gives smoothstep ~ 0.004672 (< 0.02, > 0.0)
    # smoothstep(u) = 3u^2 - 2u^3 = 0.004672 => u ~= 0.04 => c_frame = 0.30 + 0.04*0.25 = 0.31
    obs_low = [_obs(0, 200.0, conf=0.31, kpts_conf=np.full(17, 0.31, dtype=np.float32))]
    wt, _, _, _ = fail_closed.compute_fail_closed_w_track(
        selected_obs=obs_low,
        anchor_x=np.array([200.0]),
        anchor_y=np.array([200.0]),
        ppm_series=np.array([0.5]),
        yaw_rad=np.array([0.0]),
        width=400,
        height=400,
        det_method="onnx_yolox_rtmpose",
    )
    assert float(wt[0]) == 0.0


def test_bg_lock_off_strictly_ignores_person_mask():
    n, h, w = 8, 256, 256
    frames = np.full((n, h, w, 3), 0.70, dtype=np.float32)
    collapsed_pmask = np.zeros((n, h, w), dtype=np.float32)
    b = _FnBackend(lambda _t: [_person_perc(128.0, 128.0, scale=0.5)])
    res = analyze_video_track(
        frames,
        fps=24.0,
        bg_lock_mode="off",
        person_mask=collapsed_pmask,
        camera_stabilize=False,
        perception_backend=b,
    )
    sh = res.shots[0]
    assert b.calls == [(False, False)]
    assert sh.eligible is True
    assert sh.matte_active is False
    assert all(m is None for m in sh.person_mattes)
    assert not bool(np.any(sh.matte_collapse_flags))
    assert float(np.min(sh.w_track)) > 0.5


def test_manual_mode_creates_at_most_one_pphumanseg_session(monkeypatch: pytest.MonkeyPatch):
    created = 0
    closed = 0

    class _FakeSeg:
        def __init__(self, model_dir=None, offline=False):
            nonlocal created
            created += 1

        def segment_person_roi(self, rgb_u8, bbox_xyxy):
            m = np.ones((192, 192), dtype=np.float32)
            return AlphaROI(0, 0, rgb_u8.shape[1], rgb_u8.shape[0], m)

        def close(self):
            nonlocal closed
            closed += 1

    import natupy_comfy.perception.onnx_cpu as onnx_cpu

    monkeypatch.setattr(onnx_cpu, "PPHumanSegRoi", _FakeSeg)
    frames = np.full((6, 256, 256, 3), 0.5, dtype=np.float32)
    res = analyze_video_track(
        frames,
        fps=24.0,
        roi_mode="manual",
        bg_lock_mode="auto",
        camera_stabilize=False,
    )
    assert res.has_eligible_subject is True
    assert created == 1, f"Expected exactly 1 PPHumanSegRoi session, got {created}"
    assert closed == 1


def test_onnx_backend_closed_and_trimmed_before_phase2(monkeypatch: pytest.MonkeyPatch):
    events: list[str] = []

    class _FakeOnnxBackend:
        def __init__(self, **kwargs):
            events.append("init")

        def perceive_shot(self, frames_u8_rgb, *, run_segmentation=True, external_person_mask=None):
            events.append("perceive")
            out = []
            for t in range(frames_u8_rgb.shape[0]):
                p = _person_perc(160.0, 160.0, scale=0.55)
                p.person_matte = AlphaROI(0, 0, 320, 320, np.ones((64, 64), dtype=np.float32))
                out.append(FramePerception(t, [p]))
            return out

        def close(self):
            events.append("close")

    orig_analyze = pipeline._analyze_single_shot
    orig_trim = pipeline._trim_process_heap

    def _spy_analyze(*args, **kwargs):
        events.append("phase2_analyze")
        return orig_analyze(*args, **kwargs)

    def _spy_trim():
        events.append("trim")
        orig_trim()

    import natupy_comfy.perception.onnx_cpu as onnx_cpu

    monkeypatch.setattr(onnx_cpu, "OnnxCpuBackend", _FakeOnnxBackend)
    monkeypatch.setattr(pipeline, "_analyze_single_shot", _spy_analyze)
    monkeypatch.setattr(pipeline, "_trim_process_heap", _spy_trim)

    frames = np.full((6, 320, 320, 3), 0.6, dtype=np.float32)
    res = analyze_video_track(frames, fps=24.0, bg_lock_mode="auto", camera_stabilize=False)
    assert res.has_eligible_subject is True
    assert events.index("close") < events.index("phase2_analyze")
    assert events.index("trim") < events.index("phase2_analyze")


@pytest.mark.parametrize("compact_u8", (False, True))
@pytest.mark.parametrize("yaw_deg", (-45.0, 0.0, 45.0))
def test_rasterize_pose_capsules_patch_matches_full_frame(compact_u8: bool, yaw_deg: float):
    h, w = 360, 480
    kp = {
        "r_elb": (160.0, 180.0, 0.9),
        "r_wri": (230.0, 210.0, 0.9),
        "l_elb": (320.0, 175.0, 0.9),
        "l_wri": (250.0, 205.0, 0.9),
    }
    patch = occlusion.rasterize_pose_capsules_patch(kp, math.radians(yaw_deg), 240.0, 0.6, h, w, compact_u8=compact_u8)
    full = occlusion.rasterize_pose_capsules(kp, math.radians(yaw_deg), 240.0, 0.6, h, w, compact_u8=compact_u8)
    assert patch is not None and full is not None
    x0, y0, x1, y1, arr = patch
    assert arr.shape[0] < h and arr.shape[1] < w
    reconstructed = np.zeros_like(full)
    reconstructed[y0:y1, x0:x1] = arr
    assert np.array_equal(reconstructed, full)

    # Off-screen clipped arm returns None cleanly
    kp_off = {
        "r_elb": (-500.0, -500.0, 0.9),
        "r_wri": (-450.0, -450.0, 0.9),
        "l_elb": (-500.0, -500.0, 0.9),
        "l_wri": (-450.0, -450.0, 0.9),
    }
    assert occlusion.rasterize_pose_capsules_patch(kp_off, 0.0, 240.0, 0.6, h, w, compact_u8=compact_u8) is None


def test_short_shot_8frame_linear_pan_detrend():
    pan_8 = np.linspace(-10.5, 10.5, 8)
    detrended = camera.zero_phase_bandpass(pan_8, fps=24.0, low_hz=0.75, high_hz=4.5)
    assert float(np.max(np.abs(detrended))) < 1e-10

    for n_len in (6, 7, 8, 9, 10, 11):
        out = camera.zero_phase_bandpass(np.linspace(-10.0, 10.0, n_len), fps=24.0)
        assert out.shape == (n_len,)
        assert np.all(np.isfinite(out))


def test_yaw_3frame_median_smoothing_preserves_backview():
    n, h, w = 10, 400, 400
    frames = np.full((n, h, w, 3), 0.70, dtype=np.float32)

    def _fn(t: int):
        if t == 5:
            return [_person_perc(200.0, 200.0, back=True)]
        # Inject a single-frame nose spike at t=2 (otherwise steady frontal)
        p = _person_perc(200.0, 200.0)
        if t == 2:
            p.kpts_xy[0, 0] += 35.0
        return [p]

    res = analyze_video_track(frames, fps=24.0, bg_lock_mode="off", camera_stabilize=False, perception_backend=_FnBackend(_fn))
    sh = res.shots[0]
    assert sh.eligible is True
    # Single-frame yaw spike at t=2 smoothed cleanly toward frontal (0°)
    assert abs(math.degrees(float(sh.yaw_rad[2]))) < 1.0
    # Observed 180° back-view at t=5 preserved strictly!
    assert float(sh.w_yaw[5]) == 0.0
    assert abs(math.degrees(float(sh.yaw_rad[5]))) > 125.0
