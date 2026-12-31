"""R2 audit regression tests for natupy_comfy.advisor (Lane C)."""

from __future__ import annotations

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import cv2
import numpy as np
import pytest

from natupy_comfy.advisor import (
    ShotAdvice,
    _crop_for_shot_frame,
    _inspected_anchors_for_shot,
    _inspected_track_ids_for_shot,
    _observed_frames_for_track,
    apply_monotonic_advice_for_shot,
    query_semantic_advisor,
    select_advisor_frame_indices_by_shot,
)
from natupy_comfy.temporal.pipeline import ShotTrack, TrackAnalysisResult


def _make_shot(
    start: int,
    end: int,
    *,
    eligible: bool = True,
    person_count: int = 1,
    selected_track: int = 0,
    anchor_x: float | np.ndarray = 100.0,
    anchor_y: float | np.ndarray = 150.0,
    px_per_mm: float = 0.25,
    sub_tracks: list[ShotTrack] | None = None,
    detected_people_f0: list[dict[str, Any]] | None = None,
    w_track: np.ndarray | None = None,
    pose_per_frame: list[dict[str, tuple[float, float, float]] | None] | None = None,
    observed_frame_indices: tuple[int, ...] | list[int] | None = None,
    all_people_boxes_by_frame: dict[int, list[tuple[int, float, float, float, float]]] | None = None,
    track_id: int | None = None,
    reason: str = "ELIGIBLE",
) -> ShotTrack:
    n = max(1, end - start)
    ax_arr = (
        np.asarray(anchor_x, dtype=np.float32)
        if isinstance(anchor_x, np.ndarray)
        else np.full(n, float(anchor_x), dtype=np.float32)
    )
    ay_arr = (
        np.asarray(anchor_y, dtype=np.float32)
        if isinstance(anchor_y, np.ndarray)
        else np.full(n, float(anchor_y), dtype=np.float32)
    )
    wt = np.asarray(w_track, dtype=np.float32) if w_track is not None else np.ones(n, dtype=np.float32)
    shot = ShotTrack(
        start=start,
        end=end,
        eligible=eligible,
        reason=reason,
        detection_method="mock",
        person_count=person_count,
        selected_track=selected_track,
        px_per_mm=px_per_mm,
        anchor_type="thorax_midline",
        anchor_x_px=ax_arr,
        anchor_y_px=ay_arr,
        drive_x_m=np.zeros(n, dtype=np.float32),
        drive_y_m=np.zeros(n, dtype=np.float32),
        drive_z_m=np.zeros(n, dtype=np.float32),
        yaw_rad=np.zeros(n, dtype=np.float32),
        view_angle="front",
        chest_tilt_deg=0.0,
        camera_comp_method="none",
        tracker_noise_px=0.0,
        observed_rel_y_px=np.zeros(n, dtype=np.float32),
        observed_conf=np.ones(n, dtype=np.float32),
        occ_coverage=np.zeros(n, dtype=np.float32),
        is_quasi_static_occ=np.zeros(n, dtype=bool),
        has_external_matte=False,
        w_track=wt,
        w_yaw=np.ones(n, dtype=np.float32),
        w_pose=np.ones(n, dtype=np.float32),
        w_visible=np.ones(n, dtype=np.float32),
        pose_per_frame=list(pose_per_frame) if pose_per_frame is not None else [],
        detected_people_f0=list(detected_people_f0 or []),
        sub_tracks=list(sub_tracks or []),
    )
    if observed_frame_indices is not None:
        setattr(shot, "observed_frame_indices", tuple(observed_frame_indices))
    if all_people_boxes_by_frame is not None:
        setattr(shot, "all_people_boxes_by_frame", dict(all_people_boxes_by_frame))
    if track_id is not None:
        setattr(shot, "track_id", int(track_id))
    return shot


def _make_track(shots: list[ShotTrack], *, frames: int | None = None, h: int = 300, w: int = 960) -> TrackAnalysisResult:
    tot = frames if frames is not None else max((s.end for s in shots), default=0)
    elig = any(s.eligible for s in shots)
    return TrackAnalysisResult(
        frames=tot,
        height=h,
        width=w,
        fps=24.0,
        shots=shots,
        occlusion_mask=np.zeros((tot, h, w), dtype=np.float32),
        has_external_matte=False,
        has_eligible_subject=elig,
        reason="ELIGIBLE" if elig else "SKIPPED_MULTI_PERSON_NO_TARGET",
    )


class _MockServer:
    def __init__(self) -> None:
        self.responses: list[tuple[int, dict[str, Any]]] = []
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self._call_idx = 0
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                ln = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(ln).decode("utf-8") if ln else "{}"
                parent.requests.append((self.path, json.loads(raw_body)))
                idx = min(parent._call_idx, len(parent.responses) - 1)
                parent._call_idx += 1
                code, payload = parent.responses[idx]
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: Any) -> None:
                return

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self._srv.server_address[1]}"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def start(self) -> "_MockServer":
        self._thread.start()
        return self

    def reset(self, responses: list[tuple[int, dict[str, Any]]]) -> None:
        self.responses = list(responses)
        self.requests.clear()
        self._call_idx = 0

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()


def _sysone(
    armor: float = 0.05,
    non_living: float = 0.05,
    contact: float = 0.05,
    minor: float = 0.01,
    garment: str = "bra",
) -> dict[str, Any]:
    return {
        "answers": {
            "rigid_armor_or_heavy_coat": {"noul": armor},
            "non_living_subject": {"noul": non_living},
            "resting_contact_occlusion": {"noul": contact},
            "possible_under_18": {"noul": minor},
            "garment_support": {"choice": garment},
        }
    }


def _decode_data_uri_rgb(uri: str) -> np.ndarray:
    b64 = uri.split(",", 1)[1]
    buf = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    assert bgr is not None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def test_p0_1_observed_frames_priority_and_pose_and_w_track_fallbacks():
    shot = _make_shot(0, 36, selected_track=0)

    # 1) observed_frame_indices takes highest priority even when w_track is all ones.
    sub_obs = _make_shot(
        0,
        36,
        selected_track=1,
        observed_frame_indices=(2, 3, 4, 5, 6, 7, 8, 9, 10),
        w_track=np.ones(36, dtype=np.float32),
    )
    assert _observed_frames_for_track(sub_obs, shot) == set(range(2, 11))

    # 2) pose_per_frame with valid conf>0 keypoints takes priority over w_track.
    pose_pf: list[dict[str, tuple[float, float, float]] | None] = [None] * 36
    pose_pf[4] = {"nose": (10.0, 20.0, 0.0)}  # conf==0 -> NOT valid
    pose_pf[5] = {"nose": (10.0, 20.0, 0.8)}
    pose_pf[9] = {"left_shoulder": (15.0, 25.0, 0.6)}
    sub_pose = _make_shot(0, 36, selected_track=1, pose_per_frame=pose_pf, w_track=np.ones(36, dtype=np.float32))
    assert _observed_frames_for_track(sub_pose, shot) == {5, 9}

    # 2b) Populated all-None pose_per_frame returns empty set (does NOT fall through to w_track).
    sub_empty_pose = _make_shot(0, 36, selected_track=1, pose_per_frame=[None] * 36, w_track=np.ones(36, dtype=np.float32))
    assert _observed_frames_for_track(sub_empty_pose, shot) == set()

    # 3) Synthetic mock without observed_frame_indices or pose_per_frame falls back to w_track > 0.
    wt = np.zeros(36, dtype=np.float32)
    wt[2:11] = 1.0
    sub_wt = _make_shot(0, 36, selected_track=1, w_track=wt)
    assert _observed_frames_for_track(sub_wt, shot) == set(range(2, 11))

    # 4) Empty w_track fallback returns full shot range.
    sub_no_wt = _make_shot(10, 15, selected_track=0, w_track=np.zeros(0, dtype=np.float32))
    assert _observed_frames_for_track(sub_no_wt, sub_no_wt) == {10, 11, 12, 13, 14}


@pytest.mark.parametrize("mode", ["observed_frame_indices", "pose_per_frame", "w_track"])
def test_p0_1_default_sampling_covers_short_lived_sub_track_and_records_anchors(mode: str):
    # 36f clip: Person 0 observed on 0..35, Person 1 observed on 2..10 ONLY.
    ax0 = np.full(36, 120.0, dtype=np.float32)
    ay0 = np.full(36, 160.0, dtype=np.float32)
    # Person 1 has a clear median (x=310.0, y=195.0) distinct from mean (outlier at frame 0 ignored).
    ax1 = np.full(36, 999.0, dtype=np.float32)
    ay1 = np.full(36, 999.0, dtype=np.float32)
    obs1_vals_x = [300.0, 302.0, 305.0, 308.0, 310.0, 312.0, 315.0, 318.0, 420.0]
    obs1_vals_y = [180.0, 185.0, 190.0, 192.0, 195.0, 196.0, 198.0, 200.0, 260.0]
    for i, fid in enumerate(range(2, 11)):
        ax1[fid] = obs1_vals_x[i]
        ay1[fid] = obs1_vals_y[i]

    if mode == "observed_frame_indices":
        sub0 = _make_shot(0, 36, person_count=2, selected_track=0, anchor_x=ax0, anchor_y=ay0, observed_frame_indices=tuple(range(36)))
        sub1 = _make_shot(0, 36, person_count=2, selected_track=1, anchor_x=ax1, anchor_y=ay1, observed_frame_indices=tuple(range(2, 11)))
    elif mode == "pose_per_frame":
        pose0 = [{"nose": (120.0, 110.0, 0.9)} for _ in range(36)]
        pose1: list[dict[str, tuple[float, float, float]] | None] = [
            {"nose": (310.0, 140.0, 0.9)} if 2 <= f <= 10 else None for f in range(36)
        ]
        sub0 = _make_shot(0, 36, person_count=2, selected_track=0, anchor_x=ax0, anchor_y=ay0, pose_per_frame=pose0)
        sub1 = _make_shot(0, 36, person_count=2, selected_track=1, anchor_x=ax1, anchor_y=ay1, pose_per_frame=pose1)
    else:
        wt1 = np.zeros(36, dtype=np.float32)
        wt1[2:11] = 1.0
        sub0 = _make_shot(0, 36, person_count=2, selected_track=0, anchor_x=ax0, anchor_y=ay0, w_track=np.ones(36, dtype=np.float32))
        sub1 = _make_shot(0, 36, person_count=2, selected_track=1, anchor_x=ax1, anchor_y=ay1, w_track=wt1)

    shot0 = _make_shot(0, 36, person_count=2, selected_track=-1, sub_tracks=[sub0, sub1])
    tr = _make_track([shot0], frames=36, h=300, w=640)

    by_shot, over_budget = select_advisor_frame_indices_by_shot(36, tr)
    assert over_budget == []
    crop_ids, mid_id = by_shot[0]
    sampled = set(crop_ids) | {mid_id}
    assert 6 in sampled, f"Expected median observed frame 6 in sampled={sorted(sampled)}"
    assert len(crop_ids) == 4
    assert 0 in crop_ids and 35 in crop_ids
    assert _inspected_track_ids_for_shot(shot0, sampled) == (0, 1)
    anchors = _inspected_anchors_for_shot(shot0, sampled)
    assert anchors == ((0, 120.0, 160.0), (1, 310.0, 195.0))

    # Paint a unique blue marker strictly on frames 2..10 to verify the advisor payload actually sees it.
    frames = np.full((36, 300, 640, 3), 0.2, dtype=np.float32)
    frames[2:11, 100:200, 260:360, 2] = 1.0

    srv = _MockServer().start()
    try:
        srv.reset([(200, _sysone())])
        adv = query_semantic_advisor(frames, base_url=srv.url, track=tr, enabled=True, backend="systemone", safety_strict=True)
        assert adv.allow is True
        s0 = adv.per_shot[0]
        assert s0.inspected_track_ids == (0, 1)
        assert s0.inspected_anchors == ((0, 120.0, 160.0), (1, 310.0, 195.0))
        d0 = s0.to_dict()
        assert d0["inspected_anchors"] == [[0, 120.0, 160.0], [1, 310.0, 195.0]]
        # At least one of the 4 crops sent to the server must come from frames 2..10 (blue marker present).
        imgs = srv.requests[0][1]["images"]
        assert any(int(_decode_data_uri_rgb(uri)[..., 2].max()) > 200 for uri in imgs[:4])
    finally:
        srv.close()


def test_p0_1_explicit_spec_missing_sub_track_omits_id_and_fails_closed_strict():
    # Backward-compatible default on ShotAdvice
    sa_def = ShotAdvice(shot_idx=0, start=0, end=10, available=True, status="OK")
    assert sa_def.inspected_anchors == ()
    assert sa_def.to_dict()["inspected_anchors"] == []

    sub0 = _make_shot(
        0,
        36,
        person_count=2,
        selected_track=0,
        track_id=10,
        anchor_x=110.0,
        anchor_y=155.0,
        observed_frame_indices=tuple(range(36)),
    )
    sub1 = _make_shot(
        0,
        36,
        person_count=2,
        selected_track=1,
        track_id=11,
        anchor_x=340.0,
        anchor_y=175.0,
        observed_frame_indices=tuple(range(2, 11)),
    )
    shot0 = _make_shot(0, 36, person_count=2, selected_track=-1, sub_tracks=[sub0, sub1])
    tr = _make_track([shot0], frames=36, h=300, w=640)
    frames = np.full((36, 300, 640, 3), 0.3, dtype=np.float32)
    explicit_spec = ([0, 12, 23, 35], 18)

    assert _inspected_track_ids_for_shot(shot0, [0, 12, 18, 23, 35]) == (10,)
    assert _inspected_anchors_for_shot(shot0, [0, 12, 18, 23, 35]) == ((10, 110.0, 155.0),)

    srv = _MockServer().start()
    try:
        # Strict mode MUST fail closed with zero HTTP calls and omit unobserved canonical ID 11!
        srv.reset([(200, _sysone())])
        adv_strict = query_semantic_advisor(
            frames,
            base_url=srv.url,
            track=tr,
            enabled=True,
            backend="systemone",
            safety_strict=True,
            sampled_frame_spec={0: explicit_spec},
        )
        assert adv_strict.allow is False
        assert adv_strict.strength_cap == 0.0
        assert adv_strict.veto_reason == "ADVISOR_STRICT_UNOBSERVED_SUBJECT"
        assert adv_strict.status == "ADVISOR_STRICT_COVERAGE_INCOMPLETE"
        assert len(srv.requests) == 0
        s0 = adv_strict.per_shot[0]
        assert s0.inspected_track_ids == (10,)
        assert s0.inspected_anchors == ((10, 110.0, 155.0),)
        assert s0.allow is False
        assert s0.strength_cap == 0.0
        assert s0.veto_reason == "ADVISOR_STRICT_UNOBSERVED_SUBJECT"
        assert s0.status == "ADVISOR_STRICT_COVERAGE_INCOMPLETE"
        assert apply_monotonic_advice_for_shot(0, "none", 1.0, adv_strict)[0] is False

        # Non-strict mode still omits unobserved ID 11 honestly without claiming it was inspected!
        srv.reset([(200, _sysone())])
        adv_ns = query_semantic_advisor(
            frames,
            base_url=srv.url,
            track=tr,
            enabled=True,
            backend="systemone",
            safety_strict=False,
            sampled_frame_spec=explicit_spec,
        )
        assert adv_ns.allow is True
        assert adv_ns.per_shot[0].inspected_track_ids == (10,)
        assert adv_ns.per_shot[0].inspected_anchors == ((10, 110.0, 155.0),)
        assert len(srv.requests) == 1
    finally:
        srv.close()


def test_p0_1_disjoint_many_sub_tracks_and_nonzero_shot_start():
    # Shot 1 spans [36, 72) with 4 disjoint short-lived sub-tracks -> every subject must be covered!
    subs = [
        _make_shot(36, 72, person_count=4, selected_track=i, observed_frame_indices=tuple(range(a, b)))
        for i, (a, b) in enumerate([(36, 40), (42, 46), (50, 54), (60, 64)])
    ]
    shot0 = _make_shot(0, 36, eligible=False, person_count=1, selected_track=-1)
    shot1 = _make_shot(36, 72, person_count=4, selected_track=-1, sub_tracks=subs)
    tr = _make_track([shot0, shot1], frames=72)

    by_shot, _ = select_advisor_frame_indices_by_shot(72, tr)
    crop_ids, mid_id = by_shot[1]
    sampled = set(crop_ids) | {mid_id}
    assert _inspected_track_ids_for_shot(shot1, sampled) == (0, 1, 2, 3)


def test_p2_6_nonstrict_budget_overflow_local_vs_global_veto():
    shot0 = _make_shot(0, 12)
    shot1 = _make_shot(12, 24)
    tr = _make_track([shot0, shot1], frames=24, h=128, w=128)
    frames = np.full((24, 128, 128, 3), 0.5, dtype=np.float32)

    srv = _MockServer().start()
    try:
        # 1) Armor veto on Shot 0 with Shot 1 over budget -> Shot 0 vetoed, Shot 1 ALLOWED, aggregate allow=True!
        srv.reset([(200, _sysone(armor=0.95, minor=0.01))])
        adv_armor = query_semantic_advisor(
            frames,
            base_url=srv.url,
            track=tr,
            enabled=True,
            backend="systemone",
            safety_strict=False,
            max_shots_budget=1,
        )
        assert adv_armor.allow is True
        assert adv_armor.strength_cap is None
        assert 0 in adv_armor.per_shot and 1 not in adv_armor.per_shot
        r0 = apply_monotonic_advice_for_shot(0, "none", 0.9, adv_armor)
        r1 = apply_monotonic_advice_for_shot(1, "none", 0.9, adv_armor)
        assert r0[0] is False and "RIGID_ARMOR" in r0[1] and r0[3] == 0.0
        assert r1 == (True, "", "none", 0.9, False)

        # 2) Non-living veto on Shot 0 with Shot 1 over budget -> Shot 0 vetoed, Shot 1 ALLOWED!
        srv.reset([(200, _sysone(non_living=0.95, minor=0.01))])
        adv_nl = query_semantic_advisor(
            frames,
            base_url=srv.url,
            track=tr,
            enabled=True,
            backend="systemone",
            safety_strict=False,
            max_shots_budget=1,
        )
        assert adv_nl.allow is True
        assert apply_monotonic_advice_for_shot(0, "none", 0.9, adv_nl)[0] is False
        assert apply_monotonic_advice_for_shot(1, "none", 0.9, adv_nl) == (True, "", "none", 0.9, False)

        # 3) Under-18 veto on Shot 0 (even combined with armor!) -> aggregate allow=False, BOTH shots vetoed!
        srv.reset([(200, _sysone(armor=0.95, minor=0.85))])
        adv_minor = query_semantic_advisor(
            frames,
            base_url=srv.url,
            track=tr,
            enabled=True,
            backend="systemone",
            safety_strict=False,
            max_shots_budget=1,
        )
        assert adv_minor.allow is False
        assert adv_minor.strength_cap == 0.0
        assert "ADVISOR_SAFETY_VETO" in adv_minor.veto_reason
        assert apply_monotonic_advice_for_shot(0, "none", 0.9, adv_minor)[0] is False
        assert apply_monotonic_advice_for_shot(1, "none", 0.9, adv_minor)[0] is False

        # 4) Mismatched Shot 1 (short video, non-strict) + armor veto on Shot 0 -> Shot 0 vetoed, Shot 1 ALLOWED!
        srv.reset([(200, _sysone(armor=0.95, minor=0.01))])
        adv_mm = query_semantic_advisor(
            frames[:12],
            base_url=srv.url,
            track=tr,
            enabled=True,
            backend="systemone",
            safety_strict=False,
        )
        assert adv_mm.allow is True
        assert apply_monotonic_advice_for_shot(0, "none", 0.9, adv_mm)[0] is False
        assert apply_monotonic_advice_for_shot(1, "none", 0.9, adv_mm) == (True, "", "none", 0.9, False)

        # 5) Single eligible shot (all_covered=True) with armor veto STILL returns aggregate allow=False!
        tr_single = _make_track([_make_shot(0, 12)], frames=12, h=128, w=128)
        srv.reset([(200, _sysone(armor=0.95, minor=0.01))])
        adv_one = query_semantic_advisor(
            frames[:12],
            base_url=srv.url,
            track=tr_single,
            enabled=True,
            backend="systemone",
            safety_strict=False,
        )
        assert adv_one.allow is False
        assert adv_one.strength_cap == 0.0
    finally:
        srv.close()


def test_p2_7_explicit_target_crops_preserve_moving_secondary_person():
    n, h, w = 24, 300, 960
    frames = np.zeros((n, h, w, 3), dtype=np.float32)
    cur_boxes: dict[int, list[tuple[int, float, float, float, float]]] = {}
    for t in range(n):
        # Stationary primary person on left (red marker around x=140).
        frames[t, 90:210, 110:170, 0] = 1.0
        # Secondary person moving x=440 -> 840 (green marker).
        sx = int(round(440.0 + (840.0 - 440.0) * (t / float(n - 1))))
        frames[t, 90:210, sx - 20 : sx + 20, 1] = 1.0
        cur_boxes[t] = [
            (0, 110.0, 90.0, 170.0, 210.0),
            (1, float(sx - 20), 90.0, float(sx + 20), 210.0),
        ]

    f0_meta = [
        {"track_id": 0, "bbox": [110.0, 90.0, 170.0, 210.0], "anchor_xy": [140.0, 150.0], "px_per_mm": 0.25},
        {"track_id": 1, "bbox": [420.0, 90.0, 460.0, 210.0], "anchor_xy": [440.0, 150.0], "px_per_mm": 0.25},
    ]

    # Case A: all_people_boxes_by_frame populated -> unions current-frame boxes, preserving green marker in all 4 crops!
    shot_cur = _make_shot(
        0,
        n,
        person_count=2,
        selected_track=0,
        anchor_x=140.0,
        anchor_y=150.0,
        px_per_mm=0.25,
        sub_tracks=[],
        detected_people_f0=f0_meta,
        all_people_boxes_by_frame=cur_boxes,
    )
    tr_cur = _make_track([shot_cur], frames=n, h=h, w=w)

    # Confirm frame 23 uses a real union crop (narrower than full width while still holding x=840).
    c23 = _crop_for_shot_frame(frames[23], 23, shot_cur)
    assert c23.shape[1] < w
    assert float(c23[..., 0].max()) > 0.9
    assert float(c23[..., 1].max()) > 0.9

    # Case B: static detected_people_f0 ONLY (no all_people_boxes_by_frame) -> falls back to full frame for fid != 0!
    shot_static = _make_shot(
        0,
        n,
        person_count=2,
        selected_track=0,
        anchor_x=140.0,
        anchor_y=150.0,
        px_per_mm=0.25,
        sub_tracks=[],
        detected_people_f0=f0_meta,
    )
    tr_static = _make_track([shot_static], frames=n, h=h, w=w)
    c23_fb = _crop_for_shot_frame(frames[23], 23, shot_static)
    assert c23_fb.shape == frames[23].shape
    assert float(c23_fb[..., 0].max()) > 0.9
    assert float(c23_fb[..., 1].max()) > 0.9

    # Case C: duplicate cid=0 in all_people_boxes_by_frame must NOT double-count as 2 people -> full-frame fallback!
    shot_dup = _make_shot(
        0,
        n,
        person_count=2,
        selected_track=0,
        anchor_x=140.0,
        anchor_y=150.0,
        px_per_mm=0.25,
        sub_tracks=[],
        all_people_boxes_by_frame={23: [(0, 110.0, 90.0, 170.0, 210.0)]},
    )
    assert _crop_for_shot_frame(frames[23], 23, shot_dup).shape == frames[23].shape

    # Case D: end-to-end JPEG payloads keep secondary marker in ALL 4 crops for BOTH Case A and Case B!
    srv = _MockServer().start()
    try:
        for tr_case in (tr_cur, tr_static):
            srv.reset([(200, _sysone())])
            adv = query_semantic_advisor(
                frames,
                base_url=srv.url,
                track=tr_case,
                enabled=True,
                backend="systemone",
                safety_strict=True,
            )
            assert adv.allow is True
            imgs = srv.requests[0][1]["images"]
            assert len(imgs) == 5
            for idx, uri in enumerate(imgs[:4]):
                dec = _decode_data_uri_rgb(uri)
                assert int(dec[..., 0].max()) > 200, f"Primary missing in crop {idx}"
                assert int(dec[..., 1].max()) > 200, f"Moving secondary missing in crop {idx}"
    finally:
        srv.close()
