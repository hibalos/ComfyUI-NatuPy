"""R1 audit regression tests for natupy_comfy.advisor and nodes.py (Lane 4)."""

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
    AdvisorResult,
    ShotAdvice,
    _crop_for_shot_frame,
    apply_monotonic_advice_for_shot,
    query_semantic_advisor,
    select_advisor_frame_indices_by_shot,
)
from natupy_comfy.temporal.pipeline import ShotTrack, TrackAnalysisResult
from nodes import NODE_CLASS_MAPPINGS, _mask_to_numpy


def _make_shot(
    start: int,
    end: int,
    *,
    eligible: bool = True,
    person_count: int = 1,
    selected_track: int = 0,
    anchor_x: float = 100.0,
    anchor_y: float = 150.0,
    px_per_mm: float = 0.25,
    sub_tracks: list[ShotTrack] | None = None,
    detected_people_f0: list[dict[str, Any]] | None = None,
    reason: str = "ELIGIBLE",
) -> ShotTrack:
    n = max(1, end - start)
    return ShotTrack(
        start=start,
        end=end,
        eligible=eligible,
        reason=reason,
        detection_method="mock",
        person_count=person_count,
        selected_track=selected_track,
        px_per_mm=px_per_mm,
        anchor_type="thorax_midline",
        anchor_x_px=np.full(n, anchor_x, dtype=np.float32),
        anchor_y_px=np.full(n, anchor_y, dtype=np.float32),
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
        w_track=np.ones(n, dtype=np.float32),
        w_yaw=np.ones(n, dtype=np.float32),
        w_pose=np.ones(n, dtype=np.float32),
        w_visible=np.ones(n, dtype=np.float32),
        detected_people_f0=list(detected_people_f0 or []),
        sub_tracks=list(sub_tracks or []),
    )


def _make_track(
    shots: list[ShotTrack],
    *,
    frames: int | None = None,
    h: int = 300,
    w: int = 400,
    has_eligible_subject: bool | None = None,
    reason: str = "",
) -> TrackAnalysisResult:
    tot = frames if frames is not None else max((s.end for s in shots), default=0)
    elig = has_eligible_subject if has_eligible_subject is not None else any(s.eligible for s in shots)
    return TrackAnalysisResult(
        frames=tot,
        height=h,
        width=w,
        fps=24.0,
        shots=shots,
        occlusion_mask=np.zeros((tot, h, w), dtype=np.float32),
        has_external_matte=False,
        has_eligible_subject=elig,
        reason=reason or ("ELIGIBLE" if elig else "SKIPPED_MULTI_PERSON_NO_TARGET"),
    )


class _MockServer:
    def __init__(self) -> None:
        self.responses: list[tuple[int, dict[str, Any] | str]] = []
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
                body = payload.encode("utf-8") if isinstance(payload, str) else json.dumps(payload).encode("utf-8")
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

    def reset(self, responses: list[tuple[int, dict[str, Any] | str]]) -> None:
        self.responses = list(responses)
        self.requests.clear()
        self._call_idx = 0

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()


def _sysone(
    armor: Any = 0.05,
    non_living: Any = 0.05,
    contact: Any = 0.05,
    minor: Any = 0.01,
    garment: str = "bra",
    include_minor: bool = True,
) -> dict[str, Any]:
    ans: dict[str, Any] = {
        "rigid_armor_or_heavy_coat": {"noul": armor},
        "non_living_subject": {"noul": non_living},
        "resting_contact_occlusion": {"noul": contact},
        "garment_support": {"choice": garment},
    }
    if include_minor:
        ans["possible_under_18"] = {"noul": minor}
    return {"answers": ans}


def _chat_json(
    armor: Any = "no",
    non_living: Any = "no",
    contact: Any = "no",
    minor: Any = "no",
    garment: str = "bra",
    include_minor: bool = True,
) -> dict[str, Any]:
    obj: dict[str, Any] = {
        "rigid_armor_or_heavy_coat": armor,
        "non_living_subject": non_living,
        "resting_contact_occlusion": contact,
        "garment_support": garment,
    }
    if include_minor:
        obj["possible_under_18"] = minor
    return {"choices": [{"message": {"content": json.dumps(obj)}}]}


def _decode_data_uri_rgb(uri: str) -> np.ndarray:
    b64 = uri.split(",", 1)[1]
    buf = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    assert bgr is not None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def test_r1_f1_strict_uninspected_track_fails_closed_and_disabled_noop():
    frames = np.full((12, 128, 128, 3), 0.5, dtype=np.float32)
    inelig_shot = _make_shot(0, 12, eligible=False, person_count=2, selected_track=-1, reason="SKIPPED_MULTI_PERSON_NO_TARGET")
    tr_inelig = _make_track([inelig_shot], has_eligible_subject=False)

    # query_semantic_advisor with safety_strict=True MUST fail closed!
    adv_strict = query_semantic_advisor(frames, track=tr_inelig, enabled=True, safety_strict=True)
    assert adv_strict.allow is False
    assert adv_strict.strength_cap == 0.0
    assert adv_strict.veto_reason == "ADVISOR_STRICT_UNINSPECTED_TRACK"
    assert adv_strict.status == "SKIPPED_UPSTREAM_INELIGIBLE_TRACK"
    assert adv_strict.safety_strict is True

    # Non-strict preserves neutral SKIPPED_UPSTREAM_INELIGIBLE_TRACK
    adv_nonstrict = query_semantic_advisor(frames, track=tr_inelig, enabled=True, safety_strict=False)
    assert adv_nonstrict.allow is True
    assert adv_nonstrict.strength_cap is None
    assert adv_nonstrict.status == "SKIPPED_UPSTREAM_INELIGIBLE_TRACK"

    # enabled=False stays a pure DISABLED no-op even when safety_strict=True
    adv_disabled = query_semantic_advisor(frames, track=tr_inelig, enabled=False, safety_strict=True)
    assert adv_disabled.allow is True
    assert adv_disabled.status == "DISABLED"
    assert adv_disabled.strength_cap is None
    assert apply_monotonic_advice_for_shot(0, "none", 1.0, adv_disabled) == (True, "", "none", 1.0, False)

    # Node wrapper NatuPySemanticAdvisor enforces the exact same contract
    node = NODE_CLASS_MAPPINGS["NatuPySemanticAdvisor"]()
    node_strict, node_json = node.advise(frames, "http://127.0.0.1:8080", "d1-2B", "auto", track=tr_inelig, enabled=True, safety_strict=True)
    assert node_strict.allow is False
    assert node_strict.strength_cap == 0.0
    assert node_strict.veto_reason == "ADVISOR_STRICT_UNINSPECTED_TRACK"
    parsed = json.loads(node_json)
    assert parsed["allow"] is False and parsed["strength_cap"] == 0.0

    # Crafted inconsistent track (has_eligible_subject=True, but zero eligible shots) also fails closed
    tr_lying = _make_track([inelig_shot], has_eligible_subject=True)
    node_lying, _ = node.advise(frames, "http://127.0.0.1:8080", "d1-2B", "auto", track=tr_lying, enabled=True, safety_strict=True)
    assert node_lying.allow is False
    assert node_lying.veto_reason == "ADVISOR_STRICT_UNINSPECTED_TRACK"

    node_dis, _ = node.advise(frames, "http://127.0.0.1:8080", "d1-2B", "auto", track=tr_inelig, enabled=False, safety_strict=True)
    assert node_dis.allow is True and node_dis.status == "DISABLED"


def test_r1_f1_shot_advice_coverage_metadata_defaults_and_population():
    # Backward-compatible defaults on ShotAdvice
    sa_def = ShotAdvice(shot_idx=0, start=0, end=10, available=True, status="OK")
    assert sa_def.start_frame == 0
    assert sa_def.end_frame == 0
    assert sa_def.person_count == 0
    assert sa_def.inspected_track_ids == ()

    # Multi-person track with sub_tracks populates exact coverage fields
    sub0 = _make_shot(0, 12, selected_track=0, person_count=2, anchor_x=90.0)
    sub1 = _make_shot(0, 12, selected_track=1, person_count=2, anchor_x=310.0)
    shot0 = _make_shot(0, 12, selected_track=-1, person_count=2, sub_tracks=[sub0, sub1])
    shot1 = _make_shot(12, 24, selected_track=0, person_count=1, anchor_x=200.0)
    tr = _make_track([shot0, shot1])
    frames = np.full((24, 300, 400, 3), 0.5, dtype=np.float32)

    srv = _MockServer().start()
    try:
        srv.reset([(200, _sysone()), (200, _sysone())])
        adv = query_semantic_advisor(frames, base_url=srv.url, track=tr, enabled=True, backend="systemone", safety_strict=True)
        assert adv.allow is True
        s0 = adv.per_shot[0]
        assert s0.start_frame == 0 and s0.end_frame == 12
        assert s0.person_count == 2
        assert s0.inspected_track_ids == (0, 1)
        s1 = adv.per_shot[1]
        assert s1.start_frame == 12 and s1.end_frame == 24
        assert s1.person_count == 1
        assert s1.inspected_track_ids == (0,)
        d0 = s0.to_dict()
        assert d0["start_frame"] == 0 and d0["end_frame"] == 12
        assert d0["person_count"] == 2 and d0["inspected_track_ids"] == [0, 1]
    finally:
        srv.close()


@pytest.mark.parametrize(
    "backend,bad_payload",
    [
        ("systemone", _sysone(armor=0.97, include_minor=False)),
        ("systemone", _sysone(armor=0.97, minor="not-a-number")),
        ("systemone", _sysone(armor=0.97, minor=1.5)),
        ("systemone", _sysone(armor=0.97, minor=-0.1)),
        ("systemone", _sysone(armor=0.97, minor=True)),
        ("systemone", '{"answers":{"rigid_armor_or_heavy_coat":{"noul":0.97},"non_living_subject":{"noul":0.05},"resting_contact_occlusion":{"noul":0.05},"possible_under_18":{"noul":NaN},"garment_support":{"choice":"sports"}}}'),
        ("auto", _sysone(armor=0.97, include_minor=False)),
        ("chat_json", _chat_json(armor="yes", include_minor=False)),
        ("chat_json", _chat_json(armor="yes", minor="maybe")),
        ("chat_json", _chat_json(armor="yes", minor=1.2)),
        ("chat_json", _chat_json(armor="yes", minor=-0.05)),
        ("chat_json", {"choices": [{"message": {"content": '{"rigid_armor_or_heavy_coat":"yes","non_living_subject":"no","resting_contact_occlusion":"no","possible_under_18":NaN,"garment_support":"sports"}'}}]}),
    ],
)
def test_r1_f2_malformed_minor_field_not_masked_by_local_armor_veto(backend: str, bad_payload: Any):
    shot0 = _make_shot(0, 12)
    shot1 = _make_shot(12, 24)
    tr = _make_track([shot0, shot1])
    frames = np.full((24, 128, 128, 3), 0.5, dtype=np.float32)

    srv = _MockServer().start()
    try:
        clean = _chat_json() if backend == "chat_json" else _sysone()
        srv.reset([(200, bad_payload), (200, clean)])
        adv = query_semantic_advisor(
            frames,
            base_url=srv.url,
            track=tr,
            enabled=True,
            backend=backend,
            safety_strict=True,
            on_unavailable="use_rules",
        )
        assert adv.allow is False
        assert adv.strength_cap == 0.0
        assert adv.safety_strict is True
        assert "malformed_safety_field:possible_under_18" in adv.status
        assert apply_monotonic_advice_for_shot(1, "none", 1.0, adv)[0] is False
    finally:
        srv.close()


def test_r1_f3_frame_range_mismatch_never_clamps_and_legacy_tuple_fails_closed():
    shot0 = _make_shot(0, 12)
    shot1 = _make_shot(12, 24)
    tr = _make_track([shot0, shot1], frames=24)

    # 1. Selector MUST NOT clamp Shot 1 [12, 24) to frame 11!
    by_shot, over_budget = select_advisor_frame_indices_by_shot(12, tr)
    assert 0 in by_shot and 1 not in by_shot
    assert all(0 <= fid < 12 for fid in (*by_shot[0][0], by_shot[0][1]))
    assert over_budget == []

    short_frames = np.full((12, 128, 128, 3), 0.5, dtype=np.float32)
    full_frames = np.full((24, 128, 128, 3), 0.5, dtype=np.float32)

    srv = _MockServer().start()
    try:
        # 2. ndarray shorter than shot 1 under safety_strict=True -> ADVISOR_FRAME_RANGE_MISMATCH
        srv.reset([(200, _sysone()), (200, _sysone())])
        adv_mm_strict = query_semantic_advisor(short_frames, base_url=srv.url, track=tr, enabled=True, backend="systemone", safety_strict=True)
        assert adv_mm_strict.allow is False
        assert adv_mm_strict.strength_cap == 0.0
        assert adv_mm_strict.status == "ADVISOR_FRAME_RANGE_MISMATCH"
        assert len(srv.requests) == 0

        # 3. Node wrapper on short frames under safety_strict=True -> ADVISOR_FRAME_RANGE_MISMATCH
        node = NODE_CLASS_MAPPINGS["NatuPySemanticAdvisor"]()
        n_mm, _ = node.advise(short_frames, srv.url, "d1-2B", "systemone", track=tr, enabled=True, safety_strict=True)
        assert n_mm.allow is False
        assert n_mm.strength_cap == 0.0
        assert n_mm.status == "ADVISOR_FRAME_RANGE_MISMATCH"
        assert len(srv.requests) == 0

        # 4. Fabricated clamped dict spec for shot 1 (frame 11 claimed as [12, 24)) -> ADVISOR_FRAME_RANGE_MISMATCH
        sampled_short = {i: short_frames[i] for i in (0, 4, 7, 11, 6)}
        srv.reset([(200, _sysone()), (200, _sysone())])
        adv_clamp = query_semantic_advisor(
            sampled_short,
            base_url=srv.url,
            track=tr,
            enabled=True,
            backend="systemone",
            safety_strict=True,
            sampled_frame_spec={0: ([0, 4, 7, 11], 6), 1: ([11, 11, 11, 11], 11)},
        )
        assert adv_clamp.allow is False
        assert adv_clamp.strength_cap == 0.0
        assert adv_clamp.status == "ADVISOR_FRAME_RANGE_MISMATCH"
        assert len(srv.requests) == 0

        # 5. Non-strict short frames: Shot 0 inspected, Shot 1 NOT marked in per_shot
        srv.reset([(200, _sysone(garment="sports"))])
        adv_mm_ns = query_semantic_advisor(short_frames, base_url=srv.url, track=tr, enabled=True, backend="systemone", safety_strict=False)
        assert adv_mm_ns.allow is True
        assert 0 in adv_mm_ns.per_shot and 1 not in adv_mm_ns.per_shot
        assert apply_monotonic_advice_for_shot(1, "none", 1.0, adv_mm_ns) == (True, "", "none", 1.0, False)

        # 6. Legacy tuple sampled_frame_spec on 2-shot track -> uninspected Shot 1 fails ALL shots closed under safety_strict=True
        sampled_full = {i: full_frames[i] for i in (0, 4, 7, 11, 6)}
        srv.reset([(200, _sysone())])
        adv_tup = query_semantic_advisor(
            sampled_full,
            base_url=srv.url,
            track=tr,
            enabled=True,
            backend="systemone",
            safety_strict=True,
            sampled_frame_spec=([0, 4, 7, 11], 6),
        )
        assert adv_tup.allow is False
        assert adv_tup.strength_cap == 0.0
        assert "over_budget_shots=[1]" in adv_tup.veto_reason
        assert len(srv.requests) == 0

        # 7. Node wrapper with multi-shot track inspects ALL shots (never drops Shot 1!)
        srv.reset([(200, _sysone(garment="sports")), (200, _sysone(garment="bikini"))])
        n_ms, _ = node.advise(full_frames, srv.url, "d1-2B", "systemone", track=tr, enabled=True, safety_strict=True)
        assert n_ms.allow is True
        assert set(n_ms.per_shot.keys()) == {0, 1}
        assert len(srv.requests) == 2
        assert apply_monotonic_advice_for_shot(0, "none", 1.0, n_ms)[2] == "sports"
        assert apply_monotonic_advice_for_shot(1, "none", 1.0, n_ms)[2] == "bikini"

        # 8. Node wrapper with track=None inspects full video cleanly
        srv.reset([(200, _sysone(garment="bra"))])
        n_notrack, _ = node.advise(full_frames, srv.url, "d1-2B", "systemone", track=None, enabled=True, safety_strict=True)
        assert n_notrack.allow is True
        assert set(n_notrack.per_shot.keys()) == {0}
    finally:
        srv.close()


def test_r1_f4_multiperson_target_track_crop_unions_all_people_or_falls_back_full():
    h, w = 300, 400
    frame = np.zeros((h, w, 3), dtype=np.float32)
    # Paint person 0 region red (left) and person 1 region green (right)
    frame[80:220, 40:110, 0] = 1.0
    frame[80:220, 300:370, 1] = 1.0

    # Case 1: explicit target_track=0 (sub_tracks empty), detected_people_f0 lists BOTH people
    shot_meta = _make_shot(
        0,
        12,
        person_count=2,
        selected_track=0,
        anchor_x=75.0,
        anchor_y=150.0,
        px_per_mm=0.20,
        sub_tracks=[],
        detected_people_f0=[
            {"track_id": 0, "bbox": [40.0, 80.0, 110.0, 220.0], "anchor_xy": [75.0, 150.0], "px_per_mm": 0.20},
            {"track_id": 1, "bbox": [300.0, 80.0, 370.0, 220.0], "anchor_xy": [335.0, 150.0], "px_per_mm": 0.20},
        ],
    )
    crop1 = _crop_for_shot_frame(frame, 0, shot_meta)
    assert float(crop1[..., 0].max()) > 0.9, "Person 0 missing from crop!"
    assert float(crop1[..., 1].max()) > 0.9, "Person 1 cropped out when target_track=0!"

    # Verify end-to-end JPEG payload sent to server includes green person 1 in all 4 crops
    tr = _make_track([shot_meta], frames=12, h=h, w=w)
    batch = np.repeat(frame[None, ...], 12, axis=0)
    srv = _MockServer().start()
    try:
        srv.reset([(200, _sysone())])
        adv = query_semantic_advisor(batch, base_url=srv.url, track=tr, enabled=True, backend="systemone", safety_strict=True)
        assert adv.allow is True
        imgs = srv.requests[0][1]["images"]
        assert len(imgs) == 5
        for uri in imgs[:4]:
            dec = _decode_data_uri_rgb(uri)
            assert int(dec[..., 0].max()) > 200
            assert int(dec[..., 1].max()) > 200
    finally:
        srv.close()

    # Case 2: sub_tracks has eligible track 0 + ineligible non-zero track 1 -> still unions both!
    sub0 = _make_shot(0, 12, eligible=True, person_count=2, selected_track=0, anchor_x=75.0, anchor_y=150.0, px_per_mm=0.20)
    sub1 = _make_shot(0, 12, eligible=False, person_count=2, selected_track=1, anchor_x=335.0, anchor_y=150.0, px_per_mm=0.20)
    shot_subs = _make_shot(0, 12, person_count=2, selected_track=0, anchor_x=75.0, anchor_y=150.0, px_per_mm=0.20, sub_tracks=[sub0, sub1])
    crop2 = _crop_for_shot_frame(frame, 0, shot_subs)
    assert float(crop2[..., 0].max()) > 0.9 and float(crop2[..., 1].max()) > 0.9

    # Case 3: person_count=2 but only 1 person located -> falls back to full frame
    shot_incomplete = _make_shot(
        0,
        12,
        person_count=2,
        selected_track=0,
        anchor_x=75.0,
        anchor_y=150.0,
        px_per_mm=0.20,
        sub_tracks=[],
        detected_people_f0=[{"track_id": 0, "bbox": [40.0, 80.0, 110.0, 220.0], "anchor_xy": [75.0, 150.0]}],
    )
    crop3 = _crop_for_shot_frame(frame, 0, shot_incomplete)
    assert crop3.shape == frame.shape
    assert float(crop3[..., 1].max()) > 0.9


def test_r1_f5_nonstrict_budget_overflow_does_not_leak_shot0_to_shot1():
    shot0 = _make_shot(0, 12)
    shot1 = _make_shot(12, 24)
    tr = _make_track([shot0, shot1], frames=24)
    frames = np.full((24, 128, 128, 3), 0.5, dtype=np.float32)

    srv = _MockServer().start()
    try:
        srv.reset([(200, _sysone(contact=0.90, garment="sports"))])
        adv = query_semantic_advisor(
            frames,
            base_url=srv.url,
            track=tr,
            enabled=True,
            backend="systemone",
            safety_strict=False,
            max_shots_budget=1,
        )
        assert adv.allow is True
        assert 0 in adv.per_shot and 1 not in adv.per_shot
        assert adv.max_condition_mobility is None
        assert adv.cautious_occlusion is False
        assert apply_monotonic_advice_for_shot(0, "none", 1.0, adv) == (True, "", "sports", 1.0, True)
        assert apply_monotonic_advice_for_shot(1, "none", 1.0, adv) == (True, "", "none", 1.0, False)
    finally:
        srv.close()

    # Even if an AdvisorResult manually carries top-level caps alongside per_shot={0: ...}, Shot 1 must not inherit them.
    manual = AdvisorResult(
        available=True,
        status="OK_SYSTEMONE",
        allow=True,
        max_condition_mobility="sports",
        strength_cap=0.4,
        cautious_occlusion=True,
        safety_strict=False,
        per_shot={
            0: ShotAdvice(
                shot_idx=0,
                start=0,
                end=12,
                start_frame=0,
                end_frame=12,
                available=True,
                status="OK_SYSTEMONE",
                allow=True,
                max_condition_mobility="sports",
                strength_cap=0.4,
                cautious_occlusion=True,
            )
        },
    )
    assert apply_monotonic_advice_for_shot(0, "none", 1.0, manual) == (True, "", "sports", 0.4, True)
    assert apply_monotonic_advice_for_shot(1, "none", 1.0, manual) == (True, "", "none", 1.0, False)

    # Global safety veto STILL overrides uninspected Shot 1!
    manual_veto = AdvisorResult(
        available=True,
        status="VETOED",
        allow=False,
        veto_reason="ADVISOR_SAFETY_VETO (shot 0)",
        strength_cap=0.0,
        cautious_occlusion=True,
        safety_strict=False,
        per_shot=manual.per_shot,
    )
    assert apply_monotonic_advice_for_shot(1, "none", 1.0, manual_veto) == (
        False,
        "ADVISOR_SAFETY_VETO (shot 0)",
        "none",
        0.0,
        True,
    )


def test_r1_f6_mask_to_numpy_preserves_uint8_soft_masks_and_binary_and_float():
    soft_u8 = np.array([[0, 64, 128, 255]], dtype=np.uint8)
    out_soft = _mask_to_numpy(soft_u8)
    assert out_soft is not None and out_soft.dtype == np.float32
    assert np.allclose(out_soft, np.array([[0.0, 64.0 / 255.0, 128.0 / 255.0, 1.0]], dtype=np.float32), atol=1e-6)

    bin_u8 = np.array([[0, 1, 0, 1]], dtype=np.uint8)
    out_bin = _mask_to_numpy(bin_u8)
    assert out_bin is not None and out_bin.dtype == np.float32
    assert np.array_equal(out_bin, np.array([[0.0, 1.0, 0.0, 1.0]], dtype=np.float32))

    empty_u8 = np.zeros((0, 4, 4), dtype=np.uint8)
    out_empty = _mask_to_numpy(empty_u8)
    assert out_empty is not None and out_empty.shape == (0, 4, 4) and out_empty.dtype == np.float32

    fl = np.array([[0.0, 0.25, 0.75, 1.0]], dtype=np.float32)
    out_fl = _mask_to_numpy(fl)
    assert out_fl is not None and np.array_equal(out_fl, fl)

    fl_hi = np.array([[-0.5, 0.5, 1.8]], dtype=np.float32)
    out_fl_hi = _mask_to_numpy(fl_hi)
    assert out_fl_hi is not None and np.array_equal(out_fl_hi, np.array([[0.0, 0.5, 1.0]], dtype=np.float32))

    assert _mask_to_numpy(None) is None

    try:
        import torch  # type: ignore

        t_soft = torch.tensor([[0, 64, 255]], dtype=torch.uint8)
        ot_soft = _mask_to_numpy(t_soft)
        assert ot_soft is not None and np.allclose(ot_soft, [[0.0, 64.0 / 255.0, 1.0]], atol=1e-6)

        t_bin = torch.tensor([[0, 1]], dtype=torch.uint8)
        ot_bin = _mask_to_numpy(t_bin)
        assert ot_bin is not None and np.array_equal(ot_bin, np.array([[0.0, 1.0]], dtype=np.float32))

        t_fl = torch.tensor([[0.0, 0.3, 1.0]], dtype=torch.float32)
        ot_fl = _mask_to_numpy(t_fl)
        assert ot_fl is not None and np.allclose(ot_fl, [[0.0, 0.3, 1.0]], atol=1e-6)
    except ImportError:
        pass
