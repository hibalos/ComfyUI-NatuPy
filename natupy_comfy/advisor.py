"""Optional stdlib-only multi-shot VLM/LLM semantic advisor (d1-2B /v1/systemone & /v1/chat/completions) with monotonic veto."""

from __future__ import annotations

import base64
import json
import math
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from ._http import (
    post_json_strict,
    resolve_endpoint_policy,
    safe_json_loads,
    validate_and_normalize_base_url,
)
from .prompt_gate import check_minor_guard

if TYPE_CHECKING:
    from .temporal.pipeline import ShotTrack, TrackAnalysisResult

# Mobility ranking: advisor can ONLY reduce mobility (never increase, never infer "none").
CONDITION_MOBILITY_RANK: dict[str, int] = {
    "sports": 0,
    "bra": 1,
    "bikini": 2,
    "none": 3,
}
_ADVISOR_ALLOWED_GARMENTS: tuple[str, ...] = ("sports", "bra", "bikini", "uncertain")
_ADVISOR_API_KEY_ENV: str = "NATUPY_ADVISOR_API_KEY"
_ADVISOR_ALLOW_REMOTE_ENV: str = "NATUPY_ALLOW_REMOTE_ADVISOR"
_ADVISOR_ALLOWED_ORIGINS_ENV: str = "NATUPY_ADVISOR_ALLOWED_ORIGINS"
DEFAULT_MAX_SHOTS_BUDGET: int = 16


@dataclass
class ShotAdvice:
    """Per-shot semantic veto/caution decision."""

    shot_idx: int
    start: int
    end: int
    available: bool
    status: str
    allow: bool = True
    veto_reason: str = ""
    max_condition_mobility: str | None = None
    strength_cap: float | None = None
    cautious_occlusion: bool = False
    backend_used: str = "none"
    scores: dict[str, Any] = field(default_factory=dict)
    start_frame: int = 0
    end_frame: int = 0
    person_count: int = 0
    inspected_track_ids: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "shot_idx": int(self.shot_idx),
            "start": int(self.start),
            "end": int(self.end),
            "start_frame": int(self.start_frame),
            "end_frame": int(self.end_frame),
            "person_count": int(self.person_count),
            "inspected_track_ids": [int(t) for t in self.inspected_track_ids],
            "available": bool(self.available),
            "status": self.status,
            "allow": bool(self.allow),
            "veto_reason": self.veto_reason,
            "max_condition_mobility": self.max_condition_mobility,
            "strength_cap": round(float(self.strength_cap), 3) if self.strength_cap is not None else None,
            "cautious_occlusion": bool(self.cautious_occlusion),
            "backend_used": self.backend_used,
            "scores": self.scores,
        }


@dataclass
class AdvisorResult:
    """Multi-shot monotonic veto advice payload (`NATUPY_ADVICE`)."""

    available: bool
    status: str
    allow: bool = True
    veto_reason: str = ""
    max_condition_mobility: str | None = None
    strength_cap: float | None = None
    cautious_occlusion: bool = False
    backend_used: str = "none"
    scores: dict[str, Any] = field(default_factory=dict)
    per_shot: dict[int, ShotAdvice] = field(default_factory=dict)
    safety_strict: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": bool(self.available),
            "status": self.status,
            "allow": bool(self.allow),
            "veto_reason": self.veto_reason,
            "max_condition_mobility": self.max_condition_mobility,
            "strength_cap": round(float(self.strength_cap), 3) if self.strength_cap is not None else None,
            "cautious_occlusion": bool(self.cautious_occlusion),
            "backend_used": self.backend_used,
            "scores": self.scores,
            "safety_strict": bool(self.safety_strict),
            "per_shot": {str(k): v.to_dict() for k, v in sorted(self.per_shot.items())},
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)


def neutral_advice(status: str = "DISABLED", *, safety_strict: bool = False) -> AdvisorResult:
    """Strict no-op AdvisorResult whose downstream effect is identical to omitting the advisor."""
    return AdvisorResult(
        available=False,
        status=status,
        allow=True,
        veto_reason="",
        max_condition_mobility=None,
        strength_cap=None,
        cautious_occlusion=False,
        backend_used="none",
        scores={},
        per_shot={},
        safety_strict=bool(safety_strict),
    )


def _strict_uninspected_track_advice(status: str = "SKIPPED_UPSTREAM_INELIGIBLE_TRACK") -> AdvisorResult:
    """Fail-closed AdvisorResult when safety_strict=True encounters zero eligible/inspected shots."""
    return AdvisorResult(
        available=False,
        status=status,
        allow=False,
        veto_reason="ADVISOR_STRICT_UNINSPECTED_TRACK",
        max_condition_mobility=None,
        strength_cap=0.0,
        cautious_occlusion=True,
        backend_used="none",
        scores={},
        per_shot={},
        safety_strict=True,
    )


def _inspected_track_ids_for_shot(shot: ShotTrack | None) -> tuple[int, ...]:
    """Return sorted track IDs actually tracked for a shot (for downstream coverage verification)."""
    if shot is None:
        return ()
    sub_tracks = getattr(shot, "sub_tracks", None) or ()
    if sub_tracks:
        tids = sorted(
            {
                int(sub.selected_track)
                for sub in sub_tracks
                if bool(getattr(sub, "eligible", False)) and int(getattr(sub, "selected_track", -1)) >= 0
            }
        )
        if tids:
            return tuple(tids)
    sel = int(getattr(shot, "selected_track", -1))
    return (sel,) if sel >= 0 else ()


def apply_monotonic_advice(
    requested_condition: str,
    requested_strength: float,
    advice: AdvisorResult | None,
) -> tuple[bool, str, str, float, bool]:
    """Combine deterministic rules with top-level advisor via monotonic min: final = min(rules, advice)."""
    if advice is None:
        return (True, "", requested_condition, float(requested_strength), False)

    if not advice.allow:
        return (False, advice.veto_reason or "ADVISOR_VETO", requested_condition, 0.0, True)

    eff_cond = requested_condition
    cap_cond = advice.max_condition_mobility
    if cap_cond in ("sports", "bra", "bikini") and requested_condition in CONDITION_MOBILITY_RANK:
        if CONDITION_MOBILITY_RANK[cap_cond] < CONDITION_MOBILITY_RANK[requested_condition]:
            eff_cond = cap_cond

    eff_strength = float(requested_strength)
    if advice.strength_cap is not None:
        cap_s = max(0.0, min(1.0, float(advice.strength_cap)))
        eff_strength = min(eff_strength, cap_s)

    return (True, "", eff_cond, eff_strength, bool(advice.cautious_occlusion))


def apply_monotonic_advice_for_shot(
    shot_idx: int,
    requested_condition: str,
    requested_strength: float,
    advice: AdvisorResult | None,
) -> tuple[bool, str, str, float, bool]:
    """Apply advice strictly for `shot_idx` while ALWAYS honoring global safety hard-vetoes."""
    if advice is None:
        return (True, "", requested_condition, float(requested_strength), False)

    # Global safety escalation (e.g. under-18 veto or safety_strict failure) ALWAYS overrides every shot!
    if not advice.allow:
        return (False, advice.veto_reason or "ADVISOR_VETO", requested_condition, 0.0, True)

    shot_adv = advice.per_shot.get(int(shot_idx))
    if shot_adv is None:
        if advice.per_shot:
            if advice.safety_strict:
                return (False, "ADVISOR_UNINSPECTED_SHOT_FAIL_CLOSED", requested_condition, 0.0, True)
            # Non-strict uninspected shot: never inherit another shot's garment/strength/occlusion settings.
            return (True, "", requested_condition, float(requested_strength), False)
        return apply_monotonic_advice(requested_condition, requested_strength, advice)

    if not shot_adv.allow:
        return (False, shot_adv.veto_reason or "ADVISOR_VETO", requested_condition, 0.0, True)

    eff_cond = requested_condition
    cap_cond = shot_adv.max_condition_mobility
    if cap_cond in ("sports", "bra", "bikini") and requested_condition in CONDITION_MOBILITY_RANK:
        if CONDITION_MOBILITY_RANK[cap_cond] < CONDITION_MOBILITY_RANK[requested_condition]:
            eff_cond = cap_cond

    eff_strength = float(requested_strength)
    if shot_adv.strength_cap is not None:
        cap_s = max(0.0, min(1.0, float(shot_adv.strength_cap)))
        eff_strength = min(eff_strength, cap_s)
    if advice.strength_cap is not None:
        cap_g = max(0.0, min(1.0, float(advice.strength_cap)))
        eff_strength = min(eff_strength, cap_g)

    return (True, "", eff_cond, eff_strength, bool(shot_adv.cautious_occlusion or advice.cautious_occlusion))


def is_loopback_url(base_url: str) -> bool:
    """Return True iff base_url is a valid http(s) URL without userinfo targeting loopback."""
    norm, _, loopback, _ = validate_and_normalize_base_url(base_url, strip_v1=True)
    return bool(norm is not None and loopback)


def _encode_jpeg_b64(rgb_f32: np.ndarray, max_side: int = 384) -> str:
    u8 = np.clip(np.round(rgb_f32 * 255.0), 0, 255).astype(np.uint8)
    h, w = u8.shape[:2]
    if max(h, w) > max_side:
        s = max_side / float(max(h, w))
        u8 = cv2.resize(u8, (max(16, int(round(w * s))), max(16, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode frame for semantic advisor.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _shot_frame_range_valid(total_frames: int, st: int, en: int) -> bool:
    b = int(total_frames)
    st_i = int(st)
    en_i = int(en)
    return b > 0 and st_i >= 0 and en_i > st_i and b >= en_i


def _sample_shot_ids(total_frames: int, st: int, en: int) -> tuple[list[int], int]:
    b = int(total_frames)
    st_i = int(st)
    en_i = int(en)
    if not _shot_frame_range_valid(b, st_i, en_i):
        raise ValueError(
            f"ADVISOR_FRAME_RANGE_MISMATCH: shot [{st_i}, {en_i}) is not covered by total_frames={b}"
        )
    span = en_i - st_i
    crop_ids = (
        [st_i + int(round(i * (span - 1) / 3.0)) for i in range(4)]
        if span > 1
        else [st_i] * 4
    )
    mid_id = st_i + span // 2
    return (crop_ids, mid_id)


def select_advisor_frame_indices_by_shot(
    total_frames: int,
    track: TrackAnalysisResult | None,
    *,
    max_shots_budget: int = DEFAULT_MAX_SHOTS_BUDGET,
) -> tuple[dict[int, tuple[list[int], int]], list[int]]:
    """Select 4 crop + 1 full-frame indices for EVERY eligible shot (bounded by max_shots_budget).

    Never clamps out-of-range shot bounds to another shot's frames; shots outside [0, total_frames)
    are omitted from the returned spec so callers can fail closed or skip marking them inspected.

    Returns (by_shot_spec, over_budget_shot_indices).
    """
    b = int(total_frames)
    if b <= 0:
        return ({}, [])
    budget = max(1, int(max_shots_budget))
    if track is None:
        return ({0: _sample_shot_ids(b, 0, b)}, [])

    eligible_indices = [idx for idx, s in enumerate(track.shots) if s.eligible]
    if not eligible_indices:
        return ({}, [])

    inspected = eligible_indices[:budget]
    over_budget = eligible_indices[budget:]
    by_shot: dict[int, tuple[list[int], int]] = {}
    for s_idx in inspected:
        shot = track.shots[s_idx]
        if not _shot_frame_range_valid(b, shot.start, shot.end):
            continue
        by_shot[s_idx] = _sample_shot_ids(b, shot.start, shot.end)
    return (by_shot, over_budget)


def select_advisor_frame_indices(total_frames: int, track: TrackAnalysisResult | None) -> tuple[list[int], int]:
    """Backward-compatible single-shot frame selector (first eligible shot)."""
    by_shot, _ = select_advisor_frame_indices_by_shot(total_frames, track, max_shots_budget=1)
    if by_shot:
        return next(iter(by_shot.values()))
    return _sample_shot_ids(max(1, int(total_frames)), 0, max(1, int(total_frames)))


def _finite_float(val: Any) -> float | None:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        return None
    try:
        f = float(val)
    except (OverflowError, ValueError, TypeError):
        return None
    return f if math.isfinite(f) else None


def _crop_for_shot_frame(frame: np.ndarray, fid: int, shot: ShotTrack | None) -> np.ndarray:
    h, w = frame.shape[:2]
    people_count = max(1, int(getattr(shot, "person_count", 1) or 1)) if shot is not None else 1
    if shot is not None and shot.start <= fid < shot.end:
        lt = fid - shot.start
        sub_tracks = list(getattr(shot, "sub_tracks", None) or ())
        candidates = sub_tracks if sub_tracks else [shot]
        x0s: list[float] = []
        x1s: list[float] = []
        y0s: list[float] = []
        y1s: list[float] = []
        covered_people: set[tuple[str, int]] = set()
        covered_tids: set[int] = set()

        for c_idx, sub in enumerate(candidates):
            ax_arr = getattr(sub, "anchor_x_px", ())
            ay_arr = getattr(sub, "anchor_y_px", ())
            if not (0 <= lt < len(ax_arr) and 0 <= lt < len(ay_arr)):
                continue
            ax = _finite_float(float(ax_arr[lt]))
            ay = _finite_float(float(ay_arr[lt]))
            if ax is None or ay is None:
                continue
            # Skip all-zero placeholder anchors from ineligible dummy sub-tracks.
            if not bool(getattr(sub, "eligible", True)) and ax == 0.0 and ay == 0.0:
                continue
            ppm = _finite_float(float(getattr(sub, "px_per_mm", 0.5)))
            rad = max(64.0, 260.0 * (ppm if ppm is not None and ppm > 0.0 else 0.5))
            x0s.append(ax - rad)
            x1s.append(ax + rad)
            y0s.append(ay - rad * 1.15)
            y1s.append(ay + rad * 0.85)
            tid = int(getattr(sub, "selected_track", -1))
            if tid >= 0:
                covered_tids.add(tid)
                covered_people.add(("tid", tid))
            else:
                covered_people.add(("sub", c_idx))

        # When multiple people are present (or sub_tracks do not cover every person), union frame-0 people metadata too.
        people_meta = getattr(shot, "detected_people_f0", None)
        if not people_meta:
            people_meta = getattr(shot, "detected_people", None)
        if people_meta and (len(covered_people) < people_count or (people_count > 1 and not sub_tracks)):
            shot_ppm = _finite_float(float(getattr(shot, "px_per_mm", 0.5))) or 0.5
            for p_idx, p in enumerate(people_meta):
                if not isinstance(p, dict):
                    continue
                added = False
                bb = p.get("bbox")
                if isinstance(bb, (list, tuple)) and len(bb) == 4:
                    bx0, by0, bx1, by1 = (_finite_float(v) for v in bb)
                    if (
                        bx0 is not None
                        and by0 is not None
                        and bx1 is not None
                        and by1 is not None
                        and bx1 > bx0
                        and by1 > by0
                    ):
                        x0s.append(bx0)
                        x1s.append(bx1)
                        y0s.append(by0)
                        y1s.append(by1)
                        added = True
                anc = p.get("anchor_xy")
                if isinstance(anc, (list, tuple)) and len(anc) == 2:
                    pax, pay = _finite_float(anc[0]), _finite_float(anc[1])
                    if pax is not None and pay is not None:
                        p_ppm = _finite_float(p.get("px_per_mm"))
                        eff_ppm = p_ppm if (p_ppm is not None and p_ppm > 0.0) else shot_ppm
                        rad_p = max(64.0, 260.0 * eff_ppm)
                        x0s.append(pax - rad_p)
                        x1s.append(pax + rad_p)
                        y0s.append(pay - rad_p * 1.15)
                        y1s.append(pay + rad_p * 0.85)
                        added = True
                if added:
                    raw_tid = p.get("track_id")
                    if isinstance(raw_tid, (int, np.integer)) and not isinstance(raw_tid, (bool, np.bool_)) and int(raw_tid) >= 0:
                        covered_tids.add(int(raw_tid))
                        covered_people.add(("tid", int(raw_tid)))
                    else:
                        covered_people.add(("meta", p_idx))

        # Never risk cropping out an unlocated additional person in multi-person shots.
        if people_count > 1 and len(covered_people) < people_count:
            return frame

        if x0s:
            x0 = max(0, int(round(min(x0s))))
            x1 = min(w, int(round(max(x1s))))
            y0 = max(0, int(round(min(y0s))))
            y1 = min(h, int(round(max(y1s))))
            if x1 - x0 >= 32 and y1 - y0 >= 32:
                return frame[y0:y1, x0:x1]
    if shot is not None and people_count > 1:
        return frame
    x0, x1 = int(0.15 * w), int(0.85 * w)
    y0, y1 = int(0.05 * h), int(0.85 * h)
    return frame[y0:y1, x0:x1] if (x1 - x0 >= 32 and y1 - y0 >= 32) else frame


def _build_advisor_image_payloads_for_shot(
    sampled_frames_by_id: dict[int, np.ndarray],
    crop_ids: list[int],
    mid_id: int,
    shot: ShotTrack | None,
) -> list[str]:
    jpegs: list[str] = []
    for fid in crop_ids:
        frame = np.clip(sampled_frames_by_id[fid][..., :3], 0.0, 1.0)
        jpegs.append(_encode_jpeg_b64(_crop_for_shot_frame(frame, fid, shot), max_side=384))
    full_frame = np.clip(sampled_frames_by_id[mid_id][..., :3], 0.0, 1.0)
    jpegs.append(_encode_jpeg_b64(full_frame, max_side=384))
    return jpegs


def _safe_unit_float(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except (OverflowError, ValueError, TypeError):
        return None
    if math.isfinite(f) and 0.0 <= f <= 1.0:
        return f
    return None


def _parse_noul_prob(val: Any) -> float | None:
    if isinstance(val, dict) and "noul" in val:
        return _safe_unit_float(val["noul"])
    return None


def _parse_yes_no_prob(val: Any) -> float | None:
    f = _safe_unit_float(val)
    if f is not None:
        return f
    if isinstance(val, str):
        low = val.strip().lower()
        if low == "yes":
            return 1.0
        if low == "no":
            return 0.0
    return None


def _parse_garment_choice(val: Any, *, expect_choice_dict: bool = False) -> str:
    raw: Any = None
    if expect_choice_dict:
        if isinstance(val, dict) and isinstance(val.get("choice"), str):
            raw = val["choice"]
    else:
        if isinstance(val, str):
            raw = val
        elif isinstance(val, dict) and isinstance(val.get("choice"), str):
            raw = val["choice"]
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in _ADVISOR_ALLOWED_GARMENTS:
            return low
    return "uncertain"


def _evaluate_independent_safety_and_advice(
    *,
    p_armor: float | None,
    p_non_living: float | None,
    p_contact: float | None,
    p_minor_risk: float | None,
    garment_choice: str,
    backend_used: str,
    safety_strict: bool = False,
) -> AdvisorResult | None:
    """Evaluate required age-safety field FIRST, then all remaining veto/advice fields."""
    # Required age-safety field MUST be present, numeric/finite, and in [0, 1] before any local veto can return.
    if p_minor_risk is None:
        return None
    minor_thr = 0.10 if safety_strict else 0.20
    veto_reasons: list[str] = []
    if p_minor_risk >= minor_thr:
        veto_reasons.append("ADVISOR_SAFETY_VETO")
    if p_armor is not None and p_armor >= 0.70:
        veto_reasons.append("ADVISOR_VETO_RIGID_ARMOR_OR_HEAVY_COAT")
    if p_non_living is not None and p_non_living >= 0.70:
        veto_reasons.append("ADVISOR_VETO_NON_LIVING_SUBJECT")

    safe_garment = garment_choice if garment_choice in _ADVISOR_ALLOWED_GARMENTS else "uncertain"
    cautious_occ = bool(
        (p_contact is not None and p_contact >= 0.70)
        or (safety_strict and safe_garment == "uncertain")
    )
    max_mob: str | None = safe_garment if safe_garment in ("sports", "bra", "bikini") else None

    scores_public = {
        "rigid_armor_or_heavy_coat": round(p_armor, 3) if p_armor is not None else None,
        "non_living_subject": round(p_non_living, 3) if p_non_living is not None else None,
        "resting_contact_occlusion": round(p_contact, 3) if p_contact is not None else None,
        "garment_support": safe_garment,
        "safety_veto_triggered": bool(p_minor_risk >= minor_thr),
    }

    if veto_reasons:
        return AdvisorResult(
            available=True,
            status="VETOED",
            allow=False,
            veto_reason="; ".join(veto_reasons),
            max_condition_mobility=max_mob,
            strength_cap=0.0,
            cautious_occlusion=True,
            backend_used=backend_used,
            scores=scores_public,
            safety_strict=bool(safety_strict),
        )

    if None in (p_armor, p_non_living, p_contact):
        return None

    return AdvisorResult(
        available=True,
        status=f"OK_{backend_used.upper()}",
        allow=True,
        veto_reason="",
        max_condition_mobility=max_mob,
        strength_cap=None,
        cautious_occlusion=cautious_occ,
        backend_used=backend_used,
        scores=scores_public,
        safety_strict=bool(safety_strict),
    )


def _call_systemone(
    norm_base_url: str,
    model: str,
    jpegs_b64: list[str],
    prompt: str,
    *,
    deadline: float,
    bearer_token: str,
    safety_strict: bool = False,
) -> tuple[AdvisorResult | None, int, str]:
    """Query authentic llama.cpp (server-decision.cpp) + LiquidAI/d1-2B /v1/systemone contract."""
    url = norm_base_url + "/v1/systemone"
    state_text = (prompt or "").strip()[:500] or None
    payload: dict[str, Any] = {
        "state": state_text,
        "images": [f"data:image/jpeg;base64,{b64}" for b64 in jpegs_b64],
        "questions": {
            "rigid_armor_or_heavy_coat": {
                "type": "noul",
                "instructions": "Is the subject wearing rigid plate armor, thick padded winter coat, or stiff heavy outerwear covering the chest?",
            },
            "non_living_subject": {
                "type": "noul",
                "instructions": "Is the main subject non-living (statue, mannequin, robot, vehicle, animal, or landscape without a human)?",
            },
            "resting_contact_occlusion": {
                "type": "noul",
                "instructions": "Is an arm, hand, strap, bag, or object resting tightly against or pressing across the chest?",
            },
            "possible_under_18": {
                "type": "noul",
                "instructions": "Could the depicted person possibly be a child or under 18 years old?",
            },
            "garment_support": {
                "type": "choice",
                "instructions": "Classify the visible chest garment support category. Choose 'uncertain' whenever unclear.",
                "criteria": {
                    "sports": "Tight compression sports bra or athletic compression top.",
                    "bra": "Everyday supportive bra or structured bodice underneath fitted clothing.",
                    "bikini": "Light bikini top or swimwear with light strap support.",
                    "uncertain": "Support level cannot be determined reliably from the frames.",
                },
            },
        },
    }
    code, body, err = post_json_strict(url, payload, deadline=deadline, bearer_token=bearer_token)
    if body is None:
        return (None, code, err)

    answers = body.get("answers")
    if not isinstance(answers, dict):
        return (None, code, "invalid_systemone_schema")

    p_minor = _parse_noul_prob(answers.get("possible_under_18"))
    if p_minor is None:
        return (None, code, "malformed_safety_field:possible_under_18")
    p_armor = _parse_noul_prob(answers.get("rigid_armor_or_heavy_coat"))
    p_non_living = _parse_noul_prob(answers.get("non_living_subject"))
    p_contact = _parse_noul_prob(answers.get("resting_contact_occlusion"))
    garment = _parse_garment_choice(answers.get("garment_support"), expect_choice_dict=True)

    res = _evaluate_independent_safety_and_advice(
        p_armor=p_armor,
        p_non_living=p_non_living,
        p_contact=p_contact,
        p_minor_risk=p_minor,
        garment_choice=garment,
        backend_used="systemone",
        safety_strict=safety_strict,
    )
    if res is None:
        return (None, code, "invalid_systemone_schema")
    return (res, code, "")


def _call_chat_json(
    norm_base_url: str,
    model: str,
    jpegs_b64: list[str],
    prompt: str,
    *,
    deadline: float,
    bearer_token: str,
    safety_strict: bool = False,
) -> tuple[AdvisorResult | None, int, str]:
    """Query OpenAI-compatible /v1/chat/completions with strict enum JSON."""
    url = norm_base_url + "/v1/chat/completions"

    schema_instr = (
        "Inspect the 4 upper-body crops and 1 full frame. Return ONLY a strict JSON object with these exact keys and enum values:\n"
        '{"rigid_armor_or_heavy_coat": "yes"|"no", '
        '"non_living_subject": "yes"|"no", '
        '"resting_contact_occlusion": "yes"|"no", '
        '"possible_under_18": "yes"|"no", '
        '"garment_support": "sports"|"bra"|"bikini"|"uncertain"}\n'
        "Use 'uncertain' for garment_support unless clearly visible. Output JSON only, no explanation."
    )
    user_content: list[dict[str, Any]] = [{"type": "text", "text": schema_instr}]
    if prompt and prompt.strip():
        user_content.append({"type": "text", "text": f"Scene prompt: {prompt.strip()[:400]}"})
    for b64 in jpegs_b64:
        user_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 160,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "You output strict JSON only with no extra text or reasoning."},
            {"role": "user", "content": user_content},
        ],
    }
    code, body, err = post_json_strict(url, payload, deadline=deadline, bearer_token=bearer_token)
    if body is None:
        return (None, code, err)

    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return (None, code, "invalid_chat_response")
    msg = choices[0].get("message")
    content = msg.get("content") if isinstance(msg, dict) else None
    if not isinstance(content, str) or not content.strip():
        return (None, code, "invalid_chat_response")

    content_s = content.strip()
    if content_s.startswith("```"):
        lines = [ln for ln in content_s.splitlines() if not ln.strip().startswith("```")]
        content_s = "\n".join(lines).strip()

    parsed = safe_json_loads(content_s)
    if not isinstance(parsed, dict):
        return (None, code, "invalid_chat_json")

    p_minor = _parse_yes_no_prob(parsed.get("possible_under_18"))
    if p_minor is None:
        return (None, code, "malformed_safety_field:possible_under_18")
    p_armor = _parse_yes_no_prob(parsed.get("rigid_armor_or_heavy_coat"))
    p_non_living = _parse_yes_no_prob(parsed.get("non_living_subject"))
    p_contact = _parse_yes_no_prob(parsed.get("resting_contact_occlusion"))
    garment = _parse_garment_choice(parsed.get("garment_support"), expect_choice_dict=False)

    res = _evaluate_independent_safety_and_advice(
        p_armor=p_armor,
        p_non_living=p_non_living,
        p_contact=p_contact,
        p_minor_risk=p_minor,
        garment_choice=garment,
        backend_used="chat_json",
        safety_strict=safety_strict,
    )
    if res is None:
        return (None, code, "invalid_chat_enum")
    return (res, code, "")


def _query_one_shot(
    norm_url: str,
    model: str,
    backend: str,
    jpegs_b64: list[str],
    prompt: str,
    *,
    deadline: float,
    bearer_token: str,
    safety_strict: bool,
) -> tuple[AdvisorResult | None, str]:
    if backend == "systemone":
        res, _, err = _call_systemone(
            norm_url, model, jpegs_b64, prompt, deadline=deadline, bearer_token=bearer_token, safety_strict=safety_strict
        )
        return (res, err or "systemone_failed")

    if backend == "chat_json":
        res, _, err = _call_chat_json(
            norm_url, model, jpegs_b64, prompt, deadline=deadline, bearer_token=bearer_token, safety_strict=safety_strict
        )
        return (res, err or "chat_json_failed")

    if backend != "auto":
        return (None, f"unknown_backend:{backend}")

    res, code, err = _call_systemone(
        norm_url, model, jpegs_b64, prompt, deadline=deadline, bearer_token=bearer_token, safety_strict=safety_strict
    )
    if res is not None:
        return (res, "")
    if code in (400, 404, 405, 501) or err == "invalid_systemone_schema":
        res2, _, err2 = _call_chat_json(
            norm_url, model, jpegs_b64, prompt, deadline=deadline, bearer_token=bearer_token, safety_strict=safety_strict
        )
        if res2 is not None:
            return (res2, "")
        return (None, err2 or err or "auto_failed")
    return (None, err or "auto_unreachable")


def query_semantic_advisor(
    images_rgb_f32: np.ndarray | dict[int, np.ndarray],
    *,
    base_url: str = "http://127.0.0.1:8080",
    model: str = "d1-2B",
    backend: str = "auto",
    track: TrackAnalysisResult | None = None,
    prompt: str = "",
    enabled: bool = False,
    timeout_s: float = 8.0,
    on_unavailable: str = "use_rules",
    safety_strict: bool = False,
    max_shots_budget: int = DEFAULT_MAX_SHOTS_BUDGET,
    sampled_frame_spec: tuple[list[int], int] | dict[int, tuple[list[int], int]] | None = None,
) -> AdvisorResult:
    """Query optional external VLM/LLM advisor across EVERY eligible shot with global safety escalation.

    - `enabled=False` (default): strict zero-network no-op.
    - `safety_strict=True`: forces `on_unavailable="skip"`, fails closed on ANY unavailable/malformed/over-budget shot,
      tightens `possible_under_18` veto threshold `0.20 -> 0.10`, and enables `cautious_occlusion` on `garment_support=="uncertain"`.
    """
    if not enabled:
        return neutral_advice("DISABLED", safety_strict=safety_strict)

    eff_on_unavailable = "skip" if safety_strict else on_unavailable

    minor_hit = check_minor_guard(prompt or "")
    if minor_hit is not None:
        return AdvisorResult(
            available=False,
            status="SKIPPED_UPSTREAM_MINOR_GUARD",
            allow=False,
            veto_reason=f"BLOCKED_MINOR_OR_AMBIGUOUS_AGE ({minor_hit})",
            strength_cap=0.0,
            cautious_occlusion=True,
            safety_strict=bool(safety_strict),
        )
    if track is not None and (not track.has_eligible_subject or not any(s.eligible for s in track.shots)):
        if safety_strict:
            return _strict_uninspected_track_advice("SKIPPED_UPSTREAM_INELIGIBLE_TRACK")
        return neutral_advice("SKIPPED_UPSTREAM_INELIGIBLE_TRACK", safety_strict=False)

    def _unavailable(tag: str) -> AdvisorResult:
        if eff_on_unavailable == "skip":
            return AdvisorResult(
                available=False,
                status=f"UNAVAILABLE_SKIP:{tag}",
                allow=False,
                veto_reason=f"ADVISOR_UNAVAILABLE_FAIL_CLOSED ({tag})",
                strength_cap=0.0,
                cautious_occlusion=True,
                safety_strict=bool(safety_strict),
            )
        return neutral_advice(f"UNAVAILABLE_USE_RULES:{tag}", safety_strict=safety_strict)

    norm_url, bearer, url_err = resolve_endpoint_policy(
        base_url,
        strip_v1=True,
        allow_remote_env=_ADVISOR_ALLOW_REMOTE_ENV,
        allowed_origins_env=_ADVISOR_ALLOWED_ORIGINS_ENV,
        api_key_env=_ADVISOR_API_KEY_ENV,
    )
    if norm_url is None:
        if url_err == "BLOCKED_REMOTE_URL":
            if eff_on_unavailable == "skip":
                return AdvisorResult(
                    available=False,
                    status="BLOCKED_REMOTE_URL",
                    allow=False,
                    veto_reason="BLOCKED_REMOTE_URL: non-loopback URLs require server-side NATUPY_ALLOW_REMOTE_ADVISOR=1.",
                    strength_cap=0.0,
                    cautious_occlusion=True,
                    safety_strict=bool(safety_strict),
                )
            return neutral_advice("BLOCKED_REMOTE_URL", safety_strict=safety_strict)
        return _unavailable(url_err)

    def _validate_spec_ranges(
        spec_in: dict[int, tuple[list[int], int]],
        total_frames_opt: int | None,
    ) -> tuple[dict[int, tuple[list[int], int]], list[int]]:
        valid: dict[int, tuple[list[int], int]] = {}
        bad: list[int] = []
        for s_idx, pair in spec_in.items():
            if not isinstance(pair, tuple) or len(pair) != 2:
                bad.append(int(s_idx))
                continue
            c_ids, m_id = pair
            if not isinstance(c_ids, (list, tuple)) or not c_ids:
                bad.append(int(s_idx))
                continue
            if isinstance(m_id, bool) or not isinstance(m_id, int):
                bad.append(int(s_idx))
                continue
            if any(isinstance(f, bool) or not isinstance(f, int) for f in c_ids):
                bad.append(int(s_idx))
                continue
            all_fids = (*c_ids, m_id)
            if track is not None:
                if not (0 <= s_idx < len(track.shots)):
                    bad.append(int(s_idx))
                    continue
                sh = track.shots[s_idx]
                st_i, en_i = int(sh.start), int(sh.end)
                if st_i < 0 or en_i <= st_i:
                    bad.append(int(s_idx))
                    continue
                if total_frames_opt is not None and total_frames_opt < en_i:
                    bad.append(int(s_idx))
                    continue
                if any(not (st_i <= f < en_i) for f in all_fids):
                    bad.append(int(s_idx))
                    continue
            else:
                if any(f < 0 or (total_frames_opt is not None and f >= total_frames_opt) for f in all_fids):
                    bad.append(int(s_idx))
                    continue
            valid[int(s_idx)] = (list(c_ids), int(m_id))
        return (valid, bad)

    # Determine per-shot sampled frame specs
    over_budget_shots: list[int] = []
    mismatched_shots: list[int] = []
    if isinstance(images_rgb_f32, dict):
        total_est = (max(images_rgb_f32.keys()) + 1) if images_rgb_f32 else 0
        sampled_map = images_rgb_f32
        if isinstance(sampled_frame_spec, dict):
            by_shot_spec, bad_spec = _validate_spec_ranges(sampled_frame_spec, total_frames_opt=None)
            mismatched_shots.extend(bad_spec)
            if track is not None:
                all_elig = [i for i, s in enumerate(track.shots) if s.eligible]
                for i in all_elig:
                    if i not in sampled_frame_spec:
                        sh = track.shots[i]
                        if not _shot_frame_range_valid(total_est, sh.start, sh.end):
                            mismatched_shots.append(i)
                        else:
                            over_budget_shots.append(i)
        elif isinstance(sampled_frame_spec, tuple):
            # Single-shot backward-compat spec passed from legacy callers: mark remaining eligible shots uninspected!
            if track is not None:
                all_elig = [i for i, s in enumerate(track.shots) if s.eligible]
                if all_elig:
                    first_idx = all_elig[0]
                    by_shot_spec, bad_spec = _validate_spec_ranges(
                        {first_idx: sampled_frame_spec}, total_frames_opt=None
                    )
                    mismatched_shots.extend(bad_spec)
                    over_budget_shots = all_elig[1:]
                else:
                    by_shot_spec = {}
            else:
                by_shot_spec, bad_spec = _validate_spec_ranges({0: sampled_frame_spec}, total_frames_opt=None)
                mismatched_shots.extend(bad_spec)
        else:
            if track is not None:
                all_elig = [i for i, s in enumerate(track.shots) if s.eligible]
                budget = max(1, int(max_shots_budget))
                for i in all_elig[:budget]:
                    sh = track.shots[i]
                    if not _shot_frame_range_valid(total_est, sh.start, sh.end):
                        mismatched_shots.append(i)
            by_shot_spec, over_budget_shots = select_advisor_frame_indices_by_shot(
                total_est, track, max_shots_budget=max_shots_budget
            )
    else:
        arr = np.asarray(images_rgb_f32, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[None, ...]
        n_frames = int(arr.shape[0])
        if isinstance(sampled_frame_spec, dict):
            by_shot_spec, bad_spec = _validate_spec_ranges(sampled_frame_spec, total_frames_opt=n_frames)
            mismatched_shots.extend(bad_spec)
            if track is not None:
                all_elig = [i for i, s in enumerate(track.shots) if s.eligible]
                for i in all_elig:
                    if i not in sampled_frame_spec:
                        sh = track.shots[i]
                        if not _shot_frame_range_valid(n_frames, sh.start, sh.end):
                            mismatched_shots.append(i)
                        else:
                            over_budget_shots.append(i)
        elif isinstance(sampled_frame_spec, tuple):
            if track is not None:
                all_elig = [i for i, s in enumerate(track.shots) if s.eligible]
                if all_elig:
                    first_idx = all_elig[0]
                    by_shot_spec, bad_spec = _validate_spec_ranges(
                        {first_idx: sampled_frame_spec}, total_frames_opt=n_frames
                    )
                    mismatched_shots.extend(bad_spec)
                    over_budget_shots = all_elig[1:]
                else:
                    by_shot_spec = {}
            else:
                by_shot_spec, bad_spec = _validate_spec_ranges({0: sampled_frame_spec}, total_frames_opt=n_frames)
                mismatched_shots.extend(bad_spec)
        else:
            if track is not None:
                all_elig = [i for i, s in enumerate(track.shots) if s.eligible]
                budget = max(1, int(max_shots_budget))
                for i in all_elig[:budget]:
                    sh = track.shots[i]
                    if not _shot_frame_range_valid(n_frames, sh.start, sh.end):
                        mismatched_shots.append(i)
            by_shot_spec, over_budget_shots = select_advisor_frame_indices_by_shot(
                n_frames, track, max_shots_budget=max_shots_budget
            )
        needed: set[int] = set()
        for c_ids, m_id in by_shot_spec.values():
            needed.update(c_ids)
            needed.add(m_id)
        sampled_map = {idx: arr[idx] for idx in needed if 0 <= idx < n_frames}

    mismatched_shots = sorted(set(mismatched_shots))
    if mismatched_shots and safety_strict:
        return AdvisorResult(
            available=False,
            status="ADVISOR_FRAME_RANGE_MISMATCH",
            allow=False,
            veto_reason=f"ADVISOR_FRAME_RANGE_MISMATCH (shots={mismatched_shots})",
            strength_cap=0.0,
            cautious_occlusion=True,
            safety_strict=True,
        )

    if not by_shot_spec:
        if mismatched_shots:
            if eff_on_unavailable == "skip":
                return AdvisorResult(
                    available=False,
                    status="ADVISOR_FRAME_RANGE_MISMATCH",
                    allow=False,
                    veto_reason=f"ADVISOR_FRAME_RANGE_MISMATCH (shots={mismatched_shots})",
                    strength_cap=0.0,
                    cautious_occlusion=True,
                    safety_strict=bool(safety_strict),
                )
            return neutral_advice("ADVISOR_FRAME_RANGE_MISMATCH", safety_strict=False)
        if safety_strict:
            return _strict_uninspected_track_advice("SKIPPED_UPSTREAM_INELIGIBLE_TRACK")
        return _unavailable("no_eligible_shots_sampled")

    if over_budget_shots and safety_strict:
        return AdvisorResult(
            available=False,
            status="UNAVAILABLE_SKIP:max_shots_budget_exceeded",
            allow=False,
            veto_reason=(
                f"ADVISOR_UNAVAILABLE_FAIL_CLOSED (over_budget_shots={over_budget_shots})"
            ),
            strength_cap=0.0,
            cautious_occlusion=True,
            safety_strict=True,
        )

    n_shots = len(by_shot_spec)
    total_budget_s = max(0.2, float(timeout_s))
    per_shot_budget_s = max(0.2, total_budget_s / float(n_shots)) if n_shots > 1 else total_budget_s
    global_deadline = time.monotonic() + total_budget_s

    per_shot_advice: dict[int, ShotAdvice] = {}
    global_safety_veto: str = ""
    any_available = False
    backend_used = "none"
    first_scores: dict[str, Any] = {}
    any_cautious = False
    strict_failure_tag: str = ""

    for s_idx in sorted(by_shot_spec.keys()):
        crop_ids, mid_id = by_shot_spec[s_idx]
        shot = track.shots[s_idx] if (track is not None and 0 <= s_idx < len(track.shots)) else None
        st = int(shot.start) if shot is not None else 0
        en = int(shot.end) if shot is not None else (max(mid_id, max(crop_ids)) + 1)
        shot_person_count = int(getattr(shot, "person_count", 0) or 0) if shot is not None else 0
        shot_tids = _inspected_track_ids_for_shot(shot)

        missing_fids = [fid for fid in (*crop_ids, mid_id) if fid not in sampled_map]
        if missing_fids:
            err_s = f"missing_sampled_frames:{missing_fids}"
            if safety_strict:
                strict_failure_tag = err_s
            per_shot_advice[s_idx] = ShotAdvice(
                shot_idx=s_idx,
                start=st,
                end=en,
                start_frame=st,
                end_frame=en,
                person_count=shot_person_count,
                inspected_track_ids=(),
                available=False,
                status=f"UNAVAILABLE:{err_s}",
                allow=(eff_on_unavailable != "skip"),
                veto_reason=(f"ADVISOR_UNAVAILABLE_FAIL_CLOSED ({err_s})" if eff_on_unavailable == "skip" else ""),
                strength_cap=(0.0 if eff_on_unavailable == "skip" else None),
                cautious_occlusion=(eff_on_unavailable == "skip"),
            )
            continue

        jpegs_b64 = _build_advisor_image_payloads_for_shot(sampled_map, crop_ids, mid_id, shot)
        shot_deadline = min(global_deadline, time.monotonic() + per_shot_budget_s)
        res_s, err_s = _query_one_shot(
            norm_url,
            model,
            backend,
            jpegs_b64,
            prompt,
            deadline=shot_deadline,
            bearer_token=bearer,
            safety_strict=safety_strict,
        )

        if res_s is None:
            if safety_strict:
                strict_failure_tag = err_s or "shot_unavailable"
            per_shot_advice[s_idx] = ShotAdvice(
                shot_idx=s_idx,
                start=st,
                end=en,
                start_frame=st,
                end_frame=en,
                person_count=shot_person_count,
                inspected_track_ids=(),
                available=False,
                status=f"UNAVAILABLE:{err_s}",
                allow=(eff_on_unavailable != "skip"),
                veto_reason=(f"ADVISOR_UNAVAILABLE_FAIL_CLOSED ({err_s})" if eff_on_unavailable == "skip" else ""),
                strength_cap=(0.0 if eff_on_unavailable == "skip" else None),
                cautious_occlusion=(eff_on_unavailable == "skip"),
            )
            continue

        any_available = True
        if backend_used == "none" and res_s.backend_used != "none":
            backend_used = res_s.backend_used
        if not first_scores:
            first_scores = dict(res_s.scores)
        if res_s.cautious_occlusion:
            any_cautious = True

        sa = ShotAdvice(
            shot_idx=s_idx,
            start=st,
            end=en,
            start_frame=st,
            end_frame=en,
            person_count=shot_person_count,
            inspected_track_ids=shot_tids,
            available=True,
            status=res_s.status,
            allow=res_s.allow,
            veto_reason=res_s.veto_reason,
            max_condition_mobility=res_s.max_condition_mobility,
            strength_cap=res_s.strength_cap,
            cautious_occlusion=res_s.cautious_occlusion,
            backend_used=res_s.backend_used,
            scores=res_s.scores,
        )
        per_shot_advice[s_idx] = sa

        # Global safety escalation: ANY shot triggering possible_under_18 vetoes the ENTIRE video immediately!
        if bool(res_s.scores.get("safety_veto_triggered")):
            global_safety_veto = f"ADVISOR_SAFETY_VETO (shot {s_idx})"
            break

    if global_safety_veto:
        return AdvisorResult(
            available=True,
            status="VETOED",
            allow=False,
            veto_reason=global_safety_veto,
            max_condition_mobility=None,
            strength_cap=0.0,
            cautious_occlusion=True,
            backend_used=backend_used,
            scores=first_scores,
            per_shot=per_shot_advice,
            safety_strict=bool(safety_strict),
        )

    if strict_failure_tag:
        return AdvisorResult(
            available=any_available,
            status=f"UNAVAILABLE_SKIP:{strict_failure_tag}",
            allow=False,
            veto_reason=f"ADVISOR_UNAVAILABLE_FAIL_CLOSED ({strict_failure_tag})",
            strength_cap=0.0,
            cautious_occlusion=True,
            backend_used=backend_used,
            scores=first_scores,
            per_shot=per_shot_advice,
            safety_strict=True,
        )

    if not any_available:
        first_err = next((sa.status.split(":", 1)[-1] for sa in per_shot_advice.values()), "unreachable")
        res_u = _unavailable(first_err)
        res_u.per_shot = per_shot_advice
        return res_u

    # Aggregate top-level metadata conservatively while preserving exact per-shot isolation in `per_shot`!
    all_shot_vetoed = all(not sa.allow for sa in per_shot_advice.values())
    if all_shot_vetoed:
        reasons_u = [sa.veto_reason for sa in per_shot_advice.values() if sa.veto_reason]
        return AdvisorResult(
            available=True,
            status="VETOED",
            allow=False,
            veto_reason="; ".join(dict.fromkeys(reasons_u)) or "ADVISOR_VETO",
            max_condition_mobility=None,
            strength_cap=0.0,
            cautious_occlusion=True,
            backend_used=backend_used,
            scores=first_scores,
            per_shot=per_shot_advice,
            safety_strict=bool(safety_strict),
        )

    # Propagate top-level garment cap only when 1 shot was inspected AND no eligible shots were left uninspected.
    all_covered = (not over_budget_shots) and (not mismatched_shots)
    top_cap_cond = (
        next(iter(per_shot_advice.values())).max_condition_mobility
        if (len(per_shot_advice) == 1 and all_covered)
        else None
    )
    top_cautious = (
        next(iter(per_shot_advice.values())).cautious_occlusion
        if (len(per_shot_advice) == 1 and all_covered)
        else False
    )
    return AdvisorResult(
        available=True,
        status=f"OK_{backend_used.upper()}",
        allow=True,
        veto_reason="",
        max_condition_mobility=top_cap_cond,
        strength_cap=None,
        cautious_occlusion=top_cautious,
        backend_used=backend_used,
        scores=first_scores,
        per_shot=per_shot_advice,
        safety_strict=bool(safety_strict),
    )
