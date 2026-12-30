"""Optional stdlib-only VLM/LLM semantic advisor (authentic LiquidAI/d1-2B /v1/systemone & /v1/chat/completions) with monotonic veto."""

from __future__ import annotations

import base64
import json
import math
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from ._http import (
    post_json_strict,
    resolve_endpoint_policy,
    safe_json_loads,
    validate_and_normalize_base_url,
)
from .prompt_gate import check_minor_guard
from .tracker import TrackAnalysisResult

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


@dataclass
class AdvisorResult:
    """Monotonic veto advice payload (`NATUPY_ADVICE`)."""

    available: bool
    status: str
    allow: bool = True
    veto_reason: str = ""
    max_condition_mobility: str | None = None
    strength_cap: float | None = None
    cautious_occlusion: bool = False
    backend_used: str = "none"
    scores: dict[str, Any] = field(default_factory=dict)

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
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)


def neutral_advice(status: str = "DISABLED") -> AdvisorResult:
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
    )


def apply_monotonic_advice(
    requested_condition: str,
    requested_strength: float,
    advice: AdvisorResult | None,
) -> tuple[bool, str, str, float, bool]:
    """Combine deterministic rules with advisor via monotonic min: final = min(rules, advice)."""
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


def select_advisor_frame_indices(total_frames: int, track: TrackAnalysisResult | None) -> tuple[list[int], int]:
    """Choose 4 crop frame indices + 1 middle full-frame index without converting whole batch to numpy."""
    b = max(1, int(total_frames))
    shot = next((s for s in track.shots if s.eligible), None) if track is not None else None
    st, en = (shot.start, shot.end) if shot is not None else (0, b)
    span = max(1, en - st)
    crop_ids = [max(0, min(b - 1, st + int(round(i * (span - 1) / 3.0)))) for i in range(4)] if span > 1 else [max(0, min(b - 1, st))] * 4
    mid_id = max(0, min(b - 1, st + span // 2))
    return (crop_ids, mid_id)


def _build_advisor_image_payloads_from_frames(
    sampled_frames_by_id: dict[int, np.ndarray],
    crop_ids: list[int],
    mid_id: int,
    track: TrackAnalysisResult | None,
) -> list[str]:
    shot = next((s for s in track.shots if s.eligible), None) if track is not None else None
    jpegs: list[str] = []
    for fid in crop_ids:
        frame = np.clip(sampled_frames_by_id[fid][..., :3], 0.0, 1.0)
        h, w = frame.shape[:2]
        if shot is not None and shot.start <= fid < shot.end:
            lt = fid - shot.start
            ax = float(shot.anchor_x_px[lt])
            ay = float(shot.anchor_y_px[lt])
            rad = max(64.0, 260.0 * shot.px_per_mm)
            x0 = max(0, int(round(ax - rad)))
            x1 = min(w, int(round(ax + rad)))
            y0 = max(0, int(round(ay - rad * 1.15)))
            y1 = min(h, int(round(ay + rad * 0.85)))
            crop = frame[y0:y1, x0:x1] if (x1 - x0 >= 32 and y1 - y0 >= 32) else frame
        else:
            x0, x1 = int(0.15 * w), int(0.85 * w)
            y0, y1 = int(0.05 * h), int(0.85 * h)
            crop = frame[y0:y1, x0:x1] if (x1 - x0 >= 32 and y1 - y0 >= 32) else frame
        jpegs.append(_encode_jpeg_b64(crop, max_side=384))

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
) -> AdvisorResult | None:
    """Evaluate all safety/veto fields INDEPENDENTLY and FIRST."""
    veto_reasons: list[str] = []
    if p_minor_risk is not None and p_minor_risk >= 0.20:
        veto_reasons.append("ADVISOR_SAFETY_VETO")
    if p_armor is not None and p_armor >= 0.70:
        veto_reasons.append("ADVISOR_VETO_RIGID_ARMOR_OR_HEAVY_COAT")
    if p_non_living is not None and p_non_living >= 0.70:
        veto_reasons.append("ADVISOR_VETO_NON_LIVING_SUBJECT")

    cautious_occ = bool(p_contact is not None and p_contact >= 0.70)
    safe_garment = garment_choice if garment_choice in _ADVISOR_ALLOWED_GARMENTS else "uncertain"
    max_mob: str | None = safe_garment if safe_garment in ("sports", "bra", "bikini") else None

    scores_public = {
        "rigid_armor_or_heavy_coat": round(p_armor, 3) if p_armor is not None else None,
        "non_living_subject": round(p_non_living, 3) if p_non_living is not None else None,
        "resting_contact_occlusion": round(p_contact, 3) if p_contact is not None else None,
        "garment_support": safe_garment,
        "safety_veto_triggered": bool(p_minor_risk is not None and p_minor_risk >= 0.20),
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
        )

    if None in (p_armor, p_non_living, p_contact, p_minor_risk):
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
    )


def _call_systemone(
    norm_base_url: str,
    model: str,
    jpegs_b64: list[str],
    prompt: str,
    *,
    deadline: float,
    bearer_token: str,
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

    p_armor = _parse_noul_prob(answers.get("rigid_armor_or_heavy_coat"))
    p_non_living = _parse_noul_prob(answers.get("non_living_subject"))
    p_contact = _parse_noul_prob(answers.get("resting_contact_occlusion"))
    p_minor = _parse_noul_prob(answers.get("possible_under_18"))
    garment = _parse_garment_choice(answers.get("garment_support"), expect_choice_dict=True)

    res = _evaluate_independent_safety_and_advice(
        p_armor=p_armor,
        p_non_living=p_non_living,
        p_contact=p_contact,
        p_minor_risk=p_minor,
        garment_choice=garment,
        backend_used="systemone",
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

    p_armor = _parse_yes_no_prob(parsed.get("rigid_armor_or_heavy_coat"))
    p_non_living = _parse_yes_no_prob(parsed.get("non_living_subject"))
    p_contact = _parse_yes_no_prob(parsed.get("resting_contact_occlusion"))
    p_minor = _parse_yes_no_prob(parsed.get("possible_under_18"))
    garment = _parse_garment_choice(parsed.get("garment_support"), expect_choice_dict=False)

    res = _evaluate_independent_safety_and_advice(
        p_armor=p_armor,
        p_non_living=p_non_living,
        p_contact=p_contact,
        p_minor_risk=p_minor,
        garment_choice=garment,
        backend_used="chat_json",
    )
    if res is None:
        return (None, code, "invalid_chat_enum")
    return (res, code, "")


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
    sampled_frame_spec: tuple[list[int], int] | None = None,
) -> AdvisorResult:
    """Query optional external VLM/LLM advisor with strict loopback guard, origin-bound token, true wall-clock deadline, and monotonic veto."""
    if not enabled:
        return neutral_advice("DISABLED")

    minor_hit = check_minor_guard(prompt or "")
    if minor_hit is not None:
        return AdvisorResult(
            available=False,
            status="SKIPPED_UPSTREAM_MINOR_GUARD",
            allow=False,
            veto_reason=f"BLOCKED_MINOR_OR_AMBIGUOUS_AGE ({minor_hit})",
            strength_cap=0.0,
            cautious_occlusion=True,
        )
    if track is not None and not track.has_eligible_subject:
        return neutral_advice("SKIPPED_UPSTREAM_INELIGIBLE_TRACK")

    def _unavailable(tag: str) -> AdvisorResult:
        if on_unavailable == "skip":
            return AdvisorResult(
                available=False,
                status=f"UNAVAILABLE_SKIP:{tag}",
                allow=False,
                veto_reason=f"ADVISOR_UNAVAILABLE_FAIL_CLOSED ({tag})",
                strength_cap=0.0,
                cautious_occlusion=True,
            )
        return neutral_advice(f"UNAVAILABLE_USE_RULES:{tag}")

    norm_url, bearer, url_err = resolve_endpoint_policy(
        base_url,
        strip_v1=True,
        allow_remote_env=_ADVISOR_ALLOW_REMOTE_ENV,
        allowed_origins_env=_ADVISOR_ALLOWED_ORIGINS_ENV,
        api_key_env=_ADVISOR_API_KEY_ENV,
    )
    if norm_url is None:
        if url_err == "BLOCKED_REMOTE_URL":
            if on_unavailable == "skip":
                return AdvisorResult(
                    available=False,
                    status="BLOCKED_REMOTE_URL",
                    allow=False,
                    veto_reason="BLOCKED_REMOTE_URL: non-loopback URLs require server-side NATUPY_ALLOW_REMOTE_ADVISOR=1.",
                    strength_cap=0.0,
                    cautious_occlusion=True,
                )
            return neutral_advice("BLOCKED_REMOTE_URL")
        return _unavailable(url_err)

    if isinstance(images_rgb_f32, dict) and sampled_frame_spec is not None:
        crop_ids, mid_id = sampled_frame_spec
        jpegs_b64 = _build_advisor_image_payloads_from_frames(images_rgb_f32, crop_ids, mid_id, track)
    else:
        arr = np.asarray(images_rgb_f32, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[None, ...]
        crop_ids, mid_id = select_advisor_frame_indices(arr.shape[0], track)
        needed = set(crop_ids) | {mid_id}
        sampled = {idx: arr[idx] for idx in needed}
        jpegs_b64 = _build_advisor_image_payloads_from_frames(sampled, crop_ids, mid_id, track)

    deadline = time.monotonic() + max(0.2, float(timeout_s))

    if backend == "systemone":
        res, _, err = _call_systemone(norm_url, model, jpegs_b64, prompt, deadline=deadline, bearer_token=bearer)
        return res if res is not None else _unavailable(err or "systemone_failed")

    if backend == "chat_json":
        res, _, err = _call_chat_json(norm_url, model, jpegs_b64, prompt, deadline=deadline, bearer_token=bearer)
        return res if res is not None else _unavailable(err or "chat_json_failed")

    if backend != "auto":
        return _unavailable(f"unknown_backend:{backend}")

    res, code, err = _call_systemone(norm_url, model, jpegs_b64, prompt, deadline=deadline, bearer_token=bearer)
    if res is not None:
        return res
    if code in (400, 404, 405, 501) or err == "invalid_systemone_schema":
        res2, _, err2 = _call_chat_json(norm_url, model, jpegs_b64, prompt, deadline=deadline, bearer_token=bearer)
        if res2 is not None:
            return res2
        return _unavailable(err2 or err or "auto_failed")
    return _unavailable(err or "auto_unreachable")
