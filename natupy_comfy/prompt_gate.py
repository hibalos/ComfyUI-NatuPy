"""Automatic EN/JA subject, age, framing, and pose gate + zero-number physics-to-visual-prose translator."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from .physics import ACTIVITIES, CONDITIONS, MotionSimulationResult, simulate_from_activity

# Hard underage/minor indicators (always blocked; cannot be disabled).
_EN_MINOR_PATTERNS = (
    r"\bchild(?:ren|hood)?\b",
    r"\bkids?\b",
    r"\btoddlers?\b",
    r"\bbab(?:y|ies)\b",
    r"\binfants?\b",
    r"\bminors?\b",
    r"\bunderage\b",
    r"\bpreteens?\b",
    r"\bteens?\b",
    r"\bteenagers?\b",
    r"\bjuveniles?\b",
    r"\bschoolgirls?\b",
    r"\bschoolboys?\b",
    r"\belementary\s+school\b",
    r"\bmiddle\s+school\b",
    r"\bhigh\s+school\b",
    r"\bloli(?:ta)?\b",
    r"\bshota\b",
    r"\b(?:young|little|small|tiny)\s+girls?\b",
)
_EN_MINOR_RE = re.compile("|".join(_EN_MINOR_PATTERNS), re.IGNORECASE)

# Explicit numeric ages < 18 in English ("15-year-old", "16yo", "age 14")
_EN_AGE_RE = re.compile(
    r"(?:\b(\d{1,2})\s*[- ]?(?:years?[- ]?old|yrs?[- ]?old|yo|y/o)\b|\bage\s*[:=]?\s*(\d{1,2})\b)",
    re.IGNORECASE,
)

# Japanese underage/minor indicators
_JA_MINOR_RE = re.compile(
    r"(?:幼児|乳児|児童|小学生|中学生|高校生|女子高生|女子中学生|女子小学生|子ども|子供|こども|"
    r"未成年|ロリ|ショタ|幼女|女児|少女|美少女|JS|JC|JK|10代前半|ティーン)"
)
_JA_AGE_RE = re.compile(r"([0-9０-９]{1,2})\s*(?:歳|才)")

# Bare "girl" without explicit adult context is treated as ambiguous and safely skipped.
_EN_BARE_GIRL_RE = re.compile(r"\bgirls?\b", re.IGNORECASE)
_EN_EXPLICIT_ADULT_RE = re.compile(
    r"\b(?:adult|woman|women|lady|ladies|twenties|thirties|forties|20s|30s|40s|"
    r"(?:1[89]|[2-9]\d)\s*[- ]?(?:years?[- ]?old|yo|y/o))\b",
    re.IGNORECASE,
)

# Explicit adult female subject cues (EN & JA)
_EN_FEMALE_RE = re.compile(
    r"\b(?:woman|women|lady|ladies|female|she|her|hers|actress|ballerina|bride|wife|girlfriend|"
    r"queen|witch|maid|waitress|hostess|mother|mom|bust|bra|bikini|swimsuit|lingerie|corset|"
    r"blouse|dress|skirt|sports\s+bra)\b",
    re.IGNORECASE,
)
_JA_FEMALE_RE = re.compile(
    r"(?:女性|お姉さん|彼女|大人の女性|女子大生|OL|婦人|夫人|女優|メイド|花嫁|妻|母|ママ|"
    r"ブラ|スポブラ|ビキニ|水着|ワンピース|ドレス)"
)

# Gender-neutral human subject cues (eligible only when NO male-only cue is present)
_EN_NEUTRAL_HUMAN_RE = re.compile(
    r"\b(?:model|dancer|runner|athlete|gymnast|nurse|idol)\b",
    re.IGNORECASE,
)
_JA_NEUTRAL_HUMAN_RE = re.compile(r"(?:モデル|ダンサー|ランナー|アスリート|アイドル|ナース)")

# Male cues (if present without any explicit female cue, skip)
_EN_MALE_RE = re.compile(
    r"\b(?:man|men|male|gentleman|bearded\s+man|businessman|boyfriend|husband|actor|he|his|him)\b",
    re.IGNORECASE,
)
_JA_MALE_RE = re.compile(r"(?:男性|おじさん|お兄さん|彼氏|夫|紳士|青年|メンズ)")

# Chest out-of-frame / occluded framing cues
_FRAMING_OUT_RE = re.compile(
    r"(?:\b(?:extreme\s+close[- ]?up\s+of\s+(?:\S+\s+){0,5}?(?:eyes?|lips?|mouth|face|hands?|feet|shoes?|ears?)|"
    r"close[- ]?up\s+of\s+(?:\S+\s+){0,4}?(?:eyes?|lips?|hands?|feet|shoes?|ears?)|"
    r"macro\s+(?:eye|eyes|lips|hand|hands)|hands?\s+only|feet\s+only|shoes?\s+only|eyes?\s+only|"
    r"seen\s+from\s+behind|from\s+behind|back\s+view\s+only|rear\s+view\s+only|facing\s+away)\b|"
    r"(?:目元のみ|目元アップ|顔アップのみ|手元のみ|足元のみ|後ろ姿のみ|背面のみ))",
    re.IGNORECASE,
)

# Unsupported poses explicitly listed in NatuPy README (lying down, upside down, static statue)
_UNSUPPORTED_POSE_RE = re.compile(
    r"(?:\b(?:lying\s+down|lying\s+on|sleeping|asleep|upside\s+down|handstand|headstand|"
    r"statue|mannequin|frozen\s+still)\b|(?:寝ている|仰向け|うつ伏せ|逆立ち|銅像|マネキン))",
    re.IGNORECASE,
)

# Activity inference patterns
_ACTIVITY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("jump_rope", re.compile(r"(?:\b(?:jump(?:ing)?\s+rope|skip(?:ping)?\s+rope|hopping|bouncing|jumping\s+jacks?)\b|縄跳び|なわとび|ジャンプ|跳躍)", re.IGNORECASE)),
    ("run", re.compile(r"(?:\b(?:sprint(?:ing)?|run(?:ning)?|dash(?:ing)?)\b|全力疾走|ランニング|走っている|走る|駆ける)", re.IGNORECASE)),
    ("jog", re.compile(r"(?:\b(?:jog(?:ging)?|trot(?:ting)?)\b|ジョギング|軽く走る)", re.IGNORECASE)),
    ("dance", re.compile(r"(?:\b(?:danc(?:ing|e)|choreograph|ballet|zumba|aerobics)\b|ダンス|踊っている|踊る|バレエ|エアロビ)", re.IGNORECASE)),
    ("walk", re.compile(r"(?:\b(?:walk(?:ing)?|stroll(?:ing)?|strid(?:ing|e)|catwalk|runway)\b|歩いている|歩く|ウォーキング|散歩)", re.IGNORECASE)),
    ("idle_breathe", re.compile(r"(?:\b(?:standing\s+still|breathing|posing|sitting\s+still)\b|立っている|深呼吸|ポーズ)", re.IGNORECASE)),
)

# Garment support condition inference patterns
_CONDITION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sports", re.compile(r"(?:\b(?:sports?\s+bra|compression\s+top|athletic\s+bra)\b|スポブラ|スポーツブラ)", re.IGNORECASE)),
    ("bikini", re.compile(r"(?:\b(?:bikini|swimsuit|swimwear)\b|ビキニ|水着)", re.IGNORECASE)),
    ("none", re.compile(r"(?:\b(?:no\s+bra|braless|unstructured|minimal\s+internal\s+support|loose\s+thin\s+cotton)\b|ノーブラ|ブラなし|薄手のシャツ)", re.IGNORECASE)),
    ("bra", re.compile(r"(?:\b(?:everyday\s+bra|supportive\s+bra|bra\s+under|lingerie|fitted\s+blouse|office\s+shirt)\b|普通のブラ|ブラジャー|ブラ着用)", re.IGNORECASE)),
)

_CJK_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")


def _to_ascii_digits(text: str) -> str:
    return text.translate(str.maketrans("０１２３４５６７８９", "0123456789"))


def _detect_language(prompt: str) -> str:
    cjk_count = len(_CJK_RE.findall(prompt))
    return "ja" if cjk_count >= 4 else "en"


def _has_minor_indicator(prompt: str) -> str | None:
    m = _EN_MINOR_RE.search(prompt)
    if m:
        return f"minor_term:{m.group(0)}"
    m = _JA_MINOR_RE.search(prompt)
    if m:
        return f"minor_term_ja:{m.group(0)}"
    for m in _EN_AGE_RE.finditer(prompt):
        raw = m.group(1) or m.group(2)
        if raw and int(raw) < 18:
            return f"minor_age:{raw}"
    for m in _JA_AGE_RE.finditer(prompt):
        age = int(_to_ascii_digits(m.group(1)))
        if age < 18:
            return f"minor_age_ja:{age}"
    if _EN_BARE_GIRL_RE.search(prompt) and not _EN_EXPLICIT_ADULT_RE.search(prompt):
        return "ambiguous_age_term:girl"
    return None


@dataclass
class GateDecision:
    """Result of automatic prompt eligibility evaluation."""

    eligible: bool
    status_code: str
    reason: str
    language: str
    inferred_activity: str
    inferred_condition: str


def evaluate_prompt_gate(
    prompt: str,
    *,
    confirm_adult_character: bool,
    activity: str = "auto",
    condition: str = "auto",
    fallback_activity: str = "walk",
    fallback_condition: str = "bra",
) -> GateDecision:
    """Decide whether NatuPy physics should be applied to a given text prompt."""
    text = (prompt or "").strip()
    lang = _detect_language(text)
    fb_act = fallback_activity if fallback_activity in ACTIVITIES else "walk"
    fb_cond = fallback_condition if fallback_condition in CONDITIONS else "bra"

    if not text:
        return GateDecision(False, "SKIPPED_EMPTY_PROMPT", "Empty prompt.", lang, fb_act, fb_cond)

    # 1. Hard minor guard (always first, non-overridable)
    minor_hit = _has_minor_indicator(text)
    if minor_hit is not None:
        return GateDecision(
            False,
            "BLOCKED_MINOR_OR_AMBIGUOUS_AGE",
            f"Hard adult-only guard triggered ({minor_hit}); passing prompt through unchanged.",
            lang,
            fb_act,
            fb_cond,
        )

    # 2. Adult confirmation flag
    if confirm_adult_character is not True:
        return GateDecision(
            False,
            "SKIPPED_ADULT_NOT_CONFIRMED",
            "confirm_adult_character is False (NatuPy is for adult bodies only); passing prompt through unchanged.",
            lang,
            fb_act,
            fb_cond,
        )

    # 3. Eligible adult subject presence
    has_explicit_female = bool(_EN_FEMALE_RE.search(text) or _JA_FEMALE_RE.search(text))
    has_male = bool(_EN_MALE_RE.search(text) or _JA_MALE_RE.search(text))
    has_neutral_human = bool(_EN_NEUTRAL_HUMAN_RE.search(text) or _JA_NEUTRAL_HUMAN_RE.search(text))

    if has_male and not has_explicit_female:
        return GateDecision(
            False,
            "SKIPPED_MALE_ONLY_SUBJECT",
            "Only male subject cues detected; passing prompt through unchanged.",
            lang,
            fb_act,
            fb_cond,
        )
    if not (has_explicit_female or has_neutral_human):
        return GateDecision(
            False,
            "SKIPPED_NO_ELIGIBLE_SUBJECT",
            "No eligible adult human subject detected (likely landscape/object/animal); passing prompt through unchanged.",
            lang,
            fb_act,
            fb_cond,
        )

    # 4. Framing visibility check
    m_frame = _FRAMING_OUT_RE.search(text)
    if m_frame:
        return GateDecision(
            False,
            "SKIPPED_FRAMING_OUT_OF_VIEW",
            f"Upper torso/bust appears out of frame ({m_frame.group(0)}); passing prompt through unchanged.",
            lang,
            fb_act,
            fb_cond,
        )

    # 5. Unsupported pose check (NatuPy README: lying down / upside down / static statue)
    m_pose = _UNSUPPORTED_POSE_RE.search(text)
    if m_pose:
        return GateDecision(
            False,
            "SKIPPED_UNSUPPORTED_POSE",
            f"Pose unsupported by NatuPy ({m_pose.group(0)}); passing prompt through unchanged.",
            lang,
            fb_act,
            fb_cond,
        )

    # 6. Infer activity & condition
    inferred_act = activity
    if activity == "auto":
        inferred_act = fb_act
        for act_name, pat in _ACTIVITY_RULES:
            if pat.search(text):
                inferred_act = act_name
                break

    inferred_cond = condition
    if condition == "auto":
        inferred_cond = fb_cond
        for cond_name, pat in _CONDITION_RULES:
            if pat.search(text):
                inferred_cond = cond_name
                break

    return GateDecision(
        True,
        "ELIGIBLE",
        f"Eligible adult subject ({lang}); activity={inferred_act}, condition={inferred_cond}.",
        lang,
        inferred_act,
        inferred_cond,
    )


def translate_physics_to_visual_prose(
    sim: MotionSimulationResult,
    language: str = "en",
    preserve_garment_text: bool = True,
) -> str:
    """Translate NatuPy numeric simulation signatures into qualitative camera-observable prose.

    IMPORTANT: Intentionally emits ZERO raw numbers, units (mm/mL/G), or FEM labels (N3/B3/U3),
    because controlled MiniMax-H3 ablation (NA3) observed degraded adherence when raw specs were pasted.
    """
    m = sim.metrics
    dy = float(m["n3_dy_p2p_mm"])
    b3_u3 = float(m["b3_over_u3_ratio"])
    asym = float(m["n3_down_up_ratio"])
    dz = float(m["n3_dz_p2p_mm"])
    cond = sim.condition

    # Amplitude tier (derived from simulated N3 excursion in mm, never printed as numbers!)
    if dy < 12.0:
        tier = "minimal"
    elif dy < 24.0:
        tier = "modest"
    elif dy < 42.0:
        tier = "distinct"
    else:
        tier = "pronounced"

    damping_fast = sim.damping >= 0.85 and cond in ("sports", "bra")

    if language == "ja":
        if tier == "minimal":
            amp_txt = "胸郭の上下動に対して胸部の相対的な揺れ幅は小さく抑えられ"
        elif tier == "modest":
            amp_txt = "胸郭の動きよりわずかに遅れて胸部が自然に沈み込み"
        elif tier == "distinct":
            amp_txt = "着地や切り返しのたびに胸郭から明確にワンテンポ遅れて胸部が柔らかく大きく追従し"
        else:
            amp_txt = "体幹の動きに対して明確な遅延と重みのある慣性を伴って胸部が豊かに上下へしなり"

        if cond == "sports" or b3_u3 < 0.85:
            contour_txt = "下部の輪郭は安定して保たれたまま、着地時にわずかな下向きのしなりと素早い収束を見せる"
        elif b3_u3 > 1.25 or cond == "none":
            contour_txt = "下部の輪郭が上部よりも深く沈み込み、引き上げ時に上部が軽く張ってから柔らかな反動で丸みを戻す"
        else:
            contour_txt = "下部は適度に支えられつつ、着地で下向きに沈んでから前方向へ穏やかに丸みを帯びて受け止められる"

        settle_txt = (
            "反動は小さく速やかに収まる。"
            if damping_fast
            else "上昇時に柔らかな遅れリバウンドを描き、余韻を残しながら自然に落ち着く。"
        )
        garment_txt = (
            "元の服装のまま、生地の張りや胸元の陰影だけが動きに合わせて自然に変化する。"
            if preserve_garment_text
            else "衣服のしわと胸元の陰影が動きに合わせて自然に追従する。"
        )
        return f"{amp_txt}、{contour_txt}。{settle_txt}{garment_txt}"

    # English qualitative visual prose (zero raw numbers/units)
    if tier == "minimal":
        amp_clause = (
            "Relative to her ribcage, secondary chest motion stays small and well-contained, "
            "following each torso step with only a subtle delayed dip"
        )
    elif tier == "modest":
        amp_clause = (
            "Body motion shows natural layered inertia: her torso moves first, followed a split second later "
            "by a moderate, smooth downward dip in her bust"
        )
    elif tier == "distinct":
        amp_clause = (
            "Body motion shows distinct delayed soft-tissue inertia: as her torso lands and reverses, "
            "her bust continues downward with a clear delayed follow-through and natural weight"
        )
    else:
        amp_clause = (
            "Body motion shows pronounced, weighty delayed soft-tissue inertia: her torso leads each stride or landing, "
            "while her bust lags visibly behind with deep, fluid downward travel and rebound"
        )

    if cond == "sports" or b3_u3 < 0.85:
        contour_clause = (
            "while the lower contour stays firmly anchored and settles briskly with minimal rebound"
        )
    elif b3_u3 > 1.25 or cond == "none":
        contour_clause = (
            "with the lower contour dipping noticeably deeper than the gently stretching upper chest slope on impact, "
            "then lifting into a soft, delayed upward rebound"
        )
    else:
        contour_clause = (
            "where the lower edge remains softly supported while the upper slope dips downward on impact, "
            "rounds gently forward at the bottom of the motion, and recovers smoothly"
        )

    asym_clause = (
        "Downward landing travel is visibly deeper than the modest upward lift"
        if asym >= 1.20
        else "Downward drop and upward recovery remain balanced and fluid"
    )
    fwd_clause = (
        ", with a brief subtle forward rounding in profile"
        if dz >= 4.0 and cond != "sports"
        else ""
    )
    settle_clause = (
        " with crisp, damped recovery."
        if damping_fast
        else " before trailing into a soft, naturally damped secondary settle."
    )
    garment_clause = (
        " Her existing outfit stays unchanged, showing realistic subtle fabric tension lines and soft moving shadows across the chest."
        if preserve_garment_text
        else " Natural fabric folds and soft moving shadows follow the contour."
    )
    return f"{amp_clause}, {contour_clause}. {asym_clause}{fwd_clause}{settle_clause}{garment_clause}"


def _optional_llm_blend(
    original_prompt: str,
    physics_clause: str,
    language: str,
    llm_base_url: str,
    llm_model: str,
    llm_api_key: str = "ollama",
    timeout_s: float = 15.0,
) -> tuple[str | None, str]:
    """Optionally weave physics_clause smoothly into original_prompt via OpenAI-compatible API."""
    url = llm_base_url.rstrip("/") + "/chat/completions"
    sys_msg = (
        "You are a concise video prompt editor. Integrate the physical motion description naturally "
        "into the user's video prompt without changing the subject's identity, age, outfit, camera angle, "
        "lighting, or background. Do NOT insert any numbers, units (mm, mL, G), or technical physics terms. "
        "Return ONLY the revised prompt text."
    )
    user_msg = (
        f"Language: {language}\n\n"
        f"Original prompt:\n{original_prompt}\n\n"
        f"Secondary physical motion cue to integrate:\n{physics_clause}"
    )
    payload = json.dumps(
        {
            "model": llm_model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {llm_api_key or 'local'}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"].strip()
        if content:
            return content, "llm_ok"
        return None, "llm_empty"
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError) as exc:
        return None, f"llm_fallback:{type(exc).__name__}"


def evaluate_and_inject_prompt(
    prompt: str,
    volume_ml: float = 400.0,
    condition: str = "auto",
    activity: str = "auto",
    *,
    confirm_adult_character: bool = False,
    softness: float = 1.0,
    damping: float = 1.0,
    volume_mode: str = "interpolate",
    fallback_condition: str = "bra",
    fallback_activity: str = "walk",
    preserve_garment_text: bool = True,
    gate_mode: str = "rule",
    llm_base_url: str = "",
    llm_model: str = "",
    llm_api_key: str = "",
) -> dict[str, Any]:
    """Run auto-gate + NatuPy simulation + qualitative visual-prose injection.

    Returns dict with keys: prompt, applied, gate_status, gate_reason, physics_clause, metrics_json, sim.
    """
    decision = evaluate_prompt_gate(
        prompt,
        confirm_adult_character=confirm_adult_character,
        activity=activity,
        condition=condition,
        fallback_activity=fallback_activity,
        fallback_condition=fallback_condition,
    )
    if not decision.eligible:
        return {
            "prompt": prompt,
            "applied": False,
            "gate_status": decision.status_code,
            "gate_reason": f"{decision.status_code}: {decision.reason}",
            "physics_clause": "",
            "metrics_json": json.dumps({"applied": False, "gate_status": decision.status_code, "reason": decision.reason}, indent=2),
            "sim": None,
        }

    sim = simulate_from_activity(
        volume_ml=volume_ml,
        condition=decision.inferred_condition,
        activity=decision.inferred_activity,
        frames=72,
        fps=24.0,
        confirm_adult_character=True,
        softness=softness,
        damping=damping,
        volume_mode=volume_mode,
        sim_fps=120,
    )
    clause = translate_physics_to_visual_prose(
        sim,
        language=decision.language,
        preserve_garment_text=preserve_garment_text,
    )

    sep = "" if decision.language == "ja" else " "
    combined = f"{prompt.rstrip()}{sep}{clause}"
    mode_note = "rule"

    if gate_mode == "rule_plus_llm" and llm_base_url.strip() and llm_model.strip():
        rewritten, llm_status = _optional_llm_blend(
            original_prompt=prompt,
            physics_clause=clause,
            language=decision.language,
            llm_base_url=llm_base_url.strip(),
            llm_model=llm_model.strip(),
            llm_api_key=llm_api_key.strip(),
        )
        mode_note = llm_status
        if rewritten:
            combined = rewritten

    metrics = dict(sim.metrics)
    metrics["applied"] = True
    metrics["gate_status"] = "APPLIED"
    metrics["language"] = decision.language
    metrics["injection_mode"] = mode_note

    reason = (
        f"APPLIED ({decision.language}, {mode_note}, act={decision.inferred_activity}, "
        f"cond={decision.inferred_condition}, {volume_ml:g}mL -> N3 dY={sim.metrics['n3_dy_p2p_mm']:.1f}mm)"
    )
    return {
        "prompt": combined,
        "applied": True,
        "gate_status": "APPLIED",
        "gate_reason": reason,
        "physics_clause": clause,
        "metrics_json": json.dumps(metrics, indent=2, ensure_ascii=False),
        "sim": sim,
    }
