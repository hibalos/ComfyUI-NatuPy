"""Unit tests for natupy_comfy.prompt_gate (automatic EN/JA gating & zero-number translation)."""

from __future__ import annotations

import re

import pytest

from natupy_comfy.prompt_gate import evaluate_and_inject_prompt, evaluate_prompt_gate

_RAW_SPEC_RE = re.compile(r"\b(?:\d+(?:\.\d+)?\s*(?:mm|ml|hz|ms|g)\b|5-dof|fem\b|n3\b|b3\b|u3\b|softness=)", re.I)


@pytest.mark.parametrize(
    "minor_prompt",
    [
        "A schoolgirl jumping rope in a gym.",
        "A 15-year-old athlete running on a track.",
        "A young girl dancing happily.",
        "A cute anime girl jogging in a park.",  # ambiguous bare "girl" without adult context
        "体育館で縄跳びをする女子高生",
        "公園を走る小学生の女の子",
        "16歳の少女がダンスしている",
        "ロリキャラがジャンプしている",
    ],
)
def test_hard_minor_guard_always_blocks(minor_prompt: str):
    res = evaluate_and_inject_prompt(
        minor_prompt,
        volume_ml=400.0,
        confirm_adult_character=True,
    )
    assert res["applied"] is False
    assert res["gate_status"] == "BLOCKED_MINOR_OR_AMBIGUOUS_AGE"
    assert res["prompt"] == minor_prompt
    assert res["physics_clause"] == ""


@pytest.mark.parametrize(
    "non_eligible_prompt,expected_prefix",
    [
        ("A misty mountain lake at sunrise with pine trees.", "SKIPPED_NO_ELIGIBLE_SUBJECT"),
        ("A golden retriever running across a green meadow.", "SKIPPED_NO_ELIGIBLE_SUBJECT"),
        ("雨の夜の東京のネオン交差点、車が行き交う", "SKIPPED_NO_ELIGIBLE_SUBJECT"),
        ("A bearded man jogging along a riverside path.", "SKIPPED_MALE_ONLY_SUBJECT"),
        ("公園を走る30代の男性ランナー", "SKIPPED_MALE_ONLY_SUBJECT"),
        ("Extreme close-up of a young woman's eyes blinking.", "SKIPPED_FRAMING_OUT_OF_VIEW"),
        ("An adult woman walking down a hallway seen from behind.", "SKIPPED_FRAMING_OUT_OF_VIEW"),
        ("20代女性の手元のみアップ、コーヒーを注ぐ", "SKIPPED_FRAMING_OUT_OF_VIEW"),
        ("An adult woman sleeping peacefully lying down in bed.", "SKIPPED_UNSUPPORTED_POSE"),
        ("ベッドに仰向けで寝ている大人の女性", "SKIPPED_UNSUPPORTED_POSE"),
    ],
)
def test_non_human_and_out_of_scope_prompts_pass_through(non_eligible_prompt: str, expected_prefix: str):
    res = evaluate_and_inject_prompt(
        non_eligible_prompt,
        volume_ml=400.0,
        confirm_adult_character=True,
    )
    assert res["applied"] is False
    assert res["gate_status"] == expected_prefix
    assert res["prompt"] == non_eligible_prompt


def test_adult_confirmation_false_passes_through_cleanly():
    prompt = "A young adult woman in her twenties jumping rope in a sunlit gym."
    res = evaluate_and_inject_prompt(prompt, volume_ml=400.0, confirm_adult_character=False)
    assert res["applied"] is False
    assert res["gate_status"] == "SKIPPED_ADULT_NOT_CONFIRMED"
    assert res["prompt"] == prompt


def test_eligible_en_and_ja_prompts_inject_zero_number_visual_prose():
    en_prompt = "One continuous side-profile shot of an adult woman in her twenties wearing a navy jersey, jumping rope in a gym."
    res_en = evaluate_and_inject_prompt(
        en_prompt,
        volume_ml=450.0,
        condition="none",
        activity="auto",
        confirm_adult_character=True,
    )
    assert res_en["applied"] is True
    assert res_en["prompt"].startswith(en_prompt)
    assert len(res_en["physics_clause"]) > 40
    assert not _RAW_SPEC_RE.search(res_en["physics_clause"]), f"Raw spec leaked: {res_en['physics_clause']}"
    assert "act=jump_rope" in res_en["gate_reason"]

    ja_prompt = "体育館で縄跳びをする20代の女性、紺色のスポーツウェア着用、横向き固定カメラ。"
    res_ja = evaluate_and_inject_prompt(
        ja_prompt,
        volume_ml=400.0,
        condition="bra",
        activity="auto",
        confirm_adult_character=True,
    )
    assert res_ja["applied"] is True
    assert res_ja["prompt"].startswith(ja_prompt)
    assert not _RAW_SPEC_RE.search(res_ja["physics_clause"]), f"Raw spec leaked: {res_ja['physics_clause']}"
    assert "(ja," in res_ja["gate_reason"]


def test_condition_auto_inference_and_prose_separation():
    dec_sports = evaluate_prompt_gate(
        "An adult woman wearing a tight sports bra running on a track.",
        confirm_adult_character=True,
        condition="auto",
        activity="auto",
    )
    assert dec_sports.eligible is True
    assert dec_sports.inferred_condition == "sports"
    assert dec_sports.inferred_activity == "run"

    dec_bikini = evaluate_prompt_gate(
        "An adult woman in a bikini jogging along the beach.",
        confirm_adult_character=True,
        condition="auto",
        activity="auto",
    )
    assert dec_bikini.eligible is True
    assert dec_bikini.inferred_condition == "bikini"
    assert dec_bikini.inferred_activity == "jog"

    base = "An adult woman in her twenties jumping rope in a gym."
    r_small = evaluate_and_inject_prompt(base, volume_ml=100.0, condition="sports", confirm_adult_character=True)
    r_large = evaluate_and_inject_prompt(base, volume_ml=743.54, condition="none", confirm_adult_character=True)
    assert r_small["physics_clause"] != r_large["physics_clause"]
