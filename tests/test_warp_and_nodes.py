"""Unit tests for natupy_comfy.warp, ComfyUI 7-node wrappers, dynamic import, and strict positional workflow validation."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import cv2
import numpy as np

from natupy_comfy.warp import warp_video_self_refine
from nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

_NON_WIDGET_TYPES = frozenset({"IMAGE", "MASK", "NATUPY_TRACK", "NATUPY_MOTION", "NATUPY_ADVICE", "POSE_KEYPOINT"})


def _make_landscape_batch(b: int = 8, h: int = 256, w: int = 384) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[: h // 2, :, :] = [0.25, 0.55, 0.90]
    img[h // 2 :, :, :] = [0.18, 0.52, 0.22]
    return np.repeat(img[None, ...], b, axis=0)


def _make_hopping_avatar_batch(b: int = 24, h: int = 320, w: int = 384) -> np.ndarray:
    frames = np.zeros((b, h, w, 3), dtype=np.float32)
    for f in range(b):
        canvas = np.full((h, w, 3), (185, 175, 160), dtype=np.uint8)
        dy = int(round(12.0 * np.sin(2.0 * np.pi * 2.0 * (f / 24.0))))
        cv2.circle(canvas, (175, 85 + dy), 32, (220, 180, 155), -1)
        cv2.rectangle(canvas, (135, 122 + dy), (215, 295 + dy), (35, 45, 95), -1)
        cv2.ellipse(canvas, (218, 210 + dy), (30, 38), 0, 0, 360, (240, 240, 245), -1)
        cv2.line(canvas, (190, 200 + dy), (245, 200 + dy), (40, 60, 140), 3)
        cv2.line(canvas, (190, 220 + dy), (245, 220 + dy), (40, 60, 140), 3)
        frames[f] = canvas.astype(np.float32) / 255.0
    return frames


def _sample_openpose_json(view: str = "side_right", w: int = 384, h: int = 320) -> str:
    kp = [0.0] * (18 * 3)
    if view == "side_right":
        pts = {0: (195, 85, 0.9), 1: (170, 125, 0.9), 2: (165, 130, 0.8), 5: (175, 130, 0.8), 8: (168, 290, 0.8), 11: (172, 290, 0.8)}
    else:
        pts = {0: (192, 80, 0.9), 1: (192, 125, 0.9), 2: (132, 135, 0.9), 5: (252, 135, 0.9), 8: (152, 290, 0.9), 11: (232, 290, 0.9)}
    for idx, (x, y, c) in pts.items():
        kp[3 * idx : 3 * idx + 3] = [float(x), float(y), float(c)]
    return json.dumps({"canvas_width": w, "canvas_height": h, "people": [{"pose_keypoints_2d": kp}]})


def test_comfyui_dynamic_package_import():
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    pkg_name = "comfyui_natupy_dynamic_test"
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        str(repo_root / "__init__.py"),
        submodule_search_locations=[str(repo_root)],
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = mod
    try:
        spec.loader.exec_module(mod)
        assert set(mod.NODE_CLASS_MAPPINGS.keys()) == set(NODE_CLASS_MAPPINGS.keys())
        assert set(mod.NODE_DISPLAY_NAME_MAPPINGS.keys()) == set(NODE_DISPLAY_NAME_MAPPINGS.keys())
    finally:
        sys.modules.pop(pkg_name, None)


def test_comfyui_7_node_mappings_and_security_schema():
    expected = {
        "NatuPySimulate",
        "NatuPyPromptGateAndInject",
        "NatuPyTrackAndAnalyze",
        "NatuPySemanticAdvisor",
        "NatuPyPhysicsWarpV2V",
        "NatuPyCompositeStage2",
        "NatuPyMotionPreview",
    }
    assert set(NODE_CLASS_MAPPINGS.keys()) == expected
    assert set(NODE_DISPLAY_NAME_MAPPINGS.keys()) == expected
    for name, cls in NODE_CLASS_MAPPINGS.items():
        spec = cls.INPUT_TYPES()
        assert "required" in spec
        assert hasattr(cls, cls.FUNCTION)
        assert len(cls.RETURN_TYPES) == len(cls.RETURN_NAMES)

    # Security hardening: no workflow-controlled api_key_env, allow_remote_url, or plaintext llm_api_key widgets!
    adv_spec = NODE_CLASS_MAPPINGS["NatuPySemanticAdvisor"].INPUT_TYPES()
    adv_keys = set(adv_spec["required"]) | set(adv_spec.get("optional", {}))
    assert "api_key_env" not in adv_keys
    assert "allow_remote_url" not in adv_keys
    assert "refresh_token" in adv_keys

    pg_spec = NODE_CLASS_MAPPINGS["NatuPyPromptGateAndInject"].INPUT_TYPES()
    pg_keys = set(pg_spec["required"]) | set(pg_spec.get("optional", {}))
    assert "llm_api_key" not in pg_keys

    warp_cls = NODE_CLASS_MAPPINGS["NatuPyPhysicsWarpV2V"]
    assert warp_cls.RETURN_NAMES[:6] == ("images", "bust_mask", "debug_preview", "applied", "gate_reason", "telemetry_json")
    assert warp_cls.RETURN_NAMES[6:] == ("latent_mask", "needs_stage2")
    req = warp_cls.INPUT_TYPES()["required"]
    assert req["confirm_adult_character"][1]["default"] is False
    assert req["confirm_generated_or_cg"][1]["default"] is False


def test_warp_passthrough_guards_including_cg_and_minor_prompt():
    batch = _make_hopping_avatar_batch(b=12)
    r_off = warp_video_self_refine(batch, confirm_adult_character=True, confirm_generated_or_cg=True, enable_gate=False)
    assert r_off.applied is False
    assert r_off.needs_stage2 is False
    assert np.array_equal(r_off.images_rgb, batch)
    assert float(r_off.bust_mask.max()) == 0.0

    r_adult = warp_video_self_refine(batch, confirm_adult_character=False, confirm_generated_or_cg=True)
    assert r_adult.applied is False
    assert np.array_equal(r_adult.images_rgb, batch)

    r_cg = warp_video_self_refine(batch, confirm_adult_character=True, confirm_generated_or_cg=False)
    assert r_cg.applied is False
    assert "GENERATED_OR_CG" in r_cg.reason
    assert np.array_equal(r_cg.images_rgb, batch)

    r_minor = warp_video_self_refine(
        batch,
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        prompt="A seventeen-year-old woman jumping rope",
        pose_keypoints_json=_sample_openpose_json("side_right"),
    )
    assert r_minor.applied is False
    assert "BLOCKED_MINOR" in r_minor.reason
    assert np.array_equal(r_minor.images_rgb, batch)

    land = _make_landscape_batch(b=8)
    r_land = warp_video_self_refine(land, confirm_adult_character=True, confirm_generated_or_cg=True, roi_mode="auto")
    assert r_land.applied is False
    assert np.array_equal(r_land.images_rgb, land)

    empty_pose = json.dumps({"canvas_width": 384, "canvas_height": 320, "people": []})
    r_nopose = warp_video_self_refine(
        batch, confirm_adult_character=True, confirm_generated_or_cg=True, pose_keypoints_json=empty_pose
    )
    assert r_nopose.applied is False

    # Malformed non-empty pose JSON fails closed explicitly (no silent fallback!)
    r_badjson = warp_video_self_refine(
        batch, confirm_adult_character=True, confirm_generated_or_cg=True, pose_keypoints_json="{not valid json"
    )
    assert r_badjson.applied is False
    assert "SKIPPED_MALFORMED_POSE_JSON" in r_badjson.reason


def test_warp_self_refine_preserves_outside_mask_and_scales_with_ml():
    batch = _make_hopping_avatar_batch(b=24)
    pose_side = _sample_openpose_json("side_right")

    r_small = warp_video_self_refine(
        batch,
        fps=24.0,
        volume_ml=100.0,
        condition="sports",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints_json=pose_side,
        warp_mode="additive",
        bg_lock_mode="off",
    )
    r_large = warp_video_self_refine(
        batch,
        fps=24.0,
        volume_ml=743.54,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints_json=pose_side,
        warp_mode="additive",
        bg_lock_mode="off",
        render_debug=True,
    )
    assert r_large.applied is True
    assert r_large.telemetry["view_angle"] == "side_right"
    assert r_large.telemetry["shots"][0]["active_sides_f0"] == ["R"]
    assert r_large.debug_rgb.shape == batch.shape

    outside = r_large.bust_mask == 0.0
    assert outside.sum() > 1000
    assert np.allclose(r_large.images_rgb[outside], batch[outside], atol=1e-5)

    diff_small = float(np.mean(np.abs(r_small.images_rgb - batch)))
    diff_large = float(np.mean(np.abs(r_large.images_rgb - batch)))
    assert diff_large > diff_small


def test_warp_front_view_and_still_canvas_via_comfy_nodes():
    node_sim = NODE_CLASS_MAPPINGS["NatuPySimulate"]()
    node_prev = NODE_CLASS_MAPPINGS["NatuPyMotionPreview"]()
    node_warp = NODE_CLASS_MAPPINGS["NatuPyPhysicsWarpV2V"]()

    sim, mjson, summary = node_sim.simulate(400.0, "bra", "jump_rope", 16, 24.0, confirm_adult_character=True)
    assert "400 mL" in summary
    assert json.loads(mjson)["volume_ml"] == 400.0

    prev_img, _, _ = node_prev.render(sim)
    assert prev_img.shape == (1, 540, 960, 3)

    batch = _make_hopping_avatar_batch(b=16)
    out_img, out_mask, _, applied, reason, tel_json, latent_mask, needs_s2 = node_warp.warp(
        images=batch,
        volume_ml=534.21,
        condition="none",
        fps=24.0,
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints_json=_sample_openpose_json("front"),
        warp_mode="additive",
        video_vae_stride="wan_4x",
        bg_lock_mode="off",
    )
    assert applied is True
    tel = json.loads(tel_json)
    assert tel["view_angle"] == "front"
    assert tel["shots"][0]["active_sides_f0"] == ["L", "R"]
    assert out_img.shape == batch.shape
    assert out_mask.shape == (16, 320, 384)
    assert latent_mask.shape == (16, 320, 384)
    assert np.array_equal(latent_mask[1], latent_mask[4])

    still = batch[:1]
    c_img, c_mask, _, c_applied, _, c_tel, c_lat, c_s2 = node_warp.warp(
        images=still,
        volume_ml=400.0,
        condition="none",
        fps=24.0,
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        motion_override=sim,
        roi_mode="manual",
        view_angle="side_right",
        manual_chest_x=0.56,
        manual_chest_y=0.66,
        bg_lock_mode="off",
    )
    assert c_applied is True
    assert c_s2 is True
    assert c_img.shape == (16, 320, 384, 3)
    assert c_mask.shape == (16, 320, 384)
    assert c_lat.shape == (16, 320, 384)
    assert json.loads(c_tel)["mode"] == "still_image_canvas"

    # Item 9 regression: newline & quotes in blocked minor prompt still yield strictly valid telemetry JSON!
    _, _, _, b_applied, b_reason, b_tel_json, _, b_s2 = node_warp.warp(
        images=batch,
        volume_ml=400.0,
        condition="bra",
        fps=24.0,
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        prompt='An adult woman\n"17yo"\twith quotes',
    )
    assert b_applied is False
    assert b_s2 is False
    b_tel = json.loads(b_tel_json)
    assert b_tel["applied"] is False
    assert "BLOCKED_MINOR" in b_tel["reason"]
    assert b_tel["reason"] == b_reason


def test_example_workflows_positional_widgets_strict_and_confirm_false():
    """Validate EVERY node's positional widgets_values count, types, enum membership, and confirm_* == False."""
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    wf_files = sorted((repo_root / "examples").glob("*.json"))
    assert len(wf_files) == 3
    built_in = {"PreviewImage", "CLIPTextEncode", "Reroute", "Note"}

    for wf in wf_files:
        data = json.loads(wf.read_text(encoding="utf-8"))
        assert "nodes" in data and "links" in data
        node_by_id = {n["id"]: n for n in data["nodes"]}

        for n in data["nodes"]:
            ntype = n["type"]
            assert ntype in NODE_CLASS_MAPPINGS or ntype in built_in, f"Unknown node {ntype} in {wf.name}"
            if ntype not in NODE_CLASS_MAPPINGS:
                continue

            cls = NODE_CLASS_MAPPINGS[ntype]
            in_spec = cls.INPUT_TYPES()
            expected_widgets: list[tuple[str, Any]] = []
            for section in ("required", "optional"):
                for k, v in in_spec.get(section, {}).items():
                    dtype = v[0]
                    if isinstance(dtype, str) and dtype in _NON_WIDGET_TYPES:
                        continue
                    expected_widgets.append((k, dtype))

            wvals = n.get("widgets_values", [])
            assert len(wvals) == len(expected_widgets), (
                f"{wf.name} node {n['id']} ({ntype}) widget count mismatch: "
                f"got {len(wvals)}, expected {len(expected_widgets)} ({[k for k, _ in expected_widgets]})"
            )
            for idx, ((wname, dtype), val) in enumerate(zip(expected_widgets, wvals)):
                if isinstance(dtype, list):
                    assert val in dtype, f"{wf.name} {ntype}.{wname} (idx {idx})={val!r} not in enum {dtype}"
                elif dtype == "BOOLEAN":
                    assert isinstance(val, bool), f"{wf.name} {ntype}.{wname} must be bool, got {val!r}"
                    if wname in ("confirm_adult_character", "confirm_generated_or_cg"):
                        assert val is False, f"{wf.name} {ntype}.{wname} MUST ship as False!"
                elif dtype == "INT":
                    assert isinstance(val, int) and not isinstance(val, bool), f"{wf.name} {ntype}.{wname} must be int, got {val!r}"
                elif dtype == "FLOAT":
                    assert isinstance(val, (int, float)) and not isinstance(val, bool), f"{wf.name} {ntype}.{wname} must be float, got {val!r}"
                elif dtype == "STRING":
                    assert isinstance(val, str), f"{wf.name} {ntype}.{wname} must be str, got {val!r}"

        if wf.name in ("workflow_02_self_refine_v2v.json", "workflow_03_semantic_advisor_d1.json"):
            types = {n["type"] for n in data["nodes"]}
            assert {"NatuPyTrackAndAnalyze", "NatuPyPhysicsWarpV2V", "NatuPyCompositeStage2"}.issubset(types)
            for link in data["links"]:
                _, src_id, _, dst_id, _, _ = link
                if node_by_id[dst_id]["type"] == "PreviewImage":
                    assert node_by_id[src_id]["type"] == "NatuPyCompositeStage2"
