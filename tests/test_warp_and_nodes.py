"""Unit tests for natupy_comfy.warp, ComfyUI node wrappers, and example workflows."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import cv2
import numpy as np

from nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from natupy_comfy.warp import warp_video_self_refine


def _make_landscape_batch(b: int = 8, h: int = 256, w: int = 384) -> np.ndarray:
    """Blue sky + green grass synthetic landscape (zero skin tones -> should auto-skip)."""
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[: h // 2, :, :] = [0.25, 0.55, 0.90]
    img[h // 2 :, :, :] = [0.18, 0.52, 0.22]
    return np.repeat(img[None, ...], b, axis=0)


def _make_hopping_avatar_batch(b: int = 24, h: int = 320, w: int = 384) -> np.ndarray:
    """Synthetic textured side-profile subject hopping at 2 Hz against a neutral gym wall."""
    frames = np.zeros((b, h, w, 3), dtype=np.float32)
    for f in range(b):
        canvas = np.full((h, w, 3), (185, 175, 160), dtype=np.uint8)
        dy = int(round(12.0 * np.sin(2.0 * np.pi * 2.0 * (f / 24.0))))
        # Dark hair + skin face + navy jersey torso + textured white chest stripe so warp is measurable
        cv2.circle(canvas, (175, 85 + dy), 32, (220, 180, 155), -1)  # head
        cv2.rectangle(canvas, (135, 122 + dy), (215, 295 + dy), (35, 45, 95), -1)  # torso
        cv2.ellipse(canvas, (218, 210 + dy), (30, 38), 0, 0, 360, (240, 240, 245), -1)  # bust contour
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
    """Simulate ComfyUI's importlib.util.spec_from_file_location custom_node loader."""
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


def test_comfyui_mappings_and_schema():
    expected = {
        "NatuPySimulate",
        "NatuPyPromptGateAndInject",
        "NatuPyPhysicsWarpV2V",
        "NatuPyMotionPreview",
    }
    assert set(NODE_CLASS_MAPPINGS.keys()) == expected
    assert set(NODE_DISPLAY_NAME_MAPPINGS.keys()) == expected
    for name, cls in NODE_CLASS_MAPPINGS.items():
        spec = cls.INPUT_TYPES()
        assert "required" in spec
        assert hasattr(cls, cls.FUNCTION)
        assert len(cls.RETURN_TYPES) == len(cls.RETURN_NAMES)


def test_warp_passthrough_guards():
    batch = _make_hopping_avatar_batch(b=12)
    # Disabled by upstream prompt gate
    r_off = warp_video_self_refine(batch, confirm_adult_character=True, enable_gate=False)
    assert r_off.applied is False
    assert np.array_equal(r_off.images_rgb, batch)
    assert float(r_off.bust_mask.max()) == 0.0

    # Adult not confirmed
    r_adult = warp_video_self_refine(batch, confirm_adult_character=False, enable_gate=True)
    assert r_adult.applied is False
    assert np.array_equal(r_adult.images_rgb, batch)

    # Landscape batch auto-skips cleanly
    land = _make_landscape_batch(b=8)
    r_land = warp_video_self_refine(land, confirm_adult_character=True, enable_gate=True, roi_mode="auto")
    assert r_land.applied is False
    assert np.array_equal(r_land.images_rgb, land)

    # Empty OpenPose JSON auto-skips cleanly
    empty_pose = json.dumps({"canvas_width": 384, "canvas_height": 320, "people": []})
    r_nopose = warp_video_self_refine(batch, confirm_adult_character=True, pose_keypoints_json=empty_pose)
    assert r_nopose.applied is False


def test_warp_self_refine_preserves_outside_mask_and_scales_with_ml():
    batch = _make_hopping_avatar_batch(b=24)
    pose_side = _sample_openpose_json("side_right")

    r_small = warp_video_self_refine(
        batch,
        fps=24.0,
        volume_ml=100.0,
        condition="sports",
        confirm_adult_character=True,
        pose_keypoints_json=pose_side,
    )
    r_large = warp_video_self_refine(
        batch,
        fps=24.0,
        volume_ml=743.54,
        condition="none",
        confirm_adult_character=True,
        pose_keypoints_json=pose_side,
        render_debug=True,
    )
    assert r_small.applied is True and r_large.applied is True
    assert r_large.telemetry["view_angle"] == "side_right"
    assert r_large.debug_rgb.shape == batch.shape

    # Pixels strictly outside bust_mask must be 100% untouched (prompt/background preservation!)
    outside = r_large.bust_mask == 0.0
    assert outside.sum() > 1000
    assert np.allclose(r_large.images_rgb[outside], batch[outside], atol=1e-5)

    # Larger volume + none support must produce larger pixel displacement inside bust_mask than 100mL sports
    diff_small = float(np.mean(np.abs(r_small.images_rgb - batch)))
    diff_large = float(np.mean(np.abs(r_large.images_rgb - batch)))
    assert diff_large > diff_small > 0.0


def test_warp_front_view_and_still_canvas_via_comfy_nodes():
    node_sim = NODE_CLASS_MAPPINGS["NatuPySimulate"]()
    node_prev = NODE_CLASS_MAPPINGS["NatuPyMotionPreview"]()
    node_warp = NODE_CLASS_MAPPINGS["NatuPyPhysicsWarpV2V"]()

    sim, mjson, summary = node_sim.simulate(400.0, "bra", "jump_rope", 16, 24.0, confirm_adult_character=True)
    assert "400 mL" in summary
    assert json.loads(mjson)["volume_ml"] == 400.0

    prev_img, _, _ = node_prev.render(sim)
    assert prev_img.shape == (1, 540, 960, 3)

    # Front view OpenPose self-refine
    batch = _make_hopping_avatar_batch(b=16)
    out_img, out_mask, _, applied, reason, tel_json = node_warp.warp(
        images=batch,
        volume_ml=534.21,
        condition="none",
        fps=24.0,
        confirm_adult_character=True,
        pose_keypoints_json=_sample_openpose_json("front"),
    )
    assert applied is True
    assert json.loads(tel_json)["view_angle"] == "front"
    assert out_img.shape == batch.shape
    assert out_mask.shape == (16, 320, 384)

    # Still-image canvas mode (B=1)
    still = batch[:1]
    c_img, c_mask, _, c_applied, _, c_tel = node_warp.warp(
        images=still,
        volume_ml=400.0,
        condition="none",
        fps=24.0,
        confirm_adult_character=True,
        motion_override=sim,
        roi_mode="manual",
        view_angle="side_right",
        manual_chest_x=0.56,
        manual_chest_y=0.66,
    )
    assert c_applied is True
    assert c_img.shape == (16, 320, 384, 3)
    assert c_mask.shape == (16, 320, 384)
    assert json.loads(c_tel)["mode"] == "still_image_canvas"


def test_example_workflows_are_valid_comfy_json():
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    wf_files = sorted((repo_root / "examples").glob("*.json"))
    assert len(wf_files) == 2
    built_in = {"PreviewImage", "CLIPTextEncode"}
    for wf in wf_files:
        data = json.loads(wf.read_text(encoding="utf-8"))
        assert "nodes" in data and "links" in data
        for n in data["nodes"]:
            ntype = n["type"]
            assert ntype in NODE_CLASS_MAPPINGS or ntype in built_in, f"Unknown node {ntype} in {wf.name}"
