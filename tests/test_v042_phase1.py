"""Phase 1 tests: streaming CLI, 4K exposure/clipping, render edge polish, ComfyUI workflow E2E, CI."""

from __future__ import annotations

import json
import math
import pathlib
import socket
import threading
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

import nodes as nodes_mod
from natupy_comfy.perception.protocol import (
    AlphaROI,
    normalize_external_person_mask,
    person_matte_from_full_mask,
)
from nodes import NODE_CLASS_MAPPINGS, _mask_to_numpy

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_WORKFLOWS = (
    "workflow_01_gated_prompt_physics.json",
    "workflow_02_self_refine_v2v.json",
    "workflow_03_semantic_advisor_d1.json",
)
_NON_WIDGET_TYPES = frozenset(
    {"IMAGE", "MASK", "NATUPY_TRACK", "NATUPY_MOTION", "NATUPY_ADVICE", "POSE_KEYPOINT"}
)


def _load_workflow(name: str) -> dict[str, Any]:
    return json.loads((_REPO_ROOT / "examples" / name).read_text(encoding="utf-8"))


def _to_np(val: Any) -> np.ndarray:
    if hasattr(val, "detach"):
        return val.detach().cpu().numpy()
    return np.asarray(val)


def _coco17_front_person(
    cx: float = 192.0, cy: float = 190.0, scale: float = 0.85
) -> tuple[np.ndarray, np.ndarray]:
    xy = np.zeros((17, 2), dtype=np.float32)
    cf = np.full(17, 0.92, dtype=np.float32)
    sh_y = cy - 50.0 * scale
    hy = cy + 110.0 * scale
    xy[0] = [cx, cy - 110.0 * scale]
    xy[1] = [cx + 12.0 * scale, cy - 120.0 * scale]
    xy[2] = [cx - 12.0 * scale, cy - 120.0 * scale]
    xy[3] = [cx + 24.0 * scale, cy - 115.0 * scale]
    xy[4] = [cx - 24.0 * scale, cy - 115.0 * scale]
    xy[5] = [cx + 55.0 * scale, sh_y]
    xy[6] = [cx - 55.0 * scale, sh_y]
    xy[7] = [cx + 75.0 * scale, sh_y + 60.0 * scale]
    xy[8] = [cx - 75.0 * scale, sh_y + 60.0 * scale]
    xy[9] = [cx + 80.0 * scale, sh_y + 120.0 * scale]
    xy[10] = [cx - 80.0 * scale, sh_y + 120.0 * scale]
    xy[11] = [cx + 40.0 * scale, hy]
    xy[12] = [cx - 40.0 * scale, hy]
    xy[13] = [cx + 40.0 * scale, hy + 80.0 * scale]
    xy[14] = [cx - 40.0 * scale, hy + 80.0 * scale]
    xy[15] = [cx + 40.0 * scale, hy + 150.0 * scale]
    xy[16] = [cx - 40.0 * scale, hy + 150.0 * scale]
    return xy, cf


def _make_pose_clip(
    n: int = 8, h: int = 384, w: int = 384, hop_amp: float = 12.0
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    frames = np.full((n, h, w, 3), 175, dtype=np.uint8)
    masks = np.zeros((n, h, w), dtype=np.float32)
    poses: list[dict[str, Any]] = []
    yy, xx = np.mgrid[0:h, 0:w]
    for f in range(n):
        dy = hop_amp * math.sin(2.0 * math.pi * 2.0 * (f / 24.0))
        cx, cy = 192.0, 190.0 + dy
        xy, cf = _coco17_front_person(cx=cx, cy=cy, scale=0.85)
        flat: list[float] = []
        for i in range(17):
            flat.extend([float(xy[i, 0]), float(xy[i, 1]), float(cf[i])])
        poses.append(
            {"canvas_width": w, "canvas_height": h, "people": [{"pose_keypoints_2d": flat}]}
        )
        fg = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(fg, (int(round(cx)), int(round(cy - 92))), 29, 1, -1)
        cv2.ellipse(fg, (int(round(cx)), int(round(cy + 25))), (58, 106), 0, 0, 360, 1, -1)
        m = fg > 0
        tex = np.clip(
            140 + 50 * np.sin((xx - cx) * 0.2) * np.cos((yy - cy) * 0.2), 40, 230
        ).astype(np.uint8)
        frames[f][m] = np.stack(
            [tex[m], np.clip(tex[m] // 2 + 40, 0, 255).astype(np.uint8), tex[m]], axis=-1
        )
        masks[f] = fg.astype(np.float32)
    return frames, masks, poses


def _widget_names(cls: Any) -> list[str]:
    spec = cls.INPUT_TYPES()
    names: list[str] = []
    for section in ("required", "optional"):
        for key, val in spec.get(section, {}).items():
            dtype = val[0]
            if isinstance(dtype, str) and dtype in _NON_WIDGET_TYPES:
                continue
            names.append(key)
    return names


def _expected_type(dtype: Any) -> str:
    return "COMBO" if isinstance(dtype, list) else str(dtype)


def _types_match(a: str, b: str) -> bool:
    return a == b or a == "*" or b == "*"


class MiniComfyExecutor:
    """Minimal deterministic ComfyUI graph executor honoring lazy inputs and check_lazy_status."""

    def __init__(
        self,
        workflow: dict[str, Any],
        *,
        overrides: dict[tuple[int, str], Any] | None = None,
        seed_outputs: dict[int, Any] | None = None,
    ) -> None:
        self.nodes = {int(n["id"]): n for n in workflow["nodes"]}
        self.links = {int(link[0]): link for link in workflow["links"]}
        self.overrides = dict(overrides or {})
        self.seed_outputs = dict(seed_outputs or {})
        self.cache: dict[int, tuple[Any, ...]] = {}
        self.executed: list[tuple[int, str]] = []
        self.lazy_calls: list[tuple[int, list[str]]] = []
        self.preview: dict[int, Any] = {}

    def _node_input(self, node: dict[str, Any], name: str) -> dict[str, Any] | None:
        for entry in node.get("inputs", []):
            if entry.get("name") == name:
                return entry
        return None

    def resolve_link(self, link_id: int) -> Any:
        link = self.links[int(link_id)]
        _, src_id, src_slot = link[0], int(link[1]), int(link[2])
        return self.run_node(src_id)[src_slot]

    def _widget_map(self, node: dict[str, Any], cls: Any) -> dict[str, Any]:
        names = _widget_names(cls)
        named = node.get("widgets_values_named") or {}
        vals = node.get("widgets_values") or []
        out: dict[str, Any] = {}
        for idx, name in enumerate(names):
            if name in named:
                out[name] = named[name]
            elif idx < len(vals):
                out[name] = vals[idx]
        return out

    def run_node(self, node_id: int) -> tuple[Any, ...]:
        node_id = int(node_id)
        if node_id in self.cache:
            return self.cache[node_id]
        node = self.nodes[node_id]
        ntype = node["type"]
        if ntype == "Note":
            self.cache[node_id] = ()
            return ()
        if node_id in self.seed_outputs:
            val = self.seed_outputs[node_id]
            out = val if isinstance(val, tuple) else (val,)
            self.cache[node_id] = out
            return out
        if ntype == "Reroute":
            inp = node.get("inputs", [{}])[0]
            if inp.get("link") is not None:
                val = self.resolve_link(int(inp["link"]))
            else:
                val = self.overrides.get((node_id, inp.get("name", "")))
            out = (val,)
            self.cache[node_id] = out
            self.executed.append((node_id, ntype))
            return out
        if ntype == "PreviewImage":
            inp = node.get("inputs", [{}])[0]
            val = self.resolve_link(int(inp["link"])) if inp.get("link") is not None else None
            self.preview[node_id] = val
            self.cache[node_id] = (val,)
            self.executed.append((node_id, ntype))
            return self.cache[node_id]

        cls = NODE_CLASS_MAPPINGS[ntype]
        instance = cls()
        spec = cls.INPUT_TYPES()
        widget_map = self._widget_map(node, cls)
        kwargs: dict[str, Any] = {}
        lazy_links: dict[str, int] = {}

        for section in ("required", "optional"):
            for name, spec_val in spec.get(section, {}).items():
                opts = spec_val[1] if len(spec_val) > 1 and isinstance(spec_val[1], dict) else {}
                is_lazy = bool(opts.get("lazy", False))
                if is_lazy:
                    nin = self._node_input(node, name)
                    if nin is not None and nin.get("link") is not None:
                        lazy_links[name] = int(nin["link"])
                if (node_id, name) in self.overrides:
                    kwargs[name] = self.overrides[(node_id, name)]
                    continue
                nin = self._node_input(node, name)
                link_id = nin.get("link") if nin is not None else None
                if link_id is not None:
                    if is_lazy:
                        link = self.links[int(link_id)]
                        src_id, src_slot = int(link[1]), int(link[2])
                        if src_id in self.cache:
                            kwargs[name] = self.cache[src_id][src_slot]
                        else:
                            kwargs[name] = None
                    else:
                        kwargs[name] = self.resolve_link(int(link_id))
                elif name in widget_map:
                    kwargs[name] = widget_map[name]
                elif is_lazy:
                    kwargs[name] = nodes_mod._UNCONNECTED

        if hasattr(instance, "check_lazy_status"):
            for _ in range(16):
                req = list(instance.check_lazy_status(**kwargs))
                self.lazy_calls.append((node_id, req))
                if not req:
                    break
                progressed = False
                for name in req:
                    if name in lazy_links and kwargs.get(name) is None:
                        kwargs[name] = self.resolve_link(lazy_links[name])
                        progressed = True
                if not progressed:
                    break

        fn = getattr(instance, cls.FUNCTION)
        out = fn(**kwargs)
        if not isinstance(out, tuple):
            out = (out,)
        self.cache[node_id] = out
        self.executed.append((node_id, ntype))
        return out


# ---------------------------------------------------------------------------
# 1. Workflow schema, types, links, and fail-closed safety defaults
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("wf_name", _WORKFLOWS)
def test_workflows_schema_types_links_and_safety_defaults(wf_name: str) -> None:
    wf = _load_workflow(wf_name)
    node_by_id = {int(n["id"]): n for n in wf["nodes"]}
    assert wf["nodes"] and wf["links"]

    for node in wf["nodes"]:
        ntype = node["type"]
        if not ntype.startswith("NatuPy"):
            continue
        assert ntype in NODE_CLASS_MAPPINGS, f"Unknown NatuPy node {ntype} in {wf_name}"
        cls = NODE_CLASS_MAPPINGS[ntype]
        spec = cls.INPUT_TYPES()
        spec_inputs: list[tuple[str, str]] = []
        for section in ("required", "optional"):
            for key, val in spec.get(section, {}).items():
                spec_inputs.append((key, _expected_type(val[0])))
        actual_inputs = [(i["name"], i["type"]) for i in node.get("inputs", [])]
        assert actual_inputs == spec_inputs, (
            f"{wf_name} node {node['id']} ({ntype}) inputs mismatch: {actual_inputs} vs {spec_inputs}"
        )
        spec_outputs = list(zip(cls.RETURN_NAMES, cls.RETURN_TYPES, strict=True))
        actual_outputs = [(o["name"], o["type"]) for o in node.get("outputs", [])]
        assert actual_outputs == spec_outputs, (
            f"{wf_name} node {node['id']} ({ntype}) outputs mismatch: {actual_outputs} vs {spec_outputs}"
        )

        named = node.get("widgets_values_named") or {}
        positional = node.get("widgets_values") or []
        widget_names = _widget_names(cls)
        for safety_key in ("confirm_adult_character", "confirm_generated_or_cg"):
            if safety_key not in widget_names:
                continue
            assert named.get(safety_key) is False, (
                f"{wf_name} node {node['id']} ({ntype}) named {safety_key} must default False"
            )
            idx = widget_names.index(safety_key)
            assert positional[idx] is False, (
                f"{wf_name} node {node['id']} ({ntype}) positional {safety_key} must default False"
            )

    for link in wf["links"]:
        lid, src_id, src_slot, dst_id, dst_slot, ltype = (
            int(link[0]),
            int(link[1]),
            int(link[2]),
            int(link[3]),
            int(link[4]),
            str(link[5]),
        )
        assert src_id in node_by_id and dst_id in node_by_id, f"Bad link node id {link} in {wf_name}"
        src = node_by_id[src_id]
        dst = node_by_id[dst_id]
        src_outputs = src.get("outputs", [])
        dst_inputs = dst.get("inputs", [])
        assert 0 <= src_slot < len(src_outputs), f"Bad src slot in {link} ({wf_name})"
        assert 0 <= dst_slot < len(dst_inputs), f"Bad dst slot in {link} ({wf_name})"
        src_type = str(src_outputs[src_slot]["type"])
        dst_type = str(dst_inputs[dst_slot]["type"])
        assert _types_match(ltype, src_type), f"Link type {ltype} != src {src_type} in {link} ({wf_name})"
        assert _types_match(ltype, dst_type), f"Link type {ltype} != dst {dst_type} in {link} ({wf_name})"
        src_links = src_outputs[src_slot].get("links")
        if src_links is not None:
            assert lid in src_links, f"Link {lid} missing from src output links in {wf_name}"
        assert dst_inputs[dst_slot].get("link") == lid, f"Link {lid} not bound on dst input in {wf_name}"


# ---------------------------------------------------------------------------
# 2. Full offline ComfyUI graph E2E for all 3 workflows
# ---------------------------------------------------------------------------
def test_workflow_01_offline_e2e_gate_and_motion_preview() -> None:
    wf = _load_workflow("workflow_01_gated_prompt_physics.json")
    # Default fail-closed: PromptGate confirm_adult_character=False, Simulate confirm=False.
    ex_default = MiniComfyExecutor(wf)
    from natupy_comfy.physics import _import_natupy

    with pytest.raises(_import_natupy().NotAdultError):
        ex_default.run_node(4)  # NatuPySimulate rejects unconfirmed adult character
    gate_default = ex_default.run_node(1)
    assert gate_default[1] is False  # applied=False

    # Toggle confirm_adult_character=True on both PromptGate (1) and Simulate (2).
    ex = MiniComfyExecutor(
        wf,
        overrides={(1, "confirm_adult_character"): True, (2, "confirm_adult_character"): True},
    )
    prompt, applied, _reason, clause, _metrics = ex.run_node(1)
    assert applied is True and clause and prompt.endswith(clause)
    assert not any(ch.isdigit() for ch in clause), "Visual physics prose must contain zero raw numbers"
    motion_out = ex.run_node(2)
    assert motion_out[0] is not None
    preview_img = ex.run_node(4)[0]
    arr = _to_np(preview_img)
    assert arr.shape == (1, 540, 960, 3)
    assert arr.dtype == np.float32 and bool(np.all(np.isfinite(arr)))


def test_workflow_02_offline_e2e_default_fail_closed_and_enabled_stage2() -> None:
    wf = _load_workflow("workflow_02_self_refine_v2v.json")
    frames_u8, masks, poses = _make_pose_clip()
    batch = frames_u8.astype(np.float32) / np.float32(255.0)

    # Default: both confirm toggles False -> warp check_lazy_status returns [] and Track never runs.
    ex_default = MiniComfyExecutor(wf, seed_outputs={6: batch})
    out_default = ex_default.run_node(5)[0]
    executed_types_default = {t for _, t in ex_default.executed}
    assert "NatuPyTrackAndAnalyze" not in executed_types_default
    warp_out = ex_default.cache[3]
    assert warp_out[3] is False and warp_out[7] is False
    assert warp_out[4].startswith("SKIPPED_")
    comp_out = ex_default.cache[4]
    assert comp_out[1] is False
    assert all(not req for nid, req in ex_default.lazy_calls if nid == 3)
    assert all("track" not in req for nid, req in ex_default.lazy_calls if nid == 3)
    assert np.allclose(_to_np(out_default), batch)

    # Enabled path: PromptGate -> TrackAndAnalyze -> PhysicsWarpV2V -> CompositeStage2 (unconnected lazy stage2).
    overrides = {
        (1, "confirm_adult_character"): True,
        (3, "confirm_adult_character"): True,
        (3, "confirm_generated_or_cg"): True,
        (2, "pose_keypoints"): poses,
        (2, "person_mask"): masks,
        (3, "pose_keypoints"): poses,
        (3, "person_mask"): masks,
    }
    ex = MiniComfyExecutor(wf, overrides=overrides, seed_outputs={6: batch})
    out_enabled = ex.run_node(5)[0]
    executed_types = [t for _, t in ex.executed]
    assert "NatuPyTrackAndAnalyze" in executed_types
    assert "NatuPyPhysicsWarpV2V" in executed_types
    assert "NatuPyCompositeStage2" in executed_types
    gate_out = ex.cache[1]
    assert gate_out[1] is True and "applied" not in gate_out[3].lower()
    warp_enabled = ex.cache[3]
    assert warp_enabled[3] is True
    assert warp_enabled[7] is False
    comp_enabled = ex.cache[4]
    assert comp_enabled[1] is False
    assert all("stage2_images" not in req for nid, req in ex.lazy_calls if nid == 4)
    arr_enabled = _to_np(out_enabled)
    assert arr_enabled.shape == batch.shape
    assert arr_enabled.dtype == np.float32 and bool(np.all(np.isfinite(arr_enabled)))

    # Connected Stage-2 repair with needs_stage2=True and boundary color matching.
    base_np = _to_np(warp_enabled[0])
    mask_np = _to_np(warp_enabled[1])
    stage2 = np.clip(base_np * np.float32(0.65) + np.float32(0.15), 0.0, 1.0)
    ex_s2 = MiniComfyExecutor(
        wf,
        overrides={**overrides, (4, "stage2_images"): stage2, (4, "needs_stage2"): True},
        seed_outputs={6: batch},
    )
    out_s2, used_s2 = ex_s2.run_node(4)
    assert used_s2 is True
    out_s2_np = _to_np(out_s2)
    assert out_s2_np.shape == base_np.shape and bool(np.all(np.isfinite(out_s2_np)))
    outside = ~(mask_np > np.float32(0.0))
    assert outside.any()
    outside_diff = np.abs(out_s2_np - base_np)[outside]
    assert float(outside_diff.max()) == 0.0
    inside = mask_np > np.float32(0.0)
    assert inside.any()
    assert float(np.abs(out_s2_np - base_np)[inside].max()) > 0.0


class _AdvisorMockServer:
    def __init__(self) -> None:
        self.answers: dict[str, Any] = {}
        self.paths: list[str] = []
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                parent.paths.append(self.path)
                body = json.dumps({"answers": parent.answers}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: Any) -> None:
                return

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self._srv.server_address[1]}"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def start(self) -> _AdvisorMockServer:
        self._thread.start()
        return self

    def set_sysone(self, *, minor: float = 0.01, garment: str = "bra") -> None:
        self.answers = {
            "rigid_armor_or_heavy_coat": {"noul": 0.02},
            "non_living_subject": {"noul": 0.02},
            "resting_contact_occlusion": {"noul": 0.02},
            "possible_under_18": {"noul": float(minor)},
            "garment_support": {"choice": garment},
        }

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()


def _closed_loopback_url() -> str:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return f"http://127.0.0.1:{port}"


def test_workflow_03_offline_e2e_advisor_veto_and_unavailable_safety() -> None:
    wf = _load_workflow("workflow_03_semantic_advisor_d1.json")
    frames_u8, masks, poses = _make_pose_clip()
    batch = frames_u8.astype(np.float32) / np.float32(255.0)

    server = _AdvisorMockServer().start()
    try:
        server.set_sysone(minor=0.90, garment="bra")
        overrides = {
            (2, "base_url"): server.url,
            (3, "confirm_adult_character"): True,
            (3, "confirm_generated_or_cg"): True,
            (1, "pose_keypoints"): poses,
            (1, "person_mask"): masks,
            (3, "pose_keypoints"): poses,
            (3, "person_mask"): masks,
        }
        ex = MiniComfyExecutor(wf, overrides=overrides, seed_outputs={6: batch})
        out = ex.run_node(5)[0]
        executed_types = [t for _, t in ex.executed]
        assert "NatuPyTrackAndAnalyze" in executed_types
        assert "NatuPySemanticAdvisor" in executed_types
        assert "NatuPyPhysicsWarpV2V" in executed_types
        assert "NatuPyCompositeStage2" in executed_types
        assert any(p == "/v1/systemone" for p in server.paths)
        advice_out = ex.cache[2]
        assert advice_out[0].allow is False
        assert "ADVISOR_SAFETY_VETO" in advice_out[0].veto_reason
        warp_out = ex.cache[3]
        assert warp_out[3] is False
        assert "SKIPPED_BY_ADVISOR" in warp_out[4]
        assert warp_out[7] is False
        # Advisor monotonic veto short-circuits check_lazy_status on the second call.
        warp_lazy_calls = [req for nid, req in ex.lazy_calls if nid == 3]
        assert warp_lazy_calls and warp_lazy_calls[-1] == []
        comp_out = ex.cache[4]
        assert comp_out[1] is False
        assert np.allclose(_to_np(out), batch)

        # safety_strict threshold: minor=0.15 allows non-strict but vetoes strict.
        server.set_sysone(minor=0.15, garment="bra")
        node = NODE_CLASS_MAPPINGS["NatuPySemanticAdvisor"]()
        small_frames = np.full((4, 64, 64, 3), 0.5, dtype=np.float32)
        adv_nonstrict, _ = node.advise(
            small_frames,
            server.url,
            "d1-2B",
            "systemone",
            track=None,
            prompt="Adult woman jumping rope.",
            enabled=True,
            timeout_s=2.0,
            on_unavailable="use_rules",
            safety_strict=False,
        )
        assert adv_nonstrict.allow is True
        adv_strict, _ = node.advise(
            small_frames,
            server.url,
            "d1-2B",
            "systemone",
            track=None,
            prompt="Adult woman jumping rope.",
            enabled=True,
            timeout_s=2.0,
            on_unavailable="use_rules",
            safety_strict=True,
        )
        assert adv_strict.allow is False
        assert "ADVISOR_SAFETY_VETO" in adv_strict.veto_reason
    finally:
        server.close()

    # Unavailable loopback endpoint: use_rules keeps rules; skip/strict fail closed.
    dead_url = _closed_loopback_url()
    node = NODE_CLASS_MAPPINGS["NatuPySemanticAdvisor"]()
    small_frames = np.full((4, 64, 64, 3), 0.5, dtype=np.float32)
    adv_rules, _ = node.advise(
        small_frames,
        dead_url,
        "d1-2B",
        "systemone",
        track=None,
        prompt="Adult woman jumping rope.",
        enabled=True,
        timeout_s=0.5,
        on_unavailable="use_rules",
        safety_strict=False,
    )
    assert adv_rules.allow is True
    assert adv_rules.status.startswith("UNAVAILABLE_USE_RULES")

    adv_skip, _ = node.advise(
        small_frames,
        dead_url,
        "d1-2B",
        "systemone",
        track=None,
        prompt="Adult woman jumping rope.",
        enabled=True,
        timeout_s=0.5,
        on_unavailable="skip",
        safety_strict=False,
    )
    assert adv_skip.allow is False
    assert adv_skip.status.startswith("UNAVAILABLE_SKIP")
    assert "ADVISOR_UNAVAILABLE_FAIL_CLOSED" in adv_skip.veto_reason

    adv_strict_unavail, _ = node.advise(
        small_frames,
        dead_url,
        "d1-2B",
        "systemone",
        track=None,
        prompt="Adult woman jumping rope.",
        enabled=True,
        timeout_s=0.5,
        on_unavailable="use_rules",
        safety_strict=True,
    )
    assert adv_strict_unavail.allow is False
    assert adv_strict_unavail.status.startswith("UNAVAILABLE_SKIP")
    assert adv_strict_unavail.safety_strict is True


# ---------------------------------------------------------------------------
# 3. ProgressBar updates and ComfyUI interrupt hook E2E
# ---------------------------------------------------------------------------
class _InterruptProcessingException(Exception):
    pass


class _FakeProgressBar:
    instances: list[_FakeProgressBar] = []

    def __init__(self, total: int) -> None:
        self.total = int(total)
        self.updates: list[int] = []
        _FakeProgressBar.instances.append(self)

    def update(self, value: int = 1) -> None:
        self.updates.append(int(value))


def test_progressbar_and_interrupt_hook_abort_all_nodes(monkeypatch: pytest.MonkeyPatch) -> None:
    frames = np.full((1, 32, 32, 3), 0.5, dtype=np.float32)
    mask = np.ones((1, 32, 32), dtype=np.float32)

    calls: list[str] = [
        (
            "NatuPyTrackAndAnalyze",
            lambda: NODE_CLASS_MAPPINGS["NatuPyTrackAndAnalyze"]().analyze(
                np.full((1, 32, 32, 3), 128, dtype=np.uint8), fps=24.0
            ),
        ),
        (
            "NatuPyPhysicsWarpV2V",
            lambda: NODE_CLASS_MAPPINGS["NatuPyPhysicsWarpV2V"]().warp(
                frames, 400.0, "bra", 24.0, True, True
            ),
        ),
        (
            "NatuPyPromptGateAndInject",
            lambda: NODE_CLASS_MAPPINGS["NatuPyPromptGateAndInject"]().process_prompt(
                "Adult woman jumping rope.", 400.0, "bra", "jump_rope", True
            ),
        ),
        (
            "NatuPySemanticAdvisor",
            lambda: NODE_CLASS_MAPPINGS["NatuPySemanticAdvisor"]().advise(
                np.full((4, 32, 32, 3), 0.5, dtype=np.float32),
                "http://127.0.0.1:1",
                "d1-2B",
                "systemone",
                enabled=True,
                timeout_s=0.5,
            ),
        ),
        (
            "NatuPyCompositeStage2",
            lambda: NODE_CLASS_MAPPINGS["NatuPyCompositeStage2"]().composite(
                frames, mask, True, stage2_images=frames * np.float32(0.5)
            ),
        ),
    ]

    for node_name, fn in calls:
        _FakeProgressBar.instances.clear()
        state = {"calls": 0}

        def _throw(state: dict[str, int] = state) -> None:
            state["calls"] += 1
            if state["calls"] >= 2:
                raise _InterruptProcessingException()

        monkeypatch.setattr(nodes_mod, "_comfy_utils", SimpleNamespace(ProgressBar=_FakeProgressBar))
        monkeypatch.setattr(
            nodes_mod,
            "_comfy_mm",
            SimpleNamespace(throw_exception_if_processing_interrupted=_throw),
        )
        with pytest.raises(_InterruptProcessingException):
            fn()
        assert _FakeProgressBar.instances, f"{node_name} did not create a ProgressBar"
        assert any(p.updates for p in _FakeProgressBar.instances), (
            f"{node_name} did not update progress before interrupt"
        )
        assert state["calls"] == 2, f"{node_name} did not honor interrupt hook"


# ---------------------------------------------------------------------------
# 4. Zero-RuntimeWarning cast regression tests
# ---------------------------------------------------------------------------
def test_safe_float32_casts_emit_zero_runtime_warnings_and_preserve_non_finite() -> None:
    vals = np.array(
        [[1e300, -1e300, np.nan, np.inf, -np.inf, 0.5]], dtype=np.float64
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        out_mask = _mask_to_numpy(vals)
        assert out_mask is not None and out_mask.dtype == np.float32
        assert np.isposinf(out_mask[0, 0]) and np.isneginf(out_mask[0, 1])
        assert np.isnan(out_mask[0, 2])
        assert np.isposinf(out_mask[0, 3]) and np.isneginf(out_mask[0, 4])
        assert float(out_mask[0, 5]) == 0.5

        roi = AlphaROI(0, 0, 6, 1, vals)
        assert roi.mask_f32.dtype == np.float32
        assert np.isposinf(roi.mask_f32[0, 0]) and np.isneginf(roi.mask_f32[0, 1])
        assert np.isnan(roi.mask_f32[0, 2])

        full = np.full((32, 32), 0.5, dtype=np.float64)
        full[10, 10] = 1e300
        full[11, 11] = -1e300
        full[12, 12] = np.nan
        roi_full = person_matte_from_full_mask(
            full, (0.0, 0.0, 32.0, 32.0), preserve_native_res=True
        )
        assert roi_full is not None
        assert bool(np.any(~np.isfinite(roi_full.mask_f32)))
        assert np.isposinf(roi_full.mask_f32[10, 10])
        assert np.isneginf(roi_full.mask_f32[11, 11])
        assert np.isnan(roi_full.mask_f32[12, 12])

        norm = normalize_external_person_mask(vals.reshape(1, 2, 3), 1, 2, 3)
        assert norm is not None and norm.dtype == np.float32
        assert np.isposinf(norm[0, 0, 0]) and np.isneginf(norm[0, 0, 1])
        assert np.isnan(norm[0, 0, 2])
        assert np.isposinf(norm[0, 1, 0]) and np.isneginf(norm[0, 1, 1])
        assert float(norm[0, 1, 2]) == 0.5

        huge_f32 = np.full((1, 32, 32), np.float32(3e38), dtype=np.float32)
        clipped = normalize_external_person_mask(huge_f32, 1, 64, 64)
        assert clipped is not None
        assert bool(np.all(np.isfinite(clipped)))
        assert float(clipped.min()) == 1.0 and float(clipped.max()) == 1.0


# ---------------------------------------------------------------------------
# 5. CI workflow YAML sanity
# ---------------------------------------------------------------------------
def test_ci_workflow_yaml_contains_required_gates() -> None:
    ci_path = _REPO_ROOT / ".github" / "workflows" / "ci.yml"
    text = ci_path.read_text(encoding="utf-8")
    assert "name: CI" in text
    assert "permissions:" in text and "contents: read" in text
    assert "concurrency:" in text
    assert "3.10" in text and "3.12" in text
    assert "pytest -q -W error::RuntimeWarning" in text
    assert "tests/test_v041_opt_and_accuracy.py" in text
    assert "benchmarks/natupy_bench.py --suite fast" in text


# ---------------------------------------------------------------------------
# 6. Lane A: Streaming CLI, ShotCutAccumulator, _U8AlphaROI, retry & gate safety
# ---------------------------------------------------------------------------
def _write_mp4_u8(path: pathlib.Path, frames_rgb: np.ndarray, fps: float = 24.0) -> None:
    b, h, w, _ = frames_rgb.shape
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    assert writer.isOpened(), f"Failed to open VideoWriter for {path}"
    try:
        for i in range(b):
            writer.write(cv2.cvtColor(frames_rgb[i], cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def _read_mp4_u8(path: pathlib.Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened(), f"Failed to open {path}"
    out: list[np.ndarray] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            out.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    return np.stack(out, axis=0)


def test_shot_cut_accumulator_bit_exact_parity() -> None:
    from natupy_comfy.temporal.shots import ShotCutAccumulator, detect_shot_cuts

    rng = np.random.default_rng(202604)
    shot1 = np.full((12, 96, 128, 3), [40, 110, 190], dtype=np.uint8)
    for t in range(12):
        cv2.circle(shot1[t], (32 + t * 3, 48), 14, (220, 180, 90), -1)
    shot2 = rng.integers(0, 256, size=(10, 96, 128, 3), dtype=np.uint8)
    shot3 = np.full((11, 96, 128, 3), [210, 50, 70], dtype=np.uint8)
    for t in range(11):
        cv2.rectangle(shot3[t], (20 + t * 2, 20), (80 + t * 2, 75), (30, 230, 180), -1)
    clip = np.concatenate([shot1, shot2, shot3], axis=0)

    ref_bounds = detect_shot_cuts(clip)
    acc = ShotCutAccumulator()
    for t in range(clip.shape[0]):
        acc.add_frame(clip[t])
    stream_bounds = acc.finalize()
    assert stream_bounds == ref_bounds
    assert len(stream_bounds) >= 2


def test_u8_alpha_roi_compact_memory_and_interface() -> None:
    from natupy_comfy.temporal.pipeline import _U8AlphaROI, compact_alpha_roi_u8

    mask_f32 = np.linspace(0.0, 1.0, 128 * 96, dtype=np.float32).reshape(128, 96)
    roi_int = AlphaROI(10, 20, 106, 148, mask_f32, is_external=False)
    comp = compact_alpha_roi_u8(roi_int)
    assert isinstance(comp, _U8AlphaROI)
    assert comp.mask_u8.nbytes * 4 == mask_f32.nbytes
    assert float(np.max(np.abs(comp.mask_f32 - mask_f32))) <= (0.5 / 255.0) + 1e-6
    sh = comp.shifted(5, -3)
    assert (sh.x0, sh.y0, sh.x1, sh.y1) == (15, 17, 111, 145)
    assert sh.is_external is False

    # External and non-finite mattes must remain untouched AlphaROI instances.
    roi_ext = AlphaROI(0, 0, 96, 128, mask_f32, is_external=True)
    assert compact_alpha_roi_u8(roi_ext) is roi_ext
    bad = mask_f32.copy()
    bad[0, 0] = np.nan
    roi_bad = AlphaROI(0, 0, 96, 128, bad, is_external=False)
    assert compact_alpha_roi_u8(roi_bad) is roi_bad


def test_cli_mask_video_is_singleton_exact(tmp_path: pathlib.Path) -> None:
    from natupy_comfy import cli

    m1 = tmp_path / "mask_1f.mp4"
    m2 = tmp_path / "mask_2f.mp4"
    _write_mp4_u8(m1, np.full((1, 64, 64, 3), 255, dtype=np.uint8))
    _write_mp4_u8(m2, np.full((2, 64, 64, 3), 255, dtype=np.uint8))
    assert cli._mask_video_is_singleton(m1) is True
    assert cli._mask_video_is_singleton(m2) is False


def test_cli_streaming_parity_options_and_retry_safety(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from natupy_comfy import cli
    from natupy_comfy.warp import warp_video_self_refine

    frames_u8, masks_f32, poses = _make_pose_clip(n=10, h=384, w=384, hop_amp=14.0)
    in_mp4 = tmp_path / "clip.mp4"
    mask_mp4 = tmp_path / "person_mask.mp4"
    pose_path = tmp_path / "pose.json"
    _write_mp4_u8(in_mp4, frames_u8, fps=24.0)
    mask_rgb = np.repeat((masks_f32 * 255.0).astype(np.uint8)[..., None], 3, axis=-1)
    _write_mp4_u8(mask_mp4, mask_rgb, fps=24.0)
    pose_path.write_text(json.dumps(poses), encoding="utf-8")

    # 1. Inspect mode via streaming path
    inspect_json = tmp_path / "inspect.json"
    rc_ins = cli.main(
        [
            str(in_mp4),
            "--inspect",
            "--pose-json",
            str(pose_path),
            "--person-mask",
            str(mask_mp4),
            "--json-out",
            str(inspect_json),
        ]
    )
    assert rc_ins == 0
    ins_data = json.loads(inspect_json.read_text(encoding="utf-8"))
    assert ins_data["mode"] == "inspect" and ins_data["frames"] == 10
    assert ins_data["has_eligible_subject"] is True

    # 2. Full warp with -o, --debug-out, --mask-out, --guide-out, --json-out
    out_mp4 = tmp_path / "out.mp4"
    dbg_mp4 = tmp_path / "dbg.mp4"
    msk_mp4 = tmp_path / "msk.mp4"
    gui_mp4 = tmp_path / "gui.mp4"
    out_json = tmp_path / "warp.json"
    rc = cli.main(
        [
            str(in_mp4),
            "-o",
            str(out_mp4),
            "--debug-out",
            str(dbg_mp4),
            "--mask-out",
            str(msk_mp4),
            "--guide-out",
            str(gui_mp4),
            "--json-out",
            str(out_json),
            "--pose-json",
            str(pose_path),
            "--person-mask",
            str(mask_mp4),
            "--volume",
            "534.21",
            "--condition",
            "none",
            "--confirm-adult",
            "--confirm-cg",
            "--no-audio",
        ]
    )
    assert rc == 0
    res_data = json.loads(out_json.read_text(encoding="utf-8"))
    assert res_data["applied"] is True
    assert res_data["outside_mask_checked"] is True
    assert res_data["outside_mask_max_diff"] == 0.0
    assert float(res_data["telemetry"]["min_det_j"]) >= 0.20
    assert _read_mp4_u8(out_mp4).shape == (10, 384, 384, 3)
    assert _read_mp4_u8(dbg_mp4).shape == (10, 384, 384, 3)
    assert _read_mp4_u8(msk_mp4).shape == (10, 384, 384, 3)
    assert _read_mp4_u8(gui_mp4).shape[0] == 10

    # Compare streaming telemetry against direct in-memory warp on the exact decoded MP4 frames.
    dec_frames = _read_mp4_u8(in_mp4)
    dec_masks = _read_mp4_u8(mask_mp4)[..., 0]
    ref_res = warp_video_self_refine(
        dec_frames,
        fps=24.0,
        volume_ml=534.21,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints_json=pose_path.read_text(encoding="utf-8"),
        person_mask=dec_masks,
        compact_output=True,
        compute_latent_mask=False,
        return_bust_mask=True,
    )
    assert ref_res.applied is True
    assert abs(float(res_data["telemetry"]["min_det_j"]) - float(ref_res.telemetry["min_det_j"])) <= 1e-3
    assert (
        abs(
            float(res_data["telemetry"]["effective_disp_px"])
            - float(ref_res.telemetry["effective_disp_px"])
        )
        <= 0.1
    )

    # 3. Retry fallback safety: force ffmpeg Popen to fail mid-stream so _write_video_stream_atomic
    #    retries and falls back to OpenCV mp4v -> fresh generator must still emit all 10 frames!
    attempts = {"n": 0}

    class _FailStdin:
        def write(self, _buf: bytes) -> int:
            raise BrokenPipeError("simulated ffmpeg failure")

        def flush(self) -> None:
            return

        def close(self) -> None:
            return

    class _FailStderr:
        def read(self, _n: int = -1) -> bytes:
            return b""

        def close(self) -> None:
            return

    class _FailPopen:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            attempts["n"] += 1
            self.stdin = _FailStdin()
            self.stderr = _FailStderr()
            self.pid = -1

        def poll(self) -> int:
            return 1

        def wait(self, timeout: float | None = None) -> int:
            return 1

    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None)
    monkeypatch.setattr(cli.subprocess, "Popen", _FailPopen)

    retry_mp4 = tmp_path / "retry_fallback.mp4"
    retry_json = tmp_path / "retry.json"
    rc_retry = cli.main(
        [
            str(in_mp4),
            "-o",
            str(retry_mp4),
            "--json-out",
            str(retry_json),
            "--pose-json",
            str(pose_path),
            "--person-mask",
            str(mask_mp4),
            "--volume",
            "534.21",
            "--condition",
            "none",
            "--confirm-adult",
            "--confirm-cg",
        ]
    )
    assert rc_retry == 0
    assert attempts["n"] >= 2, "Expected multiple ffmpeg attempts before OpenCV fallback"
    retry_data = json.loads(retry_json.read_text(encoding="utf-8"))
    assert retry_data["applied"] is True
    assert retry_data["outputs"]["video"]["encoder"] == "opencv_mp4v"
    assert _read_mp4_u8(retry_mp4).shape == (10, 384, 384, 3)


def test_cli_streaming_fail_closed_gate_skips_pass1_tracker(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from natupy_comfy import cli

    in_mp4 = tmp_path / "gate_in.mp4"
    out_mp4 = tmp_path / "gate_out.mp4"
    out_json = tmp_path / "gate_out.json"
    _write_mp4_u8(in_mp4, np.full((6, 64, 64, 3), 120, dtype=np.uint8))

    def _forbid_track(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Pass 1 tracker must NOT run when safety gate fails closed!")

    monkeypatch.setattr(cli, "analyze_video_track_streaming", _forbid_track)
    rc = cli.main([str(in_mp4), "-o", str(out_mp4), "--json-out", str(out_json), "--no-audio"])
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["applied"] is False
    assert data["outside_mask_max_diff"] == 0.0
    assert _read_mp4_u8(out_mp4).shape == (6, 64, 64, 3)


# ---------------------------------------------------------------------------
# 7. Lane B: 4K pre-pass memory/parity, clipping-aware exp_std, render polish
# ---------------------------------------------------------------------------
def test_4k_exposure_prepass_tracemalloc_and_parity() -> None:
    import tracemalloc
    from natupy_comfy.warp.clean_plate import _ellipse_kernel, _estimate_order_independent_frame_gains

    h, w, n = 2160, 3840, 6
    yy = np.linspace(0.25, 0.75, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.20, 0.70, w, dtype=np.float32)[None, :]
    base_u8 = np.empty((h, w, 3), dtype=np.uint8)
    base_u8[..., 0] = np.clip(np.rint((0.40 * yy + 0.30 * xx + 0.15) * 255.0), 0, 255).astype(np.uint8)
    base_u8[..., 1] = np.clip(np.rint((0.30 * yy + 0.45 * xx + 0.10) * 255.0), 0, 255).astype(np.uint8)
    base_u8[..., 2] = np.clip(np.rint((0.50 * yy + 0.20 * xx + 0.12) * 255.0), 0, 255).astype(np.uint8)

    scales = [1.0, 1.0, 1.0, 1.15, 1.15, 1.0]
    frames = np.empty((n, h, w, 3), dtype=np.uint8)
    mattes: list[AlphaROI] = []
    m_patch = np.ones((64, 64), dtype=np.float32)
    for i, sc in enumerate(scales):
        frames[i] = np.clip(np.rint(base_u8.astype(np.float32) * sc), 0, 255).astype(np.uint8)
        cx = 1200 + i * 240
        mattes.append(AlphaROI(cx, 700, cx + 220, 1400, m_patch))

    dil_k = 25
    dil_kernel = _ellipse_kernel(dil_k)
    dil_pad = (dil_k // 2) + 2
    usable = list(range(n))

    for label, cdx_arr, cdy_arr in (
        ("static", np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)),
        (
            "moving",
            np.array([0.0, 1.35, -0.75, 2.25, -1.40, 0.60], dtype=np.float32),
            np.array([0.0, -0.65, 1.15, -0.85, 0.90, -0.40], dtype=np.float32),
        ),
    ):
        tracemalloc.start()
        try:
            gains = _estimate_order_independent_frame_gains(
                frames, mattes, usable, cdx_arr, cdy_arr, 0, 0, h, w, h, w, dil_kernel, dil_pad, True
            )
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        peak_mib = peak / (1024.0 * 1024.0)
        assert peak_mib < 45.0, f"4K {label} pre-pass peak {peak_mib:.1f} MiB exceeded 45 MiB budget"
        for i, sc in enumerate(scales):
            expected = 1.0 / sc
            assert abs(gains[i] - expected) <= 0.02, f"4K {label} frame {i}: gain={gains[i]} vs {expected}"

        # Permutation invariance check
        perm = [3, 0, 5, 2, 4, 1]
        gains_perm = _estimate_order_independent_frame_gains(
            frames[perm],
            [mattes[p] for p in perm],
            usable,
            cdx_arr[perm],
            cdy_arr[perm],
            0,
            0,
            h,
            w,
            h,
            w,
            dil_kernel,
            dil_pad,
            True,
        )
        for new_i, old_i in enumerate(perm):
            assert abs(gains_perm[new_i] - gains[old_i]) <= 1e-6, f"4K {label} permutation mismatch"


@pytest.mark.parametrize("hw", [(96, 128), (320, 420)])
def test_clipping_aware_exp_std_near_saturation_highlights_and_static_control(hw: tuple[int, int]) -> None:
    from natupy_comfy.warp.clean_plate import _ellipse_kernel, _estimate_order_independent_frame_gains

    h, w = hw
    n = 12
    rng = np.random.default_rng(7711)
    # Scene A: global +12% fade on 5/12 frames with near-saturation (0.965) highlights + light noise.
    base = np.full((h, w, 3), 0.48, dtype=np.float32)
    base[: h // 3, :, :] = 0.965  # near-saturation highlight band (clips to 1.0 on +12% frames!)
    scales = [1.0] * 7 + [1.12] * 5
    frames_a = np.empty((n, h, w, 3), dtype=np.float32)
    for i, sc in enumerate(scales):
        noise = rng.normal(0.0, 0.008, size=(h, w, 3)).astype(np.float32)
        frames_a[i] = np.clip(base * sc + noise, 0.0, 1.0)

    mattes = [AlphaROI(0, 0, 4, 4, np.ones((4, 4), dtype=np.float32)) for _ in range(n)]
    cdx = np.zeros(n, dtype=np.float32)
    cdy = np.zeros(n, dtype=np.float32)
    dil_kernel = _ellipse_kernel(5)
    gains_a = _estimate_order_independent_frame_gains(
        frames_a, mattes, list(range(n)), cdx, cdy, 0, 0, h, w, h, w, dil_kernel, 4, False
    )
    for i in range(7, n):
        assert abs(gains_a[i] - (1.0 / 1.12)) < 0.025, (
            f"hw={hw}: clipping highlight falsely rejected true +12% gain: {gains_a[i]}"
        )

    # Scene B: genuinely constant static 0.965 control strip (unchanged across all 12 frames)
    # MUST still reject the gain to protect static control regions!
    frames_b = frames_a.copy()
    strip_w = max(8, w // 12)
    frames_b[:, :, w - strip_w :, :] = 0.965
    gains_b = _estimate_order_independent_frame_gains(
        frames_b, mattes, list(range(n)), cdx, cdy, 0, 0, h, w, h, w, dil_kernel, 4, False
    )
    for i in range(7, n):
        assert abs(gains_b[i] - 1.0) < 1e-6, (
            f"hw={hw}: genuinely static 0.965 control strip failed to reject gain: {gains_b[i]}"
        )


def test_smooth_decontamination_fallback_ramp_continuity_and_symmetry() -> None:
    from natupy_comfy.warp.clean_plate import ShotCleanPlate
    from natupy_comfy.warp.render import _finalize_and_remap_roi

    h, w = 48, 256
    bg_col = np.array([0.15, 0.25, 0.85], dtype=np.float32)
    fg_col = np.array([0.92, 0.32, 0.12], dtype=np.float32)
    # Build horizontal alpha ramp covering w_den_raw in [0.005, 0.06]
    alpha_row = np.linspace(0.005, 0.06, w, dtype=np.float32)
    alpha = np.broadcast_to(alpha_row[None, :], (h, w)).copy()
    alpha[:, :24] = 0.0  # pure exterior background for Tier-2
    alpha[:, -24:] = 1.0  # solid FG anchor
    img = (alpha[..., None] * fg_col + (1.0 - alpha[..., None]) * bg_col).astype(np.float32)

    dx = np.zeros((h, w), dtype=np.float32)
    dy = np.zeros((h, w), dtype=np.float32)
    dx[8:-8, 32:-32] = 0.6  # gentle sub-pixel move so motion_gate = 1.0 & w_den_raw stays smooth
    chest = np.ones((h, w), dtype=np.float32)
    latent = np.zeros((0, 0), dtype=np.float32)
    matte = AlphaROI(0, 0, w, h, alpha)

    plate_full = ShotCleanPlate(
        x0=0,
        y0=0,
        x1=w,
        y1=h,
        bg_rgb_f32=np.broadcast_to(bg_col, (h, w, 3)).copy(),
        valid_mask=np.ones((h, w), dtype=bool),
        cam_cum_dx=np.zeros(1, dtype=np.float32),
        cam_cum_dy=np.zeros(1, dtype=np.float32),
    )
    out_all = img.copy()
    _finalize_and_remap_roi(
        img,
        out_all,
        0,
        0,
        w,
        h,
        dx,
        dy,
        chest,
        latent,
        None,
        has_external_matte=False,
        compositor_matte=matte,
        shot_clean_plate=plate_full,
        shot_local_t=0,
        compute_latent_mask=False,
    )
    # Adjacent pixels across the fallback transition (w_den_raw ~ 0.015..0.025) must vary smoothly (< 1/255 step).
    mid_row = out_all[h // 2, 40:180]
    max_step = float(np.max(np.abs(np.diff(mid_row, axis=0))))
    assert max_step < (1.0 / 255.0), f"Discontinuity in smooth decontamination ramp: max_step={max_step * 255:.2f}/255"

    # Dual-path symmetry check: where valid_mask is True on the active strip (dec_eff = 1.0),
    # partial plate (1 invalid border pixel so all_plate_eff=False) must match full plate!
    valid_partial = np.ones((h, w), dtype=bool)
    valid_partial[0, 0] = False
    plate_partial = ShotCleanPlate(
        x0=0,
        y0=0,
        x1=w,
        y1=h,
        bg_rgb_f32=np.broadcast_to(bg_col, (h, w, 3)).copy(),
        valid_mask=valid_partial,
        cam_cum_dx=np.zeros(1, dtype=np.float32),
        cam_cum_dy=np.zeros(1, dtype=np.float32),
    )
    out_dual = img.copy()
    _finalize_and_remap_roi(
        img,
        out_dual,
        0,
        0,
        w,
        h,
        dx,
        dy,
        chest,
        latent,
        None,
        has_external_matte=False,
        compositor_matte=matte,
        shot_clean_plate=plate_partial,
        shot_local_t=0,
        compute_latent_mask=False,
    )
    diff_sym = float(np.max(np.abs(out_dual[12:-12, 40:180] - out_all[12:-12, 40:180])))
    assert diff_sym < 1e-4, f"Dual-path vs full-plate ramp asymmetry: diff={diff_sym}"


def test_interior_holes_outside_dec_mask_exact_unmasked_parity() -> None:
    from natupy_comfy.warp.render import _decontaminate_premul_fg, _finalize_and_remap_roi

    h, w = 96, 96
    rng = np.random.default_rng(9042)
    bg = rng.uniform(0.1, 0.4, size=(h, w, 3)).astype(np.float32)
    fg = rng.uniform(0.6, 0.95, size=(h, w, 3)).astype(np.float32)

    alpha = np.zeros((h, w), dtype=np.float32)
    # Large semi-transparent halo region with an interior occluded patch whose motion is tangential
    # (a1 == a0 -> dec_eff_pre == 0), creating an interior_hole with a1 < 0.999 & ~vacated outside dec_mask_roi.
    alpha[18:78, 18:78] = 0.72
    alpha[28:68, 28:68] = 0.85
    img = (alpha[..., None] * fg + (1.0 - alpha[..., None]) * bg).astype(np.float32)

    occ = np.zeros((h, w), dtype=np.float32)
    occ[36:56, 36:56] = 1.0  # occluder covers source of displaced interior region

    # Pure horizontal shift inside uniform-alpha interior -> a1 == a0 (dec_mask_roi is False at hole!)
    dx = np.zeros((h, w), dtype=np.float32)
    dy = np.zeros((h, w), dtype=np.float32)
    dx[32:64, 32:64] = 10.0  # pulls from occluded [36:56, 36:56] into [36:56, 46:66] -> interior_holes!

    chest = np.ones((h, w), dtype=np.float32)
    latent = np.zeros((0, 0), dtype=np.float32)
    matte = AlphaROI(0, 0, w, h, alpha)

    # Actual optimized dual-path render (uses active_src_mask with need_hole_bg)
    out_opt = img.copy()
    _finalize_and_remap_roi(
        img,
        out_opt,
        0,
        0,
        w,
        h,
        dx,
        dy,
        chest,
        latent,
        occ,
        has_external_matte=True,
        compositor_matte=matte,
        shot_clean_plate=None,
        shot_local_t=0,
        compute_latent_mask=False,
    )

    # Unmasked reference: run the exact same render with _decontaminate_premul_fg forced to active_src_mask=None
    import natupy_comfy.warp.render as render_mod

    orig_dec = render_mod._decontaminate_premul_fg

    def _unmasked_dec(*args: Any, **kwargs: Any) -> Any:
        kwargs["active_src_mask"] = None
        return orig_dec(*args, **kwargs)

    out_ref = img.copy()
    render_mod._decontaminate_premul_fg = _unmasked_dec
    try:
        _finalize_and_remap_roi(
            img,
            out_ref,
            0,
            0,
            w,
            h,
            dx,
            dy,
            chest,
            latent,
            occ,
            has_external_matte=True,
            compositor_matte=matte,
            shot_clean_plate=None,
            shot_local_t=0,
            compute_latent_mask=False,
        )
    finally:
        render_mod._decontaminate_premul_fg = orig_dec

    max_diff = float(np.max(np.abs(out_opt - out_ref)))
    assert max_diff < 1e-5, f"interior_holes vs unmasked reference mismatch: max_diff={max_diff * 255:.3f}/255"


# ---------------------------------------------------------------------------
# 8. Round 1 Adversarial Review Regression Tests
# ---------------------------------------------------------------------------
def test_non_compact_streaming_external_occlusion_and_retrack_parity() -> None:
    from natupy_comfy.temporal.pipeline import analyze_video_track, analyze_video_track_streaming
    from natupy_comfy.warp.pipeline import StreamWarpResult, stream_warp_video_self_refine, warp_video_self_refine

    frames_u8, masks_f32, poses = _make_pose_clip(n=10, h=384, w=384, hop_amp=12.0)
    occ_u8 = np.full((10, 384, 384), 32, dtype=np.uint8)
    pose_json = json.dumps(poses)

    # Non-compact streaming external occlusion must match float32 [0,1] scale (32/255, NOT 32.0!).
    tr_ref = analyze_video_track(
        frames_u8,
        fps=24.0,
        pose_keypoints_json=pose_json,
        occlusion_mask=occ_u8,
        person_mask=masks_f32,
        compact_output=False,
    )
    tr_str = analyze_video_track_streaming(
        lambda: (frames_u8[i] for i in range(10)),
        num_frames=10,
        height=384,
        width=384,
        fps=24.0,
        pose_keypoints_json=pose_json,
        occlusion_mask=occ_u8,
        person_mask=masks_f32,
        compact_output=False,
    )
    assert tr_str.occlusion_mask.dtype == np.float32
    assert np.allclose(tr_str.shots[0].occ_coverage, tr_ref.shots[0].occ_coverage, atol=1e-4)
    assert float(tr_str.shots[0].occ_coverage.max()) <= 1.0

    # Retrack path inside stream_warp_video_self_refine preserves compact scaling and exact RGB parity.
    wr_ref = warp_video_self_refine(
        frames_u8,
        fps=24.0,
        volume_ml=534.21,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        pose_keypoints_json=pose_json,
        occlusion_mask=occ_u8,
        person_mask=masks_f32,
        compact_output=True,
        compute_latent_mask=False,
        return_bust_mask=True,
    )
    res_s = StreamWarpResult()
    out_s = [
        item[2]
        for item in stream_warp_video_self_refine(
            lambda: (frames_u8[i] for i in range(10)),
            num_frames=10,
            height=384,
            width=384,
            fps=24.0,
            volume_ml=534.21,
            condition="none",
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            pose_keypoints_json=pose_json,
            occlusion_mask=occ_u8,
            person_mask=masks_f32,
            compact_output=True,
            compute_latent_mask=False,
            return_bust_mask=True,
            result_out=res_s,
        )
    ]
    assert res_s.applied is True and wr_ref.applied is True
    assert int(np.max(np.abs(np.stack(out_s).astype(np.int16) - wr_ref.images_rgb.astype(np.int16)))) == 0


def test_streaming_pass2_external_person_mask_bounded_memory() -> None:
    import tracemalloc
    from natupy_comfy.temporal.pipeline import ShotTrack, TrackAnalysisResult
    from natupy_comfy.warp.pipeline import StreamWarpResult, stream_warp_video_self_refine

    b, h, w = 64, 540, 960
    pm_multi = np.full((b, h, w), 255, dtype=np.uint8)
    pm_single = np.full((h, w), 255, dtype=np.uint8)
    z = np.zeros(b, dtype=np.float32)
    inel_shot = ShotTrack(
        start=0,
        end=b,
        eligible=False,
        reason="SKIPPED_NO_PERSON",
        detection_method="none",
        person_count=0,
        selected_track=-1,
        px_per_mm=1.0,
        anchor_type="thorax_midline",
        anchor_x_px=z,
        anchor_y_px=z,
        drive_x_m=z.astype(np.float64),
        drive_y_m=z.astype(np.float64),
        drive_z_m=z.astype(np.float64),
        yaw_rad=z.astype(np.float64),
        view_angle="front",
        chest_tilt_deg=0.0,
        camera_comp_method="none",
        tracker_noise_px=0.0,
        observed_rel_y_px=z.astype(np.float64),
        observed_conf=z,
        occ_coverage=z,
        is_quasi_static_occ=np.zeros(b, dtype=bool),
        has_external_matte=False,
        w_track=z,
        w_yaw=z,
        w_pose=z,
        w_visible=z,
    )
    track = TrackAnalysisResult(
        frames=b,
        height=h,
        width=w,
        fps=24.0,
        shots=[inel_shot],
        occlusion_mask=np.zeros((0, 0, 0), dtype=np.uint8),
        has_external_matte=False,
        has_eligible_subject=False,
        reason="SKIPPED_NO_PERSON",
    )
    frame_one = np.full((h, w, 3), 128, dtype=np.uint8)
    for label, pm in (("singleton", pm_single), ("multi", pm_multi)):
        tracemalloc.start()
        try:
            gen = stream_warp_video_self_refine(
                lambda: (frame_one for _ in range(b)),
                num_frames=b,
                height=h,
                width=w,
                confirm_adult_character=True,
                confirm_generated_or_cg=True,
                track=track,
                person_mask=pm,
                return_bust_mask=False,
                result_out=StreamWarpResult(),
            )
            first_item = next(gen)
            gen.close()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert first_item[0] == 0
        peak_mib = peak / (1024.0 * 1024.0)
        # Without streaming _PersonMaskStream, multi 64f 960x540 allocated >160 MiB; bounded must be < 30 MiB.
        assert peak_mib < 30.0, f"Streaming Pass 2 {label} person_mask peak {peak_mib:.1f} MiB exceeded 30 MiB"


def test_streaming_non_contiguous_shots_preserve_exact_frame_order() -> None:
    from dataclasses import replace
    from natupy_comfy.temporal.pipeline import analyze_video_track
    from natupy_comfy.warp.pipeline import StreamWarpResult, stream_warp_video_self_refine

    frames_a, masks_a, poses_a = _make_pose_clip(n=8, h=384, w=384, hop_amp=14.0)
    # Prepend 4 distinct colored frames (shot 0) that will be omitted from filtered track.shots
    prefix = np.zeros((4, 384, 384, 3), dtype=np.uint8)
    for i in range(4):
        prefix[i] = [20 + i * 40, 200 - i * 30, 90 + i * 20]
    clip = np.concatenate([prefix, frames_a], axis=0)
    masks_full = np.concatenate([np.zeros((4, 384, 384), dtype=np.float32), masks_a], axis=0)
    poses_full = [{"canvas_width": 384, "canvas_height": 384, "people": []}] * 4 + poses_a

    full_track = analyze_video_track(
        clip,
        fps=24.0,
        pose_keypoints_json=json.dumps(poses_full),
        person_mask=masks_full,
        compact_output=True,
    )
    elig_only = [s for s in full_track.shots if s.eligible]
    assert len(elig_only) == 1 and elig_only[0].start > 0
    filtered_track = replace(full_track, shots=elig_only)

    res = StreamWarpResult()
    items = list(
        stream_warp_video_self_refine(
            lambda: (clip[i] for i in range(12)),
            num_frames=12,
            height=384,
            width=384,
            fps=24.0,
            volume_ml=534.21,
            condition="none",
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            track=filtered_track,
            return_bust_mask=True,
            result_out=res,
        )
    )
    assert res.applied is True
    assert [it[0] for it in items] == list(range(12))
    for i in range(elig_only[0].start):
        assert np.array_equal(items[i][2], clip[i]), f"Gap frame {i} was modified or duplicated"


def test_4k_soft_resized_alpha_roi_strip_matches_full_resize() -> None:
    from natupy_comfy.warp.clean_plate import _sample_matte_alpha_window

    h, w = 2160, 3840
    m = np.ones((64, 64), dtype=np.float32)
    m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = np.float32(6.0 / 255.0)
    roi = AlphaROI(x0=240, y0=120, x1=1440, y1=1920, mask_f32=m)

    full = _sample_matte_alpha_window(roi, 0, 0, w, h, h, w)
    assert full is not None
    strip_h = 400
    for y0 in range(0, h, strip_h):
        y1 = min(h, y0 + strip_h)
        st = _sample_matte_alpha_window(roi, 0, y0, w, y1, h, w)
        assert st is not None
        assert float(np.max(np.abs(st - full[y0:y1]))) < 1e-5
        assert np.array_equal(st > np.float32(0.02), full[y0:y1] > np.float32(0.02))


def test_streaming_edge_fixes_warnings_negative_slices_debug_and_watchdog(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time as _time
    from natupy_comfy import cli
    from natupy_comfy.temporal.pipeline import (
        _OccMaskStream,
        analyze_video_track,
        analyze_video_track_streaming,
    )
    from natupy_comfy.warp.pipeline import (
        _SparseFrameProxy,
        _raw_person_mask_has_non_finite,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        warnings.simplefilter("error", ResourceWarning)

        # 1. Zero RuntimeWarning on float64 overflow in _raw_person_mask_has_non_finite & NaN in _OccMaskStream
        assert _raw_person_mask_has_non_finite(np.array([[[1e300]]], dtype=np.float64)) is True
        occ_nan = _OccMaskStream(np.full((4, 32, 32), np.nan, dtype=np.float32), 4, 32, 32).track_array()
        assert occ_nan.dtype == np.uint8 and int(occ_nan.max()) == 0

        # 2. _SparseFrameProxy handles both positive and negative steps bit-identically
        crop = np.arange(10 * 12 * 3, dtype=np.uint8).reshape(10, 12, 3)
        dense = np.zeros((20, 24, 3), dtype=np.uint8)
        dense[5:15, 6:18] = crop
        proxy = _SparseFrameProxy(crop, cx0=6, cy0=5, full_h=20, full_w=24)
        for ys in (slice(None, None, -1), slice(18, 2, -2), slice(3, 19, 3), slice(14, 4, -3)):
            for xs in (slice(None, None, -1), slice(22, 1, -2), slice(0, 24, 4), slice(19, 5, -3)):
                assert np.array_equal(proxy[ys, xs, :3], dense[ys, xs, :3])

        # 3. _SequentialVideoReader stays exhausted after EOF (never restarts!)
        vid_p = tmp_path / "seq.mp4"
        _write_mp4_u8(vid_p, np.full((5, 32, 32, 3), 80, dtype=np.uint8))
        rdr = cli._SequentialVideoReader(vid_p)
        assert len(list(rdr)) == 5
        assert next(rdr, None) is None

        # 4. _LazyShotFrames coerces float32 streams -> stepped cadence parity + render_debug=True
        frames_u8, masks_f32, poses = _make_pose_clip(n=6, h=384, w=384, hop_amp=10.0)
        frames_f32 = frames_u8.astype(np.float32) / np.float32(255.0)
        tr_dbg = analyze_video_track_streaming(
            lambda: (frames_f32[i] for i in range(6)),
            num_frames=6,
            height=384,
            width=384,
            fps=24.0,
            pose_keypoints_json=json.dumps(poses),
            person_mask=masks_f32,
            render_debug=True,
            compact_output=True,
        )
        assert tr_dbg.debug_rgb is not None and tr_dbg.debug_rgb.shape == (6, 384, 384, 3)

        # 5. Short read deterministically closes segmentation session
        closed = {"n": 0}

        class _MockSeg:
            def segment_person_roi(self, rgb: np.ndarray, bbox: Any, **kw: Any) -> AlphaROI:
                return AlphaROI(0, 0, 32, 32, np.ones((16, 16), dtype=np.float32))

            def close(self) -> None:
                closed["n"] += 1

        import natupy_comfy.perception.onnx_cpu as onnx_cpu_mod

        monkeypatch.setattr(onnx_cpu_mod, "PPHumanSegRoi", lambda **kw: _MockSeg())
        with pytest.raises(ValueError, match="Expected 6 video frames"):
            analyze_video_track_streaming(
                lambda: (frames_u8[i] for i in range(5)),
                num_frames=6,
                height=384,
                width=384,
                fps=24.0,
                pose_keypoints_json=json.dumps(poses),
                bg_lock_mode="auto",
            )
        assert closed["n"] == 1

        # 6. ffmpeg watchdog ignores slow producer time (never drops ffmpeg due to warp latency!)
        if cli.shutil.which("ffmpeg"):
            out_slow = tmp_path / "slow_prod.mp4"
            fr4 = np.full((4, 64, 64, 3), 100, dtype=np.uint8)

            def _slow_iter() -> Any:
                for i in range(4):
                    _time.sleep(0.18)
                    yield fr4[i]

            info = cli._write_video_stream_atomic(
                _slow_iter,
                num_frames=4,
                width=64,
                height=64,
                out_path=out_slow,
                fps=24.0,
                timeout_s_override=0.45,
            )
            assert info["encoder"].startswith("ffmpeg_libx264")
            assert _read_mp4_u8(out_slow).shape == (4, 64, 64, 3)

        # 7. OpenCV fallback rejects mismatched frame dimensions without replacing destination!
        dst_exist = tmp_path / "keep_existing.mp4"
        dst_exist.write_bytes(b"KEEP_ME")
        monkeypatch.setattr(cli.shutil, "which", lambda _name: None)
        with pytest.raises(RuntimeError, match="shape mismatch"):
            cli._write_video_stream_atomic(
                lambda: (np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(3)),
                num_frames=3,
                width=64,
                height=64,
                out_path=dst_exist,
                fps=24.0,
            )
        assert dst_exist.read_bytes() == b"KEEP_ME"

        # 8. --start-frame aligns full-length --pose-json consistently with video & masks
        pose_aligned = cli._align_pose_json_for_start_frame(json.dumps(poses), start_frame=2, num_frames=4)
        assert json.loads(pose_aligned) == poses[2:6]
        pose_presliced = cli._align_pose_json_for_start_frame(json.dumps(poses[:4]), start_frame=2, num_frames=4)
        assert json.loads(pose_presliced) == poses[:4]


# ---------------------------------------------------------------------------
# 9. Round 2 Adversarial Review Regression Tests
# ---------------------------------------------------------------------------
def test_round2_pass1_lazy_external_matte_memory_and_non_compact_occ_precision() -> None:
    import tracemalloc
    from natupy_comfy.temporal.pipeline import analyze_video_track, analyze_video_track_streaming

    # 1. Eligible 720p 64f clip with per-frame poses + singleton uint8 person_mask -> Pass 1 O(1) RAM (< 40 MiB)
    b, h, w = 64, 720, 1280
    xy, cf = _coco17_front_person(cx=640.0, cy=360.0, scale=1.5)
    flat: list[float] = []
    for i in range(17):
        flat.extend([float(xy[i, 0]), float(xy[i, 1]), float(cf[i])])
    poses_720 = [{"canvas_width": w, "canvas_height": h, "people": [{"pose_keypoints_2d": flat}]}] * b
    pm_single = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(pm_single, (640, 390), (130, 220), 0, 0, 360, 255, -1)
    pm_single[360, 640] = 0  # 1-pixel interior hole must be preserved at native resolution!
    fr_one = np.full((h, w, 3), 140, dtype=np.uint8)
    cv2.ellipse(fr_one, (640, 390), (130, 220), 0, 0, 360, (200, 120, 100), -1)

    tracemalloc.start()
    try:
        tr = analyze_video_track_streaming(
            lambda: (fr_one for _ in range(b)),
            num_frames=b,
            height=h,
            width=w,
            fps=24.0,
            pose_keypoints=poses_720,
            person_mask=pm_single,
            bg_lock_mode="external_only",
            compact_output=True,
            sparse_occlusion=True,
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    peak_mib = peak / (1024.0 * 1024.0)
    assert tr.has_eligible_subject is True
    assert peak_mib < 40.0, f"Pass 1 720p 64f external person_mask peak {peak_mib:.1f} MiB exceeded 40 MiB"
    m0 = tr.shots[0].person_mattes[0]
    assert m0 is not None and m0.is_external is True
    assert float(m0.mask_f32[360 - m0.y0, 640 - m0.x0]) == 0.0, "1px native external hole was lost!"

    # 2. Non-compact float32 occlusion preserves exact precision (0.3501 != uint8-quantized 0.349020)
    frames_u8, _, poses12 = _make_pose_clip(n=12, h=384, w=384, hop_amp=12.0)
    occ_soft = np.full((384, 384), 0.3501, dtype=np.float32)
    kw = dict(pose_keypoints=poses12, bg_lock_mode="off", compact_output=False, occlusion_mask=occ_soft)
    tr_ref = analyze_video_track(frames_u8, **kw)
    tr_str = analyze_video_track_streaming(
        lambda: (frames_u8[i] for i in range(12)), num_frames=12, height=384, width=384, **kw
    )
    assert tr_str.occlusion_mask.dtype == np.float32
    assert np.allclose(tr_str.shots[0].occ_coverage, tr_ref.shots[0].occ_coverage, atol=1e-6)
    assert np.array_equal(tr_str.shots[0].is_quasi_static_occ, tr_ref.shots[0].is_quasi_static_occ)


def test_round2_target_retrack_preserves_cached_external_occlusion() -> None:
    from natupy_comfy.temporal.pipeline import analyze_video_track_streaming
    from natupy_comfy.warp.pipeline import StreamWarpResult, stream_warp_video_self_refine

    frames_a, _, poses_a = _make_pose_clip(n=10, h=384, w=384, hop_amp=14.0)
    clip2 = np.concatenate([frames_a, frames_a], axis=2)  # (10, 384, 768, 3) two side-by-side adults
    poses2 = []
    for p in poses_a:
        kp0 = list(p["people"][0]["pose_keypoints_2d"])
        kp1 = list(kp0)
        for i in range(0, len(kp1), 3):
            kp1[i] = float(kp1[i]) + 384.0
        poses2.append(
            {"canvas_width": 768, "canvas_height": 384, "people": [{"pose_keypoints_2d": kp0}, {"pose_keypoints_2d": kp1}]}
        )
    occ_full = np.full((384, 768), 255, dtype=np.uint8)
    tr0 = analyze_video_track_streaming(
        lambda: (clip2[i] for i in range(10)),
        num_frames=10,
        height=384,
        width=768,
        fps=24.0,
        pose_keypoints=poses2,
        occlusion_mask=occ_full,
        bg_lock_mode="off",
        target_track=0,
        compact_output=True,
    )
    assert tr0.has_external_matte is True

    # Retrack to target_track=1 WITHOUT re-passing occlusion_mask -> must retain cached occlusion and skip warp!
    res = StreamWarpResult()
    items = list(
        stream_warp_video_self_refine(
            lambda: (clip2[i] for i in range(10)),
            num_frames=10,
            height=384,
            width=768,
            fps=24.0,
            volume_ml=534.21,
            condition="none",
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            track=tr0,
            target_track=1,
            pose_keypoints=poses2,
            bg_lock_mode="off",
            result_out=res,
        )
    )
    assert res.applied is False
    for i, it in enumerate(items):
        assert np.array_equal(it[2], clip2[i])


def test_round2_pass2_float32_stream_compute_latent_mask_short_read_and_warnings() -> None:
    from natupy_comfy import cli
    from natupy_comfy.temporal.occlusion import normalize_external_occlusion_mask
    from natupy_comfy.temporal.pipeline import analyze_video_track_streaming
    from natupy_comfy.warp.pipeline import StreamWarpResult, _StreamWarpContext, stream_warp_video_self_refine

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        warnings.simplefilter("error", ResourceWarning)

        # 1. compute_latent_mask=True raises ValueError
        fr_u8 = np.full((4, 64, 64, 3), 128, dtype=np.uint8)
        with pytest.raises(ValueError, match="compute_latent_mask=False"):
            list(
                stream_warp_video_self_refine(
                    lambda: (fr_u8[i] for i in range(4)),
                    num_frames=4,
                    height=64,
                    width=64,
                    compute_latent_mask=True,
                    result_out=StreamWarpResult(),
                )
            )

        # 2. float32 [0, 1] passthrough stream coerces cleanly to ~178 (NOT solid black 0)
        fr_f32 = np.full((4, 64, 64, 3), 0.7, dtype=np.float32)
        items = list(
            stream_warp_video_self_refine(
                lambda: (fr_f32[i] for i in range(4)),
                num_frames=4,
                height=64,
                width=64,
                enable_gate=False,
            )
        )
        assert len(items) == 4
        assert int(items[0][2].min()) == 178 and int(items[0][2].max()) == 178

        # 3. Premature EOF raises ValueError (not IndexError)
        with pytest.raises(ValueError, match="Short video stream read"):
            list(
                stream_warp_video_self_refine(
                    lambda: (fr_u8[i] for i in range(2)),
                    num_frames=4,
                    height=64,
                    width=64,
                    enable_gate=False,
                )
            )

        # 4. Zero RuntimeWarning on float64 NaN / 1e300 in streaming tracker, cli._frame_to_rgb_u8, and occlusion norm
        bad_f64 = np.full((3, 32, 32, 3), 0.5, dtype=np.float64)
        bad_f64[0, 0, 0, 0] = np.nan
        bad_f64[1, 0, 0, 0] = 1e300
        analyze_video_track_streaming(
            lambda: (bad_f64[i] for i in range(3)),
            num_frames=3,
            height=32,
            width=32,
            roi_mode="manual",
            bg_lock_mode="off",
        )
        u8_bad = cli._frame_to_rgb_u8(bad_f64[1])
        assert u8_bad.dtype == np.uint8 and int(u8_bad[0, 0, 0]) == 255
        occ_ov = normalize_external_occlusion_mask(np.full((32, 32), 1e300, dtype=np.float64), 3, 32, 32)
        assert occ_ov is not None and float(occ_ov.max()) == 1.0

        # 5. Monotonic clean-plate reader opens frame_iter_factory ONCE across consecutive shots
        opens = {"n": 0}
        frames24 = np.full((24, 64, 64, 3), 120, dtype=np.uint8)

        def _counting_iter() -> Any:
            opens["n"] += 1
            for i in range(24):
                yield frames24[i]

        ctx = _StreamWarpContext(_counting_iter, 24, 64, 64, return_bust_mask=False, render_debug=False)
        try:
            opens["n"] = 0  # exclude ctx.source initial open
            m_one = [AlphaROI(10, 10, 40, 40, np.ones((16, 16), dtype=np.float32)) for _ in range(8)]
            z8 = np.zeros(8, dtype=np.float32)
            for s_i in range(3):
                ctx.prepare_clean_plate_frames(s_i * 8, (s_i + 1) * 8, m_one, [True] * 8, z8, z8, (0, 0, 64, 64))
            assert opens["n"] == 1, f"Expected single monotonic clean-plate open across 3 shots, got {opens['n']}"
        finally:
            ctx.close()


def test_round2_cli_producer_init_cleanup_odd_dims_shape_check_and_vfr_pts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    from natupy_comfy import cli

    # 1. Producer init failure cleans up ffmpeg process & threads without leaking
    if cli.shutil.which("ffmpeg"):
        def _broken_init() -> Any:
            raise ValueError("producer init failed")

        with pytest.raises(ValueError, match="producer init failed"):
            cli._write_video_stream_atomic(
                _broken_init,
                num_frames=2,
                width=64,
                height=64,
                out_path=tmp_path / "init_fail.mp4",
                fps=24.0,
                timeout_s_override=0.5,
            )

        # 2. FFmpeg rejects wrong-shape frames (same byte count 32*128*3 == 64*64*3!) without replacing destination
        keep_p = tmp_path / "keep_ff.mp4"
        keep_p.write_bytes(b"ORIGINAL_FF")
        with pytest.raises(RuntimeError, match="shape mismatch"):
            cli._write_video_stream_atomic(
                lambda: (np.zeros((32, 128, 3), dtype=np.uint8) for _ in range(3)),
                num_frames=3,
                width=64,
                height=64,
                out_path=keep_p,
                fps=24.0,
            )
        assert keep_p.read_bytes() == b"ORIGINAL_FF"

        # 3. Odd 67x65 frames pad consistently to 68x66 on BOTH ffmpeg and OpenCV fallback with truthful JSON
        odd_fr = np.full((4, 65, 67, 3), 110, dtype=np.uint8)
        ff_out = tmp_path / "odd_ff.mp4"
        info_ff = cli._write_video_stream_atomic(
            lambda: (odd_fr[i] for i in range(4)), num_frames=4, width=67, height=65, out_path=ff_out, fps=24.0
        )
        assert (info_ff["width"], info_ff["height"]) == (68, 66)
        assert _read_mp4_u8(ff_out).shape == (4, 66, 68, 3)

        # 4. VFR audio trim uses exact packet PTS (not wrong start_frame / avg_fps)
        if cli.shutil.which("ffprobe"):
            cfr = tmp_path / "cfr_vfr.mp4"
            vfr = tmp_path / "vfr_2rate.mp4"
            _write_mp4_u8(cfr, np.full((60, 64, 64, 3), 90, dtype=np.uint8), fps=30.0)
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(cfr),
                    "-vf", "settb=1/30000,setpts='if(lt(N,30),N*1000,30000+(N-30)*3000)'",
                    "-fps_mode", "passthrough", "-enc_time_base", "1:30000", "-c:v", "libx264", str(vfr),
                ],
                check=True,
            )
            pts_t0, pts_dur = cli._probe_video_trim_pts(vfr, start_frame=35, num_frames=10)
            assert pts_t0 is not None and abs(pts_t0 - 1.5) < 0.08, f"Expected ~1.5s PTS at f=35, got {pts_t0}"
            assert pts_dur is not None and abs(pts_dur - 1.0) < 0.12, f"Expected ~1.0s dur for 10f@10fps, got {pts_dur}"

    monkeypatch.setattr(cli.shutil, "which", lambda _name: None)
    cv_out = tmp_path / "odd_cv.mp4"
    odd_fr2 = np.full((4, 65, 67, 3), 110, dtype=np.uint8)
    info_cv = cli._write_video_stream_atomic(
        lambda: (odd_fr2[i] for i in range(4)), num_frames=4, width=67, height=65, out_path=cv_out, fps=24.0
    )
    assert (info_cv["width"], info_cv["height"]) == (68, 66)
    cv_dec = _read_mp4_u8(cv_out)
    assert cv_dec.shape == (4, 66, 68, 3)
    assert float(cv_dec[:, -1, :, :].mean()) < 10.0, "OpenCV odd padding should match ffmpeg black border"


# ---------------------------------------------------------------------------
# 10. Round 3 Adversarial Review Regression Tests
# ---------------------------------------------------------------------------
def test_round3_lazy_matte_non_finite_propagation_occ_resize_order_and_vfr_mux(
    tmp_path: pathlib.Path,
) -> None:
    import subprocess
    from natupy_comfy import cli
    from natupy_comfy.temporal.pipeline import analyze_video_track, analyze_video_track_streaming
    from natupy_comfy.warp.pipeline import StreamWarpResult, stream_warp_video_self_refine

    # 1. Outside-bbox non-finite (NaN & 1e300) AND downsampled 1px Inf sentinel must fail closed!
    frames_u8, masks_f32, poses = _make_pose_clip(n=8, h=384, w=384, hop_amp=14.0)
    for bad_val, dtype in ((np.nan, np.float32), (1e300, np.float64)):
        pm_bad = masks_f32.astype(dtype, copy=True)
        pm_bad[:, 0, 0] = bad_val  # strictly outside person bbox!
        tr_bad = analyze_video_track_streaming(
            lambda: (frames_u8[i] for i in range(8)),
            num_frames=8,
            height=384,
            width=384,
            fps=24.0,
            pose_keypoints=poses,
            person_mask=pm_bad,
            bg_lock_mode="external_only",
            compact_output=True,
        )
        assert bool(np.all(tr_bad.shots[0].matte_collapse_flags))
        res_bad = StreamWarpResult()
        items_bad = list(
            stream_warp_video_self_refine(
                lambda: (frames_u8[i] for i in range(8)),
                num_frames=8,
                height=384,
                width=384,
                fps=24.0,
                volume_ml=534.21,
                condition="none",
                confirm_adult_character=True,
                confirm_generated_or_cg=True,
                track=tr_bad,
                bg_lock_mode="external_only",
                result_out=res_bad,
            )
        )
        assert res_bad.applied is False
        assert np.array_equal(items_bad[0][2], frames_u8[0])

    # Downsampled 1024x1024 -> 384x384 single Inf pixel whose INTER_NEAREST sentinel lands at (0, 0):
    # First assert the clean resized person mask does NOT collapse, then poison 1px with Inf and assert collapse!
    pm_ds_clean = np.stack(
        [cv2.resize(m.astype(np.float32), (1024, 1024), interpolation=cv2.INTER_NEAREST) for m in masks_f32],
        axis=0,
    )
    tr_ds_clean = analyze_video_track_streaming(
        lambda: (frames_u8[i] for i in range(8)),
        num_frames=8,
        height=384,
        width=384,
        fps=24.0,
        pose_keypoints=poses,
        person_mask=pm_ds_clean,
        bg_lock_mode="external_only",
        compact_output=True,
    )
    assert not bool(np.any(tr_ds_clean.shots[0].matte_collapse_flags))

    pm_ds = pm_ds_clean.copy()
    pm_ds[:, 480, 481] = np.inf
    tr_ds = analyze_video_track_streaming(
        lambda: (frames_u8[i] for i in range(8)),
        num_frames=8,
        height=384,
        width=384,
        fps=24.0,
        pose_keypoints=poses,
        person_mask=pm_ds,
        bg_lock_mode="external_only",
        compact_output=True,
    )
    assert bool(np.all(tr_ds.shots[0].matte_collapse_flags))

    # 2. Resized external occlusion mask with NaN / >1 values matches in-memory sanitize->resize->clip order!
    occ_2x2_nan = np.array([[1.0, np.nan], [1.0, 1.0]], dtype=np.float64)
    tr_ref_occ = analyze_video_track(
        frames_u8,
        fps=24.0,
        pose_keypoints=poses,
        occlusion_mask=occ_2x2_nan,
        bg_lock_mode="off",
        compact_output=True,
    )
    tr_str_occ = analyze_video_track_streaming(
        lambda: (frames_u8[i] for i in range(8)),
        num_frames=8,
        height=384,
        width=384,
        fps=24.0,
        pose_keypoints=poses,
        occlusion_mask=occ_2x2_nan,
        bg_lock_mode="off",
        compact_output=True,
    )
    assert np.allclose(tr_str_occ.shots[0].occ_coverage, tr_ref_occ.shots[0].occ_coverage, atol=0.01)
    assert float(tr_str_occ.shots[0].occ_coverage[0]) > 0.50

    occ_2x2_gt1 = np.array([[0.0, 2.0], [0.0, 1.0]], dtype=np.float32)
    tr_ref_nc = analyze_video_track(
        frames_u8,
        fps=24.0,
        pose_keypoints=poses,
        occlusion_mask=occ_2x2_gt1,
        bg_lock_mode="off",
        compact_output=False,
    )
    tr_str_nc = analyze_video_track_streaming(
        lambda: (frames_u8[i] for i in range(8)),
        num_frames=8,
        height=384,
        width=384,
        fps=24.0,
        pose_keypoints=poses,
        occlusion_mask=occ_2x2_gt1,
        bg_lock_mode="off",
        compact_output=False,
    )
    assert float(np.max(np.abs(tr_str_nc.occlusion_mask - tr_ref_nc.occlusion_mask))) < 1e-5

    # 3. Manual multi-shot streaming uses monotonic readers (no quadratic per-shot reopen from frame 0!)
    rng = np.random.default_rng(3344)
    shots_ms = []
    for k_s in range(4):
        blk = np.full((8, 64, 64, 3), [(k_s * 60 + 20) % 255, (230 - k_s * 50) % 255, (k_s * 90 + 40) % 255], dtype=np.uint8)
        blk += rng.integers(0, 15, size=blk.shape, dtype=np.uint8)
        shots_ms.append(blk)
    multi_clip = np.concatenate(shots_ms, axis=0)
    opens = {"n": 0}

    def _cnt_multi() -> Any:
        opens["n"] += 1
        for i in range(multi_clip.shape[0]):
            yield multi_clip[i]

    tr_ms = analyze_video_track_streaming(
        _cnt_multi,
        num_frames=32,
        height=64,
        width=64,
        fps=24.0,
        roi_mode="manual",
        bg_lock_mode="off",
    )
    assert len(tr_ms.shots) >= 3
    # 1 Pass-1a scan + 1 manual frame-0 monotonic pass + <=2 Phase-2 monotonic passes (never >= 2*num_shots+1!)
    assert opens["n"] <= 4, f"Expected O(1) monotonic opens across {len(tr_ms.shots)} shots, got {opens['n']}"

    # 4. Writer-level VFR audio mux: fast VFR segment keeps audio in 1 single producer pass without truncating video!
    if cli.shutil.which("ffmpeg") and cli.shutil.which("ffprobe"):
        cfr_a = tmp_path / "cfr_a.mp4"
        vfr_a = tmp_path / "vfr_a.mp4"
        _write_mp4_u8(cfr_a, np.full((60, 64, 64, 3), 90, dtype=np.uint8), fps=30.0)
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(cfr_a),
                "-f", "lavfi", "-i", "sine=frequency=440:duration=5",
                "-vf", "settb=1/30000,setpts='if(lt(N,30),N*1000,30000+(N-30)*3000)'",
                "-fps_mode", "passthrough", "-enc_time_base", "1:30000",
                "-c:v", "libx264", "-c:a", "aac", "-shortest", str(vfr_a),
            ],
            check=True,
        )
        b_v, h_v, w_v, avg_fps = cli._probe_video_stream_info(vfr_a, start_frame=5, end_frame=20)
        passes = {"n": 0}
        fr_buf = np.full((b_v, h_v, w_v, 3), 120, dtype=np.uint8)

        def _one_pass_iter() -> Any:
            passes["n"] += 1
            for i in range(b_v):
                yield fr_buf[i]

        out_vfr = tmp_path / "vfr_muxed.mp4"
        info_vfr = cli._write_video_stream_atomic(
            _one_pass_iter,
            num_frames=b_v,
            width=w_v,
            height=h_v,
            out_path=out_vfr,
            fps=avg_fps,
            audio_source=vfr_a,
            start_frame=5,
            audio_fps=avg_fps,
        )
        assert passes["n"] == 1, f"Expected 1 single producer pass on fast VFR segment, got {passes['n']}"
        assert info_vfr["audio_muxed"] is True
        assert _read_mp4_u8(out_vfr).shape == (b_v, h_v, w_v, 3)


def test_round4_editlist_pts_streaming_occ_override_and_person_mask_cache_bound(tmp_path: Path) -> None:
    """Round 4 regressions: edit-list preroll PTS exclusion, O(1) Pass-2 occlusion override, O(1) _PersonMaskStream."""
    import shutil
    import subprocess
    import tracemalloc
    from natupy_comfy import cli
    from natupy_comfy.temporal.pipeline import _PersonMaskStream, analyze_video_track_streaming
    from natupy_comfy.warp.pipeline import StreamWarpResult, stream_warp_video_self_refine, warp_video_self_refine

    # 1. _PersonMaskStream cache & non-finite bookkeeping must stay strictly O(1) (<= 4 cached frames)
    raw_valid = np.broadcast_to(np.ones((1, 32, 32), dtype=np.uint8) * 255, (2048, 32, 32))
    pms = _PersonMaskStream(raw_valid, 2048, 32, 32)
    for i in range(2048):
        assert pms.frame_has_non_finite(i) is False
    assert len(pms._cache) <= 4

    # 2. Streaming Pass 2 with cached compact track + explicit singleton occlusion_mask must be O(1) RAM & active-warp parity
    frames_u8, _, poses = _make_pose_clip(n=64, h=384, w=384, hop_amp=12.0)
    tr_sp = analyze_video_track_streaming(
        lambda: (frames_u8[i] for i in range(64)),
        num_frames=64,
        height=384,
        width=384,
        fps=24.0,
        pose_keypoints=poses,
        bg_lock_mode="off",
        compact_output=True,
        sparse_occlusion=True,
    )
    # Partial occlusion mask (leaves enough chest unoccluded so warp actively applies & modifies pixels!)
    occ_single = np.zeros((384, 384), dtype=np.uint8)
    occ_single[150:195, 150:195] = 204
    ref_dense = warp_video_self_refine(
        frames_u8,
        fps=24.0,
        volume_ml=534.21,
        condition="none",
        confirm_adult_character=True,
        confirm_generated_or_cg=True,
        track=tr_sp,
        occlusion_mask=occ_single,
        bg_lock_mode="off",
        compact_output=True,
    )
    assert ref_dense.applied is True
    assert not np.array_equal(ref_dense.images_rgb, frames_u8)

    tracemalloc.start()
    try:
        res_st = StreamWarpResult()
        n_seen = 0
        for idx, _orig_fr, warped_fr, _msk_fr, _dbg_fr in stream_warp_video_self_refine(
            lambda: (frames_u8[i] for i in range(64)),
            num_frames=64,
            height=384,
            width=384,
            fps=24.0,
            volume_ml=534.21,
            condition="none",
            confirm_adult_character=True,
            confirm_generated_or_cg=True,
            track=tr_sp,
            occlusion_mask=occ_single,
            bg_lock_mode="off",
            result_out=res_st,
        ):
            assert np.array_equal(warped_fr, ref_dense.images_rgb[idx])
            n_seen += 1
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    peak_mib = peak_bytes / (1024.0 * 1024.0)
    assert n_seen == 64
    assert res_st.applied is True
    assert peak_mib < 18.0, f"Streaming occlusion override materialized full clip: {peak_mib:.2f} MiB"

    # 3. Edit-list preroll ('D' flag) AND delayed-video container offsets must align audio accurately (sf=0 & sf>0)!
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        v1 = tmp_path / "el_v1.mp4"
        v2 = tmp_path / "el_v2.mp4"
        vfr = tmp_path / "el_vfr.mp4"
        precut = tmp_path / "el_precut.mp4"
        delayed = tmp_path / "el_delayed.mp4"
        delayed13 = tmp_path / "el_delayed13.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                "-i", "testsrc2=size=64x64:rate=30:duration=10",
                "-c:v", "libx264", "-g", "500", "-video_track_timescale", "30000", str(v1),
            ],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                "-i", "testsrc2=size=64x64:rate=10:duration=10",
                "-c:v", "libx264", "-g", "500", "-video_track_timescale", "30000", str(v2),
            ],
            check=True,
        )
        lst = tmp_path / "el_list.txt"
        lst.write_text(f"file '{v1}'\nfile '{v2}'\n", encoding="utf-8")
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "concat", "-safe", "0", "-i", str(lst),
                "-f", "lavfi", "-i", "sine=frequency=440:duration=12",
                "-f", "lavfi", "-i", "sine=frequency=880:duration=8",
                "-filter_complex", "[1:a][2:a]concat=n=2:v=0:a=1[a]",
                "-map", "0:v:0", "-map", "[a]",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "96k", str(vfr),
            ],
            check=True,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-ss", "7", "-i", str(vfr), "-map", "0", "-c", "copy", str(precut)],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-itsoffset", "2", "-i", str(vfr), "-i", str(vfr),
                "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", str(delayed),
            ],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-itsoffset", "13", "-i", str(vfr), "-i", str(vfr),
                "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", str(delayed13),
            ],
            check=True,
        )

        def _audio_peak_hz(path: Path) -> float:
            pa = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-f", "f32le", "-ar", "16000", "-ac", "1", "pipe:1"],
                capture_output=True,
                check=True,
            )
            samples = np.frombuffer(pa.stdout, dtype=np.float32)
            assert samples.size > 1000
            freqs = np.fft.rfftfreq(samples.size, 1.0 / 16000.0)
            return float(freqs[int(np.argmax(np.abs(np.fft.rfft(samples))))])

        # (a) Stream-copied edit-list precut
        t0, _ = cli._probe_video_trim_pts(precut, start_frame=130, num_frames=10)
        assert t0 is not None and abs(t0 - 7.0) < 0.05, f"Expected 7.0s after skipping preroll, got {t0}"
        b_p, h_p, w_p, fps_p = cli._probe_video_stream_info(precut, start_frame=130, max_frames=10)
        assert b_p == 10
        out_p = tmp_path / "el_out.mp4"
        fr_p = np.full((b_p, h_p, w_p, 3), 100, dtype=np.uint8)
        info_p = cli._write_video_stream_atomic(
            lambda: (fr_p[i] for i in range(b_p)),
            num_frames=b_p,
            width=w_p,
            height=h_p,
            out_path=out_p,
            fps=fps_p,
            audio_source=precut,
            start_frame=130,
            audio_fps=fps_p,
        )
        assert info_p["audio_muxed"] is True
        peak_hz = _audio_peak_hz(out_p)
        assert abs(peak_hz - 880.0) < 25.0, f"Expected 880Hz aligned audio on edit-list precut, got {peak_hz:.1f}Hz"

        # (b) Delayed-video MP4 (video starts at 2.0s while audio/container start at 0.0s): sf=0 AND sf=310!
        t0_d0, _ = cli._probe_video_trim_pts(delayed, start_frame=0, num_frames=10)
        assert t0_d0 is not None and abs(t0_d0 - 2.0) < 0.05, f"Expected 2.0s at sf=0 on delayed.mp4, got {t0_d0}"
        t0_d310, _ = cli._probe_video_trim_pts(delayed, start_frame=310, num_frames=10)
        assert t0_d310 is not None and abs(t0_d310 - 13.0) < 0.05, f"Expected 13.0s at sf=310 on delayed.mp4, got {t0_d310}"
        b_d, h_d, w_d, fps_d = cli._probe_video_stream_info(delayed, start_frame=310, max_frames=10)
        out_d = tmp_path / "el_delayed_out.mp4"
        fr_d = np.full((b_d, h_d, w_d, 3), 100, dtype=np.uint8)
        info_d = cli._write_video_stream_atomic(
            lambda: (fr_d[i] for i in range(b_d)),
            num_frames=b_d,
            width=w_d,
            height=h_d,
            out_path=out_d,
            fps=fps_d,
            audio_source=delayed,
            start_frame=310,
            audio_fps=fps_d,
        )
        assert info_d["audio_muxed"] is True
        peak_d_hz = _audio_peak_hz(out_d)
        assert abs(peak_d_hz - 880.0) < 25.0, f"Expected 880Hz on delayed.mp4 sf=310, got {peak_d_hz:.1f}Hz"

        # (c) Delayed-video MP4 at sf=0 (video starts at 13.0s -> 880Hz immediately at frame 0!)
        t0_d13, _ = cli._probe_video_trim_pts(delayed13, start_frame=0, num_frames=10)
        assert t0_d13 is not None and abs(t0_d13 - 13.0) < 0.05, f"Expected 13.0s at sf=0 on delayed13.mp4, got {t0_d13}"
        out_d13 = tmp_path / "el_delayed13_out.mp4"
        info_d13 = cli._write_video_stream_atomic(
            lambda: (fr_d[i] for i in range(b_d)),
            num_frames=b_d,
            width=w_d,
            height=h_d,
            out_path=out_d13,
            fps=fps_d,
            audio_source=delayed13,
            start_frame=0,
            audio_fps=fps_d,
        )
        assert info_d13["audio_muxed"] is True
        peak_d13_hz = _audio_peak_hz(out_d13)
        assert abs(peak_d13_hz - 880.0) < 25.0, f"Expected 880Hz on delayed13.mp4 sf=0, got {peak_d13_hz:.1f}Hz"
