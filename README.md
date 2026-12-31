# ComfyUI-NatuPy

[日本語 README](README.ja.md)

ComfyUI custom nodes (`v0.3.0`) integrating **[NatuPy](https://github.com/mino-minomushi/NatuPy)** (adult-only, FEM-fitted 19-point secondary chest physics, MIT License) via a **4-layer pure-CPU ONNX perception architecture** (`31.77 MB` Apache-2.0 stack, **zero PyTorch**, OpenCV 4 & 5 compatible) for AI video generation pipelines (MiniMax-H3 / `ComfyUI-Mie-Tela`, Wan, LTX, HunyuanVideo, or standalone CLI).

> **Important Scope & Safety Notice**
> - **Adult AI-generated / CG characters only**: NatuPy models adult anatomy exclusively (`adult=True`). `NatuPyPhysicsWarpV2V` requires **both** `confirm_adult_character=True` **and** `confirm_generated_or_cg=True` (default `False` for both) — intended strictly for AI-generated, CG, or animated characters, NOT real non-consenting people.
> - **Shared Fail-Closed Minor Guard**: Both `NatuPyPromptGateAndInject` (including re-checking `rule_plus_llm` rewritten outputs) and `NatuPyPhysicsWarpV2V` run a non-overridable guard (`check_minor_guard`) that blocks underage numeric/spelled ages (`< 18`), hyphenated school terms, and mixed-group minor cues even alongside adult terms.
> - **FEM surrogate, not human measurement**: NatuPy (`dfc65a6`) is fitted to adult finite-element simulations, not measured human data. Do not use outputs for medical judgment or garment performance claims.

---

## 4-Layer Architecture (`v0.3.0` — Zero Legacy Haar / LBP / HOG / GrabCut)

All classical OpenCV cascade/skin/GrabCut paths have been completely removed and replaced with four strictly unidirectional layers:

1. **Layer 1 — Perception (`natupy_comfy/perception/`)**:
   - **Standalone Auto-Cached CPU ONNX (`OnnxCpuBackend`, `31.77 MB` total, Apache-2.0)**:
     - **Detector**: `YOLOX-nano` (HumanArt+COCO, `3.72 MB`, SHA-256 verified)
     - **Pose**: `RTMPose-s` (Body7 `256×192` SimCC COCO-17, `21.89 MB`, SHA-256 verified)
     - **Segmentation**: **Person-ROI-Cropped `PP-HumanSegV2-Lite FP32`** (`6.16 MB`, `192×192`, `1.45×` padded person box + center connected-component isolation — zero far-background leaks)
     - Auto-downloaded atomically over HTTPS on first standalone use into `$NATUPY_MODEL_DIR` → `$XDG_CACHE_HOME/natupy/models` → `~/.cache/natupy/models`. Mandatory SHA-256 verification on both cached and newly fetched files; strict `NATUPY_OFFLINE=1` / `--offline` mode never touches the network.
     - All ONNX Runtime sessions are explicitly closed right after Layer 1 finishes to minimize peak RAM.
   - **ComfyUI Zero-Download Direct Pass-Through (`ExternalPassthroughBackend`)**:
     - Supplying `pose_keypoints` / `pose_keypoints_json` (COCO-17 / OpenPose-18 / Body-25 / WholeBody-133) **skips YOLOX & RTMPose completely**.
     - Pairing it with optional external `person_mask` (`MASK`) — or setting `bg_lock_mode` to `"external_only"` / `"off"` — executes end-to-end with **zero `onnxruntime` import and zero model downloads**.
   - **Manual ROI (`ManualPerceptionBackend`)**: Preserves reference-anchored multi-patch manual ROI tracking with multi-scale zoom, full-resolution forward-backward verification, and strict lost-latch fail-closed safety (plus optional ROI `PP-HumanSegV2-Lite` matte).
2. **Layer 2 — Temporal, Kinematics & Cadence (`natupy_comfy/temporal/`)**:
   - Shot-cut segmentation (`shots.py`), view-independent 1-to-1 tracklet association with 3-frame persistence filter (`tracklet.py`), **boundary-safe `ppm(t)`** (`hip_conf >= 0.45` and `hip_y <= 0.92 * H`), continuous `yaw(t)` with **true 180° shoulder-swap back-view suppression**, raised-arm `w_pose` (`kinematics.py`), RANSAC similarity camera stabilization + pan-drift guard (`camera.py`), foreground 2s/3s stepped animation cadence detection (`cadence.py`), real COCO-17 elbow/wrist occlusion capsules + DIS outlier blobs (`occlusion.py`), and the **6-trigger Low-Confidence Frame Zero-Decay state machine** (`fail_closed.py`, `τ_down = 4f`, `τ_up = 6f` after 2 clean frames, clamp `< 0.02 -> 0.0`).
3. **Layer 3 — Physics (`natupy_comfy/physics.py`)**:
   - Dual-side (`L` + `R`) vectorized NatuPy FEM-fitted stepper (`0.0–984.55 mL`, exact to `< 3e-16 m` vs reference).
4. **Layer 4 — Warp & Composite (`natupy_comfy/warp/` + `composite.py`)**:
   - Precomputed canonical single-side TPS basis (`tps.py`), deterministic smooth `distanceTransform` `bg_lock` fed directly by native `AlphaROI` mattes (**zero GrabCut, zero YCrCb skin rescue, zero GMM, zero RNG jitter**; matte collapse fails closed and never warps unmasked) (`bg_lock.py`), IEEE-754 + float64 4-corner pixel `det J >= 0.20` clamp (`jacobian.py`), hybrid occlusion remap + union-ROI multi-person composition + held-drawing reuse (`render.py`), still-image canvas via `AlphaROI` + Telea inpaint (`still.py`), and lazy 1× Stage-2 boundary-ring color-matched compositor (`composite.py`).

### Optional Multi-Shot Semantic Advisor (`natupy_comfy/advisor.py`)
- **100% optional** (`enabled=False` default → zero network).
- Evaluates **every eligible shot** (4 crops + 1 full frame per shot; union bbox on multi-person shots; bounded `max_shots_budget=16`).
- **Global Safety Escalation**: `possible_under_18` in **any** shot hard-vetoes the **entire video** (`allow=False`, `strength_cap=0.0`).
- **Per-Shot Semantic Isolation**: `rigid_armor_or_heavy_coat`, `non_living_subject`, `garment_support`, and `cautious_occlusion` apply strictly per shot.
- **`safety_strict` (`BOOLEAN` / `--advisor-safety-strict`)**: Forces `on_unavailable="skip"`, fails closed across all shots on connection error/timeout/malformed JSON/over-budget uninspected shot, tightens `possible_under_18` threshold `0.20 → 0.10`, and enables `cautious_occlusion` when `garment_support == "uncertain"`.

---

## Included Nodes (`NatuPy/Physics` — 7 Nodes)

| Node | Purpose | Key Outputs |
|---|---|---|
| **`NatuPySimulate`** | Dual-side (`L` + `R`) NatuPy simulator (`0.0–984.55 mL`, `interpolate` / `nearest` / `strict`). | `motion`, `metrics_json`, `summary` |
| **`NatuPyPromptGateAndInject`** | Zero-VRAM EN/JA auto-gate with shared fail-closed minor guard, `0 mL` passthrough, optional `allow_male_subjects`, and zero-number visual prose. | `prompt`, `applied`, `gate_reason`, `physics_clause`, `metrics_json` |
| **`NatuPyTrackAndAnalyze`** | Shot-cut segmentation, ONNX/external-passthrough/manual perception (optional `person_mask` & `bg_lock_mode`), 3-frame persistence, `#0/#1` labels, camera stabilization, continuous yaw, 180° back-view & fail-closed weights. | `track`, `occlusion_mask_out`, `track_debug`, `has_eligible_subject`, `track_json` |
| **`NatuPySemanticAdvisor`** | Optional multi-shot loopback VLM/LLM advisor (`systemone` for `d1-2B`, `chat_json`, or `auto`) with `safety_strict` fail-closed mode. | `advice`, `advice_json` |
| **`NatuPyPhysicsWarpV2V`** | Dual-side canonical-TPS warp (`0.0–984.55 mL`), `AlphaROI` `bg_lock` (optional `person_mask` & `bg_lock_mode`), `det J >= 0.20` guard, hybrid occlusion remap, multi-person support, and dual `bust_mask` + `latent_mask`. | `images`, `bust_mask`, `debug_preview`, `applied`, `gate_reason`, `telemetry_json`, `latent_mask`, `needs_stage2` |
| **`NatuPyCompositeStage2`** | ComfyUI lazy `1x` Stage-2 compositor with boundary-ring low-frequency color match. | `images`, `used_stage2` |
| **`NatuPyMotionPreview`** | Pure-OpenCV 3-panel waveform diagnostic plot (`Thorax Y`, `N3/U3/B3 dY`, `N3 dZ`). | `image`, `summary`, `metrics_json` |

---

## Installation & Offline / Custom Model Cache

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/hibalos/ComfyUI-NatuPy.git
cd ComfyUI-NatuPy
pip install -r requirements.txt
```

- **Pure CPU, zero PyTorch required**: installs `numpy`, `scipy`, `opencv-python-headless` (OpenCV 4 & 5 compatible), `onnxruntime`, and pinned `NatuPy @ dfc65a6`.
- **Model cache resolution order**:
  1. Explicit `--model-dir` / `model_dir=` argument
  2. `$NATUPY_MODEL_DIR`
  3. `$XDG_CACHE_HOME/natupy/models`
  4. `~/.cache/natupy/models`
- **Offline mode**: set `NATUPY_OFFLINE=1` (or pass `--offline`). Never hits the network; raises `ModelUnavailableError` listing exact cache path, URLs, and expected SHA-256 checksums if any required model is absent or corrupted.

### Standalone 1-Command Pure-CPU CLI

```bash
# 1. Inspect #0/#1 multi-person tracks & view angles read-only
natupy-warp input.mp4 --inspect --debug-out inspect.mp4 --print-json

# 2. Warp an adult AI/CG video (pure CPU ONNX auto-cached on first use, audio copied via ffmpeg)
natupy-warp input.mp4 -o output.mp4 --guide-out verify.mp4 \
  --volume 534.21 --condition none --warp-mode additive \
  --confirm-adult --confirm-cg

# 3. Zero-download run using external pose JSON + person mask (or --bg-lock-mode off)
natupy-warp input.mp4 -o output.mp4 \
  --pose-json pose.json --person-mask person_matte.mp4 --offline \
  --volume 400 --condition bra --confirm-adult --confirm-cg

# 4. Multi-shot semantic advisor in strict fail-closed mode
natupy-warp input.mp4 -o output.mp4 \
  --advisor-url http://127.0.0.1:8080 --advisor-safety-strict \
  --volume 400 --condition bra --confirm-adult --confirm-cg

# 5. Animate a single still image -> MP4 canvas
natupy-warp character.png -o bounce.mp4 --volume 400 --condition bra \
  --activity jump_rope --frames 48 --fps 24 --confirm-adult --confirm-cg
```

---

## Optional `LiquidAI/d1-2B` Setup for `NatuPySemanticAdvisor`

```bash
llama-server -hf LiquidAI/d1-2B-GGUF:Q8_0 \
  -ngl 0 --no-mmproj-offload -b 8192 -ub 8192 --host 127.0.0.1 --port 8080
```
Server-side environment variables (never stored in workflow JSON): `NATUPY_ADVISOR_API_KEY`, `NATUPY_LLM_API_KEY`, `NATUPY_ALLOW_REMOTE_ADVISOR=1`, `NATUPY_ALLOW_REMOTE_LLM=1`, `NATUPY_ADVISOR_ALLOWED_ORIGINS`, `NATUPY_LLM_ALLOWED_ORIGINS`.

---

## Development & Tests

```bash
pip install -e ".[dev]"
pytest -v
```

## License & Attribution

- **ComfyUI-NatuPy**: [MIT License](LICENSE)
- **Upstream NatuPy**: [MIT License](https://github.com/mino-minomushi/NatuPy/blob/main/LICENSE) — `Copyright (c) 2026 るー (@ru__ru__ru__ru)`.
- **Auto-cached Apache-2.0 ONNX models** (`YOLOX-nano HumanArt`, `RTMPose-s Body7`, `PP-HumanSegV2-Lite FP32` — not vendored in git): see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for license and upstream dataset notes.
