# ComfyUI-NatuPy

[日本語 README](README.ja.md)

ComfyUI custom nodes & standalone pure-CPU CLI (`v0.3.0`) integrating **[NatuPy](https://github.com/mino-minomushi/NatuPy)** (adult-only, FEM-fitted 19-point secondary chest physics, MIT License) via a **4-layer pure-CPU ONNX perception architecture** (`31.77 MB` Apache-2.0 stack, **zero PyTorch**, **zero GPU**, OpenCV 4 & 5 compatible) for AI video generation pipelines (MiniMax-H3 / `ComfyUI-Mie-Tela`, Wan, LTX, HunyuanVideo) or 1-command CLI post-processing.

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
     - Auto-downloaded atomically over HTTPS on first standalone use into `$NATUPY_MODEL_DIR` → `$XDG_CACHE_HOME/natupy/models` → `~/.cache/natupy/models` with mandatory SHA-256 verification and strict `NATUPY_OFFLINE=1` / `--offline` mode. All ONNX Runtime sessions are explicitly closed right after Layer 1 completes to minimize peak RAM.
   - **ComfyUI Zero-Download Direct Pass-Through (`ExternalPassthroughBackend`)**:
     - Supplying `pose_keypoints` / `pose_keypoints_json` (COCO-17 / OpenPose-18 / Body-25 / WholeBody-133) **skips YOLOX & RTMPose completely**.
     - Pairing it with optional external `person_mask` (`MASK`) — or setting `bg_lock_mode` to `"external_only"` / `"off"` — runs end-to-end with **zero `onnxruntime` import and zero model downloads**.
   - **Manual ROI (`ManualPerceptionBackend`)**: Reference-anchored multi-patch manual ROI tracking with multi-scale zoom, full-resolution forward-backward verification, and strict lost-latch fail-closed safety (plus optional ROI `PP-HumanSegV2-Lite` matte).
2. **Layer 2 — Temporal, Kinematics & Cadence (`natupy_comfy/temporal/`)**:
   - Shot-cut segmentation (`shots.py`), view-independent 1-to-1 Hungarian tracklet association with 3-frame persistence (`tracklet.py`), head-turn-resistant continuous `yaw(t)` with **true 180° shoulder-swap back-view suppression**, bounded matte-guided anterior chest registration on side/3-4 views, raised-arm `w_pose` (`kinematics.py`), RANSAC similarity camera stabilization + pan-drift guard (`camera.py`), foreground 2s/3s stepped animation cadence detection (`cadence.py`), real COCO-17 elbow/wrist occlusion capsules + DIS outlier blobs (`occlusion.py`), and the **6-trigger Low-Confidence Frame Zero-Decay state machine** (`fail_closed.py`).
3. **Layer 3 — Physics (`natupy_comfy/physics.py`)**:
   - Dual-side (`L` + `R`) vectorized NatuPy FEM-fitted stepper (`0.0–984.55 mL`, `none` / `bikini` / `bra` / `sports`, `softness`, `damping`, C2-smooth preroll with zero startup impulse).
4. **Layer 4 — Warp & Composite (`natupy_comfy/warp/` + `composite.py`)**:
   - Volume- and condition-independent canonical single-side TPS lattice (`tps.py`) + **16-step damped Picard inverse** (eliminating high-displacement foldovers) + **shape-first premultiplied foreground-over-clean-plate compositing** (`bg_lock_mode="auto"`, letting the actual bust silhouette move naturally while keeping untouched background pixels bit-identical `0/255` and compositing occluders cleanly on top), strict pixel-exclusion `bg_lock` modes (`"external_only"` / `"strict_interior"`), localized border Jacobian damping + inviolable IEEE-754/float64 4-corner `det J >= 0.20` guard (`jacobian.py`), still-image canvas with strict `outside_mask == 0` (`still.py`), and lazy 1× Stage-2 color-matched compositor (`composite.py`).

![v0.3.0 Pure-CPU ONNX Perception Showcase (Pose + Person-ROI Seg across Photo, Anime, 180° Back-View, Multi-Person, and Dark Neon Anime)](docs/v030_onnx_perception_showcase.png)

### Background Lock Modes (`bg_lock_mode`)

| Mode | Behavior | Recommended Use |
|---|---|---|
| **`auto`** *(default)* | View-aware on internal ONNX mattes: uses **shape-first premultiplied foreground-over-clean-plate compositing** on profile / 3/4 views (`\|yaw\| >= 45°`, letting the bust silhouette move while keeping untouched background bit-identical `0/255`) and smooth collar/sleeve-pinned interior `bg_lock` on frontal views (`\|yaw\| < 45°`, eliminating waist/collar distortion). On explicit external `person_mask`, enforces strict native-resolution exclusion. Fails closed if a cached track lacks mattes. | General photo & 2D anime videos (front, 3/4, side) |
| **`external_only`** | Strictly requires an explicit `person_mask` (or cached external matte), preserving every `person_mask <= 0` pixel (including 1-px holes) bit-identically. Fails closed (`SKIPPED_MATTE_COLLAPSE`) if no external mask is provided. | ComfyUI workflows with SAM2 / BiRefNet / custom mattes |
| **`strict_interior`** | Uses ONNX `PP-HumanSegV2-Lite` with scale-aware interior distance-transform damping so every original background pixel stays bit-identical `0/255` (silhouette contour remains pinned). | Strict original-pixel-boundary interior-only edits |
| **`off`** | Disables background lock and ignores `person_mask`. | Pre-masked crops / ablation testing |

> **Known Layer 4 (2D TPS Warp) Limitations in `v0.3.0`**
> - **Extreme high-amplitude unrestrained side profiles** (e.g., `743–985 mL` / `none`, `> 35–40 px` upward bounce) can show upper-silhouette compression / angular contour deformation and Jacobian amplitude saturation under 2D Thin-Plate Spline warping. Use conservative `--warp-strength`, `--bg-lock-mode strict_interior`, or downstream ComfyUI `latent_mask` Stage-2 refinement when `needs_stage2=True`.
> - **Continuous turning shots crossing `~45°` or `~70°` yaw** can exhibit a visible transition between frontal/profile compositing (`45°`) or joint/single-side TPS bases (`70°`).
> - A unified, zero-yaw-switch **3D-projected diffeomorphic SVF + temporal clean-plate** Layer 4 renderer is planned for **`v0.4.0`**.

### Optional Multi-Shot Semantic Advisor (`natupy_comfy/advisor.py`)
- **100% optional** (`enabled=False` default → zero network).
- Evaluates **every eligible shot** (4 crops + 1 full frame per shot; union bbox on multi-person shots; bounded `max_shots_budget=16`).
- **Global Safety Escalation**: `possible_under_18` in **any** shot hard-vetoes the **entire video** (`allow=False`, `strength_cap=0.0`).
- **Per-Shot Semantic Isolation**: `rigid_armor_or_heavy_coat`, `non_living_subject`, `garment_support`, and `cautious_occlusion` apply strictly per shot.
- **`safety_strict` (`BOOLEAN` / `--advisor-safety-strict`)**: Fails closed across all shots on connection error, timeout, malformed JSON, uninspected subjects, temporally disjoint retracking, or over-budget shots; tightens `possible_under_18` threshold `0.20 → 0.10`.

---

## Included Nodes (`NatuPy/Physics` — 7 Nodes)

| Node | Purpose | Key Outputs |
|---|---|---|
| **`NatuPySimulate`** | Dual-side (`L` + `R`) NatuPy simulator (`0.0–984.55 mL`, `interpolate` / `nearest` / `strict`). | `motion`, `metrics_json`, `summary` |
| **`NatuPyPromptGateAndInject`** | Zero-VRAM EN/JA auto-gate with shared fail-closed minor guard, `0 mL` passthrough, optional `allow_male_subjects`, and zero-number visual prose. | `prompt`, `applied`, `gate_reason`, `physics_clause`, `metrics_json` |
| **`NatuPyTrackAndAnalyze`** | Shot-cut segmentation, ONNX/external-passthrough/manual perception (optional `person_mask` & `bg_lock_mode`), 3-frame persistence, `#0/#1` labels, camera stabilization, continuous yaw, 180° back-view & fail-closed weights. | `track`, `occlusion_mask_out`, `track_debug`, `has_eligible_subject`, `track_json` |
| **`NatuPySemanticAdvisor`** | Optional multi-shot loopback VLM/LLM advisor (`systemone` for `d1-2B`, `chat_json`, or `auto`) with `safety_strict` fail-closed mode. | `advice`, `advice_json` |
| **`NatuPyPhysicsWarpV2V`** | Dual-side canonical-TPS warp (`0.0–984.55 mL`), shape-first silhouette compositing / `AlphaROI` `bg_lock`, `det J >= 0.20` guard, hybrid occlusion remap, multi-person support, and dual `bust_mask` + `latent_mask`. | `images`, `bust_mask`, `debug_preview`, `applied`, `gate_reason`, `telemetry_json`, `latent_mask`, `needs_stage2` |
| **`NatuPyCompositeStage2`** | ComfyUI lazy `1x` Stage-2 compositor with boundary-ring low-frequency color match. | `images`, `used_stage2` |
| **`NatuPyMotionPreview`** | Pure-OpenCV 3-panel waveform diagnostic plot (`Thorax Y`, `N3/U3/B3 dY`, `N3 dZ`). | `image`, `summary`, `metrics_json` |

![NatuPy Motion Waveform Preview (450 mL interpolated none, jump rope)](docs/motion_preview_example.png)

---

## Verified Real-Video Benchmarks & Edge-Case Matrix (`v0.3.0`, Pure CPU)

### 1. End-to-End Pure-CPU CLI Performance & Peak RSS (Fresh Subprocess, Zero PyTorch, Zero GPU)

Measured end-to-end with `natupy-warp` (`743.54 mL`, `none`, `additive`, `bg_lock_mode=auto`, H.264 `libx264` + audio copy, OpenCV 5.1, `onnxruntime 1.32`, `OPENBLAS_NUM_THREADS=1`):

| Clip | Resolution / Frames | v0.2.6 (OpenCV Haar/GrabCut) | **v0.3.0 (Pure-CPU ONNX)** | Notes |
|---|---|---:|---:|---|
| **Side Jump Rope (`O1_side`)** | `960×544`, 124f (5.2s) | `12.9s` / `472.8 MiB` | **`12.64s` / `459.2 MiB`** | Lower RSS; silhouette plate moves outer chest (`wall = 0/255`) |
| **Portrait Photo (`final.mp4`)** | `720×1280`, 192f (8.0s) | `~28s` / `1,197.6 MiB` | **`27.86s` / `872.7 MiB`** | **`-325 MiB` Peak RSS**; joint L+R TPS + pinned collar/sleeves |
| **Portrait Anime (`anime1`)** | `720×1280`, 192f (8.0s) | Manual ROI required (`0` Haar detections) | **`31.69s` / `831.1 MiB`** | **100% automatic** ONNX detection & ROI segmentation |

### 2. Monotonic Volume Sweep (`0.0 → 984.55 mL`, Side Jump Rope, Frame 10)

Every tile below shows the **exact same frame (`f=10`)** and **frame-local rendered `N3` displacement** (`dY`, screen-up negative) with a fixed volume-independent yellow `REF` line. Untouched background wall pixels (`x >= 590`) have **`0/255` diff** and `outside_mask = 0.0000` across all volumes (note: `100 mL` raw peak falls cleanly below `O1_side`'s static deadband and is skipped bit-identically).

| Volume (`none`, `additive`) | `f=10` Rendered `N3 dY` | `f=10` Effective `eff` | Clip Max `eff` | Min `det J` (float64) | Outside Mask Diff |
|---|---:|---:|---:|---:|---:|
| `0 mL` (Passthrough) | `0.0 px` | `0.0 px` | `0.0 px` | `1.000` | `0.0000` |
| `200 mL` | `-2.6 px` | `3.0 px` | `8.5 px` | `0.870` | `0.0000` |
| `300 mL` | `-7.7 px` | `8.0 px` | `13.4 px` | `0.779` | `0.0000` |
| `534.21 mL` | `-23.3 px` | `24.2 px` | `29.6 px` | `0.606` | `0.0000` |
| `743.54 mL` | `-35.0 px` | `36.4 px` | `42.2 px` | `0.532` | `0.0000` |
| `984.55 mL` | **`-37.6 px`** | **`39.4 px`** | **`49.5 px`** | **`0.449`** | **`0.0000`** |

![0 to 984.55 mL Side-View Monotonic Shape-First Sweep](docs/verification_0_to_985ml_sweep.png)

### 3. Garment Support Conditions (`sports` / `bra` / `bikini` / `none`) & `softness` Ordering

| Setting (`O1_side`, `f=10`) | `f=10` Rendered `N3 dY` | `f=10` Effective `eff` | Clip Max `eff` | Min `det J` |
|---|---:|---:|---:|---:|
| `743.54 mL` — **`sports`** | `-13.9 px` | `14.1 px` | `16.9 px` | `0.684` |
| `743.54 mL` — **`bra`** | `-17.0 px` | `17.6 px` | `23.7 px` | `0.678` |
| `743.54 mL` — **`bikini`** | `-29.9 px` | `30.7 px` | `35.3 px` | `0.582` |
| `743.54 mL` — **`none`** | `-35.0 px` | `36.4 px` | `42.2 px` | `0.532` |
| `534.21 mL` — `bra`, **`softness=1.0`** | `-7.0 px` | `7.7 px` | `12.8 px` | `0.790` |
| `534.21 mL` — `bra`, **`softness=1.8`** | `-18.6 px` | `19.9 px` | `23.6 px` | `0.710` |

![Garment Support Conditions (sports/bra/bikini/none) and Softness Comparison](docs/verification_conditions_and_softness.png)

### 4. 9-Pattern Photo & Anime Verification Matrix (`v0.3.0`)

| Pattern | Detection (`OnnxCpuBackend`) | Verified Behavior | Outside Mask Diff |
|---|---|---|---:|
| **P1: Front Jog (Photo)** | `onnx_yolox_rtmpose` (`front`) | Joint L+R warp (`600 mL bra`, `dY=-9.7px`, `eff=12.6px`, `detJ=0.24`), RANSAC camera comp | `0.0000` |
| **P2: Static Stand (Photo)** | `onnx_yolox_rtmpose` (`front`) | `SKIPPED_STATIC_DEADBAND` — bit-identical passthrough (`0/255`) | `0.0000` |
| **P3: Hand Occlusion (Photo)** | `onnx_yolox_rtmpose` + occ | Forearms protected cleanly (`600 mL bra`, `eff=9.1px`, `detJ=0.34`, `0` arm distortion) | `0.0000` |
| **P4: 180° Back-View Turn** | `onnx_yolox_rtmpose` (`back`) | True shoulder-swap back-view suppression: **`56/124f` exact `w_yaw=0.0`** (`0/255`) | `0.0000` |
| **P5: 2 Adults Photo** | `onnx_yolox_rtmpose` (`ppl=2`) | Fail-closed `SKIPPED_MULTI_PERSON_NO_TARGET` by default (`0/255` diff) | `0.0000` |
| **P6: Side Jump Rope (Photo)** | `onnx_yolox_rtmpose` (`side_right`) | Forearm-rejected anterior apex registration + silhouette plate (`743.54 mL none`, `dY=-39.1px`, `eff=42.2px`, `detJ=0.53`) | `0.0000` |
| **P7: 720p Portrait Photo** | `onnx_yolox_rtmpose` (`front`) | Joint L+R bounce (`743.54 mL none`, `dY=-60.2px`, `eff=63.2px`, `detJ=0.21`), pinned collar/sleeves | `0.0000` |
| **P8: 720p Portrait Anime** | `onnx_yolox_rtmpose` (100% AUTO) | Fully automatic anime detection + ROI seg (`743.54 mL none`, `dY=-51.7px`, `eff=57.4px`, `detJ=0.21`) | `0.0000` |
| **P9: 2 Anime Adults (`A3`)** | `onnx_yolox_rtmpose` (`ppl=2`) | Fail-closed `SKIPPED_MULTI_PERSON_NO_TARGET` on 2D anime (`0/255` diff) | `0.0000` |

![Verified 9-Pattern Photo & Anime Matrix (v0.3.0)](docs/verification_patterns_matrix.png)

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

### Standalone 1-Command Pure-CPU CLI (No ComfyUI or PyTorch Required)

```bash
pip install git+https://github.com/hibalos/ComfyUI-NatuPy.git

# 1. Inspect #0/#1 multi-person tracks & view angles read-only
natupy-warp input.mp4 --inspect --debug-out inspect.mp4 --print-json

# 2. Warp an adult AI/CG video (pure CPU ONNX auto-cached on first use, audio copied via ffmpeg)
natupy-warp input.mp4 -o output.mp4 --guide-out verify.mp4 \
  --volume 534.21 --condition none --warp-mode additive \
  --confirm-adult --confirm-cg

# 3. Customize support condition, softness (1.0..2.0), and damping (0.25..1.0)
natupy-warp input.mp4 -o output.mp4 \
  --volume 534.21 --condition bikini --softness 1.4 --damping 0.7 \
  --warp-mode additive --confirm-adult --confirm-cg

# 4. Zero-download run using external pose JSON + person mask (or --bg-lock-mode off)
natupy-warp input.mp4 -o output.mp4 \
  --pose-json pose.json --person-mask person_matte.mp4 \
  --bg-lock-mode external_only --offline \
  --volume 400 --condition bra --confirm-adult --confirm-cg

# 5. Multi-shot semantic advisor in strict fail-closed mode
natupy-warp input.mp4 -o output.mp4 \
  --advisor-url http://127.0.0.1:8080 --advisor-safety-strict \
  --volume 400 --condition bra --confirm-adult --confirm-cg

# 6. Animate a single still image -> MP4 canvas
natupy-warp character.png -o bounce.mp4 --volume 400 --condition bra \
  --activity jump_rope --frames 48 --fps 24 --confirm-adult --confirm-cg
```

---

## Node Connection Guide (Real ComfyUI Screenshots)

Ready-to-import workflows live in [`examples/`](examples/). All safety confirmation switches (`confirm_adult_character`, `confirm_generated_or_cg`) default to `False` in exported JSONs.

### 1. Standard V2V / Anime Self-Refine + Lazy Stage-2 Hook (Recommended)
![ComfyUI Standard V2V Node Connection Guide (workflow_02)](docs/workflow_02_v2v_connection.png)

### 2. Auto-Gated Prompt Physics + Dual-Side Waveform Preview
![ComfyUI Prompt Gate and Waveform Preview Connection Guide (workflow_01)](docs/workflow_01_prompt_preview.png)

### 3. Optional Zero-VRAM CPU Semantic Advisor (`LiquidAI/d1-2B`)
![ComfyUI Optional CPU Semantic Advisor Connection Guide (workflow_03)](docs/workflow_03_semantic_advisor.png)

### Optional `LiquidAI/d1-2B` Setup for `NatuPySemanticAdvisor`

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
