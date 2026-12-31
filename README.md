# ComfyUI-NatuPy

[日本語 README](README.ja.md)

ComfyUI custom nodes (`v0.2.6`) integrating **[NatuPy](https://github.com/mino-minomushi/NatuPy)** (adult-only, FEM-fitted 19-point secondary chest physics, MIT License) into modern AI video generation workflows (MiniMax-H3 / `ComfyUI-Mie-Tela`, Wan, LTX, HunyuanVideo, or any ComfyUI V2V pipeline).

> **Important Scope & Safety Notice**
> - **Adult AI-generated / CG characters only**: NatuPy models adult anatomy exclusively (`adult=True`). `NatuPyPhysicsWarpV2V` requires **both** `confirm_adult_character=True` **and** `confirm_generated_or_cg=True` (default `False` for both) — intended strictly for AI-generated, CG, or animated characters, NOT real non-consenting people.
> - **Shared Fail-Closed Minor Guard**: Both `NatuPyPromptGateAndInject` (including re-checking `rule_plus_llm` rewritten outputs) and `NatuPyPhysicsWarpV2V` run a non-overridable guard (`check_minor_guard`) that blocks underage numeric/spelled ages (`< 18`), hyphenated school terms, and mixed-group minor cues even alongside adult terms.
> - **FEM surrogate, not human measurement**: NatuPy (`dfc65a6`) is fitted to adult finite-element simulations, not measured human data. Do not use outputs for medical judgment or garment performance claims.

---

## Architecture (`v0.2.6` — 7 Modular Nodes)

1. **Default Pure-2.5D Canonical-TPS Warp (Zero Extra Diffusion Pass)**:
   - `NatuPyTrackAndAnalyze` segments shot cuts (zero cross-cut bleed), handles view-independent detection/tracking/cross-detector arbitration (so `view_angle` overrides never alter `person_count` or selected identity), fails closed on multi-person scenes, detects photorealistic faces (OpenCV Haar), anime/illustration faces (bundled MIT `lbpcascade_animeface.xml`), standing full-body subjects (HOG), and warm-brown-hair-separated skin fallbacks, estimates yaw-invariant vertical `px_per_mm`, continuous `yaw(t)`, raised-arm guards, reference-anchored manual ROI tracking with tracking-loss zero-warp safety, foreground-specific 2s/3s/mixed-cadence limited-animation detection (keeping panning backgrounds 24 fps smooth while eliminating staircase drives), camera-compensated 3D thorax drives with parallax spike/pan attenuation, SNR-gated observed bust motion, and occlusion masks (external `MASK` or built-in yaw-ordered capsules + DIS outlier blobs).
   - `NatuPyPhysicsWarpV2V` simulates **both** `side="L"` and `side="R"` `SwayModel`s per shot (projecting horizontal side-view velocity into fore-aft `drive[2]` via `R(yaw)^T` and rendering the true camera-facing side), reuses held-drawing local deformation deltas on limited-animation hold frames while still compositing current-frame backgrounds/occluders/safety gates, applies GrabCut foreground background-locking (`bg_lock`) in both automatic and `roi_mode="manual"` (manual mode preserves the user's exact `f=0` anchor and defaults `view_angle="auto"` to `"front"`), evaluates a precomputed canonical TPS linear basis with displacement-field tapering (zero alpha-blend double edges), enforces a strict **`det J >= 0.2`** Jacobian fold-over guard, demodulates existing Stage-1 bust motion (`warp_mode="residual"`), and passes static/noise-floor clips through bit-identically.
2. **Optional Damage-Driven Lazy Stage-2 Repair**:
   - `NatuPyPhysicsWarpV2V` sets `needs_stage2=True` **only** when real warp damage occurs (`det J` clamped, disoccluded hole area `> 4%`, profile silhouette tear, or `B == 1` still-image canvas) — never on a fixed pixel amplitude threshold.
   - `NatuPyCompositeStage2` uses ComfyUI lazy evaluation (`check_lazy_status`) so Stage-2 V2V sampling is skipped completely when `needs_stage2=False`. When triggered, it applies boundary-ring low-frequency color matching and composites at `1x` native resolution through `bust_mask` (`chest * (1 - occluder)`), while the Stage-2 sampler receives the generous VAE-stride-grouped `latent_mask` (never cutting occluders out). *(Do NOT attach `PreviewImage` directly to the lazy Stage-2 branch, or ComfyUI will eagerly execute it.)*
3. **Optional Zero-VRAM Semantic Advisor (`NatuPySemanticAdvisor`)**:
   - Stdlib-only HTTP client (`urllib.request`, proxies & `3xx` redirects disabled, 1 MiB response bound) targeting a local CPU server (`127.0.0.1` loopback by default; optional bearer token via server-side env var `NATUPY_ADVISOR_API_KEY`; non-loopback endpoints require server-side env var `NATUPY_ALLOW_REMOTE_ADVISOR=1`).
   - Strictly **monotonic veto** (`final = min(rules, advice)`): safety vetoes (`rigid_armor_or_heavy_coat`, `non_living_subject`, low-threshold safety veto) are evaluated independently first and preserved even if `garment_support` is malformed; can only tighten garment mobility (`sports` / `bra` / `bikini` — never infers `none`) or enable cautious occlusion fading (`resting_contact_occlusion`). Fails cleanly to deterministic rules (`on_unavailable="use_rules"`) when offline.

---

## Included Nodes (`NatuPy/Physics` — 7 Nodes)

| Node | Purpose | Key Outputs |
|---|---|---|
| **`NatuPySimulate`** | Dual-side (`L` + `R`) NatuPy simulator (`0.0–984.55 mL`, `interpolate` / `nearest` / `strict`; `0–100 mL` scales linearly from `100 mL`) at `>= 60 Hz`. | `motion`, `metrics_json`, `summary` |
| **`NatuPyPromptGateAndInject`** | Zero-VRAM EN/JA auto-gate with shared fail-closed minor guard, `0 mL` passthrough, optional `allow_male_subjects` (adult pectoral humor prose), zero-number visual prose & re-guarded optional LLM blend. | `prompt`, `applied`, `gate_reason`, `physics_clause`, `metrics_json` |
| **`NatuPyTrackAndAnalyze`** | Shot-cut segmentation, multi-source pose/Haar/skin detection with `#0/#1` debug labels, multi-person fail-closed (or `track_all_people=True`), camera stabilization, continuous yaw, SNR-gated observed motion & occlusion mask. | `track`, `occlusion_mask_out`, `track_debug`, `has_eligible_subject`, `track_json` |
| **`NatuPySemanticAdvisor`** | Optional loopback VLM/LLM advisor (`systemone` for `d1-2B`, `chat_json` for OpenAI-compatible VLMs, or `auto`) with monotonic veto & `IS_CHANGED` probe. | `advice`, `advice_json` |
| **`NatuPyPhysicsWarpV2V`** | Dual-side canonical-TPS warp (`0.0–984.55 mL`), `det J >= 0.2` guard, hybrid occlusion remap, residual demodulation, optional `multi_person_mode="all_confirmed_adults"` + `per_track_volumes_json`, and dual `bust_mask` + `latent_mask`. | `images`, `bust_mask`, `debug_preview`, `applied`, `gate_reason`, `telemetry_json`, `latent_mask`, `needs_stage2` |
| **`NatuPyCompositeStage2`** | ComfyUI lazy `1x` Stage-2 compositor with boundary-ring low-frequency color match (`stage2_images` evaluated only when `needs_stage2=True`). | `images`, `used_stage2` |
| **`NatuPyMotionPreview`** | Pure-OpenCV 3-panel waveform diagnostic plot (`Thorax Y`, `N3/U3/B3 dY`, `N3 dZ`) for `PreviewImage`. | `image`, `summary`, `metrics_json` |

![NatuPy Motion Waveform Preview (450 mL interpolated none, jump rope)](docs/motion_preview_example.png)

---

## Verified Real-Video Benchmark & Edge-Case Matrix (`v0.2.1`)

All 7 nodes were verified on diverse `960x544` (`24 fps`, `124 frames`) real AI-generated videos using the documented `pip install -r requirements.txt` stack (`opencv-python 4.x`, zero external pose JSONs required, CPU-only tracking + warp, strict 4-corner pixel `det J >= 0.20`, and `0.0000` outside-mask pixel leakage). When Haar cascades or HOG are unavailable (e.g., Debian system OpenCV or OpenCV 5.0), the tracker automatically falls back to HOG and/or foreground-separated skin tracking.

### 1. Continuous Volume Sweep (`0.0 → 984.55 mL`, Side Jump Rope)
- **`0 mL` (`residual`, default)**: actively counter-dampens existing Stage-1 bounce toward zero (including inside `per_track_volumes_json`).
- **`0 mL` (`additive`)**: bit-identical passthrough (`0.0 px` added; useful in `per_track_volumes_json` to leave a track completely untouched).
- **`100 → 984.55 mL` (`none`)**: strictly monotonic peak effective pixel displacement (`eff`: `0.0 → 3.4 → 13.0 → 30.4 → 37.4 → 38.8 px`) and `p95` visual ROI shift (`0.0 → 6.4 → 14.6 → 28.3 → 29.6 → 35.4`) under strict 4-corner `det J >= 0.20` and `outside_mask = 0.0000`.

![0 to 984.55 mL Side-View Zoomed Sweep](docs/verification_0_to_985ml_sweep.png)

### 2. Diverse Real-Video Pattern Matrix (8 Patterns)

| Pattern | Detection / Gate (`opencv-python 4.x`) | Behavior Verified | Outside Mask Diff |
|---|---|---|---:|
| **P1: Front Jog (Moving Camera)** | `opencv_haar` (`front`) | Independent dual L+R warp (`400 → 744 mL` monotonic increase), RANSAC camera comp | `0.0000` |
| **P2: Static Standing** | `opencv_haar` (`front`) | Static deadband skips default `bra` `residual` warp — 100% bit-identical passthrough | `0.0000` |
| **P3: Hands Crossing Chest** | `opencv_haar` + DIS occ | Red DIS occlusion mask protects crossed forearms, resumes smoothly when arms open | `0.0000` |
| **P4: 180° Turn / Back View** | `opencv_haar` + HOG gap bridge + face turn guard | Drift-free anchor + best-effort `w_yaw → 0.0` back-view fade via face-skin continuity (DWPose/OpenPose keypoints with `view_angle=auto` recommended for reliable back-view suppression under bright backlit hair) | `0.0000` |
| **P5: Two Adults Side-by-Side** | `opencv_haar` (`ppl=2`) | Default fails closed with `#0/#1` overlay; `all_confirmed_adults` applies per-track mL (`#0=0 mL` untouched in `additive`, `#1=744 mL` warped) | `0.0000` |
| **P6: Adult Male Humor Mode** | `allow_male_subjects=True` (`opencv_haar`, `side_right`) | Default skips male-only prompts; opt-in enables adult pectoral prose + side-profile pectoral warp (hard minor guard remains strict) | `0.0000` |
| **P7: Hard Scene Cut (3 Shots)** | `detect_shot_cuts` (`shots=3`) | Zero cross-cut bleed: Non-human (`diff=0.0000`) → Front Jog (warped) → Static Stand (`diff=0.0000`) | `0.0000` |
| **P8: Non-Human Clip** | Auto gate (`ppl=0`) | Cleanly skipped (`applied=False`, bit-identical) | `0.0000` |

![Verified 6-Pattern Real-Video Matrix](docs/verification_patterns_matrix.png)

---

## Installation

Keep dependencies minimal (4 packages only, no bundled weights):
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/hibalos/ComfyUI-NatuPy.git
cd ComfyUI-NatuPy
pip install -r requirements.txt
```

### Standalone CLI (No ComfyUI or PyTorch Required)
The core physics, tracking, safety gate, and warp engine run on pure CPU (`numpy` / `scipy` / `opencv-python` / `NatuPy`) without ComfyUI or PyTorch. Install with `pip install -e .` (or run `python -m natupy_comfy.cli`) to process MP4 videos or still images directly from the terminal (audio streams are copied losslessly when `ffmpeg` is on `PATH`):

```bash
# 1. Inspect #0/#1 multi-person tracks & view angles read-only (no warp applied)
natupy-warp input.mp4 --inspect --debug-out inspect.mp4 --print-json

# 2. Warp an adult AI/CG video (with scientific ruler/heatmap/waveform verification video)
natupy-warp input.mp4 -o output.mp4 --guide-out verify.mp4 \
  --volume 534.21 --condition none --warp-mode additive \
  --confirm-adult --confirm-cg

# 3. Multi-person per-track mL (#0 untouched in additive, #1 warped at 743.54 mL)
natupy-warp two_adults.mp4 -o output.mp4 \
  --multi-person all_confirmed_adults \
  --per-track-volumes '{"0": 0, "1": {"volume_ml": 743.54, "condition": "none"}}' \
  --warp-mode additive --confirm-adult --confirm-cg

# 4. Animate a single still image -> MP4 canvas
natupy-warp character.png -o bounce.mp4 --volume 400 --condition bra \
  --activity jump_rope --frames 48 --fps 24 --confirm-adult --confirm-cg

# 5. Translate a prompt only (no video needed)
natupy-warp --prompt-only --prompt "An adult woman in her twenties jumping rope in a gym." \
  --volume 534 --condition none --confirm-adult
```

- All CLI commands enforce the exact same fail-closed defaults as the ComfyUI nodes (`--confirm-adult` + `--confirm-cg` required to warp, hard EN/JA minor guard, loopback-only optional `--advisor-url`, and refusal to overwrite input files in-place).

### Optional: Running `LiquidAI/d1-2B` on CPU for `NatuPySemanticAdvisor`
**Not required for normal use:** `workflow_01` and `workflow_02` (and all verification results above) run 100% standalone on CPU with zero external models. Enable `NatuPySemanticAdvisor` only if you want an extra monotonic safety/edge-case brake that automatically reduces or vetoes warps on rigid armor/heavy coats, mannequins/statues/robots, static resting contact occlusion, mismatched garment support, or visual under-18 risk.

Run `llama-server` (`llama.cpp`) strictly on CPU (0 GPU VRAM impact on video diffusion) on loopback port `8080`:
```bash
llama-server -hf LiquidAI/d1-2B-GGUF:Q8_0 \
  -ngl 0 --no-mmproj-offload -b 8192 -ub 8192 --host 127.0.0.1 --port 8080
```
- You can also use `:Q4_K_M` for a smaller footprint, or connect an existing local VLM (Ollama / LM Studio / `Qwen3-VL-2B` / `LFM3-VL-2B`) using `backend="chat_json"` (or `"auto"`).
- Enable `NatuPySemanticAdvisor` with `base_url="http://127.0.0.1:8080"`, `model="d1-2B"`, `backend="systemone"` (or `"auto"` for automatic fallback to `/v1/chat/completions`).
- Server-side environment variables (never stored in workflow JSON): `NATUPY_ADVISOR_API_KEY` (optional advisor bearer token), `NATUPY_LLM_API_KEY` (optional `NatuPyPromptGateAndInject` LLM bearer token), `NATUPY_ALLOW_REMOTE_ADVISOR=1` / `NATUPY_ALLOW_REMOTE_LLM=1` (opt-in for non-loopback endpoints), and `NATUPY_ADVISOR_ALLOWED_ORIGINS` / `NATUPY_LLM_ALLOWED_ORIGINS` (comma-separated origin allowlist required before sending bearer tokens to non-loopback endpoints).
- **License notice for external Liquid AI models**: `LiquidAI/d1-2B` and `LFM` weights are **not** bundled or installed by `ComfyUI-NatuPy`; if you choose to download and run them separately, review the **LFM Open License v1.0** terms before use.

---

## Node Connection Guide (Real ComfyUI Screenshots)

Every workflow JSON in `examples/` can be dragged and dropped straight onto the ComfyUI canvas. After verifying that your footage depicts an adult AI/CG character, toggle `confirm_adult_character` (and `confirm_generated_or_cg` on `NatuPyPhysicsWarpV2V`) to `true` before queueing.

### 1. Standard V2V / Anime Self-Refine + Lazy Stage-2 Hook (Recommended)
- **Workflow JSON**: [examples/workflow_02_self_refine_v2v.json](examples/workflow_02_self_refine_v2v.json)
- **Wiring**:
  1. Feed your video frames (e.g., VHS `LoadVideo` or Stage-1 `VAEDecode`) or still image (`LoadImage`) into the left **`IMAGE` Reroute**, fanning out to **both** `NatuPyTrackAndAnalyze.images` and `NatuPyPhysicsWarpV2V.images`.
  2. Wire `NatuPyTrackAndAnalyze.track` → `NatuPyPhysicsWarpV2V.track` (auto-detects photorealistic faces, anime faces, full-body subjects, occlusion, and camera motion).
  3. Optionally wire `NatuPyPromptGateAndInject.prompt` → `prompt` and `applied` → `enable_gate` on `NatuPyPhysicsWarpV2V` for upstream prompt gating.
  4. Wire `NatuPyPhysicsWarpV2V` (`images`, `bust_mask`, `needs_stage2`) → `NatuPyCompositeStage2` (`base_images`, `composite_mask`, `needs_stage2`) → `PreviewImage` (or your video writer).
  5. Leave `stage2_images` unconnected for fast default pure-2.5D mode. To enable lazy Stage-2 repair, pass `latent_mask` to your V2V sampler and connect its output to `stage2_images` *(do NOT attach `PreviewImage` directly to the lazy Stage-2 branch)*.

![ComfyUI Standard V2V Node Connection Guide (workflow_02)](docs/workflow_02_v2v_connection.png)

### 2. Auto-Gated Prompt Physics + Dual-Side Waveform Preview
- **Workflow JSON**: [examples/workflow_01_gated_prompt_physics.json](examples/workflow_01_gated_prompt_physics.json)
- **Wiring**:
  - Top row: connect `NatuPyPromptGateAndInject.prompt` (`STRING`) to your T2V/V2V text encoder (EN/JA auto-gated visual prose with zero raw numbers).
  - Bottom row: connect `NatuPySimulate.motion` → `NatuPyMotionPreview.motion` → `PreviewImage` to inspect the simulated response curves for any `volume_ml` and garment condition.

![ComfyUI Prompt Gate and Waveform Preview Connection Guide (workflow_01)](docs/workflow_01_prompt_preview.png)

### 3. Optional Zero-VRAM CPU Semantic Advisor (`LiquidAI/d1-2B`)
- **Workflow JSON**: [examples/workflow_03_semantic_advisor_d1.json](examples/workflow_03_semantic_advisor_d1.json)
- **Wiring**:
  - Fan the same `IMAGE` stream into `NatuPyTrackAndAnalyze`, `NatuPySemanticAdvisor`, and `NatuPyPhysicsWarpV2V`; connect `track` to both `NatuPySemanticAdvisor` and `NatuPyPhysicsWarpV2V`, and wire `NatuPySemanticAdvisor.advice` → `NatuPyPhysicsWarpV2V.advice` (`on_unavailable="use_rules"` falls back cleanly when offline).

![ComfyUI Optional CPU Semantic Advisor Connection Guide (workflow_03)](docs/workflow_03_semantic_advisor.png)

---

## Development & Tests

```bash
pip install -e ".[dev]"
pytest -v
```

## License & Attribution

- **ComfyUI-NatuPy**: [MIT License](LICENSE)
- **Upstream NatuPy**: [MIT License](https://github.com/mino-minomushi/NatuPy/blob/main/LICENSE) — `Copyright (c) 2026 るー (@ru__ru__ru__ru)`. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **Bundled `lbpcascade_animeface.xml`**: [MIT License](http://anime.udp.jp/data/lbpcascade_animeface.xml) — `Copyright (C) 2011 by nagadomi@nurs.or.jp`. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
