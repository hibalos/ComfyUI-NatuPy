# ComfyUI-NatuPy

[日本語 README](README.ja.md)

ComfyUI custom nodes (`v0.2.1`) integrating **[NatuPy](https://github.com/mino-minomushi/NatuPy)** (adult-only, FEM-fitted 19-point secondary chest physics, MIT License) into modern AI video generation workflows (MiniMax-H3 / `ComfyUI-Mie-Tela`, Wan, LTX, HunyuanVideo, or any ComfyUI V2V pipeline).

> **Important Scope & Safety Notice**
> - **Adult AI-generated / CG characters only**: NatuPy models adult anatomy exclusively (`adult=True`). `NatuPyPhysicsWarpV2V` requires **both** `confirm_adult_character=True` **and** `confirm_generated_or_cg=True` (default `False` for both) — intended strictly for AI-generated, CG, or animated characters, NOT real non-consenting people.
> - **Shared Fail-Closed Minor Guard**: Both `NatuPyPromptGateAndInject` (including re-checking `rule_plus_llm` rewritten outputs) and `NatuPyPhysicsWarpV2V` run a non-overridable guard (`check_minor_guard`) that blocks underage numeric/spelled ages (`< 18`), hyphenated school terms, and mixed-group minor cues even alongside adult terms.
> - **FEM surrogate, not human measurement**: NatuPy (`dfc65a6`) is fitted to adult finite-element simulations, not measured human data. Do not use outputs for medical judgment or garment performance claims.

---

## Architecture (`v0.2.0` — 7 Modular Nodes)

1. **Default Pure-2.5D Canonical-TPS Warp (Zero Extra Diffusion Pass)**:
   - `NatuPyTrackAndAnalyze` segments shot cuts (zero cross-cut bleed), handles multi-person fail-closed tracklet matching, estimates yaw-invariant vertical `px_per_mm`, continuous `yaw(t)`, raised-arm guards, camera-compensated 3D thorax drives, SNR-gated observed bust motion, and occlusion masks (external `MASK` or built-in yaw-ordered capsules + DIS outlier blobs).
   - `NatuPyPhysicsWarpV2V` simulates **both** `side="L"` and `side="R"` `SwayModel`s per shot (projecting horizontal side-view velocity into fore-aft `drive[2]` via `R(yaw)^T` and rendering the true camera-facing side), evaluates a precomputed canonical TPS linear basis with displacement-field tapering (zero alpha-blend double edges), enforces a strict **`det J >= 0.2`** Jacobian fold-over guard, demodulates existing Stage-1 bust motion (`warp_mode="residual"`), and passes static/noise-floor clips through bit-identically.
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

## Installation

Keep dependencies minimal (4 packages only, no bundled weights):
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/OWNER/ComfyUI-NatuPy.git
cd ComfyUI-NatuPy
pip install -r requirements.txt
```

### Optional: Running `LiquidAI/d1-2B` on CPU for `NatuPySemanticAdvisor`
Run `llama-server` strictly on CPU (0 GPU VRAM impact on video diffusion) on loopback port `8080`:
```bash
llama-server -m d1-2B.gguf --mmproj d1-2B-mmproj.gguf \
  -ngl 0 --no-mmproj-offload -b 8192 -ub 8192 --host 127.0.0.1 --port 8080
```
- Enable `NatuPySemanticAdvisor` with `base_url="http://127.0.0.1:8080"`, `model="d1-2B"`, `backend="systemone"` (or `"auto"` for automatic fallback to `/v1/chat/completions` with `LFM3-VL-2B` / `Qwen3-VL-2B` / Ollama).
- Server-side environment variables (never stored in workflow JSON): `NATUPY_ADVISOR_API_KEY` (optional advisor bearer token), `NATUPY_LLM_API_KEY` (optional `NatuPyPromptGateAndInject` LLM bearer token), `NATUPY_ALLOW_REMOTE_ADVISOR=1` / `NATUPY_ALLOW_REMOTE_LLM=1` (opt-in for non-loopback endpoints), and `NATUPY_ADVISOR_ALLOWED_ORIGINS` / `NATUPY_LLM_ALLOWED_ORIGINS` (comma-separated origin allowlist required before sending bearer tokens to non-loopback endpoints).
- **License notice for external Liquid AI models**: `LiquidAI/d1-2B` and `LFM` weights are **not** bundled or installed by `ComfyUI-NatuPy`; if you choose to download and run them separately, review the **LFM Open License v1.0** terms before use.

---

## Example Workflows (`examples/`)

1. **[examples/workflow_01_gated_prompt_physics.json](examples/workflow_01_gated_prompt_physics.json)**: Auto-gated prompt enhancement + dual-side waveform preview.
2. **[examples/workflow_02_self_refine_v2v.json](examples/workflow_02_self_refine_v2v.json)**: End-to-end `NatuPyTrackAndAnalyze -> NatuPyPhysicsWarpV2V -> NatuPyCompositeStage2` (pure-2.5D default with lazy Stage-2 hook).
3. **[examples/workflow_03_semantic_advisor_d1.json](examples/workflow_03_semantic_advisor_d1.json)**: Adds optional CPU `NatuPySemanticAdvisor` (`d1-2B` `/v1/systemone`) ahead of `NatuPyPhysicsWarpV2V`.

---

## Development & Tests

```bash
pip install -e ".[dev]"
pytest -v
```

## License & Attribution

- **ComfyUI-NatuPy**: [MIT License](LICENSE)
- **Upstream NatuPy**: [MIT License](https://github.com/mino-minomushi/NatuPy/blob/main/LICENSE) — `Copyright (c) 2026 るー (@ru__ru__ru__ru)`. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
