# ComfyUI-NatuPy

[日本語 README](README.ja.md)

ComfyUI custom nodes integrating **[NatuPy](https://github.com/mino-minomushi/NatuPy)** (adult-only, FEM-fitted 19-point secondary chest physics, MIT License) into modern AI video generation workflows (MiniMax-H3 / `ComfyUI-Mie-Tela`, Wan, LTX, HunyuanVideo, or any ComfyUI V2V pipeline).

> **Important Scope & Safety Notice**
> - **Adult characters only**: NatuPy models adult anatomy exclusively (`adult=True`). Every node requires explicit `confirm_adult_character=True`, and the prompt gate includes a non-overridable guard that passes underage or ambiguous-age prompts through unchanged.
> - **FEM surrogate, not human measurement**: NatuPy (`0.1.0`) is fitted to adult finite-element simulations, not measured human data. Do not use outputs for medical judgment or garment performance claims. NatuPy's own documentation notes that `sports` under-predicts sway during vigorous running and only `softness=1.0, damping=1.0` was compared against FEM.

---

## Why Two Complementary Paths? (Text vs. Pixel-Space Warp)

Empirical ablations on video diffusion models show two distinct operating regimes:
1. **Text-only (`NatuPyPromptGateAndInject`)**: Works with **any** T2V model, but video models cannot parse exact `mL` / `mm` / `G` / `5-DOF FEM` numbers (pasting raw physics specs degrades prompt adherence). Instead, this node runs NatuPy internally (~5 ms), translates the physical signature into qualitative camera-observable visual prose (in English or Japanese), and **automatically passes through** prompts that do not depict an eligible adult upper body (e.g., landscapes, animals, objects, back views, extreme face/hand close-ups, lying poses, or underage terms).
2. **Pixel-space physics warp (`NatuPyPhysicsWarpV2V`)**: Needed to faithfully reproduce target **`mL` volume (`100.0–984.55 mL`)** and support differences (`bra` vs `none` vs `bikini` vs `sports`):
   - **Video Self-Refine Mode (`B >= 3` frames, prompt-preserving!)**: Takes your Stage-1 T2V video, automatically detects the subject & tracks the video's **own** thorax trajectory, upsamples to `>= 60 Hz` into NatuPy, applies a localized **12-moving-point + 19-fixed-anchor 2D Thin-Plate-Spline (TPS)** warp strictly inside a soft chest region, and outputs both `images` and a feathered `bust_mask`. Feeding `images` + `bust_mask` into Stage-2 low-denoise V2V (`denoise 0.35–0.65`) with your **original prompt** (and keeping Stage-1 audio, or using 2-pass `tela --dub` for MiniMax-H3) preserves character identity, clothing, background, and timing.
   - **Still-Image Canvas Mode (`B == 1` frame)**: Generates an `N`-frame foreground-segmented, thorax-driven + NatuPy-warped reference canvas from a single image.

---

## Included Nodes (`NatuPy/Physics`)

| Node | Purpose | Key Outputs |
|---|---|---|
| **`NatuPy: Physics Simulator (mL)`** (`NatuPySimulate`) | Runs NatuPy (`100.0–984.55 mL`, supporting `interpolate` / `nearest` / `strict` across the 9 official FEM buckets) at `>= 60 Hz` (`sim_fps=120` default). | `NATUPY_MOTION`, `metrics_json`, `summary` |
| **`NatuPy: Auto-Gated Prompt Physics (Text)`** (`NatuPyPromptGateAndInject`) | Zero-VRAM EN/JA auto-gate (minor guard, adult check, human/framing/pose check, auto activity & garment detection) + zero-number visual-prose translator + optional OpenAI-compatible local LLM polish. | `prompt`, `applied`, `gate_reason`, `physics_clause`, `metrics_json` |
| **`NatuPy: Physics Warp V2V (Self-Refine / Canvas)`** (`NatuPyPhysicsWarpV2V`) | Auto-detects subject (Tier 1: OpenPose/DWPose JSON → Tier 2: OpenCV Haar frontal/profile → Tier 3: skin+torso heuristic → Tier 4: manual normalized coords), tracks thorax motion, runs NatuPy, and applies localized TPS warp (`side_right`, `side_left`, `front`). | `images`, `bust_mask`, `debug_preview`, `applied`, `gate_reason`, `telemetry_json` |
| **`NatuPy: Motion Waveform Preview`** (`NatuPyMotionPreview`) | Pure-OpenCV 3-panel waveform plot (`Thorax Y`, `N3/U3/B3 dY`, `N3 dZ`) for `PreviewImage` (zero `matplotlib` dependency). | `image`, `summary`, `metrics_json` |

![NatuPy Motion Waveform Preview (450 mL interpolated none, jump rope)](docs/motion_preview_example.png)

---

## Installation

### Inside ComfyUI (`custom_nodes`)
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/OWNER/ComfyUI-NatuPy.git
cd ComfyUI-NatuPy
pip install -r requirements.txt
```
*(For ComfyUI Windows Portable, run `..\..\..\python_embeded\python.exe -m pip install -r requirements.txt`.)*

Restart ComfyUI — the 4 nodes appear under **`NatuPy/Physics`**.

---

## Recommended Workflows

Two ready-to-import ComfyUI workflows are included in `examples/`:
1. **[examples/workflow_01_gated_prompt_physics.json](examples/workflow_01_gated_prompt_physics.json)**: Drop-in prompt enhancement (`NatuPyPromptGateAndInject` → your text encoder) plus waveform preview (`NatuPySimulate` → `NatuPyMotionPreview` → `PreviewImage`).
2. **[examples/workflow_02_self_refine_v2v.json](examples/workflow_02_self_refine_v2v.json)**: Prompt-preserving 2-stage self-refine pipeline (`NatuPyPromptGateAndInject.applied` → `NatuPyPhysicsWarpV2V.enable_gate`; feed Stage-1 T2V video into `images`, then pass warped `images` + `bust_mask` into Stage-2 low-denoise V2V with the **original prompt**).

### Audio Note for MiniMax-H3 / `tela` Canvas V2V
When feeding warped canvases into MiniMax-H3 partial-denoise Canvas V2V (`--denoise 0.58–0.72`), avoid generating new audio in the same partial-denoise pass (`--audio generate` on silent canvases can produce flat droning artifacts). Instead:
- **2-Stage Self-Refine**: Keep the clean audio track from your Stage-1 T2V video and mux it onto the Stage-2 refined video; or
- **Still Canvas**: Run Pass 1 with `--audio none`, followed by Pass 2 `tela --dub` (lossless `-c:v copy` video remux + fresh audio).

---

## Development & Tests

```bash
pip install -e ".[dev]"
pytest -v
```

---

## License & Attribution

- **ComfyUI-NatuPy**: [MIT License](LICENSE)
- **Upstream NatuPy**: [MIT License](https://github.com/mino-minomushi/NatuPy/blob/main/LICENSE) — `Copyright (c) 2026 るー (@ru__ru__ru__ru)`. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
