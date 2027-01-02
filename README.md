# ComfyUI-NatuPy

[日本語 README](README.ja.md)

ComfyUI custom nodes & standalone pure-CPU CLI (`v0.4.3`) integrating **[NatuPy](https://github.com/mino-minomushi/NatuPy)** (adult-only, FEM-fitted 19-point secondary chest physics, MIT License) via a **4-layer pure-CPU ONNX perception + unified 3D-projected diffeomorphic SVF warp architecture** (`31.77 MB` Apache-2.0 stack, **zero PyTorch**, **zero GPU**, OpenCV 4 & 5 compatible) for AI video generation pipelines (MiniMax-H3 / `ComfyUI-Mie-Tela`, Wan, LTX, HunyuanVideo) or 1-command CLI post-processing.

> **Important Scope & Safety Notice**
> - **Adult AI-generated / CG characters only**: NatuPy models adult anatomy exclusively (`adult=True`). `NatuPyPhysicsWarpV2V` requires **both** `confirm_adult_character=True` **and** `confirm_generated_or_cg=True` (default `False` for both) — intended strictly for AI-generated, CG, or animated characters, NOT real non-consenting people.
> - **Shared Fail-Closed Minor Guard**: Both `NatuPyPromptGateAndInject` (including re-checking `rule_plus_llm` rewritten outputs) and `NatuPyPhysicsWarpV2V` run a non-overridable guard (`check_minor_guard`) that blocks underage numeric/spelled ages (`< 18`), hyphenated school terms, and mixed-group minor cues even alongside adult terms.
> - **FEM surrogate, not human measurement**: NatuPy (`v0.2.0` / `631e85f1375da1ba3989e86978b3cffb07093d74`) is fitted to adult finite-element simulations, not measured human data. Do not use outputs for medical judgment or garment performance claims.

---

## What's New in `v0.4.3` (Upstream NatuPy `v0.2.0` Sync & Physics Hardening)

- **Upstream NatuPy `v0.2.0` Pin Sync (`pyproject.toml`, `requirements.txt`, `natupy_comfy/physics.py`, `THIRD_PARTY_NOTICES.md`)**:
  - Updated pinned dependency across all manifests, install hints, and notices to upstream **[NatuPy `v0.2.0`](https://github.com/mino-minomushi/NatuPy)** (`631e85f1375da1ba3989e86978b3cffb07093d74`), verified on clean `pip` and `uv` installs with all 36 `data/*.json` coefficient tables loading cleanly.
- **Pose-to-Drive `v0.2.0` Parity & Input Validation (`natupy_comfy/physics.py`)**:
  - Aligned `_drive_from_poses_fast` with upstream `drive_from_poses(..., loop=False)`: fixed non-loop endpoint spline boundary conditions (including `n=3`), added finite/positive `fps` and `0 < h^2 < inf` range checks, shape/finiteness checks, vectorized right-handed orthonormality validation (`<= 0.002`, `det > 0`), pre-division 180° ambiguous-rotation rejection (`pi - angle <= 1e-12`), and output finiteness checks under `-W error::RuntimeWarning`.
- **Fast Vectorized Stepper Hardening (`natupy_comfy/physics.py`, `tests/test_natupy_v020_parity.py`)**:
  - Preserved the batched vectorized stepper (`_step_arrays_batch`) and stiff low-volume underdamped (`vol <= 200 mL`, `damping < 0.5`) `h <= 0.001s` stabilization while adding float64 upcasting before validation, effective `max_substeps` and `sample_indices` bounds validation, full-frame squared-norm / dynamics / readout / `400_bra` overflow guards, and a NumPy 2.x-compatible `np.linalg.solve` fallback.
  - Added 72-combination (`9 volumes × 4 conditions × L/R`) parity regression tests against upstream `SwayModel.bake()` (`< 1e-13 m` error), `0.001s` stabilization parity checks, and extreme-input rejection tests (**607 passed, 0 failed, 0 warnings** including real-video smoke tests; bit-identical `0/255` parity vs `v0.4.2` on real-video V2V and still-activity renders).

---

## What's New in `v0.4.2` (2-Pass Streaming Memory, 4K Clean-Plate, Edge Polish & CI)

- **2-Pass Streaming CLI & Bounded External Mask Memory (`cli.py`, `temporal/pipeline.py`, `warp/pipeline.py`, `temporal/shots.py`)**:
  - Replaced full-clip in-memory decoding with a true 2-pass streaming pipeline: Pass 1a (sequential decode + shot-cut detection + memory-capped chunked RTMPose + ORT session teardown) → Pass 1b (deferred `PP-HumanSegV2-Lite` only on selected eligible tracks, stored as compact `uint8 AlphaROI` and immediately released) → Pass 2 (sequential decode + monotonic shot clean-plate reader + 3D-SVF warp streamed directly into `ffmpeg`).
  - Cuts 720p 192f NatuPy CLI process Peak RSS by **-61 to -65%** (`~867–976 MiB → 340.8 MiB` ONNX auto, `266–277 MiB` with external `--person-mask`, `248.2 MiB` with `bg_lock_mode=off`), and runs 1080p 192f cleanly at **`476.6 MiB`**.
  - External `person_mask` and `occlusion_mask` now stream with O(1) working RAM (`_PersonMaskStream` 4-frame bounded LRU with fail-closed non-finite propagation, `_LazyStreamAlphaROI`, `_OccMaskStream`, `_LazyMergedOccView`).
  - Hardened VFR sequential frame indexing, MP4/MOV edit-list preroll exclusion (`AV_PKT_FLAG_DISCARD`) + container-relative delayed-video audio alignment (including `start_frame=0`), input-side `-t` audio trimming, I/O-only `ffmpeg` watchdog, and black odd-dimension padding parity between FFmpeg and OpenCV.
- **4K Clean-Plate Pre-Pass Strip/Decimated Reads & Near-Saturation Exposure Fix (`warp/clean_plate.py`)**:
  - Eliminated full-frame float32 pre-pass copies in `_estimate_order_independent_frame_gains`, cutting 4K (8f) peak `tracemalloc` by **-85.5% to -86.3%** (`255.5 → 37.0 MiB` moving, `257.3 → 35.3 MiB` static) with exact boundary-identical strip dilation and `BORDER_REPLICATE` soft-matte parity.
  - Added clipping-aware `min(1.0, ref / g)` `exp_std` prediction in Pass B & Pass C (`k <= 64` bitmask + bounded rescan for `k > 64`) to prevent false gain rejections on near-saturation (`0.96–0.97`) highlights while keeping all static-control regressions intact.
- **Warp Speedup & Compositing Edge Polish (`warp/render.py`, `warp/clean_plate.py`)**:
  - Fused 4-channel `(c, w)` pull-push pyramid, tight-bbox static-control check, single-allocation `uint8→float32` conversion, and full-domain pull-push reuse — cutting Layer 4 Total latency to **`8.679 ms/frame`** (`-9.9%` vs `v0.4.1`) and speeding up frontal `S1_front` warp (`4.21s → 3.70s` in-mem, `13.79s → 12.15s` CLI).
  - Replaced hard `w_den_raw >= 0.015` decontamination fallback step with a symmetric smooth ramp (`0.015..0.025`) and aligned `interior_holes` with `active_src_mask` (`0.0` diff vs unmasked reference).
- **GitHub Actions CI, Zero Warnings & Offline Workflow E2E (`.github/workflows/ci.yml`, `nodes.py`, `perception/protocol.py`, `tests/test_v042_phase1.py`)**:
  - Added GitHub Actions CI matrix (Python 3.10 / 3.12) enforcing `-W error::RuntimeWarning -W error::ResourceWarning` across full `pytest`, v0.4.1 accuracy gate, and fast CPU benchmark.
  - Eliminated all `float64 → float32` overflow/cast warnings across `nodes.py`, `protocol.py`, `occlusion.py`, `temporal/pipeline.py`, `warp/pipeline.py`, and `cli.py`, added `ProgressBar`/interrupt checks to all ComfyUI nodes, and added 30 Phase 1 regression & offline 3-workflow E2E tests (**588 passed, 0 failed, 0 skipped, 0 warnings**).

| Metric (`v0.4.1` → **`v0.4.2`**) | `v0.4.1` | **`v0.4.2`** | Delta |
|---|---:|---:|---:|
| 720p 192f CLI Peak RSS (NatuPy process, ONNX auto) | ~867–976 MiB | **340.8 MiB** | **-61 to -65%** |
| 1080p 192f CLI Peak RSS (NatuPy process, ONNX auto) | — | **476.6 MiB** | Stable 1080p |
| 4K 8f Exposure Gain `tracemalloc` Peak (moving / static) | 255.5 / 257.3 MiB | **37.0 / 35.3 MiB** | **-85.5% / -86.3%** |
| Real 7-Clip CLI Peak RSS (`O1` + `S1`–`S6`) | 503–522 MiB | **315–329 MiB** | **-36 to -37%** |
| Layer 4 Total Latency (`--suite full`, 48f @ 512×512) | 9.629 ms/f | **8.679 ms/f** | **-9.9%** |
| Frontal / Side 12-pt FEM MeanEPE (`outside_mask = 0`) | 3.318 / 4.633 mm | **3.318 / 4.633 mm** | Exact parity |

---

## What's New in `v0.4.1` (Optimization, FEM Accuracy & Safety Hardening)

- **3D-SVF FEM 12-Point Accuracy & Side-View Fidelity (`surface3d.py`)**: Refined 3D breast ellipsoid core, radii, 3-zone FEM weights, and `Q0_lo` lower-pole covariance while keeping frontal covariance exact, strict SPD, monotonic volume scaling, continuous yaw, and `0/255` far-wall isolation — cutting frontal 12-point MeanEPE by **-47.3%** (`6.298 → 3.318 mm`) and side-view MeanEPE by **-29.3%** (`6.555 → 4.633 mm`, side `U3` **11.6×** closer to FEM ground truth, `B3/U3 = 2.035` vs GT `2.128`).
- **2.25× Faster Layer 4 & Bounded Memory (`clean_plate.py`, `render.py`, `jacobian.py`, `pipeline.py`, `surface3d.py`)**: Separable SIMD bilinear plate sampling, upfront `dec_eff` gating + exact `7×7` 4×4-cubic `active_src_mask` + cropped `pad=13` float32 Gaussian decontamination + cropped cubic remap, single-pass fused localized Jacobian damping with IEEE-754 float32 rounding bound, deferred mask allocation on static shots, and tiled 128K-pixel full-resolution exposure validation (`36–38 MiB` peak tracemalloc overhead even at 4K).
- **Perception, Temporal & Safety Hardening**: Exact subpixel SimCC refinement with finite-axis guards, slow-pan camera preservation (`0.02 px/f` deadband), NCC-verified manual-tracking occlusion reacquisition, fractional source-margin occluder exclusion, non-finite direct-plate fallback, permutation-invariant exposure gain estimation with expected-change static-control protection, true wall-clock HTTPS download deadline watchdog, and tightened EN/JA minor-guard coverage.
- **Reproducible CPU Benchmark Suite ([`benchmarks/natupy_bench.py`](benchmarks/natupy_bench.py))**: 48f @ `512×512` `full` suite results comparing `v0.4.0` vs `v0.4.1`:

| Metric (`benchmarks/natupy_bench.py --suite full`, 48f @ 512×512) | `v0.4.0` | **`v0.4.1`** | Delta |
|---|---:|---:|---:|
| Frontal 0° 12-pt FEM MeanEPE (mm) | 6.298 | **3.318** | **-47.3%** |
| Side 90° 12-pt FEM MeanEPE (mm) | 6.555 | **4.633** | **-29.3%** |
| Side 90° `U3` (mm, GT `7.695`) / `B3/U3` (GT `2.128`) | 0.506 / 21.96 | **5.854 / 2.035** | **11.6×** / 4.4% err |
| Anime Lineart `LapSharpRatio` (`outside_mask = 0`) | 0.5880 | **0.8436** | **+43.5%** |
| Temporal Jitter `dy_mae` (px, `corr = 1.0000`) | 0.0128 | **0.0088** | **-31.3%** |
| **Layer 4 Total Latency (ms/frame)** | 20.661 | **9.178** | **2.25× faster** |
| Still Canvas Latency (ms/frame) | 57.358 | **17.039** | **3.37× faster** |
| Full Suite Wall Time / Peak RSS | 12.28s / 1415 MiB | **5.90s / 1055 MiB** | **2.08× / -25.5%** |

---

## 4-Layer Architecture (`v0.4.0` — Unified 3D-Projected Diffeomorphic SVF + Zero Legacy Haar/TPS/Telea)

All legacy classical OpenCV cascade/GrabCut paths (removed in `v0.3.0`) and 2D TPS / Picard / yaw-threshold mode switches / Telea inpaint paths (replaced in `v0.4.0`) have been replaced with four strictly unidirectional layers:

1. **Layer 1 — Perception (`natupy_comfy/perception/`)**:
   - **Standalone Auto-Cached CPU ONNX (`OnnxCpuBackend`, `31.77 MB` total, Apache-2.0)**:
     - **Detector**: `YOLOX-nano` (HumanArt+COCO, `3.72 MB`, SHA-256 verified)
     - **Pose**: `RTMPose-s` (Body7 `256×192` SimCC COCO-17, `21.89 MB`, SHA-256 verified)
     - **Segmentation**: **Person-ROI-Cropped `PP-HumanSegV2-Lite FP32`** (`6.16 MB`, `192×192`, `1.45×` padded person box + center connected-component isolation — zero far-background leaks)
     - Auto-downloaded atomically over HTTPS on first standalone use into `$NATUPY_MODEL_DIR` → `$XDG_CACHE_HOME/natupy/models` → `~/.cache/natupy/models` with mandatory SHA-256 verification, proxy-safe HTTPS CONNECT support (`HTTPS_PROXY` + opt-in `NATUPY_ALLOW_PROXY_DNS=1` for transparent TUN/Fake-IP DNS while keeping direct-mode SSRF public-IP pinning and strict HTTPS-only URL/redirect validation), and strict `NATUPY_OFFLINE=1` / `--offline` mode. All ONNX Runtime sessions are explicitly closed right after Layer 1 completes to minimize peak RAM.
   - **ComfyUI Zero-Download Direct Pass-Through (`ExternalPassthroughBackend`)**:
     - Supplying `pose_keypoints` / `pose_keypoints_json` (COCO-17 / OpenPose-18 / Body-25 / WholeBody-133) **skips YOLOX & RTMPose completely**.
     - Pairing it with optional external `person_mask` (`MASK`) — or setting `bg_lock_mode` to `"external_only"` / `"off"` — runs end-to-end with **zero `onnxruntime` import and zero model downloads**.
   - **Manual ROI (`ManualPerceptionBackend`)**: Reference-anchored multi-patch manual ROI tracking with multi-scale zoom, full-resolution forward-backward verification, and strict lost-latch fail-closed safety (plus optional ROI `PP-HumanSegV2-Lite` matte).
2. **Layer 2 — Temporal, Kinematics & Cadence (`natupy_comfy/temporal/`)**:
   - Shot-cut segmentation (`shots.py`), view-independent 1-to-1 Hungarian tracklet association with 3-frame persistence (`tracklet.py`), head-turn-resistant continuous `yaw(t)` with **true 180° shoulder-swap back-view suppression**, bounded matte-guided anterior chest registration on side/3-4 views, raised-arm `w_pose` (`kinematics.py`), RANSAC similarity camera stabilization + cumulative shot camera drift (`cam_cum_dx`/`cam_cum_dy`) + pan-drift guard (`camera.py`), foreground 2s/3s stepped animation cadence detection (`cadence.py`), real COCO-17 elbow/wrist occlusion capsules + DIS outlier blobs (`occlusion.py`), and the **6-trigger Low-Confidence Frame Zero-Decay state machine** (`fail_closed.py`).
3. **Layer 3 — Physics (`natupy_comfy/physics.py`)**:
   - Dual-side (`L` + `R`) vectorized NatuPy FEM-fitted stepper (`0.0–984.55 mL`, `none` / `bikini` / `bra` / `sports`, `softness`, `damping`, C2-smooth preroll with zero startup impulse).
4. **Layer 4 — Unified 3D-Projected Diffeomorphic SVF Warp & 2-Tier Clean-Plate Compositor (`natupy_comfy/warp/` + `composite.py`)**:
   - **Zero yaw-threshold mode switches**: Yaw and chest tilt enter strictly through the 3D rotation matrix `R(yaw, tilt)` and 3D hemispherical outward-normal visibility (`surface3d.py`, `tps.py`, with 25 mm 3D depth hysteresis eliminating frontal lobe chatter) — completely eliminating the old `45°` / `56.7°` / `70°` angle discontinuities and profile beak/shelf artifacts (`max Δfield <= 0.27 mm / 0.1°` across `±100°` on the `20 mm` standard continuity sweep).
   - **Anatomical 3D Chest-Wall Hinge-Rotation Dome + Diffeomorphic SVF (`surface3d.py`, `svf.py`)**: Ribcage-tangent 3D breast ellipsoid anchored strictly inside NatuPy's 19-point ribcage attachment (`0.00 mm` clavicle/frontal-sleeve leakage on canonical probes without screen-space pins), smooth `C^∞` soft-Z L/R blending, and 6-step scaling-and-squaring SVF integration (`φ⁻¹ = exp(-v)`, `0.43 ms/frame` cached / `1.14 ms/frame` cold on pure CPU) with a `C^2` strictly-monotonic algebraic divergence/shear soft-knee (coarse SVF `min_det_j >= 0.31` even at `10×` synthetic extreme inputs).
   - **2-Tier Clean-Plate Recovery & Unified Premultiplied Compositor (`clean_plate.py`, `render.py`)**: Tier-1 camera-stabilized temporal shot background mosaic (default `sample_stride=1` adaptive cap `max_samples=24`, pan-union canvas, Welford variance rejection, local exterior exposure matching, per-frame bystander matte/expanded-box exclusion rejecting frames missing full multi-person coverage—including long detector dropouts—plus collapsed-matte exclusion across both `all_confirmed_adults` and `target_track=K`, active only when `cam_motion_known=True`), falling back cleanly to Tier-2 eroded-exterior normalized Gaussian pull-push pyramid (zero `cv2.INPAINT_TELEA` foreground bleed!). Motion-gated premultiplied compositing (`unified_3d_svf`) preserves untouched background pixels bit-identically (`0/255`), smoothly damps auto-estimated occluders via distance transform (zero double-silhouette seams), composites explicit external occlusion mattes cleanly on top, and shares the exact same SVF engine across video (`pipeline.py`) and still-image I2V canvas (`still.py`, enforcing strict `alpha < 0.50` original-background preservation for internal mattes under `strict_interior`, while explicit external soft masks use `strict_external` locking `alpha == 0`).
   - **Inviolable Border-Safe Jacobian Net & Honest Stage-2 Telemetry (`jacobian.py`, `render.py`, `composite.py`)**: Smooth frame-border guard + unconditional IEEE-754/float64 4-corner `det J >= 0.20` verification on the actual float32 remap coordinates passed to `cv2.remap`, native-resolution external exclusion preserved on `latent_mask` across all VAE strides, directional strain telemetry (`peak_strain_ratio`, `min_singular_value`, `max_singular_value`, `unobserved_disocc_frac`, `warp_engine="svf_3d_v040"`), and lazy `1×` Stage-2 color-matched compositor.

![v0.3.0 Pure-CPU ONNX Perception Showcase (Pose + Person-ROI Seg across Photo, Anime, 180° Back-View, Multi-Person, and Dark Neon Anime)](docs/v030_onnx_perception_showcase.png)

### Background Lock Modes (`bg_lock_mode`)

| Mode | Behavior | Recommended Use |
|---|---|---|
| **`auto`** *(default)* | **Unified all-yaw 3D SVF premultiplied compositor (`unified_3d_svf`)**: runs continuously across front, 3/4, and profile angles with **zero yaw-threshold mode switches**, letting the bust contour move organically over the 2-tier clean plate while keeping untouched background pixels bit-identical `0/255` and anatomical ribcage bounds free of collar/sleeve drag. On explicit external `person_mask`, enforces strict native-resolution exclusion (including 1-px holes). Fails closed if a cached track lacks mattes. | General photo & 2D anime videos (front, 3/4, side, turning) |
| **`external_only`** | Strictly requires an explicit `person_mask` (or cached external matte), preserving every `person_mask <= 0` pixel (including 1-px holes) bit-identically. Fails closed (`SKIPPED_MATTE_COLLAPSE`) if no external mask is provided. | ComfyUI workflows with SAM2 / BiRefNet / custom mattes |
| **`strict_interior`** | Uses ONNX `PP-HumanSegV2-Lite` with scale-aware interior distance-transform damping so every original background pixel stays bit-identical `0/255` (silhouette contour remains pinned). | Strict original-pixel-boundary interior-only edits |
| **`off`** | Disables background lock and ignores `person_mask`. | Pre-masked crops / ablation testing |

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
| **`NatuPyPhysicsWarpV2V`** | Unified all-yaw 3D-projected diffeomorphic SVF warp (`0.0–984.55 mL`, zero yaw switches), 2-tier clean-plate premultiplied compositor / `AlphaROI` `bg_lock`, `det J >= 0.20` guard, hybrid occlusion remap, multi-person support, and dual `bust_mask` + strain/disocclusion `latent_mask`. | `images`, `bust_mask`, `debug_preview`, `applied`, `gate_reason`, `telemetry_json`, `latent_mask`, `needs_stage2` |
| **`NatuPyCompositeStage2`** | ComfyUI lazy `1x` Stage-2 compositor with boundary-ring low-frequency color match. | `images`, `used_stage2` |
| **`NatuPyMotionPreview`** | Pure-OpenCV 3-panel waveform diagnostic plot (`Thorax Y`, `N3/U3/B3 dY`, `N3 dZ`). | `image`, `summary`, `metrics_json` |

![NatuPy Motion Waveform Preview (450 mL interpolated none, jump rope)](docs/motion_preview_example.png)

---

## Verified Real-Video Benchmarks & Edge-Case Matrix (`v0.4.0`, Pure CPU)

### 1. End-to-End Pure-CPU CLI Performance & Peak RSS (Fresh Subprocess, Zero PyTorch, Zero GPU)

Measured end-to-end with `natupy-warp` (`743.54 mL`, `none`, `additive`, `bg_lock_mode=auto`, H.264 `libx264` + audio copy, OpenCV 5.1, `onnxruntime 1.32`, `OPENBLAS_NUM_THREADS=1`). Layer 4 `build_3d_svf_field` (`56×56`, `n_steps=6`) runs in **`0.430 ms/frame` cached** (`1.142 ms/frame` cold) on pure CPU:

| Clip | Resolution / Frames | v0.3.0 (2D TPS + Telea) | **v0.4.0 (3D SVF + Clean-Plate)** | Notes |
|---|---|---:|---:|---|
| **Side Jump Rope (`O1_side`)** | `960×544`, 124f (5.2s) | `12.64s` / `459.2 MiB` | **`13.63s` / `451.1 MiB`** | Lower RSS; round convex bust, zero shark-fin, clipped `detJ>=0.205`, `wall=0/255` |
| **Portrait Photo (`final.mp4`)** | `720×1280`, 192f (8.0s) | `27.86s` / `872.7 MiB` | **`26.41s` / `896.1 MiB`** | Faster wall time; unified 3D SVF, zero collar/sleeve drag, clipped `detJ>=0.203` |
| **Portrait Anime (`anime1`)** | `720×1280`, 192f (8.0s) | `31.69s` / `831.1 MiB` | **`27.48s` / `878.9 MiB`** | **`-13%` wall time**; 100% automatic ONNX + unified 3D SVF, clipped `detJ>=0.201` |

### 2. Monotonic Volume Sweep (`0.0 → 984.55 mL`, Side Jump Rope, Frame 10)

Every tile below shows the **exact same frame (`f=10`)** and **frame-local rendered `N3` displacement** (`dY`, screen-up negative) with a fixed volume-independent yellow `REF` line. Untouched background wall pixels (`x >= 590`) have **`0/255` diff** and `outside_mask = 0.0000` across all volumes (note: `100 mL` raw peak falls cleanly below `O1_side`'s static deadband and is skipped bit-identically).

| Volume (`none`, `additive`) | `f=10` Rendered `N3 dY` | `f=10` Effective `eff` | Clip Max `eff` | Min `det J` (float64) | Outside Mask Diff |
|---|---:|---:|---:|---:|---:|
| `0 mL` (Passthrough) | `0.0 px` | `0.0 px` | `0.0 px` | `1.000` | `0.0000` |
| `200 mL` | `-2.9 px` | `3.2 px` | `10.7 px` | `0.425` | `0.0000` |
| `300 mL` | `-8.9 px` | `9.5 px` | `16.5 px` | `0.210` | `0.0000` |
| `534.21 mL` | `-24.6 px` | `27.5 px` | `31.9 px` | `0.205` | `0.0000` |
| `743.54 mL` | `-29.0 px` | `33.4 px` | `33.6 px` | `0.205` | `0.0000` |
| `984.55 mL` | **`-29.9 px`** | **`34.2 px`** | **`34.2 px`** | **`0.205`** | **`0.0000`** |

![0 to 984.55 mL Side-View Monotonic 3D-SVF Sweep](docs/verification_0_to_985ml_sweep.png)

### 3. Garment Support Conditions (`sports` / `bra` / `bikini` / `none`) & `softness` Ordering

| Setting (`O1_side`, `f=10`) | `f=10` Rendered `N3 dY` | `f=10` Effective `eff` | Clip Max `eff` | Min `det J` |
|---|---:|---:|---:|---:|
| `743.54 mL` — **`sports`** | `-13.6 px` | `14.6 px` | `15.9 px` | `0.228` |
| `743.54 mL` — **`bra`** | `-19.1 px` | `20.8 px` | `24.9 px` | `0.205` |
| `743.54 mL` — **`bikini`** | `-27.0 px` | `30.4 px` | `32.5 px` | `0.204` |
| `743.54 mL` — **`none`** | `-29.0 px` | `33.4 px` | `33.6 px` | `0.205` |
| `534.21 mL` — `bra`, **`softness=1.0`** | `-7.6 px` | `8.1 px` | `12.3 px` | `0.278` |
| `534.21 mL` — `bra`, **`softness=1.8`** | `-19.8 px` | `21.7 px` | `21.7 px` | `0.224` |

![Garment Support Conditions (sports/bra/bikini/none) and Softness Comparison](docs/verification_conditions_and_softness.png)

### 4. 9-Pattern Photo & Anime Verification Matrix (`v0.4.0`)

| Pattern | Detection (`OnnxCpuBackend`) | Verified Behavior | Outside Mask Diff |
|---|---|---|---:|
| **P1: Front Jog (Photo)** | `onnx_yolox_rtmpose` (`front`) | Unified 3D SVF (`600 mL bra`, `dY=-10.1px`, `eff=10.9px`, `detJ=0.29`), RANSAC camera comp | `0.0000` |
| **P2: Static Stand (Photo)** | `onnx_yolox_rtmpose` (`front`) | `SKIPPED_STATIC_DEADBAND` — bit-identical passthrough (`0/255`) | `0.0000` |
| **P3: Hand Occlusion (Photo)** | `onnx_yolox_rtmpose` + occ | Forearms protected cleanly (`600 mL bra`, `dY=-7.7px`, `eff=8.5px`, `detJ=0.55`, `0` arm distortion) | `0.0000` |
| **P4: 180° Back-View Turn** | `onnx_yolox_rtmpose` (`back`) | Continuous zero-switch turning + true shoulder-swap back-view suppression: **`56/124f` exact `w_yaw=0.0`** (`0/255`, `detJ=0.22`) | `0.0000` |
| **P5: 2 Adults Photo** | `onnx_yolox_rtmpose` (`ppl=2`) | Fail-closed `SKIPPED_MULTI_PERSON_NO_TARGET` by default (`0/255` diff) | `0.0000` |
| **P6: Side Jump Rope (Photo)** | `onnx_yolox_rtmpose` (`side_right`) | Round convex 3D hinge-rotation SVF + 2-tier clean plate (`743.54 mL none`, `dY=-29.4px`, `eff=33.6px`, `detJ=0.205`, `wall=0/255`) | `0.0000` |
| **P7: 720p Portrait Photo** | `onnx_yolox_rtmpose` (`front`) | Unified 3D SVF bounce (`743.54 mL none`, `dY=-46.9px`, `eff=53.8px`, `detJ=0.203`), zero collar/sleeve distortion | `0.0000` |
| **P8: 720p Portrait Anime** | `onnx_yolox_rtmpose` (100% AUTO) | Fully automatic anime detection + unified 3D SVF (`743.54 mL none`, `dY=-41.6px`, `eff=47.9px`, `detJ=0.201`) | `0.0000` |
| **P9: 2 Anime Adults (`A3`)** | `onnx_yolox_rtmpose` (`ppl=2`) | Fail-closed `SKIPPED_MULTI_PERSON_NO_TARGET` on 2D anime (`0/255` diff) | `0.0000` |

![Verified 9-Pattern Photo & Anime Matrix (v0.4.0)](docs/verification_patterns_matrix.png)

---

## Installation & Offline / Custom Model Cache

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/hibalos/ComfyUI-NatuPy.git
cd ComfyUI-NatuPy
pip install -r requirements.txt
```

- **Pure CPU, zero PyTorch required**: installs `numpy`, `scipy`, `opencv-python-headless` (OpenCV 4 & 5 compatible), `onnxruntime`, and pinned `NatuPy @ v0.2.0` (`631e85f1375da1ba3989e86978b3cffb07093d74`).
- **Model cache resolution order**:
  1. Explicit `--model-dir` / `model_dir=` argument
  2. `$NATUPY_MODEL_DIR`
  3. `$XDG_CACHE_HOME/natupy/models`
  4. `~/.cache/natupy/models`
- **Offline & Proxy-Safe Auto-Download**:
  - Set `NATUPY_OFFLINE=1` (or pass `--offline`) to disable all network traffic and raise `ModelUnavailableError` with exact cache paths, URLs, and SHA-256 digests if models are missing.
  - When `HTTPS_PROXY` is set (`http://` proxy URL or bare `host:port`), auto-download evaluates `NO_PROXY` (including explicit `host:port`) dynamically on **every** request & redirect hop (both proxied→direct and direct→proxied), using HTTPS `CONNECT` tunneling with full TLS certificate verification (honoring `SSL_CERT_FILE` / `REQUESTS_CA_BUNDLE` / `CURL_CA_BUNDLE`), strict HTTPS-only URL/redirect SSRF validation (blocking percent-encoded hosts and non-canonical/numeric IPv4 literals), byte/zip-bomb caps, and mandatory SHA-256 verification.
  - Direct connections enforce strict public-IP DNS SSRF pinning by default; in transparent TUN / Fake-IP DNS environments without `HTTPS_PROXY`, set `NATUPY_ALLOW_PROXY_DNS=1` (keeps HTTPS-only URL/redirect validation, strict TLS verification, and mandatory SHA-256).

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
python benchmarks/natupy_bench.py --suite full
```

## License & Attribution

- **ComfyUI-NatuPy**: [MIT License](LICENSE)
- **Upstream NatuPy**: [MIT License](https://github.com/mino-minomushi/NatuPy/blob/main/LICENSE) — `Copyright (c) 2026 るー (@ru__ru__ru__ru)`.
- **Auto-cached Apache-2.0 ONNX models** (`YOLOX-nano HumanArt`, `RTMPose-s Body7`, `PP-HumanSegV2-Lite FP32` — not vendored in git): see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for license and upstream dataset notes.
