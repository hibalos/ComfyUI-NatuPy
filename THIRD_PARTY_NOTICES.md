# Third-Party Notices

ComfyUI-NatuPy integrates with **NatuPy** (Natural Breast Motion Physics in Python) as an external dependency:
- Repository: https://github.com/mino-minomushi/NatuPy (pinned `v0.2.0`, commit `631e85f1375da1ba3989e86978b3cffb07093d74`)
- License: MIT License (`Copyright (c) 2026 るー (@ru__ru__ru__ru)`)
- Scope note: NatuPy is a reduced-order model fitted to adult finite-element simulations (not measured human data). It must not be used for medical judgment or garment performance claims, and its author requests use for adult characters only (`adult=True`).

No model weights are vendored inside this repository. On first standalone CPU perception use (unless external `pose_keypoints` + `person_mask` are provided or `NATUPY_OFFLINE=1` is set), `natupy_comfy/perception/model_registry.py` downloads and SHA-256-verifies the following **Apache-2.0** ONNX models (`31.77 MB` total) into `$NATUPY_MODEL_DIR` / `$XDG_CACHE_HOME/natupy/models` / `~/.cache/natupy/models`:

1. **YOLOX-nano (HumanArt+COCO)** — Person detector (`yolox_nano_humanart.onnx`, `3.72 MB`)
   - Code & weights: `Megvii-BaseDetection/YOLOX` & `open-mmlab/mmpose` ONNX SDK Zoo (`yolox_nano_8xb8-300e_humanart-40f6f0d0.zip`)
   - License: **Apache License 2.0**
   - Upstream dataset note: Trained on **Human-Art** (CC-BY-NC-SA / research license on the *training dataset* — verify your use case for downstream commercial compliance; weights released by OpenMMLab under Apache-2.0) and COCO.
2. **RTMPose-s (Body7 256×192 SimCC)** — 17-keypoint pose estimator (`rtmpose_s_body7.onnx`, `21.89 MB`)
   - Code & weights: `open-mmlab/mmpose` ONNX SDK Zoo (`rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip`)
   - License: **Apache License 2.0**
   - Upstream dataset note: Trained on the OpenMMLab Body7 mixture (including COCO, MPII, CrowdPose, Halpe, PoseTrack, AIC, and Human-Art). Please review individual upstream dataset terms if redistributing or using in commercial pipelines.
3. **PP-HumanSegV2-Lite FP32** — Person-ROI segmentation (`pphumanseg_v2_lite.onnx`, `6.16 MB`)
   - Code & weights: `PaddlePaddle/PaddleSeg` & `opencv/opencv_zoo` (`human_segmentation_pphumanseg_2023mar.onnx`)
   - License: **Apache License 2.0**

Optional external semantic advisor backends (such as `LiquidAI/d1-2B`, `LFM3-VL-2B`, or `Qwen3-VL-2B` served over local HTTP via `llama-server` or Ollama) are **not** vendored, bundled, or automatically downloaded by this repository. Users opting to deploy Liquid AI models separately should review the **LFM Open License v1.0** terms.
