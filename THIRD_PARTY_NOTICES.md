# Third-Party Notices

ComfyUI-NatuPy integrates with **NatuPy** (Natural Breast Motion Physics in Python) as an external dependency:
- Repository: https://github.com/mino-minomushi/NatuPy (pinned commit `dfc65a6`)
- License: MIT License (`Copyright (c) 2026 るー (@ru__ru__ru__ru)`)
- Scope note: NatuPy is a reduced-order model fitted to adult finite-element simulations (not measured human data). It must not be used for medical judgment or garment performance claims, and its author requests use for adult characters only (`adult=True`).

Bundled third-party cascade asset:
- `natupy_comfy/data/lbpcascade_animeface.xml` (`http://anime.udp.jp/data/lbpcascade_animeface.xml`):
  - License: MIT License (`Copyright (C) 2011 by nagadomi@nurs.or.jp`)
  - Used purely on CPU via OpenCV `CascadeClassifier` for automatic anime/illustration face detection (skipped cleanly if `CascadeClassifier` is unavailable).

Optional external semantic advisor backends (such as `LiquidAI/d1-2B`, `LFM3-VL-2B`, or `Qwen3-VL-2B` served over local HTTP via `llama-server` or Ollama) are **not** vendored, bundled, or automatically downloaded by this repository. Users opting to deploy Liquid AI models separately should review the **LFM Open License v1.0** terms.

No proprietary model weights are vendored in this repository.
