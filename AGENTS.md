# Repository Guidelines (`ComfyUI-NatuPy`)

## Public Artifacts (PRs, Releases, Commits, Docs)
- Never include internal review-process metadata, AI/agent names, model names, review round numbers, or approval/sign-off tallies in GitHub Release notes, pull request descriptions, commit messages, or repository documentation (`README.md`, `README.ja.md`, code comments).
- Keep public PR descriptions, release notes, and commit messages focused strictly on user-facing changes, technical implementation details, reproducible benchmarks, and automated test / CI results.

## Architecture & Quality Invariants
- **Pure CPU only**: Never introduce `torch` or GPU dependencies; maintain OpenCV 4 & 5 compatibility.
- Keep `tests/test_v040_svf_warp.py::test_v040_static_iron_rule_ast_and_source_audit` passing (no forbidden imports, legacy detectors/inpainting, or yaw-threshold mode switches).
- Run `pytest` and `benchmarks/natupy_bench.py --suite fast` with `-W error::RuntimeWarning -W error::ResourceWarning` and keep warnings at zero.
- Keep temporary scripts, scratch media, and benchmark artifacts outside the repository (e.g., `/tmp/`).
- Only bump package versions, commit, push, open PRs, or publish releases when explicitly requested.
