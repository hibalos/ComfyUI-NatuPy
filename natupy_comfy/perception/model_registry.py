"""Verified Apache-2.0 ONNX model manifest, safe HTTPS downloader, and SHA-256 cache manager."""

from __future__ import annotations

import hashlib
import os
import pathlib
import stat
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass

MAX_DOWNLOAD_BYTES: int = 128 * 1024 * 1024  # 128 MiB safety cap
MAX_ZIP_ENTRY_BYTES: int = 128 * 1024 * 1024  # 128 MiB extracted cap
MAX_REDIRECTS: int = 5
DOWNLOAD_TIMEOUT_S: float = 120.0
READ_CHUNK_BYTES: int = 65536


class ModelUnavailableError(RuntimeError):
    """Raised when a required ONNX model is missing, corrupted, or unavailable offline."""


@dataclass(frozen=True)
class ModelSpec:
    """Immutable manifest entry for one verified Apache-2.0 ONNX artifact."""

    key: str
    filename: str
    sha256: str
    expected_bytes: int
    license_id: str
    urls: tuple[str, ...]
    archive_type: str = "raw"  # "raw" | "zip"
    zip_member_suffix: str = ".onnx"


MODEL_MANIFEST: dict[str, ModelSpec] = {
    "yolox_nano_humanart": ModelSpec(
        key="yolox_nano_humanart",
        filename="yolox_nano_humanart.onnx",
        sha256="1450966de24902b18aada1a78913d7efd8fc8dcd51bd4d0d5591476bd4a38821",
        expected_bytes=3_722_395,
        license_id="Apache-2.0",
        urls=(
            "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_nano_8xb8-300e_humanart-40f6f0d0.zip",
            "https://huggingface.co/Tau-J/RTMPose/resolve/main/rtmposev1/onnx_sdk/yolox_nano_8xb8-300e_humanart-40f6f0d0.zip",
        ),
        archive_type="zip",
        zip_member_suffix=".onnx",
    ),
    "rtmpose_s_body7": ModelSpec(
        key="rtmpose_s_body7",
        filename="rtmpose_s_body7.onnx",
        sha256="9aeb635b83f86aea45cf45d85798f7eba1a162de8e0d721c44e54fe5eebaf47d",
        expected_bytes=21_890_172,
        license_id="Apache-2.0",
        urls=(
            "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip",
            "https://huggingface.co/Tau-J/RTMPose/resolve/main/rtmposev1/onnx_sdk/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip",
        ),
        archive_type="zip",
        zip_member_suffix=".onnx",
    ),
    "pphumanseg_v2_lite": ModelSpec(
        key="pphumanseg_v2_lite",
        filename="pphumanseg_v2_lite.onnx",
        sha256="552d8a984054e59b5d773d24b9b12022b22046ceb2bbc4c9aaeaceb36a9ddf24",
        expected_bytes=6_163_938,
        license_id="Apache-2.0",
        urls=(
            "https://huggingface.co/opencv/human_segmentation_pphumanseg/resolve/main/human_segmentation_pphumanseg_2023mar.onnx",
        ),
        archive_type="raw",
    ),
}


def resolve_model_dir(model_dir: str | os.PathLike[str] | None = None) -> pathlib.Path:
    """Resolve model cache dir: explicit arg -> $NATUPY_MODEL_DIR -> $XDG_CACHE_HOME/natupy/models -> ~/.cache/natupy/models."""
    if model_dir is not None and str(model_dir).strip():
        return pathlib.Path(model_dir).expanduser().resolve()
    env_dir = os.environ.get("NATUPY_MODEL_DIR", "").strip()
    if env_dir:
        return pathlib.Path(env_dir).expanduser().resolve()
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg_cache:
        return (pathlib.Path(xdg_cache).expanduser() / "natupy" / "models").resolve()
    return (pathlib.Path.home() / ".cache" / "natupy" / "models").resolve()


def is_offline_mode(offline: bool = False) -> bool:
    if offline:
        return True
    return os.environ.get("NATUPY_OFFLINE", "").strip().lower() in ("1", "true", "yes")


def compute_sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(READ_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_model_file(path: pathlib.Path, spec: ModelSpec) -> tuple[bool, str]:
    """Verify file exists, is a regular file (not symlink dir), and matches expected SHA-256."""
    if not path.is_file():
        return (False, "missing")
    actual = compute_sha256(path)
    if actual != spec.sha256:
        return (False, f"sha256_mismatch (got {actual[:12]}..., expected {spec.sha256[:12]}...)")
    return (True, "ok")


def _validate_https_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if (parsed.scheme or "").lower() != "https":
        raise ModelUnavailableError(f"Refusing non-HTTPS model URL: {url!r}")
    if not parsed.hostname:
        raise ModelUnavailableError(f"Malformed model URL (missing host): {url!r}")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ModelUnavailableError(f"Refusing model URL containing userinfo: {url!r}")


class _SafeHttpsRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Allow bounded HTTPS-only redirects (required for HuggingFace/CDN resolution) and reject HTTP downgrades."""

    def __init__(self, max_redirects: int = MAX_REDIRECTS) -> None:
        self._max_redirects = max_redirects
        self._count = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self._count += 1
        if self._count > self._max_redirects:
            raise urllib.error.HTTPError(req.full_url, code, "Too many redirects", headers, fp)
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        _validate_https_url(resolved)
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _download_https_to_path(url: str, dst: pathlib.Path, *, timeout_s: float = DOWNLOAD_TIMEOUT_S) -> None:
    _validate_https_url(url)
    opener = urllib.request.build_opener(_SafeHttpsRedirectHandler(MAX_REDIRECTS))
    req = urllib.request.Request(url, headers={"User-Agent": "ComfyUI-NatuPy/0.3.0"})
    total = 0
    with opener.open(req, timeout=max(5.0, float(timeout_s))) as resp:
        final_url = getattr(resp, "geturl", lambda: url)()
        _validate_https_url(final_url)
        with dst.open("wb") as out_fh:
            while True:
                chunk = resp.read(READ_CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_DOWNLOAD_BYTES:
                    raise ModelUnavailableError(
                        f"Download exceeded {MAX_DOWNLOAD_BYTES} byte safety cap for {url}"
                    )
                out_fh.write(chunk)


def safe_extract_onnx_from_zip(
    zip_path: pathlib.Path,
    dst_path: pathlib.Path,
    spec: ModelSpec,
) -> None:
    """Safely extract the matching verified ONNX entry from a zip archive (blocks zip-slip, symlinks, zip bombs)."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        candidates: list[zipfile.ZipInfo] = []
        for info in zf.infolist():
            name = info.filename
            # Reject absolute paths, backslashes, and parent traversals
            if name.startswith("/") or name.startswith("\\") or ":" in name:
                raise ModelUnavailableError(f"Rejected unsafe zip entry path: {name!r}")
            parts = pathlib.PurePosixPath(name.replace("\\", "/")).parts
            if any(p == ".." for p in parts):
                raise ModelUnavailableError(f"Rejected zip-slip entry path: {name!r}")
            # Reject symlinks (Unix mode bits stored in upper 16 bits of external_attr)
            mode = (info.external_attr >> 16) & 0o170000
            if stat.S_ISLNK(mode):
                raise ModelUnavailableError(f"Rejected symlink entry in zip: {name!r}")
            if info.is_dir():
                continue
            if info.file_size > MAX_ZIP_ENTRY_BYTES:
                raise ModelUnavailableError(
                    f"Rejected oversized zip entry {name!r} ({info.file_size} > {MAX_ZIP_ENTRY_BYTES} bytes)"
                )
            if name.lower().endswith(spec.zip_member_suffix.lower()):
                candidates.append(info)

        if not candidates:
            raise ModelUnavailableError(f"No {spec.zip_member_suffix} entry found in {zip_path}")

        matched_sha = False
        tmp_fd, tmp_name = tempfile.mkstemp(prefix=".natupy_ext_", suffix=".tmp", dir=str(dst_path.parent))
        os.close(tmp_fd)
        tmp_p = pathlib.Path(tmp_name)
        try:
            for info in candidates:
                h = hashlib.sha256()
                written = 0
                with zf.open(info, "r") as src_fh, tmp_p.open("wb") as out_fh:
                    while True:
                        chunk = src_fh.read(READ_CHUNK_BYTES)
                        if not chunk:
                            break
                        written += len(chunk)
                        if written > MAX_ZIP_ENTRY_BYTES:
                            raise ModelUnavailableError(
                                f"Decompressed zip entry {info.filename!r} exceeded {MAX_ZIP_ENTRY_BYTES} byte cap"
                            )
                        h.update(chunk)
                        out_fh.write(chunk)
                if h.hexdigest() == spec.sha256:
                    os.replace(str(tmp_p), str(dst_path))
                    matched_sha = True
                    break
            if not matched_sha:
                raise ModelUnavailableError(
                    f"Zip archive for {spec.key} contained no ONNX file matching SHA-256 {spec.sha256[:12]}..."
                )
        finally:
            if tmp_p.exists():
                try:
                    tmp_p.unlink()
                except OSError:
                    pass


def ensure_model(
    key: str,
    *,
    model_dir: str | os.PathLike[str] | None = None,
    offline: bool = False,
    timeout_s: float = DOWNLOAD_TIMEOUT_S,
) -> pathlib.Path:
    """Return path to a SHA-256-verified ONNX model, downloading atomically on first use unless offline."""
    if key not in MODEL_MANIFEST:
        raise KeyError(f"Unknown NatuPy model key {key!r}; expected one of {sorted(MODEL_MANIFEST)}")
    spec = MODEL_MANIFEST[key]
    cache_dir = resolve_model_dir(model_dir)
    target = cache_dir / spec.filename

    ok, status = verify_model_file(target, spec)
    if ok:
        return target

    offline_flag = is_offline_mode(offline)
    if offline_flag:
        urls_str = ", ".join(spec.urls)
        raise ModelUnavailableError(
            f"Model {spec.key!r} is {status} at {target} and offline mode is enabled (NATUPY_OFFLINE=1). "
            f"Download manually from: {urls_str} (expected SHA-256: {spec.sha256})"
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    if status != "missing":
        errors.append(f"cached_file:{status}")

    for url in spec.urls:
        dl_fd, dl_name = tempfile.mkstemp(prefix=f".natupy_dl_{spec.key}_", suffix=".tmp", dir=str(cache_dir))
        os.close(dl_fd)
        dl_tmp = pathlib.Path(dl_name)
        try:
            _download_https_to_path(url, dl_tmp, timeout_s=timeout_s)
            if spec.archive_type == "zip":
                safe_extract_onnx_from_zip(dl_tmp, target, spec)
            else:
                actual_sha = compute_sha256(dl_tmp)
                if actual_sha != spec.sha256:
                    raise ModelUnavailableError(
                        f"SHA-256 mismatch for {spec.key} from {url} "
                        f"(got {actual_sha[:12]}..., expected {spec.sha256[:12]}...)"
                    )
                os.replace(str(dl_tmp), str(target))
            # Re-verify final target unconditionally
            ok_final, status_final = verify_model_file(target, spec)
            if ok_final:
                return target
            errors.append(f"{url}:final_verify:{status_final}")
        except (ModelUnavailableError, urllib.error.URLError, OSError, zipfile.BadZipFile, ValueError) as exc:
            errors.append(f"{url}:{exc}")
        finally:
            if dl_tmp.exists():
                try:
                    dl_tmp.unlink()
                except OSError:
                    pass

    raise ModelUnavailableError(
        f"Failed to acquire verified model {spec.key!r} (cache: {target}). "
        f"Tried URLs: {', '.join(spec.urls)}. Errors: {' | '.join(errors)}"
    )
