"""Verified Apache-2.0 ONNX model manifest, safe HTTPS downloader, and SHA-256 cache manager."""

from __future__ import annotations

import hashlib
import http.client
import ipaddress
import os
import pathlib
import socket
import ssl
import stat
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from typing import Any

from .._http import _SocketWatchdog, _create_deadline_connection

_ORIG_HTTPS_CONNECTION = http.client.HTTPSConnection

MAX_DOWNLOAD_BYTES: int = 128 * 1024 * 1024  # 128 MiB safety cap
MAX_ZIP_ENTRY_BYTES: int = 128 * 1024 * 1024  # 128 MiB extracted per-entry cap
MAX_ZIP_ENTRIES: int = 64  # Zip-bomb entry count cap
MAX_ZIP_TOTAL_BYTES: int = 256 * 1024 * 1024  # 256 MiB cumulative uncompressed cap
MAX_REDIRECTS: int = 5
DOWNLOAD_TIMEOUT_S: float = 120.0
READ_CHUNK_BYTES: int = 65536
_BLOCKED_HOST_SUFFIXES: tuple[str, ...] = (".local", ".internal", ".localhost")
_ENSURE_LOCKS_GUARD = threading.Lock()
_ENSURE_LOCKS: dict[tuple[str, str], threading.Lock] = {}


def _get_ensure_lock(cache_dir: pathlib.Path, key: str) -> threading.Lock:
    lock_id = (str(cache_dir), key)
    with _ENSURE_LOCKS_GUARD:
        lock = _ENSURE_LOCKS.get(lock_id)
        if lock is None:
            lock = threading.Lock()
            _ENSURE_LOCKS[lock_id] = lock
        return lock


def _get_response_socket(resp: Any) -> Any:
    """Extract the underlying socket from an HTTPResponse or urllib wrapper if available."""
    cur = resp
    for _ in range(3):
        fp = getattr(cur, "fp", None)
        if fp is None:
            break
        raw = getattr(fp, "raw", None)
        sock = getattr(raw, "_sock", None) if raw is not None else None
        if sock is not None:
            return sock
        sock = getattr(fp, "_sock", None)
        if sock is not None:
            return sock
        cur = fp
    return None


def _is_deadline_exceeded(watchdog: _SocketWatchdog | None, deadline: float | None) -> bool:
    if watchdog is not None and (watchdog.expired or watchdog.remaining() <= 0.0):
        return True
    if deadline is not None and time.monotonic() > deadline:
        return True
    return False


def _set_response_socket_timeout(resp: Any, timeout_s: float) -> None:
    """Propagate remaining wall-clock deadline to the underlying HTTP response socket."""
    t_val = max(0.005, float(timeout_s))
    sock = _get_response_socket(resp)
    if sock is not None and hasattr(sock, "settimeout"):
        try:
            sock.settimeout(t_val)
        except OSError:
            pass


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


def is_proxy_dns_allowed() -> bool:
    """Return True when NATUPY_ALLOW_PROXY_DNS opts in to non-global DNS IPs (e.g. transparent/Fake-IP proxies)."""
    return os.environ.get("NATUPY_ALLOW_PROXY_DNS", "").strip().lower() in ("1", "true", "yes")


def _build_ssl_context() -> ssl.SSLContext:
    """Create a TLS-verifying SSLContext honoring standard SSL_CERT_FILE / REQUESTS_CA_BUNDLE / CURL_CA_BUNDLE."""
    if not os.environ.get("SSL_CERT_FILE"):
        for env_key in ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
            ca_path = os.environ.get(env_key, "").strip()
            if ca_path and os.path.isfile(ca_path):
                return ssl.create_default_context(cafile=ca_path)
    return ssl.create_default_context()


def compute_sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(READ_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _compute_sha256_nofollow(path: pathlib.Path, *, expected_bytes: int = 0) -> tuple[str, int, str]:
    """Open regular file without following symlinks and return (sha256_hex, size_bytes, err_tag)."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), flags)
    except FileNotFoundError:
        return ("", 0, "missing")
    except OSError:
        return ("", 0, "symlink_rejected" if path.is_symlink() else "open_error")
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return ("", 0, "not_regular_file")
        if expected_bytes > 0 and st.st_size != expected_bytes:
            return (
                "",
                int(st.st_size),
                f"size_mismatch (implied sha256_mismatch: got {st.st_size} bytes, expected {expected_bytes})",
            )
        h = hashlib.sha256()
        total = 0
        with os.fdopen(fd, "rb", closefd=False) as fh:
            while True:
                chunk = fh.read(READ_CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                h.update(chunk)
        return (h.hexdigest(), total, "")
    finally:
        os.close(fd)


def verify_model_file(path: pathlib.Path, spec: ModelSpec) -> tuple[bool, str]:
    """Verify file exists, is a regular non-symlink file, matches expected byte size, and matches SHA-256."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return (False, "missing")
    except OSError:
        return (False, "stat_error")
    if stat.S_ISLNK(st.st_mode):
        return (False, "symlink_rejected")
    if not stat.S_ISREG(st.st_mode):
        return (False, "not_regular_file")
    if spec.expected_bytes > 0 and st.st_size != spec.expected_bytes:
        return (
            False,
            f"size_mismatch (implied sha256_mismatch: got {st.st_size} bytes, expected {spec.expected_bytes})",
        )
    actual, actual_size, err = _compute_sha256_nofollow(path, expected_bytes=spec.expected_bytes)
    if err:
        return (False, err)
    if spec.expected_bytes > 0 and actual_size != spec.expected_bytes:
        return (
            False,
            f"size_mismatch (implied sha256_mismatch: got {actual_size} bytes, expected {spec.expected_bytes})",
        )
    if actual != spec.sha256:
        return (False, f"sha256_mismatch (got {actual[:12]}..., expected {spec.sha256[:12]}...)")
    return (True, "ok")


def _ensure_public_ip(ip_str: str, url: str) -> None:
    """Reject loopback, private, link-local, multicast, unspecified, reserved, and non-global IPs."""
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError as exc:
        raise ModelUnavailableError(f"Invalid destination IP {ip_str!r} for model URL: {url!r}") from exc
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_unspecified
        or ip.is_reserved
    ):
        raise ModelUnavailableError(
            f"Refusing non-global destination IP {ip_str!r} for model URL: {url!r}. "
            "If running behind a transparent/Fake-IP DNS proxy, set HTTPS_PROXY or NATUPY_ALLOW_PROXY_DNS=1."
        )


def _validate_https_url(url: str) -> tuple[str, int]:
    """Syntactically validate HTTPS-only URL, rejecting control chars, userinfo, percent-encoded hosts, empty DNS labels, localhost/.local/.internal, and non-global or non-canonical IP literals."""
    if any(ord(c) < 32 or ord(c) == 127 for c in url):
        raise ModelUnavailableError(f"Refusing model URL containing control characters: {url!r}")
    try:
        parsed = urllib.parse.urlparse(url)
        port = parsed.port
    except ValueError as exc:
        raise ModelUnavailableError(f"Malformed model URL: {url!r}") from exc
    if (parsed.scheme or "").lower() != "https":
        raise ModelUnavailableError(f"Refusing non-HTTPS model URL: {url!r}")
    if "%" in (parsed.netloc or "") or "%" in (parsed.hostname or ""):
        raise ModelUnavailableError(f"Refusing percent-encoded host in model URL: {url!r}")
    if not parsed.hostname:
        raise ModelUnavailableError(f"Malformed model URL (missing host): {url!r}")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ModelUnavailableError(f"Refusing model URL containing userinfo: {url!r}")
    raw_host = parsed.hostname.lower()
    if not raw_host or raw_host.startswith(".") or raw_host.endswith("."):
        raise ModelUnavailableError(f"Refusing malformed host in model URL: {url!r}")
    if ":" not in raw_host and "" in raw_host.split("."):
        raise ModelUnavailableError(f"Refusing empty DNS label in model URL: {url!r}")
    host_l = raw_host
    if host_l == "localhost" or host_l.endswith(_BLOCKED_HOST_SUFFIXES):
        raise ModelUnavailableError(f"Refusing local/internal host for model URL: {url!r}")
    # Explicitly reject single-label pure-numeric or 0x-hex hostnames (decimal/hex IPv4 literals or overflows).
    if "." not in host_l and ":" not in host_l:
        if host_l.isdigit() or (
            host_l.startswith("0x")
            and len(host_l) > 2
            and all(ch in "0123456789abcdef" for ch in host_l[2:])
        ):
            raise ModelUnavailableError(f"Refusing numeric/hex IP literal host for model URL: {url!r}")
    ip_checked = False
    try:
        ipaddress.ip_address(host_l)
    except ValueError:
        pass
    else:
        _ensure_public_ip(host_l, url)
        ip_checked = True
    # Reject non-canonical IPv4 literals accepted by POSIX inet_aton (decimal, hex, octal, shorthand like 127.1).
    try:
        packed_v4 = socket.inet_aton(host_l)
    except OSError:
        packed_v4 = None
    if packed_v4 is not None:
        ip_obj = ipaddress.IPv4Address(packed_v4)
        if str(ip_obj) != host_l:
            raise ModelUnavailableError(
                f"Refusing non-canonical IPv4 literal {host_l!r} (resolves to {ip_obj}) for model URL: {url!r}"
            )
        if not ip_checked:
            _ensure_public_ip(str(ip_obj), url)
    eff_port = 443 if port is None else int(port)
    if not (1 <= eff_port <= 65535):
        raise ModelUnavailableError(f"Malformed port in model URL: {url!r}")
    return (host_l, eff_port)


def _resolve_dns_with_deadline(
    host: str,
    port: int,
    url: str,
    deadline: float | None,
) -> list[tuple[Any, Any, Any, str, Any]]:
    """Run socket.getaddrinfo bounded by an optional absolute monotonic wall-clock deadline."""
    if deadline is None:
        try:
            return socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
        except OSError as exc:
            raise ModelUnavailableError(f"DNS resolution failed for model URL {url!r}: {exc}") from exc

    rem = deadline - time.monotonic()
    if rem <= 0.0:
        raise TimeoutError(f"DNS resolution timed out for model URL {url!r}")

    result: list[tuple[Any, Any, Any, str, Any]] = []
    err_box: list[BaseException] = []
    done = threading.Event()

    def _worker() -> None:
        try:
            result.extend(socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM))
        except BaseException as exc:  # noqa: BLE001
            err_box.append(exc)
        finally:
            done.set()

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    if not done.wait(timeout=max(0.0, rem)):
        raise TimeoutError(f"DNS resolution timed out for model URL {url!r}")
    if err_box:
        exc = err_box[0]
        if isinstance(exc, OSError):
            raise ModelUnavailableError(f"DNS resolution failed for model URL {url!r}: {exc}") from exc
        raise exc
    if time.monotonic() > deadline:
        raise TimeoutError(f"DNS resolution timed out for model URL {url!r}")
    return result


def _validate_download_url(
    url: str,
    *,
    resolve_dns: bool = True,
    deadline: float | None = None,
) -> list[tuple[Any, Any, Any, str, Any]]:
    """Validate an HTTPS model download/redirect URL and verify all DNS-resolved IPs are globally routable."""
    host, port = _validate_https_url(url)
    if not resolve_dns:
        return []
    infos = _resolve_dns_with_deadline(host, port, url, deadline)
    if not infos:
        raise ModelUnavailableError(f"DNS resolution returned no addresses for model URL: {url!r}")
    for _af, _socktype, _proto, _canon, sockaddr in infos:
        _ensure_public_ip(str(sockaddr[0]), url)
    return infos


def _get_configured_https_proxy() -> str | None:
    """Return validated configured HTTPS/ALL proxy URL without evaluating NO_PROXY, or None if unconfigured."""
    proxies = urllib.request.getproxies()
    if not proxies:
        return None
    https_proxy: str | None = None
    all_proxy: str | None = None
    for key, val in proxies.items():
        if val is None:
            continue
        k = str(key).strip().lower()
        v = str(val).strip()
        if not v:
            continue
        if k == "https" and (https_proxy is None or key == "https"):
            https_proxy = v
        elif k == "all" and (all_proxy is None or key == "all"):
            all_proxy = v
    proxy_url = https_proxy or all_proxy
    if proxy_url is None:
        return None
    if any(ch in proxy_url for ch in ("\r", "\n", "\x00")):
        raise ModelUnavailableError("Refusing malformed HTTPS proxy URL containing control characters.")
    if "://" in proxy_url:
        try:
            parsed_proxy = urllib.parse.urlparse(proxy_url)
        except ValueError as exc:
            raise ModelUnavailableError("Refusing malformed HTTPS proxy URL.") from exc
        p_scheme = (parsed_proxy.scheme or "").lower()
        if p_scheme != "http":
            raise ModelUnavailableError(
                f"Refusing unsupported HTTPS proxy scheme {p_scheme!r}: "
                "only 'http://' proxy URLs or bare 'host:port' are supported by stdlib HTTPS CONNECT tunneling."
            )
        if not parsed_proxy.hostname:
            raise ModelUnavailableError("Refusing malformed HTTPS proxy URL (missing proxy host).")
    return proxy_url


def _resolve_https_proxy(url: str) -> str | None:
    """Return configured HTTPS proxy URL for `url`, or None when unproxied or bypassed via NO_PROXY."""
    host, port = _validate_https_url(url)
    host_port = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    if urllib.request.proxy_bypass(host) or urllib.request.proxy_bypass(host_port):
        return None
    return _get_configured_https_proxy()


class _DynamicHttpsProxyHandler(urllib.request.ProxyHandler):
    """Per-request HTTPS ProxyHandler honoring host:port NO_PROXY rules on every hop (including redirects)."""

    def __init__(self, proxies: dict[str, str] | str | None = None) -> None:
        if isinstance(proxies, str):
            self.proxies = {"https": proxies}
        elif isinstance(proxies, dict):
            self.proxies = {k.lower(): v for k, v in proxies.items() if k.lower() == "https"}
        else:
            self.proxies = {}

    def https_open(self, req: urllib.request.Request):
        # Clear any stale proxy state before evaluating NO_PROXY for the current target URL.
        if getattr(req, "_tunnel_host", None):
            req.host = req._tunnel_host
        elif req.has_proxy():
            parsed = urllib.parse.urlsplit(req.full_url)
            req.host = parsed.netloc
            req.selector = urllib.parse.urlunsplit(("", "", parsed.path or "/", parsed.query, ""))
        req._tunnel_host = None
        req.type = "https"
        for hdr_dict in (req.headers, req.unredirected_hdrs):
            for key in list(hdr_dict.keys()):
                if key.lower() == "proxy-authorization":
                    del hdr_dict[key]
        target_proxy = _resolve_https_proxy(req.full_url)
        if target_proxy is None:
            return None
        return self.proxy_open(req, target_proxy, "https")


class _BlockHttpHandler(urllib.request.HTTPHandler):
    """Defense-in-depth: refuse any plain HTTP request even if invoked indirectly."""

    def http_open(self, req):
        raise ModelUnavailableError(f"Refusing non-HTTPS model URL: {req.full_url!r}")


class _PinnedPublicHTTPSConnection(http.client.HTTPSConnection):
    """Connect only to DNS-validated global public IPs while preserving SNI/cert verification for `self.host`."""

    _watchdog: _SocketWatchdog | None = None

    def connect(self) -> None:
        if self._tunnel_host:
            raise ModelUnavailableError("HTTP CONNECT tunneling is disabled for model downloads.")
        host_fmt = f"[{self.host}]" if ":" in self.host and not self.host.startswith("[") else self.host
        url = f"https://{host_fmt}:{self.port}/"
        wd = self._watchdog
        timeout_val = self.timeout
        conn_deadline: float | None = None
        if wd is not None:
            conn_deadline = wd.deadline
        elif isinstance(timeout_val, (int, float)) and timeout_val > 0.0:
            conn_deadline = time.monotonic() + float(timeout_val)
        if _is_deadline_exceeded(wd, conn_deadline):
            raise TimeoutError(f"Connection timed out for {url}")
        infos = _validate_download_url(url, resolve_dns=True, deadline=conn_deadline)
        if _is_deadline_exceeded(wd, conn_deadline):
            raise TimeoutError(f"Connection timed out for {url}")
        last_err: OSError | None = None
        raw_sock: socket.socket | None = None
        for af, socktype, proto, _canon, sa in infos:
            if _is_deadline_exceeded(wd, conn_deadline):
                raise TimeoutError(f"Connection timed out for {url}")
            sock: socket.socket | None = None
            try:
                sock = socket.socket(af, socktype, proto)
                if conn_deadline is not None:
                    rem = conn_deadline - time.monotonic()
                    if rem <= 0.0 or (wd is not None and wd.expired):
                        sock.close()
                        raise TimeoutError(f"Connection timed out for {url}")
                    sock.settimeout(max(0.005, rem))
                else:
                    sock.settimeout(self.timeout)
                if wd is not None:
                    wd.register(sock)
                if getattr(self, "source_address", None):
                    sock.bind(self.source_address)
                sock.connect(sa)
                if _is_deadline_exceeded(wd, conn_deadline):
                    sock.close()
                    raise TimeoutError(f"Connection timed out for {url}")
                raw_sock = sock
                break
            except OSError as exc:
                last_err = exc
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
                if _is_deadline_exceeded(wd, conn_deadline):
                    raise TimeoutError(f"Connection timed out for {url}") from exc
        if raw_sock is None:
            if last_err is not None:
                raise last_err
            raise OSError("getaddrinfo returns an empty list")
        self.sock = raw_sock
        if conn_deadline is not None:
            rem = conn_deadline - time.monotonic()
            if rem <= 0.0 or (wd is not None and wd.expired):
                self.close()
                raise TimeoutError(f"TLS handshake timed out for {url}")
            raw_sock.settimeout(max(0.005, rem))
        try:
            ssl_sock = self._context.wrap_socket(
                raw_sock,
                server_hostname=self.host,
                do_handshake_on_connect=False,
            )
        except TypeError:
            # Fallback for custom/mocked SSLContext without do_handshake_on_connect kwarg
            ssl_sock = self._context.wrap_socket(raw_sock, server_hostname=self.host)
            self.sock = ssl_sock
            if wd is not None:
                wd.register(ssl_sock)
            if _is_deadline_exceeded(wd, conn_deadline):
                self.close()
                raise TimeoutError(f"TLS handshake timed out for {url}")
            return

        # Register the live SSLSocket (which detached raw_sock's fd) BEFORE do_handshake().
        self.sock = ssl_sock
        if wd is not None:
            wd.register(ssl_sock)
        if conn_deadline is not None:
            rem = conn_deadline - time.monotonic()
            if rem <= 0.0 or (wd is not None and wd.expired):
                self.close()
                raise TimeoutError(f"TLS handshake timed out for {url}")
            ssl_sock.settimeout(max(0.005, rem))
        try:
            ssl_sock.do_handshake()
        except OSError as exc:
            if _is_deadline_exceeded(wd, conn_deadline):
                self.close()
                raise TimeoutError(f"TLS handshake timed out for {url}") from exc
            raise
        if _is_deadline_exceeded(wd, conn_deadline):
            self.close()
            raise TimeoutError(f"TLS handshake timed out for {url}")

    def send(self, data) -> None:
        wd = self._watchdog
        if wd is not None and self.sock is not None:
            rem = wd.remaining()
            if rem <= 0.0 or wd.expired:
                raise TimeoutError("Request send timed out")
            try:
                self.sock.settimeout(max(0.005, rem))
            except OSError:
                pass
        super().send(data)

    def getresponse(self):
        wd = self._watchdog
        if wd is not None and self.sock is not None:
            rem = wd.remaining()
            if rem <= 0.0 or wd.expired:
                raise TimeoutError("Response read timed out")
            wd.register(self.sock)
            try:
                self.sock.settimeout(max(0.005, rem))
            except OSError:
                pass
        return super().getresponse()


_ORIG_PINNED_HTTPS_CONNECTION = _PinnedPublicHTTPSConnection


class _WatchdogHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection enforcing _SocketWatchdog across DNS, TCP connect, proxy CONNECT, TLS handshake, send, and headers."""

    _watchdog: _SocketWatchdog | None = None

    def connect(self) -> None:
        wd = self._watchdog
        if wd is None:
            super().connect()
            return
        raw_sock = _create_deadline_connection(
            (self.host, self.port),
            wd,
            getattr(self, "source_address", None),
        )
        self.sock = raw_sock
        if self._tunnel_host:
            server_hostname = self._tunnel_host
            rem = wd.remaining()
            if rem <= 0.0 or wd.expired:
                self.close()
                raise TimeoutError("Tunnel connect timed out")
            raw_sock.settimeout(max(0.005, rem))
            try:
                self._tunnel()
            except (OSError, http.client.HTTPException) as exc:
                if wd.expired or wd.remaining() <= 0.0:
                    self.close()
                    raise TimeoutError("Tunnel connect timed out") from exc
                raise
            if wd.expired or wd.remaining() <= 0.0:
                self.close()
                raise TimeoutError("Tunnel connect timed out")
        else:
            server_hostname = self.host

        rem = wd.remaining()
        if rem <= 0.0 or wd.expired:
            self.close()
            raise TimeoutError("TLS handshake timed out")
        raw_sock.settimeout(max(0.005, rem))
        try:
            ssl_sock = self._context.wrap_socket(
                raw_sock,
                server_hostname=server_hostname,
                do_handshake_on_connect=False,
            )
        except TypeError:
            ssl_sock = self._context.wrap_socket(raw_sock, server_hostname=server_hostname)
            self.sock = ssl_sock
            wd.register(ssl_sock)
            if wd.expired or wd.remaining() <= 0.0:
                self.close()
                raise TimeoutError("TLS handshake timed out")
            return

        # Register the live SSLSocket (which detached raw_sock's fd) BEFORE do_handshake().
        self.sock = ssl_sock
        wd.register(ssl_sock)
        rem = wd.remaining()
        if rem <= 0.0 or wd.expired:
            self.close()
            raise TimeoutError("TLS handshake timed out")
        ssl_sock.settimeout(max(0.005, rem))
        try:
            ssl_sock.do_handshake()
        except OSError as exc:
            if wd.expired or wd.remaining() <= 0.0:
                self.close()
                raise TimeoutError("TLS handshake timed out") from exc
            raise
        if wd.expired or wd.remaining() <= 0.0:
            self.close()
            raise TimeoutError("TLS handshake timed out")

    def send(self, data) -> None:
        wd = self._watchdog
        if wd is not None and self.sock is not None:
            rem = wd.remaining()
            if rem <= 0.0 or wd.expired:
                raise TimeoutError("Request send timed out")
            try:
                self.sock.settimeout(max(0.005, rem))
            except OSError:
                pass
        super().send(data)

    def getresponse(self):
        wd = self._watchdog
        if wd is not None and self.sock is not None:
            rem = wd.remaining()
            if rem <= 0.0 or wd.expired:
                raise TimeoutError("Response read timed out")
            wd.register(self.sock)
            try:
                self.sock.settimeout(max(0.005, rem))
            except OSError:
                pass
        return super().getresponse()


class _DeadlineHTTPSHandler(urllib.request.HTTPSHandler):
    """HTTPSHandler that enforces an optional absolute monotonic wall-clock deadline and socket watchdog on every hop."""

    def __init__(
        self,
        *,
        context: ssl.SSLContext,
        deadline: float | None = None,
        watchdog: _SocketWatchdog | None = None,
    ) -> None:
        super().__init__(context=context)
        self._watchdog = watchdog
        self._deadline = watchdog.deadline if (deadline is None and watchdog is not None) else deadline

    def _apply_deadline(self, req: urllib.request.Request) -> None:
        if self._watchdog is not None and self._watchdog.expired:
            raise TimeoutError(f"Download timed out before connecting to {req.full_url}")
        if self._deadline is None:
            return
        rem = self._deadline - time.monotonic()
        if rem <= 0.0:
            raise TimeoutError(f"Download timed out before connecting to {req.full_url}")
        req.timeout = max(0.005, rem)

    def _resolve_conn_class(self, http_class: Any) -> Any:
        wd = self._watchdog
        if wd is None:
            return http_class
        if http_class is _ORIG_HTTPS_CONNECTION:
            return type("_BoundWatchdogHTTPSConnection", (_WatchdogHTTPSConnection,), {"_watchdog": wd})
        if http_class is _ORIG_PINNED_HTTPS_CONNECTION:
            return type("_BoundPinnedPublicHTTPSConnection", (_PinnedPublicHTTPSConnection,), {"_watchdog": wd})
        return http_class

    def do_open(self, http_class, req, **http_conn_args):
        wd = self._watchdog
        deadline = self._deadline
        if _is_deadline_exceeded(wd, deadline):
            raise TimeoutError(f"Download timed out before connecting to {req.full_url}")

        conn_cls = self._resolve_conn_class(http_class)
        host = req.host
        if not host:
            raise urllib.error.URLError("no host given")

        h = conn_cls(host, timeout=req.timeout, **http_conn_args)
        h.set_debuglevel(self._debuglevel)

        headers = dict(req.unredirected_hdrs)
        headers.update({k: v for k, v in req.headers.items() if k not in headers})
        headers["Connection"] = "close"
        headers = {name.title(): val for name, val in headers.items()}

        if req._tunnel_host:
            tunnel_headers = {}
            proxy_auth_hdr = "Proxy-Authorization"
            if proxy_auth_hdr in headers:
                tunnel_headers[proxy_auth_hdr] = headers[proxy_auth_hdr]
                del headers[proxy_auth_hdr]
            h.set_tunnel(req._tunnel_host, headers=tunnel_headers)

        try:
            try:
                h.request(
                    req.get_method(),
                    req.selector,
                    req.data,
                    headers,
                    encode_chunked=req.has_header("Transfer-encoding"),
                )
            except ModelUnavailableError:
                raise
            except OSError as err:
                if isinstance(err, (TimeoutError, socket.timeout)) or _is_deadline_exceeded(wd, deadline):
                    raise TimeoutError(f"Download timed out for {req.full_url}") from err
                raise urllib.error.URLError(err)

            if _is_deadline_exceeded(wd, deadline):
                raise TimeoutError(f"Download timed out before reading response headers for {req.full_url}")
            conn_sock = getattr(h, "sock", None)
            if conn_sock is not None:
                if wd is not None:
                    wd.register(conn_sock)
                if deadline is not None and hasattr(conn_sock, "settimeout"):
                    try:
                        conn_sock.settimeout(max(0.005, deadline - time.monotonic()))
                    except OSError:
                        pass

            r = h.getresponse()
        except ModelUnavailableError:
            h.close()
            raise
        except (
            TimeoutError,
            socket.timeout,
            urllib.error.URLError,
            http.client.HTTPException,
            OSError,
            ValueError,
        ) as exc:
            h.close()
            reason = getattr(exc, "reason", None)
            if (
                isinstance(exc, (TimeoutError, socket.timeout))
                or isinstance(reason, (TimeoutError, socket.timeout))
                or _is_deadline_exceeded(wd, deadline)
            ):
                raise TimeoutError(f"Download timed out for {req.full_url}") from exc
            raise
        except BaseException:
            h.close()
            raise

        if wd is not None:
            resp_sock = _get_response_socket(r)
            if resp_sock is not None:
                wd.register(resp_sock)
        if _is_deadline_exceeded(wd, deadline):
            try:
                r.close()
            except Exception:
                pass
            h.close()
            raise TimeoutError(f"Download timed out reading response headers for {req.full_url}")

        if h.sock:
            h.sock.close()
            h.sock = None

        r.url = req.get_full_url()
        r.msg = r.reason
        return r

    def https_open(self, req):
        self._apply_deadline(req)
        return self.do_open(http.client.HTTPSConnection, req, context=self._context)


class _PinnedPublicHTTPSHandler(_DeadlineHTTPSHandler):
    def https_open(self, req):
        self._apply_deadline(req)
        return self.do_open(_PinnedPublicHTTPSConnection, req, context=self._context)


class _ProxyAwareHTTPSHandler(_DeadlineHTTPSHandler):
    """TLS-verifying HTTPS handler supporting CONNECT tunneling while keeping pinned direct connections."""

    def __init__(
        self,
        *,
        context: ssl.SSLContext,
        allow_direct_private_dns: bool = False,
        deadline: float | None = None,
        watchdog: _SocketWatchdog | None = None,
    ) -> None:
        super().__init__(context=context, deadline=deadline, watchdog=watchdog)
        self._allow_direct_private_dns = bool(allow_direct_private_dns)

    def https_open(self, req):
        self._apply_deadline(req)
        if getattr(req, "_tunnel_host", None) or self._allow_direct_private_dns:
            return self.do_open(http.client.HTTPSConnection, req, context=self._context)
        return self.do_open(_PinnedPublicHTTPSConnection, req, context=self._context)


class _SafeHttpsRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Allow bounded HTTPS-only public redirects (required for HuggingFace/CDN resolution) and block SSRF/downgrades."""

    def __init__(
        self,
        max_redirects: int = MAX_REDIRECTS,
        resolve_dns: bool = True,
        *,
        enforce_proxy_bypass_dns: bool = False,
        deadline: float | None = None,
        watchdog: _SocketWatchdog | None = None,
    ) -> None:
        self._max_redirects = max_redirects
        self._resolve_dns = bool(resolve_dns)
        self._enforce_proxy_bypass_dns = bool(enforce_proxy_bypass_dns)
        self._watchdog = watchdog
        self._deadline = watchdog.deadline if (deadline is None and watchdog is not None) else deadline
        self._count = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if _is_deadline_exceeded(self._watchdog, self._deadline):
            raise TimeoutError(f"Download timed out during redirect from {req.full_url}")
        self._count += 1
        if self._count > self._max_redirects:
            raise urllib.error.HTTPError(req.full_url, code, "Too many redirects", headers, fp)
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        need_dns = self._resolve_dns
        if not need_dns and self._enforce_proxy_bypass_dns and _resolve_https_proxy(resolved) is None:
            need_dns = True
        _validate_download_url(resolved, resolve_dns=need_dns, deadline=self._deadline)
        if _is_deadline_exceeded(self._watchdog, self._deadline):
            raise TimeoutError(f"Download timed out before redirect to {resolved}")
        new_req = super().redirect_request(req, fp, code, msg, headers, resolved)
        if new_req is not None:
            if self._deadline is not None:
                rem = self._deadline - time.monotonic()
                if rem <= 0.0 or (self._watchdog is not None and self._watchdog.expired):
                    raise TimeoutError(f"Download timed out before redirect to {resolved}")
                new_req.timeout = max(0.005, rem)
            # Strip Proxy-Authorization so proxy credentials cannot leak across redirects (e.g. into NO_PROXY).
            for hdr_dict in (new_req.headers, new_req.unredirected_hdrs):
                for key in list(hdr_dict.keys()):
                    if key.lower() == "proxy-authorization":
                        del hdr_dict[key]
        return new_req


def _download_https_to_path(url: str, dst: pathlib.Path, *, timeout_s: float = DOWNLOAD_TIMEOUT_S) -> None:
    eff_timeout = max(0.1, float(timeout_s))
    deadline = time.monotonic() + eff_timeout
    initial_proxy = _resolve_https_proxy(url)
    configured_proxy = initial_proxy if initial_proxy is not None else _get_configured_https_proxy()
    allow_proxy_dns = is_proxy_dns_allowed()
    ssl_ctx = _build_ssl_context()
    watchdog = _SocketWatchdog(deadline)
    if configured_proxy is not None:
        if initial_proxy is None:
            _validate_download_url(url, resolve_dns=not allow_proxy_dns, deadline=deadline)
        # Proxy-routed HTTPS mode: standard CONNECT tunneling with full TLS verification.
        # Only configure the "https" proxy key (never "http", as plain HTTP is blocked),
        # and re-evaluate NO_PROXY (including host:port rules) dynamically on every hop so
        # both proxied -> NO_PROXY and NO_PROXY -> proxied redirects route safely.
        opener = urllib.request.build_opener(
            _DynamicHttpsProxyHandler({"https": configured_proxy}),
            _BlockHttpHandler(),
            _ProxyAwareHTTPSHandler(
                context=ssl_ctx,
                allow_direct_private_dns=allow_proxy_dns,
                deadline=deadline,
                watchdog=watchdog,
            ),
            _SafeHttpsRedirectHandler(
                MAX_REDIRECTS,
                resolve_dns=False,
                enforce_proxy_bypass_dns=not allow_proxy_dns,
                deadline=deadline,
                watchdog=watchdog,
            ),
        )
    elif allow_proxy_dns:
        # Direct mode with opt-in transparent/Fake-IP DNS escape hatch (NATUPY_ALLOW_PROXY_DNS=1).
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _BlockHttpHandler(),
            _DeadlineHTTPSHandler(context=ssl_ctx, deadline=deadline, watchdog=watchdog),
            _SafeHttpsRedirectHandler(MAX_REDIRECTS, resolve_dns=False, deadline=deadline, watchdog=watchdog),
        )
    else:
        # Default strict direct mode: DNS-pinned public IP enforcement (anti-SSRF & anti-rebinding).
        _validate_download_url(url, resolve_dns=True, deadline=deadline)
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _BlockHttpHandler(),
            _PinnedPublicHTTPSHandler(context=ssl_ctx, deadline=deadline, watchdog=watchdog),
            _SafeHttpsRedirectHandler(MAX_REDIRECTS, resolve_dns=True, deadline=deadline, watchdog=watchdog),
        )
    rem_open = deadline - time.monotonic()
    if rem_open <= 0.0:
        raise TimeoutError(f"Download timed out after {eff_timeout:.1f}s wall-clock deadline for {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "ComfyUI-NatuPy/0.4.3"})
    total = 0
    watchdog.start()
    try:
        with opener.open(req, timeout=max(0.005, rem_open)) as resp:
            resp_sock = _get_response_socket(resp)
            if resp_sock is not None:
                watchdog.register(resp_sock)
            if _is_deadline_exceeded(watchdog, deadline):
                raise TimeoutError(
                    f"Download timed out after {eff_timeout:.1f}s wall-clock deadline for {url}"
                )
            final_url = getattr(resp, "geturl", lambda: url)()
            _validate_https_url(final_url)
            read_fn = getattr(resp, "read1", None)
            if not callable(read_fn):
                read_fn = resp.read
            with dst.open("wb") as out_fh:
                while True:
                    rem = deadline - time.monotonic()
                    if watchdog.expired or rem <= 0.0:
                        raise TimeoutError(
                            f"Download timed out after {eff_timeout:.1f}s wall-clock deadline for {url}"
                        )
                    _set_response_socket_timeout(resp, rem)
                    chunk = read_fn(READ_CHUNK_BYTES)
                    if _is_deadline_exceeded(watchdog, deadline):
                        raise TimeoutError(
                            f"Download timed out after {eff_timeout:.1f}s wall-clock deadline for {url}"
                        )
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_DOWNLOAD_BYTES:
                        raise ModelUnavailableError(
                            f"Download exceeded {MAX_DOWNLOAD_BYTES} byte safety cap for {url}"
                        )
                    out_fh.write(chunk)
        if _is_deadline_exceeded(watchdog, deadline):
            raise TimeoutError(
                f"Download timed out after {eff_timeout:.1f}s wall-clock deadline for {url}"
            )
    except ModelUnavailableError:
        raise
    except (TimeoutError, socket.timeout) as exc:
        raise TimeoutError(
            f"Download timed out after {eff_timeout:.1f}s wall-clock deadline for {url}"
        ) from exc
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as exc:
        reason = getattr(exc, "reason", None)
        if (
            _is_deadline_exceeded(watchdog, deadline)
            or isinstance(reason, (TimeoutError, socket.timeout))
        ):
            raise TimeoutError(
                f"Download timed out after {eff_timeout:.1f}s wall-clock deadline for {url}"
            ) from exc
        raise
    finally:
        watchdog.cancel()


def safe_extract_onnx_from_zip(
    zip_path: pathlib.Path,
    dst_path: pathlib.Path,
    spec: ModelSpec,
) -> None:
    """Safely extract the matching verified ONNX entry from a zip archive (blocks zip-slip, symlinks, zip bombs)."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > MAX_ZIP_ENTRIES:
            raise ModelUnavailableError(
                f"Rejected zip archive with too many entries ({len(infos)} > {MAX_ZIP_ENTRIES})"
            )
        candidates: list[zipfile.ZipInfo] = []
        declared_total_bytes = 0
        for info in infos:
            name = info.filename
            # Reject null bytes, absolute paths, backslashes, and parent traversals
            if "\x00" in name or name.startswith("/") or name.startswith("\\") or ":" in name:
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
            if info.file_size < 0 or info.file_size > MAX_ZIP_ENTRY_BYTES:
                raise ModelUnavailableError(
                    f"Rejected oversized zip entry {name!r} ({info.file_size} > {MAX_ZIP_ENTRY_BYTES} bytes)"
                )
            declared_total_bytes += int(info.file_size)
            if declared_total_bytes > MAX_ZIP_TOTAL_BYTES:
                raise ModelUnavailableError(
                    f"Rejected zip archive exceeding cumulative {MAX_ZIP_TOTAL_BYTES} byte uncompressed cap"
                )
            if name.lower().endswith(spec.zip_member_suffix.lower()):
                candidates.append(info)

        if not candidates:
            raise ModelUnavailableError(f"No {spec.zip_member_suffix} entry found in {zip_path}")

        matched_sha = False
        total_written = 0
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
                        total_written += len(chunk)
                        if written > MAX_ZIP_ENTRY_BYTES:
                            raise ModelUnavailableError(
                                f"Decompressed zip entry {info.filename!r} exceeded {MAX_ZIP_ENTRY_BYTES} byte cap"
                            )
                        if total_written > MAX_ZIP_TOTAL_BYTES:
                            raise ModelUnavailableError(
                                f"Decompressed zip archive exceeded cumulative {MAX_ZIP_TOTAL_BYTES} byte cap"
                            )
                        h.update(chunk)
                        out_fh.write(chunk)
                size_ok = spec.expected_bytes <= 0 or written == spec.expected_bytes
                if size_ok and h.hexdigest() == spec.sha256:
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

    with _get_ensure_lock(cache_dir, key):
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
                    dl_size = dl_tmp.stat().st_size
                    if spec.expected_bytes > 0 and dl_size != spec.expected_bytes:
                        raise ModelUnavailableError(
                            f"Size mismatch for {spec.key} from {url} "
                            f"(got {dl_size} bytes, expected {spec.expected_bytes})"
                        )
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
            except (
                ModelUnavailableError,
                urllib.error.URLError,
                http.client.HTTPException,
                OSError,
                zipfile.BadZipFile,
                ValueError,
            ) as exc:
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
