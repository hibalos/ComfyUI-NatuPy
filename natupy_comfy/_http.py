"""Hardened stdlib-only HTTP/URL security helper shared by advisor.py and prompt_gate.py.

Enforces:
- Strict URL parsing (rejects malformed ports, userinfo, non-http(s) schemes, query/fragment)
- Loopback-only by default (127.0.0.1, localhost, ::1); remote URLs require explicit server-side env opt-in
- Origin-bound credentials (bearer tokens sent to non-loopback ONLY when origin is explicitly allowlisted)
- Disabled HTTP redirects (3xx blocked) and disabled environment proxies
- True wall-clock deadline enforced across chunked 8192-byte socket reads + 1 MiB response bound
- Defensive JSON parsing catching RecursionError / OverflowError / ValueError / TypeError
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import os
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
MAX_HTTP_BYTES: int = 1_048_576  # 1 MiB hard cap
READ_CHUNK_BYTES: int = 8192
_ORIG_GETADDRINFO = socket.getaddrinfo


def is_loopback_host(host: str) -> bool:
    return host.lower() in LOOPBACK_HOSTS


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject all 3xx redirects so Authorization headers can never be forwarded."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, "Redirects disabled", headers, fp)


def _canonical_origin(scheme: str, hostname: str, port: int | None) -> str:
    host_l = hostname.lower()
    eff_port = port if port is not None else (443 if scheme == "https" else 80)
    host_fmt = f"[{host_l}]" if ":" in host_l else host_l
    return f"{scheme}://{host_fmt}:{eff_port}"


def validate_and_normalize_base_url(
    base_url: str,
    *,
    strip_v1: bool = False,
) -> tuple[str | None, str, bool, str]:
    """Validate URL strictly and return (normalized_url_or_None, canonical_origin, is_loopback, err_tag)."""
    raw_orig = base_url or ""
    if any(ord(c) < 32 or ord(c) == 127 for c in raw_orig):
        return (None, "", False, "invalid_url")
    raw = raw_orig.strip()
    if not raw:
        return (None, "", False, "empty_url")
    try:
        parsed = urllib.parse.urlparse(raw)
        port = parsed.port  # raises ValueError on malformed ports
    except ValueError:
        return (None, "", False, "invalid_url")

    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        return (None, "", False, "invalid_scheme")
    if not parsed.hostname:
        return (None, "", False, "invalid_host")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return (None, "", False, "invalid_url_userinfo")
    if parsed.params or parsed.query or parsed.fragment:
        return (None, "", False, "invalid_url")

    host_l = parsed.hostname.lower()
    loopback = is_loopback_host(host_l)
    origin = _canonical_origin(scheme, host_l, port)

    path = parsed.path.rstrip("/")
    if strip_v1 and path.lower().endswith("/v1"):
        path = path[:-3].rstrip("/")
    norm = f"{scheme}://{parsed.netloc}{path}"
    return (norm, origin, loopback, "")


def _parse_allowed_origins(env_name: str) -> set[str]:
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return set()
    origins: set[str] = set()
    for item in raw.split(","):
        norm, origin, _, _ = validate_and_normalize_base_url(item.strip(), strip_v1=False)
        if norm is not None and origin:
            origins.add(origin)
    return origins


def resolve_endpoint_policy(
    base_url: str,
    *,
    strip_v1: bool,
    allow_remote_env: str,
    allowed_origins_env: str,
    api_key_env: str,
) -> tuple[str | None, str, str]:
    """Validate URL, enforce loopback/remote opt-in, and bind API key strictly to loopback or allowlisted origins.

    Returns (normalized_url_or_None, bearer_token_or_empty, error_tag_or_empty).
    """
    norm_url, origin, is_loopback, err = validate_and_normalize_base_url(base_url, strip_v1=strip_v1)
    if norm_url is None:
        return (None, "", err)

    token = os.environ.get(api_key_env, "").strip()
    if is_loopback:
        return (norm_url, token, "")

    allow_remote = os.environ.get(allow_remote_env, "").strip() == "1"
    if not allow_remote:
        return (None, "", "BLOCKED_REMOTE_URL")

    # Never forward API keys to arbitrary non-loopback workflow URLs unless origin is explicitly allowlisted!
    allowed_origins = _parse_allowed_origins(allowed_origins_env)
    bound_token = token if (token and origin in allowed_origins) else ""
    return (norm_url, bound_token, "")


def _set_response_socket_timeout(resp: Any, timeout_s: float) -> None:
    """Propagate remaining wall-clock deadline to the underlying HTTP response socket."""
    t_val = max(0.01, float(timeout_s))
    fp = getattr(resp, "fp", None)
    if fp is None:
        return
    raw = getattr(fp, "raw", None)
    sock = getattr(raw, "_sock", None) if raw is not None else None
    if sock is None:
        sock = getattr(fp, "_sock", None)
    if sock is not None and hasattr(sock, "settimeout"):
        try:
            sock.settimeout(t_val)
        except OSError:
            pass


class _SocketWatchdog:
    """Enforces a strict wall-clock deadline across DNS, TCP connect, TLS handshake, status line, headers, 100-Continue, chunk-size, and body."""

    def __init__(self, deadline: float) -> None:
        self.deadline = float(deadline)
        self.expired = False
        self._lock = threading.Lock()
        self._socks: list[socket.socket] = []
        self._timer: threading.Timer | None = None

    def remaining(self) -> float:
        return self.deadline - time.monotonic()

    def start(self) -> None:
        rem = max(0.005, self.remaining())
        t = threading.Timer(rem, self._fire)
        t.daemon = True
        self._timer = t
        t.start()

    def register(self, sock: Any) -> None:
        if sock is None:
            return
        with self._lock:
            self._socks.append(sock)
            already = self.expired
        if already:
            self._close_sock(sock)

    @staticmethod
    def _close_sock(sock: Any) -> None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            sock.close()
        except OSError:
            pass

    def _fire(self) -> None:
        with self._lock:
            self.expired = True
            socks = list(self._socks)
        for s in socks:
            self._close_sock(s)

    def cancel(self) -> None:
        if self._timer is not None:
            self._timer.cancel()


def _resolve_host_with_deadline(host: str, port: int, watchdog: _SocketWatchdog) -> list[Any]:
    """Run socket.getaddrinfo bounded by the absolute wall-clock deadline (zero-thread fast-path for IP literals)."""
    rem = watchdog.remaining()
    if rem <= 0.0 or watchdog.expired:
        raise TimeoutError("DNS resolution timed out")

    # Fast-path IP literals without spawning a DNS worker thread (preserves monkeypatched socket.getaddrinfo).
    if socket.getaddrinfo is _ORIG_GETADDRINFO:
        try:
            ip = ipaddress.ip_address(host.strip("[]"))
        except ValueError:
            ip = None
        if ip is not None and not getattr(ip, "scope_id", None):
            if isinstance(ip, ipaddress.IPv6Address):
                return [(socket.AF_INET6, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (str(ip), int(port), 0, 0))]
            return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (str(ip), int(port)))]

    result: list[Any] = []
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
    if not done.wait(timeout=max(0.0, watchdog.remaining())):
        raise TimeoutError("DNS resolution timed out")
    if watchdog.expired or watchdog.remaining() <= 0.0:
        raise TimeoutError("DNS resolution timed out")
    if err_box:
        raise err_box[0]
    if not result:
        raise OSError("getaddrinfo returns an empty list")
    return result


def _create_deadline_connection(
    address: tuple[str, int],
    watchdog: _SocketWatchdog,
    source_address: tuple[str, int] | None = None,
) -> socket.socket:
    """Resolve DNS and open a TCP socket while strictly honoring watchdog's wall-clock deadline."""
    host, port = address
    infos = _resolve_host_with_deadline(host, port, watchdog)
    last_err: OSError | None = None
    for af, socktype, proto, _canonname, sa in infos:
        rem = watchdog.remaining()
        if rem <= 0.0 or watchdog.expired:
            raise TimeoutError("TCP connect timed out")
        sock: socket.socket | None = None
        try:
            sock = socket.socket(af, socktype, proto)
            sock.settimeout(max(0.005, rem))
            # Register BEFORE connect() so the watchdog can abort stalled TCP handshakes.
            watchdog.register(sock)
            if source_address:
                sock.bind(source_address)
            sock.connect(sa)
            if watchdog.expired or watchdog.remaining() <= 0.0:
                sock.close()
                raise TimeoutError("TCP connect timed out")
            return sock
        except OSError as exc:
            last_err = exc
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
            if watchdog.expired or watchdog.remaining() <= 0.0:
                raise TimeoutError("TCP connect timed out") from exc
    if last_err is not None:
        raise last_err
    raise OSError("getaddrinfo returns an empty list")


def _make_deadline_handlers(watchdog: _SocketWatchdog) -> tuple[urllib.request.HTTPHandler, urllib.request.HTTPSHandler]:
    class _DeadlineHTTPConnection(http.client.HTTPConnection):
        def connect(self) -> None:
            self.sock = _create_deadline_connection(
                (self.host, self.port),
                watchdog,
                getattr(self, "source_address", None),
            )
            if self._tunnel_host:
                rem = watchdog.remaining()
                if rem <= 0.0 or watchdog.expired:
                    self.close()
                    raise TimeoutError("Tunnel connect timed out")
                self.sock.settimeout(max(0.005, rem))
                self._tunnel()

        def send(self, data) -> None:
            if self.sock is not None:
                rem = watchdog.remaining()
                if rem <= 0.0 or watchdog.expired:
                    raise TimeoutError("Request send timed out")
                try:
                    self.sock.settimeout(max(0.005, rem))
                except OSError:
                    pass
            super().send(data)

        def getresponse(self):
            if self.sock is not None:
                rem = watchdog.remaining()
                if rem <= 0.0 or watchdog.expired:
                    raise TimeoutError("Response read timed out")
                try:
                    self.sock.settimeout(max(0.005, rem))
                except OSError:
                    pass
            return super().getresponse()

    class _DeadlineHTTPSConnection(http.client.HTTPSConnection):
        def connect(self) -> None:
            raw_sock = _create_deadline_connection(
                (self.host, self.port),
                watchdog,
                getattr(self, "source_address", None),
            )
            self.sock = raw_sock
            if self._tunnel_host:
                server_hostname = self._tunnel_host
                rem = watchdog.remaining()
                if rem <= 0.0 or watchdog.expired:
                    self.close()
                    raise TimeoutError("Tunnel connect timed out")
                raw_sock.settimeout(max(0.005, rem))
                self._tunnel()
            else:
                server_hostname = self.host

            rem = watchdog.remaining()
            if rem <= 0.0 or watchdog.expired:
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
                # Fallback only for custom/mocked SSLContext without do_handshake_on_connect kwarg
                ssl_sock = self._context.wrap_socket(raw_sock, server_hostname=server_hostname)
                self.sock = ssl_sock
                watchdog.register(ssl_sock)
                if watchdog.expired or watchdog.remaining() <= 0.0:
                    self.close()
                    raise TimeoutError("TLS handshake timed out")
                return

            # Register the live SSLSocket (which detached raw_sock's fd) BEFORE do_handshake()!
            self.sock = ssl_sock
            watchdog.register(ssl_sock)
            rem = watchdog.remaining()
            if rem <= 0.0 or watchdog.expired:
                self.close()
                raise TimeoutError("TLS handshake timed out")
            ssl_sock.settimeout(max(0.005, rem))
            ssl_sock.do_handshake()
            if watchdog.expired or watchdog.remaining() <= 0.0:
                self.close()
                raise TimeoutError("TLS handshake timed out")

        def send(self, data) -> None:
            if self.sock is not None:
                rem = watchdog.remaining()
                if rem <= 0.0 or watchdog.expired:
                    raise TimeoutError("Request send timed out")
                try:
                    self.sock.settimeout(max(0.005, rem))
                except OSError:
                    pass
            super().send(data)

        def getresponse(self):
            if self.sock is not None:
                rem = watchdog.remaining()
                if rem <= 0.0 or watchdog.expired:
                    raise TimeoutError("Response read timed out")
                try:
                    self.sock.settimeout(max(0.005, rem))
                except OSError:
                    pass
            return super().getresponse()

    class _DeadlineHTTPHandler(urllib.request.HTTPHandler):
        def http_open(self, req):
            return self.do_open(_DeadlineHTTPConnection, req)

    class _DeadlineHTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, req):
            return self.do_open(_DeadlineHTTPSConnection, req, context=self._context)

    return (_DeadlineHTTPHandler(), _DeadlineHTTPSHandler())


def post_json_strict(
    url: str,
    payload: dict[str, Any],
    *,
    deadline: float,
    bearer_token: str = "",
    max_bytes: int = MAX_HTTP_BYTES,
) -> tuple[int, dict[str, Any] | None, str]:
    """POST JSON with proxies & redirects disabled, strict wall-clock socket watchdog deadline, and defensive JSON parse."""
    remaining = deadline - time.monotonic()
    if remaining <= 0.02:
        return (0, None, "timeout")

    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    watchdog = _SocketWatchdog(deadline)
    http_h, https_h = _make_deadline_handlers(watchdog)
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _NoRedirectHandler(),
        http_h,
        https_h,
    )
    watchdog.start()
    try:
        with opener.open(req, timeout=max(0.005, remaining)) as resp:
            code = int(getattr(resp, "status", 200))
            read_fn = getattr(resp, "read1", None) or resp.read
            buf = bytearray()
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0.0 or watchdog.expired:
                    return (code, None, "timeout")
                _set_response_socket_timeout(resp, rem)
                chunk = read_fn(READ_CHUNK_BYTES)
                if not chunk:
                    break
                buf.extend(chunk)
                if len(buf) > max_bytes:
                    return (code, None, "response_too_large")

        if watchdog.expired or time.monotonic() > deadline:
            return (0, None, "timeout")
        parsed = safe_json_loads(buf.decode("utf-8"))
        if not isinstance(parsed, dict):
            return (code, None, "invalid_json_root")
        return (code, parsed, "")
    except urllib.error.HTTPError as exc:
        code = int(exc.code)
        if 300 <= code < 400:
            return (code, None, "redirect_blocked")
        return (code, None, f"http_{code}")
    except (TimeoutError, socket.timeout):
        return (0, None, "timeout")
    except (
        urllib.error.URLError,
        http.client.HTTPException,
        OSError,
        ValueError,
        TypeError,
        AttributeError,
        UnicodeDecodeError,
        RecursionError,
        OverflowError,
    ) as exc:
        reason = getattr(exc, "reason", None)
        if (
            watchdog.expired
            or time.monotonic() >= deadline
            or isinstance(exc, (TimeoutError, socket.timeout))
            or isinstance(reason, (TimeoutError, socket.timeout))
        ):
            return (0, None, "timeout")
        return (0, None, "transport_or_parse_error")
    finally:
        watchdog.cancel()


def safe_json_loads(text: str) -> Any | None:
    """Parse JSON defensively, returning None on malformed JSON, extreme nesting (RecursionError), or huge ints."""
    try:
        return json.loads(text)
    except (json.JSONDecodeError, RecursionError, OverflowError, ValueError, TypeError):
        return None
