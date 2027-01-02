"""v0.4.0 security & proxy-compatibility tests for natupy_comfy.perception.model_registry."""

from __future__ import annotations

import hashlib
import http.client
import io
import pathlib
import socket
import ssl
import urllib.error
import urllib.request
from typing import Any

import pytest

from natupy_comfy.perception import model_registry as reg


_PROXY_ENV_KEYS: tuple[str, ...] = (
    "HTTP_PROXY",
    "http_proxy",
    "HTTPS_PROXY",
    "https_proxy",
    "ALL_PROXY",
    "all_proxy",
    "NO_PROXY",
    "no_proxy",
    "NATUPY_ALLOW_PROXY_DNS",
    "NATUPY_OFFLINE",
)


@pytest.fixture(autouse=True)
def _clean_proxy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every test hermetic regardless of host/container proxy environment variables."""
    for key in _PROXY_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def _fake_addrinfo(ip: str, port: int = 443) -> list[tuple[Any, Any, Any, str, Any]]:
    af = socket.AF_INET6 if ":" in ip else socket.AF_INET
    sa: Any = (ip, port, 0, 0) if af == socket.AF_INET6 else (ip, port)
    return [(af, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", sa)]


class _FakeResponse:
    def __init__(self, payload: bytes, final_url: str) -> None:
        self._buf = io.BytesIO(payload)
        self._final_url = final_url

    def geturl(self) -> str:
        return self._final_url

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_exc: object) -> bool:
        return False


def _install_capturing_opener(
    monkeypatch: pytest.MonkeyPatch,
    *,
    payload: bytes = b"onnx-bytes",
    final_url: str | None = None,
) -> dict[str, Any]:
    """Intercept urllib.request.build_opener to inspect handlers & requests without live network I/O."""
    captured: dict[str, Any] = {}

    class _FakeOpener:
        def __init__(self, handlers: tuple[Any, ...]) -> None:
            self.handlers = handlers

        def open(self, req: urllib.request.Request, timeout: float = 0.0) -> _FakeResponse:
            captured["req"] = req
            captured["timeout"] = timeout
            return _FakeResponse(payload, final_url or req.full_url)

    def _fake_build_opener(*handlers: Any) -> _FakeOpener:
        captured["handlers"] = handlers
        return _FakeOpener(handlers)

    monkeypatch.setattr(urllib.request, "build_opener", _fake_build_opener)
    return captured


def _find_handler(handlers: tuple[Any, ...], cls: type) -> Any:
    matches = [h for h in handlers if isinstance(h, cls)]
    assert len(matches) == 1, f"Expected exactly 1 {cls.__name__} in {handlers!r}"
    return matches[0]


def test_is_proxy_dns_allowed_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    assert reg.is_proxy_dns_allowed() is False
    for val in ("", "0", "false", "False", "no", "off", "random"):
        monkeypatch.setenv("NATUPY_ALLOW_PROXY_DNS", val)
        assert reg.is_proxy_dns_allowed() is False
    for val in ("1", "true", "TRUE", "yes", " Yes ", " 1 "):
        monkeypatch.setenv("NATUPY_ALLOW_PROXY_DNS", val)
        assert reg.is_proxy_dns_allowed() is True


def test_resolve_https_proxy_detection_priority_and_bypass(monkeypatch: pytest.MonkeyPatch) -> None:
    url = "https://huggingface.co/Tau-J/RTMPose/resolve/main/model.onnx"

    # No proxy configured -> None
    assert reg._resolve_https_proxy(url) is None

    # HTTP_PROXY alone must NEVER be used for HTTPS requests
    monkeypatch.setenv("HTTP_PROXY", "http://http-only.proxy:8080")
    assert reg._resolve_https_proxy(url) is None

    # ALL_PROXY fallback when HTTPS_PROXY is absent
    monkeypatch.setenv("ALL_PROXY", "http://all.proxy:8080")
    assert reg._resolve_https_proxy(url) == "http://all.proxy:8080"

    # HTTPS_PROXY takes priority over ALL_PROXY
    monkeypatch.setenv("HTTPS_PROXY", "http://https.proxy:3128")
    assert reg._resolve_https_proxy(url) == "http://https.proxy:3128"

    # NO_PROXY bypasses by hostname, suffix, host:port, and wildcard
    for no_proxy_val in ("huggingface.co", ".huggingface.co", "huggingface.co:443", "*"):
        monkeypatch.setenv("NO_PROXY", no_proxy_val)
        assert reg._resolve_https_proxy(url) is None

    # Non-matching NO_PROXY keeps proxy active
    monkeypatch.setenv("NO_PROXY", "download.openmmlab.com")
    assert reg._resolve_https_proxy(url) == "http://https.proxy:3128"
    monkeypatch.delenv("NO_PROXY")

    # Case-insensitive keys and whitespace trimming via getproxies()
    monkeypatch.setattr(urllib.request, "getproxies", lambda: {"HTTPS": "  http://upper.proxy:8080  "})
    assert reg._resolve_https_proxy(url) == "http://upper.proxy:8080"

    monkeypatch.setattr(urllib.request, "getproxies", lambda: {"https": "   ", "ALL": "http://all-upper.proxy:9090"})
    assert reg._resolve_https_proxy(url) == "http://all-upper.proxy:9090"

    monkeypatch.setattr(urllib.request, "getproxies", lambda: {"http": "http://plain.proxy:8080"})
    assert reg._resolve_https_proxy(url) is None

    # Malformed proxy URL with CRLF control chars rejected
    monkeypatch.setattr(urllib.request, "getproxies", lambda: {"https": "http://proxy:8080\r\nEvil: 1"})
    with pytest.raises(reg.ModelUnavailableError, match="control characters"):
        reg._resolve_https_proxy(url)

    # Syntactically forbidden URLs still raise ModelUnavailableError even when HTTPS_PROXY is configured
    monkeypatch.setattr(urllib.request, "getproxies", lambda: {"https": "http://https.proxy:3128"})
    for bad_url in (
        "http://huggingface.co/model.onnx",
        "https://localhost/model.onnx",
        "https://svc.local/model.onnx",
        "https://meta.internal/model.onnx",
        "https://127.0.0.1/model.onnx",
        "https://169.254.169.254/latest/meta-data",
        "https://10.0.0.1/model.onnx",
        "https://198.18.0.1/model.onnx",
        "https://user:pass@huggingface.co/model.onnx",
    ):
        with pytest.raises(reg.ModelUnavailableError):
            reg._resolve_https_proxy(bad_url)


def test_direct_mode_preserves_strict_ssrf_and_actionable_error_message(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dst = tmp_path / "model.onnx"

    # 1. Forbidden URLs & non-global IP literals (including Fake-IP 198.18.0.1) fail closed
    for bad_url in (
        "http://huggingface.co/model.onnx",
        "https://localhost/model.onnx",
        "https://sub.localhost/model.onnx",
        "https://printer.local/model.onnx",
        "https://metadata.internal/model.onnx",
        "https://127.0.0.1/model.onnx",
        "https://169.254.169.254/latest/meta-data",
        "https://10.0.0.1/model.onnx",
        "https://198.18.0.1/model.onnx",
        "https://[::1]/model.onnx",
        "https://[::ffff:198.18.0.1]/model.onnx",
        "https://user:pass@huggingface.co/model.onnx",
    ):
        with pytest.raises(reg.ModelUnavailableError):
            reg._download_https_to_path(bad_url, dst)

    # 2. DNS resolving to Fake-IP / loopback / private / link-local IP fails closed with actionable hint
    for bad_ip in ("198.18.0.1", "127.0.0.1", "169.254.169.254", "10.0.0.1", "::1"):
        monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, _ip=bad_ip, **_k: _fake_addrinfo(_ip))
        with pytest.raises(reg.ModelUnavailableError) as exc_info:
            reg._download_https_to_path("https://huggingface.co/model.onnx", dst)
        msg = str(exc_info.value)
        assert "Refusing non-global destination IP" in msg
        assert "HTTPS_PROXY" in msg
        assert "NATUPY_ALLOW_PROXY_DNS=1" in msg

    # 3. Direct-mode redirect handler still blocks HTTP downgrade and private-DNS redirects
    req0 = urllib.request.Request("https://huggingface.co/model.onnx")
    redir = reg._SafeHttpsRedirectHandler(reg.MAX_REDIRECTS, resolve_dns=True)
    with pytest.raises(reg.ModelUnavailableError, match="non-HTTPS"):
        redir.redirect_request(req0, None, 302, "Found", {}, "http://huggingface.co/downgrade.onnx")

    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_k: _fake_addrinfo("198.18.0.1"))
    with pytest.raises(reg.ModelUnavailableError, match="Refusing non-global destination IP"):
        redir.redirect_request(req0, None, 302, "Found", {}, "https://cdn-lfs.hf.co/blob.onnx")

    # 4. Valid public DNS uses strict direct handlers & updated v0.4.3 User-Agent
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_k: _fake_addrinfo("93.184.216.34"))
    captured = _install_capturing_opener(monkeypatch, payload=b"direct-ok")
    reg._download_https_to_path("https://huggingface.co/model.onnx", dst)
    assert dst.read_bytes() == b"direct-ok"

    handlers = captured["handlers"]
    proxy_h = _find_handler(handlers, urllib.request.ProxyHandler)
    assert proxy_h.proxies == {}
    _find_handler(handlers, reg._BlockHttpHandler)
    https_h = _find_handler(handlers, reg._PinnedPublicHTTPSHandler)
    assert https_h._context.verify_mode == ssl.CERT_REQUIRED
    assert https_h._context.check_hostname is True
    redir_h = _find_handler(handlers, reg._SafeHttpsRedirectHandler)
    assert redir_h._resolve_dns is True
    assert captured["req"].get_header("User-agent") == "ComfyUI-NatuPy/0.4.3"


def test_https_proxy_mode_routes_via_proxy_with_tls_and_skips_local_dns(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proxy_url = "http://127.0.0.1:7890"
    monkeypatch.setenv("HTTPS_PROXY", proxy_url)

    # Local DNS is broken / returns Fake-IP; proxy mode MUST NOT invoke getaddrinfo or _ensure_public_ip
    def _forbid_dns(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("socket.getaddrinfo must not be called in explicit HTTPS_PROXY mode")

    def _forbid_ip_check(*_a: Any, **_k: Any) -> None:
        raise AssertionError("_ensure_public_ip must not be called for hostname in explicit HTTPS_PROXY mode")

    monkeypatch.setattr(socket, "getaddrinfo", _forbid_dns)
    monkeypatch.setattr(reg, "_ensure_public_ip", _forbid_ip_check)

    dst = tmp_path / "proxied.onnx"
    captured = _install_capturing_opener(monkeypatch, payload=b"proxied-payload")
    reg._download_https_to_path("https://huggingface.co/model.onnx", dst)
    assert dst.read_bytes() == b"proxied-payload"

    handlers = captured["handlers"]
    proxy_h = _find_handler(handlers, urllib.request.ProxyHandler)
    # ONLY "https" proxy key may be configured (never "http")
    assert proxy_h.proxies == {"https": proxy_url}
    assert "http" not in proxy_h.proxies

    block_http = _find_handler(handlers, reg._BlockHttpHandler)
    with pytest.raises(reg.ModelUnavailableError, match="non-HTTPS"):
        block_http.http_open(urllib.request.Request("http://huggingface.co/model.onnx"))

    https_h = _find_handler(handlers, urllib.request.HTTPSHandler)
    assert not isinstance(https_h, reg._PinnedPublicHTTPSHandler)
    assert https_h._context.verify_mode == ssl.CERT_REQUIRED
    assert https_h._context.check_hostname is True

    redir_h = _find_handler(handlers, reg._SafeHttpsRedirectHandler)
    assert redir_h._resolve_dns is False
    assert captured["req"].get_header("User-agent") == "ComfyUI-NatuPy/0.4.3"


def test_https_proxy_mode_connect_tunnel_and_caps(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise real ProxyHandler + _ProxyAwareHTTPSHandler CONNECT tunneling & download caps."""
    monkeypatch.setattr(urllib.request, "getproxies", lambda: {"https": "http://proxy.corp:8080"})
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("local DNS must not be called")),
    )

    conn_events: dict[str, Any] = {}

    class _FakeHTTPSResponse:
        status = 200
        code = 200
        reason = "OK"

        def __init__(self, body: bytes) -> None:
            self._buf = io.BytesIO(body)
            self.headers = http.client.HTTPMessage()
            self.msg = self.headers
            self.url = ""

        def info(self) -> http.client.HTTPMessage:
            return self.headers

        def geturl(self) -> str:
            return self.url

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

        def close(self) -> None:
            return None

        def __enter__(self) -> _FakeHTTPSResponse:
            return self

        def __exit__(self, *_exc: object) -> bool:
            self.close()
            return False

    class _FakeHTTPSConnection:
        debuglevel = 0

        def __init__(self, host: str, timeout: float = 0.0, *, context: ssl.SSLContext | None = None) -> None:
            conn_events["host"] = host
            conn_events["timeout"] = timeout
            conn_events["context"] = context
            self.sock = None

        def set_debuglevel(self, _lvl: int) -> None:
            return None

        def set_tunnel(self, host: str, port: int | None = None, headers: dict[str, str] | None = None) -> None:
            conn_events["tunnel_host"] = host
            conn_events["tunnel_port"] = port
            conn_events["tunnel_headers"] = dict(headers or {})

        def request(self, method: str, selector: str, body: Any, headers: dict[str, str], **_k: Any) -> None:
            conn_events["method"] = method
            conn_events["selector"] = selector
            conn_events["headers"] = dict(headers)

        def getresponse(self) -> _FakeHTTPSResponse:
            return _FakeHTTPSResponse(conn_events["body"])

        def close(self) -> None:
            return None

    with monkeypatch.context() as mp:
        mp.setattr(http.client, "HTTPSConnection", _FakeHTTPSConnection)

        conn_events["body"] = b"verified-tunnel-bytes"
        dst = tmp_path / "tunneled.onnx"
        reg._download_https_to_path("https://huggingface.co/Tau-J/RTMPose/resolve/main/m.onnx", dst)
        assert dst.read_bytes() == b"verified-tunnel-bytes"
        assert conn_events["host"] == "proxy.corp:8080"
        assert conn_events["tunnel_host"] == "huggingface.co"
        assert isinstance(conn_events["context"], ssl.SSLContext)
        assert conn_events["context"].verify_mode == ssl.CERT_REQUIRED
        assert conn_events["context"].check_hostname is True
        assert conn_events["headers"]["User-Agent"] == "ComfyUI-NatuPy/0.4.3"

        # Authenticated HTTPS_PROXY sends Proxy-Authorization ONLY on CONNECT tunnel, never to origin
        mp.setattr(urllib.request, "getproxies", lambda: {"https": "http://alice:s3cr3t@proxy.corp:8080"})
        conn_events.clear()
        conn_events["body"] = b"auth-tunnel-bytes"
        dst_auth = tmp_path / "auth_tunneled.onnx"
        reg._download_https_to_path("https://huggingface.co/Tau-J/RTMPose/resolve/main/m.onnx", dst_auth)
        assert dst_auth.read_bytes() == b"auth-tunnel-bytes"
        assert conn_events["tunnel_host"] == "huggingface.co"
        assert "Proxy-Authorization" in conn_events["tunnel_headers"]
        assert "Proxy-Authorization" not in conn_events["headers"]

        # MAX_DOWNLOAD_BYTES cap still enforced in proxy mode
        mp.setattr(urllib.request, "getproxies", lambda: {"https": "http://proxy.corp:8080"})
        mp.setattr(reg, "MAX_DOWNLOAD_BYTES", 16)
        conn_events["body"] = b"x" * 32
        with pytest.raises(reg.ModelUnavailableError, match="safety cap"):
            reg._download_https_to_path("https://huggingface.co/too-big.onnx", tmp_path / "big.onnx")

    # _ProxyAwareHTTPSHandler falls back to _PinnedPublicHTTPSConnection if _tunnel_host is absent
    handler_strict = reg._ProxyAwareHTTPSHandler(context=ssl.create_default_context(), allow_direct_private_dns=False)
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_k: _fake_addrinfo("10.0.0.7"))
    direct_req = urllib.request.Request("https://bypassed.example.com/file.onnx")
    direct_req.timeout = 5.0
    with pytest.raises(reg.ModelUnavailableError, match="Refusing non-global destination IP"):
        handler_strict.https_open(direct_req)

    # Final URL re-validation catches downgraded final response URL
    _install_capturing_opener(monkeypatch, payload=b"ok", final_url="http://huggingface.co/downgraded")
    with pytest.raises(reg.ModelUnavailableError, match="non-HTTPS"):
        reg._download_https_to_path("https://huggingface.co/model.onnx", tmp_path / "bad_final.onnx")


def test_https_proxy_mode_still_blocks_ssrf_urls_and_redirects(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.corp:8080")
    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("build_opener must not run on blocked URL")),
    )

    dst = tmp_path / "blocked.onnx"
    for bad_url in (
        "http://huggingface.co/model.onnx",
        "https://localhost/model.onnx",
        "https://169.254.169.254/latest/meta-data",
        "https://127.0.0.1/model.onnx",
        "https://10.0.0.1/model.onnx",
        "https://198.18.0.1/model.onnx",
        "https://user:pass@huggingface.co/model.onnx",
        "https://box.local/model.onnx",
        "https://meta.internal/model.onnx",
    ):
        with pytest.raises(reg.ModelUnavailableError):
            reg._download_https_to_path(bad_url, dst)

    # Redirects in proxy mode still block HTTP downgrades, localhost, private/metadata/Fake-IP literals, and userinfo
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("local DNS must not run for proxied redirect")),
    )
    req0 = urllib.request.Request(
        "https://huggingface.co/model.onnx",
        headers={"User-Agent": "ComfyUI-NatuPy/0.4.3", "Proxy-Authorization": "Basic dXNlcjpwYXNz"},
    )
    for bad_target in (
        "http://huggingface.co/downgrade.onnx",
        "https://169.254.169.254/latest/meta-data",
        "https://localhost/secret.onnx",
        "https://127.0.0.1/secret.onnx",
        "https://10.0.0.1/secret.onnx",
        "https://198.18.0.1/secret.onnx",
        "https://user:pass@cdn-lfs.hf.co/blob.onnx",
        "https://host.local/secret.onnx",
        "https://host.internal/secret.onnx",
        "//169.254.169.254/latest/meta-data",
    ):
        redir = reg._SafeHttpsRedirectHandler(reg.MAX_REDIRECTS, resolve_dns=False, enforce_proxy_bypass_dns=True)
        with pytest.raises(reg.ModelUnavailableError):
            redir.redirect_request(req0, None, 302, "Found", {}, bad_target)

    # Valid HTTPS redirect succeeds without local DNS and strips Proxy-Authorization
    redir_ok = reg._SafeHttpsRedirectHandler(reg.MAX_REDIRECTS, resolve_dns=False, enforce_proxy_bypass_dns=True)
    nxt = redir_ok.redirect_request(req0, None, 302, "Found", {}, "https://cdn-lfs.hf.co/blob.onnx")
    assert nxt is not None and nxt.full_url == "https://cdn-lfs.hf.co/blob.onnx"
    assert all(k.lower() != "proxy-authorization" for k in nxt.headers)
    assert all(k.lower() != "proxy-authorization" for k in nxt.unredirected_hdrs)

    # Redirect cap (MAX_REDIRECTS) still enforced
    redir_cap = reg._SafeHttpsRedirectHandler(max_redirects=1, resolve_dns=False, enforce_proxy_bypass_dns=True)
    assert redir_cap.redirect_request(req0, None, 302, "Found", {}, "https://cdn-lfs.hf.co/hop1.onnx") is not None
    with pytest.raises(urllib.error.HTTPError, match="Too many redirects"):
        redir_cap.redirect_request(req0, None, 302, "Found", {}, "https://cdn-lfs.hf.co/hop2.onnx")

    # Cross-boundary redirect from proxied host into NO_PROXY host enforces direct DNS pinning!
    monkeypatch.setenv("NO_PROXY", "corp-bypass.example.com")
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_k: _fake_addrinfo("10.0.0.5"))
    redir_bypass = reg._SafeHttpsRedirectHandler(reg.MAX_REDIRECTS, resolve_dns=False, enforce_proxy_bypass_dns=True)
    with pytest.raises(reg.ModelUnavailableError, match="Refusing non-global destination IP"):
        redir_bypass.redirect_request(req0, None, 302, "Found", {}, "https://corp-bypass.example.com/secret")


def test_no_proxy_bypass_falls_back_to_direct_mode(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.corp:8080")
    monkeypatch.setenv("NO_PROXY", "huggingface.co")
    dst = tmp_path / "direct_bypass.onnx"

    # Bypassed host enters strict direct mode -> Fake-IP DNS 198.18.0.1 is rejected!
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_k: _fake_addrinfo("198.18.0.1"))
    with pytest.raises(reg.ModelUnavailableError, match="Refusing non-global destination IP"):
        reg._download_https_to_path("https://huggingface.co/model.onnx", dst)

    # With public DNS, bypassed host installs per-hop dynamic proxy handlers while hop 1 still executes direct pinned HTTPS
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_k: _fake_addrinfo("93.184.216.34"))
    with monkeypatch.context() as mp_cap:
        captured = _install_capturing_opener(mp_cap, payload=b"bypass-direct-ok")
        reg._download_https_to_path("https://huggingface.co/model.onnx", dst)
        assert dst.read_bytes() == b"bypass-direct-ok"
        dyn_proxy_h = _find_handler(captured["handlers"], reg._DynamicHttpsProxyHandler)
        assert dyn_proxy_h.proxies == {"https": "http://proxy.corp:8080"}
        proxy_https_h = _find_handler(captured["handlers"], reg._ProxyAwareHTTPSHandler)
        assert proxy_https_h._allow_direct_private_dns is False
        redir_h = _find_handler(captured["handlers"], reg._SafeHttpsRedirectHandler)
        assert redir_h._resolve_dns is False
        assert redir_h._enforce_proxy_bypass_dns is True

    # Behavioral check: real opener executes hop 1 via _PinnedPublicHTTPSConnection (no proxy, no CONNECT tunnel)
    hop1_events: list[dict[str, Any]] = []

    class _DirectResp:
        status = 200
        code = 200
        reason = "OK"

        def __init__(self, body: bytes) -> None:
            self._buf = io.BytesIO(body)
            self.headers = http.client.HTTPMessage()
            self.msg = self.headers
            self.url = ""

        def info(self) -> http.client.HTTPMessage:
            return self.headers

        def geturl(self) -> str:
            return self.url

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

        def close(self) -> None:
            return None

        def __enter__(self) -> _DirectResp:
            return self

        def __exit__(self, *_exc: object) -> bool:
            self.close()
            return False

    class _SpyPinnedConn:
        debuglevel = 0

        def __init__(self, host: str, timeout: float = 0.0, *, context: ssl.SSLContext | None = None) -> None:
            self._rec: dict[str, Any] = {"host": host, "tunnel_host": None}
            self.sock = None

        def set_debuglevel(self, _lvl: int) -> None:
            return None

        def set_tunnel(self, host: str, port: int | None = None, headers: dict[str, str] | None = None) -> None:
            self._rec["tunnel_host"] = host

        def request(self, method: str, selector: str, body: Any, headers: dict[str, str], **_k: Any) -> None:
            hop1_events.append(self._rec)

        def getresponse(self) -> _DirectResp:
            return _DirectResp(b"pinned-hop1-ok")

        def close(self) -> None:
            return None

    class _ForbidProxyHTTPSConn:
        debuglevel = 0

        def __init__(self, *_a: Any, **_k: Any) -> None:
            raise AssertionError("NO_PROXY hop 1 must not use proxy HTTPSConnection")

    with monkeypatch.context() as mp_run:
        mp_run.setattr(http.client, "HTTPSConnection", _ForbidProxyHTTPSConn)
        mp_run.setattr(reg, "_PinnedPublicHTTPSConnection", _SpyPinnedConn)
        dst_hop1 = tmp_path / "direct_bypass_hop1.onnx"
        reg._download_https_to_path("https://huggingface.co/model.onnx", dst_hop1)
        assert dst_hop1.read_bytes() == b"pinned-hop1-ok"
    assert hop1_events == [{"host": "huggingface.co", "tunnel_host": None}]

    # Port-specific NO_PROXY=huggingface.co:443 also bypasses to direct mode
    monkeypatch.setenv("NO_PROXY", "huggingface.co:443")
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_k: _fake_addrinfo("10.0.0.9"))
    with pytest.raises(reg.ModelUnavailableError, match="Refusing non-global destination IP"):
        reg._download_https_to_path("https://huggingface.co/model.onnx", dst)


def test_allow_proxy_dns_escape_hatch_behavior_and_guards(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NATUPY_ALLOW_PROXY_DNS", "1")
    # Transparent TUN / Fake-IP DNS returns 198.18.0.1 for valid public hostnames
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_k: _fake_addrinfo("198.18.0.1"))

    dst = tmp_path / "fakeip_ok.onnx"
    captured = _install_capturing_opener(monkeypatch, payload=b"fakeip-tun-payload")
    reg._download_https_to_path("https://huggingface.co/model.onnx", dst)
    assert dst.read_bytes() == b"fakeip-tun-payload"

    handlers = captured["handlers"]
    assert _find_handler(handlers, urllib.request.ProxyHandler).proxies == {}
    _find_handler(handlers, reg._BlockHttpHandler)
    https_h = _find_handler(handlers, urllib.request.HTTPSHandler)
    assert not isinstance(https_h, reg._PinnedPublicHTTPSHandler)
    assert https_h._context.verify_mode == ssl.CERT_REQUIRED
    assert https_h._context.check_hostname is True
    redir_h = _find_handler(handlers, reg._SafeHttpsRedirectHandler)
    assert redir_h._resolve_dns is False
    assert captured["req"].get_header("User-agent") == "ComfyUI-NatuPy/0.4.3"

    # Redirect to valid public HTTPS host allowed under Fake-IP DNS
    req0 = urllib.request.Request("https://huggingface.co/model.onnx")
    nxt = redir_h.redirect_request(req0, None, 302, "Found", {}, "https://cdn-lfs.hf.co/blob.onnx")
    assert nxt is not None and nxt.full_url == "https://cdn-lfs.hf.co/blob.onnx"

    # STILL blocks http://, localhost, .local, .internal, userinfo, and ALL non-global IP literals (incl. 198.18.0.1)
    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("build_opener must not run on blocked URL")),
    )
    for bad_url in (
        "http://huggingface.co/model.onnx",
        "https://localhost/model.onnx",
        "https://foo.localhost/model.onnx",
        "https://svc.local/model.onnx",
        "https://metadata.internal/model.onnx",
        "https://198.18.0.1/model.onnx",
        "https://127.0.0.1/model.onnx",
        "https://169.254.169.254/latest/meta-data",
        "https://10.0.0.1/model.onnx",
        "https://[::1]/model.onnx",
        "https://user:pass@huggingface.co/model.onnx",
    ):
        with pytest.raises(reg.ModelUnavailableError):
            reg._download_https_to_path(bad_url, dst)

    # STILL blocks http:// downgrade & non-global IP literal / local host redirects
    for bad_redir in (
        "http://huggingface.co/downgrade.onnx",
        "https://localhost/evil.onnx",
        "https://svc.local/evil.onnx",
        "https://meta.internal/evil.onnx",
        "https://198.18.0.1/evil.onnx",
        "https://127.0.0.1/evil.onnx",
        "https://169.254.169.254/latest/meta-data",
    ):
        r = reg._SafeHttpsRedirectHandler(reg.MAX_REDIRECTS, resolve_dns=False)
        with pytest.raises(reg.ModelUnavailableError):
            r.redirect_request(req0, None, 302, "Found", {}, bad_redir)


def test_ensure_model_end_to_end_proxy_sha256_verification(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:7890")
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("local DNS must not be called in proxy mode")),
    )

    payload = b"dummy-verified-onnx-model-v040"
    sha = hashlib.sha256(payload).hexdigest()
    spec = reg.ModelSpec(
        key="proxy_test_model",
        filename="proxy_test_model.onnx",
        sha256=sha,
        expected_bytes=len(payload),
        license_id="Apache-2.0",
        urls=("https://huggingface.co/example/proxy_test_model.onnx",),
        archive_type="raw",
    )
    monkeypatch.setitem(reg.MODEL_MANIFEST, spec.key, spec)

    # 1. Tampered payload via proxy MUST still fail closed on SHA-256 verification and clean up temp files
    cache_bad = tmp_path / "cache_bad"
    _install_capturing_opener(monkeypatch, payload=b"X" * len(payload))
    with pytest.raises(reg.ModelUnavailableError, match="SHA-256 mismatch"):
        reg.ensure_model(spec.key, model_dir=cache_bad, offline=False)
    assert not (cache_bad / spec.filename).exists()
    assert list(cache_bad.glob(".natupy_dl_*")) == []

    # 2. Valid payload via proxy succeeds, passes verify_model_file, and caches atomically
    cache_ok = tmp_path / "cache_ok"
    _install_capturing_opener(monkeypatch, payload=payload)
    model_path = reg.ensure_model(spec.key, model_dir=cache_ok, offline=False)
    assert model_path == (cache_ok / spec.filename).resolve()
    assert model_path.read_bytes() == payload
    ok, reason = reg.verify_model_file(model_path, spec)
    assert ok is True and reason == "ok"


def test_resolve_https_proxy_rejects_https_and_socks_schemes_accepts_http_and_bare(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opus P3: _resolve_https_proxy rejects https:// & socks5:// proxy schemes; accepts http:// and bare host:port."""
    url = "https://huggingface.co/Tau-J/RTMPose/resolve/main/model.onnx"

    for bad_proxy in (
        "https://proxy.corp:8443",
        "HTTPS://proxy.corp:8443",
        "socks5://proxy.corp:1080",
        "socks5h://proxy.corp:1080",
        "ftp://proxy.corp:21",
        "http:///missing-host",
    ):
        monkeypatch.setattr(urllib.request, "getproxies", lambda _p=bad_proxy: {"https": _p})
        with pytest.raises(reg.ModelUnavailableError):
            reg._resolve_https_proxy(url)

    for good_proxy in (
        "http://proxy.corp:8080",
        "http://alice:s3cr3t@proxy.corp:3128",
        "proxy.corp:8080",
    ):
        monkeypatch.setattr(urllib.request, "getproxies", lambda _p=good_proxy: {"https": _p})
        assert reg._resolve_https_proxy(url) == good_proxy


def test_validate_https_url_rejects_non_canonical_ipv4_literals_all_modes(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Astra P2: Reject decimal/hex/octal/shorthand IPv4 literals in direct, HTTPS_PROXY, ALLOW_PROXY_DNS, and redirect modes."""
    non_canonical_urls = (
        "https://2130706433/m.onnx",   # decimal 127.0.0.1
        "https://0x7f000001/m.onnx",   # hex 127.0.0.1
        "https://0177.0.0.1/m.onnx",   # octal 127.0.0.1
        "https://127.1/m.onnx",        # shorthand 127.0.0.1
        "https://2852039166/m.onnx",   # decimal 169.254.169.254
    )
    dst = tmp_path / "blocked_ipv4.onnx"

    # Canonical public IPv4 remains accepted syntactically
    assert reg._validate_https_url("https://93.184.216.34/m.onnx") == ("93.184.216.34", 443)

    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("build_opener must not run on non-canonical IPv4")),
    )

    # 1) Direct mode
    for bad_u in non_canonical_urls:
        with pytest.raises(reg.ModelUnavailableError):
            reg._validate_https_url(bad_u)
        with pytest.raises(reg.ModelUnavailableError):
            reg._download_https_to_path(bad_u, dst)

    # 2) Explicit HTTPS_PROXY mode
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.corp:8080")
    for bad_u in non_canonical_urls:
        with pytest.raises(reg.ModelUnavailableError):
            reg._resolve_https_proxy(bad_u)
        with pytest.raises(reg.ModelUnavailableError):
            reg._download_https_to_path(bad_u, dst)
    monkeypatch.delenv("HTTPS_PROXY")

    # 3) NATUPY_ALLOW_PROXY_DNS=1 mode
    monkeypatch.setenv("NATUPY_ALLOW_PROXY_DNS", "1")
    for bad_u in non_canonical_urls:
        with pytest.raises(reg.ModelUnavailableError):
            reg._download_https_to_path(bad_u, dst)
    monkeypatch.delenv("NATUPY_ALLOW_PROXY_DNS")

    # 4) Redirect modes (direct and proxy-routed)
    req0 = urllib.request.Request("https://huggingface.co/model.onnx")
    for resolve_dns, enforce_bypass in ((True, False), (False, False), (False, True)):
        for bad_u in non_canonical_urls:
            redir = reg._SafeHttpsRedirectHandler(
                reg.MAX_REDIRECTS,
                resolve_dns=resolve_dns,
                enforce_proxy_bypass_dns=enforce_bypass,
            )
            with pytest.raises(reg.ModelUnavailableError):
                redir.redirect_request(req0, None, 302, "Found", {}, bad_u)


def test_no_proxy_port_specific_implicit_443_redirect_hop_bypasses_proxy(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Astra P2: NO_PROXY=cdn.example:443 bypasses proxy on implicit-port https://cdn.example/model.onnx redirect hop,
    enforcing _ensure_public_ip when not allow_proxy_dns and connecting directly without tunnel or Proxy-Authorization."""
    monkeypatch.setenv("HTTPS_PROXY", "http://alice:s3cr3t@proxy.corp:8080")
    monkeypatch.setenv("NO_PROXY", "cdn.example:443")

    # 1) Redirect validation enforces _ensure_public_ip when not allow_proxy_dns
    req0 = urllib.request.Request("https://huggingface.co/model.onnx")
    for private_ip in ("10.0.0.5", "198.18.0.1"):
        monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, _ip=private_ip, **_k: _fake_addrinfo(_ip))
        redir = reg._SafeHttpsRedirectHandler(reg.MAX_REDIRECTS, resolve_dns=False, enforce_proxy_bypass_dns=True)
        with pytest.raises(reg.ModelUnavailableError, match="Refusing non-global destination IP"):
            redir.redirect_request(req0, None, 302, "Found", {}, "https://cdn.example/model.onnx")

    # 2) Full opener execution across 302 redirect: hop 1 tunnels via proxy; hop 2 connects directly via pinned handler
    events: list[dict[str, Any]] = []

    class _FakeResp:
        def __init__(self, status: int, body: bytes, location: str | None = None) -> None:
            self.status = status
            self.code = status
            self.reason = "Found" if status == 302 else "OK"
            self._buf = io.BytesIO(body)
            self.headers = http.client.HTTPMessage()
            if location is not None:
                self.headers["Location"] = location
            self.msg = self.headers
            self.url = ""

        def info(self) -> http.client.HTTPMessage:
            return self.headers

        def geturl(self) -> str:
            return self.url

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

        def close(self) -> None:
            return None

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_exc: object) -> bool:
            self.close()
            return False

    def _make_conn_cls(kind: str):
        class _Conn:
            debuglevel = 0

            def __init__(self, host: str, timeout: float = 0.0, *, context: ssl.SSLContext | None = None) -> None:
                self._rec: dict[str, Any] = {
                    "kind": kind,
                    "host": host,
                    "tunnel_host": None,
                    "tunnel_port": None,
                    "tunnel_headers": {},
                    "headers": {},
                    "selector": "",
                }
                self.sock = None

            def set_debuglevel(self, _lvl: int) -> None:
                return None

            def set_tunnel(self, host: str, port: int | None = None, headers: dict[str, str] | None = None) -> None:
                self._rec["tunnel_host"] = host
                self._rec["tunnel_port"] = port
                self._rec["tunnel_headers"] = dict(headers or {})

            def request(self, method: str, selector: str, body: Any, headers: dict[str, str], **_k: Any) -> None:
                self._rec["method"] = method
                self._rec["selector"] = selector
                self._rec["headers"] = dict(headers)
                events.append(self._rec)

            def getresponse(self) -> _FakeResp:
                if self._rec["tunnel_host"] == "huggingface.co":
                    return _FakeResp(302, b"", location="https://cdn.example/model.onnx")
                return _FakeResp(200, b"direct-cdn-payload")

            def close(self) -> None:
                return None

        return _Conn

    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_k: _fake_addrinfo("93.184.216.34"))
    with monkeypatch.context() as mp:
        mp.setattr(http.client, "HTTPSConnection", _make_conn_cls("proxy_https"))
        mp.setattr(reg, "_PinnedPublicHTTPSConnection", _make_conn_cls("pinned_direct"))
        dst = tmp_path / "redirect_bypass_strict.onnx"
        reg._download_https_to_path("https://huggingface.co/model.onnx", dst)
        assert dst.read_bytes() == b"direct-cdn-payload"

    assert len(events) == 2, f"Expected 2 HTTP hops, got {events!r}"
    hop1, hop2 = events
    assert hop1["kind"] == "proxy_https"
    assert hop1["host"] == "proxy.corp:8080"
    assert hop1["tunnel_host"] == "huggingface.co"
    assert "Proxy-Authorization" in hop1["tunnel_headers"]
    assert all(k.lower() != "proxy-authorization" for k in hop1["headers"])

    assert hop2["kind"] == "pinned_direct"
    assert hop2["host"] == "cdn.example"
    assert hop2["tunnel_host"] is None
    assert hop2["tunnel_headers"] == {}
    assert all(k.lower() != "proxy-authorization" for k in hop2["headers"])

    # 3) With NATUPY_ALLOW_PROXY_DNS=1, hop 2 STILL bypasses proxy (no tunnel, no Proxy-Authorization)
    events.clear()
    monkeypatch.setenv("NATUPY_ALLOW_PROXY_DNS", "1")
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_k: _fake_addrinfo("198.18.0.1"))
    with monkeypatch.context() as mp:
        mp.setattr(http.client, "HTTPSConnection", _make_conn_cls("https_direct_or_proxy"))
        dst_allow = tmp_path / "redirect_bypass_allow_dns.onnx"
        reg._download_https_to_path("https://huggingface.co/model.onnx", dst_allow)
        assert dst_allow.read_bytes() == b"direct-cdn-payload"

    assert len(events) == 2
    assert events[0]["host"] == "proxy.corp:8080" and events[0]["tunnel_host"] == "huggingface.co"
    assert events[1]["host"] == "cdn.example"
    assert events[1]["tunnel_host"] is None
    assert events[1]["tunnel_headers"] == {}
    assert all(k.lower() != "proxy-authorization" for k in events[1]["headers"])


def test_cli_warp_mode_help_describes_zero_ml_passthrough() -> None:
    """Astra P3: CLI --warp-mode help accurately states 0 mL is a passthrough (no '0 mL dampens')."""
    from natupy_comfy.cli import build_arg_parser

    parser = build_arg_parser()
    full_help = parser.format_help()
    assert "0 mL dampens" not in full_help
    assert "0 ml dampens" not in full_help.lower()

    warp_mode_actions = [a for a in parser._actions if "--warp-mode" in a.option_strings]
    assert len(warp_mode_actions) == 1
    wm_help = warp_mode_actions[0].help or ""
    assert "0 mL dampens" not in wm_help
    assert "0 mL" in wm_help and "passthrough" in wm_help.lower()


def test_reverse_no_proxy_redirect_bypassed_to_proxied(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Astra P2-2: NO_PROXY-bypassed hop 1 redirects 302 to a proxied Fake-IP host via HTTPS CONNECT."""
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:8080")
    monkeypatch.setenv("NO_PROXY", "cdn.example:443")

    # Local DNS returns public IP for cdn.example (bypassed) and Fake-IP 198.18.0.1 for models.example (proxied!)
    def _split_dns(host: str, port: Any = 443, *_a: Any, **_k: Any) -> list[tuple[Any, Any, Any, str, Any]]:
        if host == "cdn.example":
            return _fake_addrinfo("93.184.216.34", int(port or 443))
        if host == "models.example":
            return _fake_addrinfo("198.18.0.1", int(port or 443))
        raise AssertionError(f"Unexpected DNS lookup for {host!r}")

    monkeypatch.setattr(socket, "getaddrinfo", _split_dns)

    events: list[dict[str, Any]] = []

    class _FakeResp:
        def __init__(self, status: int, body: bytes, location: str | None = None) -> None:
            self.status = status
            self.code = status
            self.reason = "Found" if status == 302 else "OK"
            self._buf = io.BytesIO(body)
            self.headers = http.client.HTTPMessage()
            if location is not None:
                self.headers["Location"] = location
            self.msg = self.headers
            self.url = ""

        def info(self) -> http.client.HTTPMessage:
            return self.headers

        def geturl(self) -> str:
            return self.url

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

        def close(self) -> None:
            return None

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_exc: object) -> bool:
            self.close()
            return False

    def _make_conn_cls(kind: str):
        class _Conn:
            debuglevel = 0

            def __init__(self, host: str, timeout: float = 0.0, *, context: ssl.SSLContext | None = None) -> None:
                self._rec: dict[str, Any] = {
                    "kind": kind,
                    "host": host,
                    "tunnel_host": None,
                    "tunnel_port": None,
                    "tunnel_headers": {},
                    "headers": {},
                    "selector": "",
                }
                self.sock = None

            def set_debuglevel(self, _lvl: int) -> None:
                return None

            def set_tunnel(self, host: str, port: int | None = None, headers: dict[str, str] | None = None) -> None:
                self._rec["tunnel_host"] = host
                self._rec["tunnel_port"] = port
                self._rec["tunnel_headers"] = dict(headers or {})

            def request(self, method: str, selector: str, body: Any, headers: dict[str, str], **_k: Any) -> None:
                self._rec["method"] = method
                self._rec["selector"] = selector
                self._rec["headers"] = dict(headers)
                events.append(self._rec)

            def getresponse(self) -> _FakeResp:
                if self._rec["host"] == "cdn.example" and self._rec["tunnel_host"] is None:
                    return _FakeResp(302, b"", location="https://models.example/m.onnx")
                return _FakeResp(200, b"proxied-hop2-bytes")

            def close(self) -> None:
                return None

        return _Conn

    with monkeypatch.context() as mp:
        mp.setattr(http.client, "HTTPSConnection", _make_conn_cls("proxy_https"))
        mp.setattr(reg, "_PinnedPublicHTTPSConnection", _make_conn_cls("pinned_direct"))
        dst = tmp_path / "reverse_redirect.onnx"
        reg._download_https_to_path("https://cdn.example/m", dst)
        assert dst.read_bytes() == b"proxied-hop2-bytes"

    assert len(events) == 2, f"Expected 2 HTTP hops, got {events!r}"
    hop1, hop2 = events
    # Hop 1: bypassed via NO_PROXY -> direct pinned HTTPS (no proxy, no CONNECT tunnel)
    assert hop1["kind"] == "pinned_direct"
    assert hop1["host"] == "cdn.example"
    assert hop1["tunnel_host"] is None
    assert hop1["tunnel_headers"] == {}
    assert all(k.lower() != "proxy-authorization" for k in hop1["headers"])

    # Hop 2: redirected to models.example -> HTTPS CONNECT tunnel through proxy.example:8080 (no Fake-IP refusal!)
    assert hop2["kind"] == "proxy_https"
    assert hop2["host"] == "proxy.example:8080"
    assert hop2["tunnel_host"] == "models.example"


def test_validate_https_url_rejects_percent_encoded_hosts(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opus P3: Reject percent-encoded hosts in direct, HTTPS_PROXY, ALLOW_PROXY_DNS, redirect, and download paths."""
    bad_urls = (
        "https://%31%32%37.0.0.1/m.onnx",
        "https://%6cocalhost/m.onnx",
        "https://127.0.0.1%2e/m.onnx",
    )
    dst = tmp_path / "pct_host.onnx"

    # Percent-encoded PATH remains valid syntactically
    assert reg._validate_https_url("https://huggingface.co/my%20org/m.onnx") == ("huggingface.co", 443)

    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("build_opener must not run on percent-encoded host")),
    )

    # 1) Direct mode (_validate_https_url, _validate_download_url, _download_https_to_path)
    for bad_u in bad_urls:
        with pytest.raises(reg.ModelUnavailableError, match="percent-encoded"):
            reg._validate_https_url(bad_u)
        with pytest.raises(reg.ModelUnavailableError, match="percent-encoded"):
            reg._validate_download_url(bad_u, resolve_dns=True)
        with pytest.raises(reg.ModelUnavailableError, match="percent-encoded"):
            reg._download_https_to_path(bad_u, dst)

    # 2) Explicit HTTPS_PROXY mode
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:8080")
    for bad_u in bad_urls:
        with pytest.raises(reg.ModelUnavailableError, match="percent-encoded"):
            reg._resolve_https_proxy(bad_u)
        with pytest.raises(reg.ModelUnavailableError, match="percent-encoded"):
            reg._download_https_to_path(bad_u, dst)
    assert reg._resolve_https_proxy("https://huggingface.co/my%20org/m.onnx") == "http://proxy.example:8080"
    monkeypatch.delenv("HTTPS_PROXY")

    # 3) NATUPY_ALLOW_PROXY_DNS=1 mode
    monkeypatch.setenv("NATUPY_ALLOW_PROXY_DNS", "1")
    for bad_u in bad_urls:
        with pytest.raises(reg.ModelUnavailableError, match="percent-encoded"):
            reg._download_https_to_path(bad_u, dst)
    monkeypatch.delenv("NATUPY_ALLOW_PROXY_DNS")

    # 4) Redirect targets with percent-encoded hosts
    req0 = urllib.request.Request("https://huggingface.co/model.onnx")
    for resolve_dns, enforce_bypass in ((True, False), (False, False), (False, True)):
        for bad_u in bad_urls:
            redir = reg._SafeHttpsRedirectHandler(
                reg.MAX_REDIRECTS,
                resolve_dns=resolve_dns,
                enforce_proxy_bypass_dns=enforce_bypass,
            )
            with pytest.raises(reg.ModelUnavailableError, match="percent-encoded"):
                redir.redirect_request(req0, None, 302, "Found", {}, bad_u)

    # 5) Percent-encoded path downloads cleanly when host is public
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_k: _fake_addrinfo("93.184.216.34"))
    _install_capturing_opener(monkeypatch, payload=b"pct-path-ok")
    reg._download_https_to_path("https://huggingface.co/my%20org/m.onnx", dst)
    assert dst.read_bytes() == b"pct-path-ok"
