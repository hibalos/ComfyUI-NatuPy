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

    # 4. Valid public DNS uses strict direct handlers & updated v0.4.0 User-Agent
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
    assert captured["req"].get_header("User-agent") == "ComfyUI-NatuPy/0.4.0"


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
    assert captured["req"].get_header("User-agent") == "ComfyUI-NatuPy/0.4.0"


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
        assert conn_events["headers"]["User-Agent"] == "ComfyUI-NatuPy/0.4.0"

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
        headers={"User-Agent": "ComfyUI-NatuPy/0.4.0", "Proxy-Authorization": "Basic dXNlcjpwYXNz"},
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

    # With public DNS, bypassed host uses ProxyHandler({}) + _PinnedPublicHTTPSHandler
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_k: _fake_addrinfo("93.184.216.34"))
    captured = _install_capturing_opener(monkeypatch, payload=b"bypass-direct-ok")
    reg._download_https_to_path("https://huggingface.co/model.onnx", dst)
    assert dst.read_bytes() == b"bypass-direct-ok"
    assert _find_handler(captured["handlers"], urllib.request.ProxyHandler).proxies == {}
    _find_handler(captured["handlers"], reg._PinnedPublicHTTPSHandler)
    assert _find_handler(captured["handlers"], reg._SafeHttpsRedirectHandler)._resolve_dns is True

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
    assert captured["req"].get_header("User-agent") == "ComfyUI-NatuPy/0.4.0"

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
