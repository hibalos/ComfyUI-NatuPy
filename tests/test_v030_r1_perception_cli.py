"""R1 audit regression tests for Lane 1: perception backends, model registry, protocol, and CLI."""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from natupy_comfy import cli
from natupy_comfy.perception import model_registry as reg
from natupy_comfy.perception.external_passthrough import ExternalPassthroughBackend
from natupy_comfy.perception.manual import ManualPerceptionBackend
from natupy_comfy.perception.onnx_cpu import OnnxCpuBackend
from natupy_comfy.perception.protocol import (
    AlphaROI,
    PersonPerception,
    normalize_external_person_mask,
    person_matte_from_full_mask,
)


def _make_video(path: pathlib.Path, frames: int = 8, h: int = 128, w: int = 160, fps: float = 24.0) -> None:
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert wr.isOpened()
    try:
        for f in range(frames):
            img = np.full((h, w, 3), 180, dtype=np.uint8)
            dy = int(round(6.0 * math.sin(2.0 * math.pi * f / max(frames, 1))))
            cv2.rectangle(img, (50, 30 + dy), (110, 100 + dy), (40, 80, 160), -1)
            wr.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    finally:
        wr.release()


def _fake_addrinfo(ip: str, port: int = 443):
    af = socket.AF_INET6 if ":" in ip else socket.AF_INET
    sa = (ip, port, 0, 0) if af == socket.AF_INET6 else (ip, port)
    return [(af, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", sa)]


def test_cli_forwards_person_mask_bg_lock_model_dir_and_offline_to_video_warp(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    src = tmp_path / "in.mp4"
    _make_video(src, frames=6)
    pmask_png = tmp_path / "pmask.png"
    mask_u8 = np.zeros((128, 160), dtype=np.uint8)
    mask_u8[20:110, 40:120] = 1  # binary {0, 1} PNG!
    assert cv2.imwrite(str(pmask_png), mask_u8)
    model_dir = tmp_path / "custom_models"
    out_mp4 = tmp_path / "out.mp4"

    captured: dict[str, object] = {}

    def _fake_track(frames_u8, **kwargs):
        captured["track_kwargs"] = kwargs
        return SimpleNamespace(
            frames=int(frames_u8.shape[0]),
            height=int(frames_u8.shape[1]),
            width=int(frames_u8.shape[2]),
            occlusion_mask=np.zeros((0, 0, 0), dtype=np.uint8),
            occ_patches=None,
            shots=[],
            has_eligible_subject=False,
            reason="FAKE_TRACK",
        )

    def _fake_warp(frames_u8, **kwargs):
        captured["warp_kwargs"] = kwargs
        return SimpleNamespace(
            images_rgb=frames_u8,
            applied=False,
            reason="FAKE_WARP",
            needs_stage2=False,
            bust_mask=np.zeros((0, 0, 0), dtype=np.uint8),
            telemetry={},
        )

    monkeypatch.setattr(cli, "analyze_video_track", _fake_track)
    monkeypatch.setattr(cli, "warp_video_self_refine", _fake_warp)

    rc = cli.main(
        [
            str(src),
            "-o",
            str(out_mp4),
            "--person-mask",
            str(pmask_png),
            "--bg-lock-mode",
            "external_only",
            "--model-dir",
            str(model_dir),
            "--offline",
            "--confirm-adult",
            "--confirm-cg",
            "--print-json",
        ]
    )
    assert rc == 0
    _ = json.loads(capsys.readouterr().out)

    wk = captured["warp_kwargs"]
    assert wk["bg_lock_mode"] == "external_only"
    assert wk["model_dir"] == str(model_dir)
    assert wk["offline"] is True
    pm = wk["person_mask"]
    assert isinstance(pm, np.ndarray)
    assert pm.shape == (6, 128, 160)
    # Binary {0, 1} PNG MUST be 1.0, NOT 1/255 (~0.00392)!
    assert float(pm[0, 60, 80]) == 1.0
    assert float(pm[0, 5, 5]) == 0.0

    # Contradictory selection flags must fail cleanly with exit code 2
    assert (
        cli.main(
            [
                str(src),
                "-o",
                str(tmp_path / "bad_combo.mp4"),
                "--multi-person",
                "all_confirmed_adults",
                "--target-track",
                "0",
                "--confirm-adult",
                "--confirm-cg",
            ]
        )
        == 2
    )
    assert (
        cli.main(
            [
                str(src),
                "--inspect",
                "--multi-person",
                "all_confirmed_adults",
                "--target-track",
                "1",
            ]
        )
        == 2
    )


def test_cli_prompt_only_protects_all_aux_inputs_from_overwrite(tmp_path: pathlib.Path):
    pmask = tmp_path / "person_mask.png"
    omask = tmp_path / "occ_mask.png"
    pose = tmp_path / "pose.json"
    media = tmp_path / "media.mp4"
    pmask.write_bytes(b"PMASK")
    omask.write_bytes(b"OMASK")
    pose.write_text('{"people":[]}', encoding="utf-8")
    media.write_bytes(b"MEDIA")

    # Colliding --json-out against --person-mask, --occlusion-mask, --pose-json, and positional media
    for extra, target, expected in (
        (["--person-mask", str(pmask)], pmask, b"PMASK"),
        (["--occlusion-mask", str(omask)], omask, b"OMASK"),
        (["--pose-json", str(pose)], pose, b'{"people":[]}'),
    ):
        rc = cli.main(
            [
                "--prompt-only",
                "--prompt",
                "An adult woman jogging.",
                "--confirm-adult",
                *extra,
                "--json-out",
                str(target),
            ]
        )
        assert rc == 2
        assert target.read_bytes() == expected

    # Positional input path when --prompt is given
    assert (
        cli.main(
            [
                "--prompt-only",
                str(media),
                "--prompt",
                "An adult woman jogging.",
                "--confirm-adult",
                "--json-out",
                str(media),
            ]
        )
        == 2
    )
    assert media.read_bytes() == b"MEDIA"

    # Existing positional file even when --prompt is omitted
    assert (
        cli.main(
            [
                "--prompt-only",
                str(pmask),
                "--confirm-adult",
                "--json-out",
                str(pmask),
            ]
        )
        == 2
    )
    assert pmask.read_bytes() == b"PMASK"

    # Long non-path positional prompt string still works cleanly
    out_json = tmp_path / "ok.json"
    long_prompt = "An adult woman in her twenties jogging outdoors. " * 10
    assert (
        cli.main(
            [
                "--prompt-only",
                long_prompt,
                "--confirm-adult",
                "--json-out",
                str(out_json),
            ]
        )
        == 0
    )
    assert out_json.is_file()


def test_cli_binary_and_soft_mask_normalization(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    assert float(cli._normalize_gray_mask_u8(np.array([[0, 0]], dtype=np.uint8)).max()) == 0.0
    bin_m = cli._normalize_gray_mask_u8(np.array([[0, 1]], dtype=np.uint8))
    assert float(bin_m[0, 0]) == 0.0 and float(bin_m[0, 1]) == 1.0
    soft_m = cli._normalize_gray_mask_u8(np.array([[0, 2, 128, 255]], dtype=np.uint8))
    assert math.isclose(float(soft_m[0, 1]), 2.0 / 255.0, abs_tol=1e-6)
    assert math.isclose(float(soft_m[0, 2]), 128.0 / 255.0, abs_tol=1e-6)
    assert math.isclose(float(soft_m[0, 3]), 1.0, abs_tol=1e-6)

    # PNG loader check for binary {0, 1} and soft {0, 127, 255}
    p_bin = tmp_path / "bin.png"
    assert cv2.imwrite(str(p_bin), np.array([[0, 1], [1, 0]], dtype=np.uint8))
    loaded_bin = cli._load_occlusion_mask(p_bin, num_frames=3, height=2, width=2)
    assert np.array_equal(loaded_bin[0], np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32))

    p_soft = tmp_path / "soft.png"
    assert cv2.imwrite(str(p_soft), np.array([[0, 127], [255, 1]], dtype=np.uint8))
    loaded_soft = cli._load_occlusion_mask(p_soft, num_frames=2, height=2, width=2)
    assert math.isclose(float(loaded_soft[0, 0, 1]), 127.0 / 255.0, abs_tol=1e-5)
    assert math.isclose(float(loaded_soft[0, 1, 1]), 1.0 / 255.0, abs_tol=1e-5)

    # Video mask where frame 0 has max==1 and frame 1 has max==255 -> global max > 1, so frame 0 scales by 1/255
    p_vid = tmp_path / "mask.mp4"
    p_vid.write_bytes(b"placeholder")
    fake_bgr_frames = [
        np.full((4, 4, 3), 1, dtype=np.uint8),
        np.full((4, 4, 3), 255, dtype=np.uint8),
    ]

    class _FakeCap:
        def __init__(self, _path):
            self._idx = 0

        def isOpened(self):
            return True

        def set(self, *_args):
            return True

        def read(self):
            if self._idx >= len(fake_bgr_frames):
                return (False, None)
            f = fake_bgr_frames[self._idx]
            self._idx += 1
            return (True, f)

        def release(self):
            return None

    monkeypatch.setattr(cli.cv2, "VideoCapture", _FakeCap)
    loaded_vid = cli._load_occlusion_mask(p_vid, num_frames=2, height=4, width=4)
    assert math.isclose(float(loaded_vid[0, 0, 0]), 1.0 / 255.0, abs_tol=1e-6)
    assert math.isclose(float(loaded_vid[1, 0, 0]), 1.0, abs_tol=1e-6)


def test_model_registry_ssrf_symlink_size_fast_reject_and_zip_caps(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    spec = reg.MODEL_MANIFEST["pphumanseg_v2_lite"]

    # 1. Symlink & directory rejected; wrong-sized file fast-rejected BEFORE hashing
    real_file = tmp_path / "real.onnx"
    real_file.write_bytes(b"abc")
    sym = tmp_path / "sym.onnx"
    sym.symlink_to(real_file)
    ok_sym, reason_sym = reg.verify_model_file(sym, spec)
    assert not ok_sym and "symlink" in reason_sym

    ok_dir, reason_dir = reg.verify_model_file(tmp_path, spec)
    assert not ok_dir and "not_regular_file" in reason_dir

    orig_sha_fn = reg._compute_sha256_nofollow
    monkeypatch.setattr(reg, "_compute_sha256_nofollow", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("hash should not run on size mismatch")))
    ok_sz, reason_sz = reg.verify_model_file(real_file, spec)
    assert not ok_sz and "size_mismatch" in reason_sz and "sha256_mismatch" in reason_sz
    monkeypatch.setattr(reg, "_compute_sha256_nofollow", orig_sha_fn)

    # Verify real cached models on disk match exact expected_bytes when NATUPY_MODEL_DIR is configured
    import os as _os
    env_cache = _os.environ.get("NATUPY_MODEL_DIR")
    cache_dir = pathlib.Path(env_cache) if env_cache else None
    if cache_dir is not None and cache_dir.is_dir():
        for key, ms in reg.MODEL_MANIFEST.items():
            p = cache_dir / ms.filename
            if p.is_file():
                assert p.stat().st_size == ms.expected_bytes, key

    # 2. SSRF URL & DNS validation
    for bad_url in (
        "http://download.openmmlab.com/m.onnx",
        "file:///etc/passwd",
        "ftp://example.com/m.onnx",
        "https://user:pass@example.com/m.onnx",
        "https://@example.com/m.onnx",
        "https://example.com:99999/m.onnx",
        "https://localhost/m.onnx",
        "https://LOCALHOST./m.onnx",
        "https://foo.localhost/m.onnx",
        "https://service.local/m.onnx",
        "https://metadata.internal/m.onnx",
        "https://127.0.0.1/m.onnx",
        "https://10.0.0.1/m.onnx",
        "https://172.16.0.5/m.onnx",
        "https://192.168.1.10/m.onnx",
        "https://169.254.169.254/latest/meta-data",
        "https://100.64.0.1/m.onnx",
        "https://0.0.0.0/m.onnx",
        "https://224.0.0.1/m.onnx",
        "https://240.0.0.1/m.onnx",
        "https://[::1]/m.onnx",
        "https://[fe80::1]/m.onnx",
        "https://[fc00::1]/m.onnx",
        "https://[::ffff:127.0.0.1]/m.onnx",
        "https://[::ffff:169.254.169.254]/m.onnx",
    ):
        with pytest.raises(reg.ModelUnavailableError):
            reg._validate_download_url(bad_url, resolve_dns=False)

    # DNS resolving to private / link-local / mixed IP / empty / error MUST fail closed
    for bad_infos in (
        _fake_addrinfo("127.0.0.1"),
        _fake_addrinfo("169.254.169.254"),
        _fake_addrinfo("::1"),
        _fake_addrinfo("::ffff:10.0.0.2"),
        _fake_addrinfo("93.184.216.34") + _fake_addrinfo("10.0.0.1"),
        [],
    ):
        monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, _i=bad_infos, **_k: _i)
        with pytest.raises(reg.ModelUnavailableError):
            reg._validate_download_url("https://cdn.huggingface.co/model.onnx", resolve_dns=True)

    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_k: (_ for _ in ()).throw(socket.gaierror("boom")))
    with pytest.raises(reg.ModelUnavailableError):
        reg._validate_download_url("https://cdn.huggingface.co/model.onnx", resolve_dns=True)

    # Valid public IPv4 & IPv6 DNS resolution succeeds
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_k: _fake_addrinfo("93.184.216.34"))
    infos_ok = reg._validate_download_url("https://huggingface.co/model.onnx", resolve_dns=True)
    assert infos_ok

    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_k: _fake_addrinfo("2606:4700:4700::1111"))
    assert reg._validate_download_url("https://huggingface.co/model.onnx", resolve_dns=True)

    # Redirect handler validates every hop (blocks SSRF redirect & HTTP downgrade; allows public HTTPS)
    req0 = urllib.request.Request("https://huggingface.co/model.onnx")
    redir = reg._SafeHttpsRedirectHandler(max_redirects=2)
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_k: _fake_addrinfo("169.254.169.254"))
    with pytest.raises(reg.ModelUnavailableError):
        redir.redirect_request(req0, None, 302, "Found", {}, "https://attacker.example/secret")
    with pytest.raises(reg.ModelUnavailableError):
        redir.redirect_request(req0, None, 302, "Found", {}, "http://huggingface.co/downgrade")

    redir_ok = reg._SafeHttpsRedirectHandler(max_redirects=2)
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_k: _fake_addrinfo("1.1.1.1"))
    nxt = redir_ok.redirect_request(req0, None, 302, "Found", {}, "https://cdn-lfs.hf.co/blob.onnx")
    assert nxt is not None and nxt.full_url == "https://cdn-lfs.hf.co/blob.onnx"

    # 3. Zip caps: MAX_ZIP_ENTRIES, cumulative MAX_ZIP_TOTAL_BYTES, null byte path
    dst = tmp_path / "out.onnx"
    many_zip = tmp_path / "many.zip"
    with zipfile.ZipFile(many_zip, "w") as zf:
        for i in range(reg.MAX_ZIP_ENTRIES + 1):
            zf.writestr(f"e{i}.txt", b"x")
    with pytest.raises(reg.ModelUnavailableError, match="too many entries"):
        reg.safe_extract_onnx_from_zip(many_zip, dst, spec)

    monkeypatch.setattr(reg, "MAX_ZIP_TOTAL_BYTES", 2048)
    bomb_zip = tmp_path / "bomb.zip"
    with zipfile.ZipFile(bomb_zip, "w") as zf:
        zf.writestr("a.bin", b"a" * 1000)
        zf.writestr("b.bin", b"b" * 1000)
        zf.writestr("c.onnx", b"c" * 1000)
    with pytest.raises(reg.ModelUnavailableError, match="cumulative"):
        reg.safe_extract_onnx_from_zip(bomb_zip, dst, spec)

    # Verify defensive NUL-byte guard even when ZipInfo carries an embedded NUL (CPython ZipFile normally truncates on NUL)
    class _FakeNullZip:
        def __init__(self, *_a, **_k):
            zi = zipfile.ZipInfo("placeholder")
            zi.filename = "bad\x00name.onnx"
            zi.file_size = 1
            self._infos = [zi]

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def infolist(self):
            return self._infos

    monkeypatch.setattr(reg.zipfile, "ZipFile", _FakeNullZip)
    with pytest.raises(reg.ModelUnavailableError, match="unsafe zip"):
        reg.safe_extract_onnx_from_zip(tmp_path / "ignored.zip", dst, spec)


def test_protocol_external_mask_batch_validation_and_native_res_hole_preservation():
    # AlphaROI.is_external default & shifted()
    r0 = AlphaROI(1, 2, 11, 12, np.ones((10, 10), dtype=np.float32))
    assert r0.is_external is False
    r1 = AlphaROI(1, 2, 11, 12, np.ones((10, 10), dtype=np.float32), is_external=True)
    assert r1.shifted(3, -1).is_external is True

    # normalize_external_person_mask: singleton broadcast & exact match ok, mismatch raises ValueError
    m2d = np.ones((16, 20), dtype=np.uint8)  # binary {0, 1}
    b_2d = normalize_external_person_mask(m2d, 24, 16, 20)
    assert b_2d is not None and b_2d.shape == (24, 16, 20) and float(b_2d.min()) == 1.0

    m_sing = np.full((1, 16, 20), 64, dtype=np.uint8)  # soft uint8
    b_sing = normalize_external_person_mask(m_sing, 24, 16, 20)
    assert b_sing is not None and b_sing.shape == (24, 16, 20)
    assert math.isclose(float(b_sing[0, 0, 0]), 64.0 / 255.0, abs_tol=1e-5)

    m_4d = np.ones((1, 16, 20, 1), dtype=np.bool_)
    b_4d = normalize_external_person_mask(m_4d, 8, 16, 20)
    assert b_4d is not None and b_4d.shape == (8, 16, 20) and float(b_4d.min()) == 1.0

    with pytest.raises(ValueError, match="batch length"):
        normalize_external_person_mask(np.ones((2, 16, 20), dtype=np.float32), 24, 16, 20)
    with pytest.raises(ValueError, match="batch length"):
        normalize_external_person_mask(np.ones((5, 16, 20), dtype=np.float32), 3, 16, 20)

    # 1-pixel zero hole preserved at native resolution when is_external=True / preserve_native_res=True
    full = np.ones((512, 512), dtype=np.float32)
    full[256, 256] = 0.0
    bbox = (100.0, 100.0, 412.0, 412.0)

    roi_down = person_matte_from_full_mask(full, bbox, max_side=192)
    assert roi_down is not None and roi_down.is_external is False
    assert max(roi_down.mask_f32.shape) <= 192
    # Downsampling blurs away the 1-pixel hole!
    assert float(roi_down.mask_f32.min()) > 0.0

    roi_ext = person_matte_from_full_mask(full, bbox, max_side=192, is_external=True, preserve_native_res=True)
    assert roi_ext is not None and roi_ext.is_external is True
    assert roi_ext.mask_f32.shape == (roi_ext.y1 - roi_ext.y0, roi_ext.x1 - roi_ext.x0)
    assert float(roi_ext.mask_f32[256 - roi_ext.y0, 256 - roi_ext.x0]) == 0.0

    # ExternalPassthroughBackend and ManualPerceptionBackend propagate is_external=True & native res hole
    frames = np.zeros((1, 512, 512, 3), dtype=np.uint8)
    xy = np.zeros((17, 2), dtype=np.float32)
    cf = np.full(17, 0.9, dtype=np.float32)
    p = PersonPerception(bbox_xyxy=bbox, det_score=0.9, kpts_xy=xy, kpts_conf=cf, has_torso_anchor=True)
    ep = ExternalPassthroughBackend([[p]], bg_lock_mode="external_only")
    ep_out = ep.perceive_shot(frames, external_person_mask=full[None, ...])
    em = ep_out[0].people[0].person_matte
    assert em is not None and em.is_external is True
    assert float(em.mask_f32[256 - em.y0, 256 - em.x0]) == 0.0

    mp = ManualPerceptionBackend(manual_chest_x=0.5, manual_chest_y=0.5, manual_px_per_mm=0.8)
    mp_out = mp.perceive_shot(frames, external_person_mask=full[None, ...])
    mm = mp_out[0].people[0].person_matte
    assert mm is not None and mm.is_external is True
    assert float(mm.mask_f32[256 - mm.y0, 256 - mm.x0]) == 0.0


def test_thread_safe_lazy_seg_init_and_heap_trim_on_close(monkeypatch: pytest.MonkeyPatch):
    from natupy_comfy.perception import onnx_cpu

    # 1. OnnxCpuBackend._ensure_seg() initializes exactly once under concurrency + close() trims heap once
    seg_inits = [0]
    init_lock = threading.Lock()
    barrier = threading.Barrier(6)

    class _FakeSeg:
        def __init__(self, *_a, **_k):
            time.sleep(0.02)
            with init_lock:
                seg_inits[0] += 1
            self.closed = False

        def close(self):
            self.closed = True

    class _FakeClosable:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    monkeypatch.setattr(onnx_cpu, "ensure_model", lambda *_a, **_k: pathlib.Path("/tmp/fake.onnx"))
    monkeypatch.setattr(onnx_cpu, "PPHumanSegRoi", _FakeSeg)
    trim_calls = [0]
    monkeypatch.setattr(onnx_cpu, "trim_process_heap", lambda: trim_calls.__setitem__(0, trim_calls[0] + 1))

    backend = object.__new__(OnnxCpuBackend)
    backend._model_dir = None
    backend._offline = True
    backend._intra_threads = 1
    backend._det = _FakeClosable()
    backend._pose = _FakeClosable()
    backend._seg = None
    backend._seg_lock = threading.Lock()
    backend._closed = False

    got: list[object] = []
    def _worker():
        barrier.wait()
        got.append(backend._ensure_seg())

    threads = [threading.Thread(target=_worker) for _ in range(6)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert seg_inits[0] == 1
    assert len({id(x) for x in got}) == 1

    backend.close()
    assert trim_calls[0] == 1
    backend.close()  # idempotent second close does not re-trim
    assert trim_calls[0] == 1
    with pytest.raises(RuntimeError, match="closed"):
        backend._ensure_seg()

    # 2. ExternalPassthroughBackend._get_seg() initializes exactly once under concurrency
    for cls, args in (
        (ExternalPassthroughBackend, ([[]],)),
        (ManualPerceptionBackend, ()),
    ):
        cnt = [0]
        b = threading.Barrier(6)

        def _factory(_cnt=cnt):
            time.sleep(0.02)
            with init_lock:
                _cnt[0] += 1
            return _FakeSeg()

        inst = cls(*args, seg_factory=_factory)
        res_objs: list[object] = []

        def _w(_b=b, _inst=inst, _res=res_objs):
            _b.wait()
            _res.append(_inst._get_seg())

        ts = [threading.Thread(target=_w) for _ in range(6)]
        for th in ts:
            th.start()
        for th in ts:
            th.join()
        assert cnt[0] == 1
        assert len({id(x) for x in res_objs}) == 1
        inst.close()


def test_model_registry_https_proxy_and_fake_ip_dns_support(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    """v0.3.1: honor HTTPS_PROXY/ALL_PROXY (with CONNECT tunneling & NO_PROXY safety) and NATUPY_ALLOW_PROXY_DNS=1
    while keeping SSRF URL guards, HTTPS-only redirects, Proxy-Authorization stripping, and direct-mode IP pinning."""
    import io

    # Clear all proxy/escape-hatch env vars first
    for k in (
        "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy",
        "ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy",
        "NATUPY_ALLOW_PROXY_DNS", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
    ):
        monkeypatch.delenv(k, raising=False)

    # 1. Direct mode still blocks Fake-IP DNS (198.18.0.1) and gives actionable proxy hint
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_k: _fake_addrinfo("198.18.0.1"))
    with pytest.raises(reg.ModelUnavailableError, match="NATUPY_ALLOW_PROXY_DNS=1"):
        reg._download_https_to_path("https://huggingface.co/model.onnx", tmp_path / "m1.onnx")

    # 2. Explicit HTTPS_PROXY routes through proxy without tripping local Fake-IP DNS
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:8888")
    assert reg._resolve_https_proxy("https://huggingface.co/model.onnx") == "http://127.0.0.1:8888"

    captured_handlers: list[Any] = []
    orig_build_opener = urllib.request.build_opener

    class _FakeResp:
        def __init__(self, body: bytes, final_url: str):
            self._buf = io.BytesIO(body)
            self._url = final_url

        def geturl(self) -> str:
            return self._url

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    class _FakeOpener:
        def __init__(self, handlers):
            self._handlers = handlers

        def open(self, req, timeout=None):
            captured_handlers.extend(self._handlers)
            # Simulate urllib ProxyHandler calling proxy_open on HTTPS request
            ph = next(h for h in self._handlers if isinstance(h, urllib.request.ProxyHandler))
            assert "https" in ph.proxies and "http" not in ph.proxies
            return _FakeResp(b"ONNX_PROXY_BYTES", req.full_url)

    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: _FakeOpener(handlers))
    dst_proxy = tmp_path / "proxied.onnx"
    # Even if local DNS completely fails or returns 198.18.0.1, proxied download succeeds!
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_k: (_ for _ in ()).throw(socket.gaierror("sandbox dns")))
    reg._download_https_to_path("https://huggingface.co/model.onnx", dst_proxy)
    assert dst_proxy.read_bytes() == b"ONNX_PROXY_BYTES"
    assert any(isinstance(h, reg._ProxyAwareHTTPSHandler) for h in captured_handlers)

    # Even with HTTPS_PROXY configured, syntactic SSRF URLs MUST STILL be rejected!
    for bad_url in (
        "http://huggingface.co/model.onnx",
        "https://localhost/model.onnx",
        "https://127.0.0.1/model.onnx",
        "https://169.254.169.254/latest/meta-data",
        "https://user:pass@huggingface.co/model.onnx",
    ):
        with pytest.raises(reg.ModelUnavailableError):
            reg._download_https_to_path(bad_url, tmp_path / "bad.onnx")

    # Redirect handler in proxy mode: blocks http downgrade & private IP literals, strips Proxy-Authorization,
    # and enforces DNS check when a redirect target is in NO_PROXY!
    monkeypatch.setenv("NO_PROXY", "bypass.example.com")
    redir_p = reg._SafeHttpsRedirectHandler(max_redirects=5, resolve_dns=False, enforce_proxy_bypass_dns=True)
    req_auth = urllib.request.Request(
        "https://huggingface.co/model.onnx",
        headers={"Proxy-Authorization": "Basic secret"},
    )
    req_auth.add_unredirected_header("Proxy-Authorization", "Basic secret2")
    # Redirect to another proxied CDN host succeeds even when local DNS fails, and strips Proxy-Authorization
    nxt_p = redir_p.redirect_request(req_auth, None, 302, "Found", {}, "https://cdn-lfs.hf.co/blob.onnx")
    assert nxt_p is not None and nxt_p.full_url == "https://cdn-lfs.hf.co/blob.onnx"
    assert all(k.lower() != "proxy-authorization" for k in nxt_p.headers)
    assert all(k.lower() != "proxy-authorization" for k in nxt_p.unredirected_hdrs)
    # Redirect to NO_PROXY host resolving to private IP MUST fail closed!
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_k: _fake_addrinfo("10.0.0.5"))
    with pytest.raises(reg.ModelUnavailableError):
        redir_p.redirect_request(req_auth, None, 302, "Found", {}, "https://bypass.example.com/secret.onnx")
    # Redirect to plain HTTP or metadata IP literal MUST fail closed even in proxy mode!
    with pytest.raises(reg.ModelUnavailableError):
        redir_p.redirect_request(req_auth, None, 302, "Found", {}, "http://cdn-lfs.hf.co/blob.onnx")
    with pytest.raises(reg.ModelUnavailableError):
        redir_p.redirect_request(req_auth, None, 302, "Found", {}, "https://169.254.169.254/meta")

    # Unsupported proxy scheme or CRLF in proxy URL fails closed
    monkeypatch.setenv("HTTPS_PROXY", "file:///etc/passwd")
    with pytest.raises(reg.ModelUnavailableError):
        reg._resolve_https_proxy("https://huggingface.co/model.onnx")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:8888\r\nX-Injected: 1")
    with pytest.raises(reg.ModelUnavailableError):
        reg._resolve_https_proxy("https://huggingface.co/model.onnx")

    # 3. Transparent Fake-IP DNS mode (NATUPY_ALLOW_PROXY_DNS=1 without HTTPS_PROXY)
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    monkeypatch.setenv("NATUPY_ALLOW_PROXY_DNS", "1")
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_k: _fake_addrinfo("198.18.0.42"))
    dst_fake = tmp_path / "fakeip.onnx"
    captured_handlers.clear()
    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: _FakeOpener(handlers))
    # Patch _FakeOpener check for empty ProxyHandler in transparent mode
    class _FakeDirectOpener:
        def __init__(self, handlers):
            self._handlers = handlers

        def open(self, req, timeout=None):
            captured_handlers.extend(self._handlers)
            return _FakeResp(b"ONNX_FAKEIP_BYTES", req.full_url)

    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: _FakeDirectOpener(handlers))
    reg._download_https_to_path("https://huggingface.co/model.onnx", dst_fake)
    assert dst_fake.read_bytes() == b"ONNX_FAKEIP_BYTES"
    assert not any(isinstance(h, reg._PinnedPublicHTTPSHandler) for h in captured_handlers)
    # Syntactic SSRF URLs STILL rejected under NATUPY_ALLOW_PROXY_DNS=1!
    with pytest.raises(reg.ModelUnavailableError):
        reg._download_https_to_path("https://198.18.0.42/model.onnx", tmp_path / "bad_lit.onnx")
    with pytest.raises(reg.ModelUnavailableError):
        reg._download_https_to_path("https://metadata.internal/model.onnx", tmp_path / "bad_int.onnx")
    monkeypatch.setattr(urllib.request, "build_opener", orig_build_opener)
