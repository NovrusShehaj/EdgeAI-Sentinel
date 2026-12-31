"""Contract tests for liveness, readiness, auth, and upload limits."""

from __future__ import annotations

import io
import os

import cv2
import numpy as np
import pytest


def _png_file(width: int = 64, height: int = 64) -> dict:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    ok, buffer = cv2.imencode(".png", image)
    assert ok
    return {"file": ("test.png", io.BytesIO(buffer.tobytes()), "image/png")}


def test_live_without_model(api_client_no_model):
    response = api_client_no_model.get("/live")
    assert response.status_code == 200
    assert response.json()["status"] == "alive"


def test_ready_without_model_is_503(api_client_no_model):
    response = api_client_no_model.get("/ready")
    assert response.status_code == 503
    payload = response.json()
    assert payload["ready"] is False
    assert payload["model_loaded"] is False


def test_health_is_diagnostic_without_model(api_client_no_model):
    response = api_client_no_model.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["model_loaded"] is False
    assert payload["ready"] is False
    assert payload["status"] == "degraded"


def test_live_and_ready_with_model(api_client):
    live = api_client.get("/live")
    ready = api_client.get("/ready")
    assert live.status_code == 200
    assert ready.status_code == 200
    assert ready.json()["ready"] is True
    assert ready.json()["class_names"] == ["object"]


def test_infer_requires_token(api_client):
    response = api_client.post("/infer", files=_png_file())
    assert response.status_code == 401


def test_infer_rejects_empty_api_token(demo_onnx, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", demo_onnx)
    monkeypatch.setenv("CLASS_NAMES", "object")
    monkeypatch.setenv("API_TOKEN", "")
    monkeypatch.setenv("ALLOWED_HOSTS", "testserver,localhost,127.0.0.1")
    monkeypatch.setenv("METRICS_ALLOWED_CIDRS", "")

    import importlib

    import edge.api as api_module

    importlib.reload(api_module)
    from fastapi.testclient import TestClient

    with TestClient(api_module.app) as client:
        response = client.post("/infer", files=_png_file())
    assert response.status_code == 401
    assert "API_TOKEN" in response.json()["detail"]


def test_infer_rejects_invalid_token(api_client):
    response = api_client.post(
        "/infer",
        files=_png_file(),
        headers={"X-API-Token": "wrong-token"},
    )
    assert response.status_code == 401


def test_tokens_match_rejects_length_mismatch():
    from edge.api import _tokens_match

    assert _tokens_match("test-api-token", "test-api-token")
    assert not _tokens_match("wrong-token", "test-api-token")
    assert not _tokens_match("short", "test-api-token")
    assert not _tokens_match(None, "test-api-token")
    assert not _tokens_match("test-api-token", "")


def test_infer_with_valid_token(api_client, api_token):
    response = api_client.post(
        "/infer",
        files=_png_file(640, 640),
        headers={"X-API-Token": api_token},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["num_detections"] >= 1
    assert payload["detections"][0]["class_name"] == "object"
    assert payload["image_width"] == 640
    assert payload["image_height"] == 640


def test_infer_rejects_bad_type(api_client, api_token):
    response = api_client.post(
        "/infer",
        files={"file": ("test.txt", io.BytesIO(b"not an image"), "text/plain")},
        headers={"X-API-Token": api_token},
    )
    assert response.status_code == 400


def test_oversized_upload_returns_413(api_client, api_token, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_BYTES", "128")
    response = api_client.post(
        "/infer",
        files={"file": ("big.png", io.BytesIO(os.urandom(4096)), "image/png")},
        headers={"X-API-Token": api_token},
    )
    assert response.status_code == 413


def test_excessive_dimensions_rejected(api_client, api_token, monkeypatch):
    monkeypatch.setenv("MAX_IMAGE_SIDE", "32")
    response = api_client.post(
        "/infer",
        files=_png_file(64, 64),
        headers={"X-API-Token": api_token},
    )
    assert response.status_code == 400
    assert "exceed" in response.json()["detail"]


def test_metrics_requires_auth_from_untrusted_client(api_client):
    response = api_client.get("/metrics")
    assert response.status_code == 401


def test_metrics_with_token(api_client, api_token):
    response = api_client.get("/metrics", headers={"X-API-Token": api_token})
    assert response.status_code == 200
    assert (
        "sentinel_inferences_total" in response.text
        or response.text.startswith("#")
        or "python" in response.text
    )


def test_info_requires_ready_engine(api_client_no_model):
    response = api_client_no_model.get("/info")
    assert response.status_code == 503


def test_wrong_format_cannot_reach_inference(api_client, api_token, monkeypatch):
    import edge.api as api

    def forbidden(_image):
        raise AssertionError("invalid image reached inference")

    monkeypatch.setattr(api._engine, "infer", forbidden)
    png = _png_file()["file"][1]
    response = api_client.post(
        "/infer",
        files={"file": ("claimed.jpg", png, "image/jpeg")},
        headers={"X-API-Token": api_token},
    )
    assert response.status_code == 400


def test_pixel_cap_before_decoder_load(api_client, api_token, monkeypatch):
    import edge.image_input as image_input

    encoded = _png_file(64, 64)
    monkeypatch.setenv("MAX_IMAGE_SIDE", "128")
    monkeypatch.setenv("MAX_IMAGE_PIXELS", "1024")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("oversized image pixels were decoded")

    monkeypatch.setattr(image_input.cv2, "imdecode", forbidden)
    response = api_client.post("/infer", files=encoded, headers={"X-API-Token": api_token})
    assert response.status_code == 400
    assert "pixel count" in response.json()["detail"]


def test_side_cap_before_decoder_load(api_client, api_token, monkeypatch):
    import edge.image_input as image_input

    encoded = _png_file(64, 64)
    monkeypatch.setenv("MAX_IMAGE_SIDE", "32")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("oversized image pixels were decoded")

    monkeypatch.setattr(image_input.cv2, "imdecode", forbidden)
    response = api_client.post("/infer", files=encoded, headers={"X-API-Token": api_token})
    assert response.status_code == 400
    assert "dimensions" in response.json()["detail"]


@pytest.mark.parametrize("extension,content_type", [(".jpg", "image/jpeg"), (".bmp", "image/bmp")])
def test_supported_image_formats(api_client, api_token, extension, content_type):
    ok, encoded = cv2.imencode(extension, np.zeros((64, 96, 3), dtype=np.uint8))
    assert ok
    response = api_client.post(
        "/infer",
        files={"file": (f"test{extension}", encoded.tobytes(), content_type)},
        headers={"Authorization": f"Bearer {api_token}"},
    )
    assert response.status_code == 200
    assert (response.json()["image_width"], response.json()["image_height"]) == (96, 64)


def test_animated_png_rejected(api_client, api_token, monkeypatch):
    import struct
    import zlib

    import edge.image_input as image_input

    original = _png_file()["file"][1].getvalue()
    data = b"acTL" + struct.pack(">II", 2, 0)
    control = struct.pack(">I", 8) + data + struct.pack(">I", zlib.crc32(data))
    animated_header = original[:33] + control + original[33:]

    def forbidden(*_args, **_kwargs):
        raise AssertionError("animated image reached decoder")

    monkeypatch.setattr(image_input.cv2, "imdecode", forbidden)
    response = api_client.post(
        "/infer",
        files={"file": ("animated.png", animated_header, "image/png")},
        headers={"X-API-Token": api_token},
    )
    assert response.status_code == 400
    assert "Animated" in response.json()["detail"]


@pytest.mark.asyncio
async def test_auth_rejects_without_consuming_body(api_client):
    import httpx

    import edge.api as api

    consumed = False

    async def body():
        nonlocal consumed
        consumed = True
        yield b"multipart body"

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://testserver"
    ) as client:
        response = await client.post("/infer", content=body())
    assert response.status_code == 401
    assert not consumed


@pytest.mark.asyncio
@pytest.mark.parametrize("length", [None, "1"])
async def test_actual_body_cap_before_multipart_parsing(api_client, api_token, monkeypatch, length):
    import httpx

    import edge.api as api

    monkeypatch.setenv("MAX_UPLOAD_BYTES", "1024")
    chunks = 0

    async def body():
        nonlocal chunks
        for _ in range(5):
            chunks += 1
            yield b"x" * 600

    headers = {"X-API-Token": api_token, "Content-Type": "multipart/form-data; boundary=x"}
    if length is not None:
        headers["Content-Length"] = length
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://testserver"
    ) as client:
        response = await client.post("/infer", content=body(), headers=headers)
    assert response.status_code == 413
    assert chunks == 2


@pytest.mark.asyncio
async def test_slow_body_does_not_leave_admission_locked(api_client, api_token, monkeypatch):
    import asyncio

    import httpx

    import edge.api as api

    monkeypatch.setenv("UPLOAD_TIMEOUT_S", "0.01")

    async def body():
        yield b"small"
        await asyncio.sleep(1)
        yield b"never read"

    headers = {"X-API-Token": api_token}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://testserver"
    ) as client:
        response = await client.post("/infer", content=body(), headers=headers)
        assert response.status_code == 408
        monkeypatch.setenv("UPLOAD_TIMEOUT_S", "15")
        next_response = await client.post("/infer", files=_png_file(), headers=headers)
        assert next_response.status_code == 200


def test_overload_is_rejected_while_live_stays_responsive(api_client, api_token, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import edge.api as api

    started, release = threading.Event(), threading.Event()
    original = api._engine.infer
    calls = 0

    def slow_infer(image):
        nonlocal calls
        calls += 1
        started.set()
        assert release.wait(5)
        return original(image)

    monkeypatch.setattr(api._engine, "infer", slow_infer)
    headers = {"X-API-Token": api_token}
    with ThreadPoolExecutor(max_workers=3) as executor:
        first = executor.submit(api_client.post, "/infer", files=_png_file(), headers=headers)
        try:
            assert started.wait(3)
            probe = executor.submit(api_client.get, "/live")
            concurrent = executor.submit(
                api_client.post, "/infer", files=_png_file(), headers=headers
            )
            assert probe.result(timeout=2).status_code == 200
            overloaded = concurrent.result(timeout=2)
            assert overloaded.status_code == 429
            assert overloaded.headers["Retry-After"] == "1"
            assert calls == 1
        finally:
            release.set()
        assert first.result(timeout=4).status_code == 200


@pytest.mark.asyncio
async def test_cancelled_request_preserves_worker_slot(api_client, api_token, monkeypatch):
    import asyncio
    import threading

    import httpx

    import edge.api as api

    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    original = api._engine.infer

    def slow_infer(image):
        started.set()
        try:
            assert release.wait(5)
            return original(image)
        finally:
            finished.set()

    monkeypatch.setattr(api._engine, "infer", slow_infer)
    headers = {"X-API-Token": api_token}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://testserver"
    ) as client:
        first = asyncio.create_task(client.post("/infer", files=_png_file(), headers=headers))
        try:
            assert await asyncio.to_thread(started.wait, 3)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            response = await client.post("/infer", files=_png_file(), headers=headers)
            assert response.status_code == 429
        finally:
            release.set()
        assert await asyncio.to_thread(finished.wait, 3)
        # The worker releases the lock in its own finally, not the cancelled task.
        for _ in range(100):
            if not api._processing_slot.locked():
                break
            await asyncio.sleep(0.01)
        assert not api._processing_slot.locked()
        response = await client.post("/infer", files=_png_file(), headers=headers)
        assert response.status_code == 200


@pytest.mark.asyncio
async def test_mount_prefix_does_not_bypass_early_limit(api_client, api_token, monkeypatch):
    import httpx

    import edge.api as api

    monkeypatch.setenv("MAX_UPLOAD_BYTES", "64")
    transport = httpx.ASGITransport(app=api.app, root_path="/edge")
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/edge/infer", content=b"x" * 100, headers={"X-API-Token": api_token}
        )
    assert response.status_code == 413


def test_native_timeout_then_busy_response_then_recovers(api_client, api_token, monkeypatch):
    import threading

    import edge.api as api

    engine = api._engine
    release, started = threading.Event(), threading.Event()
    native = engine._run_session
    calls = 0

    def slow_run(blob):
        nonlocal calls
        calls += 1
        started.set()
        assert release.wait(5)
        return native(blob)

    monkeypatch.setattr(engine, "_run_session", slow_run)
    monkeypatch.setattr(engine, "timeout_s", 0.05)
    headers = {"X-API-Token": api_token}
    try:
        response = api_client.post("/infer", files=_png_file(), headers=headers)
        assert response.status_code == 504
        assert started.is_set()
        response = api_client.post("/infer", files=_png_file(), headers=headers)
        assert response.status_code == 429
        assert response.headers["Retry-After"] == "1"
        assert calls == 1
    finally:
        release.set()
    engine._pending.result(timeout=3)
    monkeypatch.setattr(engine, "timeout_s", 5)
    assert api_client.post("/infer", files=_png_file(), headers=headers).status_code == 200
    assert calls == 2
