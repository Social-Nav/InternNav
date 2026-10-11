"""Verify wire encoding and HTTP drain/timeout safety without a model service."""

import io
import json
import math
import threading
import time

import numpy as np
import pytest
import requests
from integrations.arena.core import Observation
from integrations.arena.transport import (
    InternNavTransport,
    UncertainInference,
    encode_observation,
)
from PIL import Image


def observation(**fields):
    values = {
        "stamp_ns": 1,
        "frame": "odom",
        "x": 1.0,
        "y": 2.0,
        "yaw": math.pi / 2,
        "received_at": 1.0,
        "rgb": np.zeros((2, 3, 3), dtype=np.uint8),
        "depth": np.array([[0, 1, 2], [math.nan, -1, math.inf]], dtype=np.float32),
        "intrinsic": [[100.0, 0, 1.5], [0, 100.0, 1.0], [0, 0, 1]],
    }
    return Observation(**(values | fields))


class Response:
    def __init__(self, payload, status_code=200):
        self.payload = payload
        self.status_code = status_code

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


def command(request_id=1):
    return {
        "status": "internvla_realworld_http_command",
        "request_id": request_id,
        "output_trajectory": [[0, 0], [0.25, 0]],
    }


HEALTH = {"status": "ready", "service": "internvla_n1_realworld_http"}


def test_encoder_preserves_units_invalid_depth_rule_and_body_pose():
    rgb, depth, intrinsic, pose = encode_observation(observation())
    assert Image.open(io.BytesIO(rgb)).size == (3, 2)
    decoded = np.asarray(Image.open(io.BytesIO(depth)))
    np.testing.assert_array_equal(decoded, [[0, 10000, 20000], [0, 0, 0]])
    assert intrinsic == observation().intrinsic
    np.testing.assert_allclose(pose, [[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 0], [0, 0, 0, 1]], atol=1e-12)


def test_millimetre_depth_is_scaled_once_and_clipped_to_existing_wire_range():
    pixels = np.array([[0, 1000, 2500], [65535, 1, 7]], dtype=np.uint16)
    _, encoded, _, _ = encode_observation(observation(depth=pixels, depth_encoding="16UC1"))
    np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(encoded))), [[0, 10000, 25000], [65535, 10, 70]])
    np.testing.assert_array_equal(pixels, [[0, 1000, 2500], [65535, 1, 7]])


@pytest.mark.parametrize(
    "fields",
    [
        {"depth": np.zeros((2, 2), dtype=np.float32)},
        {"depth_encoding": "rgb8"},
        {"depth_encoding": "16UC1"},
        {"depth": np.zeros((2, 3), dtype=np.uint16)},
        {"rgb": np.zeros((2, 3, 3), dtype=np.float32)},
        {"intrinsic": [[0, 0, 0]]},
        {"intrinsic": [[-1, 0, 1], [0, 1, 1], [0, 0, 1]]},
        {"x": math.nan},
    ],
)
def test_encoder_rejects_invalid_inputs(fields):
    with pytest.raises(ValueError):
        encode_observation(observation(**fields))


def test_health_only_reads_and_inference_preserves_multipart_contract(monkeypatch):
    calls = []

    def get(url, **kwargs):
        calls.append(("GET", url, kwargs))
        return Response(HEALTH)

    def post(url, **kwargs):
        calls.append(("POST", url, kwargs))
        return Response(command(42))

    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(requests, "post", post)
    transport = InternNavTransport("http://localhost:5801/eval_dual", timeout=9)
    try:
        assert transport.health().result(1) == HEALTH
        assert transport.infer(observation(), "Walk forward.", True, 42).result(1) == command(42)
        assert calls[0][:2] == ("GET", "http://localhost:5801/health")
        assert calls[1][:2] == ("POST", "http://localhost:5801/eval_dual")
        kwargs = calls[1][2]
        assert kwargs["timeout"] == 9
        payload = json.loads(kwargs["data"]["json"])
        assert payload["reset"] is True and payload["look_down"] is False
        assert payload["request_id"] == 42 and payload["instruction"] == "Walk forward."
        assert set(payload) == {"reset", "look_down", "request_id", "instruction", "camera_pose", "intrinsic"}
        assert kwargs["files"]["image"][2] == "image/jpeg"
        assert kwargs["files"]["depth"][2] == "image/png"
    finally:
        transport.close()


def test_invalidation_does_not_cancel_and_blocks_reset_until_old_http_returns(monkeypatch):
    entered, finish = threading.Event(), threading.Event()
    requests_seen = []

    def post(url, **kwargs):
        payload = json.loads(kwargs["data"]["json"])
        requests_seen.append(payload)
        if payload["request_id"] == 1:
            entered.set()
            assert finish.wait(2)
        return Response(command(payload["request_id"]))

    monkeypatch.setattr(requests, "post", post)
    transport = InternNavTransport()
    try:
        future = transport.infer(observation(), "first", True, 1)
        assert entered.wait(1) and transport.busy
        assert transport.invalidate() is future
        assert not future.cancelled() and not future.done()
        assert transport.abort() is future
        with pytest.raises(RuntimeError, match="one in-flight"):
            transport.infer(observation(), "new session", True, 2).result(1)
        with pytest.raises(RuntimeError, match="one in-flight"):
            transport.health().result(1)
        assert len(requests_seen) == 1
        finish.set()
        assert future.result(1)["request_id"] == 1
        assert transport.infer(observation(), "new session", True, 2).result(1)["request_id"] == 2
        assert len(requests_seen) == 2
    finally:
        finish.set()
        transport.close()


@pytest.mark.parametrize("error", [requests.Timeout("late"), requests.ConnectionError("dropped")])
def test_uncertain_inference_permanently_blocks_new_sessions(monkeypatch, error):
    def post(*args, **kwargs):
        raise error

    monkeypatch.setattr(requests, "post", post)
    transport = InternNavTransport()
    try:
        with pytest.raises(UncertainInference, match="uncertain"):
            transport.infer(observation(), "first", True, 1).result(1)
        assert transport.poisoned and "uncertain" in transport.poison_reason
        transport.invalidate()
        with pytest.raises(RuntimeError, match="permanently blocked"):
            transport.infer(observation(), "new session", True, 2).result(1)
        with pytest.raises(RuntimeError, match="permanently blocked"):
            transport.health().result(1)
    finally:
        transport.close()


def test_health_failure_is_retryable_and_does_not_poison_model_state(monkeypatch):
    def bad_health(*args, **kwargs):
        raise requests.Timeout("not ready")

    monkeypatch.setattr(requests, "get", bad_health)
    transport = InternNavTransport()
    try:
        with pytest.raises(requests.Timeout):
            transport.health().result(1)
        assert not transport.poisoned
        monkeypatch.setattr(requests, "get", lambda *a, **k: Response(HEALTH))
        assert transport.health().result(1)["status"] == "ready"
    finally:
        transport.close()


def test_health_rejects_a_different_service(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *a, **k: Response({"status": "ready", "service": "other"}))
    transport = InternNavTransport()
    try:
        with pytest.raises(ValueError, match="not ready"):
            transport.health().result(1)
        assert not transport.poisoned
    finally:
        transport.close()


def test_server_error_with_stop_is_preserved_for_diagnostics(monkeypatch):
    value = {
        "status": "internvla_realworld_http_error",
        "request_id": 1,
        "discrete_action": [0],
        "debug": {"error": "model failed"},
    }
    monkeypatch.setattr(requests, "post", lambda *a, **k: Response(value, 400))
    transport = InternNavTransport()
    try:
        assert transport.infer(observation(), "first", True, 1).result(1) is value
        assert not transport.poisoned
    finally:
        transport.close()


def test_close_waits_for_request_without_interrupting_it(monkeypatch):
    entered, finish, closed = threading.Event(), threading.Event(), threading.Event()

    def post(*args, **kwargs):
        entered.set()
        assert finish.wait(2)
        return Response(command())

    monkeypatch.setattr(requests, "post", post)
    transport = InternNavTransport()
    future = transport.infer(observation(), "first", True, 1)
    assert entered.wait(1)

    def close():
        transport.close()
        closed.set()

    thread = threading.Thread(target=close)
    thread.start()
    try:
        assert not closed.wait(0.05)
        assert not future.cancelled()
        finish.set()
        assert closed.wait(1)
        assert future.result(1) == command()
        with pytest.raises(RuntimeError, match="closed"):
            transport.infer(observation(), "new", True, 2).result(1)
    finally:
        finish.set()
        thread.join(2)


def test_slow_inference_does_not_block_caller_clock(monkeypatch):
    def post(*args, **kwargs):
        time.sleep(0.12)
        return Response(command())

    monkeypatch.setattr(requests, "post", post)
    transport = InternNavTransport()
    try:
        before = time.monotonic()
        future = transport.infer(observation(), "first", True, 1)
        ticks = 0
        while not future.done():
            ticks += 1
            time.sleep(0.01)
        assert ticks >= 5 and time.monotonic() - before >= 0.1
        assert future.result() == command()
    finally:
        transport.close()
