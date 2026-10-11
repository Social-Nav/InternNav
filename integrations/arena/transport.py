"""One uncancellable HTTP inference at a time, independent of ROS callbacks."""

from __future__ import annotations

import concurrent.futures
import contextlib
import io
import json
import math
import threading
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import requests
from PIL import Image

from .core import Observation


class UncertainInference(RuntimeError):
    """The server might still be computing; this transport cannot safely reset it."""


def encode_observation(observation: Observation):
    """Preserve the deployed server's JPEG + uint16(10000 * metres) PNG contract."""
    if isinstance(observation.rgb, Image.Image):
        rgb = observation.rgb.convert("RGB")
    else:
        pixels = np.asarray(observation.rgb)
        if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3:
            raise ValueError("RGB must be a uint8 HxWx3 array or PIL image")
        rgb = Image.fromarray(pixels, mode="RGB")
    depth = np.asarray(observation.depth)
    if depth.ndim != 2 or depth.shape != (rgb.height, rgb.width):
        raise ValueError("aligned depth must match RGB height and width")
    if observation.depth_encoding == "16UC1":
        if depth.dtype != np.uint16:
            raise ValueError("16UC1 depth must have uint16 samples")
        metres = depth.astype(np.float64) / 1000.0
    elif observation.depth_encoding == "32FC1":
        if depth.dtype.kind != "f":
            raise ValueError("32FC1 depth must have floating point samples")
        metres = depth.astype(np.float64)
    else:
        raise ValueError(f"unsupported depth encoding: {observation.depth_encoding!r}")
    metres[~np.isfinite(metres)] = 0.0
    np.maximum(metres, 0.0, out=metres)
    encoded_depth = np.clip(metres * 10000.0, 0.0, 65535.0).astype(np.uint16)
    intrinsic = np.asarray(observation.intrinsic, dtype=np.float64)
    if intrinsic.shape == (9,):
        intrinsic = intrinsic.reshape(3, 3)
    if (
        intrinsic.shape != (3, 3)
        or not np.isfinite(intrinsic).all()
        or intrinsic[0, 0] <= 0
        or intrinsic[1, 1] <= 0
        or not np.allclose(intrinsic[2], [0, 0, 1])
    ):
        raise ValueError("intrinsic must be a finite 3x3 camera matrix with positive focal lengths")
    if not all(math.isfinite(value) for value in (observation.x, observation.y, observation.yaw)):
        raise ValueError("observation pose must be finite")
    rgb_bytes, depth_bytes = io.BytesIO(), io.BytesIO()
    rgb.save(rgb_bytes, format="JPEG")
    Image.fromarray(encoded_depth).save(depth_bytes, format="PNG")
    c, s = math.cos(observation.yaw), math.sin(observation.yaw)
    pose = [[c, -s, 0.0, observation.x], [s, c, 0.0, observation.y], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    return rgb_bytes.getvalue(), depth_bytes.getvalue(), intrinsic.tolist(), pose


class InternNavTransport:
    """Never overlap requests or turn a client timeout into permission for a reset.

    Invalidating an episode does not cancel its running HTTP request. The caller
    discards the eventual response by session token and only then starts a fresh
    reset. A timeout or uncertain transport failure permanently closes this
    instance to inference, including after a new Arena session.
    """

    def __init__(self, server_url="http://127.0.0.1:5801", timeout=10.0, health_timeout=3.0):
        parsed = urlsplit(server_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.query or parsed.fragment:
            raise ValueError("server_url must be an http(s) base URL or /eval_dual URL")
        base_path = parsed.path.rstrip("/")
        base_path = base_path.removesuffix("/eval_dual")
        self.server_url = urlunsplit((parsed.scheme, parsed.netloc, base_path, "", ""))
        for name, value in (("timeout", timeout), ("health_timeout", health_timeout)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        self.timeout = float(timeout)
        self.health_timeout = float(health_timeout)
        self._lock = threading.Lock()
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="internnav-http")
        self._pending = None
        self._closed = False
        self._poison_reason = ""

    @property
    def busy(self):
        with self._lock:
            return self._pending is not None and not self._pending.done()

    @property
    def poisoned(self):
        with self._lock:
            return bool(self._poison_reason)

    @property
    def poison_reason(self):
        with self._lock:
            return self._poison_reason

    @staticmethod
    def _failed(message):
        future = concurrent.futures.Future()
        future.set_exception(RuntimeError(message))
        return future

    def _submit(self, operation, *args):
        with self._lock:
            if self._closed:
                return self._failed("InternNav transport is closed")
            if self._poison_reason:
                return self._failed(f"InternNav transport is permanently blocked: {self._poison_reason}")
            if self._pending is not None and not self._pending.done():
                return self._failed("InternNav allows only one in-flight HTTP request")
            future = self._executor.submit(operation, *args)
            self._pending = future

        def finished(completed):
            with self._lock:
                if self._pending is completed:
                    self._pending = None

        future.add_done_callback(finished)
        return future

    def health(self):
        """Read health without mutating model history; failed checks may be retried."""
        return self._submit(self._health)

    def _health(self):
        response = requests.get(self.server_url + "/health", timeout=self.health_timeout)
        response.raise_for_status()
        value = response.json()
        if (
            not isinstance(value, dict)
            or value.get("status") != "ready"
            or value.get("service") != "internvla_n1_realworld_http"
        ):
            raise ValueError(f"InternNav health is not ready: {value!r}")
        return value

    def infer(self, observation, instruction, reset, request_id):
        return self._submit(self._infer, observation, instruction, reset, request_id)

    def _infer(self, observation, instruction, reset, request_id):
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("instruction must be nonempty")
        if not isinstance(reset, bool):
            raise TypeError("reset must be a boolean")
        if isinstance(request_id, bool) or not isinstance(request_id, int):
            raise TypeError("request_id must be an integer")
        # Validation/encoding failure occurs before sending; it cannot poison server state.
        rgb, depth, intrinsic, pose = encode_observation(observation)
        data = {
            "reset": reset,
            "request_id": request_id,
            "instruction": instruction,
            "camera_pose": pose,
            "intrinsic": intrinsic,
            "look_down": False,
        }
        files = {"image": ("rgb_image", rgb, "image/jpeg"), "depth": ("depth_image", depth, "image/png")}
        try:
            response = requests.post(
                self.server_url + "/eval_dual",
                files=files,
                data={"json": json.dumps(data, allow_nan=False)},
                timeout=self.timeout,
            )
            value = response.json()
            if not isinstance(value, dict):
                raise TypeError("InternNav inference response must be a JSON object")
            # Keep the server's error object (including [0]) for raw diagnostic logging.
            if response.status_code >= 400 and value.get("status") != "internvla_realworld_http_error":
                response.raise_for_status()
            return value
        except Exception as exc:
            reason = f"inference completion is uncertain: {type(exc).__name__}: {exc}"
            with self._lock:
                self._poison_reason = reason
            raise UncertainInference(reason) from exc

    def invalidate(self):
        """Keep the existing future running and busy until the HTTP operation returns."""
        with self._lock:
            return self._pending

    abort = invalidate

    def close(self):
        """Stop submissions and let the sole request finish or reach its HTTP timeout."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pending = self._pending
        if pending is not None:
            # The caller already consumes request exceptions; close only waits for drain.
            with contextlib.suppress(Exception):
                pending.result(timeout=max(self.timeout, self.health_timeout) + 1.0)
        self._executor.shutdown(wait=False, cancel_futures=False)
