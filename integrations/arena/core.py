"""InternNav wire validation and capture-time geometry without model or ROS imports."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Observation:
    stamp_ns: int
    frame: str
    x: float
    y: float
    yaw: float
    received_at: float
    rgb: Any = None
    depth: Any = None
    intrinsic: Any = None
    depth_encoding: str = "32FC1"


@dataclass(frozen=True)
class Prediction:
    stop: bool
    waypoints: tuple[tuple[float, float, float], ...]
    diagnostics: dict
    raw: dict


def current_result(token, current_token, released, terminal, observation, now, sim_ns, max_age):
    """Require session ownership and freshness in both wall and simulation clocks."""
    return (
        token == current_token
        and released
        and not terminal
        and 0 <= now - observation.received_at <= max_age
        and 0 <= (sim_ns - observation.stamp_ns) / 1e9 <= max_age
    )


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def _finite_number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _points(value, columns, label):
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{label} must be a nonempty array")
    result = []
    for point in value:
        if not isinstance(point, (list, tuple)) or len(point) != columns:
            raise ValueError(f"{label} requires exactly {columns} columns")
        if not all(_finite_number(number) for number in point):
            raise ValueError(f"{label} requires finite numbers, not booleans or strings")
        result.append(tuple(float(number) for number in point))
    return result


def _trajectory_poses(points):
    """The server already unnormalizes and accumulates XY; only infer missing yaw."""
    previous = points[0]
    yaw = 0.0
    result = []
    for x, y in points:
        dx, dy = x - previous[0], y - previous[1]
        if math.hypot(dx, dy) > 1e-12:
            yaw = math.atan2(dy, dx)
        result.append((x, y, yaw))
        previous = (x, y)
    return tuple(result)


def parse_response(response: dict, request_id: int) -> Prediction:
    """Recognize STOP only in a successful, matching, unambiguous model response."""
    if not isinstance(response, dict):
        raise TypeError("InternNav response must be a JSON object")
    status = response.get("status")
    if status != "internvla_realworld_http_command":
        raise ValueError(f"InternNav service error or invalid status: {response!r}")
    returned_id = response.get("request_id")
    if isinstance(returned_id, bool) or not isinstance(returned_id, int) or returned_id != request_id:
        raise ValueError(f"request_id mismatch: expected {request_id}, got {returned_id!r}")
    trajectory_keys = [key for key in ("output_trajectory", "trajectory") if key in response]
    if bool(trajectory_keys) == ("discrete_action" in response):
        raise ValueError("response must contain exactly one trajectory or discrete_action")
    diagnostics = {key: response[key] for key in ("debug", "output_pixel", "pixel_goal") if key in response}
    if trajectory_keys:
        points = _points(response[trajectory_keys[0]], 2, "trajectory")
        if len(trajectory_keys) == 2:
            alias = _points(response[trajectory_keys[1]], 2, "trajectory")
            if alias != points:
                raise ValueError("output_trajectory and trajectory aliases disagree")
        diagnostics["output_kind"] = "trajectory"
        return Prediction(False, _trajectory_poses(points), diagnostics, response)
    actions = response["discrete_action"]
    if isinstance(actions, int) and not isinstance(actions, bool):
        actions = [actions]
    if not isinstance(actions, list) or not actions:
        raise ValueError("discrete_action must be a nonempty integer sequence")
    if any(isinstance(action, bool) or not isinstance(action, int) for action in actions):
        raise ValueError("discrete_action must contain integers, not booleans or floats")
    diagnostics["output_kind"] = "discrete_action"
    diagnostics["actions"] = list(actions)
    if actions == [0]:
        return Prediction(True, (), diagnostics, response)
    if any(action not in (1, 2, 3) for action in actions):
        raise ValueError(f"unsupported or mixed STOP discrete_action: {actions!r}")
    x, y, yaw = 0.0, 0.0, 0.0
    result = []
    for action in actions:
        if action == 1:
            x += 0.25 * math.cos(yaw)
            y += 0.25 * math.sin(yaw)
        else:
            yaw = wrap_angle(yaw + (1 if action == 2 else -1) * math.pi / 12.0)
        result.append((x, y, yaw))
    return Prediction(False, tuple(result), diagnostics, response)


def path_poses(waypoints, observation: Observation) -> list[tuple[float, float, float]]:
    """Rigidly project cumulative body poses and retain every endpoint, at <=5 cm gaps."""
    if not observation.frame or not all(
        _finite_number(value) for value in (observation.x, observation.y, observation.yaw)
    ):
        raise ValueError("observation requires a fixed frame and finite pose")
    if not waypoints:
        return []
    points = _points(waypoints, 3, "waypoints")
    c, s = math.cos(observation.yaw), math.sin(observation.yaw)
    projected = [
        (observation.x + c * x - s * y, observation.y + s * x + c * y, wrap_angle(observation.yaw + yaw))
        for x, y, yaw in points
    ]
    origin = (observation.x, observation.y, wrap_angle(observation.yaw))
    if all(math.hypot(x - origin[0], y - origin[1]) <= 1e-12 for x, y, _ in projected):
        return [projected[-1]]
    result = [origin]
    for endpoint in projected:
        start = result[-1]
        count = max(1, math.ceil(math.hypot(endpoint[0] - start[0], endpoint[1] - start[1]) / 0.05))
        delta_yaw = wrap_angle(endpoint[2] - start[2])
        for index in range(1, count):
            ratio = index / count
            result.append(
                (
                    start[0] + ratio * (endpoint[0] - start[0]),
                    start[1] + ratio * (endpoint[1] - start[1]),
                    wrap_angle(start[2] + ratio * delta_yaw),
                )
            )
        result.append(endpoint)
    return result
