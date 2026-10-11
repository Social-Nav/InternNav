"""Protocol, units, geometry, and stale-session rules without ROS or GPU dependencies."""

import itertools
import math

import pytest
from integrations.arena.core import (
    Observation,
    current_result,
    parse_response,
    path_poses,
)


def response(**fields):
    return {"status": "internvla_realworld_http_command", "request_id": 7, **fields}


def observation(**fields):
    values = {"stamp_ns": 1_000_000_000, "frame": "odom", "x": 3.0, "y": 4.0, "yaw": math.pi / 2, "received_at": 1.0}
    return Observation(**(values | fields))


def test_cumulative_trajectory_preserves_all_vertices_and_is_not_scaled_again():
    points = [[0, 0], [0.01, 0], [0.02, 0], [0.03, 0], [0.25, 0], [0.5, 0.2]]
    raw = response(output_trajectory=points, trajectory=points, output_pixel=[3, 4])
    prediction = parse_response(raw, 7)
    assert not prediction.stop
    assert len(prediction.waypoints) == len(points)
    assert prediction.waypoints[-1][:2] == (0.5, 0.2)
    assert prediction.waypoints[-1][2] == pytest.approx(math.atan2(0.2, 0.25))
    poses = path_poses(prediction.waypoints, observation())
    assert poses[-1][:2] == pytest.approx((2.8, 4.5))
    assert all(math.hypot(b[0] - a[0], b[1] - a[1]) <= 0.05 + 1e-12 for a, b in itertools.pairwise(poses))
    for x, y in points:
        assert any(pose[:2] == pytest.approx((3 - y, 4 + x)) for pose in poses)
    assert prediction.raw is raw
    assert prediction.diagnostics["output_pixel"] == [3, 4]


def test_duplicate_endpoint_keeps_last_nonzero_tangent():
    prediction = parse_response(response(trajectory=[[0, 0], [0.2, 0], [0.2, 0.2], [0.2, 0.2]]), 7)
    assert prediction.waypoints[-1][2] == pytest.approx(math.pi / 2)


def test_stationary_non_origin_trajectory_does_not_invent_heading_from_origin():
    prediction = parse_response(response(trajectory=[[0.1, 0.1], [0.1, 0.1]]), 7)
    assert all(pose[2] == 0.0 for pose in prediction.waypoints)
    assert path_poses(prediction.waypoints, observation())[-1][2] == pytest.approx(math.pi / 2)


@pytest.mark.parametrize("value", [[[0.01, 0]], [[0, 0], [0, 0]]])
def test_short_and_stationary_trajectories_are_valid_not_stop(value):
    prediction = parse_response(response(trajectory=value), 7)
    assert not prediction.stop
    poses = path_poses(prediction.waypoints, observation())
    assert poses[-1][2] == pytest.approx(math.pi / 2)


@pytest.mark.parametrize("action,expected", [(1, (0.25, 0, 0)), (2, (0, 0, math.pi / 12)), (3, (0, 0, -math.pi / 12))])
def test_discrete_units_and_directions(action, expected):
    assert parse_response(response(discrete_action=[action]), 7).waypoints[-1] == pytest.approx(expected)


def test_discrete_sequence_is_composed_in_order_and_retains_intermediate_poses():
    prediction = parse_response(response(discrete_action=[2, 2, 1, 3, 1]), 7)
    assert len(prediction.waypoints) == 5
    x = 0.25 * (math.cos(math.pi / 6) + math.cos(math.pi / 12))
    y = 0.25 * (math.sin(math.pi / 6) + math.sin(math.pi / 12))
    assert prediction.waypoints[-1] == pytest.approx((x, y, math.pi / 12))


def test_pure_rotation_is_single_terminal_pose():
    prediction = parse_response(response(discrete_action=[2, 2, 2]), 7)
    assert path_poses(prediction.waypoints, observation()) == [pytest.approx((3, 4, 3 * math.pi / 4))]


@pytest.mark.parametrize("stop", [0, [0]])
def test_stop_must_be_successful_explicit_response(stop):
    raw = response(discrete_action=stop)
    prediction = parse_response(raw, 7)
    assert prediction.stop and prediction.waypoints == ()
    raw["status"] = "internvla_realworld_http_error"
    with pytest.raises(ValueError, match="service error"):
        parse_response(raw, 7)


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"trajectory": []},
        {"trajectory": None},
        {"trajectory": [[1, 2, 3]]},
        {"trajectory": [[True, 0]]},
        {"trajectory": [["0", 0]]},
        {"trajectory": [[math.nan, 0]]},
        {"trajectory": [[math.inf, 0]]},
        {"trajectory": [[1, 0]], "output_trajectory": [[2, 0]]},
        {"trajectory": [[1, 0]], "discrete_action": [1]},
        {"trajectory": [[1, 0]], "discrete_action": [0]},
        {"discrete_action": []},
        {"discrete_action": [0, 1]},
        {"discrete_action": [1, 0]},
        {"discrete_action": [5]},
        {"discrete_action": [9]},
        {"discrete_action": [True]},
        {"discrete_action": True},
        {"discrete_action": [1.0]},
        {"discrete_action": ["1"]},
        {"output_pixel": [0, 0]},
    ],
)
def test_rejects_ambiguous_unsupported_or_malformed_outputs(fields):
    with pytest.raises(ValueError):
        parse_response(response(**fields), 7)


@pytest.mark.parametrize("request_id", [True, 7.0, "7", 6, None])
def test_request_identity_is_strict(request_id):
    raw = response(discrete_action=[0])
    raw["request_id"] = request_id
    with pytest.raises(ValueError, match="request_id"):
        parse_response(raw, 7)


@pytest.mark.parametrize(
    "token,released,terminal,wall,sim",
    [
        ("old", True, False, 2, 2_000_000_000),
        ("new", False, False, 2, 2_000_000_000),
        ("new", True, True, 2, 2_000_000_000),
        ("new", True, False, 3.1, 2_000_000_000),
        ("new", True, False, 2, 3_100_000_000),
        ("new", True, False, 0.5, 2_000_000_000),
        ("new", True, False, 2, 500_000_000),
    ],
)
def test_old_session_and_expired_observation_reject_paths_and_stop(token, released, terminal, wall, sim):
    assert not current_result(token, "new", released, terminal, observation(), wall, sim, 2.0)


def test_current_result_accepts_current_session_and_fresh_observation():
    assert current_result("new", "new", True, False, observation(), 2, 2_000_000_000, 2)


def test_path_uses_short_yaw_arc_and_retains_end_orientation():
    poses = path_poses([(0.2, 0, 0.04)], observation(yaw=math.pi - 0.01))
    assert all(abs(pose[2]) > 3 for pose in poses)
    assert poses[-1][2] == pytest.approx(-math.pi + 0.03)


@pytest.mark.parametrize("fields", [{"frame": ""}, {"x": math.nan}, {"yaw": math.inf}])
def test_path_rejects_invalid_capture_pose(fields):
    with pytest.raises(ValueError):
        path_poses([(0.1, 0, 0)], observation(**fields))
