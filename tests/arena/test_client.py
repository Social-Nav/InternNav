"""ROS callback races exercised without a model, controller or GPU."""

import json
import time
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

rclpy = pytest.importorskip("rclpy")
from action_msgs.msg import GoalStatus  # noqa: E402
from std_msgs.msg import String  # noqa: E402

from integrations.arena.client import InternNavClient, arguments  # noqa: E402
from integrations.arena.core import Observation, Prediction  # noqa: E402


def episode(node, name, ready):
    node.on_episode(String(data=json.dumps(dict(stage="episode", session_id=name, episode=0, ready=ready))))


@pytest.fixture
def client(tmp_path):
    rclpy.init()
    node = InternNavClient(arguments(["--trace-dir", str(tmp_path)])[0])
    episode(node, "one", True)
    yield node
    node.goals.clear()
    node.close()
    rclpy.try_shutdown()


def result(status=GoalStatus.STATUS_SUCCEEDED, code=0):
    future = Future()
    future.set_result(SimpleNamespace(status=status, result=SimpleNamespace(error_code=code, error_msg="")))
    return future


def submit(node):
    acceptance = Future()
    sent = {}

    def send(goal, *, goal_uuid):
        sent.update(goal=goal, uuid=goal_uuid)
        return acceptance

    node.action.send_goal_async = send
    node.request += 1
    node.send_path(dict(request=node.request, prediction=Prediction(False, ((0.75, 0.0, 0.0),), {}, {}),
                        observation=Observation(1, "robot/odom", 0.0, 0.0, 0.0, 0.0)))
    completed = Future()
    cancellations = []

    def cancel():
        cancellations.append(True)
        reply = Future()
        reply.set_result(SimpleNamespace(return_code=0))
        return reply

    handle = SimpleNamespace(accepted=True, goal_id=sent["uuid"], get_result_async=lambda: completed,
                             cancel_goal_async=cancel)
    return acceptance, handle, completed, cancellations, node.goals[bytes(sent["uuid"].uuid).hex()]


@pytest.mark.parametrize("old_finishes_first", [True, False])
def test_preemption_handles_both_callback_orders(client, old_finishes_first):
    accepted, handle, finished, _, old = submit(client)
    accepted.set_result(handle)
    accepted2, handle2, _, _, new = submit(client)
    if old_finishes_first:
        finished.set_result(result(GoalStatus.STATUS_ABORTED).result())
        assert old["uuid"] in client.goals and not client.terminal
    accepted2.set_result(handle2)
    if not old_finishes_first:
        finished.set_result(result(GoalStatus.STATUS_ABORTED).result())
    assert old["uuid"] not in client.goals
    assert client.active_goal == new["uuid"] and not client.terminal


def test_real_old_controller_error_is_not_hidden_by_replacement(client):
    a, h, f, _, _ = submit(client)
    a.set_result(h)
    a2, h2, _, _, _ = submit(client)
    f.set_result(result(GoalStatus.STATUS_ABORTED, 104).result())
    a2.set_result(h2)
    assert client.terminal and client.status == "error"


def test_late_acceptance_after_new_session_is_canceled(client):
    a, h, f, cancellations, goal = submit(client)
    episode(client, "two", False)
    a.set_result(h)
    assert cancellations and goal["uuid"] in client.goals
    f.set_result(result(GoalStatus.STATUS_CANCELED).result())
    assert not client.goals and not client.terminal


def test_stop_waits_for_all_terminal_results(client):
    a, h, f, cancellations, _ = submit(client)
    a.set_result(h)
    client.stop_from_model(4)
    assert cancellations and client.status == "hold" and client.terminal
    f.set_result(result(GoalStatus.STATUS_CANCELED).result())
    client.check_goals(time.monotonic())
    assert client.status == "stop" and not client.goals


def test_local_success_is_not_episode_stop(client):
    a, h, f, _, _ = submit(client)
    a.set_result(h)
    f.set_result(result().result())
    assert not client.terminal and client.active_goal is None


def test_immediate_result_during_acceptance_does_not_leave_ghost_goal(client):
    a, h, f, _, _ = submit(client)
    f.set_result(result().result())
    a.set_result(h)
    assert not client.goals and client.active_goal is None and not client.terminal


def test_rejected_path_cancels_existing_goal(client):
    a, h, _, cancels, _ = submit(client)
    a.set_result(h)
    a2, _, _, _, _ = submit(client)
    a2.set_result(SimpleNamespace(accepted=False))
    assert client.status == "error" and cancels


def test_accept_timeout_keeps_late_goal_record_and_blocks_new_session(client):
    _, _, _, _, goal = submit(client)
    goal["deadline"] = 0
    client.check_goals(time.monotonic())
    assert client.status == "error" and client.goals
    episode(client, "two", False)
    goal["deadline"] = 0
    client.check_goals(time.monotonic())
    assert client.status == "error" and client.terminal


def test_cancel_exception_is_reported_without_recursive_failure(client):
    a, h, _, _, _ = submit(client)
    a.set_result(h)

    def cancel():
        raise RuntimeError("transport failed")

    h.cancel_goal_async = cancel
    client.invalidate("sensor_lost")
    assert client.status == "error" and client.terminal


@pytest.mark.parametrize("old_session,expired", [(True, False), (False, True)])
def test_late_and_expired_stop_cannot_end_episode(client, old_session, expired):
    future = Future()
    future.set_result(dict(status="internvla_realworld_http_command", request_id=1, discrete_action=[0]))
    client.work = dict(token=client.token, request=1, future=future, started=1.0,
                       observation=Observation(1_000_000_000, "odom", 0.0, 0.0, 0.0, 1.0))
    if old_session:
        episode(client, "two", True)
    client.receive_work(4.0 if expired else 1.5, 1_500_000_000)
    assert not client.terminal and client.pending_result is None


def test_instruction_is_volatile_and_new_session_clears_it(client):
    episode(client, "two", False)
    client.on_instruction(String(data="previous instruction"))
    assert not client.instruction
    episode(client, "two", True)
    client.on_instruction(String(data="current instruction"))
    assert client.instruction == "current instruction"
    episode(client, "three", False)
    assert not client.instruction


def test_new_session_drains_http_and_resets_history(client):
    future = Future()
    client.needs_reset = False
    old_token = client.token
    client.work = dict(token=old_token, request=1, future=future, started=time.monotonic(),
                       observation=Observation(1, "odom", 0., 0., 0., time.monotonic()))
    episode(client, "two", False)
    assert client.work["future"] is future and not future.cancelled()
    assert client.needs_reset and client.token != old_token
    future.set_result(dict(status="internvla_realworld_http_command", request_id=1, discrete_action=[0]))
    client.receive_work(time.monotonic(), 1)
    assert client.work is None and not client.terminal and client.pending_result is None


def test_old_http_timeout_latches_across_sessions(client):
    future = Future()
    client.work = dict(token=client.token, request=1, future=future, started=time.monotonic(),
                       observation=Observation(1, "odom", 0., 0., 0., time.monotonic()))
    episode(client, "two", False)
    future.set_exception(TimeoutError("server GPU may still be running"))
    client.receive_work(time.monotonic(), 1)
    assert client.failure_latch == "model_transport_uncertain"
    episode(client, "three", True)
    assert client.terminal and not client.released and client.status == "error"


def test_error_response_with_stop_is_an_error(client):
    future = Future()
    future.set_result(dict(status="internvla_realworld_http_error", request_id=1, discrete_action=[0]))
    client.work = dict(token=client.token, request=1, future=future, started=1.,
                       observation=Observation(1_000_000_000, "odom", 0., 0., 0., 1.))
    client.receive_work(1.1, 1_100_000_000)
    assert client.status == "error" and client.ending != "stop"


@pytest.mark.parametrize("skew,valid", [(0.09, True), (0.11, False)])
def test_rgbd_sync_and_capture_time_body_transform(client, skew, valid):
    import numpy as np
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import CameraInfo
    from builtin_interfaces.msg import Time
    client.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=2_200_000_000))
    odom = Odometry()
    odom.header.frame_id, odom.child_frame_id = "fixed_odom", "body"
    odom.header.stamp = Time(sec=2)
    client.on_odom(odom)
    info = CameraInfo(width=3, height=2, k=[100., 0., 1.5, 0., 100., 1., 0., 0., 1.])
    client.on_camera_info(info)
    rgb = client.bridge.cv2_to_imgmsg(np.zeros((2, 3, 3), dtype=np.uint8), encoding="rgb8")
    rgb.header.stamp = Time(sec=2)
    depth = client.bridge.cv2_to_imgmsg(np.ones((2, 3), dtype=np.float32), encoding="32FC1")
    depth.header.stamp = Time(sec=2, nanosec=round(skew * 1e9))
    client.on_image(rgb)
    client.on_depth(depth)
    transforms = []
    def lookup(parent, child, stamp):
        transforms.append((parent, child, stamp.nanoseconds))
        return SimpleNamespace(transform=SimpleNamespace(
            translation=SimpleNamespace(x=3., y=4.),
            rotation=SimpleNamespace(x=0., y=0., z=0., w=1.)))
    client.tf.lookup_transform = lookup
    assert client.update_observation(time.monotonic(), 2_200_000_000) is valid
    if valid:
        assert transforms == [("fixed_odom", "body", 2_000_000_000)]
        assert (client.observation.x, client.observation.y) == (3., 4.)
        assert client.observation.rgb.size == (3, 2)
        assert client.observation.depth.shape == (2, 3)
        assert client.observation.intrinsic == list(info.k)
    else:
        assert not transforms and client.observation is None


def test_clock_rewind_requires_new_release_and_instruction(client, monkeypatch):
    client.instruction = "old instruction"
    client.sim_last = 10_000_000_000  # current ROS clock is still zero
    monkeypatch.setattr(client, "update_observation", lambda now, sim: True)
    monkeypatch.setattr(client, "check_connection", lambda now: setattr(client, "model_ready", True))
    monkeypatch.setattr(client, "check_controller", lambda now: setattr(client, "controller_active", True))
    client.control_tick()
    assert not client.released and not client.instruction and client.release_at is None
    assert client.work is None and client.status == "ready"


def test_delayed_pre_rewind_sensors_do_not_poison_new_epoch(client):
    from sensor_msgs.msg import Image
    from nav_msgs.msg import Odometry
    from builtin_interfaces.msg import Time
    client.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=1_000_000_000))
    old = Image()
    old.header.stamp = Time(sec=100)
    fresh = Image()
    fresh.header.stamp = Time(sec=1)
    for callback in (client.on_image, client.on_depth):
        callback(old)
        callback(fresh)
    old_odom, fresh_odom = Odometry(), Odometry()
    for message, stamp in ((old_odom, 100), (fresh_odom, 1)):
        message.header.frame_id, message.child_frame_id = "odom", "body"
        message.header.stamp = Time(sec=stamp)
        client.on_odom(message)
    assert client.odom is fresh_odom
    assert [item[0] for item in client.images] == [1_000_000_000]
    assert [item[0] for item in client.depths] == [1_000_000_000]
