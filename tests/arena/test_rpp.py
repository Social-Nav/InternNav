"""Opt-in InternNav HTTP client against Arena's actual Jazzy RPP chain.

Only the HTTP model, RGBD camera and kinematic odometry are simulated. Run with
INTERNNAV_RUN_RPP_TESTS=1 in a sourced Arena environment and a dedicated ROS
domain >= 70 (the launcher defaults to 97), never in the benchmark domain.
"""

import asyncio
import io
import json
import math
import os
import signal
import subprocess
import time

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("INTERNNAV_RUN_RPP_TESTS") != "1",
    reason="requires sourced Arena/Jazzy and an isolated ROS domain",
)


def test_native_rpp_rgbd_streaming_actions_heartbeat_hold_and_http_drain(tmp_path):
    assert int(os.environ["ROS_DOMAIN_ID"]) >= 70, "Never run in the benchmark domain"

    import numpy as np
    import rclpy
    from action_msgs.msg import GoalStatus, GoalStatusArray
    from aiohttp import web
    from arena_vln_models.lifecycle import WaypointLifecycle
    from geometry_msgs.msg import TransformStamped, Twist
    from nav_msgs.msg import Odometry
    from PIL import Image as PILImage
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import CameraInfo, Image
    from std_msgs.msg import String
    from tf2_ros import TransformBroadcaster

    from integrations.arena.client import InternNavClient, arguments

    namespace = "/internnav_test"
    task_namespace = "/internnav_test_task"
    state = {
        "x": 0.0, "y": 0.0, "yaw": 0.0, "sim": 10.0,
        "cmd": Twist(), "images": True, "count": 0,
    }
    scenario = {"mode": "idle", "requests": 0, "origin": (0.0, 0.0, 0.0)}
    requests = []
    server_errors = []
    heartbeats = []
    goal_states = {}
    success_poses = {}
    stops = []
    active_requests = 0
    max_active_requests = 0
    response_gate = None
    client = plant = lifecycle = proc = None
    log_path = tmp_path / "rpp.log"

    def distance():
        x, y, _ = scenario["origin"]
        return math.hypot(state["x"] - x, state["y"] - y)

    def yaw_change():
        return state["yaw"] - scenario["origin"][2]

    def configure(mode, **options):
        scenario.clear()
        scenario.update(
            mode=mode, requests=0,
            origin=(state["x"], state["y"], state["yaw"]), **options,
        )
        response_gate.clear()

    async def response(payload):
        # Capture the scenario before waiting: an old HTTP inference continues
        # even after the robot switches to a new episode.
        mode = scenario["mode"]
        scenario["requests"] += 1
        number = scenario["requests"]
        options = dict(scenario)
        record = {
            "mode": mode, "number": number, "at": time.monotonic(),
            "payload": payload,
        }
        requests.append(record)
        assert payload["instruction"] == "test instruction"
        assert payload["look_down"] is False
        pose = np.asarray(payload["camera_pose"], dtype=float)
        assert pose.shape == (4, 4)
        assert pose[3].tolist() == [0.0, 0.0, 0.0, 1.0]
        # A planar body pose must not accidentally contain the optical-frame
        # axes. The dynamic translation also proves this is not an identity pose.
        assert pose[2].tolist() == [0.0, 0.0, 1.0, 0.0]
        assert np.asarray(payload["intrinsic"]).tolist() == [
            [80.0, 0.0, 8.0], [0.0, 80.0, 8.0], [0.0, 0.0, 1.0],
        ]
        result = {
            "status": "internvla_realworld_http_command",
            "request_id": payload["request_id"],
        }
        points = [[0.0, 0.0], [0.5, 0.0], [1.5, 0.0]]
        action = None
        stop = False
        if mode == "forward":
            if number == 1:
                await asyncio.sleep(2.7)  # Longer than Arena's heartbeat timeout.
            stop = number >= 4 and distance() > 0.35
        elif mode in ("left", "right"):
            sign = 1.0 if mode == "left" else -1.0
            points = [[0.0, 0.0], [0.3, sign * 0.03],
                      [0.7, sign * 0.16], [1.1, sign * 0.35]]
            stop = number >= 4 and distance() > 0.15 and sign * yaw_change() > 0.2
        elif mode == "one_path":
            points = options.get("points")
            action = options.get("actions")
            if number > 1:
                # Local FollowPath success must not end the Arena episode.
                await response_gate.wait()
                stop = True
        elif mode == "stale_stop":
            points = [[0.0, 0.0], [0.12, 0.0]]
            if number == 1:
                await asyncio.sleep(0.8)
                stop = True
            elif number > 2:
                await response_gate.wait()
                stop = True
        elif mode == "late_stop":
            await asyncio.sleep(1.5)
            stop = True
        elif mode == "protocol_error":
            points = []  # Empty success trajectories are not a STOP command.
        elif mode == "server_error":
            # The real legacy server includes [0] in error responses; it must
            # remain an error rather than being interpreted as model STOP.
            result.update(
                status="internvla_realworld_http_error", discrete_action=[0],
                debug={"stage": "inference", "error": "controlled server failure"},
            )
        elif mode != "hold":
            raise AssertionError(f"Unexpected mock inference mode: {mode}")
        if mode != "server_error":
            if stop:
                result["discrete_action"] = [0]
                stops.append({"mode": mode, "velocity": (
                    state["cmd"].linear.x, state["cmd"].angular.z)})
            elif action is not None:
                result["discrete_action"] = action
            else:
                result.update(output_trajectory=points, trajectory=points)
        record["ended"] = time.monotonic()
        return result

    async def health(_request):
        return web.json_response({"status": "ready", "service": "internvla_n1_realworld_http"})

    async def infer(request):
        nonlocal active_requests, max_active_requests
        active_requests += 1
        max_active_requests = max(max_active_requests, active_requests)
        try:
            parts = {}
            reader = await request.multipart()
            async for part in reader:
                parts[part.name] = bytes(await part.read())
            assert set(parts) == {"image", "depth", "json"}
            assert parts["image"].startswith(b"\xff\xd8")
            assert PILImage.open(io.BytesIO(parts["image"])).size == (16, 16)
            depth_image = PILImage.open(io.BytesIO(parts["depth"]))
            assert depth_image.format == "PNG" and depth_image.size == (16, 16)
            assert np.all(np.asarray(depth_image) == 12500), "Depth must encode meters times 10000"
            return web.json_response(await response(json.loads(parts["json"])))
        except Exception as exc:
            server_errors.append(repr(exc))
            raise
        finally:
            active_requests -= 1

    def native_status(message):
        for status in message.status_list:
            goal_id = bytes(status.goal_info.goal_id.uuid).hex()
            goal_states[goal_id] = status.status
            if status.status == GoalStatus.STATUS_SUCCEEDED:
                success_poses.setdefault(goal_id, (state["x"], state["y"], state["yaw"]))

    def publish_release(session, released):
        ready.publish(String(data=json.dumps({
            "stage": "episode", "session_id": session, "episode": 0, "ready": released,
        })))

    async def pump():
        last = time.monotonic()
        while True:
            assert proc.poll() is None, log_path.read_text()[-6000:]
            now = time.monotonic()
            dt = min(0.1, now - last)
            last = now
            state["sim"] += dt
            speed = 0.5 * state["cmd"].linear.x
            state["x"] += dt * speed * math.cos(state["yaw"])
            state["y"] += dt * speed * math.sin(state["yaw"])
            state["yaw"] += dt * state["cmd"].angular.z
            message = Odometry()
            message.header.stamp.sec, message.header.stamp.nanosec = divmod(
                int(state["sim"] * 1e9), 10**9,
            )
            message.header.frame_id = "internnav/odom"
            message.child_frame_id = "internnav/base_footprint"
            message.pose.pose.position.x = state["x"]
            message.pose.pose.position.y = state["y"]
            message.pose.pose.orientation.z = math.sin(state["yaw"] / 2)
            message.pose.pose.orientation.w = math.cos(state["yaw"] / 2)
            message.twist.twist.linear.x = speed
            message.twist.twist.angular.z = state["cmd"].angular.z
            clock.publish(Clock(clock=message.header.stamp))
            odom.publish(message)
            transform = TransformStamped(header=message.header, child_frame_id=message.child_frame_id)
            transform.transform.translation.x = state["x"]
            transform.transform.translation.y = state["y"]
            transform.transform.rotation = message.pose.pose.orientation
            broadcaster.sendTransform(transform)
            state["count"] += 1
            if state["images"] and state["count"] % 5 == 0:
                # All three messages use one capture timestamp. The mock model
                # checks that neither resolution nor camera intrinsics changed.
                rgb.publish(Image(
                    header=message.header, height=16, width=16, encoding="rgb8",
                    step=48, data=bytes([100]) * 768,
                ))
                depth.publish(Image(
                    header=message.header, height=16, width=16, encoding="32FC1",
                    step=64, data=np.full((16, 16), 1.25, dtype="<f4").tobytes(),
                ))
                camera.publish(CameraInfo(
                    header=message.header, height=16, width=16,
                    k=[80.0, 0.0, 8.0, 0.0, 80.0, 8.0, 0.0, 0.0, 1.0],
                ))
            for _ in range(10):
                rclpy.spin_once(plant, timeout_sec=0.0)
                rclpy.spin_once(client, timeout_sec=0.0)
            await asyncio.sleep(0.005)

    async def until(condition, timeout=20.0):
        deadline = time.monotonic() + timeout
        while not condition():
            assert time.monotonic() < deadline, (
                f"scenario={scenario}, state={state}, server_errors={server_errors}\n"
                + client.trace_path.read_text()[-8000:]
                + "\nNav2:\n" + log_path.read_text()[-5000:]
            )
            await asyncio.sleep(0.02)

    async def start(session):
        count_before = len(requests)
        await lifecycle.begin(session, 0)
        publish_release(session, False)
        await until(lambda: lifecycle.session.ready(time.monotonic()))
        assert not client.released and not client.goals
        assert not lifecycle.active_goals, "A ready client must not send a goal before release"
        assert len(requests) == count_before, "Health readiness must not perform inference"
        await lifecycle.activate()
        lifecycle.session.released = True
        publish_release(session, True)
        await until(lambda: client.released)
        instruction.publish(String(data="test instruction"))

    async def finish(expected="stop"):
        await until(lambda: lifecycle.session.terminal)
        assert lifecycle.session.status == expected, client.trace_path.read_text()
        assert await lifecycle.poll() == f"model_{expected}"
        await until(lambda: not client.goals)
        assert not lifecycle.active_goals
        assert abs(state["cmd"].linear.x) < 1e-5
        assert abs(state["cmd"].angular.z) < 1e-5

    async def await_path_success(previous_goals):
        await until(lambda: any(
            status == GoalStatus.STATUS_SUCCEEDED
            for goal_id, status in goal_states.items() if goal_id not in previous_goals
        ))
        assert not lifecycle.session.terminal, "Local path success must not declare model STOP"
        assert lifecycle.session.status in ("running", "ready")
        return next(pose for goal_id, pose in success_poses.items()
                    if goal_id not in previous_goals)

    async def one_path(session, **options):
        configure("one_path", **options)
        previous_goals = set(goal_states)
        request_index = len(requests)
        await start(session)
        completed_pose = await await_path_success(previous_goals)
        response_gate.set()
        await finish()
        assert requests[request_index]["payload"]["reset"] is True
        assert all(not item["payload"]["reset"] for item in requests[request_index + 1:])
        return completed_pose

    async def exercise():
        pumping = asyncio.create_task(pump())
        try:
            for mode in ("forward", "left", "right"):
                configure(mode)
                previous_goals = set(goal_states)
                request_index = len(requests)
                await start(mode)
                await finish()
                statuses = [value for key, value in goal_states.items() if key not in previous_goals]
                assert len(statuses) >= 4
                assert any(status in (GoalStatus.STATUS_ABORTED, GoalStatus.STATUS_CANCELED)
                           for status in statuses[:-1]), "No native moving path was replaced"
                assert all(status in (GoalStatus.STATUS_SUCCEEDED, GoalStatus.STATUS_ABORTED,
                                      GoalStatus.STATUS_CANCELED) for status in statuses)
                assert distance() > (0.35 if mode == "forward" else 0.15)
                if mode != "forward":
                    assert (1 if mode == "left" else -1) * yaw_change() > 0.2
                velocity = next(stop["velocity"] for stop in stops if stop["mode"] == mode)
                assert max(map(abs, velocity)) > 0.02, "STOP did not cancel a moving path"
                assert requests[request_index]["payload"]["reset"] is True
                assert all(not item["payload"]["reset"] for item in requests[request_index + 1:])

            gaps = [later[0] - earlier[0] for earlier, later in zip(heartbeats, heartbeats[1:])]
            assert gaps and max(gaps) < 2.5, "Slow HTTP inference blocked the wall-clock heartbeat"
            assert plant.count_publishers(namespace + "/cmd_vel") == 1
            assert plant.get_publishers_info_by_topic(namespace + "/cmd_vel")[0].node_name == "velocity_smoother"

            before = (state["x"], state["y"])
            await one_path("short", points=[[0.0, 0.0], [0.12, 0.0]])
            assert math.hypot(state["x"] - before[0], state["y"] - before[1]) > 0.08
            before = (state["x"], state["y"], state["yaw"])
            await one_path("same_position", points=[[0.0, 0.0], [0.0, 0.0]])
            assert (state["x"], state["y"], state["yaw"]) == pytest.approx(before, abs=0.03)

            before = (state["x"], state["y"], state["yaw"])
            completed = await one_path("discrete_forward", actions=[1])
            actual_distance = math.hypot(completed[0] - before[0], completed[1] - before[1])
            assert actual_distance == pytest.approx(0.25, abs=0.05)
            for action, angle in ((2, math.pi / 12), (3, -math.pi / 12)):
                before = (state["x"], state["y"], state["yaw"])
                completed = await one_path(f"discrete_rotate_{action}", actions=[action])
                assert math.hypot(state["x"] - before[0], state["y"] - before[1]) < 0.02
                assert completed[2] - before[2] == pytest.approx(angle, abs=0.05)

            # An ordered sequence is converted once, not accumulated again by
            # the client. RPP tracks its geometry and only the final orientation.
            before = (state["x"], state["y"], state["yaw"])
            completed = await one_path("discrete_sequence", actions=[1, 2, 1, 3, 1])
            local_x = 0.5 + 0.25 * math.cos(math.pi / 12)
            local_y = 0.25 * math.sin(math.pi / 12)
            expected = (
                before[0] + math.cos(before[2]) * local_x - math.sin(before[2]) * local_y,
                before[1] + math.sin(before[2]) * local_x + math.cos(before[2]) * local_y,
            )
            assert completed[:2] == pytest.approx(expected, abs=0.05)

            # RGBD loss cancels the controller. Restoring sensors must reset
            # model history and infer from a new observation.
            client.args.observation_max_age = 0.3
            configure("hold")
            await start("hold")
            await until(lambda: state["cmd"].linear.x > 0.05 and scenario["requests"] >= 2)
            state["images"] = False
            await until(lambda: lifecycle.session.status == "hold")
            assert await lifecycle.poll() == "model_hold"
            await until(lambda: not client.goals)
            assert not lifecycle.active_goals and abs(state["cmd"].linear.x) < 1e-5
            previous_goals = set(goal_states)
            request_index = len(requests)
            configure("one_path", points=[[0.0, 0.0], [0.12, 0.0]])
            state["images"] = True
            await until(lambda: lifecycle.session.ready(time.monotonic()))
            await lifecycle.poll()
            await await_path_success(previous_goals)
            assert requests[request_index]["payload"]["reset"] is True
            response_gate.set()
            await finish()

            # A valid but late STOP is discarded just like a stale trajectory.
            # New camera frames remain available throughout the delayed request.
            configure("stale_stop")
            previous_goals = set(goal_states)
            await start("stale_stop")
            await await_path_success(previous_goals)
            response_gate.set()
            await finish()
            client.args.observation_max_age = 4.0

            # HTTP GPU inference cannot be canceled by closing the connection.
            # Invalidate its STOP, but drain the sole request before reset=true
            # for the next session; the server sees no overlapping inference.
            configure("late_stop")
            await start("old_session")
            await until(lambda: scenario["requests"] == 1)
            old_request = requests[-1]
            publish_release("old_session", False)
            await until(lambda: not client.released)
            configure("one_path", actions=[2])
            previous_goals = set(goal_states)
            await start("new_session")
            await await_path_success(previous_goals)
            new_requests = [item for item in requests if item["at"] > old_request["at"]]
            assert old_request["ended"] <= new_requests[0]["at"]
            assert new_requests[0]["payload"]["reset"] is True
            assert new_requests[0]["payload"]["request_id"] != old_request["payload"]["request_id"]
            assert not lifecycle.session.terminal, "An old session's STOP ended the new session"
            response_gate.set()
            await finish()

            for mode in ("protocol_error", "server_error"):
                configure(mode)
                before = (state["x"], state["y"], state["yaw"])
                await start(mode)
                await finish("error")
                assert (state["x"], state["y"], state["yaw"]) == pytest.approx(before, abs=0.01)

            assert max_active_requests == 1, "HTTP inference overlapped across session reset"
            assert not server_errors, server_errors
            (tmp_path / "controlled_http_requests.json").write_text(json.dumps(requests, indent=2))
        finally:
            pumping.cancel()
            try:
                await pumping
            except asyncio.CancelledError:
                pass

    async def run():
        nonlocal response_gate, client, plant, lifecycle, proc
        nonlocal clock, odom, rgb, depth, camera, ready, instruction, broadcaster
        response_gate = asyncio.Event()
        application = web.Application()
        application.router.add_get("/health", health)
        application.router.add_post("/eval_dual", infer)
        runner = web.AppRunner(application)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            with log_path.open("w") as log:
                proc = subprocess.Popen(
                    ["ros2", "launch", "arena_vln_models", "follow_path.launch.py",
                     "robot:=Ai2_Bot2", f"namespace:={namespace}", "frame:=internnav/"],
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                )
            rclpy.init()
            plant = Node("internnav_test_plant")
            args, _ = arguments([
                "--namespace", namespace, "--task-namespace", task_namespace,
                "--server-url", f"http://127.0.0.1:{port}",
                "--trace-dir", str(tmp_path), "--observation-max-age", "4",
            ])
            client = InternNavClient(args)
            lifecycle = WaypointLifecycle(
                plant, namespace, transition_timeout=15.0, record_dir=str(tmp_path),
            )
            clock = plant.create_publisher(Clock, "/clock", 10)
            odom = plant.create_publisher(Odometry, namespace + "/odom", 10)
            rgb = plant.create_publisher(Image, namespace + "/head_camera/image", 10)
            depth = plant.create_publisher(Image, namespace + "/head_camera/depth", 10)
            camera = plant.create_publisher(CameraInfo, namespace + "/head_camera/camera_info", 10)
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            ready = plant.create_publisher(String, task_namespace + "/eval_ready", latched)
            instruction = plant.create_publisher(String, task_namespace + "/vln_instruction", 10)
            broadcaster = TransformBroadcaster(plant)
            plant.create_subscription(
                Twist, namespace + "/cmd_vel", lambda message: state.update(cmd=message), 10,
            )
            plant.create_subscription(
                String, namespace + "/model/status",
                lambda message: heartbeats.append((time.monotonic(), json.loads(message.data))), 10,
            )
            plant.create_subscription(
                GoalStatusArray, namespace + "/follow_path/_action/status", native_status, latched,
            )
            await exercise()
        finally:
            # Clean up only this test's launch process, never shared containers.
            response_gate.set()
            # The mock HTTP server shares this asyncio loop. Let it finish a
            # request before the client's synchronous shutdown drain, including
            # when an assertion has interrupted a gated-response scenario.
            deadline = time.monotonic() + 11.0
            while client is not None and client.model.busy and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            if client is not None:
                client.close()
            if lifecycle is not None:
                lifecycle.destroy()
            if plant is not None:
                plant.destroy_node()
            rclpy.try_shutdown()
            if proc is not None and proc.poll() is None:
                os.killpg(proc.pid, signal.SIGINT)
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            await runner.cleanup()

    clock = odom = rgb = depth = camera = ready = instruction = broadcaster = None
    asyncio.run(run())
