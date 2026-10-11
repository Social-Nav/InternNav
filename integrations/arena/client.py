"""InternNav producer for Arena's native FollowPath action.

Episode, capture-time TF and cancellation handling are adapted from the proven
NaVILA Arena client. InternNav keeps its own server history and replans in motion. HTTP inference
remains serial across session changes; uncertain transport failures latch shut.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import uuid
from collections import deque
from pathlib import Path as FilePath

import rclpy
from action_msgs.msg import GoalStatus
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import FollowPath
from nav_msgs.msg import Odometry, Path
from PIL import Image as PILImage
from rclpy.action import ActionClient
from rclpy.clock import Clock, ClockType
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Int16, String
from tf2_ros import Buffer, TransformException, TransformListener
from unique_identifier_msgs.msg import UUID

from .core import Observation, current_result, parse_response, path_poses
from .transport import InternNavTransport


def stamp_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-url", default="http://127.0.0.1:5801")
    parser.add_argument("--namespace", default=os.getenv("ARENA_ROBOT_NAMESPACE", "/task_generator_node/Ai2_Bot2"))
    parser.add_argument("--task-namespace", default=os.getenv("ARENA_TASK_NAMESPACE", "/task_generator_node"))
    parser.add_argument("--rgb-topic", default="head_camera/image")
    parser.add_argument("--odom-topic", default="odom")
    parser.add_argument("--depth-topic", default="head_camera/depth")
    parser.add_argument("--camera-info-topic", default="head_camera/camera_info")
    parser.add_argument("--rgbd-max-skew", type=float, default=0.1)
    parser.add_argument("--inference-hz", type=float, default=1.0 / 0.3)
    parser.add_argument("--request-timeout", type=float, default=10.0)
    parser.add_argument("--observation-max-age", type=float, default=2.0)
    parser.add_argument("--cancel-timeout", type=float, default=5.0)
    parser.add_argument("--startup-timeout", type=float, default=60.0)
    parser.add_argument("--instruction-timeout", type=float, default=10.0)
    parser.add_argument("--trace-dir", default="output/arena")
    args, ros_args = parser.parse_known_args(argv)
    for name in ("inference_hz", "request_timeout", "observation_max_age", "cancel_timeout",
                 "startup_timeout", "instruction_timeout", "rgbd_max_skew"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(name + " must be finite and positive")
    return args, ros_args


class InternNavClient(Node):
    def __init__(self, args):
        super().__init__("internnav_follow_path_client", namespace=args.namespace,
                         parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.args = args
        self.model = InternNavTransport(args.server_url, args.request_timeout)
        self.identity = None
        self.generation = self.request = 0
        self.released = self.terminal = self.closing = False
        self.ending = None
        self.status, self.reason = "hold", "waiting_for_session"
        self.instruction = ""
        self.release_at = None
        self.started_at = time.monotonic()
        self.model_ready = False
        self.needs_reset = True
        self.failure_latch = None
        self.connection = self.work = self.pending_result = None
        self.connect_at = self.request_at = float("-inf")
        self.images = deque(maxlen=12)
        self.depths = deque(maxlen=12)
        self.camera_info = None
        self.odom = self.observation = self.image = None
        self.odom_at = float("-inf")
        self.last_capture = self.frame_after = -1
        self.sim_last = 0
        self.goals = {}
        self.active_goal = self.pending_goal = None
        self.controller_active = False
        self.state_future = None
        self.state_at = float("-inf")
        self.state_requested_at = 0.0
        self.tf = Buffer(cache_time=Duration(seconds=15.0), node=self)
        self.listener = TransformListener(self.tf, self)
        self.bridge = CvBridge()
        self.action = ActionClient(self, FollowPath, "follow_path")
        self.controller = self.create_client(GetState, "controller_server/get_state")
        self.status_pub = self.create_publisher(String, "model/status", 10)
        self.trace_path = FilePath(args.trace_dir) / f"client_{time.time_ns()}_{os.getpid()}.jsonl"
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self.trace_stream = self.trace_path.open("a", buffering=1)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        task = args.task_namespace.rstrip("/")
        self.create_subscription(String, task + "/eval_ready", self.on_episode, latched)
        self.create_subscription(Int16, task + "/task_reset", self.on_reset, latched)
        self.create_subscription(String, task + "/vln_instruction", self.on_instruction, 10)
        self.create_subscription(Image, args.rgb_topic, self.on_image, qos_profile_sensor_data)
        self.create_subscription(Image, args.depth_topic, self.on_depth, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, args.camera_info_topic, self.on_camera_info, qos_profile_sensor_data)
        self.create_subscription(Odometry, args.odom_topic, self.on_odom, qos_profile_sensor_data)
        steady = Clock(clock_type=ClockType.STEADY_TIME)
        self.timer = self.create_timer(0.05, self.tick, clock=steady)
        self.heartbeat_timer = self.create_timer(1.0, self.heartbeat, clock=steady)
        self.record("client_started", server_url=args.server_url, trace=str(self.trace_path))

    @property
    def token(self):
        return self.identity, self.generation

    def record(self, event, **fields):
        payload = dict(event=event, wall_time=time.time(),
                       session_id=self.identity[0] if self.identity else None,
                       episode=self.identity[1] if self.identity else None,
                       generation=self.generation, **fields)
        line = json.dumps(payload, allow_nan=False)
        self.trace_stream.write(line + "\n")
        print(line, flush=True)

    def set_status(self, status, reason=""):
        if (status, reason) != (self.status, self.reason):
            self.status, self.reason = status, reason
            self.record("status", status=status, reason=reason)
            self.heartbeat()

    def heartbeat(self):
        if self.identity:
            payload = dict(session_id=self.identity[0], episode=self.identity[1], status=self.status)
            if self.reason:
                payload["reason"] = self.reason
            self.status_pub.publish(String(data=json.dumps(payload)))

    def invalidate(self, reason, clear_sensors=False):
        self.generation += 1
        self.pending_result = None
        # Do not close HTTP: the GPU request must return before a new reset.
        self.model.invalidate()
        self.needs_reset = True
        self.model_ready = False
        self.started_at = time.monotonic()
        self.connect_at = float("-inf")
        self.active_goal = None
        self.controller_active = False
        self.state_at = float("-inf")
        if self.state_future is not None:
            self.state_future.cancel()
            self.state_future = None
        for goal in list(self.goals.values()):
            if goal.get("result") is not None:
                self.finish_goal(goal)
            elif not goal.get("cancel_reason"):
                goal["cancel_reason"] = reason
                goal["deadline"] = time.monotonic() + self.args.cancel_timeout
                self.cancel_goal(goal)
        self.frame_after = max(self.frame_after, self.get_clock().now().nanoseconds)
        if clear_sensors:
            self.images.clear()
            self.depths.clear()
            self.camera_info = None
            self.odom = self.observation = self.image = None
            self.odom_at = float("-inf")
            self.last_capture = self.frame_after = -1
            self.tf.clear()
        self.record("invalidated", reason=reason)

    def fail(self, reason, detail=""):
        if reason in ("model_transport_uncertain", "goal_cancel_or_accept_timeout",
                      "goal_cancel_error", "goal_cancel_rejected", "goal_uuid_mismatch",
                      "shutdown_cancel_timeout"):
            self.failure_latch = reason
        if self.terminal and self.status == "error":
            return
        self.terminal = True
        self.ending = "error"
        self.record("client_error", reason=reason, detail=detail)
        self.set_status("error", reason)
        self.invalidate(reason)

    def stop_from_model(self, request):
        self.terminal = True
        self.ending = "stop"
        self.record("model_stop", request_id=request)
        self.invalidate("model_stop")
        self.set_status("hold", "draining_model_stop")
        self.finish_stop()

    def finish_stop(self):
        if self.ending == "stop" and not self.goals:
            self.set_status("stop", "model_stop")

    def on_episode(self, msg):
        try:
            data = json.loads(msg.data)
        except (ValueError, TypeError):
            return
        if (not isinstance(data, dict) or data.get("stage") != "episode"
                or not isinstance(data.get("session_id"), str) or not data["session_id"]
                or type(data.get("episode")) is not int or type(data.get("ready")) is not bool):
            return
        identity = data["session_id"], data["episode"]
        if identity != self.identity:
            self.invalidate("new_session", clear_sensors=True)
            self.identity = identity
            self.released = False
            self.terminal = bool(self.failure_latch)
            self.ending = None
            self.instruction = ""
            self.release_at = None
            self.set_status("error" if self.failure_latch else "hold",
                            self.failure_latch or "waiting_for_observation")
            self.record("session_started")
        if not data["ready"] and self.released:
            self.released = False
            self.instruction = ""
            self.invalidate("episode_not_ready")
            if not self.terminal:
                self.set_status("hold", "episode_not_ready")
        elif data["ready"] and not self.released and not self.terminal:
            self.released = True
            self.release_at = time.monotonic()
            self.instruction = ""
            self.frame_after = self.get_clock().now().nanoseconds
            self.record("episode_released")

    def on_reset(self, msg):
        if self.identity and msg.data > self.identity[1] and self.released:
            self.released = False
            self.instruction = ""
            self.invalidate("task_reset", clear_sensors=True)
            if not self.terminal:
                self.set_status("hold", "waiting_for_episode_release")

    def on_instruction(self, msg):
        if not self.released or self.terminal or not msg.data.strip():
            return
        instruction = msg.data.strip()
        if self.instruction and instruction != self.instruction:
            self.invalidate("instruction_changed")
            self.set_status("hold", "instruction_changed")
        if instruction != self.instruction:
            self.instruction = instruction
            self.record("instruction", text=instruction)

    def current_stamp(self, stamp):
        # Ignore delayed DDS messages from an epoch before a simulator rewind.
        return 0 <= stamp_ns(stamp) <= self.get_clock().now().nanoseconds + 100_000_000

    def on_image(self, msg):
        if self.identity and self.current_stamp(msg.header.stamp):
            ns = stamp_ns(msg.header.stamp)
            if not self.images or ns > self.images[-1][0]:
                self.images.append((ns, time.monotonic(), msg))

    def on_odom(self, msg):
        if (not self.identity or not msg.header.frame_id or not msg.child_frame_id
                or not self.current_stamp(msg.header.stamp)):
            return
        if self.odom is not None:
            if stamp_ns(msg.header.stamp) <= stamp_ns(self.odom.header.stamp):
                return
            if (msg.header.frame_id, msg.child_frame_id) != (self.odom.header.frame_id, self.odom.child_frame_id):
                self.fail("odometry_frame_changed")
                return
        self.odom, self.odom_at = msg, time.monotonic()

    def on_depth(self, msg):
        if self.identity and self.current_stamp(msg.header.stamp):
            ns = stamp_ns(msg.header.stamp)
            if not self.depths or ns > self.depths[-1][0]:
                self.depths.append((ns, time.monotonic(), msg))

    def on_camera_info(self, msg):
        if self.identity:
            self.camera_info = msg

    @staticmethod
    def observation_metadata(observation):
        return {key: getattr(observation, key) for key in
                ("stamp_ns", "frame", "x", "y", "yaw", "received_at")}

    def update_observation(self, now, sim):
        info = self.camera_info
        if (self.odom is None or now - self.odom_at > self.args.observation_max_age
                or info is None or not self.depths or not all(math.isfinite(v) for v in info.k)
                or info.k[0] <= 0 or info.k[4] <= 0):
            return False
        for ns, arrived, msg in reversed(self.images):
            if (not 0 <= now - arrived <= self.args.observation_max_age
                    or not 0 <= sim - ns <= self.args.observation_max_age * 1e9):
                continue
            dns, dat, depth = min(self.depths, key=lambda item: abs(item[0] - ns))
            if (abs(dns - ns) > self.args.rgbd_max_skew * 1e9
                    or not 0 <= now - dat <= self.args.observation_max_age
                    or (msg.width, msg.height) != (depth.width, depth.height)
                    or (msg.width, msg.height) != (info.width, info.height)):
                continue
            if self.observation is not None and ns == self.observation.stamp_ns:
                return True
            try:
                transform = self.tf.lookup_transform(self.odom.header.frame_id, self.odom.child_frame_id,
                                                     Time.from_msg(msg.header.stamp))
            except TransformException:
                continue
            p, q = transform.transform.translation, transform.transform.rotation
            norm = math.sqrt(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w)
            if not math.isfinite(norm) or norm < 1e-6:
                continue
            x, y, z, w = q.x/norm, q.y/norm, q.z/norm, q.w/norm
            yaw = math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
            if not all(math.isfinite(v) for v in (p.x, p.y, yaw)):
                continue
            try:
                rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
                depth_array = self.bridge.imgmsg_to_cv2(depth, desired_encoding="passthrough")
                if depth.encoding not in ("32FC1", "16UC1"):
                    raise ValueError("unsupported depth encoding: " + depth.encoding)
            except Exception as exc:
                self.record("invalid_observation", detail=str(exc))
                continue
            self.image = PILImage.fromarray(rgb)
            self.observation = Observation(ns, self.odom.header.frame_id, p.x, p.y, yaw, arrived,
                                           rgb=self.image, depth=depth_array,
                                           intrinsic=list(info.k), depth_encoding=depth.encoding)
            return True
        return False

    def check_connection(self, now):
        if self.connection is not None and self.connection["future"].done():
            pending, self.connection = self.connection, None
            if pending["token"] == self.token:
                try:
                    self.model_ready = bool(pending["future"].result())
                    self.record("model_reachable")
                except Exception as exc:
                    self.record("model_unavailable", detail=str(exc))
        if not self.model_ready and self.connection is None and self.work is None and now - self.connect_at >= 2.0:
            self.connect_at = now
            self.connection = dict(token=self.token, future=self.model.health())
        if not self.model_ready and now - self.started_at > self.args.startup_timeout:
            self.fail("model_startup_timeout")

    def check_controller(self, now):
        if self.state_future is not None:
            if not self.state_future.done():
                if now - self.state_requested_at > self.args.cancel_timeout:
                    self.state_future.cancel()
                    self.state_future = None
                    self.controller_active = False
                    if self.released:
                        self.fail("controller_state_timeout")
                return
            try:
                self.controller_active = self.state_future.result().current_state.id == State.PRIMARY_STATE_ACTIVE
            except Exception:
                self.controller_active = False
            self.state_future = None
            self.state_at = now
        if now - self.state_at >= 0.25 and self.controller.service_is_ready():
            self.state_future = self.controller.call_async(GetState.Request())
            self.state_requested_at = now

    def cancel_goal(self, goal):
        if goal.get("handle") is None or goal.get("cancel_future") is not None:
            return
        try:
            goal["cancel_future"] = goal["handle"].cancel_goal_async()
            self.record("goal_cancel_requested", goal_uuid=goal["uuid"], request_id=goal["request"])
        except Exception as exc:
            self.fail("goal_cancel_error", str(exc))

    def check_goals(self, now):
        for goal in list(self.goals.values()):
            waiting = goal.get("cancel_reason") or goal.get("handle") is None or goal.get("superseded_by")
            if waiting and now >= goal["deadline"]:
                self.fail("goal_cancel_or_accept_timeout")
                return  # unresolved records also block subsequent sessions
            future = goal.get("cancel_future")
            if future is not None and future.done() and not goal.get("cancel_checked"):
                goal["cancel_checked"] = True
                try:
                    if future.result().return_code not in (0, 3):
                        self.fail("goal_cancel_rejected", str(future.result().return_code))
                except Exception as exc:
                    self.fail("goal_cancel_error", str(exc))
        self.finish_stop()

    def send_path(self, pending):
        observation = pending["observation"]
        poses = path_poses(pending["prediction"].waypoints, observation)
        path = Path()
        path.header.frame_id = observation.frame
        path.header.stamp.sec, path.header.stamp.nanosec = divmod(observation.stamp_ns, 10**9)
        for x, y, yaw in poses:
            pose = PoseStamped(header=path.header)
            pose.pose.position.x, pose.pose.position.y = x, y
            pose.pose.orientation.z, pose.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
            path.poses.append(pose)
        goal = FollowPath.Goal(path=path, controller_id="FollowPath", goal_checker_id="goal_checker",
                               progress_checker_id="progress_checker")
        goal_id = uuid.uuid4()
        previous = self.active_goal
        record = dict(token=self.token, request=pending["request"], uuid=goal_id.hex, handle=None,
                      deadline=time.monotonic() + self.args.cancel_timeout, previous=previous)
        self.goals[goal_id.hex] = record
        self.pending_goal = goal_id.hex
        if previous in self.goals:
            self.goals[previous]["replacement"] = goal_id.hex
        self.record("path_submitted", request_id=pending["request"], goal_uuid=goal_id.hex,
                    replaces=previous, observation=self.observation_metadata(observation), poses=poses)
        future = self.action.send_goal_async(goal, goal_uuid=UUID(uuid=list(goal_id.bytes)))
        future.add_done_callback(lambda f: self.goal_accepted(record, f))

    def goal_accepted(self, goal, future):
        try:
            handle = future.result()
            if self.pending_goal == goal["uuid"]:
                self.pending_goal = None
            if not handle.accepted:
                self.goals.pop(goal["uuid"], None)
                self.record("goal_rejected", goal_uuid=goal["uuid"], request_id=goal["request"])
                if goal["token"] == self.token and not goal.get("cancel_reason"):
                    self.fail("path_rejected")
                return
            goal["handle"] = handle
            if bytes(handle.goal_id.uuid).hex() != goal["uuid"]:
                self.fail("goal_uuid_mismatch")
            self.record("goal_accepted", goal_uuid=goal["uuid"], request_id=goal["request"],
                        goal_session=goal["token"][0])
            result_future = handle.get_result_async()
            if (goal["token"] != self.token or not self.released or self.closing
                    or self.terminal or goal.get("cancel_reason")):
                goal.setdefault("cancel_reason", "late_goal")
                self.cancel_goal(goal)
                result_future.add_done_callback(lambda f: self.goal_finished(goal, f))
                return
            self.active_goal = goal["uuid"]
            previous = self.goals.get(goal["previous"])
            if previous is not None:
                previous["superseded_by"] = goal["uuid"]
                previous["deadline"] = time.monotonic() + self.args.cancel_timeout
                self.record("goal_replaced", goal_uuid=previous["uuid"], replacement_uuid=goal["uuid"])
                if previous.get("result") is not None:
                    self.finish_goal(previous)
            result_future.add_done_callback(lambda f: self.goal_finished(goal, f))
        except Exception as exc:
            self.fail("goal_accept_error", str(exc))

    def goal_finished(self, goal, future):
        try:
            result = future.result()
            goal["result"] = result
            self.record("goal_result", goal_uuid=goal["uuid"], request_id=goal["request"],
                        goal_session=goal["token"][0], status=result.status,
                        error_code=result.result.error_code, error_msg=result.result.error_msg)
            # Nav2 may terminate the previous goal before the acceptance callback
            # of its replacement reaches us. Classify only after that handshake.
            replacement = self.goals.get(goal.get("replacement"))
            if (replacement is not None and replacement.get("handle") is None
                    and goal["token"] == self.token and not goal.get("cancel_reason")):
                return
            self.finish_goal(goal)
        except Exception as exc:
            self.fail("goal_result_error", str(exc))

    def finish_goal(self, goal):
        result = goal["result"]
        self.goals.pop(goal["uuid"], None)
        if self.active_goal == goal["uuid"]:
            self.active_goal = None
        if (goal["token"] != self.token or not self.released or self.closing
                or goal.get("cancel_reason") or self.terminal):
            return
        if goal.get("superseded_by") and result.status in (
                GoalStatus.STATUS_ABORTED, GoalStatus.STATUS_CANCELED):
            # Explicit nonzero controller errors are not explained by preemption.
            if result.result.error_code == 0:
                self.record("goal_preempted", goal_uuid=goal["uuid"], replacement_uuid=goal["superseded_by"])
                return
        if result.status == GoalStatus.STATUS_SUCCEEDED and result.result.error_code == 0:
            self.record("local_path_complete", goal_uuid=goal["uuid"])
        elif result.status == GoalStatus.STATUS_CANCELED:
            self.invalidate("controller_canceled")
            self.set_status("hold", "controller_canceled")
        else:
            self.fail("path_failed", f"{result.status}:{result.result.error_code}:{result.result.error_msg}")

    def receive_work(self, now, sim):
        if self.work is None or not self.work["future"].done():
            return
        pending, self.work = self.work, None
        try:
            response = pending["future"].result()
        except Exception as exc:
            self.record("inference_failed", request_id=pending["request"], detail=str(exc))
            # A timed-out old request may still change the global GPU history.
            self.fail("model_transport_uncertain", str(exc))
            return
        self.record("inference_result", request_id=pending["request"], raw_response=json.dumps(response),
                    request_session=pending["token"][0], latency_sec=now - pending["started"],
                    observation=self.observation_metadata(pending["observation"]))
        if pending["token"] != self.token or not self.released or self.terminal:
            self.record("inference_discarded", request_id=pending["request"], reason="old_session_or_generation")
            return
        if not self.fresh_result(pending, now, sim):
            self.record("inference_discarded", request_id=pending["request"], reason="expired_observation")
            return
        try:
            prediction = parse_response(response, pending["request"])
            self.record("prediction", request_id=pending["request"], diagnostics=prediction.diagnostics)
            if prediction.stop:
                self.stop_from_model(pending["request"])
            else:
                pending["prediction"] = prediction
                self.pending_result = pending
        except Exception as exc:
            self.fail("model_response_invalid", str(exc))

    def fresh_result(self, pending, now, sim):
        return current_result(pending["token"], self.token, self.released, self.terminal,
                              pending["observation"], now, sim, self.args.observation_max_age)

    def tick(self):
        try:
            self.control_tick()
        except Exception as exc:
            self.fail("client_exception", f"{type(exc).__name__}:{exc}")

    def control_tick(self):
        now, sim = time.monotonic(), self.get_clock().now().nanoseconds
        self.check_goals(now)
        if self.closing or self.identity is None or self.terminal:
            self.receive_work(now, sim)
            return
        if sim < self.sim_last:
            self.released = False
            self.instruction = ""
            self.release_at = None
            self.invalidate("clock_rewind", clear_sensors=True)
            self.set_status("hold", "clock_rewind")
        self.sim_last = sim
        fresh = self.update_observation(now, sim)
        if not fresh and self.status != "hold":
            self.invalidate("stale_sensor_or_missing_tf")
            self.set_status("hold", "stale_sensor_or_missing_tf")
        self.receive_work(now, sim)
        if self.terminal:
            return
        if self.work is not None and self.work["token"] != self.token:
            self.set_status("hold", "draining_model_request")
            return
        if self.model.poisoned:
            self.fail("model_transport_uncertain", self.model.poison_reason)
            return
        # Health is read-only. No image is sent before episode release.
        self.check_connection(now)
        draining = any(g.get("cancel_reason") for g in self.goals.values())
        if self.terminal or not fresh or not self.model_ready or draining:
            return
        self.check_controller(now)
        if not self.released:
            self.set_status("ready")
            return
        if self.status == "hold":
            self.set_status("ready")
        if not self.instruction:
            if now - self.release_at > self.args.instruction_timeout:
                self.fail("instruction_timeout_after_release")
            return
        if not self.controller_active or not self.action.server_is_ready():
            return
        self.set_status("running")
        if self.pending_goal is None and self.pending_result is not None:
            pending, self.pending_result = self.pending_result, None
            if self.fresh_result(pending, now, sim):
                self.send_path(pending)
            else:
                self.record("inference_discarded", request_id=pending["request"], reason="expired_before_submit")
        if self.work is not None or now - self.request_at < 1.0 / self.args.inference_hz:
            return
        observation = self.observation
        if observation.stamp_ns <= max(self.last_capture, self.frame_after):
            return
        self.request += 1
        self.last_capture = observation.stamp_ns
        self.request_at = now
        self.record("inference_started", request_id=self.request, reset=self.needs_reset,
                    observation=self.observation_metadata(observation))
        self.work = dict(token=self.token, request=self.request, observation=observation, started=now,
                         future=self.model.infer(observation, self.instruction, self.needs_reset, self.request))
        self.needs_reset = False

    def close(self):
        self.closing = True
        self.released = False
        self.invalidate("client_shutdown")
        if not self.terminal:
            self.set_status("hold", "client_shutdown")
        deadline = time.monotonic() + self.args.cancel_timeout
        while self.goals and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
        drained = not self.goals
        if not drained:
            self.fail("shutdown_cancel_timeout")
        # Keep ROS callbacks and heartbeat alive while the only HTTP call drains.
        deadline = time.monotonic() + self.args.request_timeout + 1.0
        while self.work is not None and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
        self.model.close()
        self.record("client_closed", goals_drained=drained, model_drained=self.work is None,
                    transport_poisoned=self.model.poisoned)
        self.trace_stream.close()
        self.destroy_node()
        return drained and not self.model.poisoned


def main(argv=None):
    args, ros_args = arguments(argv)
    rclpy.init(args=ros_args, signal_handler_options=SignalHandlerOptions.NO)
    node = InternNavClient(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        ok = node.close()
        rclpy.try_shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
