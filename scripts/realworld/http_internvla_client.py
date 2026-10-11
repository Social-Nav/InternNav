import copy
import argparse
import hashlib
import io
import json
import math
import os
import threading
import time
from collections import deque
from enum import Enum

import numpy as np
import rclpy
import requests
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from PIL import Image as PIL_Image
from PIL import ImageDraw, ImageFont
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Int16, String

frame_data = {}
frame_idx = 0
# user-specific
from controllers import Mpc_controller, PID_controller
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from thread_utils import ReadWriteLock


class EpochImageSynchronizer(ApproximateTimeSynchronizer):
    """Reject samples still queued in DDS from before a simulation rewind."""
    def __init__(self, filters, owner):
        self.owner = owner
        super().__init__(filters, 1, 0.1)

    def add(self, msg, *args, **kwargs):
        stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        clock = self.owner.last_clock_ns
        if clock is not None and stamp > clock + 100_000_000:
            return
        return super().add(msg, *args, **kwargs)


class StaleEpisodeResult(RuntimeError):
    """A request or solver result belongs to an expired client epoch."""


class ControlMode(Enum):
    PID_Mode = 1
    MPC_Mode = 2


# --------------------------------------------------------------------------- #
# Robot output velocity limits
# --------------------------------------------------------------------------- #
# These are the only places this client bounds the velocity it publishes on
# cmd_vel.  They are settings of this client, so they are configured the same way
# every other setting of this client is -- as arguments of the parser in
# parse_args() below, whose `default=` is the stored value and whose flag is the
# per-invocation override.  Deliberately not read from the environment: they are
# parameters of this program, not of the machine it runs on.
#
# TO MAKE THE ROBOT GO FASTER, RAISE BOTH --mpc-max-linear-velocity AND
# --mpc-reference-velocity.  Measured on the real solver, the commanded speed is
# min(reference, max_linear) only while the robot sits exactly on its reference,
# so raising the ceiling alone changes nothing at the 0.3 default.  But in
# production the robot is essentially always catching up: the client drops the
# first 3 points of every returned trajectory (see the `i < 3` skip in
# planning_thread), giving a median reference gap of 0.090 m, and a gap of only
# 0.05 m is already enough for the solver to command the ceiling instead.  That
# is why 95.6 % of 43,931 banked MPC control ticks published exactly 0.4000.
# Raising the reference speed alone would likewise be given back as soon as the
# robot converged onto its path, so raise the two together.
#
# Expect only a modest change in distance covered: the robot is *asked* to move
# forward in just 1.3-16.6 % of control ticks, because most model responses turn
# or stop rather than translate.  A higher limit raises the speed inside that
# window; it does not widen it.  The drive was also measured chattering at ~12x
# its commanded joint velocity, so raise in small steps and watch achieved
# against commanded, not just the setting.
MPC_REFERENCE_VELOCITY = 0.3
MPC_MAX_LINEAR_VELOCITY = 0.4
#
# BOTH angular ceilings bind, so both are raised together.  Measured over the
# 12,270 in-window control ticks of the four banked runs in
# outputs/lane_spd_v06_v1 (which ran the linear pair at 0.6 and left angular at
# the old 0.4/0.5), 80.7 % of all commanded rotation was issued while pinned
# exactly on one of these two ceilings -- 59.8 % on the PID clamp and 20.9 % on
# the MPC bound.  Neither is the sole governor: the PID path produced 66.1 % of
# all commanded rotation overall and 94.6 % of it in the turn-heavy case, while
# the MPC bound dominated the case that mostly drove forward.  Raising only one
# would leave the other binding, so they move together.
#
# 1.0 rad/s is chosen against the two limiters downstream of this client, not
# picked for roundness.  Isaac's diff-drive graph clamps angular at
# max_angular_speed=1.5 (SpawnUsdRobot.py), and the same graph clips the wheel
# command at maxWheelSpeed=10.0 rad/s, where wheel = (v + 0.208*w)/0.085.  At
# our linear setting of 0.6 that clip engages at w = 1.2019, so 1.2 sits at
# 100.0 % of the wheel budget with no margin, whereas 1.0 sits at 95.1 % and at
# 66.7 % of the angular clamp -- both limiters stay out of the loop even when
# full linear and full angular are commanded at once.  The exogenous sweep in
# tmp/lane_b3_velocity_scale also measured achieved-over-commanded yaw rate
# holding at 0.25-0.37 from 0.1 through 1.2 rad/s, so the raise does convert
# into rotation, but in the production cadence that ratio falls from 0.344 at
# 0.8 to 0.248 at 1.2 -- another reason to stop short of 1.2.
MPC_MAX_ANGULAR_VELOCITY = 1.0
# Inert today: the discrete-action path only translates on action token 1, which
# was absent from all 9,660 recorded discrete actions across 27 traces, and one
# such token would command Kp_trans(2.0) * 0.25 m = 0.5 m/s anyway, already under
# this clamp.  Kept settable so it binds if the model ever emits that token.
PID_MAX_LINEAR_VELOCITY = 0.6
# See MPC_MAX_ANGULAR_VELOCITY above: this is the clamp that governs the larger
# share of commanded rotation, because the discrete +-15 deg turn tokens are
# served by this path.
PID_MAX_ANGULAR_VELOCITY = 1.0

#: Names of the velocity settings, in the order they are reported.  The argparse
#: dest and the module global share each name, so this is the whole wiring table.
VELOCITY_SETTINGS = (
    'mpc_reference_velocity',
    'mpc_max_linear_velocity',
    'mpc_max_angular_velocity',
    'pid_max_linear_velocity',
    'pid_max_angular_velocity',
)


def apply_velocity_config(args):
    """Copy the parsed velocity settings onto the objects that enforce them.

    Called once before the control and planning threads start, so no tick can
    run against a half-applied configuration.  The MPC values are read at every
    ``Mpc_controller`` construction; the PID values are written onto the live
    controller, whose ``pd_step`` re-reads them on each call.
    """
    global mpc_reference_velocity, mpc_max_linear_velocity, mpc_max_angular_velocity
    global pid_max_linear_velocity, pid_max_angular_velocity
    resolved = {name: float(getattr(args, name)) for name in VELOCITY_SETTINGS}
    mpc_reference_velocity = resolved['mpc_reference_velocity']
    mpc_max_linear_velocity = resolved['mpc_max_linear_velocity']
    mpc_max_angular_velocity = resolved['mpc_max_angular_velocity']
    pid_max_linear_velocity = resolved['pid_max_linear_velocity']
    pid_max_angular_velocity = resolved['pid_max_angular_velocity']
    pid.max_v = pid_max_linear_velocity
    pid.max_w = pid_max_angular_velocity
    return resolved


# global variable
policy_init = True
mpc = None
pid = PID_controller(
    Kp_trans=2.0,
    Kd_trans=0.0,
    Kp_yaw=1.5,
    Kd_yaw=0.0,
    max_v=PID_MAX_LINEAR_VELOCITY,
    max_w=PID_MAX_ANGULAR_VELOCITY,
)
http_idx = -1
first_running_time = 0.0
last_pixel_goal = None
last_s2_step = -1
manager = None
current_control_mode = ControlMode.MPC_Mode
trajs_in_world = None
http_url = 'http://127.0.0.1:5801/eval_dual'
planning_period_sec = 0.3
latest_instruction = ''
latest_intrinsic = None
force_look_down = False
last_readiness_log_time = 0.0
trace_path = ''
last_overlay_publish_time = 0.0
OVERLAY_FONT_CANDIDATES = (
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    '/usr/share/fonts/dejavu/DejaVuSans.ttf',
    '/usr/local/share/fonts/DejaVuSans.ttf',
)
_overlay_font_cache = {}

# In force after apply_velocity_config(); the parser's defaults until then.  Note
# `mpc_reference_velocity` is the MPC reference-point spacing parameter, whereas
# `desired_v` just below is the commanded velocity for the current tick -- they
# are unrelated despite the similar upstream naming.
mpc_reference_velocity = MPC_REFERENCE_VELOCITY
mpc_max_linear_velocity = MPC_MAX_LINEAR_VELOCITY
mpc_max_angular_velocity = MPC_MAX_ANGULAR_VELOCITY
pid_max_linear_velocity = PID_MAX_LINEAR_VELOCITY
pid_max_angular_velocity = PID_MAX_ANGULAR_VELOCITY

desired_v, desired_w = 0.0, 0.0
rgb_depth_rw_lock = ReadWriteLock()
odom_rw_lock = ReadWriteLock()
mpc_rw_lock = ReadWriteLock()


def dual_sys_eval(
    image_bytes,
    depth_bytes,
    front_image_bytes,
    url='http://127.0.0.1:5801/eval_dual',
    *,
    instruction='',
    pose=None,
    camera_pose=None,
    intrinsic=None,
    look_down=False,
    timeout=100,
    planning_trace_context=None,
    expected_epoch=None,
):
    global policy_init, http_idx, first_running_time
    with manager.runtime_lock:
        if expected_epoch is not None and expected_epoch != manager.runtime_epoch:
            raise StaleEpisodeResult('request epoch expired')
        data = {
            "reset": policy_init,
            "idx": http_idx,
            "request_id": http_idx + 1,
            "instruction": instruction,
            "pose": pose,
            "camera_pose": camera_pose,
            "intrinsic": intrinsic,
            "look_down": bool(look_down),
            "client": "internnav_realworld_ros2_http_client",
        }
        json_data = json.dumps(data)

        policy_init = False
    files = {
        'image': ('rgb_image', image_bytes, 'image/jpeg'),
        'depth': ('depth_image', depth_bytes, 'image/png'),
    }
    start = time.time()
    instruction_utf8 = data['instruction'].encode('utf-8')
    trace_fields = dict(planning_trace_context or {})
    trace_fields.update(
        request_id=data['request_id'],
        instruction_utf8_sha256=hashlib.sha256(instruction_utf8).hexdigest(),
        instruction_utf8_bytes=len(instruction_utf8),
    )
    _write_trace('planning_request_started', **trace_fields)
    response = requests.post(url, files=files, data={'json': json_data}, timeout=timeout)
    response.raise_for_status()
    print(f"response {response.text}")
    with manager.runtime_lock:
        if expected_epoch is not None and expected_epoch != manager.runtime_epoch:
            raise StaleEpisodeResult('HTTP response epoch expired')
        http_idx += 1
        if http_idx == 0:
            first_running_time = time.time()
        print(f"idx: {http_idx} after http {time.time() - start}")

    return json.loads(response.text)


def _classify_dual_system_response(response):
    if not isinstance(response, dict):
        return 'unknown'
    has_trajectory = 'trajectory' in response or 'output_trajectory' in response
    has_pixel = 'pixel_goal' in response or 'output_pixel' in response
    has_discrete = 'discrete_action' in response
    if has_trajectory and has_pixel:
        return 'system2_with_system1_trajectory'
    if has_trajectory:
        return 'system1_trajectory'
    if has_discrete:
        return 'system2_discrete_action'
    return 'unknown'


def _is_terminal_model_stop_response(response):
    """Accept STOP only from a successful model response, never an error fallback."""
    if not isinstance(response, dict):
        return False
    if str(response.get('status', '') or '') != 'internvla_realworld_http_command':
        return False
    return response.get('discrete_action') in ([0], 0)


def control_thread():
    global desired_v, desired_w
    while True:
        global current_control_mode
        if manager is None or not getattr(manager, 'episode_started', False):
            if desired_v != 0.0 or desired_w != 0.0:
                desired_v, desired_w = 0.0, 0.0
                manager.move(0.0, 0.0, 0.0)
            time.sleep(0.1)
            continue

        with manager.runtime_lock:
            control_epoch = manager.runtime_epoch
            control_mode = current_control_mode
            local_mpc = mpc
        if control_mode == ControlMode.MPC_Mode:
            odom_rw_lock.acquire_read()
            odom = manager.odom.copy() if manager.odom else None
            odom_rw_lock.release_read()
            if local_mpc is not None and odom is not None:
                opt_u_controls, opt_x_states = local_mpc.solve(np.array(odom))
                v, w = opt_u_controls[0, 0], opt_u_controls[0, 1]

                with manager.runtime_lock:
                    if control_epoch != manager.runtime_epoch or not manager.episode_started:
                        continue
                    desired_v, desired_w = v, w
                    manager.move(v, 0.0, w)
        elif control_mode == ControlMode.PID_Mode:
            odom_rw_lock.acquire_read()
            odom = manager.odom.copy() if manager.odom else None
            odom_rw_lock.release_read()
            homo_odom = manager.homo_odom.copy() if manager.homo_odom is not None else None
            vel = manager.vel.copy() if manager.vel is not None else None
            homo_goal = manager.homo_goal.copy() if manager.homo_goal is not None else None

            if homo_odom is not None and vel is not None and homo_goal is not None:
                v, w, e_p, e_r = pid.solve(homo_odom, homo_goal, vel)
                if v < 0.0:
                    v = 0.0
                with manager.runtime_lock:
                    if control_epoch != manager.runtime_epoch or not manager.episode_started:
                        continue
                    desired_v, desired_w = v, w
                    manager.move(v, 0.0, w)

        _write_trace(
            'control_tick',
            episode_started=bool(getattr(manager, 'episode_started', False)) if manager is not None else False,
            control_mode=current_control_mode.name,
            odom_cnt=int(getattr(manager, 'odom_cnt', 0)) if manager is not None else 0,
            request_cnt=int(getattr(manager, 'request_cnt', 0)) if manager is not None else 0,
            has_mpc=mpc is not None,
        )

        time.sleep(0.1)


def _reset_policy_state(reason='reset'):
    global policy_init, mpc, http_idx, first_running_time, last_pixel_goal, last_s2_step
    global current_control_mode, trajs_in_world, desired_v, desired_w, frame_data
    policy_init = True
    mpc = None
    http_idx = -1
    first_running_time = 0.0
    last_pixel_goal = None
    last_s2_step = -1
    current_control_mode = ControlMode.PID_Mode
    trajs_in_world = None
    desired_v, desired_w = 0.0, 0.0
    frame_data = {}
    print(f"official InternNav client reset policy state: {reason}")


def _stop_robot(reason='stop'):
    global mpc, current_control_mode, desired_v, desired_w, trajs_in_world
    desired_v, desired_w = 0.0, 0.0
    trajs_in_world = None
    mpc_rw_lock.acquire_write()
    try:
        mpc = None
    finally:
        mpc_rw_lock.release_write()
    current_control_mode = ControlMode.PID_Mode
    if manager is not None:
        manager.stop_motion(reason)


def _readiness_missing(odom_infer, rgb_bytes, depth_bytes):
    missing = []
    if manager is None or not getattr(manager, 'episode_started', False):
        missing.append('eval_ready_episode')
    if odom_infer is None:
        missing.append('odom')
    if rgb_bytes is None:
        missing.append('rgb')
    if depth_bytes is None:
        missing.append('depth')
    if latest_intrinsic is None:
        missing.append('camera_info')
    if not str(latest_instruction or '').strip():
        missing.append('instruction')
    return missing


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return str(value)


def _write_trace(event, **fields):
    if not trace_path:
        return
    record = {
        'time': time.time(),
        'event': event,
        'http_idx': http_idx,
        'desired_v': desired_v,
        'desired_w': desired_w,
        **fields,
    }
    try:
        os.makedirs(os.path.dirname(trace_path) or '.', exist_ok=True)
        with open(trace_path, 'a', encoding='utf-8') as handle:
            handle.write(json.dumps(record, default=_json_default, ensure_ascii=False) + '\n')
    except Exception as exc:
        print(f"failed to write InternNav client trace: {exc!r}")


def _publish_status(status, *, emit_trace=True, **debug):
    if manager is None:
        return
    payload = {
        'status': status,
        'http_idx': http_idx,
        'request_cnt': getattr(manager, 'request_cnt', 0),
        'odom_cnt': getattr(manager, 'odom_cnt', 0),
        'desired_v': desired_v,
        'desired_w': desired_w,
        'control_mode': current_control_mode.name,
        'policy_init': policy_init,
        'episode': getattr(manager, 'eval_ready_episode', None),
        'episode_started': bool(getattr(manager, 'episode_started', False)),
        'debug': debug,
    }
    if 'terminal' in debug:
        payload['terminal'] = bool(debug.get('terminal'))
    if debug.get('termination_reason') is not None:
        payload['termination_reason'] = str(debug.get('termination_reason'))
    manager.publish_status(payload)
    if emit_trace:
        _write_trace(status, **debug)


def _short_json(value, limit=96):
    try:
        text = json.dumps(value, default=_json_default, ensure_ascii=False)
    except Exception:
        text = str(value)
    return text if len(text) <= limit else text[: max(0, limit - 3)] + '...'


def _action_label(actions):
    if actions is None:
        return 'none'
    labels = {0: 'STOP', 1: 'FORWARD', 2: 'TURN_LEFT', 3: 'TURN_RIGHT', 5: 'NOOP', 9: 'NOOP'}
    if isinstance(actions, (list, tuple)):
        return '[' + ', '.join(labels.get(int(a), str(a)) for a in actions if isinstance(a, (int, float, np.integer, np.floating))) + ']'
    try:
        return labels.get(int(actions), str(actions))
    except Exception:
        return str(actions)


def _semantic_llm_output(raw_output):
    """Return a readable label without changing the decoded model response.

    A response containing exactly one arrow direction is labelled with that
    direction and retains its whitespace-normalized raw text in parentheses.
    Two integer tokens are displayed as a pixel target. Mixed arrow directions
    and every other non-empty response are explicitly marked ``UNKNOWN``.
    """
    text = ' '.join(str(raw_output or '').split())
    if not text:
        return 'UNKNOWN (empty)'
    if text.upper() == 'STOP':
        return 'STOP'

    numeric_tokens = text.split()
    if len(numeric_tokens) == 2 and all(token.lstrip('+-').isdigit() for token in numeric_tokens):
        return f'PIXEL_TARGET={text}'

    arrow_labels = {
        '←': 'TURN_LEFT',
        '→': 'TURN_RIGHT',
        '↑': 'GO_STRAIGHT',
        '↓': 'GO_BACK',
    }
    arrows = [character for character in text if character in arrow_labels]
    if arrows and len(set(arrows)) == 1:
        return f'{arrow_labels[arrows[0]]} ({text})'
    return f'UNKNOWN ({text})'


def _font_supports_overlay_glyphs(font):
    """Check that all four arrows have non-empty, distinct rendered glyphs."""
    glyph_rasters = []
    for glyph in '←↑→↓':
        mask = font.getmask(glyph)
        if mask.getbbox() is None:
            return False
        glyph_rasters.append((mask.size, bytes(mask)))
    return len(set(glyph_rasters)) == 4


def _load_overlay_font(size=12, candidates=None):
    """Load a concrete TrueType font with real arrow glyphs or fail loudly."""
    attempted = []
    for path in candidates or OVERLAY_FONT_CANDIDATES:
        attempted.append(path)
        if not os.path.isfile(path):
            continue
        try:
            font = ImageFont.truetype(path, size)
        except Exception:
            continue
        if _font_supports_overlay_glyphs(font):
            return font
    raise RuntimeError(f'no usable InternNav overlay TTF with arrow glyphs; tried={attempted}')


def _get_overlay_font(size=12):
    font = _overlay_font_cache.get(size)
    if font is None:
        font = _load_overlay_font(size=size)
        _overlay_font_cache[size] = font
    return font


def _text_width(draw, text, font):
    left, _top, right, _bottom = draw.textbbox((0, 0), text, font=font)
    return right - left


def _fit_prefix_by_pixel_width(draw, text, font, max_width):
    low, high, best = 1, len(text), 0
    while low <= high:
        middle = (low + high) // 2
        if _text_width(draw, text[:middle], font) <= max_width:
            best = middle
            low = middle + 1
        else:
            high = middle - 1
    return best


def _fit_text_with_ellipsis(draw, text, font, max_width):
    ellipsis = '…'
    normalized = ' '.join(str(text or '').split())
    if _text_width(draw, normalized + ellipsis, font) <= max_width:
        return normalized + ellipsis
    prefix_length = _fit_prefix_by_pixel_width(draw, normalized, font, max_width - _text_width(draw, ellipsis, font))
    return normalized[:prefix_length].rstrip() + ellipsis


def _wrap_text_by_pixel_width(draw, text, font, max_width, max_lines=3):
    """Whitespace-normalize and wrap text using measured glyph widths."""
    if max_width <= 0 or max_lines <= 0:
        raise ValueError('max_width and max_lines must be positive')
    words = ' '.join(str(text or '').split()).split()
    if not words:
        return []

    lines = []
    current = ''
    for word in words:
        candidate = f'{current} {word}'.strip()
        if _text_width(draw, candidate, font) <= max_width:
            current = candidate
            continue
        if current:
            lines.append(current)
            current = ''
        remainder = word
        while remainder and _text_width(draw, remainder, font) > max_width:
            prefix_length = _fit_prefix_by_pixel_width(draw, remainder, font, max_width)
            if prefix_length <= 0:
                raise ValueError('max_width is narrower than one rendered glyph')
            lines.append(remainder[:prefix_length])
            remainder = remainder[prefix_length:]
        current = remainder
    if current:
        lines.append(current)

    if len(lines) > max_lines:
        visible = lines[:max_lines]
        visible[-1] = _fit_text_with_ellipsis(draw, visible[-1], font, max_width)
        return visible
    return lines


def _extract_xy_pairs(values):
    points = []
    if not isinstance(values, (list, tuple)):
        return points
    for item in values:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            try:
                points.append((float(item[0]), float(item[1])))
            except Exception:
                continue
    return points


def _draw_polyline(draw, points, origin, scale, color, width=3):
    if len(points) < 2:
        return
    projected = []
    ox, oy = origin
    for x, y in points:
        # Robot frame: +x forward. Draw forward upward and +y to the left.
        projected.append((int(ox - y * scale), int(oy - x * scale)))
    try:
        draw.line(projected, fill=color, width=width)
        for px, py in projected[-3:]:
            draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=color)
    except Exception:
        pass


def _publish_debug_overlay(response, *, odom_infer=None, rgb_image=None, trajectory=None, mode='unknown'):
    global last_overlay_publish_time
    if manager is None or manager.debug_overlay_pub is None:
        return
    now = time.time()
    min_period = 1.0 / max(float(getattr(manager, 'visualization_rate_hz', 5.0) or 5.0), 0.1)
    if now - last_overlay_publish_time < min_period:
        return
    if rgb_image is None:
        return

    # Resolve the font before the broad rendering guard: a missing or glyph-less
    # font is a configuration error and must not degrade into PIL's silent tofu.
    font = _get_overlay_font(size=12)

    try:
        base = np.asarray(rgb_image, dtype=np.uint8)
        image = PIL_Image.fromarray(base).convert('RGB')
        draw = ImageDraw.Draw(image, 'RGBA')
        width, height = image.size

        debug = response.get('debug') if isinstance(response, dict) else {}
        trajectory_points = (
            _extract_xy_pairs(trajectory or response.get('output_trajectory') or response.get('trajectory'))
            if isinstance(response, dict)
            else []
        )
        discrete_action = response.get('discrete_action') if isinstance(response, dict) else None
        pixel_goal = response.get('output_pixel', response.get('pixel_goal')) if isinstance(response, dict) else None

        lines = [
            'InternNav real HTTP async agent overlay',
            f"System-1/action: mode={mode} control={current_control_mode.name} v={desired_v:.3f} w={desired_w:.3f}",
            f"System-1/traj: len={len(trajectory_points)} endpoint={_short_json(trajectory_points[-1] if trajectory_points else None, 64)}",
            f"System-2/output: discrete={_action_label(discrete_action)} pixel={_short_json(pixel_goal, 64)}",
            f"HTTP idx={http_idx} request_cnt={getattr(manager, 'request_cnt', 0)} server={float((debug or {}).get('server_compute_sec') or 0.0):.2f}s",
        ]
        if debug and debug.get('llm_output'):
            lines.append('LLM: ' + _semantic_llm_output(debug.get('llm_output')))
        if debug:
            lines.append(
                'pending: '
                f"S1_latent={bool(debug.get('system1_output_latent_pending'))} "
                f"S1_action={bool(debug.get('system1_output_action_pending'))} "
                f"S2_ep={debug.get('system2_episode_idx')}"
            )

        line_step = 16
        instruction_lines = _wrap_text_by_pixel_width(
            draw,
            f'Instruction: {latest_instruction}',
            font,
            max_width=width - 24,
            max_lines=3,
        )
        body_y = 10 + len(instruction_lines) * line_step + 6
        visible_lines = lines[:7]
        panel_h = body_y + len(visible_lines) * line_step + 8
        draw.rectangle((0, 0, width, panel_h), fill=(0, 0, 0, 184), outline=(0, 220, 255, 255), width=2)
        for idx, line in enumerate(instruction_lines):
            draw.text((12, 10 + idx * line_step), line, fill=(180, 255, 180, 255), font=font)
        for idx, line in enumerate(visible_lines):
            draw.text((12, body_y + idx * line_step), line, fill=(255, 255, 255, 255), font=font)

        # Draw the latest System-1 local trajectory below the instruction panel.
        inset_size = min(160, max(60, height - panel_h - 20))
        inset = (width - inset_size - 10, panel_h + 10, width - 10, min(height - 10, panel_h + 10 + inset_size))
        draw.rectangle(inset, fill=(0, 0, 0, 148), outline=(255, 200, 0, 255), width=2)
        cx = (inset[0] + inset[2]) // 2
        cy = inset[3] - 18
        draw.line((cx, inset[1] + 10, cx, inset[3] - 8), fill=(80, 80, 80, 255), width=1)
        draw.line((inset[0] + 10, cy, inset[2] - 10, cy), fill=(80, 80, 80, 255), width=1)
        draw.polygon([(cx, cy - 10), (cx - 7, cy + 7), (cx + 7, cy + 7)], fill=(255, 80, 80, 255))
        draw.text((inset[0] + 8, inset[1] + 6), 'S1 traj', fill=(255, 220, 0, 255), font=font)
        _draw_polyline(draw, trajectory_points, (cx, cy), 28.0, (0, 220, 255, 255), width=3)

        if pixel_goal and isinstance(pixel_goal, (list, tuple)) and len(pixel_goal) >= 2:
            try:
                px, py = float(pixel_goal[0]), float(pixel_goal[1])
                # Accept normalized [0,1] or image-space pixel coordinates.
                if 0.0 <= px <= 1.0 and 0.0 <= py <= 1.0:
                    px, py = px * width, py * height
                draw.ellipse((px - 8, py - 8, px + 8, py + 8), outline=(255, 255, 0, 255), width=3)
                draw.line((px - 14, py, px + 14, py), fill=(255, 255, 0, 255), width=2)
                draw.line((px, py - 14, px, py + 14), fill=(255, 255, 0, 255), width=2)
            except Exception:
                pass

        msg = manager.cv_bridge.cv2_to_imgmsg(np.asarray(image, dtype=np.uint8), encoding='rgb8')
        msg.header.stamp = manager.get_clock().now().to_msg()
        msg.header.frame_id = 'internnav_debug_overlay'
        manager.debug_overlay_pub.publish(msg)
        if manager.action_overlay_pub is not None:
            manager.action_overlay_pub.publish(msg)
        last_overlay_publish_time = now
    except Exception as exc:
        print(f"failed to publish InternNav debug overlay: {exc!r}")


def planning_thread():
    global trajs_in_world, last_readiness_log_time

    while True:
        start_time = time.time()
        desired_time = max(float(planning_period_sec), 0.01)
        time.sleep(0.05)

        # Snapshot the frame and its epoch atomically with lifecycle resets.
        with manager.runtime_lock:
            if not manager.new_image_arrived:
                time.sleep(0.01)
                continue
            request_epoch = manager.runtime_epoch
            manager.new_image_arrived = False
            rgb_depth_rw_lock.acquire_read()
            rgb_bytes = copy.deepcopy(manager.rgb_bytes)
            depth_bytes = copy.deepcopy(manager.depth_bytes)
            infer_rgb = copy.deepcopy(manager.rgb_image)
            infer_depth = copy.deepcopy(manager.depth_image)
            rgb_time = manager.rgb_time
            rgb_depth_rw_lock.release_read()
            odom_rw_lock.acquire_read()
            min_diff = 1e10
            # time_diff = 1e10
            odom_infer = None
            for odom in manager.odom_queue:
                diff = abs(odom[0] - rgb_time)
                if diff < min_diff:
                    min_diff = diff
                    odom_infer = copy.deepcopy(odom[1])
                    # time_diff = odom[0] - rgb_time
            # odom_time = manager.odom_timestamp
            odom_rw_lock.release_read()

        missing = _readiness_missing(odom_infer, rgb_bytes, depth_bytes)
        if not missing:
            global frame_data
            frame_data[http_idx] = {
                'infer_rgb': copy.deepcopy(infer_rgb),
                'infer_depth': copy.deepcopy(infer_depth),
                'infer_odom': copy.deepcopy(odom_infer),
            }
            if len(frame_data) > 100:
                del frame_data[min(frame_data.keys())]
            camera_pose = None
            if odom_infer is not None:
                x_, y_, yaw_ = odom_infer[0], odom_infer[1], odom_infer[2]
                camera_pose = [
                    [float(np.cos(yaw_)), float(-np.sin(yaw_)), 0.0, float(x_)],
                    [float(np.sin(yaw_)), float(np.cos(yaw_)), 0.0, float(y_)],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            try:
                next_request_id = http_idx + 1
                _publish_status(
                    'planning_request_started',
                    emit_trace=False,
                    request_id=next_request_id,
                    planning_period_sec=desired_time,
                    odom=odom_infer,
                    rgb_time=rgb_time,
                )
                response = dual_sys_eval(
                    rgb_bytes,
                    depth_bytes,
                    None,
                    url=http_url,
                    instruction=latest_instruction,
                    pose=odom_infer,
                    camera_pose=camera_pose,
                    intrinsic=latest_intrinsic,
                    look_down=force_look_down,
                    expected_epoch=request_epoch,
                    planning_trace_context={
                        'planning_period_sec': desired_time,
                        'odom': odom_infer,
                        'rgb_time': rgb_time,
                    },
                )
                response_kind = _classify_dual_system_response(response)
                debug = response.get('debug', {}) if isinstance(response, dict) else {}
                _write_trace(
                    'planning_response_received',
                    request_id=next_request_id,
                    planning_period_sec=desired_time,
                    elapsed_sec=time.time() - start_time,
                    response_kind=response_kind,
                    system2_episode_idx=debug.get('system2_episode_idx') if isinstance(debug, dict) else None,
                    system1_output_latent_pending=debug.get('system1_output_latent_pending')
                    if isinstance(debug, dict)
                    else None,
                    system1_output_action_pending=debug.get('system1_output_action_pending')
                    if isinstance(debug, dict)
                    else None,
                )
            except StaleEpisodeResult:
                _write_trace('stale_episode_response_discarded', epoch=request_epoch)
                continue
            except Exception as exc:
                print(f"skip planning after HTTP inference error: {exc!r}")
                with manager.runtime_lock:
                    if request_epoch != manager.runtime_epoch:
                        continue
                    _publish_status('exception', error=repr(exc))
                    _stop_robot('http_inference_error')
                time.sleep(0.5)
                continue

            with manager.runtime_lock:
                if request_epoch != manager.runtime_epoch:
                    _write_trace('stale_episode_response_discarded', epoch=request_epoch)
                    continue
                manager.publish_model_output(response)

                if (
                    isinstance(response, dict)
                    and str(response.get('status', '') or '') == 'internvla_realworld_http_error'
                ):
                    print('official InternNav server returned a safe zero-action error; keeping the episode active')
                    _publish_status(
                        'adapter_exception',
                        terminal=False,
                        error=(response.get('debug') or {}).get('error'),
                        raw_response=response,
                    )
                    _stop_robot('internnav_server_error')
                    time.sleep(0.1)
                    continue

                global current_control_mode
                traj_len = 0.0
                if 'trajectory' in response or 'output_trajectory' in response:
                    trajectory = response.get('output_trajectory', response.get('trajectory'))
                    if not trajectory or len(trajectory) <= 3:
                        print(f"skip invalid/short trajectory response: {trajectory}")
                        _publish_status('invalid_or_short_trajectory', trajectory=trajectory, raw_response=response)
                        _stop_robot('invalid_or_short_trajectory')
                        time.sleep(0.1)
                        continue
                    trajs_in_world = []
                    odom = odom_infer
                    traj_len = np.linalg.norm(trajectory[-1][:2])
                    print(f"traj len {traj_len}")
                    for i, traj in enumerate(trajectory):
                        if i < 3:
                            continue
                        x_, y_, yaw_ = odom[0], odom[1], odom[2]

                        w_T_b = np.array(
                            [
                                [np.cos(yaw_), -np.sin(yaw_), 0, x_],
                                [np.sin(yaw_), np.cos(yaw_), 0, y_],
                                [0.0, 0.0, 1.0, 0],
                                [0.0, 0.0, 0.0, 1.0],
                            ]
                        )
                        w_P = (w_T_b @ (np.array([traj[0], traj[1], 0.0, 1.0])).T)[:2]
                        trajs_in_world.append(w_P)
                    trajs_in_world = np.array(trajs_in_world)
                    print(f"{time.time()} update traj")

                    manager.last_trajs_in_world = trajs_in_world
                    mpc_rw_lock.acquire_write()
                    global mpc
                    if mpc is None:
                        mpc = Mpc_controller(
                            np.array(trajs_in_world),
                            desired_v=mpc_reference_velocity,
                            v_max=mpc_max_linear_velocity,
                            w_max=mpc_max_angular_velocity,
                        )
                    else:
                        mpc.update_ref_traj(np.array(trajs_in_world))
                    manager.request_cnt += 1
                    mpc_rw_lock.release_write()
                    current_control_mode = ControlMode.MPC_Mode
                    _publish_debug_overlay(
                        response,
                        odom_infer=odom_infer,
                        rgb_image=infer_rgb,
                        trajectory=trajectory,
                        mode='trajectory',
                    )
                    _publish_status(
                        'trajectory',
                        trajectory_len=len(trajectory),
                        trajectory_endpoint=trajectory[-1],
                        trajectory_norm=traj_len,
                    )
                elif 'discrete_action' in response:
                    actions = response['discrete_action']
                    if actions == [0] or actions == 0:
                        print('official InternNav client received STOP/no-action; publishing zero velocity')
                        _publish_debug_overlay(
                            response,
                            odom_infer=odom_infer,
                            rgb_image=infer_rgb,
                            trajectory=None,
                            mode='stop',
                        )
                        terminal_model_stop = _is_terminal_model_stop_response(response)
                        _publish_status(
                            'stop' if terminal_model_stop else 'nonterminal_zero_action',
                            terminal=terminal_model_stop,
                            termination_reason='model_stop' if terminal_model_stop else None,
                            discrete_action=actions,
                            raw_response=response,
                        )
                        _stop_robot('internnav_stop')
                        if terminal_model_stop:
                            # Match VLN-CE semantics: symbolic STOP terminates the
                            # environment episode. Arena consumes the latched status
                            # and records whether the final pose was actually a task
                            # success; do not keep asking the model after STOP.
                            manager.episode_started = False
                    elif actions != [5] and actions != [9]:
                        manager.incremental_change_goal(actions)
                        current_control_mode = ControlMode.PID_Mode
                        _publish_debug_overlay(
                            response,
                            odom_infer=odom_infer,
                            rgb_image=infer_rgb,
                            trajectory=None,
                            mode='discrete_action',
                        )
                        _publish_status('discrete_action', discrete_action=actions)
                else:
                    _publish_debug_overlay(
                        response,
                        odom_infer=odom_infer,
                        rgb_image=infer_rgb,
                        trajectory=None,
                        mode='unknown_response',
                    )
                    _publish_status('unknown_response', raw_response=response)
        else:
            now = time.time()
            if now - last_readiness_log_time > 2.0:
                print(f"skip planning until real inputs are ready; missing={missing}")
                _publish_status('required_inputs_not_ready', missing_inputs=missing)
                last_readiness_log_time = now
            time.sleep(0.1)

        time.sleep(max(0, desired_time - (time.time() - start_time)))


class Go2Manager(Node):
    def __init__(self, args):
        super().__init__('go2_manager')
        self.runtime_lock = threading.RLock()
        self.runtime_epoch = 0
        self.last_clock_ns = None
        self.last_rgb_time = 0.0

        sensor_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)
        rgb_down_sub = Subscriber(self, Image, args.rgb_topic, qos_profile=sensor_qos)
        depth_down_sub = Subscriber(self, Image, args.depth_topic, qos_profile=sensor_qos)

        self.syncronizer = EpochImageSynchronizer([rgb_down_sub, depth_down_sub], self)
        self.syncronizer.registerCallback(self.rgb_depth_down_callback)
        self.clock_sub = self.create_subscription(Clock, '/clock', self.clock_callback, sensor_qos)
        self.odom_sub = self.create_subscription(Odometry, args.odom_topic, self.odom_callback, sensor_qos)
        instruction_qos = QoSProfile(depth=1)
        instruction_qos.reliability = ReliabilityPolicy.RELIABLE
        instruction_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.instruction_sub = self.create_subscription(String, args.instruction_topic, self.instruction_callback, instruction_qos)
        self.camera_info_sub = self.create_subscription(CameraInfo, args.camera_info_topic, self.camera_info_callback, sensor_qos)
        goal_qos = QoSProfile(depth=1)
        goal_qos.reliability = ReliabilityPolicy.RELIABLE
        goal_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.navigation_goal_sub = self.create_subscription(
            PoseStamped,
            args.navigation_goal_topic,
            self.navigation_goal_callback,
            goal_qos,
        )
        eval_ready_qos = QoSProfile(depth=1)
        eval_ready_qos.reliability = ReliabilityPolicy.RELIABLE
        eval_ready_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.eval_ready_sub = self.create_subscription(String, args.eval_ready_topic, self.eval_ready_callback, eval_ready_qos)
        self.task_reset_sub = self.create_subscription(Int16, args.task_reset_topic, self.task_reset_callback, 10)
        self.scenario_reset_sub = None
        if args.scenario_reset_topic and args.scenario_reset_topic != args.task_reset_topic:
            self.scenario_reset_sub = self.create_subscription(Int16, args.scenario_reset_topic, self.task_reset_callback, 10)

        # publisher
        self.control_pub = self.create_publisher(Twist, args.cmd_vel_topic, 5)
        status_qos = QoSProfile(depth=1)
        status_qos.reliability = ReliabilityPolicy.RELIABLE
        status_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.status_pub = self.create_publisher(String, args.status_topic, status_qos) if args.status_topic else None
        self.model_output_pub = self.create_publisher(String, args.model_output_topic, 10) if args.model_output_topic else None
        self.visualization_rate_hz = max(float(args.visualization_rate_hz), 0.1)
        self.debug_overlay_pub = None
        self.action_overlay_pub = None
        if args.enable_visualization and args.visualization_topic:
            self.debug_overlay_pub = self.create_publisher(Image, args.visualization_topic, 10)
        if args.enable_visualization and args.action_visualization_topic:
            self.action_overlay_pub = self.create_publisher(Image, args.action_visualization_topic, 10)

        # class member variable
        self.cv_bridge = CvBridge()
        self.rgb_image = None
        self.rgb_bytes = None
        self.depth_image = None
        self.depth_bytes = None
        self.rgb_forward_image = None
        self.rgb_forward_bytes = None
        self.new_image_arrived = False
        self.new_vis_image_arrived = False
        self.rgb_time = 0.0

        self.odom = None
        self.linear_vel = 0.0
        self.angular_vel = 0.0
        self.request_cnt = 0
        self.odom_cnt = 0
        self.odom_queue = deque(maxlen=50)
        self.odom_timestamp = 0.0

        self.last_s2_step = -1
        self.last_trajs_in_world = None
        self.last_all_trajs_in_world = None
        self.homo_odom = None
        self.homo_goal = None
        self.vel = None
        self.last_instruction = ''
        self.episode_started = False
        self.eval_ready_episode = None

        self.publish_status(
            {
                'status': 'client_ready',
                'http_idx': http_idx,
                'request_cnt': self.request_cnt,
                'odom_cnt': self.odom_cnt,
                'desired_v': desired_v,
                'desired_w': desired_w,
                'control_mode': current_control_mode.name,
                'policy_init': policy_init,
                'debug': {
                    'ready': True,
                    'episode_started': self.episode_started,
                    'rgb_topic': args.rgb_topic,
                    'depth_topic': args.depth_topic,
                    'odom_topic': args.odom_topic,
                    'instruction_topic': args.instruction_topic,
                    'task_reset_topic': args.task_reset_topic,
                    'scenario_reset_topic': args.scenario_reset_topic,
                    'navigation_goal_topic': args.navigation_goal_topic,
                    'eval_ready_topic': args.eval_ready_topic,
                    'visualization_topic': args.visualization_topic,
                    'action_visualization_topic': args.action_visualization_topic,
                    'visualization_rate_hz': self.visualization_rate_hz,
                },
            }
        )
        _write_trace(
            'client_ready',
            ready=True,
            episode_started=self.episode_started,
            rgb_topic=args.rgb_topic,
            depth_topic=args.depth_topic,
            odom_topic=args.odom_topic,
            instruction_topic=args.instruction_topic,
            task_reset_topic=args.task_reset_topic,
            scenario_reset_topic=args.scenario_reset_topic,
            navigation_goal_topic=args.navigation_goal_topic,
            eval_ready_topic=args.eval_ready_topic,
            visualization_topic=args.visualization_topic,
            action_visualization_topic=args.action_visualization_topic,
            visualization_rate_hz=self.visualization_rate_hz,
        )

    def clock_callback(self, msg):
        stamp = msg.clock.sec * 1_000_000_000 + msg.clock.nanosec
        previous, self.last_clock_ns = self.last_clock_ns, stamp
        if previous is not None and stamp < previous:
            self.episode_started = False
            self.eval_ready_episode = None
            self.reset_runtime_state('clock_rewind')

    def reset_runtime_state(self, reason):
        with self.runtime_lock:
            self.runtime_epoch += 1
            # message_filters holds this same lock while pairing/calling back.
            # Clear the queues before the image cache, so no old pair survives.
            with self.syncronizer.lock:
                for queue in self.syncronizer.queues:
                    queue.clear()
            self.last_rgb_time = self.last_depth_time = 0.0
            _reset_policy_state(reason)
            rgb_depth_rw_lock.acquire_write()
            try:
                self.rgb_image = None
                self.rgb_bytes = None
                self.depth_image = None
                self.depth_bytes = None
                self.rgb_forward_image = None
                self.rgb_forward_bytes = None
                self.new_image_arrived = False
                self.new_vis_image_arrived = False
                self.rgb_time = self.depth_time = 0.0
            finally:
                rgb_depth_rw_lock.release_write()
            odom_rw_lock.acquire_write()
            try:
                self.odom = None
                self.odom_queue.clear()
                self.odom_timestamp = 0.0
                self.linear_vel = 0.0
                self.angular_vel = 0.0
                self.homo_odom = None
                self.homo_goal = None
                self.vel = None
            finally:
                odom_rw_lock.release_write()
            self.request_cnt = 0
            self.odom_cnt = 0
            self.last_s2_step = -1
            self.last_trajs_in_world = None
            self.last_all_trajs_in_world = None
            self.stop_motion(reason)

    def stop_motion(self, reason='stop'):
        self.homo_goal = self.homo_odom.copy() if self.homo_odom is not None else None
        print(f"publish zero cmd_vel: {reason}")
        self.move(0.0, 0.0, 0.0)

    def publish_status(self, payload):
        if self.status_pub is None:
            return
        msg = String()
        msg.data = json.dumps(payload, default=_json_default, ensure_ascii=False)
        self.status_pub.publish(msg)

    def publish_model_output(self, response):
        if self.model_output_pub is None:
            return
        msg = String()
        msg.data = json.dumps(response, default=_json_default, ensure_ascii=False)
        self.model_output_pub.publish(msg)

    def rgb_forward_callback(self, rgb_msg):
        raw_image = self.cv_bridge.imgmsg_to_cv2(rgb_msg, 'rgb8')[:, :, :]
        self.rgb_forward_image = raw_image
        image = PIL_Image.fromarray(self.rgb_forward_image)
        image_bytes = io.BytesIO()
        image.save(image_bytes, format='JPEG')
        image_bytes.seek(0)
        self.rgb_forward_bytes = image_bytes
        self.new_vis_image_arrived = True
        self.new_image_arrived = True

    def rgb_depth_down_callback(self, rgb_msg, depth_msg):
        raw_image = self.cv_bridge.imgmsg_to_cv2(rgb_msg, 'rgb8')[:, :, :]
        self.rgb_image = raw_image
        image = PIL_Image.fromarray(self.rgb_image)
        image_bytes = io.BytesIO()
        image.save(image_bytes, format='JPEG')
        image_bytes.seek(0)

        raw_depth = self.cv_bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
        raw_depth[np.isnan(raw_depth)] = 0
        raw_depth[np.isinf(raw_depth)] = 0
        if raw_depth.dtype == np.uint16:
            self.depth_image = raw_depth.astype(np.float32) / 1000.0
        else:
            self.depth_image = raw_depth.astype(np.float32)
        self.depth_image -= 0.0
        self.depth_image[np.where(self.depth_image < 0)] = 0
        depth = (np.clip(self.depth_image * 10000.0, 0, 65535)).astype(np.uint16)
        depth = PIL_Image.fromarray(depth)
        depth_bytes = io.BytesIO()
        depth.save(depth_bytes, format='PNG')
        depth_bytes.seek(0)

        rgb_depth_rw_lock.acquire_write()
        self.rgb_bytes = image_bytes

        self.rgb_time = rgb_msg.header.stamp.sec + rgb_msg.header.stamp.nanosec / 1.0e9
        self.last_rgb_time = self.rgb_time

        self.depth_bytes = depth_bytes
        self.depth_time = depth_msg.header.stamp.sec + depth_msg.header.stamp.nanosec / 1.0e9
        self.last_depth_time = self.depth_time

        rgb_depth_rw_lock.release_write()

        self.new_vis_image_arrived = True
        self.new_image_arrived = True

    def instruction_callback(self, msg):
        global latest_instruction
        instruction = str(msg.data or '')
        if instruction and instruction != self.last_instruction:
            self.last_instruction = instruction
            latest_instruction = instruction
            self.reset_runtime_state('instruction_changed')
        else:
            latest_instruction = instruction

    def task_reset_callback(self, msg):
        reset_episode = getattr(msg, 'data', None)
        # /task_reset and /eval_ready are published back-to-back by Arena on
        # different subscriptions.  DDS can deliver eval_ready(stage=episode,
        # ready=true) before the matching task_reset sample.  In that ordering,
        # clearing episode_started here leaves the client permanently gated
        # until the next episode.  Treat a task_reset for the already-ready
        # episode as a late boundary notification and keep the ready state.
        if self.episode_started and self.eval_ready_episode == reset_episode:
            _publish_status(
                'task_reset_after_episode_ready',
                ready=True,
                episode_started=True,
                task_reset=reset_episode,
            )
            return

        self.episode_started = False
        self.reset_runtime_state(f'task_reset:{getattr(msg, "data", "")})')
        _publish_status(
            'resetting',
            ready=False,
            episode_started=self.episode_started,
            task_reset=reset_episode,
        )

    def navigation_goal_callback(self, msg):
        if not self.episode_started:
            return
        _publish_status(
            'navigation_goal_seen',
            ready=True,
            episode_started=self.episode_started,
            goal={
                'x': float(msg.pose.position.x),
                'y': float(msg.pose.position.y),
            },
        )

    def eval_ready_callback(self, msg):
        try:
            payload = json.loads(msg.data or '{}')
        except Exception:
            return
        if payload.get('stage') != 'episode':
            return
        ready = bool(payload.get('ready'))
        episode = payload.get('episode')
        reason = str((payload.get('details') or {}).get('reason', ''))
        if not ready:
            self.episode_started = False
            self.eval_ready_episode = None
            self.reset_runtime_state(f'eval_ready:false:{reason}')
            _publish_status('resetting', ready=False, episode_started=False, reason=reason, episode=episode)
            return
        self.reset_runtime_state(f'eval_ready:true:{reason}')
        self.eval_ready_episode = episode
        self.episode_started = True
        _publish_status('episode_ready', ready=True, episode_started=True, reason=reason, episode=episode)

    def camera_info_callback(self, msg):
        global latest_intrinsic
        if len(msg.k) >= 9:
            latest_intrinsic = [
                [float(msg.k[0]), float(msg.k[1]), float(msg.k[2])],
                [float(msg.k[3]), float(msg.k[4]), float(msg.k[5])],
                [float(msg.k[6]), float(msg.k[7]), float(msg.k[8])],
            ]

    def odom_callback(self, msg):
        self.odom_cnt += 1
        odom_rw_lock.acquire_write()
        zz = msg.pose.pose.orientation.z
        ww = msg.pose.pose.orientation.w
        yaw = math.atan2(2 * zz * ww, 1 - 2 * zz * zz)
        self.odom = [msg.pose.pose.position.x, msg.pose.pose.position.y, yaw]
        odom_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec / 1.0e9
        self.odom_queue.append((odom_stamp, copy.deepcopy(self.odom)))
        self.odom_timestamp = odom_stamp
        self.linear_vel = msg.twist.twist.linear.x
        self.angular_vel = msg.twist.twist.angular.z
        odom_rw_lock.release_write()

        R0 = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        self.homo_odom = np.eye(4)
        self.homo_odom[:2, :2] = R0
        self.homo_odom[:2, 3] = [msg.pose.pose.position.x, msg.pose.pose.position.y]
        self.vel = [msg.twist.twist.linear.x, msg.twist.twist.angular.z]

        if self.odom_cnt == 1:
            self.homo_goal = self.homo_odom.copy()

    def incremental_change_goal(self, actions):
        if self.homo_goal is None:
            raise ValueError("Please initialize homo_goal before change it!")
        homo_goal = self.homo_odom.copy()
        for each_action in actions:
            if each_action == 0:
                pass
            elif each_action == 1:
                yaw = math.atan2(homo_goal[1, 0], homo_goal[0, 0])
                homo_goal[0, 3] += 0.25 * np.cos(yaw)
                homo_goal[1, 3] += 0.25 * np.sin(yaw)
            elif each_action == 2:
                angle = math.radians(15)
                rotation_matrix = np.array(
                    [[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]]
                )
                homo_goal[:3, :3] = np.dot(rotation_matrix, homo_goal[:3, :3])
            elif each_action == 3:
                angle = -math.radians(15.0)
                rotation_matrix = np.array(
                    [[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]]
                )
                homo_goal[:3, :3] = np.dot(rotation_matrix, homo_goal[:3, :3])
        self.homo_goal = homo_goal

    def move(self, vx, vy, vyaw):
        request = Twist()
        request.linear.x = vx
        request.linear.y = 0.0
        request.angular.z = vyaw

        self.control_pub.publish(request)


def parse_args():
    parser = argparse.ArgumentParser(description='InternVLA-N1 realworld ROS2 HTTP client')
    parser.add_argument('--url', default='http://127.0.0.1:5801/eval_dual')
    parser.add_argument('--rgb-topic', default='/camera/camera/color/image_raw')
    parser.add_argument('--depth-topic', default='/camera/camera/aligned_depth_to_color/image_raw')
    parser.add_argument('--odom-topic', default='/odom_bridge')
    parser.add_argument('--cmd-vel-topic', default='/cmd_vel_bridge')
    parser.add_argument('--instruction-topic', default='/task_generator_node/vln_instruction')
    parser.add_argument('--camera-info-topic', default='/camera/camera/color/camera_info')
    parser.add_argument('--navigation-goal-topic', default='/task_generator_node/Ai2_Bot2/episode_goal_pose')
    parser.add_argument('--eval-ready-topic', default='/task_generator_node/eval_ready')
    parser.add_argument('--task-reset-topic', default='/task_generator_node/task_reset')
    parser.add_argument('--scenario-reset-topic', default='')
    parser.add_argument('--status-topic', default='')
    parser.add_argument('--model-output-topic', default='')
    parser.add_argument('--visualization-topic', default='')
    parser.add_argument('--action-visualization-topic', default='')
    parser.add_argument('--visualization-rate-hz', type=float, default=5.0)
    parser.add_argument(
        '--planning-rate-hz',
        type=float,
        default=0.0,
        help='Outer realworld client /eval_dual request rate. Defaults to the upstream 0.3s period.',
    )
    parser.add_argument(
        '--planning-period-sec',
        type=float,
        default=0.3,
        help='Outer realworld client /eval_dual request period. This is not the System-2 cadence.',
    )
    parser.add_argument(
        '--inference-rate-hz',
        type=float,
        default=0.0,
        help='Deprecated alias for --planning-rate-hz.',
    )
    parser.add_argument('--enable-visualization', action='store_true')
    parser.add_argument('--disable-visualization', dest='enable_visualization', action='store_false')
    parser.set_defaults(enable_visualization=False)
    parser.add_argument('--trace-path', default='')
    parser.add_argument('--look-down', action='store_true')
    # --- Robot output velocity limits ------------------------------------- #
    # See the block at the top of this file for which of these actually binds.
    parser.add_argument(
        '--mpc-max-linear-velocity',
        type=float,
        default=MPC_MAX_LINEAR_VELOCITY,
        help=(
            'Ceiling on the linear velocity the MPC may command, in m/s '
            f'(default {MPC_MAX_LINEAR_VELOCITY}). This is the limit that '
            'actually binds: 95.6%% of 43,931 banked MPC control ticks published '
            'exactly 0.4000, because the robot is nearly always catching up to a '
            'reference that starts ahead of it. Raise --mpc-reference-velocity '
            'alongside it, or the gain is given back once the robot converges '
            'onto its path.'
        ),
    )
    parser.add_argument(
        '--mpc-reference-velocity',
        type=float,
        default=MPC_REFERENCE_VELOCITY,
        help=(
            'MPC reference-point spacing, upstream desired_v, in m/s '
            f'(default {MPC_REFERENCE_VELOCITY}). Not a velocity command: it '
            'reaches the solver only as desired_v * ref_gap * T, the arc length '
            'between reference points. It sets the speed once the robot is ON '
            'its reference; while catching up, --mpc-max-linear-velocity is what '
            'limits the command.'
        ),
    )
    parser.add_argument(
        '--mpc-max-angular-velocity',
        type=float,
        default=MPC_MAX_ANGULAR_VELOCITY,
        help=(
            'Bound on the angular velocity the MPC may command, in rad/s '
            f'(default {MPC_MAX_ANGULAR_VELOCITY}). Binding: 20.9 %% of all '
            'commanded rotation in the four banked runs was issued exactly on '
            'this bound. Do not exceed 1.2 while --mpc-max-linear-velocity is '
            '0.6 -- Isaac clips the wheel command at that point.'
        ),
    )
    parser.add_argument(
        '--pid-max-angular-velocity',
        type=float,
        default=PID_MAX_ANGULAR_VELOCITY,
        help=(
            'Clamp on the angular velocity the discrete-action/PID path may '
            f'command, in rad/s (default {PID_MAX_ANGULAR_VELOCITY}). This is '
            'the ceiling that governs the largest share of turning: 59.8 %% of '
            'all commanded rotation in the four banked runs was issued exactly '
            'on it, because the discrete +-15 deg turn tokens are served here. '
            'Same 1.2 wheel-clip caveat as --mpc-max-angular-velocity.'
        ),
    )
    parser.add_argument(
        '--pid-max-linear-velocity',
        type=float,
        default=PID_MAX_LINEAR_VELOCITY,
        help=(
            'Clamp on the linear velocity the discrete-action/PID path may '
            f'command, in m/s (default {PID_MAX_LINEAR_VELOCITY}). Currently '
            'inert -- that path never translates today; see the note beside '
            'PID_MAX_LINEAR_VELOCITY. Use --mpc-max-linear-velocity to change '
            'how fast the robot moves.'
        ),
    )
    args, ros_args = parser.parse_known_args()
    return args, ros_args


if __name__ == '__main__':
    args, ros_args = parse_args()
    http_url = args.url
    force_look_down = bool(args.look_down)
    trace_path = args.trace_path
    if float(args.planning_rate_hz or 0.0) > 0.0:
        planning_period_sec = 1.0 / max(float(args.planning_rate_hz), 0.01)
    elif float(args.inference_rate_hz or 0.0) > 0.0:
        planning_period_sec = 1.0 / max(float(args.inference_rate_hz), 0.01)
    else:
        planning_period_sec = max(float(args.planning_period_sec), 0.01)
    # Apply before the threads start, so no tick can run against a half-applied
    # configuration. trace_path is already set above, so the velocity_config
    # record is the first thing in the trace and a reader never has to infer
    # whether a setting was picked up.
    velocity_config = apply_velocity_config(args)
    print(f'official InternNav client velocity limits: {velocity_config}')
    _write_trace('velocity_config', **velocity_config)
    control_thread_instance = threading.Thread(target=control_thread)
    planning_thread_instance = threading.Thread(target=planning_thread)
    control_thread_instance.daemon = True
    planning_thread_instance.daemon = True
    rclpy.init(args=ros_args)

    try:
        manager = Go2Manager(args)

        control_thread_instance.start()
        planning_thread_instance.start()

        rclpy.spin(manager)
    except KeyboardInterrupt:
        pass
    except ExternalShutdownException:
        pass
    finally:
        manager.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
