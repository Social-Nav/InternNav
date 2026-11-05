"""Frame-rate independent helpers for InternVLA-N1 trajectory supervision."""

import numpy as np


TRAJ_ARC_INTERVAL = 0.1


def select_trajectory_frame_offsets(goal_len, max_frames=12):
    """Select at most ``max_frames`` offsets that cover a goal interval.

    ``goal_len`` is expressed in frames of the already prepared dataset.  The
    returned offsets always refer to real frames; images and depth cannot be
    interpolated.  Selecting by coverage rather than a fixed frame stride keeps
    the temporal density from changing when the dataset is pre-sampled.
    """
    goal_len = int(goal_len)
    max_frames = int(max_frames)
    if goal_len <= 0:
        return np.empty(0, dtype=np.int32)
    if max_frames <= 0:
        raise ValueError(f"max_frames must be positive, got {max_frames}")

    count = min(goal_len, max_frames)
    return np.linspace(0, goal_len - 1, count, dtype=np.int32)


def resample_trajectory_arclength(points, sample_length=33, interval=TRAJ_ARC_INTERVAL):
    """Linearly resample a pose path at fixed XY arc-length intervals.

    The source poses remain the authority for the path.  Linear interpolation
    is only used when a requested arc-length location falls between two logged
    poses, which is important after offline frame-rate reduction.  Extra pose
    columns, such as yaw, are linearly interpolated as well, although the
    current action encoding intentionally derives heading from XY below.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 2:
        raise ValueError(f"expected (n, >=2) points, got {points.shape}")
    if sample_length <= 0:
        raise ValueError(f"sample_length must be positive, got {sample_length}")
    if interval <= 0:
        raise ValueError(f"interval must be positive, got {interval}")

    width = points.shape[1]
    if len(points) == 0:
        return np.zeros((sample_length, width), dtype=np.float64)
    if len(points) == 1:
        return np.tile(points[0], (sample_length, 1))

    segment_lengths = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    targets = np.minimum(np.arange(sample_length, dtype=np.float64) * interval, cumulative[-1])

    # np.interp expects a strictly increasing x-axis.  Keep the first pose at a
    # repeated arc-length location so an in-place turn cannot move the label
    # origin away from the requested start frame.
    unique_cumulative, source_indices = np.unique(cumulative, return_index=True)

    result = np.column_stack(
        [np.interp(targets, unique_cumulative, points[source_indices, column]) for column in range(width)]
    )
    result[0] = points[0]
    return result


def xy_to_delta_xyt(poses):
    """Convert absolute XY poses to [dx, dy, heading_delta] increments."""
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 2 or poses.shape[0] < 2 or poses.shape[1] < 2:
        raise ValueError(f"expected at least two poses with XY coordinates, got {poses.shape}")

    vectors = np.diff(poses[:, :2], axis=0)
    yaw = np.arctan2(vectors[:, 1], vectors[:, 0])
    delta_yaw = (np.diff(yaw) + np.pi) % (2 * np.pi) - np.pi
    delta_yaw = np.concatenate([[yaw[0]], delta_yaw])
    return np.concatenate([vectors, delta_yaw[:, None]], axis=1)


def interpolate_and_resample_trajectory(
    absolute_trajectories, predict_step_num=None, interval=TRAJ_ARC_INTERVAL
):
    """Build fixed-length System1 labels from the complete logged path.

    Unlike ``origin/main``, this keeps all poses, including small continuous
    steps, and uses piecewise-linear interpolation on cumulative XY arc length.
    """
    if predict_step_num is None or predict_step_num <= 0:
        raise ValueError(f"predict_step_num must be positive, got {predict_step_num}")
    if interval <= 0:
        raise ValueError(f"interval must be positive, got {interval}")

    trajectories = np.asarray(absolute_trajectories, dtype=np.float64)
    if trajectories.ndim != 2 or trajectories.shape[1] < 2:
        raise ValueError(f"expected (n, >=2) [x, y, ...], got {trajectories.shape}")

    resampled_trajectories = resample_trajectory_arclength(
        trajectories[..., :2],
        sample_length=predict_step_num + 1,
        interval=interval,
    )
    resampled_relative_poses = xy_to_delta_xyt(resampled_trajectories)
    resampled_relative_poses[:, 0:2] *= 4
    return resampled_trajectories, resampled_relative_poses


def clip_or_pad(arr, fixed_len):
    """Clip a 2-D trajectory or pad it with zero increments."""
    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2-D array, got {arr.shape}")
    if arr.shape[0] >= fixed_len:
        return arr[:fixed_len]
    pad = np.zeros((fixed_len - arr.shape[0], arr.shape[1]), dtype=arr.dtype)
    return np.concatenate([arr, pad], axis=0)
