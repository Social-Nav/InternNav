import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from internnav.dataset.trajectory_utils import (
    interpolate_and_resample_trajectory,
    resample_trajectory_arclength,
    select_trajectory_frame_offsets,
)


def test_frame_offsets_cover_goal_interval_and_are_bounded():
    offsets = select_trajectory_frame_offsets(30, max_frames=12)

    assert len(offsets) == 12
    assert offsets[0] == 0
    assert offsets[-1] == 29
    assert np.all(np.diff(offsets) > 0)


def test_frame_offsets_handle_short_goals():
    np.testing.assert_array_equal(select_trajectory_frame_offsets(3, max_frames=12), [0, 1, 2])
    np.testing.assert_array_equal(select_trajectory_frame_offsets(0, max_frames=12), [])


def test_arclength_resampling_interpolates_sparse_logged_poses():
    # Logged poses are 0.25m apart, while labels are requested every 0.1m.
    points = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0]])

    result = resample_trajectory_arclength(points, sample_length=6, interval=0.1)

    np.testing.assert_allclose(result[:, 0], [0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    np.testing.assert_allclose(result[:, 1:], 0.0)


def test_arclength_resampling_keeps_start_on_in_place_rotation():
    points = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.2, 0.0, 0.5]])

    result = resample_trajectory_arclength(points, sample_length=3, interval=0.1)

    np.testing.assert_allclose(result[0], points[0])
    np.testing.assert_allclose(result[1:, 0], [0.1, 0.2])


def test_trajectory_labels_keep_fixed_arc_interval_and_scale_xy():
    poses = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0]])

    absolute, labels = interpolate_and_resample_trajectory(poses, predict_step_num=4)

    assert absolute.shape == (5, 2)
    assert labels.shape == (4, 3)
    np.testing.assert_allclose(labels[:, 0], 0.4)
    np.testing.assert_allclose(labels[:, 1:], 0.0)


def test_trajectory_labels_pad_short_path_with_zero_increments():
    poses = np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0]])

    _, labels = interpolate_and_resample_trajectory(poses, predict_step_num=4)

    assert labels.shape == (4, 3)
    assert np.count_nonzero(labels[1:]) == 0


def test_dense_continuous_steps_are_kept():
    # Continuous 30fps-like poses remain valid label input; no displacement
    # threshold is applied before arc-length interpolation.
    poses = np.column_stack(
        [np.arange(20, dtype=np.float64) * 0.016, np.zeros(20), np.zeros(20)]
    )

    _, labels = interpolate_and_resample_trajectory(poses, predict_step_num=4)

    assert np.count_nonzero(labels) > 0
