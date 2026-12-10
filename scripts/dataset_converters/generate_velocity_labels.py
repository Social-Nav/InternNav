#!/usr/bin/env python3
"""Generate single-step robot velocity labels from LeRobot pose/timestamp data.

For every row in an episode, the label describes the motion from the current
row to the next row.  The output is ``[x_linear, z_angular]`` in the current
robot frame, in m/s and rad/s.  The final row of every episode is invalid.

The source pose convention matches internvla_n1_lerobot_dataset.py: the stored
matrix is a camera pose and is converted to a robot pose before taking the
relative transform.  Use --pose-is-robot-world when the stored matrices are
already robot poses in the world frame.

python scripts/dataset_converters/generate_velocity_labels.py \
  --input-root social_gen/traj_data/grscenes \
  --output-root social_gen/traj_data/grscenes_velocity \
  --height 132 \
  --pitch 30
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def camera_to_robot(camera_deg: float | None) -> np.ndarray:
    """Return the camera-to-robot transform used by the dataset loader."""
    robot_to_camera = np.array(
        [[0.0, 0.0, 1.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    if camera_deg is not None:
        r = math.radians(camera_deg)
        tilt = np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, math.cos(-r), -math.sin(-r), 0.0],
             [0.0, math.sin(-r), math.cos(-r), 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        robot_to_camera = robot_to_camera @ tilt
    return np.linalg.inv(robot_to_camera)


def wrap_angle(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def velocity_labels(
    poses: np.ndarray,
    timestamps: np.ndarray,
    camera_deg: float | None,
    max_abs_x_linear: float,
    max_abs_z_angular: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute current-frame body twist labels for consecutive pose samples."""
    n = len(poses)
    labels = np.zeros((n, 2), dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    if n < 2:
        return labels, valid

    transform = np.eye(4) if camera_deg is None else camera_to_robot(camera_deg)
    robot_poses = poses @ transform
    for i in range(n - 1):
        dt = float(timestamps[i + 1] - timestamps[i])
        if not np.isfinite(dt) or dt <= 1e-6:
            continue
        relative = np.linalg.inv(robot_poses[i]) @ robot_poses[i + 1]
        dx, dy = float(relative[0, 3]), float(relative[1, 3])
        dtheta = float(math.atan2(relative[1, 0], relative[0, 0]))

        # SE(2) logarithm: this gives the constant body-frame twist whose
        # integration produces the measured relative transform.  x_linear is
        # the commanded forward component; lateral residual is intentionally
        # ignored because the target cmd_vel is [x, z].
        if abs(dtheta) < 1e-6:
            vx = dx / dt
        else:
            a = math.sin(dtheta) / dtheta
            b = (1.0 - math.cos(dtheta)) / dtheta
            det = a * a + b * b
            vx = (a * dx + b * dy) / det / dt
        omega = dtheta / dt
        if not np.isfinite(vx) or not np.isfinite(omega):
            continue
        if abs(vx) > max_abs_x_linear or abs(omega) > max_abs_z_angular:
            continue
        labels[i] = (vx, omega)
        valid[i] = True
    return labels, valid


def process_parquet(
    src: Path,
    dst: Path,
    pose_column: str,
    camera_deg: float | None,
    max_abs_x_linear: float,
    max_abs_z_angular: float,
) -> tuple[int, int, float, float, float]:
    table = pq.read_table(src)
    if pose_column not in table.column_names or "timestamp" not in table.column_names:
        raise ValueError(f"{src}: requires columns {pose_column!r} and 'timestamp'")
    poses = np.asarray(table[pose_column].to_pylist(), dtype=np.float64)
    timestamps = np.asarray(table["timestamp"].to_numpy(zero_copy_only=False), dtype=np.float64)
    labels, valid = velocity_labels(
        poses, timestamps, camera_deg, max_abs_x_linear, max_abs_z_angular
    )

    table = table.append_column("velocity_target", pa.array(labels.tolist(), type=pa.list_(pa.float32(), 2)))
    table = table.append_column("velocity_valid", pa.array(valid.tolist(), type=pa.bool_()))
    table = table.append_column("velocity_dt", pa.array(
        np.r_[np.diff(timestamps), np.nan].astype(np.float32), type=pa.float32()
    ))
    dst.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, dst, compression="zstd")
    dts = np.diff(timestamps)
    dts = dts[np.isfinite(dts) & (dts > 0)]
    median_dt = float(np.median(dts)) if len(dts) else float("nan")
    max_linear = float(np.max(np.abs(labels[valid, 0]))) if valid.any() else 0.0
    max_angular = float(np.max(np.abs(labels[valid, 1]))) if valid.any() else 0.0
    return len(table), int(valid.sum()), median_dt, max_linear, max_angular


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True, help="Dataset root containing scene directories")
    parser.add_argument("--output-root", type=Path, required=True, help="New root; source data is never overwritten")
    parser.add_argument("--height", type=int, default=132)
    parser.add_argument("--pitch", type=int, default=30)
    parser.add_argument("--camera-deg", type=float, default=30.0)
    parser.add_argument("--pose-is-robot-world", action="store_true", help="Do not apply camera-to-robot conversion")
    parser.add_argument("--max-abs-x-linear", type=float, default=3.0, help="Reject larger speeds (m/s)")
    parser.add_argument("--max-abs-z-angular", type=float, default=8.0, help="Reject larger yaw rates (rad/s)")
    args = parser.parse_args()

    args.input_root = args.input_root.resolve()
    args.output_root = args.output_root.resolve()
    if args.output_root.is_relative_to(args.input_root):
        raise ValueError('output root must not be inside input root')
    sources = sorted(args.input_root.glob("*/data/chunk-*/episode_*.parquet"))
    if not sources:
        raise ValueError(f'No episode parquet files found under {args.input_root}')
    if args.output_root.exists():
        raise FileExistsError(f"output root already exists: {args.output_root}")
    args.output_root.mkdir(parents=True)
    setting = f"{args.height}cm_{args.pitch}deg"
    pose_column = f"pose.{setting}"
    camera_deg = None if args.pose_is_robot_world else args.camera_deg

    total_rows = total_valid = 0
    episode_median_dts = []
    for src in sources:
        relative = src.relative_to(args.input_root)
        rows, valid, median_dt, max_linear, max_angular = process_parquet(
            src,
            args.output_root / relative,
            pose_column,
            camera_deg,
            args.max_abs_x_linear,
            args.max_abs_z_angular,
        )
        total_rows += rows
        total_valid += valid
        episode_median_dts.append(median_dt)
        print(
            f"{relative}: {rows} rows, {valid} valid labels, median dt={median_dt:.6f}s, "
            f"valid max |v|={max_linear:.3f}m/s |omega|={max_angular:.3f}rad/s"
        )

    # Copy metadata and all non-parquet assets so the generated root can be
    # used as a drop-in dataset root for training.
    for src in args.input_root.rglob("*"):
        if src.is_dir() or src.suffix == ".parquet":
            continue
        dst = args.output_root / src.relative_to(args.input_root)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    print(json.dumps({
        "rows": total_rows,
        "valid": total_valid,
        "pose_column": pose_column,
        "median_episode_dt_s": float(np.nanmedian(episode_median_dts)) if episode_median_dts else None,
        "valid_fraction": total_valid / total_rows if total_rows else 0.0,
    }, indent=2))


if __name__ == "__main__":
    main()
