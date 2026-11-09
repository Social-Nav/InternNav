#!/usr/bin/env python3
"""Recompute geometric parquet labels without rerunning dataset conversion.

This script recomputes geometric labels on already downsampled converted data:
  - action
  - goal.<camera_setting>
  - relative_goal_frame_id.<camera_setting>
  - meta/episodes_stats.jsonl and meta/info.json

It reads camera poses from existing parquet files and depth PNGs from the converted
dataset. It does not regenerate RGB/depth images or preview videos, does not run VLM
instruction annotation, and never deletes source files.

The input parquet is already sampled at 3 FPS:
    python relabel_geometry.py \
        --data-path src/social_gen/traj_data/grscenes/grscenes_24 \
        --fps 3 \
        --fwd-speed-thresh 0.1 \
        --yaw-speed-thresh-deg 15

The script does not sample rows again. It does not modify frame_index, timestamp, index,
RGB images, depth PNGs, preview videos, raw files, task mappings, or instruction text.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

try:
    from .process_raw_to_dataset import (
        CAMERA_PITCH_DEG,
        cam_to_robot_footprint,
        discretize_actions,
        farthest_visible_goal,
        intrinsics,
    )
except ImportError:
    from process_raw_to_dataset import (
        CAMERA_PITCH_DEG,
        cam_to_robot_footprint,
        discretize_actions,
        farthest_visible_goal,
        intrinsics,
    )


def _setting_from_table(table: pa.Table) -> str:
    matches = [
        name[len("pose."):]
        for name in table.column_names
        if name.startswith("pose.")
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one pose.<setting> column, found {matches}")
    return matches[0]


def _as_pose_array(table: pa.Table, setting: str) -> np.ndarray:
    values = table.column(f"pose.{setting}").to_pylist()
    return np.asarray(values, dtype=np.float64).reshape(-1, 4, 4)


def _episode_ids(data_path: Path) -> list[int]:
    ids = set()
    for path in data_path.glob("data/chunk-*/episode_*.parquet"):
        match = re.fullmatch(r"episode_(\d+)\.parquet", path.name)
        if match:
            ids.add(int(match.group(1)))
    return sorted(ids)


def _depth_dir(data_path: Path, ep_id: int, setting: str) -> Path:
    return data_path / "videos" / f"chunk-{ep_id // 1000:03d}" / f"observation.images.depth.{setting}"


def _load_depth_frames(path: Path, ep_id: int, n_frames: int, depth_scale: float) -> np.ndarray:
    pattern = re.compile(rf"episode_{ep_id:06d}_(\d+)\.png$")
    found = sorted(
        (int(match.group(1)), candidate)
        for candidate in path.glob(f"episode_{ep_id:06d}_*.png")
        if (match := pattern.fullmatch(candidate.name))
    )
    if len(found) != n_frames:
        raise ValueError(
            f"{path}: found {len(found)} depth frames, expected {n_frames}"
        )
    frames = np.stack([np.asarray(iio.imread(candidate)) for _, candidate in found])
    if np.issubdtype(frames.dtype, np.integer):
        return frames.astype(np.float32) / depth_scale
    return frames.astype(np.float32)


def _replace_column(table: pa.Table, name: str, values, type_: pa.DataType | None = None) -> pa.Table:
    # Reuse the existing field type, especially fixed-size goal lists, so the relabeled
    # parquet remains compatible with the dataset schema.
    if name in table.column_names:
        type_ = table.schema.field(name).type
    if type_ is None:
        raise ValueError(f"Cannot infer parquet type for new column {name}")
    column = pa.array(values, type=type_)
    index = table.column_names.index(name) if name in table.column_names else table.num_columns
    if name in table.column_names:
        return table.set_column(index, name, column)
    return table.append_column(name, column)


def _replace_existing(table: pa.Table, name: str, values) -> pa.Table:
    return _replace_column(table, name, values)


def relabel_episode(data_path: Path, ep_id: int, cfg) -> tuple[pa.Table, dict]:
    parquet_path = data_path / "data" / f"chunk-{ep_id // 1000:03d}" / f"episode_{ep_id:06d}.parquet"
    table = pq.read_table(parquet_path)
    setting = _setting_from_table(table)
    input_n_frames = table.num_rows
    stride = cfg.input_fps / cfg.fps
    if abs(stride - round(stride)) > 1e-9:
        raise ValueError("input-fps / fps must be an integer for deterministic downsampling")
    stride = int(round(stride))
    if stride < 1:
        raise ValueError("input-fps must be greater than or equal to fps")
    sample_indices = np.arange(0, input_n_frames, stride, dtype=np.int64)
    table = table.take(pa.array(sample_indices))
    camera_poses = _as_pose_array(table, setting)
    n_frames = table.num_rows
    depth = _load_depth_frames(
        _depth_dir(data_path, ep_id, setting), ep_id, input_n_frames, cfg.depth_scale
    )
    depth = depth[sample_indices]
    if depth.shape[1:] != (480, 640):
        height, width = depth.shape[1:]
    else:
        height, width = 480, 640

    fx, fy, cx, cy = intrinsics(width, height, cfg.hfov)
    robot_poses = camera_poses @ cam_to_robot_footprint(CAMERA_PITCH_DEG)
    xyyaw = np.column_stack((
        robot_poses[:, 0, 3],
        robot_poses[:, 1, 3],
        np.arctan2(robot_poses[:, 1, 0], robot_poses[:, 0, 0]),
    ))
    actions = discretize_actions(
        xyyaw,
        cfg.fwd_speed_thresh / cfg.fps,
        np.radians(cfg.yaw_speed_thresh_deg / cfg.fps),
    )

    goals, relative_ids = [], []
    for frame_idx in range(n_frames):
        goal, relative_id = farthest_visible_goal(
            camera_poses,
            frame_idx,
            depth[frame_idx],
            fx, fy, cx, cy,
            cfg.lookahead,
            cfg.margin,
            cfg.min_ground_dist,
            cfg.ground_z,
            cfg.flip_v,
            cfg.depth_is_euclidean,
            xyyaw[:, :2],
            cfg.max_goal_distance,
        )
        if goal is None or relative_id < 3:
            goals.append([-1, -1])
            relative_ids.append(-1)
        else:
            goals.append([int(goal[0]), int(goal[1])])
            relative_ids.append(int(relative_id))

    table = _replace_existing(table, "action", actions.tolist())
    table = _replace_column(
        table, f"goal.{setting}", goals
    )
    table = _replace_column(
        table,
        f"relative_goal_frame_id.{setting}",
        relative_ids,
        None,
    )
    # Same-directory replacement keeps a failed write from leaving a partial parquet.
    with tempfile.NamedTemporaryFile(
        dir=parquet_path.parent, prefix=f".{parquet_path.name}.", suffix=".tmp", delete=False
    ) as temporary:
        temp_path = Path(temporary.name)
    try:
        pq.write_table(table, temp_path)
        os.replace(temp_path, parquet_path)
    finally:
        temp_path.unlink(missing_ok=True)

    return table, {
        "episode": ep_id,
        "input_frames": input_n_frames,
        "frames": n_frames,
        "sample_indices": sample_indices.tolist(),
        "goals": sum(relative_id > 0 for relative_id in relative_ids),
        "actions": {int(value): int(np.count_nonzero(actions == value)) for value in (-1, 0, 1, 2, 3)},
    }


def _feature_stats(values, count=None):
    array = np.asarray(values, dtype=np.float64)
    if count is None:
        count = len(values)
    return {
        "min": np.nanmin(array, axis=0).tolist(),
        "max": np.nanmax(array, axis=0).tolist(),
        "mean": np.nanmean(array, axis=0).tolist(),
        "std": np.nanstd(array, axis=0).tolist(),
        "count": [count],
    }


def _episode_stats(table: pa.Table, ep_id: int, setting: str, index_offset: int) -> dict:
    stats = {}
    for name in ("action", f"pose.{setting}", f"goal.{setting}",
                 f"relative_goal_frame_id.{setting}", "timestamp", "frame_index",
                 "episode_index", "index", "task_index"):
        if name in table.column_names:
            stats[name] = _feature_stats(table.column(name).to_pylist(), table.num_rows)
    if "index" not in table.column_names:
        stats["index"] = _feature_stats(
            list(range(index_offset, index_offset + table.num_rows)), table.num_rows
        )
    return {"episode_index": ep_id, "stats": stats}


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(__import__("json").dumps(row, ensure_ascii=False) + "\n")
    os.replace(temp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", required=True, help="A converted world or grscenes root directory")
    parser.add_argument("--input-fps", type=float, default=30.0, help="Original parquet sampling rate")
    parser.add_argument("--fps", type=float, default=3.0, help="Output sampling rate")
    parser.add_argument("--fwd-speed-thresh", type=float, default=0.1, help="Forward threshold in m/s")
    parser.add_argument("--yaw-speed-thresh-deg", type=float, default=15.0, help="Turn threshold in deg/s")
    parser.add_argument("--hfov", type=float, default=90.0, help="Fallback horizontal FOV in degrees")
    parser.add_argument("--depth-scale", type=float, default=1000.0, help="Depth PNG units per metre")
    parser.add_argument("--flip-v", action="store_true")
    parser.add_argument("--lookahead", type=float, default=5.0, help="Goal search arc length in metres")
    parser.add_argument("--max-goal-distance", type=float, default=4.0)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--min-ground-dist", type=float, default=1.0)
    parser.add_argument("--ground-z", type=float, default=0.0)
    parser.add_argument("--depth-is-euclidean", action="store_true")
    cfg = parser.parse_args()

    if cfg.input_fps <= 0 or cfg.fps <= 0 or cfg.input_fps < cfg.fps:
        parser.error("input-fps must be >= fps, and both must be positive")
    if cfg.fwd_speed_thresh < 0 or cfg.yaw_speed_thresh_deg < 0:
        parser.error("thresholds must be non-negative")
    root = Path(cfg.data_path).expanduser().resolve()
    if not root.is_dir():
        parser.error(f"data path does not exist: {root}")
    if _episode_ids(root):
        scenes = [root]
    else:
        scenes = sorted(
            path for path in root.iterdir()
            if path.is_dir() and _episode_ids(path)
        )
    if not scenes:
        parser.error(f"no converted parquet episodes found under {root}")

    print(f"Processing {len(scenes)} world(s), {cfg.input_fps:g} -> {cfg.fps:g} FPS")
    for data_path in scenes:
        episodes = _episode_ids(data_path)
        print(f"\n[{data_path.name}] {len(episodes)} episode(s)")
        tables = []
        for ep_id in episodes:
            table, result = relabel_episode(data_path, ep_id, cfg)
            tables.append((ep_id, table, _setting_from_table(table)))
            print(
                f"  episode_{ep_id:06d}: {result['frames']} frames, "
                f"{result['goals']} goals, actions={result['actions']}"
            )

        meta_dir = data_path / "meta"
        stats_rows = []
        total_frames = 0
        for ep_id, table, setting in tables:
            # Deliberately preserve existing frame_index, timestamp, and index values
            # from the sampled source rows; they remain useful for tracing back to 30 FPS.
            parquet_path = data_path / "data" / f"chunk-{ep_id // 1000:03d}" / f"episode_{ep_id:06d}.parquet"
            with tempfile.NamedTemporaryFile(
                dir=parquet_path.parent, prefix=f".{parquet_path.name}.", suffix=".tmp", delete=False
            ) as temporary:
                temp_path = Path(temporary.name)
            try:
                pq.write_table(table, temp_path)
                os.replace(temp_path, parquet_path)
            finally:
                temp_path.unlink(missing_ok=True)
            stats_rows.append(_episode_stats(table, ep_id, setting, 0))
            total_frames += table.num_rows

        episodes_path = meta_dir / "episodes.jsonl"
        if episodes_path.exists():
            import json
            episode_rows = [json.loads(line) for line in episodes_path.read_text().splitlines() if line.strip()]
            lengths = {ep_id: table.num_rows for ep_id, table, _ in tables}
            for row in episode_rows:
                if row.get("episode_index") in lengths:
                    row["length"] = lengths[row["episode_index"]]
            _write_jsonl(episodes_path, episode_rows)

        stats_path = meta_dir / "episodes_stats.jsonl"
        if stats_path.parent.exists():
            _write_jsonl(stats_path, stats_rows)

        info_path = meta_dir / "info.json"
        if info_path.exists():
            import json
            info = json.loads(info_path.read_text())
            info["fps"] = cfg.fps
            info["total_frames"] = total_frames
            info["splits"] = {"train": f"0:{len(episodes)}"}
            info_path.write_text(json.dumps(info, indent=4, ensure_ascii=False) + "\n")

    print("Done. Downsampled parquet and geometry metadata were rewritten; "
          "media, raw files, tasks, and instruction text were untouched.")


if __name__ == "__main__":
    main()
