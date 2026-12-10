"""Per-observation single-step velocity supervision for InternVLA-N1."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import transformers
from PIL import Image
from torch.utils.data import Dataset

from .internvla_n1_lerobot_dataset import (
    IGNORE_INDEX,
    TRAJ_TOKEN_INDEX,
    data_list,
    get_rope_index_2,
    get_rope_index_25,
    preprocess_qwen_2_visual,
    select_trajectory_frame_offsets,
)


def read_velocity_episode(path, length, setting):
    ref_col = f'relative_goal_frame_id.{setting}'
    goal_col = f'goal.{setting}'
    table = pq.read_table(path, columns=['velocity_target', 'velocity_valid', ref_col, goal_col])
    targets = np.asarray(table['velocity_target'].to_pylist(), dtype=np.float32)
    flags = table['velocity_valid'].to_pylist()
    if targets.shape != (length, 2) or len(flags) != length:
        raise ValueError(f'{path}: velocity labels must have shape ({length}, 2)')
    if any(not isinstance(flag, bool) for flag in flags):
        raise ValueError(f'{path}: velocity_valid must contain non-null booleans')
    valid = np.asarray(flags, dtype=bool)
    if not np.isfinite(targets[valid]).all():
        raise ValueError(f'{path}: non-finite valid velocity labels')
    targets[~valid] = 0
    goals = table[goal_col].to_pylist()
    ref_ids = table[ref_col].to_pylist()
    return targets, valid, np.asarray(ref_ids, dtype=np.int64), np.asarray(goals, dtype=np.int64)


def _read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


class VelocityDataset(Dataset):
    """All sampled frames; pixel-goal and discrete action labels are unused."""

    def __init__(self, tokenizer: transformers.PreTrainedTokenizer, data_args):
        self.tokenizer = tokenizer
        self.data_args = data_args
        self.num_history = data_args.num_history
        self.model_type = data_args.model_type
        self.get_rope_index = get_rope_index_25 if self.model_type in ('internvla-n1', 'qwen2.5vl') else get_rope_index_2
        self.samples = []
        self.targets = []
        self.goal_coords = []
        step = data_args.sample_step
        if step <= 0:
            raise ValueError('sample_step must be positive')

        for config in data_list(data_args.vln_dataset_use.split(',')):
            root = Path(data_args.vln_data_path or config['data_path'])
            height, p1, p2 = config['height'], config['pitch_1'], config['pitch_2']
            setting = f'{height}cm_{p2}deg'
            for meta in sorted(root.glob('*/meta/episodes.jsonl')):
                scene = meta.parent.parent
                for episode in _read_jsonl(meta):
                    ep_id, length = episode['episode_index'], episode['length']
                    chunk = f"chunk-{ep_id // 1000:03d}"
                    parquet = scene / 'data' / chunk / f'episode_{ep_id:06d}.parquet'
                    targets, valid, ref_ids, goals = read_velocity_episode(parquet, length, setting)
                    video = scene / 'videos' / chunk
                    for instruction in episode['tasks'][0].split('<INSTRUCTION_SEP>'):
                        for ref_frame in range(0, length, step):
                            relative_id = int(ref_ids[ref_frame])
                            if relative_id < 0:
                                offsets = np.arange(min(step, length - ref_frame), dtype=np.int64)
                            else:
                                interval_len = min(relative_id, length - ref_frame - 1)
                                offsets = select_trajectory_frame_offsets(interval_len, max_frames=12)
                            for offset in offsets:
                                frame = ref_frame + int(offset)
                                coords = goals[ref_frame].tolist() if relative_id >= 0 else None
                                self.samples.append((video, ep_id, height, p1, instruction, ref_frame, frame))
                                self.targets.append((targets[frame], valid[frame]))
                                self.goal_coords.append(coords)
        if not self.samples or not any(valid for _, valid in self.targets):
            raise ValueError(f'No velocity episodes found under {data_args.vln_data_path}')

    def __len__(self):
        return len(self.samples)

    def _image_tensor(self, image):
        processed = self.data_args.image_processor.preprocess(image, return_tensors='pt')
        pixels = processed['pixel_values']
        if isinstance(pixels, list):
            pixels = pixels[0]
        return pixels, processed['image_grid_thw'][0]

    def __getitem__(self, index):
        video, ep_id, height, pitch, instruction, ref_frame, frame = self.samples[index]
        image_path = video / f'observation.images.rgb.{height}cm_{pitch}deg' / f'episode_{ep_id:06d}_{frame}.jpg'
        reference_path = video / f'observation.images.rgb.{height}cm_{pitch}deg' / f'episode_{ep_id:06d}_{ref_frame}.jpg'
        with Image.open(image_path) as image:
            current = image.convert('RGB')
        with Image.open(reference_path) as image:
            reference = image.convert('RGB')
        history_ids = (np.unique(np.linspace(0, ref_frame - 1, self.num_history, dtype=np.int32)).tolist()
                       if ref_frame else [])
        prompt = 'You are an autonomous navigation assistant. Your task is to <instruction>. Where should you go next to stay on track? These are your historical observations: <history>. <image>.'
        prompt = prompt.replace('<instruction>', instruction).replace('<history>', '<image>\n' * len(history_ids))
        conversation = [[{'from': 'human', 'value': prompt}]]
        image_tensors, grids = [], []
        for history_id in history_ids:
            with Image.open(video / f'observation.images.rgb.{height}cm_{pitch}deg' /
                            f'episode_{ep_id:06d}_{history_id}.jpg') as image:
                tensor, grid = self._image_tensor(image.convert('RGB'))
            image_tensors.append(tensor)
            grids.append(grid)
        reference_tensor, reference_grid = self._image_tensor(reference)
        image_tensors.append(reference_tensor)
        grids.append(reference_grid)
        coords = self.goal_coords[index]
        response = f'{coords[0]} {coords[1]}' if coords is not None else 'STOP'
        conversation[0].append({'from': 'gpt', 'value': response})

        merged = [grid.prod() // self.data_args.image_processor.merge_size**2 for grid in grids]
        data = preprocess_qwen_2_visual(conversation, self.tokenizer, grid_thw_image=merged)
        position_ids, _ = self.get_rope_index(
            self.data_args.image_processor.merge_size, data['input_ids'], image_grid_thw=torch.stack(grids)
        )
        ids = data['input_ids'].squeeze(0)
        labels = data['labels'].squeeze(0)
        velocity_target, velocity_valid = self.targets[index]
        ref_rgb = torch.from_numpy(np.asarray(reference.resize((224, 224))).copy()).float() / 255.0
        rgb = torch.from_numpy(np.asarray(current.resize((224, 224))).copy()).float() / 255.0
        ref_depth_path = video / f'observation.images.depth.{height}cm_{pitch}deg' / f'episode_{ep_id:06d}_{ref_frame}.png'
        depth_path = video / f'observation.images.depth.{height}cm_{pitch}deg' / f'episode_{ep_id:06d}_{frame}.png'
        with Image.open(ref_depth_path) as image:
            ref_depth = torch.from_numpy(np.asarray(image.resize((224, 224), Image.Resampling.NEAREST)).copy()).float() / 1000.0
        with Image.open(depth_path) as image:
            depth = torch.from_numpy(np.asarray(image.resize((224, 224), Image.Resampling.NEAREST)).copy()).float() / 1000.0
        ref_depth.clamp_(max=5.0)
        depth.clamp_(max=5.0)
        return {
            'input_ids': ids.unsqueeze(0),
            'labels': labels.unsqueeze(0),
            'position_ids': position_ids,
            'attention_mask': [len(ids)],
            'pixel_values': torch.cat(image_tensors),
            'image_grid_thw': torch.stack(grids),
            'traj_images': torch.stack([ref_rgb, rgb]),
            'traj_depths': torch.stack([ref_depth, depth]),
            'velocity_target': torch.tensor(velocity_target, dtype=torch.float32),
            'velocity_valid': torch.tensor(velocity_valid, dtype=torch.bool),
        }
