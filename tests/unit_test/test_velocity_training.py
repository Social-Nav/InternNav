"""CPU contract tests without importing the optional VLM/video dependencies."""

import ast
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]


def load_node(path, name, namespace):
    tree = ast.parse((ROOT / path).read_text())
    node = next(node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


def test_velocity_labels_validate_and_sanitize(tmp_path):
    read = load_node('internnav/dataset/velocity_dataset.py', 'read_velocity_episode', {'pq': pq, 'np': np})
    path = tmp_path / 'episode.parquet'
    pq.write_table(pa.table({'velocity_target': [[0., 0.], [float('nan'), 2.]],
                            'velocity_valid': [True, False],
                            'relative_goal_frame_id.132cm_30deg': [-1, -1],
                            'goal.132cm_30deg': [[-1, -1], [-1, -1]]}), path)
    targets, valid, ref_ids, goals = read(path, 2, '132cm_30deg')
    assert valid.tolist() == [True, False]
    assert np.isfinite(targets).all()
    with pytest.raises(ValueError):
        read(path, 3, '132cm_30deg')


@pytest.mark.parametrize('pixel_goal_only', [True, False])
def test_all_frames_including_short_episodes_are_indexed(tmp_path, pixel_goal_only):
    meta = tmp_path / 'scene/meta/episodes.jsonl'
    meta.parent.mkdir(parents=True)
    meta.touch()
    ns = dict(Dataset=object, transformers=SimpleNamespace(PreTrainedTokenizer=object), Path=Path,
              get_rope_index_25=None, get_rope_index_2=None, np=np,
              data_list=lambda _: [dict(data_path=str(tmp_path), height=132, pitch_1=30, pitch_2=30)],
              _read_jsonl=lambda _: [dict(episode_index=0, length=3, tasks=['navigate'])],
              read_velocity_episode=lambda *_: (np.array([[0., 1.], [0., 0.], [0., 0.]]),
                                                 np.array([True, True, False]),
                                                 np.array([-1, -1, -1]),
                                                 np.full((3, 2), -1)))
    cls = load_node('internnav/dataset/velocity_dataset.py', 'VelocityDataset', ns)
    args = SimpleNamespace(num_history=8, model_type='internvla-n1', sample_step=1,
                           vln_data_path=None, vln_dataset_use='test', pixel_goal_only=pixel_goal_only)
    dataset = cls(None, args)
    assert len(dataset.samples) == 3
    assert [item[-1] for item in dataset.samples] == [0, 1, 2]
    assert [bool(valid) for _, valid in dataset.targets] == [True, True, False]


def test_single_step_sigma_broadcast_and_mask_gradient():
    action = torch.randn(3, 1, 2)
    sigma = torch.rand(3, 1, 1)
    noisy = (1 - sigma) * action + sigma * torch.randn_like(action)
    assert noisy.shape == (3, 1, 2)
    pred = torch.ones_like(noisy, requires_grad=True)
    for valid in ([True, False, True], [False, False, False]):
        mask = torch.tensor(valid)[:, None, None]
        loss = (pred.square() * mask).sum() / mask.sum().clamp_min(1) / 2
        grad, = torch.autograd.grad(loss, pred, retain_graph=True)
        assert torch.isfinite(loss)
        assert not grad[~torch.tensor(valid)].any()


@pytest.mark.parametrize('relative_id', [-1, 0, 6])
def test_stride_three_preserves_frame_velocity_pairs(tmp_path, relative_id):
    meta = tmp_path / 'scene/meta/episodes.jsonl'
    meta.parent.mkdir(parents=True)
    meta.touch()
    targets = np.arange(14).reshape(7, 2)
    flags = np.array([True] * 6 + [False])
    goals = targets + 100
    ns = dict(Dataset=object, transformers=SimpleNamespace(PreTrainedTokenizer=object), Path=Path,
              get_rope_index_25=None, get_rope_index_2=None, np=np,
              data_list=lambda _: [dict(data_path=str(tmp_path), height=132, pitch_1=30, pitch_2=30)],
              _read_jsonl=lambda _: [dict(episode_index=0, length=7, tasks=['navigate'])],
              read_velocity_episode=lambda *_: (targets, flags, np.full(7, relative_id), goals))
    cls = load_node('internnav/dataset/velocity_dataset.py', 'VelocityDataset', ns)
    args = SimpleNamespace(num_history=8, model_type='internvla-n1', sample_step=3,
                           vln_data_path=None, vln_dataset_use='test')
    dataset = cls(None, args)
    assert [item[-2:] for item in dataset.samples] == [(0, 0), (3, 3), (6, 6)]
    np.testing.assert_array_equal([target for target, _ in dataset.targets], targets[::3])
    assert [bool(valid) for _, valid in dataset.targets] == [True, True, False]
    assert dataset.goal_coords == (goals[::3].tolist() if relative_id >= 0 else [None] * 3)


def test_velocity_collator_appends_queries_and_batches_targets():
    ns = dict(torch=torch, dataclass=dataclass, transformers=SimpleNamespace(PreTrainedTokenizer=object),
              Dict=Dict, List=List, Sequence=Sequence, Tuple=Tuple, IGNORE_INDEX=-100, TRAJ_TOKEN_INDEX=151667)
    path = 'internnav/dataset/internvla_n1_lerobot_dataset.py'
    load_node(path, 'pad_and_cat', ns)
    cls = load_node(path, 'DataCollatorForSupervisedDataset', ns)
    tokenizer = SimpleNamespace(model_max_length=32, pad_token_id=0)
    items = [dict(input_ids=torch.tensor([[1, 2, 3]]), labels=torch.full((1, 3), -100),
                  position_ids=torch.zeros(3, 1, 3, dtype=torch.long),
                  traj_images=torch.zeros(2, 4, 4, 3), velocity_target=torch.tensor([0., 1.]),
                  traj_depths=torch.zeros(2, 4, 4),
                  velocity_valid=torch.tensor(valid)) for valid in (True, False)]
    batch = cls(tokenizer)(items)
    assert batch['input_ids'].shape == (2, 7)
    assert batch['t_s_pos'] == [3, 3]
    assert batch['traj_images'].shape == (2, 2, 4, 4, 3)
    assert batch['velocity_target'].shape == (2, 2)
    assert batch['velocity_valid'].tolist() == [True, False]
    assert 'traj_poses' not in batch
