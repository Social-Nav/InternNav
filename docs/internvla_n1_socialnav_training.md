# InternVLA-N1 微调流程（8×A100 80G / SocialGen）

面向已经对齐 InternNav LeRobot 格式的自有数据集。基础数据转换与 pixel-goal 标签生成不在本文范围内；新版 Stage2 的速度标签生成见第 9 节。

- 数据集 setting：`height=132`, `pitch_1=30`, `pitch_2=30` → 列名后缀 `132cm_30deg`
- 第 0-8 节：Stage1（微调 System 2），起点是官方 `InternRobotics/InternVLA-N1-System2`，
  脚本 `scripts/train/qwenvl_train/train_system2_socialgen.sh`
- 第 9 节：Stage2（冻结 System 2，训 System 1），脚本 `train_dual_system_socialgen.sh`，
  含 navdp / nextdit 切换要改的参数

---

## 0. 目录布局

所有路径都是**相对仓库根目录**的（`data_dict` 里的 `data_path`、脚本里的 `checkpoints/...`、
以及 `internvla_n1_arch.py:7` 硬编码的 `MODEL_PATH_TO = "checkpoints"`）。
训练必须 `cd` 到仓库根目录再启动。

```
InternNav/                                    ← 所有命令的 CWD
├── traj_data/
│   └── social_gen/grscenes/                  ← 你的数据集（data_dict 的 data_path）
│       ├── scene_001/
│       │   ├── meta/episodes.jsonl
│       │   ├── data/chunk-000/episode_000000.parquet
│       │   └── videos/chunk-000/
│       │       ├── observation.images.rgb.132cm_30deg/episode_000000_0.jpg
│       │       └── observation.images.depth.132cm_30deg/episode_000000_0.png
│       └── scene_002/ ...
├── checkpoints/
│   ├── qwen2.5-vl-n1s2-base/                 ← 官方 System2 权重（Stage1 起点）
│   ├── InternVLA-N1-System2-SocialGen/       ← Stage1 输出（自动创建）
│   ├── InternVLA-N1-DualVLN/                 ← Stage2 nextdit 的 System1 起点
│   ├── InternVLA-N1-w-NavDP/                 ← Stage2 navdp 的 System1 起点
│   ├── depth_anything_v2_metric_hypersim_vits.pth   ← Stage2 必需
│   └── InternVLA-N1-DualVLN-SocialGen/       ← Stage2 输出（自动创建）
└── scripts/train/qwenvl_train/
    ├── train_system2_socialgen.sh            ← Stage1
    └── train_dual_system_socialgen.sh        ← Stage2
```

数据或权重在别的挂载点时用软链接，不要改代码里的相对路径：

```bash
mkdir -p traj_data/social_gen
ln -s /mnt/data/my_socialnav        traj_data/social_gen/grscenes
ln -s /mnt/models/internvla_ckpts   checkpoints
```

### 目录命名的硬约束

`internvla_n1_trainer.py:195-227` 用**路径字符串**分派模型类，三个分支互斥：

| 路径小写后 | 命中 | 结果 |
|---|---|---|
| 含 `internvla-n1-system2` | `InternVLAN1ForCausalLM` | Stage1（`system1="none"`）会 `raise NotImplementedError` |
| 含 `qwen2.5`，不含上者 | `Qwen2_5_VLForConditionalGeneration` | ✅ Stage1 正确路径 |
| 两者都不含 | `Qwen2VLForConditionalGeneration` | ❌ 按 Qwen2-VL 加载，rope 用错 |

所以起点权重目录必须叫 `qwen2.5-vl-n1s2-base` 这类名字，**不能**直接传 HF hub id
`InternRobotics/InternVLA-N1-System2`（它本身含 `internvla-n1-system2`，必崩）。

反过来，Stage2 的 `system2_ckpt` 要求路径**含** `internvla-n1-system2`。
本文的输出目录 `InternVLA-N1-System2-SocialGen` 已满足，接 Stage2 时无需改名。

评测配置 `scripts/eval/configs/habitat_s2_cfg.py:9` 写死了 `checkpoints/InternVLA-N1-System2`，
需要时做个软链接即可，磁盘上只有一份权重。

---

## 1. 环境与权重

```bash
cd /path/to/InternNav

pip install -r requirements/internvla_n1.txt
pip install -e .

python -c "import torch, transformers, deepspeed; \
print(torch.__version__, torch.cuda.device_count(), transformers.__version__)"
# 期望: 2.x  8  4.5x.x
```

下载官方 System2 权重：

```bash
pip install -U "huggingface_hub[cli]"
export HF_ENDPOINT=https://hf-mirror.com          # 国内镜像，可选

hf download InternRobotics/InternVLA-N1-System2 \
  --local-dir checkpoints/qwen2.5-vl-n1s2-base

python -c "
import json; c=json.load(open('checkpoints/qwen2.5-vl-n1s2-base/config.json'))
print('arch:', c.get('architectures'))
print('hidden:', c.get('hidden_size') or c.get('text_config',{}).get('hidden_size'))"
```

`architectures` 应为 `["Qwen2_5_VLForConditionalGeneration"]`，hidden_size 应为 **3584**（7B）。
若 hidden_size 是 2048（3B），后续接 Stage2 会与 `cond_projector` 的硬编码 3584 维度冲突。

不需要 wandb 账号：脚本用 `--report_to tensorboard`，`tensorboard` 已在
`requirements/internvla_n1.txt` 中。

---

## 2. 注册数据集

已在 `internnav/dataset/internvla_n1_lerobot_dataset.py` 的 `data_dict` 顶部加入：

```python
SOCIALNAV_132CM_30_30 = {
    "data_path": "traj_data/social_gen/grscenes",
    "height": 132,
    "pitch_1": 30,
    "pitch_2": 30,
}
```

三个字段的用途（不是命令行参数，只能在这里改）：

- `height` + `pitch_2` → `setting = "132cm_30deg"`，决定读哪几列 parquet（`:854`）
- `pitch_1` → RGB 目录名 `observation.images.rgb.132cm_30deg`（`:1019`）
- `pitch_2` → lookdown 图与 depth 目录名（`:1022-1030`）

本例 `pitch_1 == pitch_2`，`replace` 是恒等操作，lookdown 与主观测是同一张图。
这与官方 `r2r_60cm_30_30` 的用法一致，是受支持的配置。

---

## 3. 启动前校验（关键）


### 3.1 为什么必须校验

`get_annotations_from_lerobot_data`（`:788-795`）在列名缺失时**只打印一行 warning**，
不抛异常也不填默认值，随后第 806 行引用未赋值的 `ep_poses`：

- 首个 episode 就缺列 → `UnboundLocalError` → 被 `:820` 的 `except Exception` 吞掉 → **整个 scene 静默丢弃**
- 部分 episode 缺列 → `ep_poses` 残留上一 episode 的值 → **数据静默错配，训练照跑**

两种情况都不会让训练崩，只会让你训出垃圾。所以先跑校验。

### 3.2 校验脚本

```bash
cd /path/to/InternNav

python - <<'EOF'
import os, json, glob
import pyarrow.parquet as pq

ROOT, H, P1, P2 = "traj_data/social_gen/grscenes", 132, 30, 30
setting = f"{H}cm_{P2}deg"
need = [f"pose.{setting}", f"goal.{setting}", f"relative_goal_frame_id.{setting}", "action"]

scenes = sorted(d for d in os.listdir(ROOT) if os.path.isdir(os.path.join(ROOT, d)))
print(f"setting = {setting} | {len(scenes)} scenes\n")

n_ep = n_bad = n_frames = n_goals = 0
for s in scenes:
    sp = os.path.join(ROOT, s)
    mp = os.path.join(sp, "meta", "episodes.jsonl")
    if not os.path.exists(mp):
        print(f"  [{s}] 缺 meta/episodes.jsonl"); n_bad += 1; continue

    eps = [json.loads(l) for l in open(mp)]
    for ep in eps:
        i = ep["episode_index"]
        pf = os.path.join(sp, "data", f"chunk-{i//1000:03d}", f"episode_{i:06d}.parquet")
        if not os.path.exists(pf):
            print(f"  [{s}] ep{i}: parquet 缺失"); n_bad += 1; continue

        df = pq.read_table(pf).to_pandas()
        missing = [c for c in need if c not in df.columns]
        if missing:
            print(f"  [{s}] ep{i}: 缺列 {missing}"); n_bad += 1; continue
        if len(df) != ep["length"]:
            print(f"  [{s}] ep{i}: length={ep['length']} 但 parquet {len(df)} 行"); n_bad += 1; continue

        goals = df[f"relative_goal_frame_id.{setting}"]
        n_frames += len(df); n_goals += int((goals >= 0).sum()); n_ep += 1

        # RGB / depth 目录
        vd = os.path.join(sp, "videos", f"chunk-{i//1000:03d}")
        for kind, p in (("rgb", P1), ("depth", P2)):
            d = os.path.join(vd, f"observation.images.{kind}.{H}cm_{p}deg")
            if not os.path.isdir(d):
                print(f"  [{s}] ep{i}: 缺目录 {d}"); n_bad += 1

        n_instr = len(eps[0]["tasks"][0].split("<INSTRUCTION_SEP>")) if eps else 0

print(f"\n可用 episode : {n_ep}   问题 episode: {n_bad}")
print(f"总帧数       : {n_frames}")
print(f"pixel goal   : {n_goals} ({n_goals/max(n_frames,1)*100:.1f}%)")
print(f"每条指令数   : {n_instr}")
print(f"\n预估样本数   ≈ {n_ep * n_frames // max(n_ep,1) // 4 * n_instr}  (sample_step=4)")
EOF
```

判据：

| 指标 | 期望 | 不达标怎么办 |
|---|---|---|
| 问题 episode | **0** | 缺列 → 重新生成标签；缺目录 → 检查 `pitch_1`/`pitch_2` 是否与目录名一致 |
| pixel goal 占比 | **>60%** | <50% 说明标签生成时 hfov/depth_scale/flip-v 有误，重训也学不到东西 |
| 每条指令数 | ≥1 | 为 1 正常；R2R 官方是 3（`<INSTRUCTION_SEP>` 分隔），语言泛化更好 |

### 3.3 确认注册生效

```bash
python -c "
from internnav.dataset.internvla_n1_lerobot_dataset import data_dict
print(data_dict['socialnav_132cm_30_30'])"
```

---

## 4. 训练参数

脚本：`scripts/train/qwenvl_train/train_system2_socialgen.sh`

| 参数 | 值 | 相对官方脚本的改动理由 |
|---|---|---|
| 启动方式 | `torchrun --standalone --nnodes=1 --nproc_per_node=8` | 官方是 `srun torchrun` + `$SLURM_*`，单机无 SLURM 时变量为空起不来 |
| `model_name_or_path` | `checkpoints/qwen2.5-vl-n1s2-base` | 从官方权重微调，而非从 Qwen 从零训 |
| `gradient_accumulation_steps` | 2 | 8×2×2 = 等效 batch **32**。官方 128（64卡×2×1）；小数据集需要更多 optimizer step |
| `learning_rate` | 1e-5 | 官方 2e-5 是从 Qwen 起训；微调已收敛权重要减半 |
| `vision_tower_lr` | 2e-6 | 同比例下调 |
| `warmup_ratio` | 0.03 | 官方 0.003 是按几万 step 算的；小数据集总步数少，比例要提高 |
| `num_train_epochs` | 4.0 | 官方 2.0 对应大数据集 |
| `save_steps` | 500 | 官方 5000，小数据集根本到不了 |
| `report_to` | `tensorboard` | 免 wandb 账号与外网 |
| `dataloader_num_workers` | 12 | 8×12 = 96 进程，128 核够用 |

不建议改的：`per_device_train_batch_size=2`（80G 显存刚好）、`num_history=8`、
`predict_step_num=32`（旧轨迹配置；新版 velocity Stage2 使用 1）、`deepspeed=zero2.json`。

**显存预估（单卡 80G）**：参数 bf16 14G + 梯度 14G + ZeRO-2 分片优化器 ~10.5G
+ 激活（9 图/样本 × bs2）~25-35G ≈ **60-75G**。OOM 时优先降 `num_history` 到 6，
再考虑换 `zero3.json`。

---

## 5. 启动

```bash
cd /path/to/InternNav          # 必须；trainer 里 `import qwenvl_base` 是裸 import

tmux new -s train              # 防 SSH 断开
bash scripts/train/qwenvl_train/train_system2_socialgen.sh 2>&1 | tee train.log
# Ctrl+B D 脱离； tmux attach -t train 回来
```

---

## 6. 怎么确认"正常开始训练了"

按时间顺序会出现这 6 组输出。**任何一组缺失或数值异常都说明有问题**。

### ① 数据集配置回显（约 10 秒）

```
Loading datasets: [{'data_path': 'traj_data/social_gen/grscenes', 'height': 132,
                    'pitch_1': 30, 'pitch_2': 30, 'sampling_rate': 1.0}]
```

来源 `:831`。`data_path` 不对就是软链接错了。

### ② 样本统计 —— **最关键的一行**

```
samples: turn=1523 x 1, pixel_goal=8734, stop=412 x 5, total=12317
```

来源 `NavPixelGoalDataset` 的样本组装日志。`turn_sample_repeat` 可控制 turn 样本的重复次数；
例如设为 3 时，turn 部分贡献 `1523 × 3` 个训练样本。

- **中间那个（pixel_goal）为 0 → 立刻停**。说明列名不匹配或 goal 全是 -1，
  继续跑只是在浪费卡时。回到第 3 节校验。
- 第三个（stop）应约等于 `episode 数 × 指令数`
- 最终训练样本数 = `pixel_goal + turn×turn_sample_repeat + stop×5`

这一步要遍历全部 parquet，数据多时可能几分钟无输出，属正常。

### ③ 可训练模块清单

```
Vision Module - Attention Blocks:
Trainable Block Indices: [0, 1, 2, ..., 31]
Merger Module Trainable: True
LLM Module - Embed Tokens Trainable: True
LLM Module - Trainable Layer Indices: [0, 1, ..., 27]
LLM Module - Non-Trainable Layer Indices: None
```

来源 `qwenvl_base.py:128-177`（monkey-patch 上去的）。
Stage1 三个 `tune_*` 全 True，所以应该**全部可训练、Non-Trainable 为 None**。
若出现大量 Non-Trainable，说明参数传错了。

### ④ 参数表

`tabulate` 打出的 idx/name/shape/trainable 全表（trainer `:266-272`），很长，扫一眼 trainable 列即可。

### ⑤ DeepSpeed 初始化

```
[INFO] DeepSpeed info: version=0.x.x
[INFO] Using /usr/bin/ld ... Loading extension module fused_adam...
```

首次运行编译 CUDA kernel 需 2-3 分钟，之后走缓存。这一步卡住不动是正常的。

### ⑥ 训练步开始

```
  0%|          | 0/124 [00:00<?, ?it/s]
{'loss': 1.8234, 'grad_norm': 1.2456, 'learning_rate': 1e-06, 'epoch': 0.03}
{'loss': 1.7891, 'grad_norm': 1.1023, 'learning_rate': 2e-06, 'epoch': 0.06}
```

`logging_steps=1`，每步一行。看到这个就是真的在训了。

**健康区间**：

| 指标 | 正常 | 异常信号 |
|---|---|---|
| `loss` 初值 | 1.5-3.0 | >5 说明权重没加载对；<0.5 说明数据太简单或有泄漏 |
| `loss` 趋势 | 缓降到 0.5-1.5 | 完全不降 → lr 太小或数据有问题；断崖式降到 ~0 → 过拟合 |
| `grad_norm` | 0.5-2.0 | 持续 >10 → 不稳定，降 lr；恒为 0 → 参数没解冻 |
| `learning_rate` | warmup 升，之后 cosine 降 | 恒为 0 → warmup_ratio 配错 |

### 用 nvidia-smi 交叉验证

```bash
watch -n 2 nvidia-smi
```

8 张卡都应在 60-75GB 显存、90%+ 利用率。若利用率长期在 20-30% 反复波动，
是数据加载瓶颈，调大 `dataloader_num_workers`。

---

## 7. 监控曲线

```bash
tensorboard --logdir checkpoints/InternVLA-N1-System2-SocialGen/runs \
            --port 6006 --bind_all
```

浏览器开 `http://<服务器IP>:6006`；端口不通就本地建隧道：

```bash
ssh -L 6006:localhost:6006 user@server     # 之后开 http://localhost:6006
```

SCALARS 页有 `train/loss`、`train/grad_norm`、`train/learning_rate`、`train/epoch`。

**没有验证集曲线**：脚本 `--eval_strategy "no"`，且 `make_supervised_data_module`
返回 `eval_dataset=None`（`:1391`）。判断是否过拟合只能靠：

1. 延长 `num_train_epochs` 续训，看 loss 是否还降（`output_dir` 有 `checkpoint-*` 会自动续训，trainer `:275`）
2. 拿 ckpt 跑 `scripts/eval/bash/eval_system2.sh`（需装 habitat-sim）
3. `scripts/notebooks/inference_only_demo.ipynb` 改 model_path 看几个样例输出

---

## 8. 产出与后续

```
checkpoints/InternVLA-N1-System2-SocialGen/
├── checkpoint-500/     ← 完整 HF 模型，可直接 from_pretrained
├── checkpoint-1000/
└── ...                 ← save_total_limit=5，只留最新 5 个
```

接 Stage2 时 `system2_ckpt=checkpoints/InternVLA-N1-System2-SocialGen`
（名字已含 `internvla-n1-system2`，直接可用）。详见第 9 节。

---

## 9. Stage2 单步速度训练（当前版本）

当前 `train_dual_system_socialgen.sh` 默认训练单步 `[x_linear, z_angular]`，
单位分别为 m/s 和 rad/s，不再监督 32 步 `[dx, dy, dyaw]` 轨迹。
冻结 System 2，训练 System 1 和 `latent_queries`。支持 `nextdit_async`
（flow matching）和 `navdp_async`（DDPM epsilon loss）。

### 9.1 生成速度标签

从仓库根目录运行，输入路径按本机数据位置修改，输出目录必须尚不存在：

```bash
python scripts/dataset_converters/generate_velocity_labels.py \
  --input-root traj_data/social_gen/grscenes \
  --output-root traj_data/social_gen/grscenes_velocity \
  --height 132 --pitch 30 --camera-deg 30
```

输入 parquet 必须包含 `pose.132cm_30deg` 和以秒为单位的 `timestamp`。
默认将相机 pose 转换到机器人坐标系；若输入已是机器人世界 pose，添加
`--pose-is-robot-world`。相邻帧通过 SE(2) 对数得到机体前向速度和 yaw 角速度。
新增 `velocity_target`（两维）、`velocity_valid`（布尔）、`velocity_dt`（秒），
保留原始列并复制 metadata、RGB 和 depth 等资源，因此需预留数据副本空间。

末帧、非正或过小的时间间隔、非有限速度，以及超过默认 3 m/s 或 8 rad/s
的标签均无效；阈值可用 `--max-abs-x-linear`、`--max-abs-z-angular` 调整。
零速度只有在 mask 有效时才是有效停止监督。先检查生成日志的有效比例、最大速度
和 median dt：3 Hz 数据通常约 0.333 秒，30 Hz 约 0.0333 秒。时间戳错误必须
修正数据来源，不能用速度 scale 掩盖。

### 9.2 数据与条件输入

`VelocityDataset` 需要 `meta/episodes.jsonl`、速度列、
`relative_goal_frame_id.132cm_30deg`、`goal.132cm_30deg` 以及 RGB/depth 文件。
当前两个分支的数据加载均读取深度；深度 PNG 按毫米转米，截断到 5 米。
本配置要求 RGB/depth 对应 `height=132, pitch_1=pitch_2=30`。

每隔 `sample_step=3` 帧选一个当前帧（0、3、6 等），每条指令下每个选中帧
只生成一个样本，与 parquet 同一行的 velocity_target 和有效性 mask 一一对应。
不展开目标区间、不构造轨迹、不插值，也不将速度重算为跨 3 帧的平均值。
System 2 输入当前帧之前的稀疏历史和当前 RGB，并包含 teacher-forced
pixel-goal 坐标回答；无目标时回答为 `STOP`。System 1 的参考/当前槽位使用同一帧，
NavDP 同时使用对应深度，监督目标仍是当前帧到下一原始帧的速度。
`pixel_goal_only` 不再筛掉无 pixel-goal 的速度样本；但上述 goal 列仍必须存在。
历史图像只提供上下文，不产生额外速度样本。

### 9.3 参数与初始化

| 参数 | 新版 Stage2 配置 |
|---|---|
| `action_representation` | `velocity`，默认未指定时仍为旧 `trajectory` |
| `system1` | `nextdit_async` 或 `navdp_async` |
| `predict_step_num` / 动作维数 | 1 / 2；NavDP 构造时同样设为单步二维 |
| `velocity_linear_scale` / `velocity_angular_scale` | 均为 **1.0** |
| `n_query` | 4，当前 collator 的固定约束 |
| `sample_step` / `num_history` | 3 / 8 |
| `pixel_goal_only` | `False` |
| `tune_mm_vision/mlp/llm` | 全 `False` |
| `data_flatten` / `data_packing` | 均为 `False`；不能混入 IIGN |
| batch / 累积 / GPU | 2 / 2 / 8，等效 batch 32 |
| learning rate / epoch | 1e-4 / 3 |

两分支统一在模型入口以 `[linear_scale, angular_scale]` 除目标速度，再计算
对应扩散损失。默认 1.0 保持物理单位；scale 必须为正且有限，并写入模型 config。
仅对有效标签平均损失，全无效 batch 为零损失。`num_future_steps` 不用于速度目标生成。

使用 Stage1 输出作为 System 2 起点，目录名必须包含 `internvla-n1-system2`。
velocity 模式重建 System 1 策略模块和 latent queries，不加载 `system1_ckpt`；
视觉 backbone 仍依赖 `checkpoints/depth_anything_v2_metric_hypersim_vits.pth`。
因此不应再用旧版本的 System 1 seeded 张量计数作为启动成功判据。

### 9.4 启动与检查

```bash
# NextDiT
VELOCITY_DATA_PATH=traj_data/social_gen/grscenes_velocity \
SYSTEM2_CKPT=checkpoints/InternVLA-N1-System2-SocialGen \
SYSTEM1=nextdit_async RUN_NAME=InternVLA-N1-Velocity-NextDiT-SocialGen \
bash scripts/train/qwenvl_train/train_dual_system_socialgen.sh

# NavDP，使用不同输出目录
VELOCITY_DATA_PATH=traj_data/social_gen/grscenes_velocity \
SYSTEM2_CKPT=checkpoints/InternVLA-N1-System2-SocialGen \
SYSTEM1=navdp_async RUN_NAME=InternVLA-N1-Velocity-NavDP-SocialGen \
bash scripts/train/qwenvl_train/train_dual_system_socialgen.sh
```

输出位于 `checkpoints/${RUN_NAME}`。必须使用新的目录，避免 trainer 自动恢复旧
trajectory checkpoint 或另一个 System 1 变体。相同配置续训可使用原输出目录。
启动前检查标签有效比例与时间单位、图像和深度是否齐全、Stage1 checkpoint 和
DAv2 权重是否存在；首个 batch 的 `velocity_target` 应为 `(B, 2)`，
`velocity_valid` 为 `(B,)`，`traj_images` 为 `(B, 2, 224, 224, 3)`。
确认 System 2 冻结、System 1 和 latent queries 可训练，loss 和梯度有限。
不要沿用 Stage1 的交叉熵数值区间或旧轨迹的 `traj_poses` 检查。

CPU 合约测试：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q tests/unit_test/test_velocity_training.py
```

完整 checkpoint 的 config 保存 `system1`、`action_representation=velocity`
以及两个速度 scale。

## 9A. 旧版 Stage2 轨迹训练参考

以下 9.x 小节仅记录 `action_representation=trajectory` 的历史配置，不适用于
当前 velocity 启动脚本。新版配置以第 9 节为准。

脚本：`scripts/train/qwenvl_train/train_dual_system_socialgen.sh`

同一个 `internvla_n1_trainer.py`，靠参数区分 stage：Stage2 把 `tune_mm_vision/mlp/llm`
全设 `False` 冻住整个 VLM，再由 `set_model`（trainer:124-169）按 `--system1` 解冻
System 1 模块 + `latent_queries`（prompt tuning，论文 §3.2）。

### 9.1 前置条件

1. Stage1 已跑完，`--model_name_or_path` 指向其输出目录，**名字必须含
   `internvla-n1-system2`**，否则 trainer:195 分派到 `Qwen2VLForConditionalGeneration`，
   该类根本没有 System 1 模块。第 8 节的输出目录名已满足。
2. DAv2 ViT-S 权重放在 `checkpoints/depth_anything_v2_metric_hypersim_vits.pth`
   （`internvla_n1_arch.py:36` 硬编码；`navdp_backbone.py:110` 已改成同一份，两个分支共用）。
3. `socialnav_132cm_30_30` 已注册（第 2 节）。
4. 数据集必须有 depth 目录：`navdp` 分支的 `rgbd_encoder` 要吃 `traj_depths`。

### 9.2 切换 nextdit / navdp 要改的参数

**只有 `system1` 和 `system1_ckpt` 两个，且必须同源。**

| | `nextdit_async` | `navdp_async` |
|---|---|---|
| `system1` | `nextdit_async` | `navdp_async` |
| `system1_ckpt` | `checkpoints/InternVLA-N1-DualVLN` | `checkpoints/InternVLA-N1-w-NavDP` |
| 权重 key 前缀 | `traj_dit.*` | `navdp.*` |
| 期望加载张量数 | **609** | **733**（多 `rgbd_encoder.depth_model` 175） |
| `rgb_model` | 训练 | 冻结（`set_model`（trainer:166）排除 `"rgb_model"`） |

两者不一致会静默出错：`system1_ckpt` 只按顶层模块名筛 key，navdp 的权重里没有
`traj_dit.*`，筛完是空的 → `load_system1_weights` 抛 `RuntimeError`；
反向（nextdit 权重 + `navdp_async`）能筛出 `latent_queries` 等少量 key
但 `navdp.*` 全随机。preflight 的 variant-match 检查专门拦这个。

**不要动的**：

- `predict_step_num=32` — `build_navdp`（`internvla_n1_arch.py:13`）**不转发**这个值，
  navdp 内部 `predict_size` 恒为 32（`navdp.py:21`）。改了 sh 里的值只会让数据集吐
  N 行而 `out_pos_embed` 还是 32，直接崩。
- `n_query=4` — 两份官方 ckpt 的 `config.json` 都是 4。改了之后 `__init__` 建出
  `(1, N, 3584)` 的 `latent_queries`，与 ckpt 的 `(1, 4, 3584)` 形状不符，
  `strict=False` 会**静默跳过**，等于白加载。
- `pixel_goal_only True`、`tune_mm_*` 全 `False`。

### 9.3 相对 Stage1 的参数改动

| 参数 | Stage1 | Stage2 | 理由 |
|---|---|---|---|
| `tune_mm_vision/mlp/llm` | 全 `True` | 全 `False` | 冻结 System 2 |
| `pixel_goal_only` | `False` | `True` | 打开轨迹监督；样本只保留 `pixel_goal_list` |
| `system1` | `"none"` | `nextdit_async` / `navdp_async` | — |
| `learning_rate` | 2e-5 | **1e-4** | 只训随机/预训练的小模块，可以放开 |
| `vision_tower_lr` | 5e-6 | 不传 | visual 已冻结 |
| `lr_scheduler_type` | `cosine` | `cosine_with_min_lr`（min 1e-5） | 扩散 loss 尾段别衰到 0 |
| `per_device_train_batch_size` | 4 | **2** | 每样本额外带 ≤12 帧 224² RGB+depth |
| `sample_step` | **1** | **1** | 预采样后的数据每个新 frame 都可作为候选起点 |
| `num_train_epochs` | 4.0 | 3.0 | — |

Stage2 从每个 pixel-goal 区间均匀选择最多 12 个真实视觉时刻；目标区间不足 12 帧时全部使用。
每个视觉时刻都以自身 pose 为原点生成一条轨迹 label。轨迹标签的间隔参数
`TRAJ_ARC_INTERVAL = 0.1`（米）在 `trajectory_utils.py` 中，**不在 sh 里**。
`predict_step_num=32` 时固定生成 33 个位置点和 32 个 `[dx, dy, dyaw]` 增量，目标弧长为
`0, 0.1, ..., 3.2m`；路径不足时重复末端 pose，路径超过时截断。

### 9.4 启动前校验

```bash
cd /path/to/InternNav

# nextdit
python scripts/preflight_train_check.py --stage 2 \
    --model-name-or-path checkpoints/InternVLA-N1-System2-SocialGen \
    --system1 nextdit_async \
    --system1-ckpt checkpoints/InternVLA-N1-DualVLN

# navdp：换掉最后两个参数即可
python scripts/preflight_train_check.py --stage 2 \
    --model-name-or-path checkpoints/InternVLA-N1-System2-SocialGen \
    --system1 navdp_async \
    --system1-ckpt checkpoints/InternVLA-N1-w-NavDP
```

六项检查：包版本、模型类分派、ckpt config、DAv2 权重、`system1_ckpt` 的 key
数量与变体匹配、数据集注册。

**preflight 查不到的两件事**，要另外确认：

1. **分片是否下齐**。有 `model.safetensors.index.json` 时 preflight 直接读索引，
   即使某个 shard 文件不在磁盘上也照样数出 733。补一句：

   ```bash
   python -c "
   import json,os,glob
   d='checkpoints/InternVLA-N1-w-NavDP'
   want=set(json.load(open(d+'/model.safetensors.index.json'))['weight_map'].values())
   have={os.path.basename(p) for p in glob.glob(d+'/*.safetensors')}
   print('missing:', sorted(want-have) or 'none')"
   ```

2. **形状是否对得上**。`load_state_dict(strict=False)` 遇到尺寸不符是静默跳过的，
   只能靠 9.6 的张量计数验证。

### 9.5 启动

```bash
cd /path/to/InternNav
tmux new -s train2
bash scripts/train/qwenvl_train/train_dual_system_socialgen.sh 2>&1 | tee train_stage2.log
```

### 9.6 启动后必须确认的三行

**① System 1 权重计数**（`load_system1_weights`，trainer:90）

```
System 1 seeded from checkpoints/InternVLA-N1-DualVLN: 609 tensors loaded
```

609（nextdit）/ 733（navdp）。数字明显偏小 → 形状不匹配被静默跳过，
或 `n_query` 被改过。这行完全没有 → `--system1_ckpt` 没传，System 1 全随机。

**② 样本统计**（显示 turn 原始数量与重复倍数、pixel_goal、stop 和 total）

`pixel_goal_only=True` 时只有中间那个数进训练集。**中间为 0 就立刻停**。

**③ 轨迹标签非零**

30 fps 连续采集数据上最容易踩的坑是轨迹 label 退化。当前代码已删掉上游
`steps_sq > 0.05` 过滤和 cubic spline，保留完整 pose 并使用累计弧长分段线性插值。
换新的采集数据后，dump 一个 batch 确认：

```python
print(batch["traj_poses"].shape, batch["traj_poses"].abs().sum())
# 期望 (B, T, 32, 3)，sum 远大于 0
```

`loss` 是扩散 MSE，量级与 Stage1 的交叉熵不可比，初值 ~1.0 附近属正常，
关键看是否下降。

### 9.7 产出

`checkpoint-*` 是 System2 + System1 合并后的完整 HF 模型，`config.json` 里的
`system1` 字段会被 `initialize_vision_modules:172` 写成本次训练用的值，
所以下次续训或推理不必再传 `--system1_ckpt`。

---

## 10. 排错速查

本表中的 Stage2 轨迹标签、System 1 seeded 计数和 32 步约束仅用于旧 trajectory
模式；新版 velocity 模式请使用第 9.4 节检查项。

| 症状 | 原因 | 处理 |
|---|---|---|
| `ImportError: qwenvl_base` | CWD 不在仓库根，或用了 `python -m` | `cd` 到根目录，按文件路径调用 |
| `KeyError: 'socialnav_132cm_30_30'` | `data_dict` 未注册 | 见第 2 节 |
| ② 中 pixel_goal 为 0 | 列名不匹配 / goal 全 -1 | 第 3 节校验 |
| `Error processing scene X` | 该 scene 被静默丢弃（多为缺列） | 第 3 节校验，别忽略这行 |
| `NotImplementedError` in `initialize_vision_modules` | 权重目录名含 `internvla-n1-system2` 但 `system1="none"` | 改用 `qwen2.5-vl-n1s2-base` 这类目录名 |
| `CUDA OOM` | 激活过大 | `--num_history 6`，或换 `zero3.json` |
| 卡在 `wandb: Logging into wandb.ai` | `--report_to wandb` 且无 API key | 用 `tensorboard`；或 `export WANDB_MODE=offline` |
| GPU 利用率忽高忽低 | 数据加载瓶颈 | 调大 `dataloader_num_workers` |
| loss 断崖降到近 0 | 数据量太小，过拟合 | 减 epoch；或 `tune_mm_llm False` 只训 merger |
| Stage2: `RuntimeError: holds no System 1 weights` | `system1` 与 `system1_ckpt` 变体不符 | 见 9.2 的对应表 |
| Stage2: 没有 "System 1 seeded from" 这行 | 忘了传 `--system1_ckpt` | System 1 会全随机，补上参数 |
| Stage2: 加载张量数远小于 609/733 | 形状不匹配被 `strict=False` 静默跳过 | 查 `n_query` 是否被改过；查分片是否下齐（9.4） |
| Stage2: `FileNotFoundError: depth_anything_v2_*.pth` | DAv2 权重不在 `checkpoints/`，或 CWD 不对 | 路径是相对的，必须从仓库根启动 |
| Stage2: `traj_poses` 全零 | 轨迹标签退化 | 见 9.6 ③ |
| Stage2: `out_pos_embed` 形状报错 | 改了 `predict_step_num` | 只能是 32，见 9.2 |
