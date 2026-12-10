# System 2 录像回放

## 按原始相机帧测试

`datasets/system2_replay_raw_rgb/samples.jsonl` 每行对应一张头部相机的原始 RGB 图像。六段录像各自按相机采集时间排列，每段从第 1 帧开始编号。图像保留 1280×720 分辨率，以无损 PNG 保存。`camera_stamp_ns` 是相机采集时间，`timestamp_ns` 是 rosbag 记录时间。每帧使用本段录制的英文指令，并引用同段最多 8 张较早的相机帧作为历史。

从仓库根目录运行以下命令，可按清单顺序逐帧推理。默认权重为 `stage1-system2-20261204-3ep`，输出写入该数据集目录的 `predictions.jsonl`。

```bash
cd /home/zhitaozhou/InternNav
/home/zhitaozhou/miniforge3/envs/internnav/bin/python scripts/eval/replay_system2.py \
  --dataset datasets/system2_replay_raw_rgb
```

如果只测某一帧，可追加 `--sample-ids socialgen_cont_20261201_182015/raw_001193`。这个例子选择第一段录像的最后一帧。回放会自动加载清单里的历史图像。第一轮将完整相机画面缩放到 384×384，模型请求第二轮时将同一画面缩放到 640×480。结果中的 `observation_pixel_xy` 对应保存的 1280×720 PNG 上的像素位置。

重新导出时使用 `scripts/dataset_converters/system2_replay_raw_rgb.py`，以 `--input-dir` 指定 ZIP 所在目录，`--output-dir` 指定新的输出目录。

## 按录制时的决策步测试

从 InternNav 仓库根目录运行下列命令可以复现三条试跑结果。示例使用本机的 `internnav` 环境和 `stage1-system2-20261204-3ep` 微调权重。

```bash
cd /home/zhitaozhou/InternNav
/home/zhitaozhou/miniforge3/envs/internnav/bin/python scripts/eval/replay_system2.py \
  --dataset datasets/system2_replay \
  --checkpoint checkpoints/hf-exports/stage1-system2-20261204-3ep \
  --sample-ids socialgen_cont_20261201_182015/000001 \
               socialgen_cont_20261201_182406/000013 \
               socialgen_cont_20261201_182652/000025 \
  --output /tmp/system2_smoke_predictions.jsonl
```

指定多个样本时，在 `--sample-ids` 后用空格分隔各个 ID。省略该参数可依次回放全部样本。

要从原始 ZIP 重新生成一份数据集，可将输出指向新目录。转换只依赖 Python、Pillow 和 PyYAML。

```bash
/home/zhitaozhou/miniforge3/envs/internnav/bin/python scripts/dataset_converters/system2_replay.py \
  --input-dir datasets --output-dir datasets/system2_replay_copy
```

## 数据清单

- `samples.jsonl` 每行对应一个决策时刻，包含样本 ID、序列、步号、观测时间戳、英文指令、当前图像和历史图像路径。所有图像路径相对于数据集根目录。历史按时间顺序排列，从同一序列的较早决策帧中均匀选取，最多 8 帧。
- 图像来自 `/internnav/observation`，按原始 RGB 像素保存为 960×720 PNG。每段录像的第一步没有历史。后缀为 `212928` 的第 16 步和 `213222` 的第 18 步从本段其他步骤恢复了相同的英文指令，可通过 `instruction_source` 查出。
- `recorded_outputs.jsonl` 保存录制时的模型输出。用 `sample_id` 与输入关联。171 个时刻中有 27 个像素目标、11 个非空离散动作序列，其余 133 个时刻仅保留观测和当时的分支信息。离散动作序列可能包含多个动作。

## 推理与结果

第一轮将历史 RGB 与当前 RGB 缩放为 384×384，结合指令生成动作或目标点。当模型生成单个 `↓` 时，第二轮复用当前固定视角，按 640×480 输入。结果保存各轮的模型原文、解析结果及输入尺寸。

本次 GPU 试跑的原始结果在数据集目录的 `smoke_predictions.jsonl` 中。上述三个样本依次返回目标点 `(290, 207)`、目标点 `(302, 295)` 和 `STOP`。两个点都按第二轮 640×480 输入图像的 `(x, y)` 表示。

录制时的目标坐标保留原值。将新预测与这些值作位置比较前，需先确认录制端的坐标顺序和尺寸。录像回放可以检查模型在给定画面上的输出，闭环导航成功率需要可响应新动作的环境。

## 在观测图上展示推理

按 `sample_id` 找到预测使用的 `image`。在 960×720 的观测 PNG 上绘制 `prediction.observation_pixel_xy`，以左上角为原点，横向向右、纵向向下。该字段已按实际输入宽高换算。图中的数字保留模型在各轮生成的原文，斜线分隔两轮。单独的 `↓` 表示请求第二轮视觉输入，`↑`、`←`、`→` 和 `STOP` 分别表示前进、左转、右转和停止。

图中 Replay 行来自本次微调模型回放，Recorded policy 行来自原录包。时间从同一序列首张决策图的相机时间戳起算。原始指令的 `craters` 拼写保留在输入清单中，黄色箱子图中的任务说明采用 `crates`。生成图像的命令如下。

```bash
python scripts/eval/plot_system2_replay.py datasets/system2_replay/yellow_crates_predictions.jsonl \
  --steps 1 13 36 --output-prefix datasets/system2_replay/figures/yellow_crates
python scripts/eval/plot_system2_replay.py datasets/system2_replay/office_chair_predictions.jsonl \
  --steps 1 8 16 --output-prefix datasets/system2_replay/figures/office_chair
```

黄色箱子序列的第 36 步，回放和原录制策略均输出 `STOP`。原录包中，决策之后约 0.25 秒内记录的 4 条 `/cmd_vel` 消息的线速度和角速度分量全部为零。这个运动指令证据属于原录制运行。办公椅序列的第 16 步，回放输出 `STOP`，末帧中清晰可见的是箱堆，原录包在该步也没有非空的 System 2 输出。
