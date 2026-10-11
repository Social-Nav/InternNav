# InternNav 接入 Arena FollowPath

InternNav 模型源码和 Arena 客户端都在本仓库维护。Arena 不复制源码、安装模型，
也不再运行旧 InternNav 速度客户端。模型服务继续复用现有 HTTP 推理实现和权重；
`integrations/arena` 中的轻量客户端只负责观测、模型请求和原生 FollowPath 目标。

```text
RGB + depth + CameraInfo + 图像时间戳对应的 TF + 导航指令
  → InternNav HTTP 模型服务
  → 模型路径转换到固定 odom 坐标系
  → FollowPath → Arena 的 Nav2 RPP → velocity smoother → cmd_vel
```

与 NaVILA、LightNav 一样，客户端以前台独立 CPU Jazzy 容器运行。模型服务使用
独立 GPU 容器；客户端不安装 Torch、训练包、MPC，也不发布速度。

## 获取适配分支与公共设置

使用 [Social-Nav/InternNav 的 `arena/internnav-follow-path` 分支](https://github.com/Social-Nav/InternNav/tree/arena/internnav-follow-path)。以下命令均在宿主机执行：

```bash
export INTERNNAV_REPO="$HOME/vln_ws/InternNav"
export ARENA_WS_DIR="$HOME/arena_ws"
git clone --branch arena/internnav-follow-path --recurse-submodules \
  https://github.com/Social-Nav/InternNav.git "$INTERNNAV_REPO"
cd "$INTERNNAV_REPO"

export ROS_DOMAIN_ID=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTDDS_BUILTIN_TRANSPORTS=UDPv4 ROS_LOCALHOST_ONLY=0
export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
```

已有仓库先保留自己的修改再切换分支。Arena 须已完成基础安装并提供本地 `arena:dev` 客户端基础镜像；模型镜像本身独立于 Arena、ROS、Habitat 和 Isaac。

## 首次部署：独立模型环境

首次安装不需要旧 `arena_internnav` 镜像或任何预装依赖卷。显式选择 `standalone`，将权重保存在可写数据目录：

```bash
cd "$INTERNNAV_REPO"
export INTERNNAV_MODEL_RUNTIME=standalone
export INTERNNAV_MODEL_DIR="$HOME/vln_data/InternNav/models"

# 仅构建依赖，不加载模型或申请 GPU
scripts/internnav-arena model build

# 首次使用时自动构建轻量下载镜像；只下载固定版本权重
scripts/internnav-arena model download

# 可选：逐文件校验已下载版本，权重以只读方式挂载
scripts/internnav-arena model download --verify-only

# 构建独立 CPU ROS 客户端
scripts/internnav-arena build
```

模型镜像默认 `internnav-arena-model:py312-cu124`，Ubuntu 24.04 / Python 3.12，固定 Torch 2.6.0+cu124、Torchvision 0.21.0+cu124、Transformers 4.51.0、Diffusers 0.33.1 和 Accelerate 1.4.0。使用现有模型的 SDPA 分支，不安装 FlashAttention、训练包或其他评测环境。源码始终从当前仓库只读挂载导入，不烘焙权重或 staging 副本。

| 权重 | 固定 revision | 数据目录下位置 |
|---|---|---|
| `InternRobotics/InternVLA-N1-DualVLN` | `a698a9e898b4001621a319e1bc89f02ec715cc86` | `InternVLA-N1-DualVLN/` |
| `depth-anything/Depth-Anything-V2-Metric-Hypersim-Small` | `3bc65d4e14a6786a61acec16453c50e12bf5f338` | `depth-anything-v2-metric-hypersim-small/depth_anything_v2_metric_hypersim_vits.pth` |

下载使用 Hugging Face SDK，检查固定 revision、文件大小、LFS SHA256 或 Git blob hash；完整文件直接复用，中断下载可续传，损坏文件重新获取。下载记录位于 `output/arena/download.json`。如返回 401/403，先取得模型访问权限，再通过宿主环境 `HF_TOKEN` 传入，不将凭据写入 Git。

独立模式不挂载 `/opt/internnav_venv` 外部卷；依赖在镜像内，源码和权重只读，日志与缓存写入 `output/arena/`。启动时检查处理器文件、索引中的全部权重分片和深度权重；服务使用离线模型加载，不在启动时下载缺失资源。

## 复用已有环境

已有健康 HTTP 服务时，只需构建并启动客户端，不重复启动模型。若复用本机原依赖环境，选择默认的 `preinstalled` 模式：

```bash
cd "$INTERNNAV_REPO"
export INTERNNAV_MODEL_RUNTIME=preinstalled
export INTERNNAV_MODEL_DIR="/实际权重父目录"
scripts/internnav-arena build
```

该模式复用 `arena_internnav` 镜像及三个外部卷：`arena-arena_ws_internnav_venv`、`arena-arena_ws_internnav_hf_cache`、`arena-arena_ws_internnav_uv_cache`。可分别通过 `INTERNNAV_MODEL_IMAGE`、`INTERNNAV_MODEL_VENV_VOLUME`、`INTERNNAV_MODEL_HF_VOLUME`、`INTERNNAV_MODEL_UV_VOLUME` 覆盖，缺失时明确报错，不自动安装。验证主机权重父目录为 `/media/kaizhen/data/vln_ws/InternNav/models`，这是已有环境的默认值，不是克隆后必然存在的路径。

两种模式中，`INTERNNAV_MODEL_DIR` 都须包含上述两个模型子目录。更换模式、镜像或挂载前先结束评测并 `model stop`，再使用新变量 `model start`；`model restart` 只重启原容器，不改变挂载。`model build` 和 `model download` 始终准备独立环境，不会启动或停止模型。

## 终端 1：模型服务和客户端

先等待当前评测结束，停止控制同一机器人的其他模型客户端。如果另一个 GPU 模型
占用显存，应先在其部署入口停止该模型，再启动 InternNav。保留 Arena 和 Isaac 容器。
不要同时启动旧 `arena-arena_ws-internnav-1` 内的 HTTP 服务。

```bash
cd "$INTERNNAV_REPO"

# 启动本仓库管理的模型服务，模型在后台运行
scripts/internnav-arena model start

# 等待模型加载完成；Ctrl+C 仅退出日志查看，不停止服务
scripts/internnav-arena model logs
```

默认模型容器名为 `internnav-arena-model`，HTTP 地址为 `http://127.0.0.1:5801`。
也可在另一个终端用 `scripts/internnav-arena model status` 查看健康状态。
服务 `/health` 报告 `ready` 后，在终端 1 继续：

```bash
export ROS_DOMAIN_ID=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTDDS_BUILTIN_TRANSPORTS=UDPv4 ROS_LOCALHOST_ONLY=0
export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET

scripts/internnav-arena doctor &&
  scripts/internnav-arena client --server-url http://127.0.0.1:5801
```

`doctor` 检查 ROS/图像依赖并读取模型 `/health`，不会推理、reset 或发路径。
客户端需要等待场景、同步传感器、相机内参、TF 和 Arena 回合身份，随后报告就绪；
放行后收到本回合指令才开始推理。因此没有任务时等待是正常行为。
保持终端 1 运行。

## 终端 2：运行场景

```bash
cd "$ARENA_WS_DIR"

export ROS_DOMAIN_ID=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTDDS_BUILTIN_TRANSPORTS=UDPv4 ROS_LOCALHOST_ONLY=0
export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET

src/Arena/_meta/docker/features/internnav/main eval \
  --case grscenes_20_v1/default_2 \
  -- --output-prefix manual/internnav_follow_path
```

`eval` 连接已经启动的外部客户端；`--case` 选择场景。单独的 `--` 将后面的参数
传给底层评测程序。场景首次加载需要几分钟。三个模型在 Arena 都使用相同的
`nav2_follow_path` 执行模式和 RPP 控制链，模型名称只作为实验标签。

测试自定义导航指令时：

```bash
src/Arena/_meta/docker/features/internnav/main eval \
  --case grscenes_14_v1/default_1 \
  -- --output-prefix manual/internnav_custom_straight \
  --vln-instruction "Walk straight ahead for 3 meters, then stop."
```

覆盖指令不改变场景起点、目标点和评分标准。模型按自定义文本行动不一定达到原任务目标。
上一场结束后再运行下一场；正常结束后可以复用模型和客户端。

全部测试结束后，在终端 1 按 Ctrl+C，等待客户端取消目标并退出，再单独停止模型：

```bash
scripts/internnav-arena model stop
```

该命令只停止 `INTERNNAV_MODEL_PROJECT` 选定项目（默认 `internnav-arena`）的模型服务，不停止其他模型、Arena 或 Isaac。
如果测试前暂停过其他模型，恢复它们原来的运行状态。

## 模型输入和路径输出

客户端只读探测 `GET /health`；推理沿用 `POST /eval_dual`，不新增模型协议。
请求为 multipart 表单：`image` 是 RGB JPEG，`depth` 是单通道 16 位 PNG，
`json` 字段包含 `reset`、`request_id`、`instruction`、`camera_pose`、`intrinsic`
和 `look_down=false`。每个新回合或 hold 恢复后的第一帧带 `reset=true`，图像历史由
现有模型服务管理，客户端不维护 NaVILA 式八帧缓存。

RGB、深度和 CameraInfo 必须同分辨率，深度须已与 RGB 对齐。客户端选取最新可用 RGB，
匹配时间戳相差不超过 0.1 s 的深度，并用 RGB 时间戳查询 odom 到机器人基座的 TF。
`32FC1` 深度按米读取，`16UC1` 按毫米读取；传给现有服务时统一编码为
`uint16(米 × 10000)`，非有限值和负值变为零，超出编码范围的值截为 65535。
不改模型已有解码比例。相机内参来自 CameraInfo，而不是硬编码。

响应必须为 `status=internvla_realworld_http_command`，并带与请求匹配的整数
`request_id`。输出有以下两类：

| 模型输出 | 客户端行为 |
|---|---|
| `output_trajectory` / `trajectory` 的非空 N×2 数组 | 数值是模型已经累积、还原尺度后的 `[前向米, 左向米]`，直接转换整条路径，不再次累积，不跳过前三点，不换算速度；朝向按相邻非重合点的切线推导 |
| `discrete_action=1` 或序列中的 `1` | 在该序列当前朝向前进 0.25 m |
| `discrete_action=2` / `3` | 分别左转 / 右转 15°，在当前相对位置增加路径姿态 |
| 单独的 `discrete_action=0` 或 `[0]` | 声明本回合 STOP，取消目标，不提交新路径 |

`output_trajectory` 与兼容别名 `trajectory` 同时出现时必须一致。轨迹和离散动作不能混发；
STOP 不能和移动动作混合。`5`、`9` 等不支持的动作、空路径、非有限数值、序号不匹配均报错。
`output_pixel`、`pixel_goal` 和 `debug` 仅记录诊断。错误响应中的 `[0]` 不是模型 STOP。

路径基于输入图像时刻的机器人位姿整体投影到固定 odom frame，插值保证相邻位置距离
不超过 5 cm，并保留完整路径及最后朝向。短路径和同位置末端旋转同样走 FollowPath。
Action 使用 `controller_id=FollowPath`、`goal_checker_id=goal_checker` 和
`progress_checker_id=progress_checker`。

## 生命周期和错误处理

客户端使用现有 `eval_ready`、`task_reset`、volatile 指令通道和 `model/status`。
每个回合绑定 session；旧回合的推理、STOP 和目标回调无效。模型 HTTP 请求在工作线程
执行，墙钟心跳不受慢推理阻塞。观测位姿来自图像时间戳对应的 TF，而非请求返回时的位姿。

默认每 0.3 s 墙钟时间至多发起一次推理，最多一个 HTTP 请求在途，每次使用最新且未使用的
有效 RGB-D 观测。行进中持续推理；有效新路径通过原生 FollowPath 抢占正在跟踪的路径，
不先停车。最多一个目标等待接受，期间只保留最新待发结果。观测和结果同时受墙钟与仿真时间
2 s 有效期约束，过期路径和过期 STOP 都丢弃。

RPP 按路径几何跟踪，不逐点执行所有中间朝向。路径使用米和规范化四元数；局部 FollowPath 成功不结束回合，模型声明
STOP 才表示模型结束；成功与否仍由 Arena 原有规则评分。

撤销放行、切换回合、STOP、传感器失效和退出都会先禁止新目标，再取消正在执行的目标。
晚到的目标 handle 也会取消；取消超时会闭锁并报错，不继续执行旧动作。原始响应、请求序号、
观测时间与路径 UUID 写入客户端 JSONL；通用状态仅携带生命周期信息。

已经发出的 HTTP 推理无法由客户端保证中止。回合切换或 hold 时，客户端先作废其 session
和请求身份，保持单请求占用直到它返回，再丢弃旧结果、用新观测发送 reset；不会并发发出新回合
请求。传感器恢复后按同样顺序重新观测。若旧请求超时或连接异常导致服务端执行状态不确定，
错误会跨回合保持闭锁。

**HTTP 推理超时后，必须重启模型服务和客户端，不能仅重试请求。** HTTP 连接中断不代表
服务器中的 GPU 推理或异步模型状态已经终止。客户端会锁定该错误，避免迟到结果影响后续回合。
先结束本次评测，再在客户端终端按 Ctrl+C，执行：

```bash
scripts/internnav-arena model restart
scripts/internnav-arena model logs
# 加载完成后 Ctrl+C 退出日志查看
scripts/internnav-arena doctor && scripts/internnav-arena client
```

模型错误和非法路径会记录明确原因，不将协议错误伪装成模型 STOP。

## 配置与产物

`scripts/internnav-arena client --help` 显示客户端参数。主要默认值：

| 配置 | 默认值 / 覆盖方式 |
|---|---|
| 模型地址 | `http://127.0.0.1:5801`；`--server-url` |
| RGB / 深度 / 相机内参话题 | 命名空间下 `head_camera/image`、`head_camera/depth`、`head_camera/camera_info`；`--rgb-topic` / `--depth-topic` / `--camera-info-topic` |
| 里程计话题 | 命名空间下 `odom`；`--odom-topic` |
| RGB-D 最大时间差 | `0.1 s`；`--rgbd-max-skew` |
| 推理最高频率 | `3.333 Hz`（每 0.3 s）；`--inference-hz` |
| HTTP 连接 / 读取超时 | `10 s`；`--request-timeout` |
| 观测与结果有效期 | 墙钟和仿真时间均 `2 s`；`--observation-max-age` |
| 目标接受 / 取消与 controller 查询超时 | `5 s`；`--cancel-timeout` |
| 模型启动等待 | `60 s`；`--startup-timeout` |
| 放行后的指令等待 | `10 s`；`--instruction-timeout` |
| 状态心跳 | 每 `1 s` 墙钟发送，不由推理线程驱动 |
| ROS domain | `1`；`ROS_DOMAIN_ID` |
| 机器人命名空间 | `/task_generator_node/Ai2_Bot2`；`ARENA_ROBOT_NAMESPACE` / `--namespace` |
| 任务命名空间 | `/task_generator_node`；`ARENA_TASK_NAMESPACE` / `--task-namespace` |
| 客户端镜像 | `internnav-arena-client:jazzy`；`INTERNNAV_ARENA_IMAGE` |
| 客户端基础镜像 | `arena:dev`；构建时 `INTERNNAV_ARENA_BASE_IMAGE` |
| 日志目录 | 本仓库 `output/arena`；`INTERNNAV_ARENA_OUTPUT_DIR` |
| 模型模式 | 默认 `preinstalled`；首次部署设置 `INTERNNAV_MODEL_RUNTIME=standalone` |
| 模型镜像 | 独立模式 `internnav-arena-model:py312-cu124`；预装模式 `arena_internnav`；`INTERNNAV_MODEL_IMAGE` |
| 模型权重父目录 | 独立模式 `<repo>/models`，预装模式为验证主机既有路径；建议显式设置 `INTERNNAV_MODEL_DIR` |
| 模型 Compose 项目 / 容器 | `internnav-arena` / `internnav-arena-model`；`INTERNNAV_MODEL_PROJECT` / `INTERNNAV_MODEL_CONTAINER` |
| 模型监听 | `127.0.0.1:5801`；`INTERNNAV_MODEL_HOST` / `INTERNNAV_MODEL_PORT` |
| 模型 GPU | `0`；`INTERNNAV_CUDA_VISIBLE_DEVICES` |

运行目录为 `/home/kaizhen/arena_ws/outputs/manual/internnav_follow_path/<时间戳>/`。
以 Arena 原始 `benchmark_result.json` 的 `verdict.valid_run`、`verdict.task_success`
和 `verdict.benchmark_success` 分别判断运行有效、任务成功和完整 benchmark 成功。
该文件当前也有 `verdict.execution_pass`，它是 Arena 的执行判定，本身不证明本次外部客户端的
每项接口证据都通过。接口验收在独立 `internnav_follow_path_validation.json` 中记录
`interface_checks_pass`、逐项 `checks` 及原始 `verdict` 引用，不能改写 Arena 原始评分文件。

同时检查 `episode_outcome.json`、CSV 和 `videos/episode_0000/`，将客户端 JSONL 中
session、观测时间、请求序号及 goal UUID 与 Arena 路径记录对应。确认放行前无目标、最终速度
仅由 smoother 发布，结束前目标终止且速度归零。模型闭环跑通与导航成功分开报告，不以隐藏
碰撞或修改评分来取得成功。真实验证的完整目录和检查结果由验收文档记录。

## 自动化测试

无需真实模型或 GPU 的轻量测试：

```bash
cd "$INTERNNAV_REPO"
ROS_DOMAIN_ID=98 scripts/internnav-arena test -q
```

真实 RPP、模拟里程计和可控 HTTP 响应测试使用隔离 ROS domain：

```bash
ROS_DOMAIN_ID=97 INTERNNAV_RUN_RPP_TESTS=1 \
  INTERNNAV_ARENA_WORKSPACE=/home/kaizhen/arena_ws \
  scripts/internnav-arena test -q
```

只有该测试模式会只读挂载 Arena 安装目录；domain 必须在 70–232 之间，避免影响正在运行的
仿真。正式场景使用 domain 1，不要把隔离测试 domain 沿用到正式评测。

实际验收结果见 [ARENA_VALIDATION.md](ARENA_VALIDATION.md)。


## 使用独立项目与端口

隔离验证时须同时设置项目、容器名及端口，避免和已有服务冲突；有足够显存才可同时加载两个模型。不要启动 ROS 客户端去控制正在评测的机器人。

```bash
export INTERNNAV_MODEL_RUNTIME=standalone
export INTERNNAV_MODEL_PROJECT=internnav-arena-validation
export INTERNNAV_MODEL_CONTAINER=internnav-arena-standalone-validation
export INTERNNAV_MODEL_PORT=5802
export INTERNNAV_ARENA_OUTPUT_DIR="$INTERNNAV_REPO/output/arena/standalone_validation"
scripts/internnav-arena model start
curl -fsS http://127.0.0.1:5802/health
# 验证完成后，仅停止上述项目
scripts/internnav-arena model stop
```

模型权重目录仍由 `INTERNNAV_MODEL_DIR` 指定。恢复默认服务前，恢复这些环境变量；`model logs`、`status`、`restart`、`stop` 使用同一组选定项目参数。实际发布验证见 [验证记录](ARENA_VALIDATION.md)。
