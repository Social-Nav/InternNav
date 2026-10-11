# InternNav / Arena FollowPath 验证记录

2026-10-11 完成独立仓库迁移及真实模型单场景验证。接入链路通过；本次导航任务失败。
没有更改场景、导航指令、权重或评分阈值。

## 迁移与运行来源

- 源码从 `/home/kaizhen/arena_ws/deps/InternNav` 整体移动到 `/home/kaizhen/vln_ws/InternNav`；旧目录不存在，没有兼容软链接或源码 staging。
- HEAD 保持 `c5416329faeca36c986f5bcc99e27a5562f64de3`，两个子模块提交不变。
- 原有 `scripts/realworld/http_internvla_client.py` 本地修改完整保留，SHA256 为 `94f8ddc08426cf56c37ce4a6ab3bb3e05224635b807d10b4d9d058604c41b11f`；Arena 不再启动该实机客户端。
- 权重仍位于 `/home/kaizhen/arena_ws/deps/models`，只读挂载；复用 `arena_internnav` 和原依赖、缓存卷，没有下载权重或重装模型。
- 真实服务使用 `/opt/internnav_venv/bin/python`，实际导入 `/workspace/InternNav/internnav/__init__.py`，来自新仓库只读挂载。健康检查报告 `cuda:0`、`/models/InternVLA-N1-DualVLN`。
- CPU 客户端镜像为 `internnav-arena-client:jazzy`；没有模型包安装、GPU 申请或速度发布者。
- 本次未修改 Arena、NaVILA 或 LightNav 源码。旧本机 `/home/kaizhen/arena_ws/local/internnav/` 说明与 wrapper 已更新为当前入口；历史评测和备份保留。

迁移核对记录：`../output/arena/migration_verification.json`。

## 自动化验证

最终 **90 项通过，41.30 秒**，包含轻量测试和隔离 domain 97 的真实 Nav2 RPP 测试。

```bash
cd /home/kaizhen/vln_ws/InternNav
ROS_DOMAIN_ID=97 INTERNNAV_RUN_RPP_TESTS=1 \
  scripts/internnav-arena test -q --basetemp=/outputs/rpp_validation
```

- 协议、RGBD 米/毫米编码、时间同步、原始尺寸与内参、捕获时间 TF、完整累计轨迹、末端朝向、短路径、原地旋转。
- 严格 STOP/服务错误、过期路径与 STOP、新 session、晚到 handle、抢占乱序、取消失败和 HTTP 超时闭锁。
- 仿真时钟回退撤销放行；晚到旧时间戳不能阻塞新观测。
- 真实 RPP 测试覆盖 15 个 session、47 次 HTTP 请求和 27 个原生目标：9 个成功、14 个正常抢占、4 个取消，全部进入终态。
- 旧回合 HTTP 请求持续约 1.501 秒；新回合 `reset=true` 请求在旧请求完成约 0.448 秒后才进入服务。服务最大推理并发为 1。
- 慢推理期间心跳间隔 `<2.5 s` 断言通过；这个最大值没有单独落盘，不报告虚构测量值。
- Python 解析、Ruff `E4,E7,E9,F`、Shell 语法和 Git 空白检查通过。

证据：`../output/arena/tests-final.log`、`../output/arena/rpp_validation/summary.json`，及同目录的可控请求和客户端日志。

## 真实餐厅场景

使用原命令：

```bash
cd /home/kaizhen/arena_ws
src/Arena/_meta/docker/features/internnav/main eval \
  --case grscenes_20_v1/default_2 \
  -- --output-prefix manual/internnav_follow_path
```

结果目录：

```text
/home/kaizhen/arena_ws/outputs/manual/internnav_follow_path/20261011_025252_grscenes_20_v1_Ai2_Bot2_internnav
```

| 原始 `benchmark_result.json` 判定 | 结果 |
|---|---|
| `execution_pass` | `true` |
| `valid_run` | `true` |
| `task_success` | `false` |
| `benchmark_success` | `false` |

模型完成 32 次真实推理，发送 26 条原生路径，25 次正常抢占、1 次 STOP 取消，26 个目标全部进入终态。5 个过期结果按约定丢弃，没有客户端或路径执行错误。第 32 次正常响应为 `[0]` / `STOP`；回合以 `model_stop` 结束。

模型 STOP 时距目标 **0.934947 m**，超过原始 **0.75 m** 容差，所以任务失败。轨迹长约 **5.544 m**，评测另记录 **1 次机器人轮廓与行人碰撞**、最小轮廓间距 **−0.057621 m**；社交距离评分也未通过。
这些结果如实保留，没有修改阈值或把接口通过当成导航成功。

## 接口证据与产物

结果目录内：

- `internnav_follow_path_validation.json`：24 项接口检查全部通过，`interface_checks_pass=true`；保留原始 `verdict`，不改写评分。
- `internnav_client_trace.jsonl` / `internnav_client_trace_full.jsonl`：响应、观测时间、请求号和每条路径 UUID 对应。
- `path_execution.jsonl`：Arena 观察到的原生目标状态与 controller 停用记录。
- `internnav_observer.jsonl`：放行前无目标和推理；最终 `cmd_vel` 只有 smoother 发布；结束时速度 `[0,0]`。
- 所有目标进入终态后 controller 停用，再发布回合结束；本次客户端退出时 `goals_drained=true`、`model_drained=true`、`transport_poisoned=false`。
- `cmd_vel.csv`、`odom.csv`、`metrics.csv`、任务/社交评分 JSON 均完整。
- 三路 H.264 录像均为 **259 帧 / 25.9 秒**，ffprobe 计帧和 ffmpeg 全量解码通过，见 `video_verification.json`。
- `videos/episode_0000/ego_observation.mp4`、`map_top_down_follow.mp4`、`sim_top_down.mp4`。

父目录保留 `model_provenance.json`、`model_service.log`、`eval.log`、`client.log`、只读 observer 及验证脚本。
原有 Arena 退出阶段仍有 SIGINT / ROS context 相关日志，未在本次改动中处理；原始评测 `evaluator_returncode=0`，评分失败和退出告警不能混为一谈。`artifact_validation_pass=false` 的失败项是 `metrics`，不是录像缺失。

## 状态恢复

测试前：LightNav 模型运行，NaVILA 和旧 InternNav 容器停止，无模型客户端；Arena、Isaac 容器运行。
验证后已停止本次 InternNav 客户端与 `internnav-arena-model` 服务，恢复 LightNav 模型，NaVILA 与旧 InternNav 继续停止，Arena/Isaac 保持运行。最终快照见评测父目录 `model_state_after.json`。


## 本次发布：独立首次部署验证

2026-10-11 在当前主机验证独立镜像；没有重新运行完整导航场景，上述餐厅成绩仍为历史实景记录。

- 发布前完整测试：**107 passed in 41.42s**，包含原客户端/真实 RPP 测试和新增 17 项下载、完整性、缺少资源、运行模式及项目管理边界检查。命令为 `ROS_DOMAIN_ID=97 INTERNNAV_RUN_RPP_TESTS=1 scripts/internnav-arena test -q`。
- 从本仓库构建 `internnav-arena-model:py312-cu124` 成功，依赖兼容性检查和 HTTP 模型完整导入通过；不挂载旧 venv，不依赖 Arena 镜像或源码副本。镜像 ID 为 `sha256:68da9e24144fdc523d8ae58c7fad1119deaf28c59c82e53a7e8b8f2776a4b9cf`。
- 实际导入版本：Python 3.12、Torch 2.6.0+cu124、Torchvision 0.21.0+cu124、Transformers 4.51.0、Diffusers 0.33.1、Accelerate 1.4.0。使用现有 SDPA 分支。
- 轻量下载镜像构建成功；对已有权重执行 `model download --verify-only`，使用 Hugging Face 固定 revision 的元数据检查大小与哈希。DualVLN 16 个文件和深度模型 1 个文件全部复用，实际下载数为 0。两个版本与接入说明中的完整 SHA 一致；没有在本次验证重新下载大权重，断点续传依赖 SDK。
- 验证前没有正在执行的评测或客户端。仅暂停原 `internnav-arena-model`，使用独立项目 `internnav-arena-validation`、容器 `internnav-arena-standalone-validation` 和备用 HTTP 端口 `5802`；没有停止 Arena、Isaac 或其他模型。
- 新容器仅有 `/workspace/InternNav:ro`、`/models:ro`、`/outputs:rw` 三个挂载；无旧依赖或缓存卷。加载、预热后 `/health` 返回 `ready`、`cuda:0`。
- 使用合成 640×480 RGB、2 m 对齐深度、有效内参和 `reset=true`，调用真实权重的 `POST /eval_dual`。请求号 `900001` 对应正常响应 `status=internvla_realworld_http_command`、动作 `[2,2,2,2]`，严格解析得到 4 个转向路径点；客户端耗时约 **0.339 s**，服务计算约 **0.294 s**。这是服务推理烟测，不是新导航成绩，也没有把合成观测提交给 Arena 机器人。
- 验证容器已停止；原模型在 `5801` 恢复健康，镜像及按挂载目标排序后的挂载配置完全一致。客户端在验证前已退出，保留该状态，不额外启动客户端。
- Python、Ruff `E4,E7,E9,F`、Shell 语法、Git 空白及子模块核对通过。首次部署命令已按脚本核对，但没有宣称全新机器的完整导航部署已经验收。

本机证据位于 `../output/arena/standalone_validation/`：`standalone_validation.json`、`standalone_container.log`、`build.log`、`download-verification.log`、`tests-release.log`、`gpu-validation.log` 和验证脚本。下载版本清单位于 `../output/arena/download.json`。这些日志、权重和录像不随 Git 发布。
