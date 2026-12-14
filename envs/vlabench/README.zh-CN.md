# VLABench 插花回放

[English](README.md) | [简体中文](README.zh-CN.md)

通过单个 RLinf worker 回放 Franka 的关节控制指令，完成 [VLABench](https://github.com/OpenMOSS/VLABench) 的 `insert_flower` 任务。机器人根据语言指令选花并插入花瓶。每个动作块返回一帧相机图像、七个关节位置和任务指令，每个已执行动作都有标量奖励、任务进度、终止和截断标志。随附轨迹在第 0 个 episode 成功完成插花。本示例的范围限于轨迹回放，尚未支持在线策略推理、多 worker rollout 或强化学习训练。

## 安装

从 RLinf-Hub 仓库根目录执行以下命令，使用已安装 RLinf 的 Linux 环境，验证版本为 commit `28dea4ba95a40111eb9e2c227d86fb63d329d083`。选择 EGL 时，Ubuntu 需要 `libegl1` 和驱动提供的 EGL 实现。无显示器的 CPU 环境可安装 `libosmesa6`，并在执行以下命令前设置 `export MUJOCO_GL=osmesa`。可用 `VLABENCH_DEPS_DIR` 指定外部源码和资产的存放目录。

```bash
python -m pip install -r envs/vlabench/requirements.txt
deps_dir="${VLABENCH_DEPS_DIR:-$HOME/.local/share/vlabench}"
mkdir -p "$deps_dir"
git clone https://github.com/OpenMOSS/VLABench.git "$deps_dir/VLABench"
git -C "$deps_dir/VLABench" checkout cf588fe60c0c7282174fe979f5913170cfe69017
git clone https://github.com/motion-planning/rrt-algorithms.git "$deps_dir/rrt-algorithms"
git -C "$deps_dir/rrt-algorithms" checkout 14e47963780affe3ff3bb9fc33a4b14e1a733e85
export PYTHONPATH="$PWD/envs/vlabench:$deps_dir/VLABench:$deps_dir/rrt-algorithms:${PYTHONPATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
python "$deps_dir/VLABench/scripts/download_assets.py"
```

上游下载脚本会将物体和场景资产解压到 VLABench 源码目录。如果没有运行中的 Ray 集群，RLinf 会在本机自动启动 Ray。连接已有集群时，确保 worker 和主进程使用相同的 Python 环境、源码路径和渲染设置。

## 使用

以下回放命令和后面的原生仿真、Ray worker 验证都使用安装时导出的 `PYTHONPATH` 和 `MUJOCO_GL`。

```bash
python -m vlabench_hub.replay
python -m vlabench_hub.replay episode=1 max_steps=2
```

默认配置见 [flower.yaml](configs/flower.yaml)。用 `track` 和 `episode` 选择评测赛道和样本，`seed` 设置重置时的随机种子，`camera` 和 `size` 设置相机编号和方形 RGB 图像的边长。`chunk_size` 决定每次发送多少步动作，`max_steps` 限制整个 episode 的步数。可用 `actions=<path/to/controls.csv>` 替换默认轨迹。每行前七列为关节目标角度（弧度），后两列为夹爪两指的位置（米）。

在 MuJoCo 3.2.2 上，默认轨迹沿用原生专家的接近与抓取动作，调整了松爪时机。抓住玫瑰后进度升至 0.5，花落入花瓶内时达到 1.0，原生标量奖励全程为零。最后一条输出是 `{"step": 181, "reward": 0.0, "progress": 1.0, "terminated": true, "truncated": false}`。

第二条命令先打印任务指令，再打印 JSON 记录 `{"step": 2, "reward": 0.0, "progress": 0.0, "terminated": false, "truncated": true}`。首个动作块共 16 步，执行到第 2 步便截断。`step_chunk` 返回第 2 步的最终观测和这两步的状态转移记录。

## 验证

默认 CPU 测试检查配置、轨迹和动作输入约定，只需要 NumPy、OmegaConf 和 pytest，无需安装仿真器或下载资产。

```bash
PYTHONPATH="$PWD/envs/vlabench" python -m pytest -q envs/vlabench/tests
```

完成安装后可使用相同的控制指令，与独立启动的原生仿真器逐步对照。`VLABENCH_TEST_NATIVE=1` 使用本地适配器，`VLABENCH_TEST_WORKER=1` 通过 Ray RPC 调用 RLinf worker。两种模式均需要上游资产和渲染器。测试核对任务指令、动作块结束时的图像像素和关节位置，以及每步奖励、进度、终止和截断标志。

```bash
VLABENCH_TEST_NATIVE=1 python -m pytest -q envs/vlabench/tests
VLABENCH_TEST_WORKER=1 python -m pytest -q envs/vlabench/tests
```
