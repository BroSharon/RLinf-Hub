# Newton 物理后端

[English](README.md) | [简体中文](README.zh-CN.md)

本目录基于 [Newton](https://github.com/newton-physics/newton) 实现 `NewtonEnv` 与 `NewtonEnvWorker`，可在 CPU 或 CUDA 上批量运行相互隔离的球体并行环境，并通过 `EnvWorker` 和 Ray 通道接入 RLinf（`v0.4.0`，commit `28dea4ba`）。验证仅覆盖程序生成的球体场景和单随机种子短测，不包含长程训练和机器人任务。

## 安装

在 RLinf-Hub 根目录下，使用 Python 3.12 环境安装固定版本的 Newton 1.8.0、Warp 1.20.0 与 Hydra 1.3.2。场景由程序生成，以无窗口模式运行；启用 CUDA 需要兼容的 NVIDIA 驱动。

```shell
python -m pip install -r envs/newton/requirements.txt
```

如需运行接入 RLinf 的流程（`worker_roundtrip` 与 `ppo_smoke`），请在 Linux 或 WSL2 上使用 Python 3.12。若已有 RLinf `v0.4.0`（`28dea4ba`）源码环境或官方 RLinf Docker 镜像，在当前激活的 Python 环境中直接安装 `envs/newton/requirements.txt` 即可。

若从头配置环境，在带 NVIDIA 显卡的主机上，RLinf 通过 NCCL 传输数据，因此即便评估使用 CPU 仿真，也要先安装 CUDA 版 PyTorch，再从 RLinf-Hub 根目录安装 RLinf 与 Newton：

```shell
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0+cu128
git clone https://github.com/RLinf/RLinf.git ../RLinf
git -C ../RLinf checkout 28dea4ba95a40111eb9e2c227d86fb63d329d083
python -m pip install -e ../RLinf gymnasium imageio regex "transformers>=4.51,<=4.57.6"
python -m pip install -r envs/newton/requirements.txt
```

## 运行

各个入口脚本读取 `envs/newton/configs/` 下对应的 Hydra YAML 配置：

| 入口脚本 | 配置文件 | 公开类 | 默认设备与关键配置 |
|---|---|---|---|
| `python -m envs.newton.newton_env.smoke` | `envs/newton/configs/smoke.yaml` | `NewtonEnv` | `env.device=cpu`，`env.num_envs=4`，`env.max_episode_steps=96`，`env.auto_reset=true`，`chunk_steps=8` |
| `PYTHONPATH="$PWD" python -m envs.newton.newton_env.worker_roundtrip` | `envs/newton/configs/worker_roundtrip.yaml` | `NewtonEnvWorker` | `env.eval.device=cpu`，`env.eval.total_num_envs=4`，`env.eval.max_episode_steps=6`，`env.eval.auto_reset=true`，`rollout.model.num_action_chunks=4` |
| `PYTHONPATH="$PWD" python -m envs.newton.newton_env.ppo_smoke` | `envs/newton/configs/ppo_smoke.yaml` | `NewtonEnvWorker` | `env.train.device=cuda`，`env.train.total_num_envs=4`，`env.train.auto_reset=false`，`actor.model.model_type=mlp_policy`，`runner.max_epochs=1` |

### 独立运行（`NewtonEnv`）

在 RLinf-Hub 根目录直接运行默认配置 `envs/newton/configs/smoke.yaml`，或用 Hydra 覆盖设备和批量大小：

```shell
python -m envs.newton.newton_env.smoke
python -m envs.newton.newton_env.smoke env.device=cuda env.num_envs=32
```

脚本检查动作响应、并行环境隔离、步数上限截断和重置，成功后输出 `Newton round trip passed`。设置 `env.max_episode_steps` 和 `chunk_steps` 可调整回合长度与每次调用的动作步数。

`chunk_step` 接收形状为 `[N, K, 3]` 的 NumPy 数组，表示 `N` 个并行环境在 `K` 步内的三轴归一化力指令。每步返回的观测包含形状为 `[N, 6]` 的 `states`，前 3 项为 XYZ 位置，后 3 项为线速度。

奖励为球体高度与目标生成高度（`0.75`）绝对误差的相反数。奖励、终止和截断数组的形状均为 `[N, K]`，`chunk_step` 同时返回长度为 `K` 的每步 info 字典列表。开启自动重置后，达到步数上限的并行环境会在动作块末尾重置，最后一步的 info 字典保留重置前的观测（`final_observation`）和布尔掩码（`_final_observation`）。

### 接入 RLinf（`NewtonEnvWorker`）

在 RLinf-Hub 根目录启动接入 RLinf 的脚本时需设置 `PYTHONPATH="$PWD"`，让驱动进程和每个拉起的 Ray worker 都能导入 `envs.newton.newton_env`。

使用 `envs/newton/configs/worker_roundtrip.yaml` 在 CPU（默认）或 CUDA 上启动单机评估。评估向每个并行环境发送 3 个长度为 4 步的固定动作块，回合长度设为 6 步，使截断发生在第 2 个动作块中途：

```shell
PYTHONPATH="$PWD" python -m envs.newton.newton_env.worker_roundtrip
PYTHONPATH="$PWD" python -m envs.newton.newton_env.worker_roundtrip env.eval.device=cuda
```

两个 Ray actor 通过 RLinf 通道收发固定的三轴动作与观测。脚本核对重置前后的观测和回合长度，通过后输出 `Newton EnvWorker round trip passed`。

在同一个 RLinf Python 环境中，使用 `envs/newton/configs/ppo_smoke.yaml` 在 RLinf-Hub 根目录运行 PPO 短测。两条命令分别在默认 CUDA 场景中运行 1 轮（默认）和 12 轮：

```shell
PYTHONPATH="$PWD" python -m envs.newton.newton_env.ppo_smoke
PYTHONPATH="$PWD" python -m envs.newton.newton_env.ppo_smoke runner.max_epochs=12
```

默认配置运行 4 个 CUDA 并行环境，每个并行环境采样 24 步，actor 随机种子为 7。入口脚本将 `NewtonEnvWorker` 与 RLinf 内置的 `MLPPolicy`、`MultiStepRolloutWorker`、`EmbodiedFSDPActor` 和 `EmbodiedRunner` 组合，每轮依次执行 rollout 采样、GAE 计算、FSDP PPO 更新以及 actor 到 rollout 的 patch 权重同步。

`EmbodiedRunner` 每轮都会打印指标表，全部轮次完成后脚本输出 `Newton PPO update passed`。

## 验证

### CPU 接口测试

在 RLinf-Hub 根目录运行 CPU 测试，覆盖 Hydra 配置（`smoke.yaml`、`worker_roundtrip.yaml`、`ppo_smoke.yaml`）、球体与地面接触、并行环境隔离、指定环境重置、动作块边界和输入校验；若环境已安装 `rlinf`，同时覆盖 `NewtonEnvWorker` 校验与计数测试：

```shell
python -m pip install pytest
python -m pytest -q envs/newton/tests
```

在 Windows 与 Python 3.12 环境下，未安装 `rlinf` 且未启用 CUDA 轨迹对比时 pytest 输出 `7 passed, 2 skipped`。独立的 `smoke` 命令已在 4 个 CPU 并行环境和 32 个 CUDA 并行环境下通过验证，GPU 为 NVIDIA GeForce RTX 5070 Ti。

### CUDA 轨迹对比与 RLinf 短测

在 Linux 或 WSL2 的 bash 环境中开启 CUDA 轨迹对比并运行完整测试套件。轨迹测试在 CPU 和 CUDA 上分别将适配层与原生 Newton 对照，比较含地面接触在内的 96 步位置与线速度，绝对容差为 `1e-6`：

```shell
NEWTON_TEST_CUDA=1 python -m pytest -q envs/newton/tests
```

在安装 `rlinf` 的 WSL2（Ubuntu 24.04）环境中开启 `NEWTON_TEST_CUDA=1` 后，pytest 输出 `9 passed, 0 skipped`（包含 CPU 与 CUDA 原生轨迹对比以及 `NewtonEnvWorker` 校验）。在未安装 `rlinf` 的 Windows（RTX 5070 Ti）上开启 `NEWTON_TEST_CUDA=1` 时，pytest 输出 `8 passed, 1 skipped`。

两条 `worker_roundtrip` 命令均在 WSL2 的 Ubuntu 24.04 上通过验证，使用 RLinf `v0.4.0`（`28dea4ba`）、Ray 2.60.1 与 PyTorch 2.11.0+cu128。每次运行包含 4 个并行环境，完成 3 轮动作与观测交换，并核对 4 个重置前的终止观测与重置结果；CUDA 仿真使用 RTX 5070 Ti。

12 轮 PPO 短测（`runner.max_epochs=12`）在相同的 WSL2 环境中通过，直接复用 RLinf 的 `MLPPolicy`、`MultiStepRolloutWorker`、`EmbodiedFSDPActor` 与 `EmbodiedRunner`，每轮执行 patch 权重同步，共完成 12 轮更新与 1,152 条 Newton 状态转移。这 12 轮中，rollout 平均奖励为 `-0.079` 到 `-0.070`，`actor/total_loss` 为 `0.154` 到 `0.229`，`critic/value_loss` 为 `0.461` 到 `0.686`，`actor/grad_norm` 为 `5.172` 到 `7.214`。

### CUDA 适配层吞吐量

测量 CUDA 适配层吞吐量时，在 Linux 或 WSL2 的 bash 环境中对每个批量大小用独立进程运行 3 次。下表结果来自 WSL2 上的 RTX 5070 Ti。吞吐量包含观测读回，取 3 次中的中位数；显存峰值取 Warp CUDA 显存池在 3 次运行中报告的最高值。

```shell
for count in 32 128 512; do
  for trial in 1 2 3; do
    python -m envs.newton.newton_env.benchmark --num-envs "$count" --warmup 30 --steps 300
  done
done
```

| CUDA 并行环境数 | 每秒环境步数中位数 | Warp 显存池峰值（MiB） |
| ---: | ---: | ---: |
| 32 | 24,747 | 0.167 |
| 128 | 97,778 | 0.392 |
| 512 | 392,241 | 1.436 |
