# LocoMuJoCo UnitreeH1 行走

[English](README.md) | [简体中文](README.zh-CN.md)

在 [LocoMuJoCo](https://github.com/robfiras/loco-mujoco) 的 UnitreeH1 行走模仿任务上，以状态观测为输入做 PPO 训练。RLinf 0.3.0 用一个 worker 运行 CPU 或 MuJoCo Warp 仿真，RSL-RL 在主进程更新 policy。

## 安装

先安装 Python 3.13 和 uv。在 Hub 根目录打开 Bash，并在同一个 shell 中运行以下示例。

首次运行会从 GitHub 和 Hugging Face 下载缺失的资源，包括 LocoMuJoCo 1.2.1 指定的机器人模型和公开的 UnitreeH1 行走轨迹。已有模型时，把 `LOCOMUJOCO_ROBOT_MODELS_PATH` 指向包含 `unitree_h1/` 和 `common/` 的目录。

无窗口渲染默认使用 EGL。如果主机支持 OSMesa，也可先运行 `export MUJOCO_GL=osmesa`。接着创建环境，并设置运行示例所需的环境变量。

```bash
python3.13 -m venv .venv
source .venv/bin/activate
uv pip install --torch-backend cpu rlinf==0.3.0 -r envs/loco_mujoco/requirements.txt
export RAY_ADDRESS=local RAY_TMPDIR=/tmp OMP_NUM_THREADS=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYTHONPATH="$PWD/envs/loco_mujoco${PYTHONPATH:+:$PYTHONPATH}"
```

## 运行

启动一个本地 CPU worker，使用无窗口 MuJoCo 后端。命令前的设备设置只对该命令生效。[Hydra 配置](configs/unitreeh1_walk.yaml) 设置每次 PPO 更新采样 24 步。在 Hub 根目录运行时，可覆盖 `seed`、`iterations` 和 `output_dir`，例如在命令末尾加上 `iterations=2`。

```bash
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu python -m loco_mujoco_hub.train
```

一次 PPO 更新后会生成 `outputs/unitreeh1-walk/model_0.pt`。

## 验证

在同一个 shell 中运行离线测试，检查 Hydra 配置加载、动作处理和 episode 状态更新。这些测试无需仿真资源，也无需启动 Ray。

```bash
uv pip install pytest
H1_TEST_MJWARP=0 CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu python -m pytest -q envs/loco_mujoco/tests
```

CPU 测试应全部通过，GPU rollout 测试默认跳过。

在另一组 CPU rollout 中，两边使用相同的预设动作。经过 128 步和 7 次 reset，原生环境与 RLinf worker 的结果一致。

### 单卡验证

沿用安装段的环境变量，按验证段安装 `pytest`。安装支持 CUDA 的 JAX 后，跑一次 PPO 更新和 rollout 对照。

将 `CUDA_VISIBLE_DEVICES` 设为分配到的一张 GPU 的完整 UUID。如果调度器给的是单个数字编号或 `0,1` 之类的列表，可用 `nvidia-smi -L` 找到已分配的一张卡，再将其 UUID 填入 `export CUDA_VISIBLE_DEVICES=GPU-…`。在独立主机上，未设置该变量或将它留空时，命令会选择物理 GPU 0。

`nvidia-smi` 查到的物理编号通过 `H1_WORKER_GPU_RANK` 传给 PPO 启动命令和 GPU 测试。分到物理 GPU 3 时，即使 JAX 将其识别为逻辑设备 0，也要使用 rank 3。一个 worker 在卡上运行 4 个环境，RSL-RL 在 CPU 上更新 policy。

```bash
uv pip install 'jax[cuda12]==0.10.1' && (
  set -e
  if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    CUDA_VISIBLE_DEVICES="$(nvidia-smi --id=0 --query-gpu=uuid --format=csv,noheader)"
  fi
  if [[ ! "$CUDA_VISIBLE_DEVICES" =~ ^GPU-[[:xdigit:]-]+$ ]]; then
    printf '%s\n' 'Set CUDA_VISIBLE_DEVICES to one assigned GPU UUID.' >&2
    exit 1
  fi
  H1_WORKER_GPU_RANK="$(nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=index --format=csv,noheader,nounits)"
  export CUDA_VISIBLE_DEVICES H1_WORKER_GPU_RANK
  export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
  python -m loco_mujoco_hub.train backend=mjwarp num_envs=4 \
    worker_gpu_rank="${H1_WORKER_GPU_RANK:?Could not resolve the GPU index}" output_dir=outputs/unitreeh1-warp
  H1_TEST_MJWARP=1 python -m pytest -q envs/loco_mujoco/tests -k mjwarp_rollout_matches_native
)
```

GPU rollout 测试已在单张 B200 上通过。对照覆盖 512 次状态转移和 12 次 reset。观测最大绝对差为 `4.77e-7`，reward 和 episode 结束标志一致。两边均出现上游默认 solver 的迭代上限警告。

PPO 命令在一次更新中采样 96 次状态转移，生成 `outputs/unitreeh1-warp/model_0.pt`。

实测范围为单卡、单 worker 的状态观测。尚未验证 policy 收敛、吞吐和分布式训练。
