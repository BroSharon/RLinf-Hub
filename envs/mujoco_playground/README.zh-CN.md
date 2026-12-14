# MuJoCo Playground SO101PickCube

[English](README.md) | [简体中文](README.zh-CN.md)

使用 [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) 的 `SO101PickCube` 做基于状态观测的 PPO 训练。RLinf 0.3.0 用一个 worker 托管 CPU 或 MuJoCo Warp 仿真环境，RSL-RL 在主进程训练 policy。

## 安装

在 Hub 根目录使用 Python 3.12 或 3.13 安装依赖。首次运行时若资产缓存为空，需要安装 Git 并能访问 GitHub。Playground 1.1.0 会拉取 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) 在 commit `370c43965323c0944b433b202aac5058b5f907a9` 上的资产。

`MUJOCO_GL` 默认用 EGL 在无窗口环境中渲染。如果系统没有 EGL，但已安装 OSMesa，可以把它设为 `osmesa`。

```bash
python -m pip install rlinf==0.3.0
python -m pip install -r envs/mujoco_playground/requirements.txt
export MUJOCO_PLAYGROUND_LOCAL_DIR="$PWD/.playground-assets"
mkdir -p "$MUJOCO_PLAYGROUND_LOCAL_DIR"
export RAY_ADDRESS=local RAY_TMPDIR=/tmp OMP_NUM_THREADS=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYTHONPATH="$PWD/envs/mujoco_playground${PYTHONPATH:+:$PYTHONPATH}"
```

## 运行

启动本地 Ray 集群，在 CPU 上用 4 个并行环境跑 1 轮 PPO 更新。可在命令行传入 `num_envs`、`seed`、`iterations` 和 `output_dir` 覆盖 [Hydra 默认配置](configs/so101_pickcube.yaml)。

```bash
CUDA_VISIBLE_DEVICES="" python -m playground_hub.train
```

`model_0.pt` 和 TensorBoard 日志写入 `outputs/so101-pickcube`。

## Worker 输入和输出

每步输入的 action batch 形状为 `[num_envs, 6]`。Worker 调用 Playground 自带的 VecEnv wrapper。action 和结果均以 CPU tensor 的形式通过 Ray 传输。`policy` 和 `critic` 的观测形状均为 `[num_envs, 24]`，reward 和 done 每个环境各有一个值。原生 wrapper 会先 reset 已结束的环境，再返回下一条观测，同时保留 PPO 所需的 timeout 标志。

## 验证

在同一终端运行 Playground 原生环境与 Hub worker 的 rollout 对照。对 2 个 CPU 环境给出相同的 action，逐步核对观测、reward、done 和 timeout，直到两个环境都经历一次 reset。

```bash
python -m pip install pytest
CUDA_VISIBLE_DEVICES="" SO101_NATIVE_CHECKPOINT="" python -m pytest -q envs/mujoco_playground/tests
```

预期 CPU rollout 测试通过。将 `SO101_NATIVE_CHECKPOINT` 留空即可跳过 GPU 测试。

### 单卡验证

使用支持 CUDA 的 PyTorch，沿用安装段的环境变量，并按验证段安装 `pytest`。将 `CUDA_VISIBLE_DEVICES` 设为分配到的单张 GPU 的完整 UUID。若调度器只给了物理编号，可用 `nvidia-smi -L` 查 UUID。如果调度器预设了 `0,1` 之类的列表，运行下面的命令前，先运行 `export CUDA_VISIBLE_DEVICES='<assigned GPU UUID>'`，填入已分配的一张卡的 UUID。在独立主机上未设置该变量或将它留空时，命令会选择物理 GPU 0。

RLinf 按宿主机的物理编号分配设备。分到物理 GPU 3 时，`SO101_WORKER_GPU_RANK=3`，PyTorch 将这张卡识别为 `cuda:0`。

先用原生 runner 训练并保存 checkpoint，再由 Hub 加载并续跑一次 PPO，最后运行 GPU rollout 测试。GPU 测试通过 `SO101_NATIVE_CHECKPOINT` 读取 checkpoint 路径，通过 `SO101_WORKER_GPU_RANK` 读取物理编号。请使用可信来源的 checkpoint。

```bash
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --id=0 --query-gpu=uuid --format=csv,noheader)}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?Set the assigned GPU UUID}"
SO101_WORKER_GPU_RANK="$(
  if [[ "$CUDA_VISIBLE_DEVICES" =~ ^GPU-[[:xdigit:]-]+$ ]]; then
    nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=index --format=csv,noheader,nounits
  fi
)"
export SO101_WORKER_GPU_RANK="${SO101_WORKER_GPU_RANK:?Set CUDA_VISIBLE_DEVICES to one assigned GPU UUID}"
playground train rsl_rl --env=SO101PickCube --device=cuda --seed=0 \
  --overrides='{"nworld":16,"max_iterations":1}' --logdir=outputs/so101-native
export SO101_NATIVE_CHECKPOINT="$PWD/outputs/so101-native/model_0.pt"
python -m playground_hub.train device=cuda worker_gpu_rank="$SO101_WORKER_GPU_RANK" \
  num_envs=16 seed=0 resume_path="$SO101_NATIVE_CHECKPOINT" output_dir=outputs/so101-resumed
python -m pytest -q envs/mujoco_playground/tests -k gpu
```

对照覆盖 16 个环境，每个环境经历一次 timeout reset。测试也会检查 CUDA action batch 能否经 CPU RPC 传输，并确认只有到达时限的环境才会 reset。观测和 reward 的绝对容差分别为 `5e-6` 和 `1e-6`。done、timeout、step type 和恢复后的 actor、critic、optimizer state 要求逐项一致。

单 B200 的观测最大差为 `1.94e-6`，两次独立原生 rollout 之间的最大差为 `1.92e-6`。续跑一次 PPO 更新采样 384 次状态转移，并写入 `outputs/so101-resumed/model_0.pt`。

### 短训练

沿用上方的 GPU 设置，从头跑 5 次 PPO 更新。

```bash
python -m playground_hub.train device=cuda worker_gpu_rank="$SO101_WORKER_GPU_RANK" \
  num_envs=16 seed=0 iterations=5 output_dir=outputs/so101-five-updates
```

单 B200 的实测共采样 1,920 次状态转移，并保存 `model_4.pt`。终端会显示每次更新的 loss 和各项 reward。这次运行的 success reward 日志均为 `0.0000`。

实测覆盖单卡、单 worker 的状态观测。更大批量、分布式训练、成功抓取评估和仿真完整状态恢复后的轨迹一致性尚未验证。
