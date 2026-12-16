# 面向 RLinf 的 Cosmos Policy

[English](README.md) | [简体中文](README.zh-CN.md)

本目录提供 [NVIDIA Cosmos Policy Predict2-2B](https://github.com/NVlabs/cosmos-policy) 的 RLinf 推理适配。安装后可使用 RLinf 的 Hugging Face rollout worker 运行 LIBERO 评测。

## 支持范围

- 支持标准 LIBERO 观测与 `suite: libero`，默认评测套件为 LIBERO 10。
- 使用 `nvidia/Cosmos-Policy-LIBERO-Predict2-2B` checkpoint、配套统计文件和 T5 文本缓存。
- 输入两路相机图像、8 维机器人状态和任务指令，输出 CPU FP32 `[B, 16, 7]` 动作块。
- 通过 `RLINF_EXT_MODULE=cosmos_policy` 注册模型，使用 RLinf 的 Hugging Face rollout worker 和标准评测入口。
- 尚未实现训练、actor replay、logprob 计算和 value 预测，相关调用会抛出 `NotImplementedError`。

下表列出 NVIDIA CUDA 环境使用的依赖版本。

| 组件 | 版本或提交 |
|---|---|
| RLinf | `1ddb94fa27ea8447e83f6c11ceb2475ed8cc3c74` |
| Cosmos Policy 上游源码 | `18a2accadf4e7a3531e56754102af5a24d2316da` |
| Python | 3.11 |
| PyTorch / TorchVision / TorchAudio | 2.11.0 / 0.26.0 / 2.11.0 |
| CUDA | 12.8 |
| FlashAttention | 2.8.3 |
| Transformer Engine | 2.17.0 |

## 目录结构

```text
models/cosmos_policy/
├── README.md
├── README.zh-CN.md
├── requirements.txt
├── constraints.txt
├── uv.toml
├── configs/
│   ├── cosmos_policy.yaml
│   ├── libero_10_cosmos_policy_eval.yaml
│   └── parity/
│       └── libero_spatial_task0.yaml
├── cosmos_policy/
│   ├── __init__.py
│   ├── adapter.py
│   └── observation.py
└── tests/
    ├── libero_parity.py
    ├── test_cosmos_policy.py
    └── ray_smoke.py
```

## 安装

### 1. 准备 RLinf LIBERO 环境

将两个路径替换为实际仓库位置，在 RLinf 仓库中创建并激活 LIBERO 环境。

```bash
export RLINF_PATH=/path/to/RLinf
export RLINF_HUB_PATH=/path/to/RLinf-Hub

cd "$RLINF_PATH"
bash requirements/install.sh embodied --env libero
source .venv/bin/activate
```

### 2. 安装 Cosmos Policy 依赖

回到 Hub 根目录，把 RLinf 源码和 Hub 模块都加入 `PYTHONPATH`，再安装项目依赖。

```bash
cd "$RLINF_HUB_PATH"
export COSMOS_POLICY_HUB_DIR="$PWD/models/cosmos_policy"
export PYTHONPATH="$RLINF_PATH:$COSMOS_POLICY_HUB_DIR${PYTHONPATH:+:$PYTHONPATH}"

uv --config-file models/cosmos_policy/uv.toml pip install \
  -r models/cosmos_policy/requirements.txt
```

依赖安装到当前 RLinf 虚拟环境，`requirements.txt` 安装固定提交的官方 Cosmos Policy 包和额外运行依赖。`constraints.txt` 约束 PyTorch 版本、NumPy 1.x 及 Ray 所需的 protobuf 范围。

`uv.toml` 让 FlashAttention 和 Transformer Engine 的 PyTorch 扩展使用当前环境中的 PyTorch 编译，并将并行编译任务数设为 4。Transformer Engine 2.17.0 的 PyTorch 扩展声明了 CUDA 13 核心依赖，该配置为 CUDA 12 构建选择对应的核心库。

编译需要 CUDA 12.8 工具包、`nvcc` 和 C++ 编译器。LIBERO 仿真使用 MuJoCo EGL，还需要容器内可加载的 NVIDIA 图形驱动库。创建 NVIDIA 容器时设置 `--gpus all` 和 `NVIDIA_DRIVER_CAPABILITIES=all`，由 NVIDIA Container Toolkit 挂载宿主机驱动库。

## 准备模型资源

评测默认从 [Hugging Face 模型仓库](https://huggingface.co/nvidia/Cosmos-Policy-LIBERO-Predict2-2B) 获取下列文件。使用本地文件时，请将同一版本的三个文件放在一起。

| 文件 | 用途 |
|---|---|
| `Cosmos-Policy-LIBERO-Predict2-2B.pt` | Cosmos Policy 模型权重 |
| `libero_dataset_statistics.json` | proprio 归一化和动作反归一化统计量 |
| `libero_t5_embeddings.pkl` | LIBERO 任务指令的预计算 T5 embedding |

在已激活的环境中运行以下命令，将已验证版本下载到本地。

```bash
COSMOS_POLICY_ASSETS_DIR="$RLINF_HUB_PATH/outputs/Cosmos-Policy-LIBERO-Predict2-2B"
hf download nvidia/Cosmos-Policy-LIBERO-Predict2-2B \
  --revision cb689ec0e3347c13667d70a78a3447388f5c3bb8 \
  --local-dir "$COSMOS_POLICY_ASSETS_DIR"
```

如果已有本地文件，将 `COSMOS_POLICY_ASSETS_DIR` 设为资源目录的绝对路径。上游加载器还会通过 Hugging Face 缓存读取视频 tokenizer 等资源。

## 向 RLinf 注册

在当前环境中导出扩展模块名。

```bash
export RLINF_EXT_MODULE=cosmos_policy
```

`RLINF_EXT_MODULE` 让每个 Ray worker 导入模块并调用 `register()`。评测 YAML 另外配置 Hydra 回调，在主进程进入 RLinf 的 `validate_cfg()` 前完成注册。

```yaml
hydra:
  callbacks:
    register_cosmos_policy:
      _target_: cosmos_policy.RegisterCosmosPolicy
```

`register()` 可重复调用。独立执行注册命令只能检查该 Python 进程中的注册，后续评测主进程的注册由该回调完成。

运行以下命令检查当前环境中的模型注册。

```bash
python -c 'import cosmos_policy; cosmos_policy.register(); from rlinf.config import SupportedModel; print(SupportedModel.get("cosmos_policy").value)'
```

预期输出：

```text
cosmos_policy
```

## 配置与运行

### 模型配置

[模型配置](configs/cosmos_policy.yaml) 包含权重路径、相机输入、归一化参数和采样参数。

| 配置项 | 含义 |
|---|---|
| `model_path` | 本地 checkpoint 路径或 HF repo ID，映射为官方 `ckpt_path` |
| `config_name` | 官方实验注册名，映射为官方 `config` |
| `config_file` | 官方加载器使用的配置模块路径 |
| `suite` | 观测与采样布局，当前支持 `libero` |
| `dataset_stats_path` | 与权重匹配的归一化统计文件 |
| `t5_text_embeddings_path` | 任务指令文本缓存 |
| `chunk_size` / `action_dim` | 每次生成的动作数量与每步控制维度，默认 16 / 7 |
| `num_action_chunks` | RLinf 每次执行的动作数量，默认 16 |
| `num_denoising_steps_action` | 动作去噪步数，默认 5 |
| `seed` / `randomize_seed` | 官方采样器的随机种子与随机化选项 |

`config_name: cosmos_predict2_2b_480p_libero__inference_only` 是官方模型实验注册名。`config_file: cosmos_policy/config/config.py` 使用上游加载器所需的模块相对路径。

`seed`、`randomize_seed` 和 `num_denoising_steps_action` 仅在配置中提供时传给官方采样器，省略后使用其函数默认值。相机和归一化字段由模型 YAML 显式提供，需与 checkpoint 的输入布局匹配。

官方 LIBERO 实验配置使用 BF16 推理。适配器校验 `precision: bf16`，沿用上游的推理精度和 autocast 设置。返回给 RLinf 的动作块是 CPU FP32。

### LIBERO 10 评测配置

[LIBERO-10 评测配置](configs/libero_10_cosmos_policy_eval.yaml) 从 RLinf 加载 LIBERO 环境，并将 Hub 的模型配置放在 `rollout.model` 下。默认使用模型配置中的 Hugging Face 路径。

### 启动评测

激活环境并设置仓库路径后，从 RLinf 根目录运行标准 Bash 评测脚本。

```bash
source "$RLINF_PATH/.venv/bin/activate"
export COSMOS_POLICY_HUB_DIR="$RLINF_HUB_PATH/models/cosmos_policy"
export PYTHONPATH="$RLINF_PATH:$COSMOS_POLICY_HUB_DIR${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=cosmos_policy

cd "$RLINF_PATH"
bash evaluations/run_eval.sh \
  libero_10_cosmos_policy_eval \
  --config-path "$COSMOS_POLICY_HUB_DIR/configs"
```

## 输入、归一化与动作输出

RLinf rollout worker 传给适配器的观测格式如下。

| RLinf 输入 | 格式 | Cosmos Policy 输入 |
|---|---|---|
| `main_images` | `[B,H,W,3]` 或 `[B,3,H,W]` | `primary_image` |
| `wrist_images` | `[B,H,W,3]` 或 `[B,3,H,W]` | `wrist_image` |
| `states` | `[B,8]` | 9 维 `proprio` |
| `task_descriptions` | 长度为 B 的字符串列表 | 单个任务指令 |

RLinf 的状态顺序为位置 3、轴角 3、夹爪关节位置 2。适配器将轴角转换为四元数，并重排为夹爪 2、位置 3、四元数 xyzw 4。

标准 RLinf LIBERO 已将相机图像旋转 180°。适配器根据 `flip_images` 修正为官方模型需要的方向，并转换为连续的 HWC `uint8` NumPy 数组。浮点图像在最大值不超过 1 时按 `[0,1]` 缩放，其他浮点图像按 `[0,255]` 处理。

官方采样器完成 JPEG 压缩、缩放、训练增强对应的中心裁剪、proprio 归一化和动作反归一化。模型输出直接转换为连续的 CPU FP32 `[B,16,7]` 动作，并检查形状及是否包含 NaN 或 Inf。

每个 rollout worker 按观测顺序逐环境调用官方采样器。RLinf 负责执行动作块和收集下一批观测。

## 验证

### 离线 CPU 测试

从 Hub 根目录运行接口测试。

```bash
source "$RLINF_PATH/.venv/bin/activate"
cd "$RLINF_HUB_PATH"
export PYTHONPATH="$RLINF_PATH:$PWD/models/cosmos_policy${PYTHONPATH:+:$PYTHONPATH}"

python -m pytest -q models/cosmos_policy/tests/test_cosmos_policy.py
```

测试覆盖注册与配置组合、上游参数传递、观测转换、动作校验、batch 顺序及模型参数管理。上游权重加载和采样由 mock 替代，测试可在 CPU 环境运行。51 项全部通过。独立注册检查返回 `cosmos_policy`。

### Ray smoke 测试（官方权重）

沿用上述环境，在 Hub 根目录运行脚本。默认启动 2 个 Ray worker，每个 worker 使用一张可见 GPU。

```bash
python models/cosmos_policy/tests/ray_smoke.py
```

脚本默认读取 `configs/cosmos_policy.yaml`。要使用本地模型资源，复制这份配置，将 `model_path`、`dataset_stats_path` 和 `t5_text_embeddings_path` 改为对应的本地路径，再将 `COSMOS_POLICY_CONFIG` 设为配置副本的路径。可用 `COSMOS_POLICY_RAY_WORKERS` 指定 worker 数量。

默认任务指令为 `put both the alphabet soup and the tomato sauce in the basket`。可用 `COSMOS_POLICY_SMOKE_TASK` 指定 T5 缓存中的其他任务指令。测试通过后打印 `RAY_SMOKE_OK`。

在两张 NVIDIA A100-SXM4 80 GB 上实测。两个 worker 均通过测试，输出形状为 `[1, 16, 7]` 的 CPU FP32 动作块。下表列出预热后的单次推理延迟和 PyTorch 峰值显存分配量。

| Ray worker | 单次动作块推理延迟 | 峰值已分配显存 |
|---|---:|---:|
| 0 | 404.63 ms | 7727.27 MiB |
| 1 | 403.90 ms | 7727.27 MiB |

### LIBERO 10 闭环评测

完成安装并下载模型资源后，在同一个 Bash shell 中运行以下命令。把 `COSMOS_POLICY_ASSETS_DIR` 设为包含权重、归一化统计文件和 T5 缓存的目录，并通过 `CUDA_VISIBLE_DEVICES` 指定 GPU。命令使用 RLinf 标准评测入口，将三个本地路径传给 `rollout.model`。

```bash
(
  set -e
  : "${COSMOS_POLICY_ASSETS_DIR:?Set COSMOS_POLICY_ASSETS_DIR to the absolute model directory}"
  source "$RLINF_PATH/.venv/bin/activate"
  export COSMOS_POLICY_HUB_DIR="$RLINF_HUB_PATH/models/cosmos_policy"
  export PYTHONPATH="$RLINF_PATH:$COSMOS_POLICY_HUB_DIR${PYTHONPATH:+:$PYTHONPATH}"
  export RLINF_EXT_MODULE=cosmos_policy
  export EMBODIED_PATH="$RLINF_PATH/examples/embodiment"
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_TYPE=standard
  export RAY_ADDRESS=local

  cd "$RLINF_PATH"
  python evaluations/eval_embodied_agent.py \
    --config-path "$COSMOS_POLICY_HUB_DIR/configs" \
    --config-name libero_10_cosmos_policy_eval \
    "rollout.model.model_path=$COSMOS_POLICY_ASSETS_DIR/Cosmos-Policy-LIBERO-Predict2-2B.pt" \
    "rollout.model.dataset_stats_path=$COSMOS_POLICY_ASSETS_DIR/libero_dataset_statistics.json" \
    "rollout.model.t5_text_embeddings_path=$COSMOS_POLICY_ASSETS_DIR/libero_t5_embeddings.pkl"
)
```

使用上文固定版本的官方权重在 8 张 NVIDIA A100-SXM4 80 GB 上实测，48 个并行环境运行 10 轮 rollout。每条轨迹记录 528 步。RLinf 在终端和 TensorBoard 中输出以下结果。

| 指标 | 结果 |
|---|---:|
| 轨迹数（`num_trajectories`） | 480 |
| 轨迹中至少成功一次（`success_once`） | 97.29%（467 / 480） |
| 轨迹最后一步成功（`success_at_end`） | 82.92%（398 / 480） |

### LIBERO 单任务对照验证

完成安装和模型资源准备后，在 Bash shell 中激活 RLinf 虚拟环境并设置 `RLINF_PATH` 和 `RLINF_HUB_PATH`。此命令复用上文下载的模型资源。若资源存放在其他位置，请将 `COSMOS_POLICY_ASSETS_DIR` 设为该绝对路径。使用一张分配给你的 NVIDIA GPU，并用数字编号设置 `CUDA_VISIBLE_DEVICES`。例如，分到 GPU 0 就执行 `export CUDA_VISIBLE_DEVICES=0`。如果调度器给的是 GPU UUID 或多张卡，可以用 `nvidia-smi --query-gpu=index,uuid --format=csv` 查找其中一张已分配 GPU 的数字编号。此配置在这张卡上各启动一个 rollout worker 和 environment worker。

这一配置选定 LIBERO Spatial 的任务 0 和初始状态 0，正式执行前先运行 10 个 settling steps。第一条 Python 命令分别将原生和 RLinf 环境重置到同一个固定初始状态，对照完成 settling steps 后的观测和首个 action chunk，检查 RLinf 是否将该 chunk 的 7 维动作原样传给 LIBERO，最后运行一个原生 episode。第二条 Python 命令使用 RLinf 的标准评测入口运行一次闭环。

```bash
(
  set -e
  if [[ ! "${CUDA_VISIBLE_DEVICES:-}" =~ ^[0-9]+$ ]]; then
    printf '%s\n' 'Set CUDA_VISIBLE_DEVICES to one assigned GPU index.' >&2
    exit 1
  fi
  export CUDA_VISIBLE_DEVICES
  cd "$RLINF_HUB_PATH"
  export COSMOS_POLICY_HUB_DIR="$RLINF_HUB_PATH/models/cosmos_policy"
  export PYTHONPATH="$RLINF_PATH:$COSMOS_POLICY_HUB_DIR${PYTHONPATH:+:$PYTHONPATH}"
  export EMBODIED_PATH="$RLINF_PATH/examples/embodiment"
  export RLINF_EXT_MODULE=cosmos_policy DETERMINISTIC=True
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
  export RAY_ADDRESS=local RAY_TMPDIR=/tmp
  export COSMOS_LIBERO_CKPT="${COSMOS_POLICY_ASSETS_DIR:-$RLINF_HUB_PATH/outputs/Cosmos-Policy-LIBERO-Predict2-2B}"
  export COSMOS_PARITY_OUTPUT="$PWD/outputs/cosmos-libero-parity"

  python "$COSMOS_POLICY_HUB_DIR/tests/libero_parity.py" \
    "$COSMOS_LIBERO_CKPT" "$COSMOS_PARITY_OUTPUT"
  python "$RLINF_PATH/evaluations/eval_embodied_agent.py" \
    --config-path "$COSMOS_POLICY_HUB_DIR/configs" \
    --config-name libero_10_cosmos_policy_eval +parity=libero_spatial_task0
)
```

对照结果保存在输出目录的 `native-parity.json`。用官方 checkpoint 在单张 B200 上实测，完成 settling steps 后，两条路径送入 Cosmos Policy 的两路相机图像均逐像素一致，首个 `[1, 16, 7]` action chunk 也逐值一致。Proprioception 的最大绝对误差为 `8.48e-8`。

原生闭环在第 75 个动作首次成功。RLinf 执行完最后一个 16-action chunk，记录的 `success_once=1.0`、`episode_len=80`。RLinf 的 episode reward 按首次成功前的步数对 return 取平均。用日志中的 return 除以该 reward（`5.0 / 0.06666667`），可推算首次成功发生在第 75 步。

本次对照覆盖一个任务和一个初始状态。本地 B200 复验使用 Python 3.10.21、PyTorch 2.7.0+cu128、LIBERO 0.1.1、MuJoCo 3.3.2 和 RoboSuite 1.4.0。RLinf 与 Cosmos Policy 均使用上文固定的源码版本。
