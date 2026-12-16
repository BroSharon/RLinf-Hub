# HumanoidMimicGen G1 按钮任务

[English](README.md) | [简体中文](README.zh-CN.md)

在 [HumanoidMimicGen](https://github.com/NVlabs/humanoidmimicgen) 原生环境和 RLinf 0.3.0 的单个 CPU worker 中，回放同一段 G1 `LMPushButton` 录制动作，逐步对照结果。原生回放与保存轨迹存在偏差，训练和 GPU 仿真未验证。

## 安装

先安装 Python 3.12、Git 和 uv。在 Hub 根目录创建虚拟环境并安装 CPU 依赖，再用随依赖安装的 `hf` 命令从[公开 replay 数据集](https://huggingface.co/datasets/linkenv/humanoidmimicgen-g1-nine-task-action-replay)下载 G1 episode 的数据和元数据。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
uv pip install --torch-backend cpu rlinf==0.3.0 -r envs/humanoid_mimicgen/requirements.txt
hf download linkenv/humanoidmimicgen-g1-nine-task-action-replay \
  --repo-type dataset --revision 64f43f1b72901dabec2c504fd608357529a7d631 \
  --include 'datasets/02_push_button/meta/*' --include 'datasets/02_push_button/data/*/*' \
  --local-dir "$PWD/hmg-replay"
```

## 运行

在 Linux 上从 Hub 根目录运行，保持 `.venv` 激活。`requirements.txt` 中的 `humanoidmimicgen` 依赖会安装 MuJoCo 3.2.6。回放关闭渲染，但默认的 EGL 后端仍需系统提供 EGL 库。若无 EGL 且已安装 OSMesa，请先运行 `export MUJOCO_GL=osmesa`。

下方命令用 `dataset=...` 指定 [Hydra 配置](configs/pushbutton_replay.yaml) 中的数据集目录。脚本启动一个本地 RLinf worker，与原生环境分别执行 `episode_000000` 中的同一组低层控制动作。

```bash
export RAY_ADDRESS=local RAY_TMPDIR=/tmp
export MUJOCO_GL="${MUJOCO_GL:-egl}" OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/envs/humanoid_mimicgen${PYTHONPATH:+:$PYTHONPATH}"
CUDA_VISIBLE_DEVICES="" python -m humanoid_mimicgen_hub.replay dataset="$PWD/hmg-replay/datasets/02_push_button"
```

本次回放输出的 JSON 摘要如下。步数索引从 0 开始。

```json
{
  "steps": 1249,
  "native_worker_max_abs": 0.0,
  "native_recorded_max_abs": 1.488040535562488,
  "native_recorded_first_over_1e_5": 338,
  "reward_terminated_truncated_success": "exact",
  "first_success_step_zero_based": 360,
  "success_steps": 20,
  "final_success": false
}
```

worker 与原生环境的状态逐步一致（`native_worker_max_abs=0.0`），奖励、终止、截断和任务成功标志也完全一致。任务共 20 步判定成功，最后一步未成功。原生回放与保存轨迹在各状态分量上的最大绝对差于第 338 步首次超过上游回放脚本的容差 `1e-5`。

## 验证

保持 `.venv` 激活，在 Hub 根目录运行离线测试，检查 Hydra 配置、录制动作、任务校验、结果对照和资源释放。测试无需仿真资源或 Ray 集群。

```bash
uv pip install pytest
PYTHONPATH="$PWD/envs/humanoid_mimicgen${PYTHONPATH:+:$PYTHONPATH}" \
  python -m pytest -q envs/humanoid_mimicgen/tests
```

预期结果为 `20 passed`。
