# RLinf 单轮数学推理 RLOO 配置

[English](README.md) | [简体中文](README.zh-CN.md)

本扩展实现 [REINFORCE Leave-One-Out（RLOO）](https://aclanthology.org/2024.acl-long.662/)。每个回答的奖励减去同题其他回答的平均奖励，得到该回答的优势。策略损失将一个回答中有效 token 的对数概率之和乘以负优势，再对所有回答取平均。空回答也计入分母，贡献为零。

固定使用 RLinf `main` 提交 `c554a1a`。标准单轮推理入口通过 `RLINF_EXT_MODULE=rloo` 加载优势估计、策略损失和序列聚合函数。FSDP actor 负责训练，RLinf 的 SGLang worker 负责采样。

## 支持范围

单节点共置 FSDP，每道题的整组回答分配在同一 actor rank。每批新采样的数据只更新一次策略；按原始策略分布采样（温度为 1），关闭奖励下采样、优势归一化、KL 和熵正则。配置使用定长补齐。多轮交互、回放和动态打包不在本配置范围内。

## 安装

在 x86-64 Linux 上安装，需 glibc 2.34 或更高版本，以及兼容 CUDA 12.9 或 13.0 的 GPU 环境。准备 Git、curl、CMake 和 C/C++ 工具链。确保 `PATH` 上有 `uv`，或提供 `pip` 供安装脚本安装 `uv`。

如果还没有 RLinf 核心仓库，请在 RLinf-Hub 根目录执行以下命令。

```bash
git clone https://github.com/RLinf/RLinf.git ../RLinf
```

如果核心仓库位于其他位置，请将 `RLINF_REPO` 设为其绝对路径。在 RLinf-Hub 根目录执行以下命令，安装 SGLang `0.5.12.post1` 的固定版本依赖及 RLOO 扩展依赖。

```bash
export RLINF_REPO="${RLINF_REPO:-$PWD/../RLinf}"
(
  cd "$RLINF_REPO" &&
  git checkout c554a1a7e8616b5070a3133a5823ea1713d607d9 &&
  TEST_BUILD=1 UNINSTALL_FA4=1 bash requirements/install.sh agentic --install-rlinf --engine sglang \
    --python 3.11 --sglang 0.5.12.post1 --no-flash-attn --no-apex --no-root
) && "$RLINF_REPO/.venv/bin/python" -m pip install -r algorithms/rloo/requirements.txt && \
  "$RLINF_REPO/.venv/bin/python" -m pip uninstall -y sgl-deep-gemm
```

FSDP actor 使用 PyTorch 缩放点积注意力（SDPA），SGLang 使用 Triton 采样。本 bf16 配置无需 DeepGEMM。在 H100 上，可选包 `sgl-deep-gemm==0.1.0` 会向 Python 模块注册表写入非模块对象，导致固定版本的 RLinf 无法加载 SGLang。上面的卸载命令仅作用于本配置的虚拟环境。

## 设置终端环境

每次新开 Bash 终端时，先切换到 RLinf-Hub 根目录，再运行以下命令。使用已有模型或数据时，可提前设置对应路径。恢复训练时请沿用同一输出目录。

```bash
export RLINF_REPO="${RLINF_REPO:-$PWD/../RLinf}"
source "$RLINF_REPO/.venv/bin/activate"
export PYTHONPATH="$PWD/algorithms/rloo:$RLINF_REPO${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=rloo
export RLOO_MODEL_PATH="${RLOO_MODEL_PATH:-$PWD/outputs/rloo_assets/model}"
export RLOO_TRAIN_DATA="${RLOO_TRAIN_DATA:-$PWD/outputs/rloo_assets/data/AReaL-boba-106k.jsonl}"
export RLOO_OUTPUT_DIR="${RLOO_OUTPUT_DIR:-$PWD/outputs/rloo}"
RLOO_RUN=(python "$RLINF_REPO/examples/reasoning/main_grpo.py"
  --config-path "$PWD/algorithms/rloo/configs" --config-name qwen2.5-1.5b-rloo)
```

## 下载模型和数据集

完成终端环境设置后，下载指定版本的公开模型和训练数据。下载时，请将 `RLOO_TRAIN_DATA` 的文件名设为 `AReaL-boba-106k.jsonl`；使用已有本地副本时，文件名可以自定。

```bash
hf download Qwen/Qwen2.5-Math-1.5B \
  --revision 4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2 \
  --local-dir "$RLOO_MODEL_PATH"
hf download --repo-type dataset inclusionAI/AReaL-boba-Data \
  AReaL-boba-106k.jsonl --revision 1799c00be3f1216ab55a5cae3562d654dbfd7d82 \
  --local-dir "$(dirname "$RLOO_TRAIN_DATA")"
```

## 运行训练

`RLOO_RUN` 调用 RLinf 自带的 `main_grpo.py`，并传入[项目配置](configs/qwen2.5-1.5b-rloo.yaml)。先在 CPU 上查看完整配置。

```bash
"${RLOO_RUN[@]}" --cfg job --resolve
```

预期输出包含 `adv_type: rloo`、`loss_type: rloo` 和 `loss_agg_func: rloo-completion-mean`。在单卡 GPU 环境下运行：

```bash
"${RLOO_RUN[@]}"
```

默认取前 256 行训练数据，每次采样 8 道题、每题 4 个回答。actor 和数据种子均为 `1234`，学习率为 `1e-6`。两次更新完成后，日志应出现 `Step limit given by max_steps=2 reached`。`$RLOO_OUTPUT_DIR/rloo-qwen2.5-math-1.5b/checkpoints/global_step_2/` 下应同时存在 `actor/` 和 `data/data.pt`。

另起训练进程，加载第 2 步的 checkpoint 并继续更新一步：

```bash
"${RLOO_RUN[@]}" runner.max_steps=3 \
  "runner.resume_dir=$RLOO_OUTPUT_DIR/rloo-qwen2.5-math-1.5b/checkpoints/global_step_2"
```

日志应显示 `Setting global step to 2`，随后保存 `global_step_3/`。在 Hub 根目录用 CPU 检查数据位置、Adam 计数器和权重变化。以下是本模型的预期输出示例：

```bash
python algorithms/rloo/tests/verify_checkpoints.py "$RLOO_OUTPUT_DIR/rloo-qwen2.5-math-1.5b" --steps 2 3
```

```text
Steps 2 -> 3; dataloader and 338 Adam counters agree.
All 339 model tensors finite; 339 changed.
```

## 验证

完成终端环境设置后，在 Hub 根目录运行 CPU 测试和双进程 Ray 检查。

```bash
python -m pip install pytest
python -m pytest -q algorithms/rloo/tests/test_rloo.py
python algorithms/rloo/tests/ray_smoke.py
```

预期为 `34 passed, 1 skipped`，跳过的是可选 CUDA 测试。测试覆盖留一法优势、序列损失、梯度、空回答、padding 中的非有限值和原生 FSDP actor 的优势分发。两个 Ray worker 分别加载扩展并反向传播，成功后打印 `RLOO_RAY_OK`。

另在 GPU 环境执行 CUDA 损失和梯度检查：

```bash
RLOO_GPU_SMOKE=1 python -m pytest -q algorithms/rloo/tests/test_rloo.py -k gpu_objective
```

预期为 `1 passed, 34 deselected`。

### 在 CPU 上与普通 REINFORCE 对照

策略以相同概率选择动作 0 或 1，奖励等于动作值。每组独立采样 4 次，测试枚举全部 16 种有序结果，测量损失对策略 logit 的梯度。普通 REINFORCE 直接用原始奖励计算梯度，不减去基线。

```bash
python -m pytest -q -s algorithms/rloo/tests/test_rloo.py::test_binary_policy_gradient_against_reinforce
```

| 估计方法 | 损失梯度均值 | 总体方差 |
|---|---:|---:|
| RLOO | −0.250000 | 0.010417 |
| 普通 REINFORCE | −0.250000 | 0.015625 |

对全部 16 个批次取平均后，两种方法的损失梯度都精确等于 −0.25；表中的方差降幅适用于该二元策略用例。语言模型配置按[维护者确认的接入范围](https://github.com/RLinf/RLinf/issues/1943#issuecomment-7312789069)，主要验证短程训练与断点恢复。

### 实测范围

Hub 提交 `fb91057` 在核心提交 `c554a1a` 上用一张 H100（80 GB）完成了两步训练。另起进程加载第 2 步的 checkpoint 后，训练推进至第 3 步。检查脚本确认数据加载位置向前推进，338 个 Adam 计数器均与步数一致，339 个模型张量均为有限值且全部发生变化。运行环境为 Python 3.11.14、PyTorch `2.11.0+cu130`、SGLang `0.5.12.post1` 和 Transformers `5.6.1`，使用原生 FSDP actor 和 SDPA。同一环境也通过了离线测试和可选 CUDA 梯度测试。

在 H100 上验证核心提交 `c554a1a` 时，我们分阶段更新了已有环境。最终安装命令尚待在全新环境中从头验证。

双进程 CPU Ray 检查和标准训练入口的配置检查均已通过。较早版本（Hub `d8153c9`、核心 `c663d6f`、SGLang `0.5.4`）使用已有环境完成了第 2 步至第 3 步的恢复，同版本的全新环境另行通过了 CPU、Ray 和 CUDA 检查。数学留出集准确率、多卡行为和论文规模的 RLHF 效果仍待验证。
