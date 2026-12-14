# RLinf 的 Dr. GRPO

[English](README.md) | [简体中文](README.zh-CN.md)

本配置在 RLinf 中用 [Dr. GRPO](https://github.com/sail-sg/understand-r1-zero) 训练 Qwen2.5-Math-1.5B，处理单轮数学题。训练使用 RLinf 的标准推理训练入口和同卡 FSDP actor，针对 `main` 提交 `c554a1a7e8616b5070a3133a5823ea1713d607d9`。

优势估计函数 `dr_grpo` 从每个回答的奖励中减去同一道题的回答组均值，保留原有奖励尺度。RLinf 的 PPO actor 损失通过 `dr_grpo_fixed_length` 对有效 token 的损失求和，再除以 `B × L_max`。批次内的 `B` 个回答全部计入分母，包括空回答，计算方式见[参考实现](https://github.com/sail-sg/understand-r1-zero/blob/dfca49dd460ee7cc8e4a5a162c876a7fd6993b87/train_zero_math.py#L286-L308)。各批次大小相同，回答补齐到固定长度，同一道题的回答保持完整分组。配置关闭优势白化、KL 惩罚和熵奖励。

## 安装

准备 glibc 2.34 或更高版本的 x86-64 Linux 主机、支持 CUDA 12.9 或 13.0 的 NVIDIA 驱动及工具链、编译器、CMake、Git 和 curl。确保 `PATH` 上有 `uv`，或提供 `pip` 供安装脚本安装 `uv`。在 Hub 根目录可用 `git clone https://github.com/RLinf/RLinf.git ../RLinf` 获取 RLinf。已有本地仓库时，将 `RLINF_REPO` 设为其绝对路径。固定提交的安装脚本为本配置选择 SGLang `0.5.12.post1`、PyTorch `2.11.0` 和 Transformers `5.6.1`。

```bash
export RLINF_REPO="${RLINF_REPO:-$PWD/../RLinf}"
(
  cd "$RLINF_REPO" &&
  git checkout c554a1a7e8616b5070a3133a5823ea1713d607d9 &&
  TEST_BUILD=1 UNINSTALL_FA4=1 bash requirements/install.sh agentic --install-rlinf --engine sglang \
    --python 3.11 --sglang 0.5.12.post1 --no-flash-attn --no-apex --no-root
) && "$RLINF_REPO/.venv/bin/python" -m pip install -r algorithms/dr_grpo/requirements.txt && \
  "$RLINF_REPO/.venv/bin/python" -m pip uninstall -y sgl-deep-gemm
```

FSDP actor 使用 PyTorch 缩放点积注意力（SDPA），SGLang 使用 Triton 采样。本 bf16 配置无需 DeepGEMM。在 H100 上，可选包 `sgl-deep-gemm==0.1.0` 会向 Python 模块注册表写入非模块对象，导致固定版本的 RLinf 无法加载 SGLang。上面的卸载命令仅作用于本配置的虚拟环境。

## 配置终端环境

在每个新终端中，先进入 Hub 根目录，执行以下命令，再下载资源、训练或测试。已导出的模型、数据和输出路径优先于默认值。

```bash
export RLINF_REPO="${RLINF_REPO:-$PWD/../RLinf}"
source "$RLINF_REPO/.venv/bin/activate"
export PYTHONPATH="$PWD/algorithms/dr_grpo${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=dr_grpo
export DR_GRPO_MODEL_PATH="${DR_GRPO_MODEL_PATH:-$PWD/outputs/dr_grpo_assets/model}"
export DR_GRPO_TRAIN_DATA="${DR_GRPO_TRAIN_DATA:-$PWD/outputs/dr_grpo_assets/data/AReaL-boba-106k.jsonl}"
export DR_GRPO_OUTPUT_DIR="${DR_GRPO_OUTPUT_DIR:-$PWD/outputs/dr_grpo}"
config_dir="$PWD/algorithms/dr_grpo/configs"
recipe=qwen2.5-1.5b-dr-grpo
launcher="$RLINF_REPO/examples/reasoning/main_grpo.py"
```

## 下载模型和数据集

本地缺少资源时，下载以下固定版本。数据集命令会在指定目录写入 `AReaL-boba-106k.jsonl`。下载时，请将 `DR_GRPO_TRAIN_DATA` 的文件名设为 `AReaL-boba-106k.jsonl`；使用已有本地副本时，文件名可以自定。

```bash
hf download Qwen/Qwen2.5-Math-1.5B \
  --revision 4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2 --local-dir "$DR_GRPO_MODEL_PATH"
hf download --repo-type dataset inclusionAI/AReaL-boba-Data AReaL-boba-106k.jsonl \
  --revision 1799c00be3f1216ab55a5cae3562d654dbfd7d82 --local-dir "$(dirname "$DR_GRPO_TRAIN_DATA")"
```

## 运行训练

在 CPU 上查看[完整 Hydra 配置](configs/qwen2.5-1.5b-dr-grpo.yaml)。输出应包含 `adv_type: dr_grpo`、`loss_type: actor` 和 `loss_agg_func: dr_grpo_fixed_length`。

```bash
python "$launcher" --config-path "$config_dir" --config-name "$recipe" --cfg job --resolve
```

在一张 GPU 上完成采样和训练。每步从前 256 行数据中抽取 8 道题，每题生成 4 个回答。题干限长 512 个 token，回答统一补齐到 1,024 个 token。actor 和数据加载器的种子均为 `1234`，引擎种子由原生 SGLang worker 选择。

```bash
python "$launcher" --config-path "$config_dir" --config-name "$recipe"
```

训练成功时，日志中应出现 `Step limit given by max_steps=10 reached`。`save_interval: 5` 会在 `$DR_GRPO_OUTPUT_DIR/dr-grpo-qwen2.5-math-1.5b/checkpoints/` 下保存 `global_step_5/` 和 `global_step_10/`。另起进程加载第 10 步的 checkpoint，完成第 11 步更新。

```bash
python "$launcher" --config-path "$config_dir" --config-name "$recipe" runner.max_steps=11 \
  "runner.resume_dir=$DR_GRPO_OUTPUT_DIR/dr-grpo-qwen2.5-math-1.5b/checkpoints/global_step_10"
```

日志应显示 `Setting global step to 10` 和第 11 步完成信息。RLinf 也会在最后一步保存，因此恢复运行结束后应生成 `global_step_11/`。随后可用 CPU 检查两个分布式 checkpoint。

```bash
python algorithms/dr_grpo/tests/verify_checkpoints.py "$DR_GRPO_OUTPUT_DIR/dr-grpo-qwen2.5-math-1.5b" --steps 10 11
```

通过时会输出 `Steps 10 -> 11; dataloader and … Adam counters agree.`，以及模型中数值有限的张量个数和发生变化的张量个数。

## 与标准 GRPO 对比

基线使用相同的模型、数据集、批次大小和更新步数，采用 RLinf 的 GRPO 优势估计、优势归一化和按 token 取平均的损失。结果保存在独立目录 `$DR_GRPO_OUTPUT_DIR/grpo-baseline/`。

```bash
python "$launcher" --config-path "$config_dir" --config-name "$recipe" \
  algorithm.adv_type=grpo algorithm.normalize_advantages=true \
  algorithm.loss_agg_func=token-mean runner.experiment_name=grpo-baseline
```

预期输出为 `Step limit given by max_steps=10 reached`，并生成第 5 步和第 10 步的 checkpoint。在 CUDA GPU 上用相同的 32 道留出题评测初始模型和两个训练版本。所有 JSON 报告写入 `$DR_GRPO_OUTPUT_DIR/`。

```bash
python algorithms/dr_grpo/tests/evaluate_math.py --model "$DR_GRPO_MODEL_PATH" \
  --dataset "$DR_GRPO_TRAIN_DATA" --output "$DR_GRPO_OUTPUT_DIR/heldout-base.json"
for experiment in dr-grpo-qwen2.5-math-1.5b grpo-baseline; do
  for step in 5 10; do
    python algorithms/dr_grpo/tests/evaluate_math.py --model "$DR_GRPO_MODEL_PATH" \
      --dataset "$DR_GRPO_TRAIN_DATA" \
      --checkpoint "$DR_GRPO_OUTPUT_DIR/$experiment/checkpoints/global_step_$step" \
      --output "$DR_GRPO_OUTPUT_DIR/heldout-$experiment-step$step.json"
  done
done
```

从数据集第 5,001 行起，依次选取 32 道长度不超过 512 个 token 的题。统一题干中的空白字符后去重，并排除与训练所用前 256 行重复的题。每个模型对每题用贪心解码生成最多 1,024 个新 token，交由 RLinf 的数学验证器评分。完成后输出 `Scored 32 questions` 和答对题数。JSON 文件记录题目行号、题干哈希、回答及得分。

## 验证

完成终端环境配置后，在 Hub 根目录运行离线梯度和注册测试，再检查两个 Ray 进程中的扩展加载。环境中缺少 pytest 时先安装。

```bash
python -m pip install pytest
python -m pytest -q algorithms/dr_grpo/tests
python algorithms/dr_grpo/tests/ray_smoke.py
```

CPU 测试预期为 `22 passed, 1 skipped`，Ray 检查最后输出 `DR_GRPO_RAY_OK`。用以下命令在 CUDA 上检查目标函数和梯度。

```bash
DR_GRPO_GPU_SMOKE=1 python -m pytest -q algorithms/dr_grpo/tests -k gpu_objective
```

CUDA 测试预期为 `1 passed, 22 deselected`。

### 原生入口的 H100 实测

Hub 提交 `f68fabc` 在核心提交 `c554a1a` 上使用单张 H100（80 GB）完成 10 步训练。另起进程加载第 10 步的 checkpoint 后，训练推进至第 11 步。数据加载位置与全部 338 个 Adam 计数器均向前推进，339 个模型张量均为有限值且全部发生变化。运行环境为 Python 3.11.14、PyTorch `2.11.0+cu130`、SGLang `0.5.12.post1` 和 Transformers `5.6.1`，离线测试与可选 CUDA 梯度测试均已通过。

本次实测分阶段安装了依赖。上面的最终安装命令尚待在全新环境中从头验证。

| 模型状态 | Dr. GRPO | 标准 GRPO |
|---|---:|---:|
| 初始模型 | 6/32 | 6/32 |
| 第 5 步 | 6/32 | 8/32 |
| 第 10 步 | 10/32 | 10/32 |

各单元格均为同一批 32 道题按相同顺序评分后的答对数。两次训练的 actor 和数据加载器均使用种子 1234。原生 SGLang worker 分别选择了不同的引擎种子（Dr. GRPO 为 `724962895`，标准 GRPO 为 `1004744988`），因此这组小样本结果无法单独衡量算法的影响。 多卡训练和恢复后的逐 token 采样一致性仍待验证。

### 早期 H100 实验结果

早期实验使用 Hub 提交 `71284b2`、RLinf 提交 `c663d6f` 和 SGLang `0.5.4`。单张 H100（80 GB）完成 10 步训练，并从 checkpoint 恢复到第 11 步。338 个 Adam 计数器均向前推进，339 个模型张量数值均有限且发生变化。初始模型在留出题上答对 6/32 道。第 5 步两个模型均为 9/32，第 10 步 Dr. GRPO 为 10/32、标准 GRPO 为 4/32。这次单种子对照使用早期的采样和 actor 适配代码。当前配置使用核心提交 `c554a1a` 及原生 worker。
