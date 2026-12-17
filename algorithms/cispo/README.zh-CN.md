# 在 RLinf 中使用 CISPO

[English](README.md) | [简体中文](README.zh-CN.md)

[Clipped IS-weight Policy Optimization（CISPO）](https://arxiv.org/html/2506.13585v1#S3.S1)为 [RLinf ee2cab65](https://github.com/RLinf/RLinf/tree/ee2cab65adfc836305b258da44fab2679179e1ae) 的数学推理训练提供 token 级策略损失。[单卡短测](configs/cispo-math-fsdp.yaml)使用 FSDP actor 和 vLLM rollout，在支持 BF16 的 NVIDIA GPU 上跑 8 个批次，验证训练流程和参数更新。要比较 CISPO 与 GRPO 或 PPO 的推理准确率，需另做评测。

本示例使用 RLinf 的数学奖励函数，设置 `adv_type=grpo` 和 `loss_type=cispo`。每个生成 token 的权重取当前策略与旧策略的概率比。若设置了 `clip_log_ratio_min` 或 `clip_log_ratio_max`，CISPO 会先限制对数概率比的范围，再取指数。

`clip_ratio_low=1.0` 和 `clip_ratio_high=0.2` 将权重限制在 0 到 1.2 之间。损失按生成 token 取平均，反向传播时权重不参与求导。只要裁剪后的权重和优势均非零，该 token 就能贡献梯度。

## 安装

在 RLinf-Hub 根目录设置项目和框架路径。如果已有指定版本的 RLinf 和对应的训练环境，将 `RLINF_PATH` 设为该版本的绝对路径，跳过下一步的克隆和安装命令。

```bash
export CISPO_DIR="$PWD/algorithms/cispo"
export RLINF_PATH="$(dirname "$PWD")/RLinf"
```

首次安装时，下载指定版本的 RLinf 并安装 CUDA 12.4 训练环境。训练环境使用 vLLM 0.8.5、PyTorch 2.6.0 和 Transformers 4.51.1。

```bash
git clone https://github.com/RLinf/RLinf.git "$RLINF_PATH" &&
git -C "$RLINF_PATH" checkout ee2cab65adfc836305b258da44fab2679179e1ae &&
(cd "$RLINF_PATH" && UV_TORCH_BACKEND=cu124 bash requirements/install.sh agentic \
  --engine vllm --vllm 0.8.5 --python 3.11.9 --no-apex)
```

激活训练环境，在启动 Ray 之前设置环境变量，让每个 worker 都能导入扩展。RLinf 已包含 CISPO 的运行依赖，离线测试还需要安装 pytest。

```bash
source "$RLINF_PATH/.venv/bin/activate"
uv pip install -r "$CISPO_DIR/requirements.txt" pytest
export PYTHONPATH="$CISPO_DIR:$RLINF_PATH${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=cispo
```

## 验证

在已激活的环境中运行离线 CPU 测试。测试覆盖 RLinf 的损失函数分派、对数概率比上下限、权重裁剪、梯度、response mask、基于 GRPO 优势的单步参数更新和 Hydra 配置。

```bash
python -m pytest -q "$CISPO_DIR/tests"
```

在独立的 PyTorch 2.8.0 纯 CPU 环境下，上述固定版本和 [RLinf 28dea4ba](https://github.com/RLinf/RLinf/tree/28dea4ba95a40111eb9e2c227d86fb63d329d083) 均通过了全部 11 项测试。

作者另行在本地用 Ray 验证了扩展加载和参数更新。RLinf worker 加载 CISPO 后更新了双输出线性策略。权重梯度的 L2 范数为 0.50，SGD 更新前后权重差的 L2 范数为 0.05。

## 运行数学推理训练

新建运行目录，下载固定版本的模型和 JSONL 数据。本示例读取前 128 条样本，再按提示长度筛选。[DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) · [AReaL-boba](https://huggingface.co/datasets/inclusionAI/AReaL-boba-Data)

```bash
CISPO_RUN_DIR=$(mktemp -d "$PWD/../cispo-run.XXXXXX") &&
export CISPO_RUN_DIR &&
hf download deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
  --revision ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562 --local-dir "$CISPO_RUN_DIR/model" &&
hf download --repo-type dataset inclusionAI/AReaL-boba-Data AReaL-boba-106k.jsonl \
  --revision 1799c00be3f1216ab55a5cae3562d654dbfd7d82 --local-dir "$CISPO_RUN_DIR/data" &&
head -n 128 "$CISPO_RUN_DIR/data/AReaL-boba-106k.jsonl" > "$CISPO_RUN_DIR/data/boba-first128.jsonl"
```

本示例的批次大小只适用于单卡，即使独占多卡节点也要指定一张 GPU。启动 Ray 前，用下方命令选取调度器分配的第一张卡。若未设置 `CUDA_VISIBLE_DEVICES`，则使用 0 号卡。如果调度器提供的是 UUID，请先将 `CUDA_VISIBLE_DEVICES` 设为分配给你的其中一张卡的数字编号。

```bash
gpu_ids="${CUDA_VISIBLE_DEVICES-0}"
export CUDA_VISIBLE_DEVICES="${gpu_ids%%,*}"
```

在同一终端启动训练。下方命令将 actor、rollout 和 reward 都分配到选定的 GPU。每个 rollout 批次抽取两道题，每道题的提示最多 512 个 token。每题生成四个回答，每个回答最多生成 3584 个 token。每批做四次参数更新，每次在两个回答的有效 token 上计算平均损失。

```bash
python "$RLINF_PATH/examples/reasoning/main_grpo.py" \
  --config-path "$CISPO_DIR/configs" --config-name cispo-math-fsdp \
  "cluster.component_placement={actor\,rollout\,reward:${CUDA_VISIBLE_DEVICES}}" \
  "actor.model.model_path='$CISPO_RUN_DIR/model'" \
  "data.train_data_paths=['$CISPO_RUN_DIR/data/boba-first128.jsonl']" \
  "runner.output_dir='$CISPO_RUN_DIR/results'"
```

主进程日志保存在 `$CISPO_RUN_DIR/results/cispo-math/log/main.log`。确认同一实验目录下生成了 `checkpoints/global_step_8/actor`。在 TensorBoard 中检查 `actor/training/actor/policy_loss` 是否为有限值。若 `actor/training/actor/grad_norm` 为有限正数，说明该次更新收到了梯度信号。同一道题的回答若得分相同，组内 GRPO 优势均为零。

在一张 48 GB 的 NVIDIA A40 上，此前的短测用时 10 分 31 秒，完成了八个 rollout 批次。第 8 批的 checkpoint 记录了 32 次 Adam 更新。与初始权重相比，第一层注意力的查询投影权重变化量的 L2 范数为 0.01803，该参数的 Adam 二阶矩最大值为 2.58 × 10⁻⁸。

最后一批的更新已保存到 checkpoint，未写入 TensorBoard。已记录的 28 个 minibatch 中，4 个的梯度范数大于零，最大值为 1.5308。所有已记录的策略损失均为有限值。
