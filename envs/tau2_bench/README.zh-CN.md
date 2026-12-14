# τ²-bench Retail

[English](README.md) | [简体中文](README.zh-CN.md)

本目录将 [τ²-bench](https://github.com/sierra-research/tau2-bench) 的 Retail 环境以 White-Box Agent 方式接入 RLinf，支持中英文多轮 rollout 与同步轨迹级 GRPO 训练。

仅支持 Retail 文字任务，每轮客服回复最多包含一次工具调用。语音模式与 τ²-bench 其他领域不在支持范围内。

每个会话使用独立的订单数据库副本，会话结束后由 τ²-bench 打分。测试基于 RLinf 提交 `28dea4ba95a40111eb9e2c227d86fb63d329d083`。

## 工作原理

```mermaid
flowchart LR
    Loop["RetailAgentLoopWorker（前缀缓存 · 按用户轮次裁剪）"]
    Parser["白盒解析器（retail-json）"]
    Rollout["SGLangWorker（TP=1 / TP=2 · RadixCache）"]
    Tool["RetailToolWorker（单会话锁 · 独立订单库）"]
    Eval["τ²-bench 评分器（中英文任务打分）"]
    Actor["MAFSDPActor（轨迹级 GRPO · 仅客服 token 掩码）"]

    Loop -->|"prompt_ids"| Rollout
    Rollout -->|"output_ids"| Parser
    Parser -->|"ToolChannelRequest"| Tool
    Tool -->|"工具与顾客消息"| Loop
    Tool -->|"终局轨迹"| Eval
    Eval -->|"轨迹奖励"| Loop
    Loop -->|"DynamicRolloutResult"| Actor
    Actor -.->|"同步 BF16 权重"| Rollout
```

AgentLoop 将每一步客服动作发往独立的 Retail 会话，工具结果与顾客回复作为下一轮上下文返回。只有客服自己生成的 token 参与 Actor 训练。

## 安装

在 Linux NVIDIA 环境中准备 Git 和 `uv`，从 Hub 仓库根目录开始。命令会把 RLinf 克隆到 Hub 的同级目录，并按 A800 的 SDPA 配置安装固定版本的 agentic 环境。本次验收使用已有环境，下面的安装命令仍需从干净环境复跑。

```bash
export HUB_ROOT="$PWD"
export RLINF_SRC="$(dirname -- "$HUB_ROOT")/RLinf"
git clone https://github.com/RLinf/RLinf.git "$RLINF_SRC"
git -C "$RLINF_SRC" checkout --detach 28dea4ba95a40111eb9e2c227d86fb63d329d083
cd "$RLINF_SRC"
bash requirements/install.sh agentic --engine sglang --sglang 0.5.12.post1 --python 3.12.3 --no-flash-attn
source .venv/bin/activate
uv pip install pip 'pytest==9.2.0' huggingface_hub
cd "$HUB_ROOT"
```

回到 Hub 仓库根目录，安装固定版本的 τ²-bench。

```bash
export GIT_LFS_SKIP_SMUDGE=1
python -m pip install --src "$PWD/.retail-src" -r envs/tau2_bench/requirements.txt
export TAU2_DATA_DIR="$PWD/.retail-src/tau2/data"
export PYTHONPATH="$PWD/envs/tau2_bench${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=tau2_retail
export LITELLM_LOCAL_MODEL_COST_MAP=True
```

`tau2_retail.register()` 会注册 `SupportedModel("llama")` 和 `retail-json` 工具调用解析器（`@register_toolcall_parser("retail-json")`），在主进程和每个 Ray worker 中自动执行。

`LITELLM_LOCAL_MODEL_COST_MAP=True` 让 LiteLLM 使用包内自带的价格表，避免启动时联网拉取。实际调用模拟顾客和评分器仍需访问对应模型服务的网络权限。

### 1. 准备模型

rollout 和训练都需要本地权重。先在 [`meta-llama/Llama-3.2-3B-Instruct`](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct/tree/0cb88a4f764b7a12671c53f0838cd831a0843b95) 页面申请权限，登录后下载固定版本的 3B BF16 权重：

```bash
export RETAIL_MODEL_PATH="$HOME/.cache/rlinf/retail/Llama-3.2-3B-Instruct"
hf auth login
hf download meta-llama/Llama-3.2-3B-Instruct \
  --revision 0cb88a4f764b7a12671c53f0838cd831a0843b95 \
  --local-dir "$RETAIL_MODEL_PATH"
```

如果本地已有兼容的非量化权重，直接把 `RETAIL_MODEL_PATH` 指向该目录即可，无需重复下载。

### 2. 设置 API 密钥

实时 rollout 和训练通过 LiteLLM 调用模拟顾客与评分器。下面以 OpenAI 为例，换用其他服务时替换为对应的模型标识与凭据：

```bash
export TAU2_USER_MODEL=openai/gpt-4o-mini
read -rsp 'OpenAI API key: ' OPENAI_API_KEY
printf '\n'
export OPENAI_API_KEY
```

离线 CPU 测试不需要模型权重和 API 密钥。

## 使用

按语言列出可用的任务 ID：

```bash
python -m tau2_retail --language en
python -m tau2_retail --language zh
```

`RetailToolWorker` 的配置位于 [`configs/retail_worker.yaml`](configs/retail_worker.yaml)，通过 `tool_worker_info()` 注册且 `has_session=True`。同一会话内的请求需携带相同的 `session_id`，且 `tool_name` 为 `tau2_retail`。AgentLoop 等待工具请求的上限由 `agentloop.tool_request_timeout_s` 控制，默认 300 秒；关闭会话最多等待 30 秒。

| 请求 | 参数 | 返回 |
|---|---|---|
| `session_start` | `language`、`task_id`、`seed` | 客服规则、工具定义和首条顾客消息 |
| `execute` | `assistant`：一条 τ²-bench 文本客服消息，可带 `tool_calls` | 工具或顾客的新消息、`done`，会话结束时返回 `reward` |
| `session_end` | 无 | 关闭会话并释放模拟器状态 |

## Rollout

[`tau2_retail.rlinf_rollout`](tau2_retail/rlinf_rollout.py) 默认使用 SGLang 运行 AgentLoop，配置位于 [`configs/retail_rollout.yaml`](configs/retail_rollout.yaml)。

先运行默认的单卡 `TP=1` 配置：

```bash
python -m tau2_retail.rlinf_rollout
```

确认输出的 JSON 包含 `rewards` 和 `termination_reason`。可在命令行覆盖 `task.language` 或 `task.task_id`（例如 `task.task_id=34`）。运行 `TP=2` 时在同一节点上暴露两张 GPU 并执行：

```bash
python -m tau2_retail.rlinf_rollout   rollout.tensor_parallel_size=2 rollout.enforce_eager=false
```

## 训练

训练需要 `RETAIL_MODEL_PATH` 指向非量化的本地 Llama 3.2 Instruct 权重，采用同步 FSDP Actor、SGLang 采样和轨迹级 GRPO。配置位于 [`configs/retail_train.yaml`](configs/retail_train.yaml)，其中 `tools.retail.max_inflight` 为 8；基础配置 `retail_worker.yaml` 的默认值为 4。

默认将 Actor 和 rollout 放在第一张可见 GPU 上：

```bash
python -m tau2_retail.train
```

在有两张可见 GPU 的节点上，以下命令将它们分配到 `0-1`。如果用 `CUDA_VISIBLE_DEVICES` 限制可见设备，列表中需包含两张 GPU：

```bash
python -m tau2_retail.train 'cluster.component_placement={actor\,rollout\,reward:"0-1"}'
```

默认配置最多执行两个训练步，日志写入 TensorBoard。只有客服自己生成的 token 会标为 `response_mask=True`，顾客消息和工具结果仅作上下文，不参与训练。

## 验证与结果

从 Hub 仓库根目录运行离线 CPU 测试。测试无需模型权重和服务密钥。

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest -q envs/tau2_bench/tests
```

运行单卡验收测试前，按前文设置 `TAU2_DATA_DIR` 和 `RETAIL_MODEL_PATH`，使用兼容的非量化 Llama 3.2 3B Instruct 权重和一张 GPU。这次验收使用 1 张 80 GB 的 A800。最低显存需求尚未测定。

运行验收测试前，请先确认 `import megatron.core` 可以执行。RLinf 在 FSDP 模式也会导入它。A800 可用 PyTorch SDPA 或兼容 Ampere 的 FlashAttention 版本。仅安装 FlashAttention 4 时，actor 前向可能选到不兼容的 CuTe 内核。这套配置仍使用 SGLang 的 Triton 后端。

先做导入检查。A800 的 SDPA 环境应输出 `sdpa`。

```bash
python -c "import megatron.core; from rlinf.utils.attention import resolve_attn_implementation; print(resolve_attn_implementation())"
```

再在 Hub 仓库根目录运行验收脚本。

```bash
out="$(mktemp -d)"
CUDA_VISIBLE_DEVICES=0 bash envs/tau2_bench/reproduce/run_acceptance.sh "$out"
cat "$out/acceptance.json"
```

验收脚本使用预设的客服动作、固定顾客回复和 Retail 原有评分器。运行无需 API 密钥。脚本先跑 CPU 测试，再在 `en/34` 上执行两步训练。通过时打印 `PASS`，输出目录包含 `acceptance.json`、`cpu.log` 和 `gpu.log`。

Hub 提交 `8638654` 的仓库检查未发现问题，46 项 CPU 测试全通过。单卡验收使用机器上的反量化 BF16 导出权重。安装章节给出了下载官方权重的命令。

| 检查项 | 结果 |
|---|---|
| 轨迹奖励分组 | `[[1.0, 0.0], [1.0, 0.0]]` |
| Actor 参数更新 | 两步均有非零梯度，抽查的 `q_proj` 权重均有 BF16 值变化。 |
| SGLang 权重读回 | 第一步后抽查的 `[16, 3072]` 张量逐值一致，`exact_bf16_match: true`。 |

### Qwen 14B GRPO 与 TP=2 权重读回

这轮两步训练使用 Qwen2.5-14B-Instruct 生成客服动作，也将其作为 BF16 actor。FSDP2 和 SGLang TP=2 共用两张 80 GB 的 A800；第三张同规格 GPU 上的独立冻结 Qwen2.5-14B-Instruct 实例模拟顾客。使用 Retail 原有评分器，在 `en/50`（转人工）和 `en/73`（退货）上每步各采样 4 条轨迹。运行参数为 seed `42`、每条模拟最多 18 步、每次生成最多 192 个 token、采样温度 `0.95`，SGLang rollout 显存比例为 `0.43`。

训练完成两步，退出码为 0。16 条轨迹共发出 43 次 Retail 工具调用，其中 33 次没有工具报错。两批轨迹及训练记录如下：

| 步骤 | `en/50` 奖励 | `en/73` 奖励 | Actor 梯度范数 | 抽查的 `q_proj` BF16 数值变化数量（rank 0 / rank 1） |
|---|---|---|---:|---:|
| 1 | `[0, 1, 1, 1]` | `[1, 0, 1, 0]` | 2.7492 | 1,933 / 2,764 |
| 2 | `[1, 1, 1, 1]` | `[0, 0, 0, 1]` | 0 | 962 / 1,483 |

在第一步权重同步时，用只读检查从 SGLang 每个 TP rank 的融合 `qkv_proj` 中读取初始和更新后的 Q 投影。Actor 第一步更新后、第二轮 rollout 开始前，两边的 BF16 切片逐值一致：每个 rank 为 `[16, 5120]`，共比对 163,840 个值。更新前的基线也逐值一致。与该基线相比，rank 0 有 1,933 个值变化，rank 1 有 2,764 个值变化。检查范围仅覆盖第一层抽样的 Q 投影切片，不代表全模型逐值一致。

这轮实跑验证了模型生成 Retail 工具调用、任务评分、第一步产生非零 actor 梯度，以及两个 rollout TP rank 读到的 Qwen 权重切片与 actor 一致。第二步记录的梯度范数为 0，虽然抽查参数值发生了变化，但不能据此声称第二步产生了非零梯度。权重读回只能证明抽样参数一致，不能证明策略质量或训练效果提升。

为降低显存占用，反向传播期间把 AdamW 状态卸载到 CPU，逐张量计算 FP32 梯度范数，并关闭 AdamW `foreach`。不采用这些设置的早期尝试在反向传播或梯度裁剪时显存不足。这些调优依赖运行环境；仓库内的单卡验收脚本仍是通用功能测试。
