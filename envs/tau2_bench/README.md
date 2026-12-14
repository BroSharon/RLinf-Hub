# τ²-bench Retail

[English](README.md) | [简体中文](README.zh-CN.md)

This package connects the [τ²-bench](https://github.com/sierra-research/tau2-bench)
Retail environment to RLinf as a White-Box Agent. It runs multi-turn rollout and
synchronous trajectory-level GRPO training, in English and Chinese.

It covers text Retail tasks only, with at most one tool call per assistant turn.
Voice mode and the other τ²-bench domains are out of scope.

Each episode gets its own copy of the Retail database and is scored by τ²-bench
when it ends. The tests target RLinf commit
`28dea4ba95a40111eb9e2c227d86fb63d329d083`.

## How it works

```mermaid
flowchart LR
    Loop["RetailAgentLoopWorker (prompt cache · user-turn trim)"]
    Parser["White-Box Parser (retail-json)"]
    Rollout["SGLangWorker (TP=1 / TP=2 · RadixCache)"]
    Tool["RetailToolWorker (per-session lock · isolated Retail DB)"]
    Eval["τ²-bench Evaluator (EN / ZH rewards)"]
    Actor["MAFSDPActor (trajectory GRPO · assistant-only mask)"]

    Loop -->|"prompt_ids"| Rollout
    Rollout -->|"output_ids"| Parser
    Parser -->|"ToolChannelRequest"| Tool
    Tool -->|"tool and customer messages"| Loop
    Tool -->|"final trajectory"| Eval
    Eval -->|"episode rewards"| Loop
    Loop -->|"DynamicRolloutResult"| Actor
    Actor -.->|"sync BF16 weights"| Rollout
```

The AgentLoop sends each assistant action to an isolated Retail session. Tool
results and customer messages come back as context for the next turn. Only the
tokens the assistant generates are used to train the actor.

## Installation

Start from the Hub root on a Linux NVIDIA host with Git and `uv`. The command clones RLinf beside the Hub checkout and installs the pinned agentic stack with the A800 SDPA setup. The contributor run used a pre-existing environment. A clean rerun with this command is pending.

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

Then return to the Hub root and install the pinned τ²-bench package.

```bash
export GIT_LFS_SKIP_SMUDGE=1
python -m pip install --src "$PWD/.retail-src" -r envs/tau2_bench/requirements.txt
export TAU2_DATA_DIR="$PWD/.retail-src/tau2/data"
export PYTHONPATH="$PWD/envs/tau2_bench${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=tau2_retail
export LITELLM_LOCAL_MODEL_COST_MAP=True
```

`tau2_retail.register()` adds `SupportedModel("llama")` and the `retail-json`
White-Box tool-call parser (`@register_toolcall_parser("retail-json")`). It runs
in every driver and Ray worker process.

`LITELLM_LOCAL_MODEL_COST_MAP=True` tells LiteLLM to use the pricing table
shipped with the package instead of fetching one at startup. Calls to the
customer and judge still need network access to the provider.

### 1. Get a checkpoint

Rollout and training both need a local checkpoint. Request access to
[`meta-llama/Llama-3.2-3B-Instruct`](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct/tree/0cb88a4f764b7a12671c53f0838cd831a0843b95)
on the model page, then log in with a Hugging Face token and download the pinned
3B BF16 weights:

```bash
export RETAIL_MODEL_PATH="$HOME/.cache/rlinf/retail/Llama-3.2-3B-Instruct"
hf auth login
hf download meta-llama/Llama-3.2-3B-Instruct \
  --revision 0cb88a4f764b7a12671c53f0838cd831a0843b95 \
  --local-dir "$RETAIL_MODEL_PATH"
```

Already have a compatible unquantized checkpoint? Point `RETAIL_MODEL_PATH` at
it and skip the download.

### 2. Set the API key

Live rollout and training call the simulated customer and judge through LiteLLM.
The example below uses OpenAI. For another provider, use its model identifier
and credentials.

```bash
export TAU2_USER_MODEL=openai/gpt-4o-mini
read -rsp 'OpenAI API key: ' OPENAI_API_KEY
printf '\n'
export OPENAI_API_KEY
```

The offline CPU tests need neither weights nor an API key.

## Usage

List the task IDs available in English or Chinese:

```bash
python -m tau2_retail --language en
python -m tau2_retail --language zh
```

`RetailToolWorker` is configured in
[`configs/retail_worker.yaml`](configs/retail_worker.yaml) and registered through
`tool_worker_info()` with `has_session=True`. Every request in one episode must
carry the same `session_id` and `tool_name="tau2_retail"`. The AgentLoop waits up to
`agentloop.tool_request_timeout_s` seconds for a tool request (300 by default);
session cleanup waits at most 30 seconds.

| Request | Arguments | Result |
|---|---|---|
| `session_start` | `language`, `task_id`, `seed` | Policy prompt, tool schemas, and initial customer messages |
| `execute` | `assistant`: a τ²-bench text assistant message, with optional `tool_calls` | New tool or customer messages, `done`, and the terminal `reward` when the episode ends |
| `session_end` | none | Close the episode and release simulator state |

## Rollout

[`tau2_retail.rlinf_rollout`](tau2_retail/rlinf_rollout.py) runs the AgentLoop
through SGLang with the settings in
[`configs/retail_rollout.yaml`](configs/retail_rollout.yaml).

Start with the default single-GPU `TP=1` configuration:

```bash
python -m tau2_retail.rlinf_rollout
```

Check that the output JSON contains `rewards` and `termination_reason`. Override
`task.language` or `task.task_id` on the command line (for example
`task.task_id=34`). For `TP=2`, make two GPUs visible on the same node and run:

```bash
python -m tau2_retail.rlinf_rollout   rollout.tensor_parallel_size=2 rollout.enforce_eager=false
```

## Training

You need an unquantized local Llama 3.2 Instruct checkpoint in
`RETAIL_MODEL_PATH`. Training runs a synchronous FSDP actor with SGLang rollout
and trajectory-level GRPO. The recipe is in
[`configs/retail_train.yaml`](configs/retail_train.yaml), with
`tools.retail.max_inflight=8`. The base `retail_worker.yaml` defaults to `4`.

The default placement puts the actor and rollout on the first visible GPU:

```bash
python -m tau2_retail.train
```

On a node with two visible GPUs, this puts them on devices `0-1`. If you use
`CUDA_VISIBLE_DEVICES` to limit visibility, that list has to contain two GPUs.

```bash
python -m tau2_retail.train 'cluster.component_placement={actor\,rollout\,reward:"0-1"}'
```

The default config runs at most two training steps and writes TensorBoard logs.
Only assistant response tokens carry `response_mask=True`; customer and tool
messages stay in the context and are not trained on.

## Verification and results

Run the offline CPU suite from the Hub root. It needs no model weights or provider credentials.

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest -q envs/tau2_bench/tests
```

For the single-GPU acceptance test, set `TAU2_DATA_DIR` and `RETAIL_MODEL_PATH` as above. Use a compatible unquantized Llama 3.2 3B Instruct checkpoint and one GPU. The reported run used one A800 with 80 GB of GPU memory. The minimum VRAM has yet to be measured.

Before the acceptance test, make sure `import megatron.core` succeeds. RLinf imports it in FSDP mode. Use PyTorch SDPA or an Ampere-compatible FlashAttention build on A800. An environment with only FlashAttention 4 can select a CuTe kernel that fails during actor forward. SGLang uses its Triton backend in this recipe.

Check the imports first. The A800 SDPA setup should print `sdpa`.

```bash
python -c "import megatron.core; from rlinf.utils.attention import resolve_attn_implementation; print(resolve_attn_implementation())"
```

Run the acceptance test from the Hub root.

```bash
out="$(mktemp -d)"
CUDA_VISIBLE_DEVICES=0 bash envs/tau2_bench/reproduce/run_acceptance.sh "$out"
cat "$out/acceptance.json"
```

The acceptance test uses scripted assistant actions and fixed customer replies, with the original Retail evaluator. It needs no API key. The script runs the CPU suite and two training steps on `en/34`. On success, it prints `PASS` and writes `acceptance.json`, `cpu.log`, and `gpu.log` to the output directory.

On Hub commit `8638654`, the repository checks reported no findings and the CPU suite passed 46 tests. The single-GPU run used a local dequantized BF16 export. The original checkpoint in the installation example is a separate download option.

| Check | Result |
|---|---|
| Trajectory reward groups | `[[1.0, 0.0], [1.0, 0.0]]` |
| Actor updates | Both steps produced nonzero gradients and changed BF16 values in the sampled `q_proj` weights. |
| SGLang weight readback | `exact_bf16_match: true` for the sampled `[16, 3072]` tensor after step 1. |

### Live Qwen 14B GRPO and TP=2 readback

This two-step run used Qwen2.5-14B-Instruct both to generate assistant actions and as the trainable BF16 actor. FSDP2 and SGLang TP=2 shared two A800 80 GB GPUs; a separate frozen Qwen2.5-14B-Instruct instance on a third A800 simulated the customer. Using the original Retail evaluator, it sampled four trajectories per task per step on `en/50` (transfer to a human agent) and `en/73` (return an order). The run used seed `42`, up to 18 simulator steps, 192 new tokens per action, sampling temperature `0.95`, and an SGLang rollout memory fraction of `0.43`.

The run completed two training steps with exit code 0. Sixteen trajectories made 43 Retail tool calls; 33 returned without a tool error. The two trajectory batches and training measurements were:

| Step | `en/50` rewards | `en/73` rewards | Actor gradient norm | Changed BF16 values in sampled `q_proj` slice (rank 0 / rank 1) |
|---|---|---|---:|---:|
| 1 | `[0, 1, 1, 1]` | `[1, 0, 1, 0]` | 2.7492 | 1,933 / 2,764 |
| 2 | `[1, 1, 1, 1]` | `[0, 0, 0, 1]` | 0 | 962 / 1,483 |

For the step-1 sync, a read-only check captured the initial and updated Q projection from SGLang's fused `qkv_proj` on both TP ranks. After actor step 1 and before rollout step 2, each SGLang BF16 slice exactly matched the updated actor slice: `[16, 5120]` per rank, 163,840 values total. The pre-update baseline matched as well. Relative to that baseline, 1,933 values changed on rank 0 and 2,764 on rank 1. This check covers only sampled Q-projection slices from the first layer, not the full model.

This run verifies model-generated Retail tool calls, task rewards, a nonzero actor gradient on step 1, and the matching sampled Qwen weights on both rollout TP ranks. Step 2 logged a zero gradient norm despite changes in the sampled BF16 parameter values; it should not be cited as evidence of a nonzero step-2 gradient. The readback establishes parameter parity, not policy quality or training improvement.

To fit the model, the run offloaded AdamW states to CPU during backward, computed the FP32 gradient norm one tensor at a time, and disabled AdamW `foreach`. Earlier attempts without these settings ran out of GPU memory during backward or gradient clipping. This memory tuning is environment-specific; the checked-in single-GPU acceptance remains the portable functional test.
