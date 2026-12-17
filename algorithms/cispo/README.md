# CISPO for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

[Clipped IS-weight Policy Optimization (CISPO)](https://arxiv.org/html/2506.13585v1#S3.S1) adds a token-level policy loss to the math reasoning trainer in [RLinf ee2cab65](https://github.com/RLinf/RLinf/tree/ee2cab65adfc836305b258da44fab2679179e1ae). The [eight-batch smoke test](configs/cispo-math-fsdp.yaml) checks training and parameter updates on one BF16-capable NVIDIA GPU with an FSDP actor and vLLM rollout. Comparing reasoning accuracy against GRPO or PPO requires a separate evaluation.

The example uses RLinf’s math reward, `adv_type=grpo` and `loss_type=cispo`. CISPO weights each generated token by the ratio of its current to its previous probability. Optional `clip_log_ratio_min` and `clip_log_ratio_max` bounds apply before exponentiation.

The settings `clip_ratio_low=1.0` and `clip_ratio_high=0.2` clip the resulting weight to [0, 1.2]. CISPO holds that weight fixed during backpropagation and averages the loss over generated tokens. A clipped token with a nonzero weight and advantage still contributes a gradient.

## Install

From the RLinf-Hub root, set the project and framework paths. If you already have the tested revision and its training environment, set `RLINF_PATH` to that checkout's absolute path and skip the clone and install block.

```bash
export CISPO_DIR="$PWD/algorithms/cispo"
export RLINF_PATH="$(dirname "$PWD")/RLinf"
```

For a fresh installation, clone RLinf at the tested revision and install its CUDA 12.4 training environment with vLLM 0.8.5, PyTorch 2.6.0 and Transformers 4.51.1.

```bash
git clone https://github.com/RLinf/RLinf.git "$RLINF_PATH" &&
git -C "$RLINF_PATH" checkout ee2cab65adfc836305b258da44fab2679179e1ae &&
(cd "$RLINF_PATH" && UV_TORCH_BACKEND=cu124 bash requirements/install.sh agentic \
  --engine vllm --vllm 0.8.5 --python 3.11.9 --no-apex)
```

Activate the agentic environment and export the extension before starting Ray. CISPO uses RLinf's existing dependencies. Install pytest for the offline checks.

```bash
source "$RLINF_PATH/.venv/bin/activate"
uv pip install -r "$CISPO_DIR/requirements.txt" pytest
export PYTHONPATH="$CISPO_DIR:$RLINF_PATH${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=cispo
```

## Verification

Run the offline CPU tests in the activated environment. They check RLinf’s loss dispatch, log-ratio bounds, weight clipping, gradients, response masks, a GRPO-based optimizer step and Hydra configuration.

```bash
python -m pytest -q "$CISPO_DIR/tests"
```

In a separate CPU-only environment with PyTorch 2.8.0, all 11 tests passed on both the pinned revision and [RLinf 28dea4ba](https://github.com/RLinf/RLinf/tree/28dea4ba95a40111eb9e2c227d86fb63d329d083).

The author also ran a separate local Ray check. An RLinf worker loaded CISPO and updated a two-output linear policy. The weight gradient had L2 norm 0.50 and the SGD step changed the weights by 0.05 in L2 norm.

## Run math training

Download the pinned checkpoint and JSONL file into a fresh run directory. The recipe uses the first 128 examples before filtering by prompt length. [DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) · [AReaL-boba](https://huggingface.co/datasets/inclusionAI/AReaL-boba-Data)

```bash
CISPO_RUN_DIR=$(mktemp -d "$PWD/../cispo-run.XXXXXX") &&
export CISPO_RUN_DIR &&
hf download deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
  --revision ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562 --local-dir "$CISPO_RUN_DIR/model" &&
hf download --repo-type dataset inclusionAI/AReaL-boba-Data AReaL-boba-106k.jsonl \
  --revision 1799c00be3f1216ab55a5cae3562d654dbfd7d82 --local-dir "$CISPO_RUN_DIR/data" &&
head -n 128 "$CISPO_RUN_DIR/data/AReaL-boba-106k.jsonl" > "$CISPO_RUN_DIR/data/boba-first128.jsonl"
```

The batch sizes require one GPU, even on a dedicated multi-GPU host. Before starting Ray, select the first GPU in the scheduler's list. The command uses GPU 0 if `CUDA_VISIBLE_DEVICES` is unset. If your scheduler supplies UUIDs, first set `CUDA_VISIBLE_DEVICES` to the numeric index of one allocated GPU.

```bash
gpu_ids="${CUDA_VISIBLE_DEVICES-0}"
export CUDA_VISIBLE_DEVICES="${gpu_ids%%,*}"
```

Launch training in the same shell. The placement override assigns the actor, rollout and reward workers to that GPU. Each batch contains two prompts of up to 512 tokens and four replies of up to 3,584 tokens per prompt. The actor takes four optimizer steps per batch, averaging over the generated tokens in two replies per step.

```bash
python "$RLINF_PATH/examples/reasoning/main_grpo.py" \
  --config-path "$CISPO_DIR/configs" --config-name cispo-math-fsdp \
  "cluster.component_placement={actor\,rollout\,reward:${CUDA_VISIBLE_DEVICES}}" \
  "actor.model.model_path='$CISPO_RUN_DIR/model'" \
  "data.train_data_paths=['$CISPO_RUN_DIR/data/boba-first128.jsonl']" \
  "runner.output_dir='$CISPO_RUN_DIR/results'"
```

RLinf writes the driver log to `$CISPO_RUN_DIR/results/cispo-math/log/main.log`. Check for the checkpoint at `checkpoints/global_step_8/actor` under the same experiment directory. In TensorBoard, check that `actor/training/actor/policy_loss` is finite. A positive, finite `actor/training/actor/grad_norm` indicates a learning signal. Groups with identical rewards have zero GRPO advantages.

On one 48 GB NVIDIA A40, the original run completed eight rollout batches in 10 minutes 31 seconds. The step-8 checkpoint recorded 32 Adam updates. Compared with the initial checkpoint, the first attention layer’s query projection changed by 0.01803 in L2 norm, and its largest Adam second moment was 2.58 × 10⁻⁸.

The final batch was saved in the checkpoint but omitted from TensorBoard. Of the 28 minibatches logged, four had positive gradient norms, with a maximum of 1.5308. All logged policy losses were finite.
