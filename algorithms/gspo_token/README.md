# GSPO-token for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

[GSPO-token](https://arxiv.org/html/2507.18071v2#S4.SS3) clips a shared sequence ratio while letting each token carry its own advantage. Set `loss_type: gspo_token` under `algorithm` to use the registered policy loss. The included recipe trains a single-turn math model with FSDP and SGLang. We tested it on [RLinf `b5527871`](https://github.com/RLinf/RLinf/tree/b5527871e8c46c2e1b8331d6aa2a7563f3bffe91).

## What the loss does

Each response shares one ratio, the exponential of the mean log probability change over valid tokens. The stop-gradient term in §4.3 preserves that value and routes each token's gradient through its own log probability. For example, at ratio 1, a single response with advantages `[1, -1]` has zero loss and log probability gradients `[-0.5, 0.5]`.

The [math config](configs/gspo-token-math-fsdp.yaml) uses RLinf's `adv_type: grpo` and `reward_type: math`. GRPO assigns the same advantage to every valid token in a response. With matching masks, clipping and response weights, this gives the same loss and gradient as base GSPO. To train with different token advantages, supply them through the upstream estimator.

| Setting   | Contract                                                                                                                                            |
| --------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| Inputs    | FP32 `logprobs`, `old_logprobs` and `advantages` with matching `[batch, tokens]` shapes. An optional `loss_mask` selects valid positions. |
| Reduction | `loss_agg_func: seq-mean-token-mean` weights nonempty responses equally. A fully masked batch yields a differentiable zero.                       |
| Clipping  | `clip_ratio_low: 0.0003`, `clip_ratio_high: 0.0004`. Keep `clip_ratio_c: null` and `importance_sampling_fix: false`.                        |
| Batching  | Use fixed microbatches with `enable_dynamic_batch_size: false` and `use_valid_token_scale: false`.                                              |

## Install

Use Bash from the RLinf-Hub root on Linux x86-64 with Git, uv, a C++ toolchain and a CUDA toolkit matching PyTorch. The A800 runs used Python 3.10.12, PyTorch 2.8.0 with CUDA 12.8, FlashAttention 2.8.3, SGLang 0.5.5, Transformers 4.57.1 and Ray 2.60.1.

Install RLinf's `agentic` extra in a fresh sibling checkout. The [RLinf installer](https://github.com/RLinf/RLinf/blob/b5527871e8c46c2e1b8331d6aa2a7563f3bffe91/requirements/install.sh) has no preset for SGLang 0.5.5, so the commands pin the FSDP runtime directly.

```bash
export RLINF_PATH="$(dirname "$PWD")/RLinf-b5527871"
git clone https://github.com/RLinf/RLinf.git "$RLINF_PATH"
git -C "$RLINF_PATH" checkout --detach b5527871e8c46c2e1b8331d6aa2a7563f3bffe91
uv venv --seed --python 3.10 "$RLINF_PATH/.venv"
source "$RLINF_PATH/.venv/bin/activate"
uv --no-config pip install -e "${RLINF_PATH}[agentic]" sglang==0.5.5 transformers==4.57.1 \
  torchvision==0.23.0 compressed-tensors==0.11.0 'cuda-python>=12.8,<13' \
  'setuptools<81' apache-tvm-ffi==0.1.9 packaging wheel
MAX_JOBS=2 uv --no-config pip install --no-build-isolation flash-attn==2.8.3
python -m pip install -r algorithms/gspo_token/requirements.txt
```

## Register and check on CPU

In each shell, run this block from the Hub root. The driver and Ray workers must see the same paths. The registration check should exit silently.

```bash
export RLINF_PATH="$(dirname "$PWD")/RLinf-b5527871"
source "$RLINF_PATH/.venv/bin/activate"
export GSPO_DIR="$PWD/algorithms/gspo_token"
export PYTHONPATH="$GSPO_DIR:$RLINF_PATH${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=gspo_token
export GSPO_WORK="$(dirname "$PWD")/gspo-token-runs"
mkdir -p "$GSPO_WORK/data"
python -c 'import gspo_token; gspo_token.register(); gspo_token.register()'
```

Run the offline tests without downloading a model.

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest -q -p no:cacheprovider algorithms/gspo_token/tests
```

We observed **106 passed, 6 skipped**. Set `GSPO_MODEL_PATH` and enable CUDA to run the six GPU tests.

## Download the model and data once

Download [DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) and [AReaL-boba](https://huggingface.co/datasets/inclusionAI/AReaL-boba-Data). Boba already includes the prompt markers, so keep `apply_chat_template: false`.

```bash
hf download deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
  --revision ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562 --local-dir "$GSPO_WORK/DeepSeek-R1-Distill-Qwen-1.5B"
hf download inclusionAI/AReaL-boba-Data AReaL-boba-106k.jsonl --repo-type dataset \
  --revision 1799c00be3f1216ab55a5cae3562d654dbfd7d82 --local-dir "$GSPO_WORK/data"
```

## GPU and training paths

In each new shell, [register the extension](#register-and-check-on-cpu) and set these paths. GPU tests only need the model. The [training config](configs/gspo-token-math-fsdp.yaml) reads both `GSPO_MODEL_PATH` and `GSPO_TRAIN_JSONL` for the model and filtered training split.

```bash
export GSPO_MODEL_PATH="$GSPO_WORK/DeepSeek-R1-Distill-Qwen-1.5B"
export GSPO_TRAIN_JSONL="$GSPO_WORK/data/train.jsonl"
```

## GPU and distributed checks

With the model path set, run the suite on a dedicated node with eight GPUs. Ray starts one process per GPU for each worker count. The FSDP script uses a small categorical policy and RLinf's training step.

```bash
(
  set -eu
  test -s "${GSPO_MODEL_PATH:?}/config.json" || { echo "Check GSPO_MODEL_PATH" >&2; exit 1; }
  python -m pytest -s -q -p no:cacheprovider algorithms/gspo_token/tests
  python algorithms/gspo_token/tests/ray_smoke.py --gpu --workers 1 2 8
  for n in 1 2 8; do
    python -m torch.distributed.run --standalone --nproc-per-node="$n" \
      algorithms/gspo_token/tests/fsdp_parity.py
  done
)
```

| Check                            | Observed on A800 80 GB                                                                                                                   |
| -------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| CUDA tests                       | All 6 GPU tests passed. Synthetic CPU/CUDA comparisons covered up to 8,192 positions.                                                    |
| Real model, fixed advantages     | `[2, 1, -1, -2]` gave gradients `[-0.5, -0.25, 0.25, 0.5]`. Flipping the second advantage changed only its log probability gradient. |
| Constant advantages per response | The maximum absolute differences in parameter gradients and weights after one update were both 0 against the base GSPO formula.          |
| Ray                              | 1, 2 and 8 workers each loaded the extension and passed forward and backward checks.                                                     |
| FSDP                             | All 27 combinations passed against an FP64 reference across 1, 2 and 8 GPUs, microbatch sizes 1, 2 and 4, and three mask patterns.       |

## Training and checkpoint recovery

The YAML uses the eight-GPU training budget of 18,432 tokens, reserving 1,024 for the prompt and 17,408 for generation. In an early single-GPU check with a 4,096-token budget, all 16 responses hit the 3,072-token generation limit and received the same reward. Both updates had zero gradient norm.

Each rollout samples 8 responses for each of 16 prompts and makes two updates of 64 responses each. Training uses gradient checkpointing, a constant learning rate of `1e-6`, zero weight decay, `temperature=1.0`, `top_p=1.0` and `top_k=1000000`.

Define the launcher at the Hub root and check the config. This step works before you create the training split.

```bash
GSPO_RUN=(
  python "$RLINF_PATH/examples/reasoning/main_grpo.py"
  --config-path "$GSPO_DIR/configs" --config-name gspo-token-math-fsdp
)
"${GSPO_RUN[@]}" --cfg job --resolve
```

Check for `loss_type: gspo_token`, `seq_length: 18432` and `max_new_tokens: 17408`. The YAML defaults to 2 rollouts and saves after each one.

Follow the standalone document [reproduction steps](REPRODUCE.md) to filter the data, train for 200 rollouts and evaluate. Allow about 120 GiB for four checkpoints. We ran training and a separate recovery check on one node with 8 A800 80 GB GPUs.

| Run                                                 | Observations                                                                                                                                                                         |
| --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 200 rollouts from the original model                | 25,600 responses and 400 updates, all with finite, nonzero gradient norms. Checkpoints at steps 50, 100, 150 and 200 recorded 100, 200, 300 and 400 optimizer updates, respectively. |
| [Resume from step 10](REPRODUCE.md#train-and-resume) | All 20 updates before the restart had nonzero gradient norms. A fresh process read the expected next 16 prompts and advanced all 339 Adam step counters from 20 to 22.               |

![Mean reward and response length over 200 rollouts, with gradient norm and clip fraction for both minibatches in each rollout](assets/training-curves.png)

Light lines show individual rollouts. Dark lines show the trailing 10-rollout mean, starting at rollout 10. The top panels show mean reward and response length across 128 responses per rollout. The math grader assigns +5 for a correct answer and −5 otherwise.

In our 200-rollout run, the first minibatch of every rollout had an `actor/ratio` of 1 and an `actor/clip_fraction` of 0%. The second minibatch averaged 12.19% clipping. RLinf weights both metrics by valid token count.

The runner returned before logging the last rollout, so the original TensorBoard logs cover 398 updates. We plotted all 400 updates in TensorBoard using the driver's records. All 5,771 overlapping scalars matched within tolerance.

## Math benchmark results

The [offline evaluation](REPRODUCE.md#offline-evaluation) compared the original DeepSeek-R1-Distill-Qwen-1.5B model with the BF16 export of step 200. We evaluated both models concurrently on MATH-500 using 4 of the 8 A100 GPUs per model.

Both benchmarks used [LLMEvalKit `c0148580`](https://github.com/RLinf/LLMEvalKit/tree/c0148580dbe46bc7dc82bef57e4f3f3062ead17e), vLLM 0.11.0, the `r1-distilled-qwen` prompt, seed 0, temperature 0.6, `top_p=0.95` and a limit of 32,768 generated tokens.

Avg@k is the fraction of correct responses across all questions and all k samples per question. The table uses the grader's original scores and includes responses that hit the length limit.

| Dataset                                                                                                                         | GPUs per model | Metric |       Original model |             Step 200 |
| ------------------------------------------------------------------------------------------------------------------------------- | -------------- | ------ | -------------------: | -------------------: |
| [AIME 2024](https://github.com/RLinf/LLMEvalKit/blob/c0148580dbe46bc7dc82bef57e4f3f3062ead17e/evaluation/data/aime24/test.jsonl) | 8 × A800      | Avg@32 |     29.17% (280/960) |     29.17% (280/960) |
| [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be)                 | 4 × A100      | Avg@8  | 83.75% (3,350/4,000) | 84.55% (3,382/4,000) |
