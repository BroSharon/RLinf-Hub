# Dr. GRPO for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

This [Dr. GRPO](https://github.com/sail-sg/understand-r1-zero) recipe trains Qwen2.5-Math-1.5B on single-turn math problems with RLinf’s standard reasoning launcher and colocated FSDP actor. It targets RLinf `main` at `c554a1a7e8616b5070a3133a5823ea1713d607d9`.

The `dr_grpo` advantage subtracts each prompt group’s mean reward and preserves the reward scale. The stock PPO actor loss uses the `dr_grpo_fixed_length` aggregation hook to divide the masked token-loss sum by `B × L_max`. All `B` completions count in the denominator, including empty responses. This follows the [reference objective](https://github.com/sail-sg/understand-r1-zero/blob/dfca49dd460ee7cc8e4a5a162c876a7fd6993b87/train_zero_math.py#L286-L308). The recipe uses equally sized, fixed-width padded batches, complete prompt groups, and no advantage whitening, KL penalty, or entropy bonus.

## Install

Use x86-64 Linux with glibc 2.34 or newer, an NVIDIA driver and toolkit for CUDA 12.9 or 13.0, a compiler, CMake, Git and curl. Make `uv` available on `PATH`, or provide `pip` so the installer can install it. From the Hub root, clone RLinf with `git clone https://github.com/RLinf/RLinf.git ../RLinf` if needed. For an existing checkout, set `RLINF_REPO` to its absolute path. The pinned installer selects SGLang `0.5.12.post1`, PyTorch `2.11.0` and Transformers `5.6.1`.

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

The FSDP actor uses PyTorch scaled dot-product attention (SDPA). SGLang uses Triton for rollout. This bf16 recipe can run without DeepGEMM. On H100, the optional `sgl-deep-gemm==0.1.0` package adds non-module entries to Python’s module registry and prevents the pinned RLinf release from loading SGLang. The uninstall command above applies to the recipe’s virtual environment.

## Set up each shell

From the Hub root, run this block in each new terminal before downloading assets, training, or testing. Previously exported asset and output paths take precedence over the defaults.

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

## Download the model and dataset

Download the pinned public assets if they are not already available. The dataset command writes `AReaL-boba-106k.jsonl` into the selected data directory. When downloading the dataset, keep `AReaL-boba-106k.jsonl` as the filename in `DR_GRPO_TRAIN_DATA`. An existing local copy may use any filename.

```bash
hf download Qwen/Qwen2.5-Math-1.5B \
  --revision 4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2 --local-dir "$DR_GRPO_MODEL_PATH"
hf download --repo-type dataset inclusionAI/AReaL-boba-Data AReaL-boba-106k.jsonl \
  --revision 1799c00be3f1216ab55a5cae3562d654dbfd7d82 --local-dir "$(dirname "$DR_GRPO_TRAIN_DATA")"
```

## Run training

Inspect the [Hydra recipe](configs/qwen2.5-1.5b-dr-grpo.yaml) on CPU. The output should show `adv_type: dr_grpo`, `loss_type: actor` and `loss_agg_func: dr_grpo_fixed_length`.

```bash
python "$launcher" --config-path "$config_dir" --config-name "$recipe" --cfg job --resolve
```

Use one GPU for both rollout and training. Each update draws 8 prompts from the first 256 rows and generates 4 answers per prompt. Prompts are limited to 512 tokens and responses padded to 1,024 tokens. The actor and data loader use seed `1234`. The stock SGLang worker chooses its engine seed.

```bash
python "$launcher" --config-path "$config_dir" --config-name "$recipe"
```

On success, expect `Step limit given by max_steps=10 reached` in the training log. With `save_interval: 5`, both `global_step_5/` and `global_step_10/` are saved under `$DR_GRPO_OUTPUT_DIR/dr-grpo-qwen2.5-math-1.5b/checkpoints/`. Resume step 10 in a separate process to complete update 11.

```bash
python "$launcher" --config-path "$config_dir" --config-name "$recipe" runner.max_steps=11 \
  "runner.resume_dir=$DR_GRPO_OUTPUT_DIR/dr-grpo-qwen2.5-math-1.5b/checkpoints/global_step_10"
```

The log should show `Setting global step to 10` and the step-11 completion message. RLinf also saves at the final step, so the resumed run should create `global_step_11/`. Check the two distributed checkpoints on CPU.

```bash
python algorithms/dr_grpo/tests/verify_checkpoints.py "$DR_GRPO_OUTPUT_DIR/dr-grpo-qwen2.5-math-1.5b" --steps 10 11
```

A passing check prints `Steps 10 -> 11; dataloader and … Adam counters agree.`, the number of finite model tensors and how many changed.

## Compare with stock GRPO

Run the baseline with the same model, dataset, batch sizes and update budget. It uses the core GRPO advantage, advantage normalization and token-mean reduction. The baseline uses its own output directory under `$DR_GRPO_OUTPUT_DIR/grpo-baseline/`.

```bash
python "$launcher" --config-path "$config_dir" --config-name "$recipe" \
  algorithm.adv_type=grpo algorithm.normalize_advantages=true \
  algorithm.loss_agg_func=token-mean runner.experiment_name=grpo-baseline
```

Expect `Step limit given by max_steps=10 reached` and checkpoints at steps 5 and 10. On a CUDA GPU, score the initial weights and both recipes on the same 32 held-out questions. All JSON reports go under `$DR_GRPO_OUTPUT_DIR/`.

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

The evaluator starts after the first 5,000 rows. It selects 32 unique prompts of up to 512 tokens, excluding whitespace-normalized matches to the first 256 training rows. Each model greedily generates up to 1,024 new tokens per question. RLinf’s math verifier grades the answers. A successful run prints `Scored 32 questions` and the number correct out of 32. The JSON records the source row, prompt hash, response and grade.

## Verify

Run the offline gradient and registry tests and the two-worker Ray smoke check from the Hub root after shell setup. Install pytest in the active environment if needed.

```bash
python -m pip install pytest
python -m pytest -q algorithms/dr_grpo/tests
python algorithms/dr_grpo/tests/ray_smoke.py
```

Expected CPU output: `22 passed, 1 skipped`, then `DR_GRPO_RAY_OK`. To check the objective and gradients on CUDA, run the opt-in test.

```bash
DR_GRPO_GPU_SMOKE=1 python -m pytest -q algorithms/dr_grpo/tests -k gpu_objective
```

Expected CUDA output: `1 passed, 22 deselected`.

### H100 verification on the stock launcher

On core `c554a1a`, Hub `f68fabc` completed 10 updates on a single H100 (80 GB). A new process restored step 10 and finished step 11. The dataloader and all 338 Adam counters advanced. All 339 saved model tensors were finite and changed. The run used Python 3.11.14, PyTorch `2.11.0+cu130`, SGLang `0.5.12.post1` and Transformers `5.6.1`. The offline tests and optional CUDA gradient test passed.

We installed the dependencies in stages for this run. The final installation commands above have yet to be tested together in a fresh environment.

| Checkpoint | Dr. GRPO | Standard GRPO |
|---|---:|---:|
| Initial model | 6/32 | 6/32 |
| Step 5 | 6/32 | 8/32 |
| Step 10 | 10/32 | 10/32 |

Each cell counts correct answers on the same 32 questions in the same order. Both training runs used seed 1234 for the actor and dataloader. The stock SGLang worker chose different engine seeds (Dr. GRPO `724962895`, standard GRPO `1004744988`). This small comparison does not isolate the effect of the algorithm. Multi-rank execution and token-for-token sampling equivalence after recovery remain unverified.

### Earlier H100 results

On Hub revision `71284b2` with core `c663d6f` and SGLang `0.5.4`, a single H100 (80 GB) completed the 10-step recipe and step-11 recovery. All 338 Adam counters advanced, and all 339 saved model tensors were finite and changed. The initial model scored 6/32 on the held-out set. At step 5 both methods scored 9/32; at step 10 Dr. GRPO scored 10/32 and stock GRPO scored 4/32. This single-seed diagnostic used the previous rollout and actor adapters. The current recipe uses core `c554a1a` and the stock workers.
