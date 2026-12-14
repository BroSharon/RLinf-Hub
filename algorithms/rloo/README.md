# RLOO for single-turn math reasoning

[English](README.md) | [简体中文](README.zh-CN.md)

[REINFORCE Leave-One-Out (RLOO)](https://aclanthology.org/2024.acl-long.662/) subtracts the mean reward of a prompt's other completions from each completion's reward. The policy loss weights each completion's summed token log probabilities by its negative advantage, then averages across all completions. An empty response contributes zero and counts in the denominator.

This recipe pins RLinf `main` at `c554a1a`. The standard reasoning launcher loads the advantage, policy loss and sequence reduction through `RLINF_EXT_MODULE=rloo`. The stock FSDP actor trains the policy and RLinf's SGLang worker generates completions.

## Scope

Single-node colocated FSDP with complete prompt groups on each actor rank. Each fresh rollout batch drives one optimizer update. The recipe samples from the policy at temperature 1, with reward downsampling, advantage whitening, KL and entropy regularization disabled. It uses dense padded responses. Multi-turn interactions, replay and dynamic packing are outside this recipe's scope.

## Install

Use x86-64 Linux with glibc 2.34 or newer, a CUDA 12.9 or 13.0 compatible GPU stack, Git, curl, CMake, and a C/C++ toolchain. Make `uv` available on `PATH`, or provide `pip` so the installer can install it.

If you need a core checkout, run this command from the RLinf-Hub root.

```bash
git clone https://github.com/RLinf/RLinf.git ../RLinf
```

If your core checkout is elsewhere, set `RLINF_REPO` to its absolute path. From the RLinf-Hub root, install the pinned SGLang `0.5.12.post1` dependencies and the RLOO extension dependencies.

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

The FSDP actor uses PyTorch scaled dot-product attention (SDPA). SGLang uses Triton for rollout. This bf16 recipe can run without DeepGEMM. On H100, the optional `sgl-deep-gemm==0.1.0` package adds non-module entries to Python's module registry and prevents the pinned RLinf release from loading SGLang. The uninstall command above applies to the recipe's virtual environment.

## Set up each shell

Run this block from the RLinf-Hub root in each new Bash shell. Set the asset variables beforehand to use existing model or dataset files. Reuse the same output directory for training and recovery.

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

## Download the model and dataset

After shell setup, download the pinned public model and training data. When downloading the dataset, keep `AReaL-boba-106k.jsonl` as the filename in `RLOO_TRAIN_DATA`. An existing local copy may use any filename.

```bash
hf download Qwen/Qwen2.5-Math-1.5B \
  --revision 4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2 \
  --local-dir "$RLOO_MODEL_PATH"
hf download --repo-type dataset inclusionAI/AReaL-boba-Data \
  AReaL-boba-106k.jsonl --revision 1799c00be3f1216ab55a5cae3562d654dbfd7d82 \
  --local-dir "$(dirname "$RLOO_TRAIN_DATA")"
```

## Run training

`RLOO_RUN` calls RLinf's `main_grpo.py` with the [project config](configs/qwen2.5-1.5b-rloo.yaml). Inspect the resolved config on CPU first.

```bash
"${RLOO_RUN[@]}" --cfg job --resolve
```

Look for `adv_type: rloo`, `loss_type: rloo`, and `loss_agg_func: rloo-completion-mean`. In a single-GPU allocation, run:

```bash
"${RLOO_RUN[@]}"
```

The recipe uses the first 256 dataset rows, 8 prompts per rollout, 4 completions per prompt, actor/data seed `1234`, and learning rate `1e-6`. After two updates, look for `Step limit given by max_steps=2 reached`. Under `$RLOO_OUTPUT_DIR/rloo-qwen2.5-math-1.5b/checkpoints/global_step_2/` there should be both `actor/` and `data/data.pt`.

Start another training process to load step 2 and perform one more update:

```bash
"${RLOO_RUN[@]}" runner.max_steps=3 \
  "runner.resume_dir=$RLOO_OUTPUT_DIR/rloo-qwen2.5-math-1.5b/checkpoints/global_step_2"
```

Look for `Setting global step to 2` followed by the `global_step_3/` checkpoint. From the Hub root, check the dataloader position, Adam counters and weight changes on CPU. Example expected output for this model follows the command.

```bash
python algorithms/rloo/tests/verify_checkpoints.py "$RLOO_OUTPUT_DIR/rloo-qwen2.5-math-1.5b" --steps 2 3
```

```text
Steps 2 -> 3; dataloader and 338 Adam counters agree.
All 339 model tensors finite; 339 changed.
```

## Verify

After shell setup, run the offline tests and the two-process Ray check from the Hub root.

```bash
python -m pip install pytest
python -m pytest -q algorithms/rloo/tests/test_rloo.py
python algorithms/rloo/tests/ray_smoke.py
```

Expect `34 passed, 1 skipped` (optional CUDA test). The suite checks the leave-one-out estimator, sequence loss, gradients, empty responses, nonfinite padding, and stock FSDP advantage dispatch. Two Ray workers load the extension and run backward, then the script prints `RLOO_RAY_OK`.

Run the CUDA objective and gradient check in a GPU allocation:

```bash
RLOO_GPU_SMOKE=1 python -m pytest -q algorithms/rloo/tests/test_rloo.py -k gpu_objective
```

Expect `1 passed, 34 deselected`.

### CPU comparison with plain REINFORCE

This check uses a binary policy with equal probabilities for actions 0 and 1, with reward equal to the action. It enumerates all 16 ordered batches of four independent answers and measures the loss gradient with respect to the policy logit. Plain REINFORCE uses the raw reward with no baseline.

```bash
python -m pytest -q -s algorithms/rloo/tests/test_rloo.py::test_binary_policy_gradient_against_reinforce
```

| Estimator | Mean loss gradient | Population variance |
|---|---:|---:|
| RLOO | −0.250000 | 0.010417 |
| Plain REINFORCE | −0.250000 | 0.015625 |

The mean loss gradient across all 16 batches is exactly −0.25 for each estimator; the variance reduction applies to this binary-policy test case. For the language-model recipe, the [agreed integration scope](https://github.com/RLinf/RLinf/issues/1943#issuecomment-7312789069) covers short training and checkpoint recovery.

### Verification record

On core `c554a1a`, the implementation at Hub `fb91057` completed two training updates on one H100 (80 GB). A new process restored step 2 and completed step 3. The checkpoint verifier confirmed that the dataloader advanced, all 338 Adam counters matched the steps, and all 339 model tensors were finite and changed. The run used Python 3.11.14, PyTorch `2.11.0+cu130`, SGLang `0.5.12.post1`, Transformers `5.6.1`, and the stock FSDP actor with SDPA. The offline suite and the optional CUDA gradient test also passed in this environment.

For the H100 run on core `c554a1a`, we updated the existing environment in stages. We have yet to verify the final install commands in a fresh environment.

The two-worker CPU Ray check and the standard launcher's configuration check also passed. An earlier integration (`d8153c9`, core `c663d6f`, SGLang `0.5.4`) completed 2→3 recovery in an existing environment. Its CPU, Ray, and CUDA checks also passed in a fresh installation of those versions. Held-out math accuracy, multi-rank behavior, and paper-scale RLHF performance remain unverified.
