# Flow Policy Optimization for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

Train a [Flow Policy Optimization (FPO)](https://flowreinforce.github.io/) policy from scratch on MuJoCo-Warp HalfCheetah with [RLinf 28dea4ba](https://github.com/RLinf/RLinf/commit/28dea4ba95a40111eb9e2c227d86fb63d329d083). Training uses an FSDP actor, a Hugging Face rollout worker and GAE.

The actor scores the same action under the old and new policies using the same noise and flow time for each sample (probe). Following the authors' [Gridworld estimator](https://github.com/akanazawa/fpo/tree/main/gridworld), FPO clips each old-minus-new flow-matching error difference to `[-3, 3]`, averages the differences over probes, then exponentiates and applies PPO ratio clipping.

## Scope

This single-GPU example takes 17 state values and returns one bounded six-dimensional action per step (`actor.model.num_action_chunks=1`). Keep `algorithm.logprob_type=null` to preserve individual probe scores and `algorithm.entropy_bonus=0` because the policy has no entropy estimator.

Sampling uses temperature 1.0. Deterministic evaluation starts from zero noise. The short runs below verify training and evaluation. Measuring convergence requires longer runs across multiple seeds.

## Install

From the RLinf-Hub root, create the pinned RLinf checkout once. If you already have it at `../RLinf-fpo-core`, skip this command.

```bash
git clone https://github.com/RLinf/RLinf.git ../RLinf-fpo-core &&
  git -C ../RLinf-fpo-core checkout --detach 28dea4ba95a40111eb9e2c227d86fb63d329d083
```

Start each Bash session in the Hub root. This block checks the revision and **changes the working directory to `../RLinf-fpo-core`**. Run all remaining commands there after the check succeeds. Outputs go to `results/` in that checkout.

```bash
fpo_project="$PWD/algorithms/fpo"
fpo_core="$PWD/../RLinf-fpo-core"
fpo_revision=28dea4ba95a40111eb9e2c227d86fb63d329d083
if [[ $(git -C "$fpo_core" rev-parse HEAD) == "$fpo_revision" ]]; then
  cd "$fpo_core" &&
    export FPO_PROJECT="$fpo_project" EMBODIED_PATH="$PWD/examples/embodiment" \
      PYTHONPATH="$fpo_project:$PWD${PYTHONPATH:+:$PYTHONPATH}" RLINF_EXT_MODULE=rlinf_fpo
else
  printf 'Expected RLinf %s in %s. Check the checkout path and retry from the Hub root.\n' "$fpo_revision" "$fpo_core" >&2
  false
fi
```

For GPU training, install RLinf's MuJoCo-Warp environment once. It supplies all training dependencies for the revision in [requirements.txt](requirements.txt). The default installation uses PyTorch 2.11.0. The A40 smoke test below used a separate PyTorch 2.6.0+cu124 environment.

```bash
bash requirements/install.sh embodied --env mujoco_warp &&
  source .venv/bin/activate
```

For CPU verification on Linux, create a separate Python 3.10 environment in the same checkout. You can skip the CUDA installation for CPU tests.

```bash
python3.10 -m venv .venv-fpo-cpu &&
  source .venv-fpo-cpu/bin/activate &&
  python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 &&
  python -m pip install numpy==1.26.4 scipy==1.15.3 gymnasium==1.4.0 \
    mujoco==3.17.0 mujoco-warp==3.17.0 warp-lang==1.16.0 hydra-core==1.3.2 \
    ray==2.60.1 sortedcontainers huggingface-hub==0.36.2 regex pytest
```

## Usage

Activate the GPU environment. `RLINF_EXT_MODULE=rlinf_fpo` registers `algorithm.loss_type=fpo` and `actor.model.model_type=fpo_flow` in each worker. The `rlinf_fpo.train` entry point also registers both in the driver before RLinf validates the configuration.

Run the full training command below or skip to the short comparison. The default configuration collects 64 steps from each of 32 environments per rollout. The policy generates each action in eight Euler steps (`actor.model.num_flow_steps`). FPO estimates its ratio from eight probes (`actor.model.num_cfm_samples`).

```bash
source .venv/bin/activate
python -m rlinf_fpo.train --config-path "$FPO_PROJECT/configs" \
  --config-name mujoco_warp_fpo runner.logger.log_path="$PWD/results"
```

Each completed rollout adds 2,048 training environment steps. TensorBoard records a finite `train/actor/policy_loss` and `train/actor/fpo_ratio` after the first update.

For a short comparison, run FPO and Gaussian PPO on one GPU. Each policy collects 256 steps per rollout for three rollouts and then runs two 1,000-step evaluation episodes.

```bash
source .venv/bin/activate
short_run=(
  runner.max_epochs=3 runner.max_steps=3 runner.val_check_interval=3 runner.save_interval=3
  env.train.total_num_envs=8 env.train.max_steps_per_rollout_epoch=32
  env.eval.total_num_envs=2 env.eval.max_steps_per_rollout_epoch=1000
  actor.global_batch_size=64 actor.micro_batch_size=64
  algorithm.update_epoch=2 rollout.enable_torch_compile=false
)
mkdir -p "$PWD/results" &&
  comparison_dir=$(mktemp -d "$PWD/results/short-comparison.XXXXXX") &&
  python -m rlinf_fpo.train --config-path "$FPO_PROJECT/configs" \
    --config-name mujoco_warp_fpo "${short_run[@]}" "runner.logger.log_path=$comparison_dir/fpo" &&
  python "$EMBODIED_PATH/train_embodied_agent.py" --config-name mujoco_warp_ppo_mlp \
    "${short_run[@]}" "runner.logger.log_path=$comparison_dir/ppo"
```

After both jobs finish, start TensorBoard in the same shell. Open the URL it prints and press Ctrl+C to stop the server.

```bash
tensorboard --logdir "$comparison_dir"
```

## Verification

From the RLinf checkout with the exports above, activate the CPU environment and run the tests.

```bash
source .venv-fpo-cpu/bin/activate
python -m pytest -q "$FPO_PROJECT/tests"
```

On CPU with PyTorch 2.8.0, all 38 tests passed. They cover paired scores and gradients, masking, action bounds, driver and worker registration, invalid configurations, rollout modes and a GAE update through RLinf's loss registry.

### Single-GPU smoke test

The December 8 reference run took 5 min 31 s for both policies on one NVIDIA A40 with PyTorch 2.6.0+cu124, MuJoCo-Warp 3.17.0 and Warp 1.16.0. Returns are means over two 1,000-step episodes. All logged scalars and checkpoint weights were finite.

| Policy | Training steps | Adam updates | Mean return |
|---|---:|---:|---:|
| FPO | 768 | 24 | 99.55 |
| Gaussian PPO | 768 | 24 | −0.68 |

Both policies used environment seed 42 and `actor.seed=1234` for minibatch shuffling. Each worker uses its own random number generator for weight initialization and rollout sampling. FPO had 11,526 parameters and Gaussian PPO had 274,188.

### CPU simulation

Activate the CPU environment and run the single-process HalfCheetah comparison. The script reads the model and optimizer settings from [the training config](configs/mujoco_warp_fpo.yaml). It uses model seed 1234 and environment seed 42. Each policy collects 384 training steps and takes 12 AdamW updates.

```bash
source .venv-fpo-cpu/bin/activate
mkdir -p results &&
  (cd results && python "$FPO_PROJECT/tests/cpu_benchmark.py" --output cpu-comparison.json)
```

The JSON records the mean and individual returns for four full 1,000-step episodes at each evaluation. Every evaluation uses the same four reset IDs (10000–10003). The observed mean returns were as follows.

| Policy | Before training | 4 updates | 8 updates | 12 updates |
|---|---:|---:|---:|---:|
| FPO | −3.100 | −0.441 | −6.823 | 2.636 |
| Gaussian PPO | −0.460 | −0.497 | −0.563 | −3.509 |
