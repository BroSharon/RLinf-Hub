# Newton Physics Backend

[English](README.md) | [简体中文](README.zh-CN.md)

This [Newton](https://github.com/newton-physics/newton) integration (`NewtonEnv` and `NewtonEnvWorker`) batches independent sphere worlds on CPU or CUDA and connects to RLinf (`v0.4.0`, commit `28dea4ba`) over `EnvWorker` and Ray channels. Verification covers this procedural sphere scene and single-seed smoke runs; longer training and robot tasks are outside this scope.

## Install

From the RLinf-Hub root, install the pinned Newton 1.8.0, Warp 1.20.0, and Hydra 1.3.2 dependencies in a Python 3.12 environment. The headless scene uses procedural shapes, and CUDA runs require a compatible NVIDIA driver.

```shell
python -m pip install -r envs/newton/requirements.txt
```

To run the RLinf worker recipes (`worker_roundtrip` and `ppo_smoke`), use Python 3.12 on Linux or WSL2. If you already have an active RLinf `v0.4.0` (`28dea4ba`) environment (from an existing checkout or an official RLinf Docker image), install `envs/newton/requirements.txt` directly into that Python environment.

For a fresh RLinf setup on NVIDIA hosts, install the CUDA build of PyTorch first for RLinf's NCCL transport (even when running the CPU evaluation recipe), then install RLinf and Newton from the RLinf-Hub root:

```shell
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0+cu128
git clone https://github.com/RLinf/RLinf.git ../RLinf
git -C ../RLinf checkout 28dea4ba95a40111eb9e2c227d86fb63d329d083
python -m pip install -e ../RLinf gymnasium imageio regex "transformers>=4.51,<=4.57.6"
python -m pip install -r envs/newton/requirements.txt
```

## Run

Each entry script reads a Hydra YAML recipe under `envs/newton/configs/`:

| Entry script | Config | Public class | Default device and key settings |
|---|---|---|---|
| `python -m envs.newton.newton_env.smoke` | `envs/newton/configs/smoke.yaml` | `NewtonEnv` | `env.device=cpu`, `env.num_envs=4`, `env.max_episode_steps=96`, `env.auto_reset=true`, `chunk_steps=8` |
| `PYTHONPATH="$PWD" python -m envs.newton.newton_env.worker_roundtrip` | `envs/newton/configs/worker_roundtrip.yaml` | `NewtonEnvWorker` | `env.eval.device=cpu`, `env.eval.total_num_envs=4`, `env.eval.max_episode_steps=6`, `env.eval.auto_reset=true`, `rollout.model.num_action_chunks=4` |
| `PYTHONPATH="$PWD" python -m envs.newton.newton_env.ppo_smoke` | `envs/newton/configs/ppo_smoke.yaml` | `NewtonEnvWorker` | `env.train.device=cuda`, `env.train.total_num_envs=4`, `env.train.auto_reset=false`, `actor.model.model_type=mlp_policy`, `runner.max_epochs=1` |

### Standalone environment (`NewtonEnv`)

From the RLinf-Hub root, run `envs/newton/configs/smoke.yaml` or override the simulation device and batch size with Hydra:

```shell
python -m envs.newton.newton_env.smoke
python -m envs.newton.newton_env.smoke env.device=cuda env.num_envs=32
```

The script prints `Newton round trip passed` after it checks actuation, world isolation, time-limit truncation, and reset. Set `env.max_episode_steps` and `chunk_steps` to change the horizon and number of actions per call.

Pass normalized XYZ force commands as a NumPy batch of shape `[N, K, 3]` to `chunk_step`, with `N` worlds and `K` steps. Each observation contains `states` of shape `[N, 6]` (XYZ position followed by linear velocity).

Rewards equal the negative absolute error from the target spawn height (`0.75`). Reward, termination, and truncation arrays have shape `[N, K]`, and `chunk_step` returns a list of `K` per-step info dicts. With auto-reset enabled, truncated worlds reset at the end of the chunk and the final step's info dict carries their pre-reset observations (`final_observation`) and boolean mask (`_final_observation`).

### Run with RLinf (`NewtonEnvWorker`)

Set `PYTHONPATH="$PWD"` when running the RLinf recipes from the RLinf-Hub root so the driver and every spawned Ray worker can import `envs.newton.newton_env`.

Launch the single-node evaluation (`envs/newton/configs/worker_roundtrip.yaml`) on CPU (default) or CUDA. The evaluation sends three 4-step action chunks per world against a 6-step episode so truncation happens inside the second chunk:

```shell
PYTHONPATH="$PWD" python -m envs.newton.newton_env.worker_roundtrip
PYTHONPATH="$PWD" python -m envs.newton.newton_env.worker_roundtrip env.eval.device=cuda
```

Two Ray actors exchange fixed XYZ actions and observations over RLinf channels. Look for `Newton EnvWorker round trip passed` after the launcher checks the observations before and after reset and the reported episode lengths.

In the same RLinf Python environment, launch the PPO smoke test (`envs/newton/configs/ppo_smoke.yaml`) from the RLinf-Hub root. The commands run one (default) or 12 epochs on the CUDA scene:

```shell
PYTHONPATH="$PWD" python -m envs.newton.newton_env.ppo_smoke
PYTHONPATH="$PWD" python -m envs.newton.newton_env.ppo_smoke runner.max_epochs=12
```

The recipe uses four CUDA sphere worlds, 24 steps per world, and actor seed 7. It launches RLinf's `MLPPolicy`, `MultiStepRolloutWorker`, `EmbodiedFSDPActor`, and `EmbodiedRunner` alongside `NewtonEnvWorker`, running rollout generation, GAE advantage estimation, FSDP PPO updates, and actor-to-rollout patch weight sync each epoch.

`EmbodiedRunner` logs the step metrics table on every epoch, and the launcher prints `Newton PPO update passed` once all configured epochs complete.

## Verification

### CPU contract tests

From the RLinf-Hub root, run the CPU contract tests covering Hydra configuration (`smoke.yaml`, `worker_roundtrip.yaml`, `ppo_smoke.yaml`), ground contact, world isolation, selective reset, chunk boundaries, and input validation (plus `NewtonEnvWorker` validation and metric checks when `rlinf` is installed):

```shell
python -m pip install pytest
python -m pytest -q envs/newton/tests
```

On Windows with Python 3.12 (without `rlinf` and with CUDA parity disabled), pytest reports `7 passed, 2 skipped`. The standalone `smoke` command passed with 4 CPU worlds and 32 CUDA worlds on an NVIDIA GeForce RTX 5070 Ti.

### CUDA parity and RLinf smoke

In bash on Linux or WSL2, run the full test suite with CUDA parity enabled. The replay test compares the adapter against native Newton on CPU and CUDA over 96 controlled steps, including ground contact, with an absolute tolerance of `1e-6` for position and linear velocity:

```shell
NEWTON_TEST_CUDA=1 python -m pytest -q envs/newton/tests
```

Under WSL2 (Ubuntu 24.04) with `rlinf` installed and `NEWTON_TEST_CUDA=1`, pytest reports `9 passed, 0 skipped` (covering both CPU and CUDA native replay checks and `NewtonEnvWorker` checks). On Windows without `rlinf` and with `NEWTON_TEST_CUDA=1` on the RTX 5070 Ti, pytest reports `8 passed, 1 skipped`.

Both `worker_roundtrip` commands passed on Ubuntu 24.04 under WSL2 with RLinf `v0.4.0` (`28dea4ba`), Ray 2.60.1, and PyTorch 2.11.0+cu128. Each run completed three action/observation exchanges with four worlds and verified four pre-reset terminal observations and resets. The CUDA run used the RTX 5070 Ti.

The 12-epoch PPO check (`runner.max_epochs=12`) passed in the same WSL2 environment using RLinf's `MLPPolicy`, `MultiStepRolloutWorker`, `EmbodiedFSDPActor`, and `EmbodiedRunner`, completing 12 epochs over 1,152 Newton transitions with patch weight sync on each epoch. Across the 12 epochs, mean rollout reward ranged from `-0.079` to `-0.070`, `actor/total_loss` from `0.154` to `0.229`, `critic/value_loss` from `0.461` to `0.686`, and `actor/grad_norm` from `5.172` to `7.214`.

### CUDA adapter throughput

In bash on Linux or WSL2, run three trials per batch size in fresh processes to measure CUDA adapter throughput. The results below use the RTX 5070 Ti under WSL2. Throughput includes observation readback and uses the median across trials. Peak pool size is the highest peak reported by Warp's CUDA allocation pool across the three trials.

```shell
for count in 32 128 512; do
  for trial in 1 2 3; do
    python -m envs.newton.newton_env.benchmark --num-envs "$count" --warmup 30 --steps 300
  done
done
```

| CUDA worlds | Median world-steps/s | Peak Warp pool (MiB) |
| ---: | ---: | ---: |
| 32 | 24,747 | 0.167 |
| 128 | 97,778 | 0.392 |
| 512 | 392,241 | 1.436 |
