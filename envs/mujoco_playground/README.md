# MuJoCo Playground SO101PickCube

[English](README.md) | [简体中文](README.zh-CN.md)

Run state-based PPO for `SO101PickCube` from [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground). One RLinf 0.3.0 worker owns the CPU or MuJoCo Warp simulator while RSL-RL trains the policy in the driver.

## Install

Install the dependencies from the Hub root with Python 3.12 or 3.13. With an empty asset cache, Playground 1.1.0 uses Git and GitHub access to fetch [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) assets at commit `370c43965323c0944b433b202aac5058b5f907a9`.

`MUJOCO_GL` defaults to EGL for headless rendering. Set it to `osmesa` if EGL is unavailable and OSMesa is installed.

```bash
python -m pip install rlinf==0.3.0
python -m pip install -r envs/mujoco_playground/requirements.txt
export MUJOCO_PLAYGROUND_LOCAL_DIR="$PWD/.playground-assets"
mkdir -p "$MUJOCO_PLAYGROUND_LOCAL_DIR"
export RAY_ADDRESS=local RAY_TMPDIR=/tmp OMP_NUM_THREADS=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYTHONPATH="$PWD/envs/mujoco_playground${PYTHONPATH:+:$PYTHONPATH}"
```

## Run

Launch a local Ray cluster and train for one CPU PPO update across four worlds. Set `num_envs`, `seed`, `iterations`, and `output_dir` on the command line to override the [Hydra defaults](configs/so101_pickcube.yaml).

```bash
CUDA_VISIBLE_DEVICES="" python -m playground_hub.train
```

Look for `model_0.pt` and TensorBoard logs under `outputs/so101-pickcube`.

## Worker contract

Each step accepts an action batch with shape `[num_envs, 6]`. The worker passes actions to Playground's native VecEnv wrapper. Actions and results travel over Ray as CPU tensors. Observations contain `policy` and `critic` with shape `[num_envs, 24]`. Rewards and done flags have one value per world. The native wrapper resets finished worlds before returning their next observations and retains their timeout flags for PPO.

## Verification

In the same shell, run the native versus worker rollout check across two CPU worlds until both have reset. The test compares observations, rewards, done flags, and timeouts for the same actions.

```bash
python -m pip install pytest
CUDA_VISIBLE_DEVICES="" SO101_NATIVE_CHECKPOINT="" python -m pytest -q envs/mujoco_playground/tests
```

Expect the CPU rollout test to pass. Leave `SO101_NATIVE_CHECKPOINT` empty to skip the opt-in GPU test.

### Single-GPU verification

Use a CUDA-enabled PyTorch install. Keep the environment exports from Install and install `pytest` as shown under Verification. Set `CUDA_VISIBLE_DEVICES` to the full UUID of one assigned GPU. If you have its physical index, use `nvidia-smi -L` to find the UUID. If the scheduler sets a list such as `0,1`, run `export CUDA_VISIBLE_DEVICES='<assigned GPU UUID>'` with the UUID of one GPU from your allocation before running the commands below. On a standalone host, leaving the variable unset or empty selects physical GPU 0.

RLinf uses the physical host index, so a job assigned physical GPU 3 uses `SO101_WORKER_GPU_RANK=3` even though PyTorch sees it as `cuda:0`.

Train with the native runner, resume the checkpoint in Hub for one PPO update, then run the GPU rollout test. The GPU test reads the checkpoint path from `SO101_NATIVE_CHECKPOINT` and the physical index from `SO101_WORKER_GPU_RANK`. Use a trusted checkpoint.

```bash
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --id=0 --query-gpu=uuid --format=csv,noheader)}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?Set the assigned GPU UUID}"
SO101_WORKER_GPU_RANK="$(
  if [[ "$CUDA_VISIBLE_DEVICES" =~ ^GPU-[[:xdigit:]-]+$ ]]; then
    nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=index --format=csv,noheader,nounits
  fi
)"
export SO101_WORKER_GPU_RANK="${SO101_WORKER_GPU_RANK:?Set CUDA_VISIBLE_DEVICES to one assigned GPU UUID}"
playground train rsl_rl --env=SO101PickCube --device=cuda --seed=0 \
  --overrides='{"nworld":16,"max_iterations":1}' --logdir=outputs/so101-native
export SO101_NATIVE_CHECKPOINT="$PWD/outputs/so101-native/model_0.pt"
python -m playground_hub.train device=cuda worker_gpu_rank="$SO101_WORKER_GPU_RANK" \
  num_envs=16 seed=0 resume_path="$SO101_NATIVE_CHECKPOINT" output_dir=outputs/so101-resumed
python -m pytest -q envs/mujoco_playground/tests -k gpu
```

The comparison covers 16 worlds through one timeout reset each. It also sends a CUDA action batch through the CPU RPC path and checks that a timeout resets only the affected worlds. It checks observations with absolute tolerance `5e-6` and rewards with `1e-6`. The done, timeout and step-type flags and restored actor, critic and optimizer state must agree exactly.

On one B200 the maximum observation difference was `1.94e-6`. Comparing two independent native rollouts gives a maximum difference of `1.92e-6`. The resumed update collects 384 transitions and writes `outputs/so101-resumed/model_0.pt`.

### Short training run

With the same GPU setup, start a fresh run for five PPO updates.

```bash
python -m playground_hub.train device=cuda worker_gpu_rank="$SO101_WORKER_GPU_RANK" \
  num_envs=16 seed=0 iterations=5 output_dir=outputs/so101-five-updates
```

On one B200, the run collected 1,920 transitions and saved `model_4.pt`. The console logs losses and reward terms for each update. The logged success reward was `0.0000` throughout.

This check covers state observations on one GPU with one worker. Larger batches, distributed training, successful pick evaluation and exact simulation-state restart are outside the measured scope.
