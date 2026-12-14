# LocoMuJoCo UnitreeH1 Walk

[English](README.md) | [简体中文](README.zh-CN.md)

Train a policy with PPO from state observations on the UnitreeH1 walking imitation task in [LocoMuJoCo](https://github.com/robfiras/loco-mujoco). One RLinf 0.3.0 worker runs the CPU or MuJoCo Warp simulator while RSL-RL updates the policy in the driver.

## Install

Install Python 3.13 and uv. Run the examples in the same Bash shell from the Hub root.

The first run needs access to GitHub and Hugging Face to fetch missing assets. These include the robot models pinned by LocoMuJoCo 1.2.1 and the public UnitreeH1 walk trajectory. For local robot models, set `LOCOMUJOCO_ROBOT_MODELS_PATH` to the directory containing `unitree_h1/` and `common/`.

Headless rendering defaults to EGL. To use OSMesa on a host that provides it, run `export MUJOCO_GL=osmesa` first. Then create the environment and set the variables used by the examples.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
uv pip install --torch-backend cpu rlinf==0.3.0 -r envs/loco_mujoco/requirements.txt
export RAY_ADDRESS=local RAY_TMPDIR=/tmp OMP_NUM_THREADS=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYTHONPATH="$PWD/envs/loco_mujoco${PYTHONPATH:+:$PYTHONPATH}"
```

## Run

Start one local CPU worker with a headless MuJoCo backend. The inline device settings apply only to this command. The [Hydra config](configs/unitreeh1_walk.yaml) sets 24 steps per PPO update. From the Hub root, you can override `seed`, `iterations`, or `output_dir`, for example by appending `iterations=2`.

```bash
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu python -m loco_mujoco_hub.train
```

One PPO update writes `outputs/unitreeh1-walk/model_0.pt`.

## Verification

In the same shell, run the offline tests for Hydra config loading, action handling and episode bookkeeping. They need no simulator assets or running Ray cluster.

```bash
uv pip install pytest
H1_TEST_MJWARP=0 CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu python -m pytest -q envs/loco_mujoco/tests
```

The CPU tests should pass. The opt-in GPU rollout test is skipped.

In a separate fixed-action CPU rollout, the native environment and RLinf worker agreed over 128 steps and seven resets.

### Single-GPU verification

Keep the Install exports and install `pytest` as shown under Verification. Install JAX with CUDA support, then run one PPO update and the rollout comparison.

Set `CUDA_VISIBLE_DEVICES` to the full UUID of one GPU from your allocation. If the scheduler supplies a numeric ID or a list such as `0,1`, use `nvidia-smi -L` to identify a GPU in your allocation, then copy its UUID into `export CUDA_VISIBLE_DEVICES=GPU-…`. On a standalone host, leave the variable unset or empty to select physical GPU 0.

The `nvidia-smi` command sets `H1_WORKER_GPU_RANK` to the physical index used by both the PPO launch and the GPU test. For physical GPU 3, use rank 3 even when JAX sees it as logical device 0. One worker runs four worlds on that GPU, and RSL-RL trains on the CPU.

```bash
uv pip install 'jax[cuda12]==0.10.1' && (
  set -e
  if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    CUDA_VISIBLE_DEVICES="$(nvidia-smi --id=0 --query-gpu=uuid --format=csv,noheader)"
  fi
  if [[ ! "$CUDA_VISIBLE_DEVICES" =~ ^GPU-[[:xdigit:]-]+$ ]]; then
    printf '%s\n' 'Set CUDA_VISIBLE_DEVICES to one assigned GPU UUID.' >&2
    exit 1
  fi
  H1_WORKER_GPU_RANK="$(nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=index --format=csv,noheader,nounits)"
  export CUDA_VISIBLE_DEVICES H1_WORKER_GPU_RANK
  export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
  python -m loco_mujoco_hub.train backend=mjwarp num_envs=4 \
    worker_gpu_rank="${H1_WORKER_GPU_RANK:?Could not resolve the GPU index}" output_dir=outputs/unitreeh1-warp
  H1_TEST_MJWARP=1 python -m pytest -q envs/loco_mujoco/tests -k mjwarp_rollout_matches_native
)
```

The GPU rollout test passed on one B200. Over 512 transitions and 12 resets, the maximum absolute observation difference was `4.77e-7`. Rewards and episode-ending flags matched. Both runs reported the upstream default solver iteration-limit warning.

The PPO command collects 96 transitions in one update and writes `outputs/unitreeh1-warp/model_0.pt`.

This check covers state observations on one GPU with one worker. Policy convergence, throughput and distributed training are outside the measured scope.
