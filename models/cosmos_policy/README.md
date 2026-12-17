# Cosmos Policy for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

This directory provides an RLinf inference adapter for [NVIDIA Cosmos Policy Predict2-2B](https://github.com/NVlabs/cosmos-policy). Use RLinf's Hugging Face rollout worker to evaluate the model on LIBERO.

## Supported scope

- Supports standard LIBERO observations with `suite: libero`; the default evaluation suite is LIBERO 10.
- Uses the `nvidia/Cosmos-Policy-LIBERO-Predict2-2B` checkpoint and its matching statistics and T5 text cache.
- Accepts two camera views, an 8-dimensional robot state, and task instructions, then returns a CPU FP32 `[B, 16, 7]` action chunk.
- Registers the model with `RLINF_EXT_MODULE=cosmos_policy` and uses RLinf's Hugging Face rollout worker and standard evaluation entry point.
- Training, actor replay, log-probability calculation, and value prediction are not implemented; those calls raise `NotImplementedError`.

The following dependency versions are used with NVIDIA CUDA.

| Component | Version or commit |
|---|---|
| RLinf | `1ddb94fa27ea8447e83f6c11ceb2475ed8cc3c74` |
| Cosmos Policy upstream source | `18a2accadf4e7a3531e56754102af5a24d2316da` |
| Python | 3.11 |
| PyTorch / TorchVision / TorchAudio | 2.11.0 / 0.26.0 / 2.11.0 |
| CUDA | 12.8 |
| FlashAttention | 2.8.3 |
| Transformer Engine | 2.17.0 |

## Directory layout

```text
models/cosmos_policy/
├── README.md
├── README.zh-CN.md
├── requirements.txt
├── constraints.txt
├── uv.toml
├── configs/
│   ├── cosmos_policy.yaml
│   ├── libero_10_cosmos_policy_eval.yaml
│   └── parity/
│       └── libero_spatial_task0.yaml
├── cosmos_policy/
│   ├── __init__.py
│   ├── adapter.py
│   └── observation.py
└── tests/
    ├── libero_parity.py
    ├── test_cosmos_policy.py
    └── ray_smoke.py
```

## Installation

### 1. Prepare the RLinf LIBERO environment

Set the two paths to your actual checkouts, then create and activate the LIBERO environment from the RLinf repository.

```bash
export RLINF_PATH=/path/to/RLinf
export RLINF_HUB_PATH=/path/to/RLinf-Hub

cd "$RLINF_PATH"
bash requirements/install.sh embodied --env libero
source .venv/bin/activate
```

### 2. Install the Cosmos Policy dependencies

Return to the RLinf-Hub root, add both the RLinf source tree and the Hub module to `PYTHONPATH`, and install the project requirements.

```bash
cd "$RLINF_HUB_PATH"
export COSMOS_POLICY_HUB_DIR="$PWD/models/cosmos_policy"
export PYTHONPATH="$RLINF_PATH:$COSMOS_POLICY_HUB_DIR${PYTHONPATH:+:$PYTHONPATH}"

uv --config-file models/cosmos_policy/uv.toml pip install \
  -r models/cosmos_policy/requirements.txt
```

The dependencies are installed into the active RLinf virtual environment. `requirements.txt` installs the official Cosmos Policy package at a fixed commit and the additional runtime dependencies. `constraints.txt` constrains PyTorch, NumPy 1.x, and the protobuf range required by Ray.

`uv.toml` builds the FlashAttention and Transformer Engine PyTorch extensions against the PyTorch installed in the active environment and uses four parallel compilation jobs. Transformer Engine 2.17.0 declares a CUDA 13 core dependency for its PyTorch extension; this configuration selects the corresponding core for a CUDA 12 build.

Compilation requires the CUDA 12.8 toolkit, `nvcc`, and a C++ compiler. LIBERO simulation uses MuJoCo EGL, so the container must also be able to load the NVIDIA graphics driver libraries. Create the NVIDIA container with `--gpus all` and `NVIDIA_DRIVER_CAPABILITIES=all` so NVIDIA Container Toolkit mounts the host driver libraries.

## Prepare model assets

Evaluation uses the assets below from the [Hugging Face model repository](https://huggingface.co/nvidia/Cosmos-Policy-LIBERO-Predict2-2B) by default. For local inference, keep all three files from the same revision in one directory.

| File | Purpose |
|---|---|
| `Cosmos-Policy-LIBERO-Predict2-2B.pt` | Cosmos Policy model weights |
| `libero_dataset_statistics.json` | Proprio normalization and action denormalization statistics |
| `libero_t5_embeddings.pkl` | Precomputed T5 embeddings for LIBERO task instructions |

Download the verified revision from the active environment.

```bash
COSMOS_POLICY_ASSETS_DIR="$RLINF_HUB_PATH/outputs/Cosmos-Policy-LIBERO-Predict2-2B"
hf download nvidia/Cosmos-Policy-LIBERO-Predict2-2B \
  --revision cb689ec0e3347c13667d70a78a3447388f5c3bb8 \
  --local-dir "$COSMOS_POLICY_ASSETS_DIR"
```

If you already have the files, set `COSMOS_POLICY_ASSETS_DIR` to their absolute directory path. The upstream loader also uses the Hugging Face cache for components such as the video tokenizer.

## Register with RLinf

Export the extension module name in the current environment.

```bash
export RLINF_EXT_MODULE=cosmos_policy
```

`RLINF_EXT_MODULE` makes every Ray worker import the module and call `register()`. The evaluation YAML additionally configures a Hydra callback so the main process registers the model before entering RLinf's `validate_cfg()`.

```yaml
hydra:
  callbacks:
    register_cosmos_policy:
      _target_: cosmos_policy.RegisterCosmosPolicy
```

`register()` is idempotent. A standalone registration check applies to the Python process that runs it. The Hydra callback registers the model in the evaluation process.

Run the following command to check model registration in the current environment.

```bash
python -c 'import cosmos_policy; cosmos_policy.register(); from rlinf.config import SupportedModel; print(SupportedModel.get("cosmos_policy").value)'
```

Expected output:

```text
cosmos_policy
```

## Configuration and execution

### Model configuration

The [model configuration](configs/cosmos_policy.yaml) defines the checkpoint paths, camera inputs, normalization options, and sampling parameters.

| Option | Meaning |
|---|---|
| `model_path` | Local checkpoint path or Hugging Face repository ID; mapped to the upstream `ckpt_path` |
| `config_name` | Registered upstream experiment name; mapped to the upstream `config` |
| `config_file` | Upstream configuration module used by the loader |
| `suite` | Observation and sampling layout; currently supports `libero` |
| `dataset_stats_path` | Normalization statistics matching the checkpoint |
| `t5_text_embeddings_path` | Task-instruction text cache |
| `chunk_size` / `action_dim` | Number of actions and control dimensions per action, 16 / 7 by default |
| `num_action_chunks` | Number of actions RLinf executes per step, 16 by default |
| `num_denoising_steps_action` | Number of action-denoising steps, 5 by default |
| `seed` / `randomize_seed` | Random seed and randomize option for the official sampler |

`config_name: cosmos_predict2_2b_480p_libero__inference_only` is the registered upstream experiment name. `config_file: cosmos_policy/config/config.py` is the module path required by the upstream loader.

`seed`, `randomize_seed`, and `num_denoising_steps_action` are passed to the official sampler only when they are present in the configuration; omitted values use the function defaults. Camera and normalization options are provided explicitly in the model YAML and must match the checkpoint's input layout.

The official LIBERO experiment uses BF16 inference. The adapter validates `precision: bf16` and follows the upstream precision and autocast settings. It returns CPU FP32 action chunks to RLinf.

### LIBERO 10 evaluation configuration

The [LIBERO 10 evaluation configuration](configs/libero_10_cosmos_policy_eval.yaml) loads the LIBERO environment from RLinf and places the Hub model configuration under `rollout.model`. It uses the Hugging Face paths from the model configuration by default.

### Start evaluation

After activating the environment and setting the repository paths, run the standard Bash evaluation script from the RLinf root.

```bash
source "$RLINF_PATH/.venv/bin/activate"
export COSMOS_POLICY_HUB_DIR="$RLINF_HUB_PATH/models/cosmos_policy"
export PYTHONPATH="$RLINF_PATH:$COSMOS_POLICY_HUB_DIR${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=cosmos_policy

cd "$RLINF_PATH"
bash evaluations/run_eval.sh \
  libero_10_cosmos_policy_eval \
  --config-path "$COSMOS_POLICY_HUB_DIR/configs"
```

## Inputs, normalization, and action output

The RLinf rollout worker passes observations to the adapter in the following format.

| RLinf input | Shape | Cosmos Policy input |
|---|---|---|
| `main_images` | `[B,H,W,3]` or `[B,3,H,W]` | `primary_image` |
| `wrist_images` | `[B,H,W,3]` or `[B,3,H,W]` | `wrist_image` |
| `states` | `[B,8]` | 9-dimensional `proprio` |
| `task_descriptions` | List of B strings | A single task instruction |

RLinf orders the state as position 3, axis-angle 3, and gripper joint positions 2. The adapter converts the axis-angle rotation to a quaternion and reorders the result as gripper 2, position 3, and quaternion xyzw 4.

The standard RLinf LIBERO environment rotates camera images by 180 degrees. The adapter uses `flip_images` to restore the orientation expected by the official model and converts the images to contiguous HWC `uint8` NumPy arrays. Floating-point images are scaled from `[0,1]` when their maximum value does not exceed 1; other floating-point images are treated as `[0,255]`.

The official sampler performs JPEG compression, resizing, the center crop corresponding to training augmentation, proprio normalization, and action denormalization. The model output is converted directly to contiguous CPU FP32 `[B,16,7]` actions, with shape and finite-value checks.

Each rollout worker calls the official sampler per environment in observation order. RLinf executes the action chunks and collects the next batch of observations.

## Verification

### Offline CPU tests

Run the interface tests from the RLinf-Hub root.

```bash
source "$RLINF_PATH/.venv/bin/activate"
cd "$RLINF_HUB_PATH"
export PYTHONPATH="$RLINF_PATH:$PWD/models/cosmos_policy${PYTHONPATH:+:$PYTHONPATH}"

python -m pytest -q models/cosmos_policy/tests/test_cosmos_policy.py
```

The tests cover registration and configuration composition, upstream argument forwarding, observation conversion, action validation, batch ordering, and model parameter management. The tests mock upstream weight loading and sampling and run on CPU. All 51 tests passed. The standalone registration check returned `cosmos_policy`.

### Ray smoke test with official weights

From the Hub root, run the script in the same environment. It starts two Ray workers by default, each using one visible GPU.

```bash
python models/cosmos_policy/tests/ray_smoke.py
```

The script reads `configs/cosmos_policy.yaml` by default. To use local assets, copy this model YAML, set local paths for `model_path`, `dataset_stats_path`, and `t5_text_embeddings_path`, and point `COSMOS_POLICY_CONFIG` to the copy. Use `COSMOS_POLICY_RAY_WORKERS` to set the worker count.

The default task instruction is `put both the alphabet soup and the tomato sauce in the basket`. Use `COSMOS_POLICY_SMOKE_TASK` to select another instruction in the T5 cache. The script prints `RAY_SMOKE_OK` when the test passes.

Both workers passed with the pinned official weights on two NVIDIA A100-SXM4 80 GB GPUs and returned CPU FP32 action chunks of shape `[1, 16, 7]`. The table reports single-inference latency after warmup and peak GPU memory allocated by PyTorch.

| Ray worker | Single-chunk inference latency | Peak allocated GPU memory |
|---|---:|---:|
| 0 | 404.63 ms | 7727.27 MiB |
| 1 | 403.90 ms | 7727.27 MiB |

### LIBERO 10 closed-loop evaluation

After installation and model download, run the following command in the same Bash shell. Set `COSMOS_POLICY_ASSETS_DIR` to the directory containing the checkpoint, normalization statistics, and T5 cache. Use `CUDA_VISIBLE_DEVICES` to select the GPUs assigned to you. The command passes the three local paths under `rollout.model` to RLinf's standard evaluator.

```bash
(
  set -e
  : "${COSMOS_POLICY_ASSETS_DIR:?Set COSMOS_POLICY_ASSETS_DIR to the absolute model directory}"
  source "$RLINF_PATH/.venv/bin/activate"
  export COSMOS_POLICY_HUB_DIR="$RLINF_HUB_PATH/models/cosmos_policy"
  export PYTHONPATH="$RLINF_PATH:$COSMOS_POLICY_HUB_DIR${PYTHONPATH:+:$PYTHONPATH}"
  export RLINF_EXT_MODULE=cosmos_policy
  export EMBODIED_PATH="$RLINF_PATH/examples/embodiment"
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_TYPE=standard
  export RAY_ADDRESS=local

  cd "$RLINF_PATH"
  python evaluations/eval_embodied_agent.py \
    --config-path "$COSMOS_POLICY_HUB_DIR/configs" \
    --config-name libero_10_cosmos_policy_eval \
    "rollout.model.model_path=$COSMOS_POLICY_ASSETS_DIR/Cosmos-Policy-LIBERO-Predict2-2B.pt" \
    "rollout.model.dataset_stats_path=$COSMOS_POLICY_ASSETS_DIR/libero_dataset_statistics.json" \
    "rollout.model.t5_text_embeddings_path=$COSMOS_POLICY_ASSETS_DIR/libero_t5_embeddings.pkl"
)
```

The evaluation used the pinned official weights on eight NVIDIA A100-SXM4 80 GB GPUs, with 48 parallel environments and 10 rollout epochs. Each trajectory recorded 528 steps. RLinf reported the following metrics in the terminal and TensorBoard.

| Metric | Result |
|---|---:|
| Trajectories (`num_trajectories`) | 480 |
| Succeeded at least once during the trajectory (`success_once`) | 97.29% (467 / 480) |
| Succeeded on the final step (`success_at_end`) | 82.92% (398 / 480) |

### Single-task LIBERO parity

After installation and model asset preparation, activate the RLinf virtual environment in Bash and set `RLINF_PATH` and `RLINF_HUB_PATH`. This command reuses the downloaded model assets. If they are stored elsewhere, set `COSMOS_POLICY_ASSETS_DIR` to that absolute directory. Assign one NVIDIA GPU and set `CUDA_VISIBLE_DEVICES` to its numeric index, for example `export CUDA_VISIBLE_DEVICES=0` if GPU 0 is assigned to you. If the scheduler supplies UUIDs or multiple GPUs, use `nvidia-smi --query-gpu=index,uuid --format=csv` to find the numeric index of one GPU in your allocation. This recipe launches one rollout and one environment worker on that GPU.

This profile selects LIBERO Spatial task 0, reset state 0, and 10 settling steps. The first Python command resets the native and RLinf environments independently to the same fixed initial state. It compares their observations and first action chunks after settling, checks that RLinf passes that chunk of 7-D actions to LIBERO unchanged, and runs an upstream native episode. The second Python command runs one episode through RLinf’s standard evaluation entry point.

```bash
(
  set -e
  if [[ ! "${CUDA_VISIBLE_DEVICES:-}" =~ ^[0-9]+$ ]]; then
    printf '%s\n' 'Set CUDA_VISIBLE_DEVICES to one assigned GPU index.' >&2
    exit 1
  fi
  export CUDA_VISIBLE_DEVICES
  cd "$RLINF_HUB_PATH"
  export COSMOS_POLICY_HUB_DIR="$RLINF_HUB_PATH/models/cosmos_policy"
  export PYTHONPATH="$RLINF_PATH:$COSMOS_POLICY_HUB_DIR${PYTHONPATH:+:$PYTHONPATH}"
  export EMBODIED_PATH="$RLINF_PATH/examples/embodiment"
  export RLINF_EXT_MODULE=cosmos_policy DETERMINISTIC=True
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
  export RAY_ADDRESS=local RAY_TMPDIR=/tmp
  export COSMOS_LIBERO_CKPT="${COSMOS_POLICY_ASSETS_DIR:-$RLINF_HUB_PATH/outputs/Cosmos-Policy-LIBERO-Predict2-2B}"
  export COSMOS_PARITY_OUTPUT="$PWD/outputs/cosmos-libero-parity"

  python "$COSMOS_POLICY_HUB_DIR/tests/libero_parity.py" \
    "$COSMOS_LIBERO_CKPT" "$COSMOS_PARITY_OUTPUT"
  python "$RLINF_PATH/evaluations/eval_embodied_agent.py" \
    --config-path "$COSMOS_POLICY_HUB_DIR/configs" \
    --config-name libero_10_cosmos_policy_eval +parity=libero_spatial_task0
)
```

The parity report is written to `native-parity.json` in the output directory. With the official snapshot on one B200, both camera inputs to Cosmos Policy and the first `[1, 16, 7]` action chunk matched exactly after settling. The maximum absolute difference in proprioception was `8.48e-8`.

The native episode first succeeded at action 75. The RLinf run recorded `success_once=1.0` and `episode_len=80` after finishing the last 16-action chunk. RLinf reports episode reward as return per step up to first success. Dividing the logged return by that reward (`5.0 / 0.06666667`) therefore implies first success at step 75.

The check covers one task and reset. The local B200 validation used Python 3.10.21, PyTorch 2.7.0+cu128, LIBERO 0.1.1, MuJoCo 3.3.2 and RoboSuite 1.4.0 with the pinned RLinf and Cosmos Policy source.
