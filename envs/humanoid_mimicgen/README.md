# HumanoidMimicGen G1 Push Button

[English](README.md) | [简体中文](README.zh-CN.md)

Replay one recorded G1 `LMPushButton` episode in the native [HumanoidMimicGen](https://github.com/NVlabs/humanoidmimicgen) simulator and compare it with one CPU worker managed by RLinf 0.3.0. The native replay diverges from the saved trajectory. Training and GPU simulation are untested.

## Install

Install Python 3.12, Git, and uv. From the Hub root, create a virtual environment and install the CPU dependencies. Use the installed `hf` command to download the episode and metadata from the [public replay dataset](https://huggingface.co/datasets/linkenv/humanoidmimicgen-g1-nine-task-action-replay).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
uv pip install --torch-backend cpu rlinf==0.3.0 -r envs/humanoid_mimicgen/requirements.txt
hf download linkenv/humanoidmimicgen-g1-nine-task-action-replay \
  --repo-type dataset --revision 64f43f1b72901dabec2c504fd608357529a7d631 \
  --include 'datasets/02_push_button/meta/*' --include 'datasets/02_push_button/data/*/*' \
  --local-dir "$PWD/hmg-replay"
```

## Run

On Linux, keep `.venv` active at the Hub root. The `humanoidmimicgen` dependency in `requirements.txt` installs MuJoCo 3.2.6. Rendering is disabled, but the default EGL backend still needs the system EGL libraries. On a headless host with OSMesa installed and no EGL, run `export MUJOCO_GL=osmesa` first.

The `dataset=...` override sets the dataset directory in the [Hydra config](configs/pushbutton_replay.yaml). The script launches one local RLinf worker. Both environments replay the same low-level actions from `episode_000000`.

```bash
export RAY_ADDRESS=local RAY_TMPDIR=/tmp
export MUJOCO_GL="${MUJOCO_GL:-egl}" OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/envs/humanoid_mimicgen${PYTHONPATH:+:$PYTHONPATH}"
CUDA_VISIBLE_DEVICES="" python -m humanoid_mimicgen_hub.replay dataset="$PWD/hmg-replay/datasets/02_push_button"
```

Here is the JSON summary from the tested episode. Step indices start at zero.

```json
{
  "steps": 1249,
  "native_worker_max_abs": 0.0,
  "native_recorded_max_abs": 1.488040535562488,
  "native_recorded_first_over_1e_5": 338,
  "reward_terminated_truncated_success": "exact",
  "first_success_step_zero_based": 360,
  "success_steps": 20,
  "final_success": false
}
```

The worker matched the native states at every step (`native_worker_max_abs=0.0`), with exact rewards, termination, truncation and success flags. The task succeeded on 20 steps in total and was unsuccessful on the final step. The maximum absolute state component difference between native replay and the saved trajectory first exceeded the upstream replay script’s tolerance of `1e-5` at step 338.

## Verification

With `.venv` active at the Hub root, check Hydra configuration, recorded actions, task validation, replay comparisons and cleanup. The offline tests require no simulator assets or running Ray cluster.

```bash
uv pip install pytest
PYTHONPATH="$PWD/envs/humanoid_mimicgen${PYTHONPATH:+:$PYTHONPATH}" \
  python -m pytest -q envs/humanoid_mimicgen/tests
```

Expected result: `20 passed`.
