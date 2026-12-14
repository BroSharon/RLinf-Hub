# VLABench flower insertion

[English](README.md) | [简体中文](README.zh-CN.md)

Replay Franka joint controls for the [VLABench](https://github.com/OpenMOSS/VLABench) `insert_flower` task on a single RLinf worker. The robot must select a flower from a language instruction and place it in a vase. Each action chunk returns one camera image, seven joint positions, and the instruction. Each transition records the scalar reward, task progress, and whether the episode terminated or was truncated. The bundled trajectory demonstrates success in episode 0. Online policy inference, multi-worker rollouts, and RL training are outside the scope of this example.

## Installation

Start in the RLinf-Hub repository root with a Linux RLinf environment (tested at commit `28dea4ba95a40111eb9e2c227d86fb63d329d083`). Use a working EGL renderer (on Ubuntu, `libegl1` and the driver's EGL implementation). For headless CPU rendering, install `libosmesa6` and set `export MUJOCO_GL=osmesa` before the commands below. Set `VLABENCH_DEPS_DIR` to choose a different location for the external repositories and assets.

```bash
python -m pip install -r envs/vlabench/requirements.txt
deps_dir="${VLABENCH_DEPS_DIR:-$HOME/.local/share/vlabench}"
mkdir -p "$deps_dir"
git clone https://github.com/OpenMOSS/VLABench.git "$deps_dir/VLABench"
git -C "$deps_dir/VLABench" checkout cf588fe60c0c7282174fe979f5913170cfe69017
git clone https://github.com/motion-planning/rrt-algorithms.git "$deps_dir/rrt-algorithms"
git -C "$deps_dir/rrt-algorithms" checkout 14e47963780affe3ff3bb9fc33a4b14e1a733e85
export PYTHONPATH="$PWD/envs/vlabench:$deps_dir/VLABench:$deps_dir/rrt-algorithms:${PYTHONPATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
python "$deps_dir/VLABench/scripts/download_assets.py"
```

The upstream downloader installs object and scene assets in the VLABench checkout. RLinf starts Ray locally if it finds no running cluster. If you connect to an existing Ray cluster, its workers need the same Python environment, paths, and renderer settings as the driver.

## Usage

Run the replay and the live verification commands below in a shell with the `PYTHONPATH` and `MUJOCO_GL` values exported during installation.

```bash
python -m vlabench_hub.replay
python -m vlabench_hub.replay episode=1 max_steps=2
```

The defaults are in [flower.yaml](configs/flower.yaml). Select the public track and episode with `track` and `episode`. Set `seed` for the reset, `camera` and `size` for the square RGB frame, `chunk_size` for the number of controls sent at once, and `max_steps` for the episode horizon. To supply a different trace, set `actions=<path/to/controls.csv>`. Each row holds seven joint targets in radians and two finger positions in meters.

With MuJoCo 3.2.2, the default trace replays the native expert's approach and grasp with an adjusted release. The progress reaches 0.5 after grasping the rose and 1.0 when it is inside the vase. The native scalar reward stays at zero. The final printed record is `{"step": 181, "reward": 0.0, "progress": 1.0, "terminated": true, "truncated": false}`.

The second command prints the task instruction, then the JSON record `{"step": 2, "reward": 0.0, "progress": 0.0, "terminated": false, "truncated": true}`. The first chunk of 16 controls ends after two steps. `step_chunk` returns the observation at step 2 together with both transitions.

## Verification

The default tests check the config, trace, and episode input contract on CPU. They require NumPy, OmegaConf, and pytest and run without a simulator installation or assets.

```bash
PYTHONPATH="$PWD/envs/vlabench" python -m pytest -q envs/vlabench/tests
```

After installation, run the same controls against a fresh native simulation. `VLABENCH_TEST_NATIVE=1` tests the local adapter. `VLABENCH_TEST_WORKER=1` sends the controls through an RLinf worker over Ray RPC. Both modes need the upstream assets and a renderer. They compare instructions, chunk-boundary pixels and joint positions, and every control's reward, progress, termination, and truncation.

```bash
VLABENCH_TEST_NATIVE=1 python -m pytest -q envs/vlabench/tests
VLABENCH_TEST_WORKER=1 python -m pytest -q envs/vlabench/tests
```
