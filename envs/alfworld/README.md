# ALFWorld text episodes on RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

Run an [ALFWorld](https://github.com/alfworld/alfworld) household task on one RLinf CPU worker. Use the worker to send one command per turn, or run the CLI to replay a reference solution. This example covers TextWorld evaluation only, without training or 3D rendering.

## Installation

Start at the RLinf-Hub root in a Linux [RLinf environment](https://github.com/RLinf/RLinf/tree/4927f14a6682a0201ce744c9a1a980ba992b6f1c). We tested commit `4927f14` with Python 3.10, Ray 2.60.1, ALFWorld 0.4.2 and TextWorld 1.8.0. Have a C++ compiler, CMake, Make, curl and unzip available. If your temporary directory is on a network filesystem, point `TMPDIR` to local storage (for example, `export TMPDIR="$(mktemp -d /tmp/alfworld.XXXXXX)"`) so the planner can load and remove its temporary shared library.

Install the text dependencies and extract the two validation splits from the official game archive. The `2.1.3` archive uses the directory name `json_2.1.1`.

```bash
python -m pip install -r envs/alfworld/requirements.txt
export ALFWORLD_DATA="${ALFWORLD_DATA:-$HOME/.cache/alfworld}"
mkdir -p "$ALFWORLD_DATA"
curl -fL https://github.com/alfworld/alfworld/releases/download/0.4.2/json_2.1.3_tw-pddl.zip -o "$ALFWORLD_DATA/textworld.zip"
unzip -qo "$ALFWORLD_DATA/textworld.zip" 'json_2.1.1/valid_seen/*/game.tw-pddl' 'json_2.1.1/valid_unseen/*/game.tw-pddl' -d "$ALFWORLD_DATA"
```

## Usage

If you installed the games in a custom directory, set `ALFWORLD_DATA` to that directory in each new shell.

Run the default game, replay it with a two-step limit, then try a task from `valid_unseen`. The driver and worker need access to the same files.

```bash
export ALFWORLD_DATA="${ALFWORLD_DATA:-$HOME/.cache/alfworld}"
export PYTHONPATH="$PWD/envs/alfworld${PYTHONPATH:+:$PYTHONPATH}"
python -m alfworld_hub.replay
python -m alfworld_hub.replay max_steps=2
python -m alfworld_hub.replay game="$ALFWORLD_DATA/json_2.1.1/valid_unseen/pick_and_place_simple-SoapBottle-None-Toilet-424/trial_T20190907_004404_604165/game.tw-pddl"
```

The default and `valid_unseen` replays finish in four steps with reward 1 and `won=true`. The `max_steps=2` replay stops at step 2 with reward 0, `truncated=true` and `won=false`. These runs check replay correctness.

[replay.yaml](configs/replay.yaml) selects one `game.tw-pddl` and sets a 50-step limit. Only the replay driver uses the game's `walkthrough` to choose commands.

For your own agent, call [ALFWorldWorker](alfworld_hub/worker.py) directly. `reset()` returns the initial `feedback` and `admissible_commands`. Each `step(command)` returns `(observation, score, terminated, truncated, info)`. Check `info["won"]` for success. Reset after either end flag and call `close()` when finished.

## Verification and results

Run the offline checks first. For `ALFWORLD_LIVE=1`, set `ALFWORLD_DATA` to the directory containing `json_2.1.1`.

```bash
export ALFWORLD_DATA="${ALFWORLD_DATA:-$HOME/.cache/alfworld}"
PYTHONPATH="$PWD/envs/alfworld" python -m pytest -q envs/alfworld/tests
ALFWORLD_LIVE=1 PYTHONPATH="$PWD/envs/alfworld" python -m pytest -q envs/alfworld/tests
```

The offline run passes four tests and skips one. The live run passes all five.
