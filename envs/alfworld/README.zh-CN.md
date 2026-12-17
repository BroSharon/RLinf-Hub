# 用 RLinf 运行 ALFWorld 文字任务

[English](README.md) | [简体中文](README.zh-CN.md)

用单个 RLinf CPU worker 运行 [ALFWorld](https://github.com/alfworld/alfworld) 家务任务。智能体可以逐轮发送文字指令，命令行示例则回放游戏自带的参考解法。示例仅覆盖 TextWorld 文字环境的评测，不含策略训练和视觉仿真。

## 安装

在 Linux 上准备好 [RLinf 环境](https://github.com/RLinf/RLinf/tree/4927f14a6682a0201ce744c9a1a980ba992b6f1c)，从 RLinf-Hub 仓库根目录执行下列命令。验证环境使用 RLinf 提交 `4927f14`、Python 3.10、Ray 2.60.1、ALFWorld 0.4.2 和 TextWorld 1.8.0。请备好 C++ 编译器、CMake、Make、curl 和 unzip。如果临时目录位于网络文件系统上，请把 `TMPDIR` 指向节点本地目录，例如 `export TMPDIR="$(mktemp -d /tmp/alfworld.XXXXXX)"`，方便规划器加载和清理动态库。

安装文字环境依赖，从官方压缩包解压两个验证集。版本 `2.1.3` 的压缩包沿用目录名 `json_2.1.1`。

```bash
python -m pip install -r envs/alfworld/requirements.txt
export ALFWORLD_DATA="${ALFWORLD_DATA:-$HOME/.cache/alfworld}"
mkdir -p "$ALFWORLD_DATA"
curl -fL https://github.com/alfworld/alfworld/releases/download/0.4.2/json_2.1.3_tw-pddl.zip -o "$ALFWORLD_DATA/textworld.zip"
unzip -qo "$ALFWORLD_DATA/textworld.zip" 'json_2.1.1/valid_seen/*/game.tw-pddl' 'json_2.1.1/valid_unseen/*/game.tw-pddl' -d "$ALFWORLD_DATA"
```

## 使用

如果安装时自定义了数据目录，请在新终端中将 `ALFWORLD_DATA` 设为该目录。

先运行默认任务，再把同一任务限制为两步，最后换到 `valid_unseen` 验证集中的任务。主进程和 worker 需要能访问同一份游戏文件。

```bash
export ALFWORLD_DATA="${ALFWORLD_DATA:-$HOME/.cache/alfworld}"
export PYTHONPATH="$PWD/envs/alfworld${PYTHONPATH:+:$PYTHONPATH}"
python -m alfworld_hub.replay
python -m alfworld_hub.replay max_steps=2
python -m alfworld_hub.replay game="$ALFWORLD_DATA/json_2.1.1/valid_unseen/pick_and_place_simple-SoapBottle-None-Toilet-424/trial_T20190907_004404_604165/game.tw-pddl"
```

默认任务和 `valid_unseen` 任务都在第 4 步完成，奖励为 1，`won=true`。设置 `max_steps=2` 的回放在第 2 步截断，奖励为 0，`truncated=true`，`won=false`。这些结果只验证参考动作回放。

[replay.yaml](configs/replay.yaml) 指定一个 `game.tw-pddl` 文件，默认最多执行 50 步。回放时，主进程读取文件中的参考动作 `walkthrough`。

接入自己的智能体可以直接使用 [ALFWorldWorker](alfworld_hub/worker.py)。调用 `reset()` 取得初始文字反馈 `feedback` 和可用命令 `admissible_commands`。每次调用 `step(command)` 会返回 `(observation, score, terminated, truncated, info)`，依次表示下一步观测、环境得分、终止标记、截断标记和结果字典。用 `info["won"]` 判断任务是否成功。任一结束标记为真后，请先重置再开始下一轮。用完调用 `close()` 释放环境。

## 验证与结果

先运行离线测试。启用 `ALFWORLD_LIVE=1` 前，请将 `ALFWORLD_DATA` 设为包含 `json_2.1.1` 的目录。

```bash
export ALFWORLD_DATA="${ALFWORLD_DATA:-$HOME/.cache/alfworld}"
PYTHONPATH="$PWD/envs/alfworld" python -m pytest -q envs/alfworld/tests
ALFWORLD_LIVE=1 PYTHONPATH="$PWD/envs/alfworld" python -m pytest -q envs/alfworld/tests
```

离线测试通过 4 项，跳过 1 项。启用实际回放后，5 项全部通过。
