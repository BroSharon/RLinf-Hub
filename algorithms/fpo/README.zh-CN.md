# RLinf 上的 Flow Policy Optimization

[English](README.md) | [简体中文](README.zh-CN.md)

本示例在 MuJoCo-Warp HalfCheetah 上用 [Flow Policy Optimization（FPO）](https://flowreinforce.github.io/) 从头训练策略。训练使用 FSDP actor、Hugging Face rollout worker 和 GAE，验证版本为 [RLinf 28dea4ba](https://github.com/RLinf/RLinf/commit/28dea4ba95a40111eb9e2c227d86fb63d329d083)。

新旧策略用相同的噪声和 flow 时间步为同一动作打分。按照作者的 [Gridworld 实现](https://github.com/akanazawa/fpo/tree/main/gridworld)，FPO 先用旧策略的流匹配误差减去新策略的误差，将每组差值裁剪到 `[-3, 3]`，再对各组取平均、求指数，最后按 PPO 的方式裁剪比值。

## 适用范围

本示例使用单卡训练。策略每步读取 17 个状态量，输出一个有界的六维动作（`actor.model.num_action_chunks=1`）。保留 `algorithm.logprob_type=null`，以免提前合并各组分数。策略不估计熵，需保持 `algorithm.entropy_bonus=0`。

训练采样温度为 1.0，确定性评估从零噪声开始。下文的短测验证训练与评估流程。比较收敛表现还需要用多个随机种子做更长时间的训练。

## 安装

首次安装时，从 RLinf-Hub 根目录克隆指定版本的 RLinf。如果同级目录已有这个版本的 `RLinf-fpo-core`，直接跳到下一步。

```bash
git clone https://github.com/RLinf/RLinf.git ../RLinf-fpo-core &&
  git -C ../RLinf-fpo-core checkout --detach 28dea4ba95a40111eb9e2c227d86fb63d329d083
```

每次打开 Bash，先从 Hub 根目录运行以下命令。版本检查通过后，**终端会切换到 `../RLinf-fpo-core`**。后续命令都在该目录下执行，结果写入其中的 `results/`。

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

在 CUDA 主机上首次训练前，安装 RLinf 的 MuJoCo-Warp 环境。[requirements.txt](requirements.txt) 记录了验证版本，训练所需的依赖均由该环境提供。默认安装的是 PyTorch 2.11.0，下文的 A40 短测使用了独立的 PyTorch 2.6.0+cu124 环境。

```bash
bash requirements/install.sh embodied --env mujoco_warp &&
  source .venv/bin/activate
```

在 Linux 上做 CPU 验证时，在同一目录下用 Python 3.10 单独创建环境。只做 CPU 测试可跳过 CUDA 安装。

```bash
python3.10 -m venv .venv-fpo-cpu &&
  source .venv-fpo-cpu/bin/activate &&
  python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 &&
  python -m pip install numpy==1.26.4 scipy==1.15.3 gymnasium==1.4.0 \
    mujoco==3.17.0 mujoco-warp==3.17.0 warp-lang==1.16.0 hydra-core==1.3.2 \
    ray==2.60.1 sortedcontainers huggingface-hub==0.36.2 regex pytest
```

## 运行训练与对照

激活 GPU 环境。`RLINF_EXT_MODULE=rlinf_fpo` 在各个 worker 中注册 `algorithm.loss_type=fpo` 和 `actor.model.model_type=fpo_flow`。启动入口 `rlinf_fpo.train` 还会在 RLinf 校验配置前，在 driver 中完成这两项注册。

可运行下方的完整训练命令，也可直接跳到短测。默认每轮在 32 个环境中各采样 64 步。策略用 8 步欧拉积分生成动作（`actor.model.num_flow_steps`），再用 8 组噪声和 flow 时间步估计比值（`actor.model.num_cfm_samples`）。

```bash
source .venv/bin/activate
python -m rlinf_fpo.train --config-path "$FPO_PROJECT/configs" \
  --config-name mujoco_warp_fpo runner.logger.log_path="$PWD/results"
```

每完成一轮采样就增加 2,048 个训练环境步。第一次更新后，在 TensorBoard 中确认 `train/actor/policy_loss` 和 `train/actor/fpo_ratio` 均为有限值。

以下命令在单卡上依次训练 FPO 和高斯 PPO。每种策略每轮采样 256 个环境步，共训练 3 轮，再各评估 2 个完整回合，每回合 1,000 步。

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

两项训练结束后，可在同一终端启动 TensorBoard。打开终端输出的网址查看结果，按 Ctrl+C 退出。

```bash
tensorboard --logdir "$comparison_dir"
```

## 验证

在 RLinf 目录中保留上述环境变量，激活 CPU 环境并运行测试。

```bash
source .venv-fpo-cpu/bin/activate
python -m pytest -q "$FPO_PROJECT/tests"
```

在 PyTorch 2.8.0 的 CPU 环境下，38 项测试全部通过。测试覆盖配对分数及梯度、掩码、动作边界、driver 和 worker 注册、无效配置、训练和评估模式，以及使用 GAE 和 RLinf 损失注册表的一次参数更新。

### 单卡短测

12 月 8 日的参考实验在单张 NVIDIA A40 上运行，使用 PyTorch 2.6.0+cu124、MuJoCo-Warp 3.17.0 和 Warp 1.16.0。两种策略共用时 5 分 31 秒，平均回报取自两个 1,000 步的回合。日志标量和 checkpoint 权重均为有限值。

| 策略 | 训练环境步数 | Adam 更新次数 | 平均回报 |
|---|---:|---:|---:|
| FPO | 768 | 24 | 99.55 |
| 高斯 PPO | 768 | 24 | −0.68 |

两种策略的环境种子均为 42，打乱 minibatch 均使用 `actor.seed=1234`。各 worker 用自己的随机数生成器初始化权重并采样动作。FPO 有 11,526 个参数，高斯 PPO 有 274,188 个。

### CPU 仿真

激活 CPU 环境并运行单进程 HalfCheetah 对照实验。脚本从[训练配置](configs/mujoco_warp_fpo.yaml)读取模型和优化器参数。模型种子为 1234，环境种子为 42。每种策略各采样 384 个训练步，执行 12 次 AdamW 更新。

```bash
source .venv-fpo-cpu/bin/activate
mkdir -p results &&
  (cd results && python "$FPO_PROJECT/tests/cpu_benchmark.py" --output cpu-comparison.json)
```

每次评估都从编号 10000–10003 的四个初始状态出发，每个回合运行 1,000 步。JSON 文件记录各回合的回报和均值。实测平均回报如下。

| 策略 | 训练前 | 更新 4 次 | 更新 8 次 | 更新 12 次 |
|---|---:|---:|---:|---:|
| FPO | −3.100 | −0.441 | −6.823 | 2.636 |
| 高斯 PPO | −0.460 | −0.497 | −0.563 | −3.509 |
