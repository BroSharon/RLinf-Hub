# VLA-MOPD（RLinf 接入）

[English](README.md) | [简体中文](README.zh-CN.md)

本目录在 RLinf 内置的 OpenPI PyTorch 后端与异构多环境训练管线（`env.train.envs`）上实现了多任务视觉-语言-动作策略在线蒸馏算法 [VLA-MOPD（arXiv:2611.12286）](https://arxiv.org/abs/2611.12286)。训练时，学生在环境里在线采样，算法在每个 flow-ODE 步对齐学生与对应冻结专家教师（或用于在线保持的冻结基础 SFT 参考策略）的转移均值，将多套专家能力合并进单个 Pi0.5 学生策略。

## 支持范围

- **RLinf 版本**：`main`（`e33a868eb`）配合核心 PR [RLinf/RLinf#2079](https://github.com/RLinf/RLinf/pull/2079)（提交时处于待合入状态，为 OpenPI 新增 `lora_target_scope: llm` 与 `merge_lora_for_eval`，关联追踪见 [RLinf/RLinf#1943](https://github.com/RLinf/RLinf/issues/1943)）。在未合入 `#2079` 的 `main`（`e33a868eb`）上，可通过下方命令行覆盖参数运行全参数或仅动作专家蒸馏。
- **上游项目**：[VLA-MOPD](https://github.com/yxuan1234/VLA-MOPD)（[arXiv:2611.12286](https://arxiv.org/abs/2611.12286)）；公开 LIBERO 权重集合见 [yxuan1234/vla-mopd-libero-models](https://huggingface.co/collections/yxuan1234/vla-mopd-libero-models-6aef8082e68b1425f09b28cc)（`yxuan1234/Pi05-LIBERO-OPD-Student-gs500`，revision `282d6ce8dd9c1ce34ea2bfe06fb88a40cee52cdf`）
- **支持能力**：LIBERO 四套件多教师 flow-ODE 步均值蒸馏（`spatial`、`object`、`goal`、`libero_10`）、以冻结基础 SFT 作为参考教师的保持训练（`spatial` 专家 + `object` 参考 SFT）、可选失败轨迹过滤（`opd_failed_episodes_only`）以及 LIBERO 评测配置
- **使用限制**：基于 `EmbodiedVLAMOPDFSDPPolicy` 支持 OpenPI PyTorch（`Pi0` / `Pi0.5`）流匹配策略；其他 VLA 骨干网络以及论文中的 RoboTwin 与真机实验不在本目录范围内

## 目录结构

```text
algorithms/vla_mopd/
├── README.md
├── README.zh-CN.md
├── requirements.txt
├── configs/
│   ├── libero_four_suite_vla_mopd_pi05.yaml
│   ├── libero_spatial_object_retention_vla_mopd_pi05.yaml
│   └── eval_libero_vla_mopd_pi05.yaml
├── vla_mopd/
│   ├── __init__.py
│   ├── loss.py
│   ├── worker.py
│   └── train.py
└── tests/
    └── test_vla_mopd.py
```

## 安装

先安装 RLinf 的具身 OpenPI 与 LIBERO 环境。使用官方 RLinf Docker 镜像时可跳过 `install.sh`；源码安装则在 RLinf 仓库根目录（`<rlinf-repo>`）运行：

```bash
bash requirements/install.sh embodied --model openpi --env libero
```

在 [RLinf/RLinf#2079](https://github.com/RLinf/RLinf/pull/2079) 合入 `RLinf/RLinf:main` 之前，如需使用默认的 `lora_target_scope: llm` 训练配置与 `merge_lora_for_eval` 评测合并功能，请在 `<rlinf-repo>` 目录检出该 PR：

```bash
git fetch origin pull/2079/head:pr-2079 && git checkout pr-2079
```

随后在 RLinf-Hub 根目录安装本项目额外依赖：

```bash
python -m pip install -r algorithms/vla_mopd/requirements.txt
```

在 RLinf-Hub 根目录下载基础 Pi0.5 SFT 权重与两个 LIBERO 专家教师权重（或替换为自训练权重目录）：

```bash
hf download RLinf/RLinf-Pi05-LIBERO-SFT --local-dir ./checkpoints/RLinf-Pi05-LIBERO-SFT
hf download yxuan1234/Pi05-LIBERO-SOG-Teacher --local-dir ./checkpoints/Pi05-LIBERO-SOG-Teacher
hf download yxuan1234/Pi05-LIBERO10-Teacher --local-dir ./checkpoints/Pi05-LIBERO10-Teacher
```

## 使用方式

在 RLinf-Hub 根目录设置扩展模块与权重路径环境变量，使驱动进程和每个 Ray worker 自动注册 `adv_type=vla_mopd` 与 `loss_type=vla_mopd`：

```bash
export PYTHONPATH="$PWD/algorithms/vla_mopd${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=vla_mopd
export PI05_SFT_MODEL_DIR="$PWD/checkpoints/RLinf-Pi05-LIBERO-SFT"
export PI05_SOG_TEACHER_DIR="$PWD/checkpoints/Pi05-LIBERO-SOG-Teacher"
export PI05_LIBERO10_TEACHER_DIR="$PWD/checkpoints/Pi05-LIBERO10-Teacher"
```

在 RLinf-Hub 根目录启动 8 卡 LIBERO 四套件多教师蒸馏（4 卡机器可通过环境变量 `VLA_MOPD_GPU_PLACEMENT=0-3` 指定卡号）：

```bash
python -m vla_mopd.train
```

若在未合入 [RLinf/RLinf#2079](https://github.com/RLinf/RLinf/pull/2079) 的纯 `RLinf main`（`e33a868eb`）上运行，可通过 Hydra 命令行参数关闭语言骨干 LoRA（追加 `actor.model.openpi.train_expert_only=True` 可仅训练动作专家）：

```bash
python -m vla_mopd.train \
  actor.model.is_lora=False \
  actor.model.lora_target_scope=null
```

在 RLinf-Hub 根目录启动以冻结基础 SFT 作为参考教师的保持训练（`spatial` 路由至 `teacher_sog`，`object` 路由至冻结的 `reference_base_sft`）：

```bash
python -m vla_mopd.train --config-name libero_spatial_object_retention_vla_mopd_pi05
```

训练过程中，RLinf 会向标准输出和 `runner.logger.log_path` 下的 TensorBoard 记录 `train/actor/opd_loss`、`train/actor/opd_reverse_kl`、各教师分项损失（`train/actor/opd_teacher_<name>_loss`）以及各套件采样成功率，并按 `runner.save_interval` 周期保存学生权重。

主要配置项：

- `algorithm.opd_teachers`：冻结 OpenPI 教师权重列表，每项包含 `name`、`model_path` 以及可选的 `norm_stats_path`。
- `algorithm.opd_teacher_routing`：从 `env.train.envs` 各子套件名到教师 `name` 的路由映射。
- `actor.model.lora_target_scope: "llm"` 搭配 `actor.model.openpi.train_expert_only: False`：对 PaliGemma 语言骨干注意力层挂载 LoRA，同时全参数训练动作专家（依赖 [RLinf/RLinf#2079](https://github.com/RLinf/RLinf/pull/2079)）。
- `algorithm.opd_timestep_fraction`：参与蒸馏的 flow-ODE 步比例，取值范围 `(0, 1]`（默认 `1.0`）。

在 RLinf-Hub 根目录使用 RLinf 标准评测脚本（`<rlinf-repo>/evaluations/eval_embodied_agent.py`）评测蒸馏后的学生权重，其中 `<rlinf-repo>` 为 RLinf 仓库路径，`<ckpt-path>` 为保存的 actor `full_weights.pt` 路径。公开的 `yxuan1234/Pi05-LIBERO-OPD-Student-gs500` 权重保存了未合并的语言骨干 LoRA 参数（`actor/model_state_dict/full_weights.pt`），评测时需保留下方三项 LoRA 参数（若评测 `is_lora=False` 训练的全参数权重则省去这三项）：

```bash
python <rlinf-repo>/evaluations/eval_embodied_agent.py \
  --config-path "$PWD/algorithms/vla_mopd/configs" \
  --config-name eval_libero_vla_mopd_pi05 \
  env.eval.task_suite_name=libero_10 \
  env.eval.max_episode_steps=512 \
  env.eval.max_steps_per_rollout_epoch=512 \
  rollout.model.is_lora=True \
  rollout.model.lora_target_scope=llm \
  rollout.model.merge_lora_for_eval=True \
  runner.ckpt_path=<ckpt-path>
```

评测结束后，终端会输出当前套件的成功率指标（如 `eval/success_once`），日志保存在 `runner.logger.log_path`。

## 验证与结果

### 离线 CPU 契约测试

在 RLinf-Hub 根目录运行离线 CPU 契约测试（需安装 `rlinf` 与 `peft`，无需 GPU 或下载权重）：

```bash
PYTHONPATH="$PWD/algorithms/vla_mopd" pytest -q algorithms/vla_mopd/tests
```

预期结果：所有离线用例以退出码 `0` 通过（输出 `N passed`），覆盖以下行为：

- `RLINF_EXT_MODULE=vla_mopd` 幂等注册 `adv_type=vla_mopd` 与 `loss_type=vla_mopd`，不修改 RLinf 内置算法，且导入时不提前拉入 FSDP actor 依赖。
- 四套件合并训练、参考教师保持训练及评测 Hydra 配置组合，以及 4 卡与 8 卡下的多环境布局校验。
- flow-ODE 步均值计算与 RLinf `flow_ode` 采样器一致，损失与梯度对齐标量参考实现，掩码行零梯度、边界参数校验及 `chunk_level` 奖励下的失败轨迹过滤工作正常。
- 小型 Pi0.5 策略上验证前缀缓存复用的教师目标一致性，以及含尾部填充、无偏损失统计和同权重零损失不动点的完整 CPU 多教师训练步。

### 论文参考基准结果（8 卡 LIBERO）

离线 CPU 验证环境未重跑多卡训练或 500 局 LIBERO 评测。下表列出论文 [arXiv:2611.12286](https://arxiv.org/abs/2611.12286) 使用公开 Hugging Face 权重测得的参考指标（`Pi0.5`，每套件 500 局）：

| 策略 | LIBERO-Spatial | LIBERO-Object | LIBERO-Goal | LIBERO-10 | 四套件均值 |
|---|---|---|---|---|---|
| 基础 SFT（`RLinf/RLinf-Pi05-LIBERO-SFT`） | 97.6% | 97.8% | 95.8% | 88.2% | 94.85% |
| 教师 1（`yxuan1234/Pi05-LIBERO-SOG-Teacher`） | 99.6% | 99.4% | 98.4% | 62.6% | 90.00% |
| 教师 2（`yxuan1234/Pi05-LIBERO10-Teacher`） | 91.6% | 92.0% | 85.4% | 99.6% | 92.15% |
| VLA-MOPD 学生（`yxuan1234/Pi05-LIBERO-OPD-Student-gs500`） | 99.4% | 99.0% | 98.0% | 99.0% | **98.85%** |
