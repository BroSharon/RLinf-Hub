# VLA-MOPD for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

This integration implements Multi-Task On-Policy Distillation for Vision-Language-Action policies ([VLA-MOPD, arXiv:2611.12286](https://arxiv.org/abs/2611.12286)) on RLinf's vendored OpenPI PyTorch backend and heterogeneous multi-environment training pipeline (`env.train.envs`). It consolidates multiple frozen specialist teachers (or a frozen base SFT reference policy for online retention) into one Pi0.5 student by matching deterministic flow-ODE step means along the student's online rollout chains.

## Supported Scope

- **RLinf version:** `main` (`e33a868eb`) with companion core PR [RLinf/RLinf#2079](https://github.com/RLinf/RLinf/pull/2079) (open at submission; adds OpenPI `lora_target_scope: llm` and `merge_lora_for_eval`, tracked in [RLinf/RLinf#1943](https://github.com/RLinf/RLinf/issues/1943)). Stock `main` (`e33a868eb`) supports full-parameter or action-expert-only distillation via CLI overrides below.
- **Upstream:** [VLA-MOPD](https://github.com/yxuan1234/VLA-MOPD) ([arXiv:2611.12286](https://arxiv.org/abs/2611.12286)); public LIBERO checkpoints in [yxuan1234/vla-mopd-libero-models](https://huggingface.co/collections/yxuan1234/vla-mopd-libero-models-6aef8082e68b1425f09b28cc) (`yxuan1234/Pi05-LIBERO-OPD-Student-gs500`, revision `282d6ce8dd9c1ce34ea2bfe06fb88a40cee52cdf`)
- **Capabilities:** Four-suite LIBERO multi-teacher flow-ODE step-mean distillation (`spatial`, `object`, `goal`, `libero_10`), teacher-as-reference retention (`spatial` specialist + `object` frozen SFT reference), optional failed-episode filtering (`opd_failed_episodes_only`), and LIBERO evaluation configs
- **Limitations:** Supports OpenPI PyTorch (`Pi0` / `Pi0.5`) flow-matching policies via `EmbodiedVLAMOPDFSDPPolicy`; other VLA backbones and the paper's RoboTwin and real-robot benchmarks are outside this folder

## Directory Layout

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

## Install

Install RLinf with the embodied OpenPI and LIBERO environment first. If you use an official RLinf Docker image, skip the `install.sh` step; otherwise run from your RLinf checkout root (`<rlinf-repo>`):

```bash
bash requirements/install.sh embodied --model openpi --env libero
```

To use the default `lora_target_scope: llm` training recipe and `merge_lora_for_eval` evaluation before [RLinf/RLinf#2079](https://github.com/RLinf/RLinf/pull/2079) is merged into `RLinf/RLinf:main`, check out PR `#2079` inside `<rlinf-repo>`:

```bash
git fetch origin pull/2079/head:pr-2079 && git checkout pr-2079
```

Next, from the RLinf-Hub root, install this project's extra dependency:

```bash
python -m pip install -r algorithms/vla_mopd/requirements.txt
```

From the RLinf-Hub root, download the base Pi0.5 SFT checkpoint and specialist LIBERO teachers (or substitute your own checkpoints):

```bash
hf download RLinf/RLinf-Pi05-LIBERO-SFT --local-dir ./checkpoints/RLinf-Pi05-LIBERO-SFT
hf download yxuan1234/Pi05-LIBERO-SOG-Teacher --local-dir ./checkpoints/Pi05-LIBERO-SOG-Teacher
hf download yxuan1234/Pi05-LIBERO10-Teacher --local-dir ./checkpoints/Pi05-LIBERO10-Teacher
```

## Usage

From the RLinf-Hub root, export the extension module and checkpoint paths so RLinf registers `adv_type=vla_mopd` and `loss_type=vla_mopd` in the driver and every Ray worker:

```bash
export PYTHONPATH="$PWD/algorithms/vla_mopd${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=vla_mopd
export PI05_SFT_MODEL_DIR="$PWD/checkpoints/RLinf-Pi05-LIBERO-SFT"
export PI05_SOG_TEACHER_DIR="$PWD/checkpoints/Pi05-LIBERO-SOG-Teacher"
export PI05_LIBERO10_TEACHER_DIR="$PWD/checkpoints/Pi05-LIBERO10-Teacher"
```

From the RLinf-Hub root, launch four-suite LIBERO consolidation across 8 GPUs (set the `VLA_MOPD_GPU_PLACEMENT=0-3` environment variable for 4 GPUs):

```bash
python -m vla_mopd.train
```

To run on stock `RLinf main` (`e33a868eb`) without [RLinf/RLinf#2079](https://github.com/RLinf/RLinf/pull/2079), disable LLM LoRA via Hydra CLI overrides (add `actor.model.openpi.train_expert_only=True` for expert-only distillation):

```bash
python -m vla_mopd.train \
  actor.model.is_lora=False \
  actor.model.lora_target_scope=null
```

From the RLinf-Hub root, launch the teacher-as-reference retention recipe (`spatial` -> `teacher_sog`, `object` -> frozen `reference_base_sft`):

```bash
python -m vla_mopd.train --config-name libero_spatial_object_retention_vla_mopd_pi05
```

During training, RLinf logs `train/actor/opd_loss`, `train/actor/opd_reverse_kl`, per-teacher losses (`train/actor/opd_teacher_<name>_loss`), and per-suite rollout success metrics to stdout and TensorBoard under `runner.logger.log_path`, saving actor checkpoints every `runner.save_interval` steps.

Key configuration options:

- `algorithm.opd_teachers`: list of frozen OpenPI teacher checkpoints, each with `name`, `model_path`, and optional `norm_stats_path`.
- `algorithm.opd_teacher_routing`: mapping from each suite name under `env.train.envs` to a teacher `name`.
- `actor.model.lora_target_scope: "llm"` with `actor.model.openpi.train_expert_only: False`: attaches LoRA to PaliGemma language attention layers while training the action expert in full precision (requires [RLinf/RLinf#2079](https://github.com/RLinf/RLinf/pull/2079)).
- `algorithm.opd_timestep_fraction`: fraction of flow-ODE steps in `(0, 1]` to distill (default `1.0`).

Evaluate a distilled checkpoint on any LIBERO suite from the RLinf-Hub root using RLinf's stock evaluator (`<rlinf-repo>/evaluations/eval_embodied_agent.py`), where `<rlinf-repo>` is your RLinf checkout and `<ckpt-path>` is a saved actor `full_weights.pt`. The released `yxuan1234/Pi05-LIBERO-OPD-Student-gs500` checkpoint stores unmerged LLM LoRA weights (`actor/model_state_dict/full_weights.pt`) and requires the three LoRA flags below (omit them for full-parameter checkpoints trained with `is_lora=False`):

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

Evaluation prints per-suite episode success metrics (for example `eval/success_once`) to stdout and writes logs under `runner.logger.log_path`.

## Verification and Results

### Offline CPU Contract Tests

From the RLinf-Hub root, run the offline CPU contract tests (requires `rlinf` and `peft`; no GPU or checkpoint downloads):

```bash
PYTHONPATH="$PWD/algorithms/vla_mopd" pytest -q algorithms/vla_mopd/tests
```

Expected outcome: all offline tests pass with exit code `0` (`N passed`), covering:

- Idempotent registration of `adv_type=vla_mopd` and `loss_type=vla_mopd` via `RLINF_EXT_MODULE=vla_mopd` without modifying built-in RLinf algorithms or pulling FSDP actor dependencies on import.
- Hydra config composition and 4-GPU / 8-GPU multi-environment layout validation for the four-suite consolidation, retention, and evaluation configs.
- Flow-ODE step-mean parity against RLinf's `flow_ode` sampler, scalar-reference loss and gradient parity, masked-row zero gradients, boundary error checks, and failed-episode masking under `chunk_level` rewards.
- Prefix-cache target parity and a full CPU multi-teacher training step (with tail padding, unmasked loss logging, and zero-loss fixed-point verification) on tiny Pi0.5 policies.

### Reference Paper Benchmark Results (8-GPU LIBERO)

Multi-GPU training and 500-trial LIBERO evaluation were not re-run on the CPU-only verification host. The table below records the reference results reported in [arXiv:2611.12286](https://arxiv.org/abs/2611.12286) using the public Hugging Face checkpoints (`Pi0.5`, 500 episodes per suite):

| Policy | LIBERO-Spatial | LIBERO-Object | LIBERO-Goal | LIBERO-10 | 4-Suite Avg |
|---|---|---|---|---|---|
| Base SFT (`RLinf/RLinf-Pi05-LIBERO-SFT`) | 97.6% | 97.8% | 95.8% | 88.2% | 94.85% |
| Teacher 1 (`yxuan1234/Pi05-LIBERO-SOG-Teacher`) | 99.6% | 99.4% | 98.4% | 62.6% | 90.00% |
| Teacher 2 (`yxuan1234/Pi05-LIBERO10-Teacher`) | 91.6% | 92.0% | 85.4% | 99.6% | 92.15% |
| VLA-MOPD Student (`yxuan1234/Pi05-LIBERO-OPD-Student-gs500`) | 99.4% | 99.0% | 98.0% | 99.0% | **98.85%** |
