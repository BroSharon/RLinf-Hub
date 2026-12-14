# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Offline CPU contract, math, config, and tiny-Pi0RL tests for VLA-MOPD."""

from __future__ import annotations

import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from rlinf.algorithms.registry import (
    calculate_adv_and_returns,
    get_adv_and_returns,
    get_advantage_spec,
    get_policy_loss,
    get_policy_loss_spec,
)
from rlinf.config import validate_env_training_cfg
from rlinf.envs.layout import EnvLayout
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.models.embodiment.openpi.modules.model import IMAGE_KEYS
from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
from rlinf.models.embodiment.openpi.sampling import rl_sampler
from rlinf.models.embodiment.openpi.tasks.rl import Pi0RL, Pi0RLConfig
from rlinf.utils.metric_utils import compute_rollout_metric_stats

from vla_mopd import (
    EmbodiedVLAMOPDFSDPPolicy,
    build_failed_episode_mask,
    build_ode_schedule,
    compute_ode_step_mean,
    register,
    resolve_teacher_routing,
    select_train_step_indices,
    vla_mopd_advantage,
    vla_mopd_policy_loss,
    vla_mopd_step_loss,
)
from vla_mopd.worker import _validate_opd_config

PROJECT = Path(__file__).resolve().parents[1]
CONFIG_DIR = str(PROJECT / "configs")


@pytest.fixture(autouse=True)
def _registered() -> None:
    register()


@pytest.fixture(autouse=True)
def _cpu_worker_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    from rlinf.scheduler.worker.worker import Worker

    class _CpuPlatform:
        @staticmethod
        def current_device() -> torch.device:
            return torch.device("cpu")

        @staticmethod
        def synchronize() -> None:
            pass

        @staticmethod
        def ipc_collect() -> None:
            pass

        @staticmethod
        def empty_cache() -> None:
            pass

    monkeypatch.setattr(Worker, "torch_platform", _CpuPlatform())


def _compose_config(name: str):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.1"):
        return compose(config_name=name)


def _tiny_pi0_rl(
    monkeypatch: pytest.MonkeyPatch,
    *,
    seed: int,
    num_steps: int = 3,
    action_chunk: int = 4,
    action_horizon: int = 4,
    action_dim: int = 8,
    train_expert_only: bool = False,
) -> Pi0RL:
    from rlinf.models.embodiment.openpi.modules import siglip

    orig_siglip = siglip.SigLIPViT

    def _tiny_siglip(*args, **kwargs):
        kwargs["variant"] = "Ti/16"
        return orig_siglip(*args, **kwargs)

    monkeypatch.setattr(siglip, "SigLIPViT", _tiny_siglip)
    torch.manual_seed(seed)
    cfg = Pi0Config(
        pi05=True,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        action_dim=action_dim,
        action_horizon=action_horizon,
        max_token_len=8,
        dtype="float32",
    )
    rl_cfg = Pi0RLConfig(
        add_value_head=False,
        noise_method="flow_ode",
        noise_level=0.0,
        train_expert_only=train_expert_only,
        config_name="pi05_libero",
    )
    model = Pi0RL(
        cfg,
        num_steps=num_steps,
        action_chunk=action_chunk,
        action_env_dim=min(7, action_dim),
        rl_cfg=rl_cfg,
    )
    return model.to(torch.float32)


def _synthetic_forward_inputs(
    *,
    batch_size: int,
    num_steps: int,
    action_horizon: int,
    action_dim: int,
    teacher_ids: torch.Tensor,
    seed: int = 123,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    forward_inputs: dict[str, torch.Tensor] = {
        "chains": torch.randn(
            batch_size, num_steps + 1, action_horizon, action_dim, generator=gen
        ),
        "obs_state": torch.randn(batch_size, action_dim, generator=gen),
        "tokenized_prompt": torch.randint(
            1, 32, (batch_size, 8), dtype=torch.long, generator=gen
        ),
        "tokenized_prompt_mask": torch.ones(batch_size, 8, dtype=torch.bool),
        "opd_teacher_id": teacher_ids.long(),
    }
    for key in IMAGE_KEYS:
        forward_inputs[f"obs_image__{key}"] = torch.rand(
            batch_size, 3, 16, 16, generator=gen
        )
        forward_inputs[f"obs_image_mask__{key}"] = torch.ones(
            batch_size, dtype=torch.bool
        )
    return forward_inputs


def _make_cpu_worker(
    student: Pi0RL,
    teachers: list[Pi0RL],
    *,
    teacher_names: list[str],
    micro_batch_size: int = 2,
    global_batch_size: int = 4,
    update_epoch: int = 1,
    lr: float = 1e-2,
) -> EmbodiedVLAMOPDFSDPPolicy:
    worker = EmbodiedVLAMOPDFSDPPolicy.__new__(EmbodiedVLAMOPDFSDPPolicy)
    worker.cfg = OmegaConf.create(
        {
            "actor": {
                "seed": 7,
                "micro_batch_size": micro_batch_size,
                "global_batch_size": global_batch_size,
                "model": {
                    "model_type": "openpi",
                    "num_steps": student.num_steps,
                    "num_action_chunks": student.action_chunk,
                },
            },
            "algorithm": {
                "opd_timestep_fraction": 1.0,
                "opd_teacher_micro_batch_size": micro_batch_size,
                "opd_failed_episodes_only": False,
            },
        }
    )
    worker._world_size = 1
    worker._rank = 0
    worker._group_name = "ActorGroup"
    worker._timer_metrics = {}
    worker._accelerator_type = None
    worker.device = torch.device("cpu")
    worker.enable_offload = False
    worker.is_weight_offloaded = False
    worker.is_optimizer_offloaded = False
    worker.gradient_accumulation = global_batch_size // micro_batch_size
    worker.update_epoch = update_epoch
    worker.amp_context = nullcontext()
    worker.before_micro_batch = lambda model, is_last_micro_batch=False: nullcontext()
    worker.model = student
    worker._opd_teachers = teachers
    worker._opd_teacher_names = list(teacher_names)
    worker._opd_teachers_cfg = [
        {"name": n, "model_path": "/unused"} for n in teacher_names
    ]
    worker.opd_timestep_fraction = 1.0
    worker.opd_teacher_micro_batch_size = micro_batch_size
    worker.opd_failed_episodes_only = False
    worker._pool_env_names = [None]
    worker.optimizer = torch.optim.Adam(
        [p for p in student.parameters() if p.requires_grad], lr=lr
    )
    worker.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        worker.optimizer, lr_lambda=lambda _: 1.0
    )

    class _NoOpScaler:
        def scale(self, loss: torch.Tensor) -> torch.Tensor:
            return loss

    worker.grad_scaler = _NoOpScaler()

    def _optimizer_step() -> tuple[float, list[float]]:
        total_sq = 0.0
        for p in student.parameters():
            if p.grad is not None:
                total_sq += float(p.grad.detach().pow(2).sum().item())
        worker.optimizer.step()
        return total_sq**0.5, [pg["lr"] for pg in worker.optimizer.param_groups]

    worker.optimizer_step = _optimizer_step
    return worker


def test_registration_is_idempotent_and_preserves_core() -> None:
    original_grpo = get_adv_and_returns("grpo")
    original_actor = get_policy_loss("actor")
    register()
    register()
    assert get_adv_and_returns("vla_mopd").__wrapped__ is vla_mopd_advantage
    assert get_policy_loss("vla_mopd").__wrapped__ is vla_mopd_policy_loss
    adv_spec = get_advantage_spec("vla_mopd")
    assert not adv_spec.requires_critic
    assert not adv_spec.requires_group_baseline
    loss_spec = get_policy_loss_spec("vla_mopd")
    assert not loss_spec.requires_value_head
    assert not loss_spec.supports_importance_sampling_fix
    assert get_adv_and_returns("grpo") is original_grpo
    assert get_policy_loss("actor") is original_actor


def test_package_import_keeps_worker_lazy() -> None:
    env = dict(os.environ)
    extra_paths = [str(PROJECT)]
    existing = env.get("PYTHONPATH", "")
    if existing:
        extra_paths.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(extra_paths)
    script = (
        "import sys, vla_mopd; "
        "vla_mopd.register(); "
        "assert 'vla_mopd.worker' not in sys.modules; "
        "cls = vla_mopd.EmbodiedVLAMOPDFSDPPolicy; "
        "assert cls.__name__ == 'EmbodiedVLAMOPDFSDPPolicy'; "
        "assert 'vla_mopd.worker' in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_registry_dispatch_handles_unmasked_multibatch_and_rejects_ppo_call() -> None:
    # Unmasked batch where batch_size (4) != group_size (1) exercises F4.
    rewards = torch.zeros(3, 4, 2)
    dones = torch.zeros(4, 4, 2, dtype=torch.bool)
    adv_out = calculate_adv_and_returns(
        task_type="embodied",
        adv_type="vla_mopd",
        rewards=rewards,
        dones=dones,
        num_action_chunks=2,
        reward_type="chunk_level",
        group_size=1,
    )
    assert adv_out["advantages"].shape == (3, 4, 1)
    assert torch.equal(adv_out["advantages"], torch.zeros(3, 4, 1))

    x_t = torch.randn(3, 4, 7)
    v_student = torch.randn(3, 4, 7, requires_grad=True)
    teacher_means = torch.randn(3, 4, 7)
    loss, metrics = get_policy_loss("vla_mopd")(
        student_velocity=v_student,
        teacher_means=teacher_means,
        x_t=x_t,
        delta=0.2,
    )
    assert torch.isfinite(loss)
    assert "opd_reverse_kl" in metrics
    loss.backward()
    assert v_student.grad is not None and torch.isfinite(v_student.grad).all()

    with pytest.raises(NotImplementedError, match="EmbodiedVLAMOPDFSDPPolicy"):
        get_policy_loss("vla_mopd")(
            logprobs=torch.zeros(2, 4),
            old_logprobs=torch.zeros(2, 4),
            advantages=torch.zeros(2, 4),
        )


def test_ode_schedule_and_step_mean_match_rlinf_flow_ode() -> None:
    num_steps = 5
    schedule = build_ode_schedule(num_steps, device="cpu", dtype=torch.float32)
    expected_schedule = rl_sampler.get_timesteps(num_steps, "cpu")
    torch.testing.assert_close(schedule, expected_schedule)

    x_t = torch.randn(4, 10, 32)
    v_t = torch.randn(4, 10, 32)
    for k in range(num_steps):
        idx = torch.full((4,), k, dtype=torch.long)
        ref_mean, ref_std = rl_sampler.sample_mean_var(
            x_t,
            v_t,
            idx,
            noise_method="flow_ode",
            noise_level=0.0,
            num_steps=num_steps,
        )
        delta = schedule[k] - schedule[k + 1]
        actual_mean = compute_ode_step_mean(x_t, v_t, delta)
        torch.testing.assert_close(actual_mean, ref_mean, atol=1e-6, rtol=1e-6)
        assert torch.equal(ref_std, torch.zeros_like(ref_std))


@pytest.mark.parametrize(
    ("num_steps", "fraction", "expected"),
    [
        (5, 1.0, [0, 1, 2, 3, 4]),
        (5, 0.6, [0, 2, 4]),
        (5, 0.2, [0]),
        (1, 0.5, [0]),
    ],
)
def test_select_train_step_indices(
    num_steps: int, fraction: float, expected: list[int]
) -> None:
    assert select_train_step_indices(num_steps, fraction) == expected


@pytest.mark.parametrize("bad_fraction", [0.0, -0.5, 1.2])
def test_select_train_step_indices_rejects_invalid_fraction(
    bad_fraction: float,
) -> None:
    with pytest.raises(ValueError, match="opd_timestep_fraction"):
        select_train_step_indices(5, bad_fraction)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_vla_mopd_step_loss_and_gradients_match_scalar_reference(seed: int) -> None:
    gen = torch.Generator().manual_seed(seed)
    x_t = torch.randn(4, 5, 7, generator=gen)
    v_student = (torch.randn(4, 5, 7, generator=gen) * 0.3).requires_grad_()
    teacher_means = torch.randn(4, 5, 7, generator=gen)
    loss_mask = torch.tensor(
        [
            [True, True, False, False, False],
            [True, True, True, True, True],
            [False, False, False, False, False],
            [True, False, True, False, True],
        ]
    )
    delta = 0.2
    actual, _ = vla_mopd_step_loss(
        student_velocity=v_student,
        teacher_means=teacher_means,
        x_t=x_t,
        delta=delta,
        loss_mask=loss_mask,
    )

    total = v_student.sum() * 0.0
    count = 0
    for b in range(4):
        for c in range(5):
            if not loss_mask[b, c]:
                continue
            for d in range(7):
                s_mean = x_t[b, c, d] - delta * v_student[b, c, d]
                total = total + 0.5 * (s_mean - teacher_means[b, c, d]).pow(2)
                count += 1
    expected = total / count

    torch.testing.assert_close(actual, expected)
    actual_grad = torch.autograd.grad(actual, v_student, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected, v_student)[0]
    torch.testing.assert_close(actual_grad, expected_grad)
    assert torch.equal(actual_grad[2], torch.zeros_like(actual_grad[2]))


def test_vla_mopd_step_loss_validates_tensor_ranks_and_shapes() -> None:
    v_ok = torch.randn(2, 4, 7)
    t_ok = torch.randn(2, 4, 7)
    x_ok = torch.randn(2, 4, 7)

    with pytest.raises(ValueError, match="3D tensor"):
        vla_mopd_step_loss(torch.randn(2, 4), t_ok, x_ok, 0.2)
    with pytest.raises(ValueError, match="3D tensor"):
        vla_mopd_step_loss(v_ok, torch.randn(2, 4), x_ok, 0.2)
    with pytest.raises(ValueError, match="incompatible"):
        vla_mopd_step_loss(v_ok, torch.randn(3, 4, 7), x_ok, 0.2)
    with pytest.raises(ValueError, match="incompatible"):
        vla_mopd_step_loss(v_ok, t_ok, torch.randn(2, 2, 7), 0.2)
    with pytest.raises(ValueError, match="incompatible"):
        vla_mopd_step_loss(v_ok, torch.randn(2, 4, 5), x_ok, 0.2)


def test_all_masked_step_loss_returns_zero_with_zero_gradients() -> None:
    x_t = torch.randn(2, 4, 7)
    v_student = torch.randn(2, 4, 7, requires_grad=True)
    teacher_means = torch.randn(2, 4, 7)
    loss, info = vla_mopd_step_loss(
        student_velocity=v_student,
        teacher_means=teacher_means,
        x_t=x_t,
        delta=0.2,
        loss_mask=torch.zeros(2, 4, dtype=torch.bool),
    )
    loss.backward()
    assert loss.item() == 0.0
    assert info["opd_valid_elements"] == 0.0
    assert torch.equal(v_student.grad, torch.zeros_like(v_student))


def test_build_failed_episode_mask_preserves_chunk_level_shape() -> None:
    rewards = torch.tensor(
        [
            [[0.0, 0.0], [0.0, 1.0], [0.0, 0.0]],
            [[0.0, 0.0], [0.0, 0.0], [0.0, 1.0]],
        ]
    )
    existing_mask = torch.tensor(
        [
            [[True], [True], [True]],
            [[True], [True], [False]],
        ]
    )
    failed = build_failed_episode_mask(rewards, existing_mask)
    assert failed.shape == (2, 3, 1)
    assert failed[:, 0].all()
    assert not failed[:, 1].any()
    assert failed[:, 2].all()


def test_resolve_teacher_routing_validation() -> None:
    teachers = [
        {"name": "teacher_sog", "model_path": "/a"},
        {"name": "teacher_libero10", "model_path": "/b"},
    ]
    routing = {
        "spatial": "teacher_sog",
        "object": "teacher_sog",
        "goal": "teacher_sog",
        "libero_10": "teacher_libero10",
    }
    resolved = resolve_teacher_routing(
        ["spatial", "object", "goal", "libero_10"], teachers, routing
    )
    assert resolved == {"spatial": 0, "object": 0, "goal": 0, "libero_10": 1}

    assert resolve_teacher_routing([None], [teachers[0]], None) == {None: 0}

    with pytest.raises(ValueError, match="opd_teacher_routing is required"):
        resolve_teacher_routing(["spatial"], teachers, None)
    with pytest.raises(ValueError, match="missing from algorithm.opd_teacher_routing"):
        resolve_teacher_routing(["spatial", "missing_suite"], teachers, routing)
    with pytest.raises(ValueError, match="unknown teacher"):
        resolve_teacher_routing(
            ["spatial"], teachers, {"spatial": "nonexistent_teacher"}
        )


def test_hydra_configs_compose_and_pass_env_training_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PI05_SFT_MODEL_DIR", "/tmp/pi05_sft")
    monkeypatch.setenv("PI05_SOG_TEACHER_DIR", "/tmp/pi05_sog_teacher")
    monkeypatch.setenv("PI05_LIBERO10_TEACHER_DIR", "/tmp/pi05_libero10_teacher")

    four_suite = _compose_config("libero_four_suite_vla_mopd_pi05")
    assert four_suite.algorithm.adv_type == "vla_mopd"
    assert four_suite.algorithm.loss_type == "vla_mopd"
    assert four_suite.actor.model.lora_target_scope == "llm"
    assert four_suite.actor.fsdp_config.use_orig_params is True
    assert four_suite.actor.model.openpi.noise_method == "flow_ode"
    for suite_name in ("spatial", "object", "goal", "libero_10"):
        assert four_suite.env.train.envs[suite_name].use_step_penalty is False
        assert four_suite.env.train.envs[suite_name].specific_reset_id is None
    for world_size in (4, 8):
        layout = EnvLayout(four_suite.env.train, world_size, "env.train")
        validate_env_training_cfg(
            four_suite, layout, stage_num=1, actor_world_size=world_size
        )
        routing = resolve_teacher_routing(
            [spec.name for spec in layout.specs],
            four_suite.algorithm.opd_teachers,
            four_suite.algorithm.opd_teacher_routing,
        )
        assert routing == {"spatial": 0, "object": 0, "goal": 0, "libero_10": 1}

    retention = _compose_config("libero_spatial_object_retention_vla_mopd_pi05")
    assert retention.actor.optim.total_training_steps == retention.runner.max_steps
    layout_ret = EnvLayout(retention.env.train, 8, "env.train")
    validate_env_training_cfg(retention, layout_ret, stage_num=1, actor_world_size=8)
    ret_routing = resolve_teacher_routing(
        [spec.name for spec in layout_ret.specs],
        retention.algorithm.opd_teachers,
        retention.algorithm.opd_teacher_routing,
    )
    assert ret_routing == {"spatial": 0, "object": 1}

    eval_cfg = _compose_config("eval_libero_vla_mopd_pi05")
    assert eval_cfg.runner.only_eval is True
    assert eval_cfg.rollout.model.openpi.task == "eval"


def test_validate_opd_config_and_teacher_model_cfg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PI05_SFT_MODEL_DIR", "/tmp/pi05_sft")
    monkeypatch.setenv("PI05_SOG_TEACHER_DIR", "/tmp/pi05_sog_teacher")
    monkeypatch.setenv("PI05_LIBERO10_TEACHER_DIR", "/tmp/pi05_libero10_teacher")
    base_cfg = _compose_config("libero_four_suite_vla_mopd_pi05")

    teachers_cfg, teacher_names = _validate_opd_config(base_cfg)
    assert teacher_names == ["teacher_sog", "teacher_libero10"]
    assert len(teachers_cfg) == 2

    # Non-OpenPI model rejected.
    bad_model = OmegaConf.create(OmegaConf.to_container(base_cfg, resolve=True))
    bad_model.actor.model.model_type = "openvla_oft"
    with pytest.raises(NotImplementedError, match="OpenPI"):
        _validate_opd_config(bad_model)

    # Invalid opd_teacher_micro_batch_size and opd_timestep_fraction rejected.
    bad_mbs = OmegaConf.create(OmegaConf.to_container(base_cfg, resolve=True))
    bad_mbs.algorithm.opd_teacher_micro_batch_size = 0
    with pytest.raises(ValueError, match="opd_teacher_micro_batch_size"):
        _validate_opd_config(bad_mbs)

    bad_frac = OmegaConf.create(OmegaConf.to_container(base_cfg, resolve=True))
    bad_frac.algorithm.opd_timestep_fraction = 0.0
    with pytest.raises(ValueError, match="opd_timestep_fraction"):
        _validate_opd_config(bad_frac)

    # Empty teacher name or missing model_path rejected.
    bad_teacher = OmegaConf.create(OmegaConf.to_container(base_cfg, resolve=True))
    bad_teacher.algorithm.opd_teachers[0].model_path = None
    with pytest.raises(ValueError, match="model_path"):
        _validate_opd_config(bad_teacher)

    # Unsupported EmbodiedFSDPActor knobs fail fast.
    for key, val in (
        ("algorithm.kl_beta", 0.1),
        ("algorithm.entropy_bonus", 0.01),
        ("algorithm.recompute_logprobs", True),
        ("actor.enable_sft_co_train", True),
        ("actor.mix_envs", False),
    ):
        bad_knob = OmegaConf.create(OmegaConf.to_container(base_cfg, resolve=True))
        OmegaConf.update(bad_knob, key, val)
        with pytest.raises(NotImplementedError, match="does not support"):
            _validate_opd_config(bad_knob)

    # _build_teacher_model_cfg keeps teachers on CPU and strips LoRA/value head.
    stub_worker = EmbodiedVLAMOPDFSDPPolicy.__new__(EmbodiedVLAMOPDFSDPPolicy)
    stub_worker.cfg = base_cfg
    teacher_cfg = stub_worker._build_teacher_model_cfg(teachers_cfg[0])
    assert teacher_cfg.model_path == "/tmp/pi05_sog_teacher"
    assert teacher_cfg.load_to_device is False
    assert teacher_cfg.is_lora is False
    assert teacher_cfg.lora_target_scope is None
    assert teacher_cfg.merge_lora_for_eval is False
    assert teacher_cfg.add_value_head is False
    assert teacher_cfg.openpi.task == "rl"
    assert teacher_cfg.openpi.noise_method == "flow_ode"
    assert teacher_cfg.openpi_data.norm_stats_path == "/tmp/pi05_sft"


def test_compute_advantages_and_returns_failed_episodes_only_chunk_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PI05_SFT_MODEL_DIR", "/tmp/pi05_sft")
    monkeypatch.setenv("PI05_SOG_TEACHER_DIR", "/tmp/pi05_sog_teacher")
    monkeypatch.setenv("PI05_LIBERO10_TEACHER_DIR", "/tmp/pi05_libero10_teacher")
    cfg = _compose_config("libero_spatial_object_retention_vla_mopd_pi05")
    cfg.algorithm.opd_failed_episodes_only = True

    layout = EnvLayout(cfg.env.train, 2, "env.train")

    class _FakeGeometry:
        def __init__(self, env_layout: EnvLayout):
            self.layout = env_layout
            self.num_action_chunks = 10

    worker = EmbodiedVLAMOPDFSDPPolicy.__new__(EmbodiedVLAMOPDFSDPPolicy)
    worker.cfg = cfg
    worker._group_name = "ActorGroup"
    worker._timer_metrics = {}
    worker._accelerator_type = None
    worker._group_success_metrics = {}
    worker._opd_teachers_cfg, worker._opd_teacher_names = _validate_opd_config(cfg)
    worker._opd_teacher_routing_cfg = cfg.algorithm.opd_teacher_routing
    worker._teacher_routing_cache = None
    worker.opd_failed_episodes_only = True
    worker.__dict__["_rollout_geometry"] = _FakeGeometry(layout)

    def _make_env_batch(reward_ep0: float, reward_ep1: float) -> dict[str, object]:
        rewards = torch.zeros(3, 2, 10)
        rewards[0, 0, 0] = reward_ep0
        rewards[0, 1, 0] = reward_ep1
        return {
            "rewards": rewards,
            "dones": torch.zeros(4, 2, 10, dtype=torch.bool),
            "prev_logprobs": torch.zeros(3, 2, 10, 7),
            "loss_mask": torch.ones(3, 2, 1, dtype=torch.bool),
            "loss_mask_sum": torch.full((3, 2, 1), 3.0),
            "forward_inputs": {"chains": torch.zeros(3, 2, 3, 4, 8)},
        }

    worker.env_batches = {
        "spatial": _make_env_batch(0.0, 1.0),
        "object": _make_env_batch(1.0, 0.0),
    }

    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, op=None: None)
    # Exercises F1: chunk_level rewards + opd_failed_episodes_only must preserve
    # [T, B, 1] loss_mask through super().compute_advantages_and_returns() and
    # compute_rollout_metric_stats without broadcasting crashes.
    metrics = worker.compute_advantages_and_returns()
    assert "spatial/advantages_mean" in metrics
    assert "object/advantages_mean" in metrics
    assert len(worker.rollout_batches) == 1
    merged = worker.rollout_batches[0]
    assert merged["loss_mask"].shape == (12, 1)
    assert merged["forward_inputs"]["opd_teacher_id"].tolist() == [0] * 6 + [1] * 6
    # Verify failed-episode selection: spatial ep0 (failed) kept, ep1 masked;
    # object ep0 masked, ep1 (failed) kept.
    spatial_mask = merged["loss_mask"][:6, 0].reshape(3, 2)
    object_mask = merged["loss_mask"][6:, 0].reshape(3, 2)
    assert spatial_mask[:, 0].all() and not spatial_mask[:, 1].any()
    assert not object_mask[:, 0].any() and object_mask[:, 1].all()

    # Also verify standalone compute_rollout_metric_stats compatibility directly.
    stats_batch = {
        "rewards": torch.zeros(3, 2, 10),
        "advantages": torch.zeros(3, 2, 1),
        "loss_mask": build_failed_episode_mask(
            torch.zeros(3, 2, 10), torch.ones(3, 2, 1, dtype=torch.bool)
        ),
    }
    stats = compute_rollout_metric_stats(stats_batch)
    assert stats is not None


def test_tiny_pi0_teacher_prefix_cache_and_bounds_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    teacher0 = _tiny_pi0_rl(
        monkeypatch, seed=10, num_steps=3, action_chunk=4, action_horizon=4
    )
    teacher1 = _tiny_pi0_rl(
        monkeypatch, seed=20, num_steps=3, action_chunk=4, action_horizon=4
    )
    student = _tiny_pi0_rl(
        monkeypatch, seed=30, num_steps=3, action_chunk=4, action_horizon=4
    )
    teacher0.eval()
    teacher1.eval()

    worker = _make_cpu_worker(
        student,
        [teacher0, teacher1],
        teacher_names=["teacher_sog", "teacher_libero10"],
        micro_batch_size=2,
        global_batch_size=4,
    )
    teacher_ids = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    forward_inputs = _synthetic_forward_inputs(
        batch_size=4,
        num_steps=3,
        action_horizon=4,
        action_dim=8,
        teacher_ids=teacher_ids,
    )
    pool = {"forward_inputs": forward_inputs}
    step_indices = [0, 1, 2]
    cached = worker._precompute_pool_teacher_means(pool, step_indices, action_chunk=4)

    schedule = build_ode_schedule(3, device="cpu", dtype=torch.float32)
    model_inputs = worker._extract_model_forward_inputs(forward_inputs)
    with torch.no_grad():
        for row_idx in range(4):
            t_model = teacher0 if teacher_ids[row_idx].item() == 0 else teacher1
            single_inputs = {
                k: v[row_idx : row_idx + 1] for k, v in model_inputs.items()
            }
            for k in step_indices:
                x_k = forward_inputs["chains"][row_idx : row_idx + 1, k]
                t_k = torch.full((1,), float(schedule[k].item()), dtype=torch.float32)
                out = t_model(
                    forward_type=ForwardType.NFT,
                    forward_inputs=single_inputs,
                    nft_inputs={"x_t": x_k, "timesteps": t_k},
                    compute_values=False,
                )
                delta = float((schedule[k] - schedule[k + 1]).item())
                ref_mean = compute_ode_step_mean(x_k, out["v_theta"], delta)
                torch.testing.assert_close(
                    cached[row_idx : row_idx + 1, k], ref_mean, atol=1e-5, rtol=1e-5
                )

    bad_inputs = dict(forward_inputs)
    bad_inputs["opd_teacher_id"] = torch.tensor([0, 2, 0, 1], dtype=torch.long)
    with pytest.raises(ValueError, match="opd_teacher_id values must be in"):
        worker._precompute_pool_teacher_means(
            {"forward_inputs": bad_inputs}, step_indices, action_chunk=4
        )


def test_tiny_pi0_worker_training_lr_schedule_mask_bias_and_fixed_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    teacher0 = _tiny_pi0_rl(
        monkeypatch, seed=101, num_steps=2, action_chunk=4, action_horizon=4
    )
    teacher1 = _tiny_pi0_rl(
        monkeypatch, seed=202, num_steps=2, action_chunk=4, action_horizon=4
    )
    student = _tiny_pi0_rl(
        monkeypatch, seed=303, num_steps=2, action_chunk=4, action_horizon=4
    )
    teacher0.eval()
    teacher1.eval()

    # Exercise F10 (no zero-dilution from padded tail micro-batch) with lr=0.
    unpadded_inputs = _synthetic_forward_inputs(
        batch_size=2,
        num_steps=2,
        action_horizon=4,
        action_dim=8,
        teacher_ids=torch.tensor([0, 1], dtype=torch.long),
    )
    unpadded_mask = torch.ones(2, 4, dtype=torch.bool)
    w_unpadded = _make_cpu_worker(
        _tiny_pi0_rl(
            monkeypatch, seed=303, num_steps=2, action_chunk=4, action_horizon=4
        ),
        [teacher0, teacher1],
        teacher_names=["teacher_sog", "teacher_libero10"],
        micro_batch_size=2,
        global_batch_size=2,
        lr=0.0,
    )
    w_unpadded.rollout_batches = [
        {"forward_inputs": dict(unpadded_inputs), "loss_mask": unpadded_mask.clone()}
    ]
    m_unpadded = w_unpadded.run_training()

    # Same 2 rows padded to global_batch_size=4 creates 1 fully masked micro-batch.
    w_padded = _make_cpu_worker(
        _tiny_pi0_rl(
            monkeypatch, seed=303, num_steps=2, action_chunk=4, action_horizon=4
        ),
        [teacher0, teacher1],
        teacher_names=["teacher_sog", "teacher_libero10"],
        micro_batch_size=2,
        global_batch_size=4,
        lr=0.0,
    )
    w_padded.rollout_batches = [
        {"forward_inputs": dict(unpadded_inputs), "loss_mask": unpadded_mask.clone()}
    ]
    m_padded = w_padded.run_training()
    assert m_padded["actor/opd_loss"] == pytest.approx(
        m_unpadded["actor/opd_loss"], rel=1e-5, abs=1e-6
    )
    assert m_padded["actor/opd_teacher_teacher_sog_loss"] == pytest.approx(
        m_unpadded["actor/opd_teacher_teacher_sog_loss"], rel=1e-5, abs=1e-6
    )

    # Exercise F3: update_epoch=2 steps lr_scheduler exactly once per run_training().
    worker = _make_cpu_worker(
        student,
        [teacher0, teacher1],
        teacher_names=["teacher_sog", "teacher_libero10"],
        micro_batch_size=2,
        global_batch_size=4,
        update_epoch=2,
        lr=1e-2,
    )
    lr_steps = 0
    orig_step = worker.lr_scheduler.step

    def _counting_step(*args, **kwargs):
        nonlocal lr_steps
        lr_steps += 1
        return orig_step(*args, **kwargs)

    worker.lr_scheduler.step = _counting_step
    before_params = {k: v.detach().clone() for k, v in student.named_parameters()}
    worker.rollout_batches = [
        {
            "forward_inputs": _synthetic_forward_inputs(
                batch_size=3,
                num_steps=2,
                action_horizon=4,
                action_dim=8,
                teacher_ids=torch.tensor([0, 1, 0], dtype=torch.long),
            ),
            "loss_mask": torch.tensor(
                [
                    [True, True, True, False],
                    [True, True, False, False],
                    [True, True, True, True],
                ]
            ),
        }
    ]
    metrics = worker.run_training()

    assert lr_steps == 1
    assert metrics["actor/opd_loss"] > 0.0
    assert metrics["actor/opd_num_timesteps"] == 2.0
    assert "actor/opd_teacher_teacher_sog_loss" in metrics
    assert "actor/opd_teacher_teacher_libero10_loss" in metrics
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    assert any(
        not torch.equal(before_params[k], v.detach())
        for k, v in student.named_parameters()
    )

    # Fixed point: when student weights match a single teacher, OPD loss is zero.
    matched_student = _tiny_pi0_rl(
        monkeypatch, seed=101, num_steps=2, action_chunk=4, action_horizon=4
    )
    matched_worker = _make_cpu_worker(
        matched_student,
        [teacher0],
        teacher_names=["teacher_sog"],
        micro_batch_size=2,
        global_batch_size=2,
        lr=1e-2,
    )
    matched_worker.rollout_batches = [
        {
            "forward_inputs": _synthetic_forward_inputs(
                batch_size=2,
                num_steps=2,
                action_horizon=4,
                action_dim=8,
                teacher_ids=torch.zeros(2, dtype=torch.long),
            ),
            "loss_mask": torch.ones(2, 4, dtype=torch.bool),
        }
    ]
    matched_metrics = matched_worker.run_training()
    assert matched_metrics["actor/opd_loss"] == pytest.approx(0.0, abs=1e-6)
