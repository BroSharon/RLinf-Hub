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

import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import rlinf
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from rlinf.algorithms.registry import (
    LOSS_REGISTRY,
    calculate_adv_and_returns,
    get_policy_loss,
    policy_loss,
)
from rlinf.config import validate_env_policy_fields
from rlinf.data.schema.embodied_types import PolicyOutput
from rlinf.models import get_model
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.scheduler.cluster.utils import load_user_extension_module
from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker

PROJECT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def registered(monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT))
    monkeypatch.setenv("RLINF_EXT_MODULE", "rlinf_fpo")
    load_user_extension_module()


@pytest.fixture
def cfg(monkeypatch):
    if "EMBODIED_PATH" not in os.environ:
        core_root = Path(rlinf.__file__).resolve().parents[1]
        monkeypatch.setenv("EMBODIED_PATH", str(core_root / "examples/embodiment"))
    with initialize_config_dir(version_base="1.1", config_dir=str(PROJECT / "configs")):
        recipe = compose(config_name="mujoco_warp_fpo")
    OmegaConf.resolve(recipe)
    return recipe


@pytest.fixture
def cpu_model_cfg(cfg):
    return OmegaConf.create(
        {**OmegaConf.to_container(cfg.actor.model), "load_to_device": False}
    )


def test_register_restores_hooks_after_registry_reset(
    monkeypatch, cpu_model_cfg, loss_inputs
):
    from rlinf_fpo import register
    from rlinf_fpo.policy import FPOPolicy

    monkeypatch.delitem(LOSS_REGISTRY, "fpo")
    register()
    register()
    loss, _ = get_policy_loss("fpo")(**loss_inputs)
    assert loss.item() == pytest.approx(-1.0)
    assert isinstance(get_model(cpu_model_cfg), FPOPolicy)


def test_launcher_registers_before_calling_trainer(monkeypatch, cfg):
    from rlinf_fpo.train import main

    calls = []

    def train_main(recipe):
        assert os.environ["RLINF_EXT_MODULE"] == "rlinf_fpo"
        assert callable(get_policy_loss(recipe.algorithm.loss_type))
        calls.append(recipe)

    monkeypatch.delenv("RLINF_EXT_MODULE")
    monkeypatch.delitem(LOSS_REGISTRY, "fpo")
    monkeypatch.setitem(
        sys.modules,
        "examples.embodiment.train_embodied_agent",
        SimpleNamespace(main=train_main),
    )
    main(cfg)
    assert len(calls) == 1 and calls[0] is cfg


def test_launcher_rejects_extension_conflict(monkeypatch, cfg):
    from rlinf_fpo.train import main

    monkeypatch.setenv("RLINF_EXT_MODULE", "another_extension")
    with pytest.raises(ValueError, match="RLINF_EXT_MODULE.*another_extension"):
        main(cfg)
    assert os.environ["RLINF_EXT_MODULE"] == "another_extension"


def test_launcher_rejects_reduction_before_core_consumes_logprob_type(cfg):
    from rlinf_fpo.train import main

    # Six probes and six actions would silently reduce to a single column.
    cfg.actor.model.num_cfm_samples = cfg.actor.model.action_dim
    cfg.algorithm.logprob_type = "action_level"
    with pytest.raises(ValueError, match="logprob_type=null.*action_level"):
        main(cfg)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("num_action_chunks", 2),
        ("add_value_head", False),
        ("obs_dim", 0),
        ("action_dim", -1),
        ("hidden_dim", 0),
        ("num_flow_steps", 1.5),
        ("num_cfm_samples", 0),
        ("action_low", [0.0, 0.0]),
        ("action_high", math.inf),
        ("action_low", 1.0),
    ],
)
def test_invalid_model_config_names_failed_field(cpu_model_cfg, name, value):
    cpu_model_cfg[name] = value
    with pytest.raises(ValueError, match=name):
        get_model(cpu_model_cfg)


def test_policy_rejects_unsupported_inputs(cpu_model_cfg):
    model = get_model(cpu_model_cfg)
    obs = {"states": torch.zeros(1, cpu_model_cfg.obs_dim)}
    with pytest.raises(ValueError, match="states shaped"):
        model.predict_action_batch({"states": torch.zeros(2, 3)})
    with pytest.raises(ValueError, match="temperature.*0.5"):
        model.predict_action_batch(obs, do_sample=True, temperature=0.5)
    with pytest.raises(ValueError, match="mode.*invalid"):
        model.predict_action_batch(obs, mode="invalid")
    with pytest.raises(NotImplementedError, match="ForwardType.DEFAULT"):
        model(forward_type=ForwardType.SFT)


def test_explicit_eval_is_deterministic_without_hf_sampling_kwargs(cpu_model_cfg):
    model = get_model(cpu_model_cfg)
    obs = {"states": torch.zeros(2, cpu_model_cfg.obs_dim)}
    rng = torch.get_rng_state()
    actions, info = model.predict_action_batch(obs, mode="eval")
    expected, _ = model.predict_action_batch(obs, do_sample=False, temperature=0.0)
    torch.testing.assert_close(actions, expected)
    assert info == {}
    assert torch.equal(torch.get_rng_state(), rng)


@pytest.fixture
def loss_inputs():
    return {
        "logprobs": torch.zeros(2, 6),
        "old_logprobs": torch.zeros(2, 6),
        "advantages": torch.ones(2, 1, dtype=torch.float64),
        "values": torch.zeros(2, 1),
        "prev_values": torch.zeros(2, 1),
        "returns": torch.zeros(2, 1),
        "clip_ratio_low": 0.2,
        "clip_ratio_high": 0.2,
        "value_clip": 0.2,
        "huber_delta": 10.0,
    }


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("logprob_type", "action_level", "logprob_type=null"),
        ("logprobs", torch.zeros(2, 1), "matching"),
        ("advantages", torch.zeros(2, 2), "advantages"),
        ("clip_ratio_low", 1.1, "clip_ratio_low"),
        ("clip_ratio_high", math.inf, "clip_ratio_high"),
        ("rollout_logprobs", torch.zeros(2, 6), "rollout_logprobs"),
        ("returns", None, "GAE"),
        ("prev_values", None, "GAE"),
        ("values", None, "GAE"),
        ("value_clip", -1, "value_clip"),
        ("value_clip", None, "value_clip"),
        ("huber_delta", 0, "huber_delta"),
        ("huber_delta", None, "huber_delta"),
    ],
)
def test_invalid_loss_inputs(loss_inputs, name, value, message):
    loss_inputs[name] = value
    with pytest.raises(ValueError, match=message):
        get_policy_loss("fpo")(**loss_inputs)


def test_loss_task_and_score_dtype(loss_inputs):
    objective = get_policy_loss("fpo")
    with pytest.raises(NotImplementedError, match="task_type.*reasoning"):
        objective(task_type="reasoning", **loss_inputs)
    loss, _ = objective(**loss_inputs)
    assert loss.dtype == torch.float32


def dispatch(current, previous, advantages, values, prev_values, returns, **kwargs):
    return policy_loss(
        task_type="embodied",
        loss_type="fpo",
        logprob_type=None,
        reward_type="chunk_level",
        single_action_dim=6,
        logprobs=current,
        old_logprobs=previous,
        advantages=advantages,
        values=values,
        prev_values=prev_values,
        returns=returns,
        clip_ratio_low=0.2,
        clip_ratio_high=0.25,
        value_clip=0.2,
        huber_delta=10.0,
        **kwargs,
    )


def test_paired_probe_clipping_and_masked_gradients():
    # The first action's probe at -4 saturates before averaging with +2.
    first_ratio = math.exp((-3 + 2) / 2)
    differences = [
        [-4, 2],
        [math.log(1.5)] * 2,
        [math.log(0.5)] * 2,
        [math.log(1.4)] * 2,
        [math.nan, math.nan],
    ]
    previous = torch.full((5, 2), -5.0, dtype=torch.float64, requires_grad=True)
    current = (previous.detach() + previous.new_tensor(differences)).requires_grad_()
    advantages = current.new_tensor([[2], [2], [-1], [-1], [math.nan]]).requires_grad_()
    values = current.new_tensor(
        [[0.1], [0.5], [-0.1], [0.0], [math.nan]]
    ).requires_grad_()
    old_values = torch.zeros_like(values, requires_grad=True)
    returns = torch.ones_like(values, requires_grad=True)
    mask = torch.tensor([[True], [True], [True], [True], [False]])
    loss, metrics = dispatch(
        current, previous, advantages, values, old_values, returns, loss_mask=mask
    )
    expected_actor = -(2 * first_ratio + 2 * 1.25 - 0.8 - 1.4) / 4
    expected_critic = (0.9**2 + 0.8**2 + 1.1**2 + 1.0) / 8
    assert loss.item() == pytest.approx(expected_actor + expected_critic)
    assert metrics["actor/fpo_ratio"] == pytest.approx(
        (first_ratio + 1.5 + 0.5 + 1.4) / 4
    )
    assert metrics["actor/fpo_clip_fraction"] == 1.0
    assert metrics["critic/value_loss"] == pytest.approx(expected_critic)
    loss.backward()
    torch.testing.assert_close(
        current.grad,
        current.new_tensor(
            [[0, -first_ratio / 4], [0, 0], [0, 0], [1.4 / 8] * 2, [0, 0]]
        ),
    )
    torch.testing.assert_close(
        values.grad, values.new_tensor([[-0.9], [0], [-1.1], [-1], [0]]) / 4
    )
    assert all(
        tensor.grad is None for tensor in (previous, advantages, old_values, returns)
    )


@pytest.mark.parametrize("warmup", [False, True])
def test_trajectory_weighting_and_critic_warmup(warmup):
    scores = torch.zeros(3, 2, requires_grad=True)
    advantages = torch.tensor([[1.0], [2.0], [float("nan")]])
    values = torch.zeros(3, 1, requires_grad=True)
    loss, _ = dispatch(
        scores,
        scores.detach(),
        advantages,
        values,
        values.detach(),
        torch.ones_like(values),
        loss_mask=torch.tensor([[True], [True], [False]]),
        loss_mask_ratio=torch.tensor([[0.5], [1.0], [0.0]]),
        critic_warmup=warmup,
    )
    # RLinf's trajectory-weighted reduction uses all three rows as denominator.
    assert loss.item() == pytest.approx(0.5 if warmup else 0.5 - 4 / 3)
    loss.backward()
    if warmup:
        assert scores.grad is None or not scores.grad.any()
    else:
        torch.testing.assert_close(
            scores.grad, scores.new_tensor([[-1 / 3] * 2, [-1 / 3] * 2, [0] * 2])
        )
    torch.testing.assert_close(
        values.grad, values.new_tensor([[-2 / 3], [-1 / 3], [0]])
    )


def test_empty_mask_keeps_loss_differentiable():
    scores = torch.full((1, 3), float("nan"), requires_grad=True)
    values = torch.full((1, 1), float("nan"), requires_grad=True)
    loss, metrics = dispatch(
        scores,
        scores.detach(),
        values.detach(),
        values,
        values.detach(),
        values.detach(),
        loss_mask=torch.zeros_like(values, dtype=torch.bool),
    )
    assert loss.item() == 0
    assert all(math.isfinite(value) for value in metrics.values())
    loss.backward()
    torch.testing.assert_close(scores.grad, torch.zeros_like(scores))
    torch.testing.assert_close(values.grad, torch.zeros_like(values))


def test_half_cheetah_recipe(cfg):
    validate_env_policy_fields(cfg, cfg.actor.model)
    assert cfg.runner.task_type == "embodied"
    assert cfg.env.train.task_name == cfg.env.eval.task_name == "half_cheetah"
    assert cfg.env.train.env_type == cfg.env.eval.env_type == "mujoco_warp"
    assert cfg.actor.model.model_type == "fpo_flow"
    assert (cfg.actor.model.obs_dim, cfg.actor.model.action_dim) == (17, 6)
    assert cfg.actor.model.num_action_chunks == 1 and cfg.actor.model.add_value_head
    assert cfg.algorithm.adv_type == "gae" and cfg.algorithm.loss_type == "fpo"
    assert cfg.algorithm.reward_type == "chunk_level"
    assert cfg.algorithm.logprob_type is None  # Preserve the Monte Carlo probe axis.
    assert cfg.algorithm.entropy_bonus == 0
    assert not cfg.algorithm.get("recompute_logprobs", False)
    assert not cfg.rollout.enable_torch_compile
    assert cfg.rollout.sampling_params.do_sample
    assert cfg.rollout.sampling_params.temperature_eval == 0


def test_action_bounds_apply_to_executed_action_only(cpu_model_cfg):
    cpu_model_cfg.action_dim = 3
    cpu_model_cfg.action_low = [-2.0, 0.0, -4.0]
    cpu_model_cfg.action_high = [1.0, 4.0, 2.0]
    model = get_model(cpu_model_cfg).eval()
    # Constant velocity integrates exactly from zero for any Euler step count.
    velocity = torch.tensor([-2.0, 0.5, 3.0])
    with torch.no_grad():
        for param in model.velocity.parameters():
            param.zero_()
        model.velocity[-1].bias.copy_(velocity)
    obs = {"states": torch.zeros(1, cpu_model_cfg.obs_dim)}
    actions, result = model.predict_action_batch(obs, do_sample=False)
    torch.testing.assert_close(result["forward_inputs"]["raw_action"], velocity[None])
    torch.testing.assert_close(actions, torch.tensor([[[-2.0, 3.0, 2.0]]]))
    torch.testing.assert_close(result["forward_inputs"]["action"], actions[:, 0])
    torch.testing.assert_close(model.predict_value_batch(obs), result["prev_values"])


@pytest.fixture
def rollout_worker(cfg, cpu_model_cfg):
    torch.manual_seed(3)
    # Run the pinned HF worker's sampling and transport paths without its Ray placement.
    worker = object.__new__(MultiStepRolloutWorker)
    worker.cfg = cfg
    worker.model_cfg = cfg.actor.model
    worker.algorithm_cfg = cfg.algorithm
    worker.hf_model = get_model(cpu_model_cfg).eval()
    worker.expert_model = None
    worker.enable_dagger = False
    worker.collect_prev_infos = True
    worker.version = 0
    worker._timer_metrics = {}
    worker._accelerator_type = worker.accelerator_type
    worker.setup_sample_params()
    return worker


def test_deterministic_eval_preserves_training_samples(rollout_worker, cfg):
    obs = {"states": torch.zeros(2, cfg.actor.model.obs_dim)}
    rng_state = torch.get_rng_state()
    expected_actions, expected = rollout_worker.predict(obs, mode="train")
    torch.set_rng_state(rng_state)
    _, evaluation = rollout_worker.predict(obs, mode="eval")
    assert "forward_inputs" not in evaluation
    assert torch.equal(torch.get_rng_state(), rng_state)
    actions, actual = rollout_worker.predict(obs, mode="train")
    torch.testing.assert_close(actions, expected_actions, rtol=0, atol=0)
    torch.testing.assert_close(
        actual["forward_inputs"], expected["forward_inputs"], rtol=0, atol=0
    )

    cfg.rollout.sampling_params.do_sample = False
    rollout_worker.setup_sample_params()
    _, training = rollout_worker.predict(obs, mode="train")
    assert training["prev_logprobs"].shape == (2, cfg.actor.model.num_cfm_samples)
    assert training["prev_values"].shape == (2, 1)


def test_half_cheetah_rollout_replay_and_update(cfg, cpu_model_cfg, rollout_worker):
    worker = rollout_worker
    rollout_model = worker.hf_model
    batch_size = 5
    obs = {"states": torch.randn(batch_size, cfg.actor.model.obs_dim)}
    chosen, result = worker.predict(obs, mode="train")
    packet = worker._build_policy_output(chosen, result)
    packet = PolicyOutput.merge(packet.split([2, 3]))
    replay = packet.forward_inputs
    assert chosen.shape == (batch_size, 1, cfg.actor.model.action_dim)
    assert chosen.abs().max() <= 1
    torch.testing.assert_close(replay["action"], chosen[:, 0])
    assert not torch.equal(chosen, worker.predict(obs, mode="train")[0])
    torch.testing.assert_close(
        worker.predict(obs, mode="eval")[0], worker.predict(obs, mode="eval")[0]
    )

    # Evaluate each interpolation point directly against the rectified-flow target.
    old_scores = packet.prev_logprobs
    assert old_scores.shape == (batch_size, cfg.actor.model.num_cfm_samples)
    expected_scores = []
    for probe in range(old_scores.shape[1]):
        time = replay["cfm_t"][:, probe]
        noise = replay["cfm_noise"][:, probe]
        target = replay["raw_action"] - noise
        point = noise + time * target
        velocity = rollout_model.velocity(
            torch.cat((obs["states"], point, time), dim=-1)
        )
        expected_scores.append(-(velocity - target).square().mean(dim=-1))
    torch.testing.assert_close(old_scores, torch.stack(expected_scores, dim=1))
    model = get_model(cpu_model_cfg).train()
    model.load_state_dict(rollout_model.state_dict())
    forward_kwargs = {
        "forward_inputs": replay,
        "compute_logprobs": True,
        "compute_entropy": False,
        "compute_values": True,
        "use_cache": False,
    }
    output = model(**forward_kwargs)
    torch.testing.assert_close(output["logprobs"], old_scores)
    torch.testing.assert_close(output["values"], packet.prev_values)
    # One terminal transition per environment, using the worker's stored values.
    rewards = torch.linspace(-1, 1, batch_size).view(1, batch_size, 1)
    dones = torch.zeros(2, batch_size, 1, dtype=torch.bool)
    dones[-1] = True
    gae = calculate_adv_and_returns(
        task_type="embodied",
        adv_type="gae",
        reward_type="chunk_level",
        rewards=rewards,
        dones=dones,
        values=torch.stack([packet.prev_values, torch.zeros_like(packet.prev_values)]),
        normalize_advantages=False,
        gamma=cfg.algorithm.gamma,
        gae_lambda=cfg.algorithm.gae_lambda,
    )
    torch.testing.assert_close(gae["returns"], rewards)
    loss, metrics = dispatch(
        output["logprobs"],
        old_scores,
        gae["advantages"][0],
        output["values"],
        packet.prev_values,
        gae["returns"][0],
    )
    assert metrics["actor/fpo_ratio"] == pytest.approx(1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss.backward()
    assert any(
        param.grad is not None and param.grad.abs().sum() > 0
        for param in model.velocity.parameters()
    )
    optimizer.step()
    updated = model(**forward_kwargs)
    for name in ("logprobs", "values"):
        assert updated[name].isfinite().all()
        assert not torch.equal(output[name], updated[name])
    with pytest.raises(NotImplementedError):
        model(**{**forward_kwargs, "compute_entropy": True})
