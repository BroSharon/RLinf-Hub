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

"""Compare FPO and Gaussian PPO on four CPU HalfCheetah worlds in one process."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf
from rlinf.algorithms.registry import calculate_adv_and_returns, policy_loss
from rlinf.models import get_model
from rlinf_fpo import register
from rlinf_fpo.loss import validate_logprob_type
from torch import Tensor

if TYPE_CHECKING:
    from rlinf.envs.sim.mujoco_warp.mujoco_warp_env import MujocoWarpEnv
    from rlinf.models.embodiment.base_policy import BasePolicy

PROJECT = Path(__file__).resolve().parents[1]

# Small, fixed CPU budget independent of the full training schedule.
NUM_ENVS = 4
ROLLOUT_STEPS = 32
NUM_ROLLOUTS = 3
EVAL_STEPS = 1000
EVAL_RESET_IDS = np.arange(10000, 10000 + NUM_ENVS)
UPDATE_EPOCHS = 2
MINIBATCH_SIZE = 64


@torch.no_grad()
def _evaluate(
    model: BasePolicy, env: MujocoWarpEnv, algorithm: str, updates: int
) -> dict[str, Any]:
    model.eval()
    obs, _ = env.reset(reset_state_ids=EVAL_RESET_IDS)
    returns = torch.zeros(NUM_ENVS, dtype=torch.float64)
    for step in range(1, EVAL_STEPS + 1):
        actions, _ = model.predict_action_batch(
            obs, mode="eval", do_sample=False, temperature=0.0
        )
        observations, rewards, terminated, truncated, _ = env.chunk_step(actions)
        if terminated.any() or (truncated != (step == EVAL_STEPS)).any():
            raise RuntimeError(
                f"Expected all evaluation episodes to end at {EVAL_STEPS}, got a different boundary at step {step}."
            )
        returns += rewards[:, 0].double()
        obs = observations[-1]
    mean_return = returns.mean().item()
    print(
        f"{algorithm.upper()}  updates={updates:2d}  mean_return={mean_return:.6f}",
        flush=True,
    )
    return {
        "updates": updates,
        "mean_return": mean_return,
        "episode_returns": returns.tolist(),
    }


@torch.no_grad()
def _collect_rollout(
    model: BasePolicy, env: MujocoWarpEnv, rollout: int, cfg: DictConfig
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    model.eval()
    torch.manual_seed(cfg.actor.seed + rollout)
    start = rollout * NUM_ENVS
    obs, _ = env.reset(reset_state_ids=np.arange(start, start + NUM_ENVS))
    forward_inputs = defaultdict(list)
    old_scores, values, rewards = [], [], []
    dones = [torch.zeros(NUM_ENVS, 1, dtype=torch.bool)]
    for _ in range(ROLLOUT_STEPS):
        actions, info = model.predict_action_batch(
            obs, mode="train", do_sample=True, temperature=1.0
        )
        for key, tensor in info["forward_inputs"].items():
            forward_inputs[key].append(tensor)
        old_scores.append(info["prev_logprobs"])
        values.append(info["prev_values"])
        observations, reward, terminated, truncated, _ = env.chunk_step(actions)
        rewards.append(reward)
        dones.append(terminated | truncated)
        obs = observations[-1]
    if model.supports_value_only_bootstrap():
        values.append(model.predict_value_batch(obs))
    else:
        # The pinned Gaussian MLP exposes its critic only through the value head.
        values.append(model.value_head(obs["states"]).float())
    trajectory_values = torch.stack(values)
    trajectory_dones = torch.stack(dones)
    if trajectory_dones.any():
        raise RuntimeError(
            "Expected the 32-step training rollout to finish before the episode limit."
        )
    targets = calculate_adv_and_returns(
        task_type="embodied",
        adv_type=cfg.algorithm.adv_type,
        reward_type=cfg.algorithm.reward_type,
        rewards=torch.stack(rewards),
        dones=trajectory_dones,
        values=trajectory_values,
        normalize_advantages=cfg.algorithm.normalize_advantages,
        gamma=cfg.algorithm.gamma,
        gae_lambda=cfg.algorithm.gae_lambda,
    )
    batch = {
        "old_logprobs": torch.cat(old_scores),
        "prev_values": trajectory_values[:-1].reshape(-1, 1),
        "advantages": targets["advantages"].reshape(-1, 1),
        "returns": targets["returns"].reshape(-1, 1),
    }
    return {key: torch.cat(tensors) for key, tensors in forward_inputs.items()}, batch


def _update(
    model: BasePolicy,
    optimizer: torch.optim.Optimizer,
    algorithm: str,
    rollout: int,
    forward_inputs: dict[str, Tensor],
    batch: dict[str, Tensor],
    cfg: DictConfig,
) -> list[dict[str, float]]:
    model.train()
    updates = []
    for epoch in range(UPDATE_EPOCHS):
        generator = torch.Generator().manual_seed(
            cfg.actor.seed + rollout * UPDATE_EPOCHS + epoch
        )
        order = torch.randperm(NUM_ENVS * ROLLOUT_STEPS, generator=generator)
        for indices in order.split(MINIBATCH_SIZE):
            prediction = model(
                forward_inputs={
                    key: value[indices] for key, value in forward_inputs.items()
                },
                compute_logprobs=True,
                compute_entropy=False,
                compute_values=True,
            )
            loss, _ = policy_loss(
                task_type="embodied",
                loss_type=cfg.algorithm.loss_type
                if algorithm == "fpo"
                else "actor_critic",
                reward_type=cfg.algorithm.reward_type,
                logprob_type=cfg.algorithm.logprob_type
                if algorithm == "fpo"
                else "chunk_level",
                single_action_dim=cfg.actor.model.action_dim,
                logprobs=prediction["logprobs"],
                values=prediction["values"],
                **{key: value[indices] for key, value in batch.items()},
                clip_ratio_low=cfg.algorithm.clip_ratio_low,
                clip_ratio_high=cfg.algorithm.clip_ratio_high,
                value_clip=cfg.algorithm.value_clip,
                huber_delta=cfg.algorithm.huber_delta,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.actor.optim.clip_grad, error_if_nonfinite=True
            )
            optimizer.step()
            updates.append({"loss": loss.item(), "gradient_norm": norm.item()})
    return updates


def _model_config(cfg: DictConfig, algorithm: str) -> DictConfig:
    model = cfg.actor.model
    if algorithm == "fpo":
        return OmegaConf.create(
            {**OmegaConf.to_container(model, resolve=True), "load_to_device": False}
        )
    return OmegaConf.create(
        {
            "model_type": "mlp_policy",
            "obs_dim": model.obs_dim,
            "action_dim": model.action_dim,
            "num_action_chunks": model.num_action_chunks,
            "add_value_head": model.add_value_head,
            "add_q_head": False,
            "precision": model.precision,
            "is_lora": False,
            "load_to_device": False,
        }
    )


def _run(algorithm: str, cfg: DictConfig) -> dict[str, Any]:
    from rlinf.envs.sim.mujoco_warp.mujoco_warp_env import MujocoWarpEnv

    torch.manual_seed(cfg.actor.seed)
    model = get_model(_model_config(cfg, algorithm))
    optim = cfg.actor.optim
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=optim.lr,
        betas=(optim.adam_beta1, optim.adam_beta2),
        eps=optim.adam_eps,
        weight_decay=optim.weight_decay,
    )
    env_cfg = {
        "task_name": cfg.env.train.task_name,
        "device": "cpu",
        "seed": cfg.env.train.seed,
        "auto_reset": False,
        "max_episode_steps": EVAL_STEPS,
    }
    with closing(MujocoWarpEnv(env_cfg, num_envs=NUM_ENVS)) as env:
        updates = []
        evaluations = [_evaluate(model, env, algorithm, 0)]
        for rollout in range(NUM_ROLLOUTS):
            inputs, batch = _collect_rollout(model, env, rollout, cfg)
            updates.extend(
                _update(model, optimizer, algorithm, rollout, inputs, batch, cfg)
            )
            evaluations.append(_evaluate(model, env, algorithm, len(updates)))
    return {"evaluations": evaluations, "optimizer_updates": updates}


def main() -> None:
    """Run both policies with fixed seeds and save the learning curves and updates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/cpu-comparison.json"),
        help="JSON file for both policies (default: %(default)s)",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    register()
    with initialize_config_dir(version_base="1.1", config_dir=str(PROJECT / "configs")):
        cfg = compose(config_name="mujoco_warp_fpo")
    validate_logprob_type(cfg.algorithm.logprob_type)
    results = {
        "task": cfg.env.train.task_name,
        "device": "cpu",
        "versions": {
            name: version(name)
            for name in ("torch", "numpy", "mujoco", "mujoco-warp", "warp-lang")
        },
        "model_seed": cfg.actor.seed,
        "env_seed": cfg.env.train.seed,
        "evaluation_reset_ids": EVAL_RESET_IDS.tolist(),
        "episode_steps": EVAL_STEPS,
        "training_env_steps_per_policy": NUM_ENVS * ROLLOUT_STEPS * NUM_ROLLOUTS,
        "fpo": _run("fpo", cfg),
        "ppo": _run("ppo", cfg),
    }
    payload = json.dumps(results, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload + "\n", encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
