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

"""Run PPO on Newton with RLinf's MLPPolicy, FSDP actor, rollout worker, and runner."""

import hydra
import ray
from omegaconf import DictConfig
from rlinf.runners.embodied_runner import EmbodiedRunner
from rlinf.scheduler import Cluster
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor
from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker

from .worker import NewtonEnvWorker


@hydra.main(version_base="1.3", config_path="../configs", config_name="ppo_smoke")
def main(cfg: DictConfig) -> None:
    """Launch RLinf's embodied PPO workers on Newton and run configured epochs."""
    env_cfg = cfg.env.train
    epochs = cfg.runner.max_epochs
    horizon = env_cfg.max_steps_per_rollout_epoch
    if type(epochs) is not int or epochs < 1:
        raise ValueError(
            f"runner.max_epochs must be a positive integer, got {epochs!r}"
        )
    if (
        not 1 < horizon < env_cfg.max_episode_steps
        or env_cfg.rollout_epoch != 1
        or cfg.rollout.pipeline_stage_num != 1
        or cfg.actor.model.model_type != "mlp_policy"
        or cfg.actor.model.obs_dim != 6
        or cfg.actor.model.num_action_chunks != 1
        or cfg.actor.model.action_dim != 3
    ):
        raise ValueError(
            "Expected one pre-truncation rollout using mlp_policy with obs_dim=6 "
            "and one XYZ action per step"
        )

    try:
        cluster = Cluster(cluster_cfg=cfg.cluster)
        placement = HybridComponentPlacement(cfg, cluster)

        actor_group = EmbodiedFSDPActor.create_group(cfg).launch(
            cluster=cluster,
            name=cfg.actor.group_name,
            placement_strategy=placement.get_strategy("actor"),
        )
        rollout_group = MultiStepRolloutWorker.create_group(cfg).launch(
            cluster=cluster,
            name=cfg.rollout.group_name,
            placement_strategy=placement.get_strategy("rollout"),
        )
        env_group = NewtonEnvWorker.create_group(cfg).launch(
            cluster=cluster,
            name=cfg.env.group_name,
            placement_strategy=placement.get_strategy("env"),
            isolate_gpu=False,
        )

        runner = EmbodiedRunner(
            cfg=cfg,
            actor=actor_group,
            rollout=rollout_group,
            env=env_group,
        )
        runner.init_workers()
        runner.run()

        if runner.global_step != epochs:
            raise RuntimeError(
                f"Expected {epochs} completed PPO epochs, got {runner.global_step}"
            )
        print(
            f"Newton PPO update passed on {env_cfg.device}. "
            f"Samples: {epochs * horizon * env_cfg.total_num_envs}. "
            f"Epochs: {runner.global_step}."
        )
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
