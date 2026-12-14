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

"""Train a Retail policy with RLinf's synchronous multi-agent GRPO runner."""

import json
import os

import hydra
from omegaconf import DictConfig, OmegaConf

_REQUIRED_RECIPE = {
    "runner.task_type": "reasoning",
    "actor.training_backend": "fsdp",
    "rollout.rollout_backend": "sglang",
    "algorithm.adv_type": "grpo_dynamic",
    "algorithm.advantage_mode": "trajectory",
    "agentloop.is_dynamic_rollout_batch": True,
    "critic.use_critic_model": False,
    "reward.use_reward_model": False,
}


def build_train_dataset(cfg: DictConfig):
    """Convert Retail task descriptors to the input expected by AgentRunner."""
    from rlinf.data.datasets.common.item import DatasetItem
    from torch import empty, long

    from .session import load_retail_language

    dataset = []
    for language, task_ids in cfg.data.train_tasks.items():
        if not task_ids:
            raise ValueError(f"Retail training task list is empty for {language!r}")
        available = load_retail_language(language).task_index
        for task_id in map(str, task_ids):
            if task_id not in available:
                raise ValueError(f"Unknown Retail training task: {language}/{task_id}")
            answer = {"language": language, "task_id": task_id, "seed": cfg.data.seed}
            dataset.append(
                DatasetItem(
                    prompt=empty(0, dtype=long),
                    length=0,
                    answer=json.dumps(answer),
                    idx=len(dataset),
                )
            )
    if len(dataset) < cfg.data.rollout_batch_size:
        raise ValueError("Retail needs at least data.rollout_batch_size training tasks")
    return dataset


def validate_recipe(cfg: DictConfig) -> None:
    """Reject unsupported training modes before launching Ray workers."""
    if cfg.runner.get("async_mode", False) or any(
        OmegaConf.select(cfg, key) != value for key, value in _REQUIRED_RECIPE.items()
    ):
        raise ValueError(
            "Retail training requires synchronous FSDP/SGLang trajectory GRPO"
        )
    if not cfg.algorithm.sampling_params.do_sample or cfg.algorithm.group_size < 2:
        raise ValueError("Retail GRPO requires stochastic sampling and group_size >= 2")
    if cfg.rollout.return_logprobs == cfg.algorithm.recompute_logprobs:
        raise ValueError("Choose exactly one source of old policy logprobs")
    if cfg.algorithm.kl_beta and not cfg.algorithm.recompute_logprobs:
        raise ValueError("Retail KL loss requires logprob recomputation")
    if cfg.rollout.enforce_eager:
        raise ValueError("Collocated SGLang training requires its memory saver")


def run(cfg: DictConfig) -> None:
    """Launch Retail ToolWorker and AgentLoop alongside RLinf training workers."""
    from rlinf.config import validate_cfg
    from rlinf.runners.agent_runner import AgentRunner
    from rlinf.scheduler import Cluster
    from rlinf.utils.placement import ModelParallelComponentPlacement
    from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor

    from . import register
    from .agent_loop import launch_retail_workers
    from .tool_worker import tool_worker_info

    validate_recipe(cfg)
    train_dataset = build_train_dataset(cfg)
    os.environ.setdefault("RLINF_EXT_MODULE", "tau2_retail")
    register()
    cfg = validate_cfg(cfg)
    cluster = Cluster(cluster_cfg=cfg.cluster)
    placement = ModelParallelComponentPlacement(cfg, cluster)
    rollout, agent, tool = launch_retail_workers(
        cfg,
        placement,
        cluster,
        weight_reload="sync",
        rollout_group_name=cfg.rollout.group_name,
        agent_group_name=cfg.agentloop.group_name,
    )
    actor = MAFSDPActor.create_group(cfg, placement).launch(
        cluster,
        name=cfg.actor.group_name,
        placement_strategy=placement.get_strategy("actor"),
    )
    runner = AgentRunner(
        cfg=cfg,
        placement=placement,
        train_dataset=train_dataset,
        val_dataset=None,
        rollout=rollout,
        inference=None,
        actor=actor,
        reward=None,
        agent_loop=agent,
        tool_workers={tool: tool_worker_info()},
    )
    runner.init_workers()
    runner.run()


@hydra.main(version_base="1.3", config_path="../configs", config_name="retail_train")
def main(cfg: DictConfig) -> None:
    """Run the Retail training recipe."""
    run(cfg)


if __name__ == "__main__":
    main()
