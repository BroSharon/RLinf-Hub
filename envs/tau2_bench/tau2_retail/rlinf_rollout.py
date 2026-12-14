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

"""Launch a frozen-checkpoint Retail rollout on RLinf's rollout backends."""

import json
import logging
import os
from typing import TYPE_CHECKING

import hydra
from omegaconf import DictConfig, OmegaConf, open_dict

if TYPE_CHECKING:
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult

logger = logging.getLogger(__name__)


def configure_placement(cfg: DictConfig) -> int:
    """Place rollout replicas using explicit placement or a default TP span."""
    width = cfg.rollout.tensor_parallel_size
    if type(width) is not int or width < 1:
        raise ValueError("rollout.tensor_parallel_size must be a positive integer")
    if not cfg.cluster.component_placement:
        with open_dict(cfg.cluster.component_placement):
            cfg.cluster.component_placement["rollout,reward"] = (
                f"0-{width - 1}" if width > 1 else "0"
            )
    return width


def run(cfg: DictConfig) -> "DynamicRolloutResult":
    """Return RLinf's packed result across SGLang or vLLM TP and DP layouts."""
    from rlinf.scheduler import Channel, Cluster
    from rlinf.utils.placement import ModelParallelEvalComponentPlacement
    from rlinf.workers.agent.tool_worker import ToolChannelInfo

    from . import register
    from .agent_loop import launch_retail_workers
    from .tool_worker import RETAIL_TOOL

    os.environ.setdefault("RLINF_EXT_MODULE", "tau2_retail")
    register()
    width = configure_placement(cfg)
    group_size = int(cfg.algorithm.get("group_size", 1))
    task = OmegaConf.to_container(cfg.task, resolve=True, throw_on_missing=True)
    cluster = Cluster(cluster_cfg=cfg.cluster)
    if cluster.num_accelerators < width:
        raise ValueError(
            f"Retail TP={width} needs {width} visible GPUs, found {cluster.num_accelerators}"
        )
    placement = ModelParallelEvalComponentPlacement(cfg, cluster)
    rollout, agent, tool = launch_retail_workers(
        cfg,
        placement,
        cluster,
        weight_reload=None,
        rollout_group_name="RetailRollout",
        agent_group_name="RetailAgent",
        single_agent_node=True,
    )
    try:
        rollout.init_worker().wait()
        generate_in, generate_out, tool_in, tool_out, results = (
            Channel.create(f"Retail{name}")
            for name in ("GenerateIn", "GenerateOut", "ToolIn", "ToolOut", "Results")
        )
        tool.init_worker(tool_in, tool_out).wait()
        agent.init_worker(
            generate_in,
            generate_out,
            {"RetailTool": ToolChannelInfo([RETAIL_TOOL], True, tool_in)},
            {RETAIL_TOOL: "RetailTool"},
            tool_out,
        ).wait()
        tool.start_server().wait()
        rollout.rollout_serverless(generate_in, generate_out)
        agent.run_agentloop_rollout_group(
            [], json.dumps(task), group_size, results
        ).wait()
        return results.get()
    finally:
        try:
            tool.stop_server().wait()
        except Exception:
            logger.warning("Failed to stop RetailTool server", exc_info=True)
        try:
            rollout.stop().wait()
        except Exception:
            logger.warning("Failed to stop RetailRollout worker", exc_info=True)


@hydra.main(version_base="1.3", config_path="../configs", config_name="retail_rollout")
def main(cfg: DictConfig) -> None:
    """Run scored Retail episodes and report the packed rollout statistics."""
    result = run(cfg)
    summary = {
        "rollout_backend": cfg.rollout.rollout_backend,
        "tensor_parallel_size": cfg.rollout.tensor_parallel_size,
        "group_size": int(cfg.algorithm.get("group_size", 1)),
        "prompt_lengths": result.prompt_lengths,
        "response_lengths": result.response_lengths,
        "rewards": result.rewards,
        "is_end": result.is_end,
        "termination_reason": result.extra_fields_traj["termination_reason"],
    }
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
