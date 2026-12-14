# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Send fixed actions through RLinf channels and verify Newton's reply."""

import asyncio

import hydra
import numpy as np
import ray
import torch
from omegaconf import DictConfig
from rlinf.scheduler import Channel, Cluster, Worker, infer_batch_size
from rlinf.utils.placement import HybridComponentPlacement

from .worker import NewtonEnvWorker

ObservationSample = tuple[torch.Tensor, torch.Tensor | None]


class FixedActionRollout(Worker):
    """Act as the rollout peer in the EnvWorker evaluation protocol."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self.cfg = cfg

    def exchange(
        self, observations: Channel, actions: Channel
    ) -> list[ObservationSample]:
        """Receive reset and step observations and return one action chunk per request."""
        env_cfg = self.cfg.env.eval
        chunk_size = self.cfg.rollout.model.num_action_chunks
        action_dim = self.cfg.rollout.model.action_dim
        num_envs = env_cfg.total_num_envs
        commands = torch.zeros((num_envs, chunk_size, action_dim), dtype=torch.float32)
        commands[0, :, 0] = 1.0

        samples = []
        for _ in range(env_cfg.max_steps_per_rollout_epoch // chunk_size):
            batch = self.recv_from(
                group_name=self.cfg.env.group_name,
                channel=observations,
                tag="eval_rollout_results",
                route_key=0,
                batch_size=num_envs,
                infer_batch_size_fn=infer_batch_size,
            )
            final = batch["final_obs"]
            samples.append(
                (batch["obs"]["states"], final["states"] if final is not None else None)
            )
            self.send_to(
                group_name=self.cfg.env.group_name,
                channel=actions,
                data=commands,
                tag="eval_rollout_results",
                route_key=0,
            )
        return samples


@hydra.main(
    version_base="1.3", config_path="../configs", config_name="worker_roundtrip"
)
def main(cfg: DictConfig) -> None:
    """Launch two RLinf Ray workers and validate the observed evaluation rollout."""
    env_cfg = cfg.env.eval
    num_envs = env_cfg.total_num_envs
    chunk_size = cfg.rollout.model.num_action_chunks
    if (
        num_envs < 2
        or cfg.rollout.pipeline_stage_num != 1
        or cfg.rollout.model.action_dim != 3
        or env_cfg.rollout_epoch != 1
        or env_cfg.max_steps_per_rollout_epoch != 3 * chunk_size
        or not chunk_size < env_cfg.max_episode_steps < 2 * chunk_size
    ):
        raise ValueError(
            "The recipe needs at least two worlds, one stage and epoch, "
            "three XYZ action chunks, and one episode ending inside the second chunk"
        )

    async def wait_for_exchange(env_result, rollout_result):
        return await asyncio.wait_for(
            asyncio.gather(env_result.async_wait(), rollout_result.async_wait()),
            timeout=120,
        )

    try:
        cluster = Cluster(cluster_cfg=cfg.cluster)
        placement = HybridComponentPlacement(cfg, cluster)
        env = NewtonEnvWorker.create_group(cfg).launch(
            cluster=cluster,
            name=cfg.env.group_name,
            placement_strategy=placement.get_strategy("env"),
            isolate_gpu=False,
        )
        rollout = FixedActionRollout.create_group(cfg).launch(
            cluster=cluster,
            name=cfg.rollout.group_name,
            placement_strategy=placement.get_strategy("rollout"),
        )
        observations = Channel.create("NewtonObservations")
        actions = Channel.create("NewtonActions")
        env.init_worker().wait()

        env_result = env.evaluate(input_channel=actions, rollout_channel=observations)
        rollout_result = rollout.exchange(observations, actions)
        [metrics], [samples] = asyncio.run(
            wait_for_exchange(env_result, rollout_result)
        )
        (initial, reset_final), (advanced, advanced_final), (reset, final) = samples

        for states in (initial, advanced, reset, final):
            if (
                states is None
                or states.shape != (num_envs, 6)
                or not torch.isfinite(states).all()
            ):
                raise RuntimeError(
                    f"Expected finite Newton states with shape ({num_envs}, 6)"
                )
        if reset_final is not None or advanced_final is not None:
            raise RuntimeError("The first chunk must finish without auto-reset")
        np.testing.assert_array_equal(reset, initial)
        np.testing.assert_allclose(final[1:, 0], initial[1:, 0], rtol=0, atol=1e-6)
        if not final[0, 0] > advanced[0, 0] > initial[0, 0]:
            raise RuntimeError("The actuated Newton world did not move forward")
        if not torch.equal(
            metrics["episode_length"],
            torch.full((num_envs,), env_cfg.max_episode_steps),
        ):
            raise RuntimeError("EnvWorker did not report one episode per world")

        print(
            f"Newton EnvWorker round trip passed on {env_cfg.device}: "
            f"{num_envs} worlds, {len(samples)} observation/action exchanges, "
            f"{num_envs} verified terminal observations and resets"
        )
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
