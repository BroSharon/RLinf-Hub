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

import os
from dataclasses import asdict

import pytest
import ray
import torch
from playground_hub.train import (
    PlaygroundEnvWorker,
    RemoteVecEnv,
    build_environment,
    launch_worker,
)
from rlinf.scheduler import Cluster, NodePlacementStrategy


def test_remote_rollout_matches_native():
    seed = 42
    num_envs = 2
    native, _ = build_environment(num_envs, seed)
    worker = None
    try:
        worker = PlaygroundEnvWorker.create_group(num_envs, seed).launch(
            Cluster(num_nodes=1),
            name="so101_pickcube_parity",
            placement_strategy=NodePlacementStrategy([0]),
        )
        remote = RemoteVecEnv(worker, num_envs)
        for key, value in native.get_observations().items():
            torch.testing.assert_close(remote.get_observations()[key], value)

        generator = torch.Generator().manual_seed(seed)
        completed = torch.zeros(num_envs, dtype=torch.bool)
        for _ in range(native.max_episode_length + 1):
            actions = (
                torch.rand((num_envs, native.num_actions), generator=generator) * 0.1
            )
            obs, rewards, dones, infos = native.step(actions)
            remote_obs, remote_rewards, remote_dones, remote_infos = remote.step(
                actions
            )
            for key, value in obs.items():
                torch.testing.assert_close(remote_obs[key], value)
            torch.testing.assert_close(remote_rewards, rewards)
            torch.testing.assert_close(remote_dones, dones)
            torch.testing.assert_close(remote_infos["time_outs"], infos["time_outs"])
            torch.testing.assert_close(remote_infos["step_type"], infos["step_type"])
            completed |= dones.bool()
        assert completed.all()
    finally:
        try:
            native.close()
            if worker is not None:
                worker.close().wait()
        finally:
            ray.shutdown()


@pytest.mark.skipif(
    not os.environ.get("SO101_NATIVE_CHECKPOINT"),
    reason="set SO101_NATIVE_CHECKPOINT to run the single-GPU acceptance test",
)
def test_gpu_rollout_and_native_checkpoint(monkeypatch):
    from dm_env import StepType
    from mujoco_playground._src.xpu import resolve_device
    from mujoco_playground.rl.rsl_rl.train import OnPolicyRunnerTB
    from torch.utils._pytree import tree_map_only

    path = os.environ["SO101_NATIVE_CHECKPOINT"]
    rank = int(os.environ.get("SO101_WORKER_GPU_RANK", "0"))
    device = resolve_device("cuda")
    num_envs, seed = 16, 0
    worker = None
    native = None
    try:
        worker = launch_worker(num_envs, seed, device, rank)
        remote = RemoteVecEnv(worker, num_envs, device)
        native, _ = build_environment(num_envs, seed, device)
        fixed_obs = remote.get_observations()
        assert remote.num_actions == native.num_actions == 6
        assert set(fixed_obs.keys()) == {"policy", "critic"}
        assert fixed_obs.batch_size == torch.Size([num_envs])
        for key, value in native.get_observations().items():
            assert fixed_obs[key].shape == (num_envs, 24)
            assert fixed_obs[key].device.type == "cpu"
            torch.testing.assert_close(fixed_obs[key], value.cpu(), rtol=0, atol=0)

        generator = torch.Generator().manual_seed(seed)
        completed = torch.zeros(num_envs, dtype=torch.bool)
        for _ in range(native.max_episode_length + 1):
            actions = (
                torch.rand((num_envs, native.num_actions), generator=generator) * 0.1
            )
            obs, rewards, dones, infos = native.step(actions.to(device))
            got_obs, got_rewards, got_dones, got_infos = remote.step(actions)
            for key, value in obs.items():
                torch.testing.assert_close(got_obs[key], value.cpu(), rtol=0, atol=5e-6)
            torch.testing.assert_close(got_rewards, rewards.cpu(), rtol=0, atol=1e-6)
            torch.testing.assert_close(got_dones, dones.cpu(), rtol=0, atol=0)
            for key in ("time_outs", "step_type"):
                torch.testing.assert_close(
                    got_infos[key], infos[key].cpu(), rtol=0, atol=0
                )
            completed |= got_dones.bool()
        assert completed.all()

        # Only the worlds at the time limit should reset on this step.
        timeout_mask = torch.arange(num_envs) < num_envs // 2
        lengths = torch.zeros_like(native.episode_length_buf)
        lengths[timeout_mask.to(device)] = native.max_episode_length - 1
        native.episode_length_buf = lengths
        remote.episode_length_buf = lengths
        worker_step = worker.step

        def check_cpu_actions(actions):
            assert actions.device.type == "cpu"
            return worker_step(actions)

        monkeypatch.setattr(worker, "step", check_cpu_actions)
        actions = torch.zeros((num_envs, remote.num_actions), device=device)
        obs, rewards, dones, infos = native.step(actions)
        got_obs, got_rewards, got_dones, got_infos = remote.step(actions)
        torch.testing.assert_close(got_dones, dones.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(got_dones.bool(), timeout_mask)
        torch.testing.assert_close(got_infos["time_outs"], timeout_mask)
        torch.testing.assert_close(got_infos["time_outs"], infos["time_outs"].cpu())
        torch.testing.assert_close(
            got_infos["step_type"] == StepType.FIRST, timeout_mask
        )
        for key, value in obs.items():
            torch.testing.assert_close(got_obs[key], value.cpu(), rtol=0, atol=5e-6)
        torch.testing.assert_close(got_rewards, rewards.cpu(), rtol=0, atol=1e-6)

        saved = torch.load(path, weights_only=True, map_location="cpu")
        for env in (native, remote):
            runner = OnPolicyRunnerTB(
                env, asdict(remote.runner_cfg), device=device, use_bfloat16=False
            )
            runner.load(path, map_location=device)
            assert env.global_step == saved["infos"]["env_state"]["global_step"]
            assert runner.current_learning_iteration == saved["iter"]
            restored = tree_map_only(torch.Tensor, torch.Tensor.cpu, runner.alg.save())
            for key, value in restored.items():
                torch.testing.assert_close(value, saved[key], rtol=0, atol=0)
            with torch.inference_mode():
                action = runner.get_inference_policy()(fixed_obs.to(device))
                value = runner.alg.critic(fixed_obs.to(device))
            if env is native:
                native_action, native_value = action, value
            else:
                torch.testing.assert_close(action, native_action, rtol=0, atol=0)
                torch.testing.assert_close(value, native_value, rtol=0, atol=0)
    finally:
        try:
            if native is not None:
                native.close()
            if worker is not None:
                worker.close().wait()
        finally:
            ray.shutdown()
