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


"""Compare the official LIBERO sampler and the Hub adapter on one reset."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from cosmos_policy import register
from cosmos_policy.adapter import CosmosPolicyAdapter
from cosmos_policy.observation import to_cosmos_observation
from hydra import compose, initialize_config_dir


def matched_observation(env, initial_state, description, eval_cfg):
    """Compare observations from the two fixed-reset environment paths."""
    from cosmos_policy.experiments.robot.libero.libero_utils import (
        get_libero_dummy_action,
    )
    from cosmos_policy.experiments.robot.libero.run_libero_eval import (
        prepare_observation,
    )
    from rlinf.envs.sim.libero.libero_env import LiberoEnv

    env.reset()
    obs = env.set_init_state(initial_state)
    for _ in range(10):
        obs, _, _, _ = env.step(get_libero_dummy_action("cosmos"))

    native = prepare_observation(obs, resize_size=256, flip_images=True)
    hub_env = LiberoEnv(
        eval_cfg, num_envs=1, seed_offset=0, total_num_processes=1, worker_info=None
    )
    try:
        hub_input, _ = hub_env.reset()
        assert hub_env.task_ids.tolist() == list(eval_cfg.task_id_filter)
        assert hub_env.trial_ids.tolist() == [eval_cfg.specific_reset_id]
        assert hub_input["task_descriptions"] == [description]
    finally:
        hub_env.env.close()
    mapped = to_cosmos_observation(hub_input)
    for name in ("primary_image", "wrist_image"):
        np.testing.assert_array_equal(native[name], mapped[name])
    np.testing.assert_allclose(native["proprio"], mapped["proprio"], rtol=0, atol=1e-6)
    return (
        native,
        hub_input,
        float(np.max(np.abs(native["proprio"] - mapped["proprio"]))),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    config_dir = Path(__file__).resolve().parents[1] / "configs"
    os.environ["COSMOS_LIBERO_CKPT"] = str(args.checkpoint_dir.resolve())
    with initialize_config_dir(version_base="1.1", config_dir=str(config_dir)):
        recipe = compose(
            config_name="libero_10_cosmos_policy_eval",
            overrides=["+parity=libero_spatial_task0"],
        )
    eval_cfg = recipe.env.eval
    cfg = recipe.rollout.model
    adapter = CosmosPolicyAdapter(cfg)

    # Load native LIBERO after the adapter initializes the upstream resolvers.
    from cosmos_policy.experiments.robot.libero.run_libero_eval import (
        PolicyEvalConfig,
        benchmark,
        get_action,
        get_image_resize_size,
        get_libero_env,
        run_episode,
        set_seed_everywhere,
    )
    from rlinf.envs.action_utils import prepare_actions

    register()
    suite_name = eval_cfg.task_suite_name
    (task_id,) = eval_cfg.task_id_filter
    reset_id = eval_cfg.specific_reset_id
    native_cfg = PolicyEvalConfig(
        config=cfg.config_name,
        config_file=cfg.config_file,
        ckpt_path=adapter.policy_config.ckpt_path,
        dataset_stats_path=cfg.dataset_stats_path,
        t5_text_embeddings_path=cfg.t5_text_embeddings_path,
        task_suite_name=suite_name,
        seed=int(cfg.seed),
        deterministic_reset=True,
        deterministic_reset_seed=0,
        data_collection=True,
    )
    for name in (
        "use_jpeg_compression",
        "trained_with_image_aug",
        "normalize_proprio",
        "unnormalize_actions",
        "use_variance_scale",
        "num_denoising_steps_action",
        "chunk_size",
        "num_open_loop_steps",
        "deterministic",
        "flip_images",
    ):
        assert getattr(native_cfg, name) == cfg[name], name

    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(task_id)
    initial_state = suite.get_task_init_states(task_id)[reset_id]
    env, description = get_libero_env(task, native_cfg.model_family, resolution=256)
    try:
        native, hub, proprio_error = matched_observation(
            env, initial_state, description, eval_cfg
        )
    finally:
        env.close()

    def predict_native():
        set_seed_everywhere(0)
        result = get_action(
            native_cfg,
            adapter.policy,
            adapter.dataset_stats,
            {key: value.copy() for key, value in native.items()},
            description,
            seed=native_cfg.seed,
            randomize_seed=native_cfg.randomize_seed,
            num_denoising_steps_action=native_cfg.num_denoising_steps_action,
        )
        return np.asarray(result["actions"], dtype=np.float32)

    first = predict_native()
    repeat = predict_native()
    set_seed_everywhere(0)
    hub_batch, _ = adapter.predict_action_batch(hub)
    actions = hub_batch[0].numpy()
    assert tuple(hub_batch.shape) == (1, 16, 7)
    assert first.shape == repeat.shape == actions.shape == (16, 7)
    assert all(np.isfinite(chunk).all() for chunk in (first, repeat, actions))
    np.testing.assert_allclose(first, repeat, rtol=0, atol=1e-5)
    np.testing.assert_allclose(first, actions, rtol=0, atol=1e-5)
    np.testing.assert_array_equal(np.sign(first[:, -1]), np.sign(actions[:, -1]))

    executed = prepare_actions(
        raw_chunk_actions=hub_batch.clone(),
        env_type=eval_cfg.env_type,
        model_type=cfg.model_type,
        num_action_chunks=cfg.num_action_chunks,
        action_dim=cfg.action_dim,
        env_cfg=eval_cfg,
    )
    np.testing.assert_array_equal(executed, hub_batch.numpy())

    set_seed_everywhere(native_cfg.seed)
    env, description = get_libero_env(
        task, native_cfg.model_family, resolution=native_cfg.env_img_res
    )
    try:
        success, _, _, _, trace = run_episode(
            native_cfg,
            env,
            description,
            adapter.policy,
            planning_model=None,
            dataset_stats=adapter.dataset_stats,
            worker_pool=None,
            resize_size=get_image_resize_size(native_cfg.model_family),
            initial_state=initial_state,
        )
    finally:
        env.close()
    report = {
        "suite": suite_name,
        "task_id": task_id,
        "reset_id": reset_id,
        "sampling_seed": native_cfg.seed,
        "shape": list(hub_batch.shape),
        "proprio_max_abs": proprio_error,
        "native_repeat_max_abs": float(np.max(np.abs(first - repeat))),
        "native_vs_hub_max_abs": float(np.max(np.abs(first - actions))),
        "libero_action_pass_through": True,
        "native_success": bool(success),
        "native_steps": len(trace["actions"]),
    }
    encoded = json.dumps(report, indent=2) + "\n"
    (args.output_dir / "native-parity.json").write_text(encoded)
    print(encoded, end="")
    if not success:
        raise RuntimeError("The fixed-reset native LIBERO episode did not succeed")


if __name__ == "__main__":
    main()
