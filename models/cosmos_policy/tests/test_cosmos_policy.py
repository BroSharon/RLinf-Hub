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
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import numpy as np
import pytest
import rlinf
import torch
from cosmos_policy.adapter import CosmosPolicyAdapter
from cosmos_policy.observation import to_cosmos_observation
from omegaconf import DictConfig, OmegaConf
from omegaconf.basecontainer import BaseContainer
from rlinf.models.embodiment.base_policy import ForwardType


@pytest.fixture(autouse=True)
def isolate_omegaconf_resolvers(monkeypatch):
    # Upstream imports register global resolvers; stubs do not run that setup.
    # Give each test its own registry and restore the original on teardown.
    monkeypatch.setattr(BaseContainer, "_resolvers", BaseContainer._resolvers.copy())


@pytest.fixture
def upstream(monkeypatch):
    # Replace only official loading/sampling functions; exercise the real adapter.
    vendor = ModuleType("cosmos_policy.experiments.robot.cosmos_utils")
    policy = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.Dropout())
    vendor.get_model = Mock(return_value=(policy, None))
    vendor.load_dataset_stats = Mock(return_value={})
    vendor.init_t5_text_embeddings_cache = Mock()
    vendor.get_action = Mock(return_value={"actions": np.zeros((16, 7))})
    monkeypatch.setitem(
        sys.modules, "cosmos_policy.experiments.robot.cosmos_utils", vendor
    )
    cfg = OmegaConf.load(
        Path(__file__).resolve().parents[1] / "configs/cosmos_policy.yaml"
    )
    return vendor, policy, cfg


@pytest.fixture
def adapter_sampler(upstream):
    vendor, _, cfg = upstream
    model = CosmosPolicyAdapter(cfg)
    observation = {
        "states": torch.zeros(1, 8),
        "main_images": torch.zeros(1, 4, 4, 3, dtype=torch.uint8),
        "wrist_images": torch.zeros(1, 4, 4, 3, dtype=torch.uint8),
        "task_descriptions": ["open the drawer"],
    }
    return model, vendor, observation


def test_observation_hwc_and_float_range():
    obs = to_cosmos_observation(
        {
            "states": torch.tensor([[1, 2, 3, 0, 0, np.pi, 4, 5]]),
            "main_images": torch.arange(24, dtype=torch.uint8).reshape(1, 2, 4, 3),
            "wrist_images": torch.ones(1, 224, 224, 3),
            "task_descriptions": ["open the drawer"],
        }
    )
    assert obs["primary_image"].shape == (2, 4, 3)
    np.testing.assert_array_equal(obs["primary_image"][0, 0], [9, 10, 11])
    assert obs["wrist_image"].dtype == np.uint8
    assert obs["wrist_image"].min() == 255
    np.testing.assert_allclose(obs["proprio"], [4, 5, 1, 2, 3, 0, 0, 1, 0], atol=1e-6)


@pytest.mark.parametrize(
    ("dtype", "pixels", "expected"),
    [
        (np.int16, [-1, 127, 256], [0, 127, 255]),
        (np.uint16, [0, 255, 512], [0, 255, 255]),
    ],
)
def test_observation_clips_integer_images_before_cast(dtype, pixels, expected):
    image = np.array(pixels, dtype=dtype).reshape(1, 1, 3)
    obs = to_cosmos_observation(
        {
            "proprio": np.zeros(9, dtype=np.float32),
            "primary_image": image,
            "wrist_image": image,
            "task_description": "open the drawer",
        }
    )
    for key in ("primary_image", "wrist_image"):
        assert obs[key].dtype == np.uint8
        assert obs[key].flags.c_contiguous
        np.testing.assert_array_equal(obs[key][0, 0], expected)


def test_observation_preserves_three_row_hwc_and_converts_chw():
    primary = np.arange(3 * 8 * 3, dtype=np.uint8).reshape(3, 8, 3)[:, ::2]
    wrist = np.arange(2 * 4 * 3, dtype=np.uint8).reshape(2, 4, 3)
    obs = to_cosmos_observation(
        {
            "proprio": np.zeros(9, dtype=np.float32),
            "primary_image": primary,
            "wrist_image": wrist.transpose(2, 0, 1),
            "task_description": "open the drawer",
        }
    )
    for key, expected in (("primary_image", primary), ("wrist_image", wrist)):
        assert obs[key].dtype == np.uint8
        assert obs[key].flags.c_contiguous
        np.testing.assert_array_equal(obs[key], expected)


@pytest.mark.parametrize(
    ("precision", "torch_dtype"),
    [("bf16", torch.bfloat16), ("bf16", None), (None, None)],
)
def test_supported_inference_precision(upstream, precision, torch_dtype):
    vendor, policy, cfg = upstream
    cfg.precision = precision
    model = CosmosPolicyAdapter(cfg, torch_dtype)
    assert model.policy is policy
    vendor.get_model.assert_called_once()


@pytest.mark.parametrize(
    ("precision", "torch_dtype"),
    [
        ("bf16", torch.float16),
        ("bf16", torch.float32),
        ("fp16", None),
        ("fp32", None),
    ],
)
def test_unsupported_inference_precision_fails_before_loading(
    upstream, precision, torch_dtype
):
    vendor, _, cfg = upstream
    cfg.precision = precision
    with pytest.raises(ValueError, match="precision: bf16"):
        CosmosPolicyAdapter(cfg, torch_dtype)
    vendor.load_dataset_stats.assert_not_called()
    vendor.get_model.assert_not_called()
    vendor.init_t5_text_embeddings_cache.assert_not_called()


def test_action_chunk_shape_and_finite(adapter_sampler):
    model, vendor, observation = adapter_sampler
    expected = np.arange(16 * 7, dtype=np.float64).reshape(16, 7)
    vendor.get_action.return_value = {"actions": list(expected)}
    actions, result = model.predict_action_batch(observation)
    assert actions.shape == (1, 16, 7)
    assert actions.dtype == torch.float32
    assert actions.device.type == "cpu"
    assert actions.is_contiguous()
    torch.testing.assert_close(actions[0], torch.from_numpy(expected).float())
    assert result["forward_inputs"]["action"].shape == (1, 112)
    assert result["prev_logprobs"] is None
    assert result["prev_values"] is None


@pytest.mark.parametrize("shape", [(15, 7), (2, 16, 7)])
def test_invalid_action_rejected(adapter_sampler, shape):
    model, vendor, observation = adapter_sampler
    vendor.get_action.return_value = {"actions": np.zeros(shape)}
    with pytest.raises(ValueError, match="Expected Cosmos action chunk"):
        model.predict_action_batch(observation)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_non_finite_action_rejected(adapter_sampler, value):
    model, vendor, observation = adapter_sampler
    actions = np.zeros((16, 7))
    actions[0, 0] = value
    vendor.get_action.return_value = {"actions": actions}
    with pytest.raises(ValueError, match="non-finite action chunk"):
        model.predict_action_batch(observation)


@pytest.mark.parametrize("batch_size", [1, 250])
def test_adapter_preserves_every_environment(upstream, batch_size):
    vendor, policy, cfg = upstream
    seen = []

    def sample(policy_config, model, stats, obs, task, **kwargs):
        assert model is policy
        assert "batch_size" not in kwargs
        index = int(obs["proprio"][2])
        assert task == f"task-{index}"
        assert obs["primary_image"][0, 0, 0] == index
        assert obs["wrist_image"][0, 0, 0] == index
        seen.append(index)
        return {"actions": np.full((16, 7), index, dtype=np.float32)}

    vendor.get_action.side_effect = sample
    model = CosmosPolicyAdapter(cfg)
    indices = torch.arange(batch_size)
    states = torch.zeros(batch_size, 8)
    states[:, 0] = indices
    observations = {
        "states": states,
        "main_images": indices[:, None, None, None].expand(-1, 2, 2, 3),
        "wrist_images": indices[:, None, None, None].expand(-1, 2, 2, 3),
        "task_descriptions": [f"task-{i}" for i in range(batch_size)],
    }
    actions, result = model.predict_action_batch(observations)
    assert actions.shape == (batch_size, 16, 7)
    assert seen == list(range(batch_size))
    torch.testing.assert_close(actions[:, 0, 0], indices.float())
    assert result["forward_inputs"]["action"].shape == (batch_size, 112)


def test_adapter_manages_upstream_model(adapter_sampler):
    model, vendor, observation = adapter_sampler
    policy = model.policy
    assert list(model.parameters()) == list(policy.parameters())
    assert set(model.state_dict()) == {"policy.0.weight", "policy.0.bias"}
    model.predict_action_batch(observation)
    assert vendor.get_action.call_args.args[1] is policy

    model.to(dtype=torch.float64)
    assert next(policy.parameters()).dtype == torch.float64
    model.eval()
    assert not policy.training
    assert not policy[1].training
    model.requires_grad_(False)
    assert all(not parameter.requires_grad for parameter in policy.parameters())

    saved = {name: value.clone() for name, value in model.state_dict().items()}
    with torch.no_grad():
        policy[0].weight.zero_()
        policy[0].bias.zero_()
    model.load_state_dict(saved)
    torch.testing.assert_close(policy[0].weight, saved["policy.0.weight"])
    torch.testing.assert_close(policy[0].bias, saved["policy.0.bias"])

    model.to("meta")
    assert next(policy.parameters()).device.type == "meta"


def test_upstream_resource_paths_and_sampling_config(adapter_sampler):
    model, vendor, observation = adapter_sampler
    vendor.load_dataset_stats.assert_called_once_with(
        model.policy_config.dataset_stats_path
    )
    vendor.init_t5_text_embeddings_cache.assert_called_once_with(
        model.policy_config.t5_text_embeddings_path
    )
    assert vendor.get_model.call_args.args[0] is model.policy_config
    assert model.policy_config.ckpt_path == "nvidia/Cosmos-Policy-LIBERO-Predict2-2B"
    model.predict_action_batch(observation)
    assert vendor.get_action.call_args.args[0] is model.policy_config
    assert vendor.get_action.call_args.kwargs["seed"] == 195
    assert vendor.get_action.call_args.kwargs["num_denoising_steps_action"] == 5
    assert not vendor.get_action.call_args.kwargs[
        "generate_future_state_and_value_in_parallel"
    ]


@pytest.mark.parametrize("flag", ["calculate_logprobs", "calculate_values"])
def test_unsupported_rollout_outputs_rejected(adapter_sampler, flag):
    model, vendor, observation = adapter_sampler
    with pytest.raises(NotImplementedError, match="logprobs or values"):
        model.predict_action_batch(observation, **{flag: True})
    vendor.get_action.assert_not_called()


def test_training_rejected(adapter_sampler):
    model, _, _ = adapter_sampler
    with pytest.raises(NotImplementedError, match="PPO/GRPO replay"):
        model.default_forward()
    with pytest.raises(NotImplementedError, match="Unsupported"):
        model(forward_type=ForwardType.SFT)


def _fresh_process_env() -> dict[str, str]:
    hub_model = Path(__file__).resolve().parents[1]
    rlinf_root = Path(rlinf.__file__).resolve().parents[1]
    return dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        HYDRA_FULL_ERROR="1",
        PYTHONPATH=os.pathsep.join([str(hub_model), str(rlinf_root)]),
        EMBODIED_PATH=str(rlinf_root / "examples/embodiment"),
        RLINF_EXT_MODULE="cosmos_policy",
    )


def test_extension_loads_in_fresh_process(tmp_path):
    script = """
import sys
from rlinf.config import SupportedModel
from rlinf.scheduler.cluster import load_user_extension_module
from rlinf import models

core_builder = models._MODEL_REGISTRY["openpi"]
try:
    SupportedModel.get("cosmos_policy")
except NotImplementedError:
    pass
else:
    raise AssertionError("A fresh process must not inherit Cosmos registration")
load_user_extension_module()
builder = models._MODEL_REGISTRY["cosmos_policy"]
load_user_extension_module()
assert SupportedModel.get("cosmos_policy").value == "cosmos_policy"
assert models._MODEL_REGISTRY["cosmos_policy"] is builder
assert models._MODEL_REGISTRY["openpi"] is core_builder
assert "cosmos_policy.experiments.robot.cosmos_utils" not in sys.modules
print("EXTENSION_LOAD_OK")
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script],
        check=False,
        cwd=tmp_path,
        env=_fresh_process_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "EXTENSION_LOAD_OK" in result.stdout


@pytest.mark.parametrize("enable_callback", [True, False])
def test_hydra_callback_registers_driver(tmp_path, enable_callback):
    hub_model = Path(__file__).resolve().parents[1]
    # Use Hydra's actual job lifecycle without patching RLinf or starting Ray.
    script = """
import hydra
from rlinf.config import SupportedModel

@hydra.main(version_base="1.1", config_path=None, config_name=None)
def main(cfg):
    assert cfg.rollout.model.model_type == "cosmos_policy"
    SupportedModel.get(cfg.rollout.model.model_type)
    print("DRIVER_REGISTERED_ON_JOB_START")

main()
"""
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            script,
            "--config-path",
            str(hub_model / "configs"),
            "--config-name",
            "libero_10_cosmos_policy_eval",
            f"hydra.run.dir={tmp_path}",
            "hydra.output_subdir=null",
            f"runner.logger.log_path={tmp_path}",
            *([] if enable_callback else ["~hydra.callbacks.register_cosmos_policy"]),
        ],
        check=False,
        cwd=tmp_path,
        env=_fresh_process_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    if enable_callback:
        assert result.returncode == 0, result.stdout + result.stderr
        assert "DRIVER_REGISTERED_ON_JOB_START" in result.stdout
    else:
        assert result.returncode != 0
        assert "Model Type: cosmos_policy not supported" in result.stderr
        assert "DRIVER_REGISTERED_ON_JOB_START" not in result.stdout


def test_model_fragment_and_eval_overrides(monkeypatch):
    from hydra import compose, initialize_config_dir

    hub_model = Path(__file__).resolve().parents[1]
    rlinf_root = Path(rlinf.__file__).resolve().parents[1]
    monkeypatch.setenv("EMBODIED_PATH", str(rlinf_root / "examples/embodiment"))
    fragment = OmegaConf.load(hub_model / "configs/cosmos_policy.yaml")
    assert fragment.model_path == "nvidia/Cosmos-Policy-LIBERO-Predict2-2B"
    assert fragment.num_open_loop_steps == fragment.num_action_chunks == 16
    with initialize_config_dir(
        version_base="1.1", config_dir=str(hub_model / "configs")
    ):
        cfg = compose(
            config_name="libero_10_cosmos_policy_eval",
            overrides=[
                "rollout.model.model_path=/tmp/cosmos-model.pt",
                "rollout.model.dataset_stats_path=/tmp/cosmos-stats.json",
                "rollout.model.t5_text_embeddings_path=/tmp/cosmos-t5.pkl",
            ],
        )
    assert cfg.env.eval.env_type == "libero"
    assert cfg.env.eval.task_suite_name == "libero_10"
    assert cfg.rollout.model.model_type == "cosmos_policy"
    assert cfg.rollout.model.model_path == "/tmp/cosmos-model.pt"
    assert cfg.rollout.model.dataset_stats_path == "/tmp/cosmos-stats.json"
    assert cfg.rollout.model.t5_text_embeddings_path == "/tmp/cosmos-t5.pkl"
    assert cfg.rollout.model.num_open_loop_steps == cfg.rollout.model.num_action_chunks
    assert cfg.rollout.model.config_file == "cosmos_policy/config/config.py"


def test_single_task_profile_resolves_local_assets(monkeypatch, tmp_path):
    from hydra import compose, initialize_config_dir

    hub_model = Path(__file__).resolve().parents[1]
    core_config = Path(rlinf.__file__).resolve().parents[1] / "examples/embodiment"
    monkeypatch.setenv("EMBODIED_PATH", str(core_config))
    monkeypatch.setenv("COSMOS_LIBERO_CKPT", str(tmp_path))
    with initialize_config_dir(
        version_base="1.1", config_dir=str(hub_model / "configs")
    ):
        cfg = compose(
            config_name="libero_10_cosmos_policy_eval",
            overrides=["+parity=libero_spatial_task0"],
        )
    assert cfg.env.eval.task_suite_name == "libero_spatial"
    assert cfg.env.eval.task_id_filter == [0] and cfg.env.eval.specific_reset_id == 0
    assert cfg.env.eval.num_steps_wait == 10 and cfg.env.eval.total_num_envs == 1
    assert cfg.env.eval.use_fixed_reset_state_ids
    assert cfg.env.eval.use_ordered_reset_state_ids and cfg.env.eval.reset_gripper_open
    assert not cfg.env.eval.auto_reset and cfg.env.eval.early_stop_on_done
    assert cfg.rollout.model.model_path == str(tmp_path)
    assert cfg.rollout.model.dataset_stats_path == str(
        tmp_path / "libero_dataset_statistics.json"
    )
    assert cfg.rollout.model.t5_text_embeddings_path == str(
        tmp_path / "libero_t5_embeddings.pkl"
    )


@pytest.mark.parametrize("rotation", [[0, 0, 0], [0.3, -0.4, 0.5]])
def test_proprio_conversion_matches_rotation_reference(adapter_sampler, rotation):
    from scipy.spatial.transform import Rotation

    model, vendor, observation = adapter_sampler
    observation["states"][0] = torch.tensor([1, 2, 3, *rotation, 0.04, -0.03])
    model.predict_action_batch(observation)
    expected = np.concatenate(
        ([0.04, -0.03, 1, 2, 3], Rotation.from_rotvec(rotation).as_quat())
    )
    np.testing.assert_allclose(
        vendor.get_action.call_args.args[3]["proprio"], expected, atol=1e-6
    )


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("channels_first", [False, True])
def test_camera_orientation_and_layout(adapter_sampler, flip, channels_first):
    model, vendor, observation = adapter_sampler
    raw = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    rlinf_image = raw[::-1, ::-1].copy()
    tensor = torch.from_numpy(rlinf_image)
    if channels_first:
        tensor = tensor.permute(2, 0, 1)
    observation["main_images"] = tensor.unsqueeze(0)
    observation["wrist_images"] = tensor.unsqueeze(0)
    model.policy_config.flip_images = flip
    model.predict_action_batch(observation)
    transformed = vendor.get_action.call_args.args[3]
    expected = raw[::-1] if flip else raw
    for key in ("primary_image", "wrist_image"):
        np.testing.assert_array_equal(transformed[key], expected)
        assert transformed[key].dtype == np.uint8
        assert transformed[key].flags.c_contiguous


@pytest.mark.parametrize(
    ("key", "value", "error"),
    [
        ("states", torch.zeros(0, 8), "non-empty states batch"),
        ("states", torch.zeros(8), "non-empty states batch"),
        ("states", torch.zeros(1, 7), "Expected 9D Cosmos proprioception"),
        ("task_descriptions", [], "Task descriptions must match"),
        ("main_images", torch.zeros(2, 4, 4, 3), "main_images must match"),
        ("wrist_images", torch.zeros(2, 4, 4, 3), "wrist_images must match"),
        ("main_images", torch.zeros(1, 4, 4, 2), "must have three channels"),
    ],
)
def test_invalid_observations_fail_before_sampling(adapter_sampler, key, value, error):
    model, vendor, observation = adapter_sampler
    observation[key] = value
    with pytest.raises(ValueError, match=error):
        model.predict_action_batch(observation)
    vendor.get_action.assert_not_called()


def test_optional_sampling_arguments_use_upstream_defaults(upstream):
    vendor, _, cfg = upstream
    for name in ("seed", "num_denoising_steps_action", "randomize_seed"):
        if name in cfg:
            del cfg[name]
    used = []

    def sample(
        policy_config,
        policy,
        stats,
        observation,
        task,
        seed=1,
        randomize_seed=False,
        num_denoising_steps_action=5,
        generate_future_state_and_value_in_parallel=True,
        worker_id=0,
        batch_size=1,
    ):
        used.append(
            (seed, randomize_seed, num_denoising_steps_action, worker_id, batch_size)
        )
        assert not generate_future_state_and_value_in_parallel
        return {"actions": np.zeros((16, 7))}

    vendor.get_action.side_effect = sample
    model = CosmosPolicyAdapter(cfg)
    observation = {
        "states": torch.zeros(1, 8),
        "main_images": torch.zeros(1, 4, 4, 3, dtype=torch.uint8),
        "wrist_images": torch.zeros(1, 4, 4, 3, dtype=torch.uint8),
        "task_descriptions": ["open the drawer"],
    }
    model.predict_action_batch(observation)
    assert used == [(1, False, 5, 0, 1)]
    for name in (
        "seed",
        "randomize_seed",
        "num_denoising_steps_action",
        "worker_id",
        "batch_size",
    ):
        assert name not in vendor.get_action.call_args.kwargs


def test_external_policy_and_sampling_options_are_forwarded(upstream):
    vendor, _, cfg = upstream
    cfg.seed = 196
    cfg.randomize_seed = True
    cfg.num_denoising_steps_action = 3
    cfg.use_jpeg_compression = False
    cfg.use_variance_scale = True
    model = CosmosPolicyAdapter(cfg)
    assert vendor.get_model.call_args.args[0] is model.policy_config
    assert model.policy_config.suite == cfg.suite
    assert model.policy_config.config == cfg.config_name
    assert model.policy_config.config_file == cfg.config_file
    assert not model.policy_config.use_jpeg_compression
    assert model.policy_config.use_variance_scale
    assert model.sampling_kwargs == {
        "seed": 196,
        "randomize_seed": True,
        "num_denoising_steps_action": 3,
    }


@pytest.mark.parametrize("suite", ["robocasa", "aloha"])
def test_unsupported_suite_fails_before_model_loading(upstream, suite):
    vendor, _, cfg = upstream
    cfg.suite = suite
    with pytest.raises(NotImplementedError, match="observation mapping"):
        CosmosPolicyAdapter(cfg)
    vendor.get_model.assert_not_called()
    vendor.get_action.assert_not_called()


def test_policy_config_is_dictconfig_and_resolves_input_interpolation(upstream):
    vendor, _, cfg = upstream
    cfg.t5_text_embeddings_path = "${model_path}/libero_t5_embeddings.pkl"
    cfg.seed = "${num_action_chunks}"
    before = OmegaConf.to_container(cfg, resolve=False)
    model = CosmosPolicyAdapter(cfg)
    assert isinstance(model.policy_config, DictConfig)
    assert vendor.get_model.call_args.args[0] is model.policy_config
    assert model.policy_config.ckpt_path == cfg.model_path
    assert model.policy_config.t5_text_embeddings_path == (
        cfg.model_path + "/libero_t5_embeddings.pkl"
    )
    assert model.sampling_kwargs["seed"] == cfg.num_action_chunks
    assert OmegaConf.to_container(cfg, resolve=False) == before
    model.policy_config.use_jpeg_compression = False
    assert cfg.use_jpeg_compression


@pytest.mark.parametrize("through_rlinf", [False, True])
def test_snapshot_directory_resolves_checkpoint_file(
    upstream, tmp_path, monkeypatch, through_rlinf
):
    from cosmos_policy import register
    from rlinf import models

    vendor, policy, cfg = upstream
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    checkpoint = snapshot / "Cosmos-Policy-LIBERO-Predict2-2B.pt"
    checkpoint.touch()
    (snapshot / "config.json").write_text("{}")
    if through_rlinf:
        register()
        monkeypatch.setattr(
            "huggingface_hub.snapshot_download", lambda **kwargs: str(snapshot)
        )
        cfg.load_to_device = False
        original = OmegaConf.to_container(cfg, resolve=False)
        model = models.get_model(cfg)
    else:
        cfg.model_path = str(snapshot)
        original = OmegaConf.to_container(cfg, resolve=False)
        model = CosmosPolicyAdapter(cfg)
    assert model.policy is policy
    assert vendor.get_model.call_args.args[0].ckpt_path == str(checkpoint)
    assert OmegaConf.to_container(cfg, resolve=False) == original


def test_local_checkpoint_file_is_passed_directly(upstream, tmp_path):
    vendor, _, cfg = upstream
    checkpoint = tmp_path / "custom-policy.pt"
    checkpoint.touch()
    cfg.model_path = str(checkpoint)
    CosmosPolicyAdapter(cfg)
    assert vendor.get_model.call_args.args[0].ckpt_path == str(checkpoint)


def test_model_directory_without_checkpoint_fails_before_loading(upstream, tmp_path):
    vendor, _, cfg = upstream
    cfg.model_path = str(tmp_path)
    with pytest.raises(FileNotFoundError, match="No .pt checkpoint"):
        CosmosPolicyAdapter(cfg)
    vendor.get_model.assert_not_called()


def test_model_directory_with_multiple_checkpoints_requires_file_path(
    upstream, tmp_path
):
    vendor, _, cfg = upstream
    (tmp_path / "first.pt").touch()
    (tmp_path / "second.pt").touch()
    cfg.model_path = str(tmp_path)
    with pytest.raises(ValueError, match="Multiple .pt checkpoints"):
        CosmosPolicyAdapter(cfg)
    vendor.get_model.assert_not_called()
