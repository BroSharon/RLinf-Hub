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

"""Verify Cosmos Policy registration and checkpoint inference in Ray workers."""

import json
import os
from pathlib import Path

import ray
from omegaconf import DictConfig, OmegaConf

MODULE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_CONFIG = MODULE_ROOT / "configs" / "cosmos_policy.yaml"
DEFAULT_SMOKE_TASK = "put both the alphabet soup and the tomato sauce in the basket"

WORKERS = int(os.environ.get("COSMOS_POLICY_RAY_WORKERS", "2"))
WORKER_ENV = {
    "PYTHONPATH": str(MODULE_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
    "RLINF_EXT_MODULE": "cosmos_policy",
    "TOKENIZERS_PARALLELISM": "false",
}
for key in ("HF_HOME", "HF_ENDPOINT", "LD_LIBRARY_PATH"):
    if os.environ.get(key):
        WORKER_ENV[key] = os.environ[key]


def load_model_config(path: Path) -> DictConfig:
    """Load the model fragment used by the smoke test."""
    cfg = OmegaConf.load(path)
    if not isinstance(cfg, DictConfig) or cfg.get("model_type") != "cosmos_policy":
        raise ValueError(
            f"COSMOS_POLICY_CONFIG={path} must point to a model YAML with "
            "'model_type: cosmos_policy'. Use configs/cosmos_policy.yaml "
            "or a local copy of it."
        )
    return cfg


@ray.remote(num_gpus=1, num_cpus=1, runtime_env={"env_vars": WORKER_ENV})
def run_worker(rank: int, task: str, cfg: DictConfig) -> dict:
    import time

    import torch
    from rlinf.config import SupportedModel
    from rlinf.models import get_model
    from rlinf.scheduler.cluster import load_user_extension_module

    # Use RLinf's extension loader; do not register the builder manually.
    load_user_extension_module()
    registered = SupportedModel.get("cosmos_policy")
    cfg.load_to_device = False

    torch.cuda.reset_peak_memory_stats()
    model = get_model(cfg)
    if model is None:
        raise RuntimeError("get_model returned None for cosmos_policy")
    model = model.to("cuda").eval()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count == 0:
        raise RuntimeError("The adapter has no registered model parameters")
    if any(parameter.device.type != "cuda" for parameter in model.parameters()):
        raise RuntimeError("The adapter contains parameters outside CUDA")

    observation = {
        "states": torch.zeros(1, 8),
        "main_images": torch.zeros(1, 256, 256, 3, dtype=torch.uint8),
        "wrist_images": torch.zeros(1, 256, 256, 3, dtype=torch.uint8),
        "task_descriptions": [task],
    }
    with torch.inference_mode():
        warm_actions, _ = model.predict_action_batch(observation, mode="eval")
        torch.cuda.synchronize()
        start = time.perf_counter()
        actions, result = model.predict_action_batch(observation, mode="eval")
        torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - start) * 1000

    expected = (1, int(cfg.chunk_size), int(cfg.action_dim))
    for output in (warm_actions, actions):
        if tuple(output.shape) != expected:
            raise RuntimeError(f"Expected action shape {expected}, got {output.shape}")
        if output.device.type != "cpu" or output.dtype != torch.float32:
            raise RuntimeError("Actions must be CPU FP32")
        if not output.is_contiguous() or not torch.isfinite(output).all():
            raise RuntimeError("Actions must be contiguous and finite")
    if result["prev_logprobs"] is not None or result["prev_values"] is not None:
        raise RuntimeError(
            "Inference-only output must not fabricate logprobs or values"
        )
    if result["forward_inputs"]["action"].shape != (1, cfg.chunk_size * cfg.action_dim):
        raise RuntimeError("Flattened action payload has the wrong shape")

    return {
        "rank": rank,
        "pid": os.getpid(),
        "registered_value": registered.value,
        "ext_module_env": os.environ.get("RLINF_EXT_MODULE"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu": torch.cuda.get_device_name(0),
        "shape": list(actions.shape),
        "dtype": str(actions.dtype),
        "finite": True,
        "parameter_count": parameter_count,
        "latency_ms": latency_ms,
        "peak_memory_mib": torch.cuda.max_memory_allocated() / 1024**2,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }


def main() -> None:
    """Run a private Ray head and release only the actors created by this test."""
    import torch

    config_path = Path(os.environ.get("COSMOS_POLICY_CONFIG", DEFAULT_MODEL_CONFIG))
    cfg = load_model_config(config_path.expanduser())
    task = os.environ.get("COSMOS_POLICY_SMOKE_TASK", DEFAULT_SMOKE_TASK)
    if WORKERS < 1:
        raise ValueError("COSMOS_POLICY_RAY_WORKERS must be at least 1")
    if torch.cuda.device_count() < WORKERS:
        raise RuntimeError(f"{WORKERS} workers require {WORKERS} visible CUDA GPUs")

    ray.init(
        address="local",
        num_cpus=WORKERS,
        num_gpus=WORKERS,
        include_dashboard=False,
        runtime_env={"env_vars": WORKER_ENV},
    )
    try:
        results = ray.get(
            [run_worker.remote(rank, task, cfg) for rank in range(WORKERS)],
            timeout=600,
        )
        if len({item["pid"] for item in results}) != WORKERS:
            raise RuntimeError("Each smoke worker must run in an independent process")
        for item in results:
            if item["registered_value"] != "cosmos_policy":
                raise RuntimeError(f"Worker {item['rank']} did not register the policy")
        print("RAY_RESULTS=" + json.dumps(results, indent=2))
        print("RAY_SMOKE_OK")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
