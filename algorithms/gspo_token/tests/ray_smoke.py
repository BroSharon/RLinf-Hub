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

"""Check concurrent RLinf extension loading in fresh, local Ray actors.

Run with RLINF_EXT_MODULE=gspo_token and the project directory on PYTHONPATH.
Use python tests/ray_smoke.py --gpu for one accelerator per actor.
"""

import argparse
import json
import os


class LossWorker:
    def ready(self):
        return os.getpid()

    def check(self, use_gpu):
        import ray
        import torch
        from omegaconf import OmegaConf
        from rlinf.algorithms.registry import (
            get_loss_agg_func,
            get_policy_loss,
            policy_loss,
        )
        from rlinf.algorithms.utils import build_policy_loss_kwargs
        from rlinf.scheduler.cluster.utils import load_user_extension_module
        from rlinf.scheduler.worker import Worker

        # Only the worker's extension loader should import the plugin.
        assert os.environ["RLINF_EXT_MODULE"] == "gspo_token"
        load_user_extension_module()
        registered = get_policy_loss("gspo_token")
        assert registered.__module__ == "gspo_token"
        load_user_extension_module()
        assert get_policy_loss("gspo_token") is registered

        device = Worker.torch_device_type if use_gpu else "cpu"
        if use_gpu:
            assert device != "cpu" and len(ray.get_gpu_ids()) == 1
        cfg = OmegaConf.create(
            {
                "loss_type": "gspo_token",
                "loss_agg_func": "seq-mean-token-mean",
                "clip_ratio_low": 0.0003,
                "clip_ratio_high": 0.0004,
                "clip_ratio_c": None,
            }
        )
        x = torch.tensor([[-2.0, -3.0]], device=device, requires_grad=True)
        loss, metrics = policy_loss(
            **build_policy_loss_kwargs(
                task_type="reasoning",
                algorithm_cfg=cfg,
                loss_agg_func=get_loss_agg_func(cfg.loss_agg_func, algorithm_cfg=cfg),
                logprobs=x,
                old_logprobs=x.detach(),
                advantages=x.new_tensor([[1.0, -1.0]]),
                loss_mask=torch.ones_like(x, dtype=torch.bool),
            )
        )
        loss.backward()
        torch.testing.assert_close(x.grad, x.new_tensor([[-0.5, 0.5]]))
        assert loss.item() == 0 and metrics["actor/ratio"].item() == 1
        assert metrics["actor/clip_fraction"].item() == 0
        for value in metrics.values():
            assert (
                value.ndim == 0 and value.device == x.device and not value.requires_grad
            )
        return {
            "pid": os.getpid(),
            "gpu_ids": ray.get_gpu_ids(),
            "module": registered.__module__,
            "loss": loss.item(),
            "grad": x.grad.tolist(),
        }


def main():
    """Start an isolated Ray runtime and check each requested actor count."""
    import ray

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 2, 8])
    args = parser.parse_args()
    if min(args.workers) < 1:
        parser.error("Each worker count must be positive")
    if os.environ.get("RLINF_EXT_MODULE") != "gspo_token":
        parser.error("Set RLINF_EXT_MODULE=gspo_token before starting the driver")

    ray.init(address="local", include_dashboard=False)
    try:
        resources = ray.cluster_resources()
        required = ["CPU", "GPU"] if args.gpu else ["CPU"]
        if any(resources.get(key, 0) < max(args.workers) for key in required):
            raise RuntimeError(f"Insufficient local Ray resources for {args.workers}")
        worker = ray.remote(num_cpus=1, num_gpus=int(args.gpu))(LossWorker)
        for count in args.workers:
            actors = [worker.remote() for _ in range(count)]
            try:
                # Wait for distinct live processes before dispatching any imports.
                pids = ray.get([actor.ready.remote() for actor in actors], timeout=120)
                assert len(set(pids)) == count
                results = ray.get(
                    [actor.check.remote(args.gpu) for actor in actors], timeout=180
                )
                assert [r["pid"] for r in results] == pids
                if args.gpu:
                    assert len({r["gpu_ids"][0] for r in results}) == count
                print(json.dumps({"workers": count, "results": results}), flush=True)
            finally:
                for actor in actors:
                    ray.kill(actor)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
