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

"""FSDP actor worker implementing VLA-MOPD multi-teacher on-policy distillation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf, open_dict
from torch import nn

from rlinf.algorithms.registry import get_policy_loss
from rlinf.config import SupportedModel
from rlinf.models import get_model
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.scheduler import Worker
from rlinf.utils.distributed import all_reduce_dict
from rlinf.utils.metric_utils import append_to_dict
from rlinf.utils.nested_dict_process import (
    put_tensor_device,
    select_nested_rows,
    split_dict_to_chunk,
)
from rlinf.utils.utils import clear_memory
from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor

from .loss import (
    build_failed_episode_mask,
    build_ode_schedule,
    compute_ode_step_mean,
    resolve_teacher_routing,
    select_train_step_indices,
)

_TEACHER_ROUTING_KEY = "opd_teacher_id"
_TEACHER_MEANS_KEY = "opd_teacher_means"
_OPD_INTERNAL_KEYS = frozenset({_TEACHER_ROUTING_KEY, _TEACHER_MEANS_KEY})


def _is_distributed() -> bool:
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def _unwrap_model(model: nn.Module) -> nn.Module:
    """Return the underlying policy module beneath FSDP or DDP wrappers."""
    current = model
    for attr in ("_fsdp_wrapped_module", "module"):
        inner = getattr(current, attr, None)
        if isinstance(inner, nn.Module):
            current = inner
    return current


def _pad_nested_rows(data: Any, target_rows: int) -> Any:
    """Repeat the first row of every tensor so the leading dim reaches ``target_rows``."""
    if torch.is_tensor(data):
        current_rows = data.shape[0]
        if current_rows >= target_rows:
            return data
        pad_count = target_rows - current_rows
        pad_indices = torch.zeros(pad_count, dtype=torch.long, device=data.device)
        return torch.cat([data, data.index_select(0, pad_indices)], dim=0)
    if isinstance(data, dict):
        return {k: _pad_nested_rows(v, target_rows) for k, v in data.items()}
    if isinstance(data, list):
        return [_pad_nested_rows(v, target_rows) for v in data]
    return data


def _zero_padded_loss_mask(
    loss_mask: torch.Tensor | None,
    *,
    original_rows: int,
    target_rows: int,
    template: torch.Tensor,
) -> torch.Tensor:
    """Ensure rows ``[original_rows:target_rows]`` have ``loss_mask=False``."""
    if loss_mask is None:
        mask = torch.ones((original_rows,), dtype=torch.bool, device=template.device)
    else:
        mask = loss_mask.bool()
    if original_rows >= target_rows:
        return mask
    pad_shape = (target_rows - original_rows, *mask.shape[1:])
    pad = torch.zeros(pad_shape, dtype=torch.bool, device=mask.device)
    return torch.cat([mask, pad], dim=0)


def _validate_opd_config(cfg: DictConfig) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate VLA-MOPD teacher entries and fail fast on unsupported actor knobs."""
    model_type = SupportedModel(cfg.actor.model.model_type)
    if model_type != SupportedModel.OPENPI:
        raise NotImplementedError(
            "EmbodiedVLAMOPDFSDPPolicy supports OpenPI models only, "
            f"got model_type={model_type.value!r}."
        )

    algorithm_cfg = cfg.algorithm
    unsupported: list[str] = []
    if float(algorithm_cfg.get("kl_beta", 0.0)) != 0.0:
        unsupported.append("algorithm.kl_beta != 0")
    if float(algorithm_cfg.get("entropy_bonus", 0.0)) != 0.0:
        unsupported.append("algorithm.entropy_bonus != 0")
    if bool(algorithm_cfg.get("recompute_logprobs", False)):
        unsupported.append("algorithm.recompute_logprobs=True")
    if bool(cfg.actor.get("enable_sft_co_train", False)):
        unsupported.append("actor.enable_sft_co_train=True")
    if not bool(cfg.actor.get("mix_envs", True)):
        unsupported.append("actor.mix_envs=False")
    for env_name, overrides in (algorithm_cfg.get("envs", None) or {}).items():
        if "loss_weight" in overrides and float(overrides["loss_weight"]) != 1.0:
            unsupported.append(f"algorithm.envs.{env_name}.loss_weight != 1.0")
    if unsupported:
        raise NotImplementedError(
            "EmbodiedVLAMOPDFSDPPolicy does not support the following "
            f"EmbodiedFSDPActor options: {', '.join(unsupported)}."
        )

    num_steps = int(cfg.actor.model.num_steps)
    timestep_fraction = float(algorithm_cfg.get("opd_timestep_fraction", 1.0))
    select_train_step_indices(num_steps, timestep_fraction)

    teacher_mbs = int(
        algorithm_cfg.get("opd_teacher_micro_batch_size", cfg.actor.micro_batch_size)
    )
    if teacher_mbs < 1:
        raise ValueError(
            f"algorithm.opd_teacher_micro_batch_size must be >= 1, got {teacher_mbs}."
        )

    raw_teachers = list(algorithm_cfg.get("opd_teachers", []) or [])
    if not raw_teachers:
        raise ValueError("algorithm.opd_teachers must contain at least one teacher.")
    teachers_cfg: list[dict[str, Any]] = []
    teacher_names: list[str] = []
    seen_names: set[str] = set()
    for idx, entry in enumerate(raw_teachers):
        entry_dict = (
            OmegaConf.to_container(entry, resolve=True)
            if isinstance(entry, DictConfig)
            else dict(entry)
        )
        raw_name = entry_dict.get("name")
        name = raw_name.strip() if isinstance(raw_name, str) else ""
        if not name:
            raise ValueError(
                f"algorithm.opd_teachers[{idx}] must define a non-empty 'name'."
            )
        if name in seen_names:
            raise ValueError(f"Duplicate teacher name {name!r} in opd_teachers.")
        raw_path = entry_dict.get("model_path")
        model_path = raw_path.strip() if isinstance(raw_path, str) else ""
        if not model_path:
            raise ValueError(
                f"algorithm.opd_teachers[{idx}] ({name!r}) must define a "
                "non-empty 'model_path'."
            )
        seen_names.add(name)
        teacher_names.append(name)
        teachers_cfg.append(entry_dict)
    return teachers_cfg, teacher_names


class EmbodiedVLAMOPDFSDPPolicy(EmbodiedFSDPActor):
    """FSDP actor worker for VLA-MOPD multi-teacher on-policy distillation.

    Each configured environment suite in ``env.train.envs`` is routed to a
    frozen OpenPI specialist (or reference SFT policy for retention) via
    ``algorithm.opd_teacher_routing``. Before student updates, each teacher
    computes detached ODE step means ``x_k - delta_k * v_teacher(x_k, s_k, c)``
    along the student's online rollout chains, reusing each observation's
    prefix KV cache across all flow steps.
    """

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)
        self._opd_teachers_cfg, self._opd_teacher_names = _validate_opd_config(cfg)
        self._opd_teacher_routing_cfg = cfg.algorithm.get("opd_teacher_routing", None)
        self.opd_timestep_fraction = float(
            cfg.algorithm.get("opd_timestep_fraction", 1.0)
        )
        self.opd_teacher_micro_batch_size = int(
            cfg.algorithm.get(
                "opd_teacher_micro_batch_size", cfg.actor.micro_batch_size
            )
        )
        self.opd_failed_episodes_only = bool(
            cfg.algorithm.get("opd_failed_episodes_only", False)
        )
        self._opd_teachers: list[nn.Module] = []
        self._teacher_routing_cache: dict[str | None, int] | None = None

    @property
    def opd_teacher_routing(self) -> dict[str | None, int]:
        """Mapping from each training env name to its teacher index."""
        if self._teacher_routing_cache is None:
            env_names = [spec.name for spec in self._rollout_geometry.layout.specs]
            self._teacher_routing_cache = resolve_teacher_routing(
                env_names,
                self._opd_teachers_cfg,
                self._opd_teacher_routing_cfg,
            )
        return self._teacher_routing_cache

    def _student_flow_geometry(self) -> tuple[int, int]:
        """Return ``(num_steps, action_chunk)`` from the student OpenPI model."""
        raw_model = _unwrap_model(self.model)
        return int(raw_model.num_steps), int(raw_model.action_chunk)

    def _build_teacher_model_cfg(self, teacher_entry: Any) -> DictConfig:
        """Clone ``actor.model`` into a frozen, LoRA-free OpenPI teacher config."""
        teacher_cfg = OmegaConf.create(
            OmegaConf.to_container(self.cfg.actor.model, resolve=True)
        )
        with open_dict(teacher_cfg):
            teacher_cfg.model_path = str(teacher_entry["model_path"])
            teacher_cfg.load_to_device = False
            teacher_cfg.is_lora = False
            teacher_cfg.lora_path = None
            teacher_cfg.lora_target_scope = None
            teacher_cfg.merge_lora_for_eval = False
            teacher_cfg.add_value_head = False
            teacher_cfg.openpi.task = "rl"
            teacher_cfg.openpi.train_expert_only = True
            teacher_cfg.openpi.noise_method = "flow_ode"
            teacher_cfg.openpi.noise_level = 0.0
            teacher_cfg.openpi.joint_logprob = False
            teacher_cfg.openpi.add_value_head = False
            norm_stats_path = teacher_entry.get(
                "norm_stats_path", teacher_entry.get("norm_stats_dir", None)
            )
            if norm_stats_path:
                data_cfg = teacher_cfg.get("openpi_data", None)
                if data_cfg is None:
                    teacher_cfg.openpi_data = {"norm_stats_path": str(norm_stats_path)}
                else:
                    teacher_cfg.openpi_data.norm_stats_path = str(norm_stats_path)
        return teacher_cfg

    def _ensure_teachers_loaded(self) -> list[nn.Module]:
        """Lazily load all frozen teacher policies on CPU."""
        if self._opd_teachers:
            return self._opd_teachers
        teachers: list[nn.Module] = []
        for idx, entry in enumerate(self._opd_teachers_cfg):
            teacher_cfg = self._build_teacher_model_cfg(entry)
            self.log_info(
                f"Loading VLA-MOPD teacher[{idx}] ({self._opd_teacher_names[idx]}) "
                f"from {teacher_cfg.model_path}"
            )
            teacher = get_model(teacher_cfg)
            teacher.eval()
            for param in teacher.parameters():
                param.requires_grad_(False)
            teacher.to("cpu")
            teachers.append(teacher)
        self._opd_teachers = teachers
        return self._opd_teachers

    @staticmethod
    def _extract_model_forward_inputs(
        forward_inputs: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            key: value
            for key, value in forward_inputs.items()
            if key not in _OPD_INTERNAL_KEYS
        }

    @Worker.timer("actor/compute_adv")
    def compute_advantages_and_returns(self) -> dict[str, float]:
        """Tag each env's batch with its routed teacher ID, then merge envs."""
        routing = self.opd_teacher_routing
        for spec in self._rollout_geometry.layout.specs:
            batch = self.env_batches[spec.name]
            rewards = batch["rewards"]
            time_dim, batch_dim = rewards.shape[:2]
            teacher_idx = routing[spec.name]
            batch["forward_inputs"][_TEACHER_ROUTING_KEY] = torch.full(
                (time_dim, batch_dim),
                teacher_idx,
                dtype=torch.long,
                device=rewards.device,
            )
            if self.opd_failed_episodes_only:
                failed_mask = build_failed_episode_mask(
                    rewards, batch.get("loss_mask", None)
                )
                existing = batch.get("loss_mask", None)
                batch["loss_mask"] = (
                    failed_mask if existing is None else (existing.bool() & failed_mask)
                )
        return super().compute_advantages_and_returns()

    @torch.no_grad()
    def _compute_teacher_means_for_subset(
        self,
        teacher_model: nn.Module,
        model_forward_inputs: dict[str, Any],
        chains: torch.Tensor,
        step_indices: list[int],
        *,
        action_chunk: int,
        env_name: str | None = None,
    ) -> torch.Tensor:
        """Compute detached teacher ODE step means reusing one prefix KV cache.

        Args:
            teacher_model: Unwrapped frozen OpenPI ``Pi0RL`` teacher on ``device``.
            model_forward_inputs: Replay observation tensors for one micro-batch.
            chains: Student rollout chains ``[B, N + 1, action_horizon, D]``.
            step_indices: Selected flow-step indices ``[k_0, ..., k_{K-1}]``.
            action_chunk: Number of executed action-chunk steps to slice.
            env_name: Optional env name for per-env OpenPI I/O transforms.

        Returns:
            FP32 tensor ``[B, K, action_chunk, model_action_dim]`` on CPU.
        """
        device = next(teacher_model.parameters()).device
        sub_inputs = put_tensor_device(model_forward_inputs, device)
        chains_dev = chains.to(device=device)
        batch_size = chains_dev.shape[0]
        num_steps = chains_dev.shape[1] - 1
        schedule = build_ode_schedule(num_steps, device=device, dtype=torch.float32)

        with self.amp_context:
            observation = teacher_model._observation_from_forward_inputs(
                sub_inputs, env_name=env_name
            )
            _, prefix_mask, kv_cache = teacher_model.build_prefix_cache(observation)
            step_means: list[torch.Tensor] = []
            for step_idx in step_indices:
                step_x_t = chains_dev[:, step_idx]
                t_val = float(schedule[step_idx].item())
                delta = float((schedule[step_idx] - schedule[step_idx + 1]).item())
                t_tensor = torch.full(
                    (batch_size,), t_val, device=device, dtype=torch.float32
                )
                suffix_act = teacher_model.run_suffix(
                    observation, step_x_t, t_tensor, kv_cache, prefix_mask
                )
                v_teacher = teacher_model.velocity_from_suffix(suffix_act)[
                    :, :action_chunk, :
                ]
                mean_k = compute_ode_step_mean(
                    step_x_t[:, :action_chunk, : v_teacher.shape[2]],
                    v_teacher,
                    delta,
                )
                step_means.append(mean_k.detach().cpu())
        return torch.stack(step_means, dim=1)

    @Worker.timer("actor/opd_teacher_targets")
    @torch.no_grad()
    def _precompute_pool_teacher_means(
        self,
        pool: dict[str, Any],
        step_indices: list[int],
        *,
        action_chunk: int,
        env_name: str | None = None,
    ) -> torch.Tensor:
        """Precompute detached teacher ODE step means for all rows in a pool."""
        forward_inputs = pool["forward_inputs"]
        chains = forward_inputs["chains"]
        teacher_ids = forward_inputs[_TEACHER_ROUTING_KEY].long().reshape(-1)
        teachers = self._ensure_teachers_loaded()
        num_teachers = len(teachers)
        if teacher_ids.numel() != chains.shape[0]:
            raise ValueError(
                f"opd_teacher_id length ({teacher_ids.numel()}) must match "
                f"chains batch size ({chains.shape[0]})."
            )
        if teacher_ids.numel() > 0:
            min_id = int(teacher_ids.min().item())
            max_id = int(teacher_ids.max().item())
            if min_id < 0 or max_id >= num_teachers:
                raise ValueError(
                    f"opd_teacher_id values must be in [0, {num_teachers - 1}], "
                    f"got range [{min_id}, {max_id}]."
                )

        total_rows = chains.shape[0]
        model_action_dim = chains.shape[-1]
        num_train_steps = len(step_indices)
        teacher_means = torch.zeros(
            (total_rows, num_train_steps, action_chunk, model_action_dim),
            dtype=torch.float32,
            device="cpu",
        )
        model_forward_inputs = self._extract_model_forward_inputs(forward_inputs)

        for teacher_idx, teacher_model in enumerate(teachers):
            matching = (teacher_ids == teacher_idx).nonzero(as_tuple=False).reshape(-1)
            if matching.numel() == 0:
                continue
            teacher_model.to(self.device)
            teacher_model.eval()
            try:
                for start in range(
                    0, matching.numel(), self.opd_teacher_micro_batch_size
                ):
                    row_idx = matching[
                        start : start + self.opd_teacher_micro_batch_size
                    ]
                    sub_inputs = select_nested_rows(model_forward_inputs, row_idx)
                    sub_chains = chains.index_select(0, row_idx)
                    sub_means = self._compute_teacher_means_for_subset(
                        teacher_model,
                        sub_inputs,
                        sub_chains,
                        step_indices,
                        action_chunk=action_chunk,
                        env_name=env_name,
                    )
                    teacher_means[row_idx] = sub_means
            finally:
                teacher_model.to("cpu")
                clear_memory(sync=False)

        return teacher_means

    def _prepare_epoch_pool(
        self,
        pool: dict[str, Any],
        *,
        epoch: int,
    ) -> tuple[dict[str, Any], int]:
        """Shuffle one pool and pad tail rows with ``loss_mask=False`` across ranks."""
        local_rows = pool["forward_inputs"]["chains"].shape[0]
        batch_size_per_rank = (
            int(self.cfg.actor.micro_batch_size) * self.gradient_accumulation
        )
        local_batches = max(1, math.ceil(local_rows / batch_size_per_rank))
        if _is_distributed():
            batches_tensor = torch.tensor(
                local_batches, device=self.device, dtype=torch.long
            )
            torch.distributed.all_reduce(
                batches_tensor, op=torch.distributed.ReduceOp.MAX
            )
            num_global_batches = int(batches_tensor.item())
        else:
            num_global_batches = local_batches

        target_rows = num_global_batches * batch_size_per_rank
        generator = torch.Generator()
        generator.manual_seed(self.cfg.actor.seed + self._rank + epoch * 9973)
        order = torch.randperm(local_rows, generator=generator)
        shuffled = select_nested_rows(pool, order)

        if target_rows > local_rows:
            loss_mask = shuffled.get("loss_mask", None)
            template = shuffled["forward_inputs"]["chains"]
            padded = _pad_nested_rows(shuffled, target_rows)
            padded["loss_mask"] = _zero_padded_loss_mask(
                loss_mask,
                original_rows=local_rows,
                target_rows=target_rows,
                template=template,
            )
            return padded, num_global_batches
        return shuffled, num_global_batches

    def _train_micro_batch(
        self,
        micro_batch: dict[str, Any],
        step_indices: list[int],
        *,
        num_micro_batches: int,
        is_last_micro_batch: bool,
        loss_accum: dict[str, float],
        env_name: str | None = None,
    ) -> None:
        """Run streamed multi-step flow-mean distillation on one micro-batch."""
        micro_batch = put_tensor_device(micro_batch, self.device)
        forward_inputs = micro_batch["forward_inputs"]
        model_forward_inputs = self._extract_model_forward_inputs(forward_inputs)
        chains = forward_inputs["chains"]
        cached_teacher_means = forward_inputs[_TEACHER_MEANS_KEY]
        teacher_ids = forward_inputs[_TEACHER_ROUTING_KEY].long().reshape(-1)
        loss_mask = micro_batch.get("loss_mask", None)

        num_steps = chains.shape[1] - 1
        schedule = build_ode_schedule(
            num_steps, device=chains.device, dtype=torch.float32
        )
        num_train_steps = len(step_indices)
        batch_size = chains.shape[0]
        loss_fn = get_policy_loss("vla_mopd")

        for out_idx, step_idx in enumerate(step_indices):
            is_very_last = is_last_micro_batch and (out_idx == num_train_steps - 1)
            backward_ctx = self.before_micro_batch(
                self.model, is_last_micro_batch=is_very_last
            )
            step_x_t = chains[:, step_idx]
            t_val = float(schedule[step_idx].item())
            delta = float((schedule[step_idx] - schedule[step_idx + 1]).item())
            step_timesteps = torch.full(
                (batch_size,), t_val, device=chains.device, dtype=torch.float32
            )
            teacher_means_k = cached_teacher_means[:, out_idx]

            with backward_ctx:
                with self.amp_context:
                    output = self.model(
                        forward_type=ForwardType.NFT,
                        forward_inputs=model_forward_inputs,
                        nft_inputs={
                            "x_t": step_x_t,
                            "timesteps": step_timesteps,
                        },
                        compute_values=False,
                        env_name=env_name,
                    )
                    student_velocity = output["v_theta"]
                    step_loss, step_info = loss_fn(
                        student_velocity=student_velocity,
                        teacher_means=teacher_means_k,
                        x_t=step_x_t,
                        delta=delta,
                        loss_mask=loss_mask,
                    )
                    scaled_loss = step_loss / float(num_train_steps * num_micro_batches)
                self.grad_scaler.scale(scaled_loss).backward()

            if step_info["opd_valid_elements"] > 0.0:
                loss_accum["opd_loss_sum"] += float(step_loss.detach().item())
                loss_accum["opd_loss_count"] += 1.0

            with torch.no_grad():
                detached_velocity = student_velocity.detach()
                for teacher_idx, teacher_name in enumerate(self._opd_teacher_names):
                    t_mask = teacher_ids == teacher_idx
                    if not bool(t_mask.any().item()):
                        continue
                    sub_loss_mask = loss_mask[t_mask] if loss_mask is not None else None
                    sub_loss, sub_info = loss_fn(
                        student_velocity=detached_velocity[t_mask],
                        teacher_means=teacher_means_k[t_mask],
                        x_t=step_x_t[t_mask],
                        delta=delta,
                        loss_mask=sub_loss_mask,
                    )
                    if sub_info["opd_valid_elements"] > 0.0:
                        loss_accum[f"teacher_{teacher_name}_sum"] += float(
                            sub_loss.item()
                        )
                        loss_accum[f"teacher_{teacher_name}_count"] += 1.0

    @Worker.timer("run_training")
    def run_training(self) -> dict[str, float]:
        """Precompute routed teacher targets and update the student policy."""
        num_steps, action_chunk = self._student_flow_geometry()
        step_indices = select_train_step_indices(num_steps, self.opd_timestep_fraction)

        # Keep student offloaded during teacher target computation when enabled.
        if self.enable_offload and not self.is_weight_offloaded:
            self.offload_param_and_grad()

        pool_env_names = self._pool_env_names or [None] * len(self.rollout_batches)
        for pool, env_name in zip(self.rollout_batches, pool_env_names, strict=True):
            pool["forward_inputs"][_TEACHER_MEANS_KEY] = (
                self._precompute_pool_teacher_means(
                    pool,
                    step_indices,
                    action_chunk=action_chunk,
                    env_name=env_name,
                )
            )

        if self.is_weight_offloaded:
            self.load_param_and_grad(self.device)
        if self.is_optimizer_offloaded:
            self.load_optimizer(self.device)

        self.model.train()
        opt_metrics: dict[str, list[float]] = {}
        loss_accum: dict[str, float] = {
            "opd_loss_sum": 0.0,
            "opd_loss_count": 0.0,
        }
        for teacher_name in self._opd_teacher_names:
            loss_accum[f"teacher_{teacher_name}_sum"] = 0.0
            loss_accum[f"teacher_{teacher_name}_count"] = 0.0

        num_micro_batches = self.gradient_accumulation
        for epoch in range(self.update_epoch):
            for pool, env_name in zip(
                self.rollout_batches, pool_env_names, strict=True
            ):
                prepared_pool, num_global_batches = self._prepare_epoch_pool(
                    pool, epoch=epoch
                )
                global_batches = split_dict_to_chunk(prepared_pool, num_global_batches)
                for global_batch in global_batches:
                    self.optimizer.zero_grad()
                    micro_batches = split_dict_to_chunk(global_batch, num_micro_batches)
                    for mb_idx, micro_batch in enumerate(micro_batches):
                        self._train_micro_batch(
                            micro_batch,
                            step_indices,
                            num_micro_batches=len(micro_batches),
                            is_last_micro_batch=(mb_idx == len(micro_batches) - 1),
                            loss_accum=loss_accum,
                            env_name=env_name,
                        )

                    grad_norm, lr_list = self.optimizer_step()
                    append_to_dict(
                        opt_metrics,
                        {
                            "actor/grad_norm": float(grad_norm),
                            "actor/lr": float(lr_list[0]),
                        },
                    )

        self.lr_scheduler.step()
        self.optimizer.zero_grad()
        self.rollout_batches = []
        clear_memory()

        reduced_opt = {
            key: float(np.mean(values)) for key, values in opt_metrics.items() if values
        }
        if _is_distributed():
            reduced_opt = all_reduce_dict(
                reduced_opt, op=torch.distributed.ReduceOp.AVG
            )
            loss_accum = all_reduce_dict(loss_accum, op=torch.distributed.ReduceOp.SUM)

        opd_loss = (
            loss_accum["opd_loss_sum"] / loss_accum["opd_loss_count"]
            if loss_accum["opd_loss_count"] > 0.0
            else 0.0
        )
        result: dict[str, float] = {
            **reduced_opt,
            "actor/opd_loss": opd_loss,
            "actor/opd_reverse_kl": opd_loss,
            "actor/opd_num_timesteps": float(len(step_indices)),
        }
        for teacher_name in self._opd_teacher_names:
            count = loss_accum[f"teacher_{teacher_name}_count"]
            if count > 0.0:
                result[f"actor/opd_teacher_{teacher_name}_loss"] = (
                    loss_accum[f"teacher_{teacher_name}_sum"] / count
                )
        return result
