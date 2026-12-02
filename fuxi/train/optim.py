# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Two-group AdamW (backbone vs VAE), per-group gradient clipping and LR schedules."""

from __future__ import annotations

import math

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor, Shard

VAE_PARAM_KEY = "vision_model.vae."


def build_param_groups(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    vae_lr: float,
    vae_weight_decay: float,
) -> list[dict]:
    """Group 0: every trainable non-VAE parameter. Group 1: trainable VAE parameters.

    Frozen parameters (the VAE ``time_conv`` resamplers, which FuxiBase freezes, or a
    whole frozen VAE) are excluded; without trainable VAE parameters there is one group.
    """
    main, vae = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (vae if VAE_PARAM_KEY in name else main).append(parameter)
    groups = [{"params": main, "lr": lr, "weight_decay": weight_decay}]
    if vae:
        groups.append({"params": vae, "lr": vae_lr, "weight_decay": vae_weight_decay})
    return groups


@torch.no_grad()
def clip_grad_norm_per_group(
    parameters: list[nn.Parameter],
    max_norm: float | None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Clip one optimizer group on its own global L2 norm without materializing DTensors.

    Local squared norms of sharded DTensor gradients are summed over the (1-D, global)
    data-parallel mesh; plain or replicated gradients already hold the full tensor and
    are counted once. The all_reduce runs unconditionally, even when the group has no
    gradients on this step, so every rank issues the same collective sequence.
    Returns the pre-clip norm.
    """
    if device is None:
        device = parameters[0].device if parameters else torch.device("cpu")
    sharded_squared_norm = torch.zeros((), device=device, dtype=torch.float32)
    replicated_squared_norm = torch.zeros((), device=device, dtype=torch.float32)
    # Bucket local shards by collective semantics/device/dtype so the norm and the
    # scaling use foreach kernels (the model has thousands of parameter tensors).
    buckets: dict[tuple[bool, torch.device, torch.dtype], list[torch.Tensor]] = {}
    for parameter in parameters:
        gradient = parameter.grad
        if gradient is None:
            continue
        gradient = gradient.detach()
        is_sharded = False
        if isinstance(gradient, DTensor):
            is_sharded = any(isinstance(p, Shard) for p in gradient.placements)
            gradient = gradient.to_local()
        if gradient.numel() == 0:
            continue
        buckets.setdefault((is_sharded, gradient.device, gradient.dtype), []).append(
            gradient
        )

    for (is_sharded, _, _), gradients in buckets.items():
        norms = torch._foreach_norm(gradients, 2.0)
        contribution = torch.stack([norm.float() for norm in norms]).square().sum()
        (sharded_squared_norm if is_sharded else replicated_squared_norm).add_(
            contribution
        )

    if dist.is_initialized():
        dist.all_reduce(sharded_squared_norm, op=dist.ReduceOp.SUM)
    total_norm = (sharded_squared_norm + replicated_squared_norm).sqrt()

    if max_norm is not None and buckets:
        coefficient = (max_norm / (total_norm + 1e-6)).clamp(max=1.0)
        for (_, bucket_device, _), gradients in buckets.items():
            torch._foreach_mul_(gradients, coefficient.to(device=bucket_device))
    return total_norm


class WarmupCosineSchedule:
    """Linear warmup then cosine decay to ``min_lr_ratio``; a ``LambdaLR`` multiplier.

    ``LambdaLR`` stores the ``__dict__`` of callable objects in its state dict, so the
    curve definition is checkpointed with the step and a resumed run cannot silently
    switch to a different horizon or floor supplied by a new launch config.
    ``min_lr_ratio=1.0`` gives linear warmup followed by a constant LR.
    """

    def __init__(
        self, *, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.0
    ) -> None:
        if warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative")
        if total_steps <= 0:
            raise ValueError("total_steps must be positive")
        if warmup_steps >= total_steps:
            raise ValueError("warmup_steps must be smaller than total_steps")
        if not 0.0 <= min_lr_ratio <= 1.0:
            raise ValueError("min_lr_ratio must be in [0, 1]")
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr_ratio = min_lr_ratio

    def __call__(self, current_step: int) -> float:
        if current_step < 0:
            raise ValueError("current_step must be non-negative")
        if current_step < self.warmup_steps:
            return float(current_step) / float(max(1, self.warmup_steps))
        decay_steps = self.total_steps - self.warmup_steps
        progress = min(
            1.0, max(0.0, float(current_step - self.warmup_steps) / decay_steps)
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer, cfg
) -> torch.optim.lr_scheduler.LRScheduler:
    """``cfg.type``: ``constant`` (ConstantLR, factor 1) or ``warmup_cosine``. One scheduler scales both groups."""
    if cfg.type == "constant":
        return torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
    if cfg.type == "warmup_cosine":
        schedule = WarmupCosineSchedule(
            warmup_steps=int(cfg.warmup_steps),
            total_steps=int(cfg.total_steps),
            min_lr_ratio=float(cfg.min_lr_ratio),
        )
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=schedule)
    raise ValueError(f"Unknown lr_schedule.type {cfg.type!r}")
