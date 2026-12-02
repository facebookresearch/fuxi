# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""DTensor-aware exponential moving average matching the online model's FSDP2 sharding."""

from typing import Any

import torch
import torch.nn as nn


def _local(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


class ShardedEMA(torch.nn.Module):
    """EMA with the same FSDP2 sharding as the online model.

    The state-dict layout matches ``torch.optim.swa_utils.AveragedModel``:
    ``module.*`` plus ``n_averaged``.
    """

    def __init__(
        self,
        module: nn.Module,
        ema_decay: float,
        use_buffers: bool,
        use_lit: bool,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.module = module
        self.register_buffer(
            "n_averaged", torch.zeros((), dtype=torch.long, device=device)
        )
        self.ema_decay = ema_decay
        self.use_buffers = use_buffers
        self.use_lit = use_lit

    @torch.no_grad()
    def update_parameters(self, online: nn.Module) -> None:
        update_index = int(self.n_averaged.item()) + 1
        decay = self.ema_decay
        if self.use_lit:
            decay = min(decay, (1.0 + update_index) / (10.0 + update_index))

        ema_params = dict(self.module.named_parameters())
        online_params = dict(online.named_parameters())
        if ema_params.keys() != online_params.keys():
            raise RuntimeError("EMA and online model parameter layouts differ")
        for name, ema_parameter in ema_params.items():
            ema_local = _local(ema_parameter)
            online_local = _local(online_params[name]).detach()
            if update_index == 1:
                ema_local.copy_(online_local)
            else:
                ema_local.mul_(decay).add_(online_local, alpha=1.0 - decay)

        if self.use_buffers:
            ema_buffers = dict(self.module.named_buffers())
            online_buffers = dict(online.named_buffers())
            for name, ema_buffer in ema_buffers.items():
                if name == "n_averaged" or name not in online_buffers:
                    continue
                ema_local = _local(ema_buffer)
                online_local = _local(online_buffers[name]).detach()
                if update_index == 1 or not torch.is_floating_point(ema_local):
                    ema_local.copy_(online_local)
                else:
                    ema_local.mul_(decay).add_(online_local, alpha=1.0 - decay)

        self.n_averaged.add_(1)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.module(*args, **kwargs)
