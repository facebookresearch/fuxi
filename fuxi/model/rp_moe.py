# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""RP-MoE: Role-Pooled Mixture-of-Experts for the Qwen2 FFNs.

Every converted FFN becomes one always-on shared expert plus two disjoint
routed pools: understanding-role (U) tokens choose ``top_k`` of ``experts_u``
with ``router_u``; generation-role (G) tokens choose ``top_k`` of ``experts_g``
with ``router_g``. Routing scores are ``s = sigmoid(W_r x)`` (FP32); the
per-pool bias ``b`` only affects which experts are selected (``topk(s + b)``),
while the mixture weights use the unbiased ``s``. Biases are balanced per pool
without an auxiliary loss (DeepSeek-V3 style, see ``moe_step_end_groups``).

All experts are sparsely upcycled from the dense FFN with ``down_proj`` scaled
by 0.5, so ``0.5 F + sum_i w_i 0.5 F = F``: the converted layer reproduces the
dense FFN at initialization.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Sequence

import torch
import torch.distributed as dist
import torch.nn as nn

logger = logging.getLogger(__name__)


class TaskMaskHolder:
    """Routing state shared by all RP-MoE layers of one model.

    ``gen_mask`` ``[B, L]``: True = G token (None = all U). ``valid_mask``
    ``[B, L]``: True = real token (padding is routed as U but not counted in
    the expert loads). ``collect_load`` is enabled by the training loop only
    around the training forward.
    """

    def __init__(self) -> None:
        self.gen_mask: torch.Tensor | None = None
        self.valid_mask: torch.Tensor | None = None
        self.collect_load: bool = False

    def set(
        self, gen_mask: torch.Tensor | None, valid_mask: torch.Tensor | None
    ) -> None:
        self.gen_mask = gen_mask
        self.valid_mask = valid_mask

    def clear(self) -> None:
        self.gen_mask = None
        self.valid_mask = None


def upcycle(dense_mlp: nn.Module, count: int) -> nn.ModuleList:
    """``count`` copies of the dense FFN, each with ``down_proj`` scaled by 0.5."""
    experts = nn.ModuleList()
    for _ in range(count):
        expert = copy.deepcopy(dense_mlp)
        with torch.no_grad():
            expert.down_proj.weight.mul_(0.5)
        experts.append(expert)
    return experts


class MoEFFNTaskGroups(nn.Module):
    """Shared expert + disjoint U/G routed pools (one RP-MoE layer)."""

    def __init__(
        self,
        dense_mlp: nn.Module,
        holder: TaskMaskHolder,
        n_experts_u: int = 4,
        n_experts_g: int = 4,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        d = dense_mlp.hidden_size
        if top_k > min(n_experts_u, n_experts_g):
            raise ValueError(
                f"top_k={top_k} exceeds the smaller expert pool "
                f"(n_u={n_experts_u}, n_g={n_experts_g})."
            )
        self.n_experts_u = n_experts_u
        self.n_experts_g = n_experts_g
        self.top_k = top_k
        self._holder = holder  # plain reference, not a submodule

        self.shared = copy.deepcopy(dense_mlp)
        with torch.no_grad():
            self.shared.down_proj.weight.mul_(0.5)
        self.experts_u = upcycle(dense_mlp, n_experts_u)
        self.experts_g = upcycle(dense_mlp, n_experts_g)

        # Separate role routers; a small init breaks the symmetry between experts.
        self.router_u = nn.Linear(d, n_experts_u, bias=False)
        self.router_g = nn.Linear(d, n_experts_g, bias=False)
        with torch.no_grad():
            self.router_u.weight.normal_(mean=0.0, std=1e-3)
            self.router_g.weight.normal_(mean=0.0, std=1e-3)

        # Per-pool balancing biases (buffers, not trained by the optimizer).
        self.register_buffer("b_u", torch.zeros(n_experts_u), persistent=True)
        self.register_buffer("b_g", torch.zeros(n_experts_g), persistent=True)
        self.register_buffer(
            "load_u", torch.zeros(n_experts_u, dtype=torch.float), persistent=False
        )
        self.register_buffer(
            "load_g", torch.zeros(n_experts_g, dtype=torch.float), persistent=False
        )
        self.last_load_u: torch.Tensor | None = None
        self.last_load_g: torch.Tensor | None = None

    def _route_and_dispatch(
        self,
        x: torch.Tensor,
        out: torch.Tensor,
        token_ids: torch.Tensor,
        router: nn.Module,
        bias: torch.Tensor,
        experts: nn.ModuleList,
        load: torch.Tensor,
        count_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Route the tokens ``token_ids`` through one pool and accumulate into ``out``.

        ``count_mask`` marks which of these tokens count toward the expert load
        (padding does not); None disables counting.
        """
        n = len(experts)
        used = torch.zeros(n, dtype=torch.bool)
        if token_ids.numel() > 0:
            xg = x[token_ids]
            # Feed the router its own parameter dtype (bf16 inference casts the
            # router too), then keep the scores in FP32 for sigmoid/top-k.
            s = torch.sigmoid(
                router(xg.to(dtype=router.weight.dtype)).float()
            )  # [M, n]
            _, topk_idx = torch.topk(s + bias[None, :], k=self.top_k, dim=-1)
            s_sel = torch.gather(s, -1, topk_idx)
            w = s_sel / (s_sel.sum(-1, keepdim=True) + 1e-9)

            flat_e = topk_idx.reshape(-1)
            rep_tok = token_ids.unsqueeze(1).expand(-1, self.top_k).reshape(-1)
            flat_w = w.reshape(-1).to(out.dtype)

            if count_mask is not None and self._holder.collect_load:
                with torch.no_grad():
                    rep_ok = count_mask[:, None].expand(-1, self.top_k).reshape(-1)
                    load += torch.bincount(flat_e[rep_ok], minlength=n).float()

            for e in range(n):
                sel = (flat_e == e).nonzero(as_tuple=True)[0]
                if sel.numel() == 0:
                    continue
                used[e] = True
                ti = rep_tok[sel]
                out = out.index_add(
                    0, ti, flat_w[sel].unsqueeze(-1) * experts[e](x[ti])
                )
        else:
            if x.shape[0] == 0:
                raise RuntimeError(
                    "RP-MoE cannot preserve an empty router graph for an empty sequence"
                )
            # FSDP needs every rank to traverse the same parameter graph, but a
            # local batch can have no tokens for one pool (e.g. no G tokens in an
            # all-understanding batch). An exactly-zero one-token router probe
            # gives the idle router a zero gradient instead of no gradient,
            # without changing outputs or loads.
            router_zero = (
                router(x[:1].to(dtype=router.weight.dtype)).sum().to(dtype=out.dtype)
                * 0.0
            )
            out = out + router_zero

        # Same reason for experts: every expert not selected in this step runs a
        # zero-weight forward on one token. ``y * 0.0`` (not ``zeros_like``)
        # keeps the autograd edge, so every rank exposes the same gradients.
        ghost = torch.nonzero(~used, as_tuple=True)[0]
        if ghost.numel() > 0 and x.shape[0] > 0:
            zero_idx = torch.zeros(1, dtype=torch.long, device=x.device)
            for e in ghost.tolist():
                y = experts[e](x[:1])
                out = out.index_add(0, zero_idx, y * 0.0)
        return out

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        B, S, D = hidden_state.shape
        x = hidden_state.reshape(-1, D)
        T = x.shape[0]

        gm = self._holder.gen_mask
        if gm is None:
            is_g = torch.zeros(T, dtype=torch.bool, device=x.device)
        else:
            is_g = gm.reshape(-1).to(device=x.device, dtype=torch.bool)
            if is_g.shape[0] != T:
                raise ValueError(
                    f"MoE gen_mask has {is_g.shape[0]} tokens, expected {T}."
                )

        vm = self._holder.valid_mask
        if vm is None:
            if self._holder.collect_load:
                raise RuntimeError(
                    "MoE load collection requires a valid-token mask; refusing "
                    "to count padding as understanding tokens."
                )
            valid = torch.ones(T, dtype=torch.bool, device=x.device)
        else:
            valid = vm.reshape(-1).to(device=x.device, dtype=torch.bool)
            if valid.shape[0] != T:
                raise ValueError(
                    f"MoE valid_mask has {valid.shape[0]} tokens, expected {T}."
                )
        # Padding is routed as U (its output is masked by the losses) but not counted.
        is_g = is_g & valid

        out = self.shared(hidden_state).reshape(-1, D)
        idx_u = torch.nonzero(~is_g, as_tuple=True)[0]
        idx_g = torch.nonzero(is_g, as_tuple=True)[0]
        out = self._route_and_dispatch(
            x,
            out,
            idx_u,
            self.router_u,
            self.b_u,
            self.experts_u,
            self.load_u,
            valid[idx_u] if idx_u.numel() else None,
        )
        out = self._route_and_dispatch(
            x,
            out,
            idx_g,
            self.router_g,
            self.b_g,
            self.experts_g,
            self.load_g,
            valid[idx_g] if idx_g.numel() else None,
        )
        return out.reshape(B, S, D)


@torch.no_grad()
def moe_step_end_groups(
    moe_layers: Sequence[MoEFFNTaskGroups], gamma: float = 1e-3
) -> None:
    """Aux-loss-free bias update, once per optimizer step, separately per pool.

    Loads are summed over ranks (when ``torch.distributed`` is initialized),
    then ``b += gamma * sign(mean(load) - load)`` and ``b -= mean(b)``. Loads
    are reset; the last loads are kept in ``last_load_u`` / ``last_load_g``.
    """
    for m in moe_layers:
        for load, bias in ((m.load_u, m.b_u), (m.load_g, m.b_g)):
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(load, op=dist.ReduceOp.SUM)
            n = load.shape[0]
            if load.sum() > 0:
                bias += gamma * torch.sign(load.sum() / n - load)
                bias -= bias.mean()
        m.last_load_u, m.last_load_g = m.load_u.clone(), m.load_g.clone()
        m.load_u.zero_()
        m.load_g.zero_()


def convert_qwen_ffn_to_moe_groups(
    causal_lm: nn.Module,
    holder: TaskMaskHolder,
    n_experts_u: int = 4,
    n_experts_g: int = 4,
    top_k: int = 2,
    layer_indices: Sequence[int] | None = None,
) -> list[MoEFFNTaskGroups]:
    """Replace the FFNs of ``causal_lm.model.layers`` (all layers when ``layer_indices`` is None)."""
    layers = causal_lm.model.layers
    n_layers = len(layers)
    if layer_indices is None:
        selected = list(range(n_layers))
    else:
        selected = [int(index) for index in layer_indices]
        if len(set(selected)) != len(selected):
            raise ValueError(f"RP-MoE layer indices must be unique, got {selected}")
        if selected != sorted(selected):
            raise ValueError(f"RP-MoE layer indices must be sorted, got {selected}")
        if selected and (selected[0] < 0 or selected[-1] >= n_layers):
            raise ValueError(
                f"RP-MoE layer indices {selected} are invalid for {n_layers} layers"
            )
    made: list[MoEFFNTaskGroups] = []
    for i in selected:
        layers[i].mlp = MoEFFNTaskGroups(
            layers[i].mlp, holder, n_experts_u, n_experts_g, top_k
        )
        made.append(layers[i].mlp)
    logger.info(
        "RP-MoE: %d FFN layers -> 1 shared + U pool %d / G pool %d (top-%d each), layers %s",
        len(made),
        n_experts_u,
        n_experts_g,
        top_k,
        selected,
    )
    return made
