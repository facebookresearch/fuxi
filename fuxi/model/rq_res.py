# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""RQ-Res: Role-Queried Attention Residuals for the Qwen2 decoder.

Block Attention Residuals (Attention Residuals, Kimi Team, arXiv:2603.15031,
Sections 3.2 / 4.2 and Algorithm 1) with role-specific readout queries:

* the ``2L`` sublayers (attention and FFN) are split into blocks; a completed
  block contributes the sum of its sublayer updates, never a cumulative state;
* before each sublayer, every token reads its input from the sources
  ``{h0, b_1..b_{j-1}, p_n}`` with ``softmax_i(q^T RMSNorm(s_i))``, where ``q`` is
  the U or G query of the token's role (no ``1/sqrt(d)`` factor);
* all inter-block readouts of one block are evaluated together (phase 1) and the
  evolving intra-block partial sum ``p_n`` is merged by an exact online-softmax
  update (phase 2);
* a final readout over ``{h0, b_1..b_B}`` with its own U/G query pair feeds the
  final RMSNorm, the LM head and the flow head.

The per-readout RMSNorm weight is shared by U and G and folded into the
query, so normalized keys are never materialized. With zero queries every
readout is the plain average of its sources, i.e. the standard residual state up
to a scale that the following RMSNorm removes.
"""

from __future__ import annotations

import logging
import types

import torch
import torch.nn.functional as F
from fuxi.model.qwen2 import KVCache, ModelOutput, Qwen2Model

logger = logging.getLogger(__name__)


def convert_to_rq_res(model: Qwen2Model, num_blocks: int = 7) -> None:
    """Convert ``model`` in place to RQ-Res with ``num_blocks`` blocks.

    A ``L``-layer Qwen2 has ``2L`` sublayer readouts plus one final readout.
    Blocks have equal size with any remainder assigned to the last block.
    Registers ``bar_q_u``/``bar_q_g`` (zeros) and ``bar_norm_weight`` (ones),
    each ``[2L + 1, hidden]``, on ``model`` and adds ``set_bar_routing`` /
    ``set_bar_stats_masks``.
    """
    depth = len(model.layers)
    if not 1 <= num_blocks <= depth:
        raise ValueError(
            f"num_blocks must be in [1, {depth}] for this Qwen model, got {num_blocks}."
        )

    base_size, remainder = divmod(depth, num_blocks)
    ranges: list[tuple[int, int]] = []
    start = 0
    for block_index in range(num_blocks):
        block_size = base_size + (remainder if block_index == num_blocks - 1 else 0)
        ranges.append((start, start + block_size))
        start += block_size

    reference = model.layers[0].input_layernorm.weight
    hidden_size = model.config.hidden_size
    query_count = 2 * depth + 1
    factory = {"device": reference.device, "dtype": reference.dtype}
    model.bar_block_ranges = ranges
    model.bar_q_u = torch.nn.Parameter(torch.zeros(query_count, hidden_size, **factory))
    model.bar_q_g = torch.nn.Parameter(torch.zeros(query_count, hidden_size, **factory))
    model.bar_norm_weight = torch.nn.Parameter(
        torch.ones(query_count, hidden_size, **factory)
    )
    model.bar_norm_eps = float(model.config.rms_norm_eps)

    # Keep every decoder layer as the call boundary: FSDP gathers a layer's
    # parameters in its pre-forward hook, so the model-level forward must call
    # the layer module rather than its children.
    for decoder_layer in model.layers:
        decoder_layer.forward = types.MethodType(
            _rq_res_decoder_layer_forward, decoder_layer
        )

    model._bar_gen_mask = None
    model._bar_stats_mask_u = None
    model._bar_stats_mask_g = None
    model._last_attnres_w_u = None
    model._last_attnres_w_g = None
    model._last_attnres_score_u = None
    model._last_attnres_score_g = None
    model.set_bar_routing = types.MethodType(_set_bar_routing, model)
    model.set_bar_stats_masks = types.MethodType(_set_bar_stats_masks, model)
    model.forward_real = types.MethodType(_rq_res_forward_real, model)
    logger.info(
        "RQ-Res: depth=%d, blocks=%s, readout queries=%d", depth, ranges, query_count
    )


def _set_bar_routing(self, gen_mask: torch.Tensor | None) -> None:
    """``gen_mask`` ``[B, L]``: True selects the G query; None means all U."""
    self._bar_gen_mask = gen_mask


def _set_bar_stats_masks(
    self, mask_u: torch.Tensor | None, mask_g: torch.Tensor | None
) -> None:
    """Optional token masks for the final-readout weight statistics (disabled when both are None)."""
    self._bar_stats_mask_u = mask_u
    self._bar_stats_mask_g = mask_g


def masked_depth_mean(values: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Average ``[depth, B, L]`` values over the selected tokens (zeros for an empty mask)."""
    if mask is None:
        return values.mean(dim=(1, 2))
    selected = mask.to(device=values.device, dtype=torch.bool)
    if selected.shape != values.shape[1:]:
        raise ValueError(
            f"RQ-Res stats mask shape {tuple(selected.shape)} does not match "
            f"batch/sequence shape {tuple(values.shape[1:])}."
        )
    count = selected.sum()
    summed = (values * selected.unsqueeze(0).to(values.dtype)).sum(dim=(1, 2))
    mean = summed / count.clamp_min(1).to(values.dtype)
    return torch.where(count > 0, mean, torch.zeros_like(mean))


def _selected_normalized_logits(
    source: torch.Tensor,
    queries_u: torch.Tensor,
    queries_g: torch.Tensor,
    gen_mask: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Role-selected ``q^T RMSNorm(source)`` without materializing normalized keys.

    Args:
        source: ``[B, L, D]`` raw source tensor.
        queries_u, queries_g: ``[R, D]`` (or ``[D]``) query banks that already
            include the per-readout RMSNorm weight.
        gen_mask: ``[B, L]``; True positions use the G queries.

    Returns:
        FP32 logits of shape ``[R, B, L]``. Both banks share one GEMM and the
        role is selected on the logits; the RMS reduction runs in FP32.
    """
    if source.ndim != 3:
        raise ValueError(f"Expected source [B,S,D], got {tuple(source.shape)}")
    if queries_u.ndim == 1:
        queries_u = queries_u.unsqueeze(0)
    if queries_g.ndim == 1:
        queries_g = queries_g.unsqueeze(0)
    if queries_u.shape != queries_g.shape:
        raise ValueError(
            f"U/G query shapes differ: {tuple(queries_u.shape)} vs {tuple(queries_g.shape)}"
        )
    if queries_u.shape[-1] != source.shape[-1]:
        raise ValueError(
            f"Query hidden size {queries_u.shape[-1]} does not match source "
            f"hidden size {source.shape[-1]}"
        )
    if gen_mask.shape != source.shape[:2]:
        raise ValueError(
            f"Generation mask shape {tuple(gen_mask.shape)} does not match "
            f"source tokens {tuple(source.shape[:2])}"
        )

    query_count = queries_u.shape[0]
    query_bank = torch.cat((queries_u, queries_g), dim=0).to(
        device=source.device, dtype=source.dtype
    )
    dots = F.linear(source, query_bank)
    dots_u, dots_g = dots.split(query_count, dim=-1)
    selected_dots = torch.where(
        gen_mask.to(device=source.device, dtype=torch.bool).unsqueeze(-1),
        dots_g,
        dots_u,
    )
    l2_norm = torch.linalg.vector_norm(
        source, ord=2, dim=-1, keepdim=True, dtype=torch.float32
    )
    inverse_rms = torch.rsqrt(l2_norm.square() / float(source.shape[-1]) + float(eps))
    return (selected_dots.float() * inverse_rms).movedim(-1, 0)


def _inter_block_phase(
    completed_blocks: tuple[torch.Tensor, ...],
    queries_u: torch.Tensor,
    queries_g: torch.Tensor,
    gen_mask: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Algorithm 1 phase 1: all readouts of a block over the completed sources.

    Returns ``(outputs [R, B, L, D], log_normalizer [R, B, L], logits [R, N, B, L])``.
    """
    if not completed_blocks:
        raise ValueError("RQ-Res requires at least the embedding source")
    logits = torch.stack(
        [
            _selected_normalized_logits(source, queries_u, queries_g, gen_mask, eps)
            for source in completed_blocks
        ],
        dim=1,
    )
    weights = torch.softmax(logits, dim=1)
    values = torch.stack(completed_blocks, dim=0)
    outputs = torch.einsum("rnbs,nbsd->rbsd", weights.to(dtype=values.dtype), values)
    log_normalizer = torch.logsumexp(logits, dim=1)
    return outputs, log_normalizer, logits


def _merge_partial_online(
    inter_output: torch.Tensor,
    inter_log_normalizer: torch.Tensor,
    partial_sum: torch.Tensor,
    query_u: torch.Tensor,
    query_g: torch.Tensor,
    gen_mask: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Algorithm 1 phase 2: exactly merge the intra-block partial sum by online softmax."""
    partial_logit = _selected_normalized_logits(
        partial_sum, query_u, query_g, gen_mask, eps
    ).squeeze(0)
    partial_weight = torch.sigmoid(partial_logit - inter_log_normalizer)
    weight = partial_weight.to(dtype=inter_output.dtype).unsqueeze(-1)
    return inter_output + weight * (partial_sum - inter_output)


def _rq_res_decoder_layer_forward(
    self,
    partial_sum: torch.Tensor | None,
    attention_inter_output: torch.Tensor,
    attention_inter_lse: torch.Tensor,
    mlp_inter_output: torch.Tensor,
    mlp_inter_lse: torch.Tensor,
    attention_query_u: torch.Tensor,
    attention_query_g: torch.Tensor,
    mlp_query_u: torch.Tensor,
    mlp_query_g: torch.Tensor,
    gen_mask: torch.Tensor,
    norm_eps: float,
    attention_mask,
    position_ids: torch.Tensor,
    past_key_value: KVCache | None,
    use_cache: bool,
    cache_position: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, KVCache | None]:
    """Decoder-layer forward under RQ-Res; returns the updated block partial sum."""
    if partial_sum is None:
        attention_input = attention_inter_output
    else:
        attention_input = _merge_partial_online(
            attention_inter_output,
            attention_inter_lse,
            partial_sum,
            attention_query_u,
            attention_query_g,
            gen_mask,
            norm_eps,
        )
    attention_delta, _, present_key_value = self.self_attn(
        hidden_states=self.input_layernorm(attention_input),
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_value=past_key_value,
        use_cache=use_cache,
        cache_position=cache_position,
        position_embeddings=position_embeddings,
    )
    partial_sum = (
        attention_delta if partial_sum is None else partial_sum + attention_delta
    )
    mlp_input = _merge_partial_online(
        mlp_inter_output,
        mlp_inter_lse,
        partial_sum,
        mlp_query_u,
        mlp_query_g,
        gen_mask,
        norm_eps,
    )
    partial_sum = partial_sum + self.mlp(self.post_attention_layernorm(mlp_input))
    return partial_sum, present_key_value


def _route_mask(
    model: Qwen2Model, completed_blocks: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    gen_mask = model._bar_gen_mask
    if gen_mask is None:
        sample = completed_blocks[0]
        gen_mask = torch.zeros(sample.shape[:2], device=sample.device, dtype=torch.bool)
    return gen_mask


def _run_block(
    model: Qwen2Model,
    completed_blocks: tuple[torch.Tensor, ...],
    start: int,
    end: int,
    attention_mask,
    position_ids: torch.Tensor,
    past_key_values: KVCache | None,
    cache_position: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    use_cache: bool,
) -> tuple[torch.Tensor, KVCache | None]:
    query_start, query_end = 2 * start, 2 * end
    norm_weight = model.bar_norm_weight[query_start:query_end]
    gen_mask = _route_mask(model, completed_blocks)
    queries_u = model.bar_q_u[query_start:query_end] * norm_weight
    queries_g = model.bar_q_g[query_start:query_end] * norm_weight
    inter_outputs, inter_lse, _ = _inter_block_phase(
        completed_blocks, queries_u, queries_g, gen_mask, model.bar_norm_eps
    )

    partial_sum = None
    present_key_value = None
    for readout_index, layer_index in enumerate(range(start, end)):
        attn, mlp = 2 * readout_index, 2 * readout_index + 1
        partial_sum, present_key_value = model.layers[layer_index](
            partial_sum,
            inter_outputs[attn],
            inter_lse[attn],
            inter_outputs[mlp],
            inter_lse[mlp],
            queries_u[attn],
            queries_g[attn],
            queries_u[mlp],
            queries_g[mlp],
            gen_mask,
            model.bar_norm_eps,
            attention_mask,
            position_ids,
            past_key_values,
            use_cache,
            cache_position,
            position_embeddings,
        )
    if partial_sum is None:
        raise RuntimeError(f"Empty RQ-Res block range [{start}, {end}).")
    return partial_sum, present_key_value


def _run_block_checkpointed(
    model: Qwen2Model,
    completed_blocks: tuple[torch.Tensor, ...],
    start: int,
    end: int,
    attention_mask,
    position_ids: torch.Tensor,
    past_key_values: KVCache | None,
    cache_position: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    partial_sum, _ = _run_block(
        model,
        completed_blocks,
        start,
        end,
        attention_mask,
        position_ids,
        past_key_values,
        cache_position,
        position_embeddings,
        False,
    )
    return partial_sum


def _final_readout(
    model: Qwen2Model, completed_blocks: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    final = model.bar_q_u.shape[0] - 1
    norm_weight = model.bar_norm_weight[final : final + 1]
    outputs, _, logits = _inter_block_phase(
        completed_blocks,
        model.bar_q_u[final : final + 1] * norm_weight,
        model.bar_q_g[final : final + 1] * norm_weight,
        _route_mask(model, completed_blocks),
        model.bar_norm_eps,
    )
    if model._bar_stats_mask_u is not None or model._bar_stats_mask_g is not None:
        selected_logits = logits.squeeze(0).detach()
        selected_weights = torch.softmax(selected_logits, dim=0)
        model._last_attnres_w_u = masked_depth_mean(
            selected_weights, model._bar_stats_mask_u
        ).float()
        model._last_attnres_w_g = masked_depth_mean(
            selected_weights, model._bar_stats_mask_g
        ).float()
        model._last_attnres_score_u = masked_depth_mean(
            selected_logits, model._bar_stats_mask_u
        ).float()
        model._last_attnres_score_g = masked_depth_mean(
            selected_logits, model._bar_stats_mask_g
        ).float()
    return outputs.squeeze(0)


def _rq_res_forward_real(
    self: Qwen2Model,
    hidden_states: torch.Tensor,
    attention_mask,
    position_ids: torch.Tensor,
    past_key_values: KVCache | None,
    use_cache: bool,
    cache_position: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    output_hidden_states: bool,
) -> ModelOutput:
    """RQ-Res replacement of ``Qwen2Model.forward_real``.

    With ``output_hidden_states`` the returned ``hidden_states`` are
    ``(h0, b_1, ..., b_B, final_normed)``, not per-layer states.
    Gradient checkpointing wraps whole blocks.
    """
    completed_blocks: list[torch.Tensor] = [hidden_states]
    for start, end in self.bar_block_ranges:
        completed = tuple(completed_blocks)
        if self.gradient_checkpointing and self.training:
            partial_sum = self._gradient_checkpointing_func(
                _run_block_checkpointed,
                self,
                completed,
                start,
                end,
                attention_mask,
                position_ids,
                past_key_values,
                cache_position,
                position_embeddings,
            )
        else:
            partial_sum, _ = _run_block(
                self,
                completed,
                start,
                end,
                attention_mask,
                position_ids,
                past_key_values,
                cache_position,
                position_embeddings,
                use_cache,
            )
        completed_blocks.append(partial_sum)

    hidden_states = self.norm(_final_readout(self, tuple(completed_blocks)))
    return ModelOutput(
        last_hidden_state=hidden_states,
        past_key_values=past_key_values if use_cache else None,
        hidden_states=(
            tuple(completed_blocks) + (hidden_states,) if output_hidden_states else None
        ),
    )
