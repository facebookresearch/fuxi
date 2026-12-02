# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Adapted from Show-o2 (showlab/Show-o, Copyright 2025 NUS Show Lab); the mask logic follows lucidrains/transfusion-pytorch.
"""Omni-attention masks and the attention dispatch shared by the LLM and the flow head.

Omni-attention: every token attends causally to all earlier tokens, and the
tokens of one image span additionally attend bidirectionally to each other.
The mask is available as a flex_attention ``BlockMask`` (GPU training) or as a
dense additive mask for SDPA (CPU / debugging).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import (
    BlockMask,
    create_block_mask,
    flex_attention as _flex_attention,
)

_compiled_flex_attention = None


def flex_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, block_mask: BlockMask
) -> torch.Tensor:
    """flex_attention, compiled lazily on first CUDA use; CPU runs the eager reference."""
    global _compiled_flex_attention
    if query.device.type != "cuda":
        return _flex_attention(query, key, value, block_mask=block_mask)
    if _compiled_flex_attention is None:
        _compiled_flex_attention = torch.compile(_flex_attention)
    return _compiled_flex_attention(query, key, value, block_mask=block_mask)


def attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: BlockMask | torch.Tensor | None,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Dispatch ``[B, H, L, D]`` attention: BlockMask -> flex, dense mask or None -> SDPA.

    With ``attention_mask=None`` SDPA runs causally when there is more than one
    query (single-token decode attends to the whole cache).
    """
    # SDPA's memory-efficient kernel needs contiguous inputs with a custom mask
    # (pytorch/pytorch#112577).
    if query.device.type == "cuda" and attention_mask is not None:
        query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
    is_causal = attention_mask is None and query.shape[2] > 1
    query = query.to(value.dtype)
    key = key.to(value.dtype)
    if isinstance(attention_mask, BlockMask):
        return flex_attention(query, key, value, attention_mask)
    return F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attention_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
    )


def omni_attn_mask_naive(
    B: int,
    L: int,
    modality_positions: torch.Tensor,
    device: torch.device | str,
    inverted: bool = True,
) -> torch.Tensor:
    """Dense ``[B, 1, L, L]`` omni-attention mask.

    ``modality_positions`` is ``[B, S, 2]`` of (offset, length); spans with a
    negative offset or non-positive length are padding. With ``inverted=True``
    the result is additive (0 = attend, ``iinfo(long).min`` = masked) and the
    caller casts it to the compute dtype; otherwise 1 = attend, 0 = masked.
    """
    attention_mask = torch.tril(torch.ones((B, 1, L, L), dtype=torch.long)).to(device)
    for b in range(B):
        for offset, length in modality_positions[b]:
            if offset < 0 or length <= 0:
                continue
            attention_mask[b, :, offset : offset + length, offset : offset + length] = 1
    if not inverted:
        return attention_mask
    inverted_mask = 1 - attention_mask
    return inverted_mask.masked_fill(
        inverted_mask.to(torch.bool), torch.iinfo(torch.long).min
    )


def omni_attn_mask_flexattention(
    modality_positions: torch.Tensor,
    seq_len: int,
    num_heads: int = 1,
    block_size: int = 128,
    device: torch.device | str | None = None,
) -> BlockMask:
    """flex_attention ``BlockMask``: causal OR same (non-padding) image span.

    ``modality_positions`` is ``[B, S, 2]``, ``-1`` padded, with in-bounds,
    non-overlapping spans.
    """
    if device is None:
        device = modality_positions.device
    B, N, _ = modality_positions.shape
    L = seq_len

    offs = modality_positions[..., 0].to(device, torch.int64)  # [B, N]
    lens = modality_positions[..., 1].to(device, torch.int64)  # [B, N]
    valid = offs >= 0
    t = torch.arange(L, device=device, dtype=torch.int64)[None, None, :]
    spans = (t >= offs[..., None]) & (t < (offs + lens)[..., None]) & valid[..., None]

    # Label each position with its 1-based span id (0 = not in any span).
    labels = torch.arange(1, N + 1, device=device, dtype=torch.int64)[None, :, None]
    span_id = (
        (spans.to(torch.int64) * labels).max(dim=1).values.to(torch.int32)
    )  # [B, L]

    def mask_mod(
        b: torch.Tensor, h: torch.Tensor, q: torch.Tensor, k: torch.Tensor
    ) -> torch.Tensor:
        ids = span_id[b]
        iq, ik = ids[q.to(torch.long)], ids[k.to(torch.long)]
        return (q >= k) | ((iq != 0) & (iq == ik))

    return create_block_mask(
        mask_mod,
        B=B,
        H=num_heads,
        Q_LEN=L,
        KV_LEN=L,
        device=device,
        BLOCK_SIZE=block_size,
        _compile=False,
    )


@torch.no_grad()
def step_block_mask_from_old(
    old_bm: BlockMask, new_kv_len: int, keep_elementwise: bool = False
) -> BlockMask:
    """BlockMask for one decode step (``Q_LEN=1``) attending to all ``new_kv_len`` keys.

    Reuses the block size and leading (batch, head) dims of ``old_bm``.
    """
    _, old_kv_len = old_bm.seq_lengths
    assert new_kv_len >= old_kv_len, "KV length should be non-decreasing."
    KV_BS, Q_BS = old_bm.BLOCK_SIZE
    device = old_bm.kv_indices.device

    cols_new = (new_kv_len + KV_BS - 1) // KV_BS
    leading = old_bm.kv_num_blocks.shape[:-1]
    new_max_blocks = max(old_bm.kv_indices.shape[-1], cols_new)

    kv_num_blocks = torch.zeros(
        *leading, 1, dtype=old_bm.kv_num_blocks.dtype, device=device
    )
    kv_indices = torch.zeros(
        *leading, 1, new_max_blocks, dtype=old_bm.kv_indices.dtype, device=device
    )
    kv_indices[..., 0, :cols_new] = torch.arange(
        cols_new, device=device, dtype=old_bm.kv_indices.dtype
    )
    kv_num_blocks[..., 0] = cols_new

    if keep_elementwise and getattr(old_bm, "mask_mod", None) is not None:
        mask_mod = old_bm.mask_mod
    else:

        def mask_mod(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ) -> torch.Tensor:
            # mask_mod must return a bool tensor, not a Python bool.
            return kv_idx >= kv_idx

    return BlockMask.from_kv_blocks(
        kv_num_blocks,
        kv_indices,
        BLOCK_SIZE=(KV_BS, Q_BS),
        mask_mod=mask_mod,
        seq_lengths=(1, new_kv_len),
    )
