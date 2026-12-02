# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Adapted from Show-o2 (showlab/Show-o, NUS Show Lab); the adaLN-Zero flow-head design follows TUNA (arXiv:2512.02014); the timestep embedding follows openai/glide-text2im.
"""Flow head: adaLN-Zero modulated Transformer blocks that predict the velocity.

Each block modulates only the image spans with the timestep embedding (text
tokens get shift = scale = 0 and gate = 1, i.e. a plain pre-norm block).
Attention uses q/k RMSNorm, 3D RoPE on image tokens (the time slot at the start
of a span is excluded) and Llama-3-scaled 1D RoPE on the remaining tokens.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from fuxi.model.omni_attention import attention
from fuxi.model.qwen2 import (
    apply_rotary_pos_emb,
    Qwen2MLP,
    Qwen2RMSNorm,
    Qwen2RotaryEmbedding,
    repeat_kv,
)
from torch import nn

# The flow head uses the same RMSNorm as the LLM (default eps 1e-6).
RMSNorm = Qwen2RMSNorm


@dataclass
class DiffusionHeadConfig:
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    intermediate_size: int
    max_position_embeddings: int = 131072
    head_dim: int = 64
    hidden_act: str = "silu"
    rms_norm_eps: float = 1e-5
    attention_dropout: float = 0.0
    # Llama-3-scaled 1D RoPE for text tokens.
    rope_theta: float = 500000.0
    rope_scaling: dict = field(
        default_factory=lambda: {
            "rope_type": "llama3",
            "factor": 32.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
        }
    )


def llama3_rope_inv_freq(config: DiffusionHeadConfig) -> torch.Tensor:
    """Llama-3 scaled RoPE inverse frequencies, as in transformers."""
    dim = config.head_dim
    inv_freq = 1.0 / (
        config.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim)
    )
    scaling = config.rope_scaling
    factor = scaling["factor"]
    low_freq_factor = scaling["low_freq_factor"]
    high_freq_factor = scaling["high_freq_factor"]
    old_context_len = scaling["original_max_position_embeddings"]
    low_freq_wavelen = old_context_len / low_freq_factor
    high_freq_wavelen = old_context_len / high_freq_factor

    wavelen = 2 * math.pi / inv_freq
    inv_freq_llama = torch.where(
        wavelen > low_freq_wavelen, inv_freq / factor, inv_freq
    )
    smooth_factor = (old_context_len / wavelen - low_freq_factor) / (
        high_freq_factor - low_freq_factor
    )
    smoothed_inv_freq = (
        1 - smooth_factor
    ) * inv_freq_llama / factor + smooth_factor * inv_freq_llama
    is_medium_freq = ~(wavelen < high_freq_wavelen) * ~(wavelen > low_freq_wavelen)
    return torch.where(is_medium_freq, smoothed_inv_freq, inv_freq_llama)


def rope(pos: torch.Tensor, dim: int, theta: int) -> torch.Tensor:
    """``[n] -> [n, dim/2, 2, 2]`` rotation matrices."""
    assert dim % 2 == 0
    scale = torch.arange(0, dim, 2, dtype=pos.dtype, device=pos.device) / dim
    omega = 1.0 / (theta**scale)
    out = torch.einsum("n,d->nd", pos, omega)
    out = torch.stack(
        [torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1
    )
    return out.reshape(*out.shape[:-1], 2, 2).float()


def build_rope(
    latent_shape: list[int], patch_size: int, attention_head_dim: int
) -> torch.Tensor:
    """3D RoPE for a ``[T, H, W]`` latent: ``[T*h*w, head_dim/2, 2, 2]``.

    The head dim is split 1/4 (t), 3/8 (h), 3/8 (w); theta = 10000.
    """
    dim_t = attention_head_dim // 4
    dim_h = attention_head_dim // 8 * 3
    dim_w = attention_head_dim // 8 * 3
    assert (
        dim_t + dim_h + dim_w == attention_head_dim
    ), f"{dim_t + dim_h + dim_w} != {attention_head_dim}"

    latent_t = latent_shape[0]
    latent_h = latent_shape[1] // patch_size
    latent_w = latent_shape[2] // patch_size
    visual_ids = torch.zeros(latent_t, latent_h, latent_w, 3)
    visual_ids[..., 0] = visual_ids[..., 0] + torch.arange(latent_t)[:, None, None]
    visual_ids[..., 1] = visual_ids[..., 1] + torch.arange(latent_h)[None, :, None]
    visual_ids[..., 2] = visual_ids[..., 2] + torch.arange(latent_w)[None, None, :]
    visual_ids = visual_ids.reshape(-1, 3)
    return torch.cat(
        [
            rope(visual_ids[..., 0], dim_t, 10_000),
            rope(visual_ids[..., 1], dim_h, 10_000),
            rope(visual_ids[..., 2], dim_w, 10_000),
        ],
        dim=-3,
    )


def apply_rope_image3d_text1d(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    modality_positions: torch.Tensor | None,
    rope_3d: torch.Tensor,
    cos_1d: torch.Tensor,
    sin_1d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 1D RoPE to non-span tokens and 3D RoPE to image tokens, in place.

    ``query_states``/``key_states`` are ``[B, H, L, Dh]``; ``modality_positions``
    is ``[B, S, 2]`` (offset, length) where the first token of a span is the
    timestep slot, which gets neither rotation.
    """
    if modality_positions is None:
        return query_states, key_states

    B, H, L, Dh = query_states.shape
    device = query_states.device
    meta = 1  # timestep slot at the start of every span

    def _apply_rope3d_slice(
        q_slice: torch.Tensor, k_slice: torch.Tensor, rope_slice: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, Hq, Sq, Dh = q_slice.shape
        _, Hk, Sk, _ = k_slice.shape
        S = min(Sq, Sk, rope_slice.size(0))
        q = q_slice.narrow(2, 0, S).contiguous().reshape(1, Hq, S, Dh // 2, 2)
        k = k_slice.narrow(2, 0, S).contiguous().reshape(1, Hk, S, Dh // 2, 2)
        R = rope_slice.narrow(0, 0, S).unsqueeze(0).unsqueeze(0)
        # (..., 1, 2) x (..., 2, 2) -> (..., 2)
        q_rot = torch.matmul(q.unsqueeze(-2), R).squeeze(-2).reshape(1, Hq, S, Dh)
        k_rot = torch.matmul(k.unsqueeze(-2), R).squeeze(-2).reshape(1, Hk, S, Dh)
        out_q = q_slice.clone()
        out_k = k_slice.clone()
        out_q[:, :, :S, :] = q_rot
        out_k[:, :, :S, :] = k_rot
        return out_q, out_k

    spans = [modality_positions[b].tolist() for b in range(B)]

    text_masks = []
    for b in range(B):
        text_mask = torch.ones(L, dtype=torch.bool, device=device)
        for offset, length in spans[b]:
            seg_start = max(0, int(offset))
            seg_end = max(seg_start, min(L, int(offset + max(length, meta))))
            if seg_start < seg_end:
                text_mask[seg_start:seg_end] = False
        text_masks.append(text_mask)
    text_mask = torch.stack(text_masks, dim=0)

    if cos_1d.dim() == 2:
        cos_1d = cos_1d.unsqueeze(0)
        sin_1d = sin_1d.unsqueeze(0)
    if cos_1d.size(0) == 1 and B > 1:
        cos_1d = cos_1d.expand(B, -1, -1)
        sin_1d = sin_1d.expand(B, -1, -1)
    for b in range(B):
        idx = torch.nonzero(text_mask[b], as_tuple=False).flatten()
        q_txt = query_states.narrow(0, b, 1).index_select(2, idx)
        k_txt = key_states.narrow(0, b, 1).index_select(2, idx)
        cos_b = cos_1d.narrow(0, b, 1).index_select(1, idx)
        sin_b = sin_1d.narrow(0, b, 1).index_select(1, idx)
        q_rot, k_rot = apply_rotary_pos_emb(q_txt, k_txt, cos_b, sin_b)
        query_states[b, :, idx, :] = q_rot.squeeze(0)
        key_states[b, :, idx, :] = k_rot.squeeze(0)

    for b in range(B):
        for offset, length in spans[b]:
            # Kept for parity with the trained checkpoints: a padding span (-1, -1)
            # gives negative slice bounds here, so the leading tokens of that sample
            # get an extra 3D rotation (only in padded multi-image batches).
            img_start = int(offset + meta)
            img_end = min(L, int(offset + length))
            use_len = min(img_end - img_start, rope_3d.size(0))
            q_img = query_states[
                b : b + 1, :, img_start : img_start + use_len, :
            ].contiguous()
            k_img = key_states[
                b : b + 1, :, img_start : img_start + use_len, :
            ].contiguous()
            q_img_rot, k_img_rot = _apply_rope3d_slice(
                q_img, k_img, rope_3d[:use_len].to(device)
            )
            query_states[b, :, img_start : img_start + use_len, :] = q_img_rot.squeeze(
                0
            )
            key_states[b, :, img_start : img_start + use_len, :] = k_img_rot.squeeze(0)

    return query_states, key_states


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``x * (1 + scale) + shift`` in FP32."""
    input_dtype = x.dtype
    x = x.to(torch.float32)
    shift = shift.to(torch.float32)
    scale = scale.to(torch.float32)
    if len(x.shape) != len(shift.shape):
        return (x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)).to(input_dtype)
    return (x * (1 + scale) + shift).to(input_dtype)


def _scatter_to_spans(
    values: torch.Tensor,
    like: torch.Tensor,
    fill: float,
    modality_positions: torch.Tensor,
):
    """Broadcast per-span rows ``values[b * S + j]`` over span ``j`` of sample ``b``; ``fill`` elsewhere."""
    out = torch.full_like(like, fill)
    for i, modality_batch in enumerate(modality_positions):
        for j, (offset, length) in enumerate(modality_batch):
            out[i, offset : offset + length] = values[
                i * modality_positions.size(1) + j
            ]
    return out


class Attention(nn.Module):
    """Flow-head self-attention with q/k RMSNorm and image-3D / text-1D RoPE."""

    def __init__(self, config: DiffusionHeadConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.attention_dropout = config.attention_dropout
        self.q_proj = nn.Linear(
            self.hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, self.hidden_size, bias=False
        )
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.rotary_emb = Qwen2RotaryEmbedding(llama3_rope_inv_freq(config))

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        position_ids: torch.Tensor | None = None,
        rope_3d: torch.Tensor | None = None,
        modality_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.size()
        query_states = (
            self.q_proj(hidden_states)
            .view(bsz, q_len, -1, self.head_dim)
            .transpose(1, 2)
        )
        key_states = (
            self.k_proj(hidden_states)
            .view(bsz, q_len, -1, self.head_dim)
            .transpose(1, 2)
        )
        value_states = (
            self.v_proj(hidden_states)
            .view(bsz, q_len, -1, self.head_dim)
            .transpose(1, 2)
        )
        query_states = self.q_norm(query_states)
        key_states = self.k_norm(key_states)
        # Without image latents (rope_3d is None) no RoPE is applied at all.
        if rope_3d is not None:
            cos, sin = self.rotary_emb(value_states, position_ids)
            query_states, key_states = apply_rope_image3d_text1d(
                query_states, key_states, modality_positions, rope_3d, cos, sin
            )
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
        attn_output = attention(
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
        )
        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, q_len, -1)
        return self.o_proj(attn_output)


class ModulatedAttentionBlock(nn.Module):
    """adaLN-Zero Transformer block; modulation is applied only inside image spans."""

    def __init__(self, config: DiffusionHeadConfig, layer_idx: int) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Attention(config, layer_idx)
        self.mlp = Qwen2MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(config.hidden_size, 6 * config.hidden_size, bias=True)
        )
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        adaln_input: torch.Tensor,
        attention_mask=None,
        position_ids: torch.Tensor | None = None,
        rope_3d: torch.Tensor | None = None,
        modality_positions: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor]:
        """``adaln_input`` has one row per span (``B * S``); extra kwargs (unused cache args) are ignored."""
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(adaln_input).chunk(6, dim=1)
        )
        shift_msa = _scatter_to_spans(shift_msa, hidden_states, 0.0, modality_positions)
        scale_msa = _scatter_to_spans(scale_msa, hidden_states, 0.0, modality_positions)
        gate_msa = _scatter_to_spans(gate_msa, hidden_states, 1.0, modality_positions)
        shift_mlp = _scatter_to_spans(shift_mlp, hidden_states, 0.0, modality_positions)
        scale_mlp = _scatter_to_spans(scale_mlp, hidden_states, 0.0, modality_positions)
        gate_mlp = _scatter_to_spans(gate_mlp, hidden_states, 1.0, modality_positions)

        residual = hidden_states
        hidden_states = modulate(
            self.input_layernorm(hidden_states), shift_msa, scale_msa
        )
        hidden_states = self.self_attn(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            rope_3d=rope_3d,
            modality_positions=modality_positions,
        )
        hidden_states = residual + gate_msa * hidden_states

        residual = hidden_states
        hidden_states = modulate(
            self.post_attention_layernorm(hidden_states), shift_mlp, scale_mlp
        )
        hidden_states = residual + gate_mlp * self.mlp(hidden_states)
        return (hidden_states,)


class TimestepEmbedder(nn.Module):
    """Embeds scalar timesteps into vectors (sinusoidal features + MLP)."""

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(
        t: torch.Tensor, dim: int, max_period: int = 10000
    ) -> torch.Tensor:
        """Sinusoidal embeddings ``[N, dim]`` of the (possibly fractional) values ``t`` ``[N]``."""
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32)
            / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
            )
        return embedding

    def forward(self, t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return self.mlp(
            self.timestep_embedding(t, self.frequency_embedding_size).to(dtype)
        )


class FinalLayer(nn.Module):
    """Final adaLN layer of the flow head (zero-initialized, span-only modulation)."""

    def __init__(self, hidden_size: int, patch_size: int, out_channels: int) -> None:
        super().__init__()
        self.norm_final = RMSNorm(hidden_size)
        self.linear = nn.Linear(
            hidden_size, patch_size * patch_size * out_channels, bias=True
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )
        for linear in (self.adaLN_modulation[-1], self.linear):
            nn.init.constant_(linear.weight, 0)
            nn.init.constant_(linear.bias, 0)

    def forward(
        self,
        x: torch.Tensor,
        adaln_input: torch.Tensor,
        modality_positions: torch.Tensor,
    ) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(adaln_input).chunk(2, dim=1)
        shift = _scatter_to_spans(shift, x, 0.0, modality_positions)
        scale = _scatter_to_spans(scale, x, 0.0, modality_positions)
        return self.linear(modulate(self.norm_final(x), shift, scale))
