# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Adapted from the Qwen2 model in HuggingFace transformers (Copyright 2024 The Qwen team, Alibaba Group and the HuggingFace Inc. team).
"""Self-contained Qwen2 decoder.

Parameter names are identical to HuggingFace ``Qwen2ForCausalLM`` so official
safetensors (e.g. ``Qwen/Qwen2.5-1.5B-Instruct``) load strictly. Differences
from upstream:

* attention accepts a flex_attention ``BlockMask`` (omni-attention) or a dense
  additive mask / ``None`` for SDPA;
* ``Qwen2Model.forward`` prepares positions and RoPE and then calls
  ``forward_real``, which RQ-Res (``fuxi.model.rq_res``) replaces;
* a minimal ``KVCache`` instead of the transformers cache classes.
"""

from __future__ import annotations

import functools
import glob
import logging
import os

import torch
import torch.nn.functional as F
from fuxi.model.omni_attention import attention
from safetensors.torch import load_file
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import Qwen2Config

logger = logging.getLogger(__name__)


class ModelOutput(dict):
    """Dict with attribute access, like transformers' ``ModelOutput``."""

    def __getattr__(self, name: str):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


class KVCache:
    """Per-layer key/value cache that appends along the sequence axis."""

    def __init__(self) -> None:
        self.key_cache: list[torch.Tensor] = []
        self.value_cache: list[torch.Tensor] = []

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if len(self.key_cache) <= layer_idx:
            self.key_cache.append(key_states)
            self.value_cache.append(value_states)
        else:
            self.key_cache[layer_idx] = torch.cat(
                [self.key_cache[layer_idx], key_states], dim=-2
            )
            self.value_cache[layer_idx] = torch.cat(
                [self.value_cache[layer_idx], value_states], dim=-2
            )
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if len(self.key_cache) <= layer_idx:
            return 0
        return self.key_cache[layer_idx].shape[-2]


class Qwen2RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self) -> str:
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


def default_rope_inv_freq(config: Qwen2Config) -> torch.Tensor:
    """Inverse frequencies of the default (unscaled) RoPE, as in transformers."""
    params = (
        getattr(config, "rope_parameters", None)
        or getattr(config, "rope_scaling", None)
        or {}
    )
    rope_type = params.get("rope_type", params.get("type", "default"))
    if rope_type != "default":
        raise ValueError(f"Only the default RoPE is supported, got {rope_type!r}.")
    # transformers<5 exposes config.rope_theta; transformers>=5 keeps it in rope_parameters.
    base = getattr(config, "rope_theta", None) or params["rope_theta"]
    dim = config.hidden_size // config.num_attention_heads
    return 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))


class Qwen2RotaryEmbedding(nn.Module):
    """1D RoPE; cos/sin are computed in fp32 with autocast disabled."""

    def __init__(self, inv_freq: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(
        self, x: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq_expanded = (
            self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        )
        position_ids_expanded = position_ids[:, None, :].float()
        device_type = x.device.type if x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (
                inv_freq_expanded.float() @ position_ids_expanded.float()
            ).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """``[B, H_kv, L, D] -> [B, H_kv * n_rep, L, D]`` (``repeat_interleave`` on dim 1)."""
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class Qwen2MLP(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        if config.hidden_act != "silu":
            raise ValueError(
                f"Only SiLU MLPs are supported, got {config.hidden_act!r}."
            )
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        return self.down_proj(
            F.silu(self.gate_proj(hidden_state)) * self.up_proj(hidden_state)
        )


class Qwen2Attention(nn.Module):
    def __init__(self, config: Qwen2Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.attention_dropout = config.attention_dropout
        if self.head_dim * self.num_heads != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
        self.q_proj = nn.Linear(
            self.hidden_size, self.num_heads * self.head_dim, bias=True
        )
        self.k_proj = nn.Linear(
            self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True
        )
        self.v_proj = nn.Linear(
            self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, self.hidden_size, bias=False
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        position_ids: torch.Tensor | None = None,
        past_key_value: KVCache | None = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, None, KVCache | None]:
        if position_embeddings is None:
            raise ValueError("Qwen2Attention requires position_embeddings (cos, sin).")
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

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(
            query_states, key_states, cos, sin
        )

        if past_key_value is not None:
            key_states, value_states = past_key_value.update(
                key_states, value_states, self.layer_idx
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
        attn_output = (
            attn_output.transpose(1, 2).contiguous().view(bsz, q_len, self.hidden_size)
        )
        return self.o_proj(attn_output), None, past_key_value


class Qwen2DecoderLayer(nn.Module):
    def __init__(self, config: Qwen2Config, layer_idx: int) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen2Attention(config, layer_idx)
        self.mlp = Qwen2MLP(config)
        self.input_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen2RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        position_ids: torch.Tensor | None = None,
        past_key_value: KVCache | None = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple:
        residual = hidden_states
        hidden_states, _, present_key_value = self.self_attn(
            hidden_states=self.input_layernorm(hidden_states),
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = residual + self.mlp(
            self.post_attention_layernorm(hidden_states)
        )
        if use_cache:
            return hidden_states, present_key_value
        return (hidden_states,)


class Qwen2Model(nn.Module):
    def __init__(self, config: Qwen2Config) -> None:
        super().__init__()
        self.config = config
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, self.padding_idx
        )
        self.layers = nn.ModuleList(
            [
                Qwen2DecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen2RotaryEmbedding(default_rope_inv_freq(config))
        self.gradient_checkpointing = False
        # 1 checkpoints every decoder layer; larger values keep activations of
        # the layers in between.
        self.gradient_checkpointing_layer_interval = 1
        self._gradient_checkpointing_func = None

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask=None,
        position_ids: torch.Tensor | None = None,
        past_key_values: KVCache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
        cache_position: torch.Tensor | None = None,
    ) -> ModelOutput:
        if self.gradient_checkpointing and self.training and use_cache:
            logger.warning(
                "use_cache=True is incompatible with gradient checkpointing; disabling it."
            )
            use_cache = False
        if use_cache and past_key_values is None:
            past_key_values = KVCache()
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if cache_position is None:
            past_seen_tokens = (
                past_key_values.get_seq_length() if past_key_values is not None else 0
            )
            cache_position = torch.arange(
                past_seen_tokens,
                past_seen_tokens + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        return self.forward_real(
            inputs_embeds,
            attention_mask,
            position_ids,
            past_key_values,
            use_cache,
            cache_position,
            position_embeddings,
            output_hidden_states,
        )

    def forward_real(
        self,
        hidden_states: torch.Tensor,
        attention_mask,
        position_ids: torch.Tensor,
        past_key_values: KVCache | None,
        use_cache: bool,
        cache_position: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        output_hidden_states: bool,
    ) -> ModelOutput:
        """Standard residual stack. RQ-Res replaces this method (see ``fuxi.model.rq_res``)."""
        checkpoint_interval = int(self.gradient_checkpointing_layer_interval)
        if checkpoint_interval <= 0:
            raise ValueError(
                f"gradient_checkpointing_layer_interval must be positive, got {checkpoint_interval}"
            )
        all_hidden_states = () if output_hidden_states else None
        for layer_index, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            if (
                self.gradient_checkpointing
                and self.training
                and layer_index % checkpoint_interval == 0
            ):
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    attention_mask,
                    position_ids,
                    past_key_values,
                    False,
                    use_cache,
                    cache_position,
                    position_embeddings,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_values,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                )
            hidden_states = layer_outputs[0]

        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)
        return ModelOutput(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=all_hidden_states,
        )


class Qwen2ForCausalLM(nn.Module):
    def __init__(self, config: Qwen2Config) -> None:
        super().__init__()
        self.config = config
        self.model = Qwen2Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    @classmethod
    def from_config(cls, config: Qwen2Config) -> Qwen2ForCausalLM:
        return cls(config)

    @classmethod
    def from_pretrained(
        cls, path: str, attn_implementation: str = "sdpa"
    ) -> Qwen2ForCausalLM:
        """Load a local directory or a HF hub id holding ``config.json`` + ``*.safetensors`` (strict)."""
        if attn_implementation != "sdpa":
            raise ValueError(
                "Only attn_implementation='sdpa' is supported (flex via BlockMask)."
            )
        if not os.path.isdir(path):
            from huggingface_hub import snapshot_download

            path = snapshot_download(path, allow_patterns=["*.json", "*.safetensors"])
        config = Qwen2Config.from_pretrained(path)
        # Like transformers' fast init, loading leaves the global RNG untouched.
        with torch.random.fork_rng(devices=[]):
            model = cls(config)
        shards = sorted(glob.glob(os.path.join(path, "*.safetensors")))
        if not shards:
            raise FileNotFoundError(f"No *.safetensors files in {path}")
        state_dict = {}
        for shard in shards:
            state_dict.update(load_file(shard))
        if config.tie_word_embeddings and "lm_head.weight" not in state_dict:
            state_dict["lm_head.weight"] = state_dict["model.embed_tokens.weight"]
        model.load_state_dict(state_dict, strict=True)
        return model

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def resize_token_embeddings(self, new_num_tokens: int) -> nn.Embedding:
        """Resize the vocabulary, keeping the first ``min(new, old)`` rows (and re-tying lm_head).

        Follows transformers (``mean_resizing=False``): a no-op for an unchanged
        size; otherwise a fresh ``N(0, 1)`` table (re-drawn ``N(0, initializer_range)``
        when growing) receives the kept rows.
        """
        embed = self.model.embed_tokens
        if new_num_tokens == embed.num_embeddings:
            return embed

        def resized(weight: torch.Tensor) -> nn.Parameter:
            new = torch.empty(new_num_tokens, weight.shape[1], device=weight.device, dtype=weight.dtype)
            new.normal_()
            if new_num_tokens > weight.shape[0]:
                new.normal_(mean=0.0, std=self.config.initializer_range)
            keep = min(new_num_tokens, weight.shape[0])
            new[:keep] = weight[:keep]
            return nn.Parameter(new)

        with torch.no_grad():
            embed.weight = resized(embed.weight)
            embed.num_embeddings = new_num_tokens
            if embed.padding_idx is not None and embed.padding_idx >= new_num_tokens:
                embed.padding_idx = None
            if self.config.tie_word_embeddings:
                self.lm_head.weight = embed.weight
            else:
                self.lm_head.weight = resized(self.lm_head.weight)
            self.lm_head.out_features = new_num_tokens
        self.config.vocab_size = new_num_tokens
        self.vocab_size = new_num_tokens
        self.model.vocab_size = new_num_tokens
        return embed

    def gradient_checkpointing_enable(
        self, gradient_checkpointing_kwargs: dict | None = None
    ) -> None:
        """Enable activation checkpointing (non-reentrant by default)."""
        kwargs = {"use_reentrant": False, **(gradient_checkpointing_kwargs or {})}
        self.model.gradient_checkpointing = True
        self.model._gradient_checkpointing_func = functools.partial(
            checkpoint, **kwargs
        )

    def gradient_checkpointing_disable(self) -> None:
        self.model.gradient_checkpointing = False

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        attention_mask=None,
        position_ids: torch.Tensor | None = None,
        past_key_values: KVCache | None = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
    ) -> ModelOutput:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_hidden_states=output_hidden_states,
        )
        return ModelOutput(
            logits=self.lm_head(outputs.last_hidden_state),
            hidden_states=outputs.hidden_states,
            past_key_values=outputs.past_key_values,
        )
