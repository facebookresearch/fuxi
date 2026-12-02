# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Adapted from Show-o2 (https://github.com/showlab/Show-o), NUS Show Lab.
# Modified for Fuxi: SigLIP2 over Wan2.2 latents, RP-MoE FFNs, RQ-Res residuals.
"""FuxiCore: Qwen2.5 LLM + latent SigLIP2 + projector + time embedding + flow head.

The attribute names (``showo``, ``vision_model``, ``siglip_proj``, ``time_embed``,
``diffusion_head_a``, ``diffusion_head_b``) are the checkpoint keys
(``showo_model.*`` inside :class:`FuxiBase`).
"""

import logging

import torch
import torch.nn as nn
from einops import rearrange
from fuxi.model.flow_head import (
    DiffusionHeadConfig,
    FinalLayer,
    ModulatedAttentionBlock,
    RMSNorm,
    TimestepEmbedder,
    build_rope,
)
from fuxi.model.losses import masked_mse_loss, next_token_cross_entropy
from fuxi.model.qwen2 import Qwen2ForCausalLM
from fuxi.model.rp_moe import (
    convert_qwen_ffn_to_moe_groups,
    moe_step_end_groups,
    TaskMaskHolder,
)
from fuxi.model.rq_res import convert_to_rq_res
from fuxi.model.vision import FuxiVisionTower
from omegaconf import OmegaConf
from torch.utils.checkpoint import checkpoint
from transformers import Qwen2Config

logger = logging.getLogger(__name__)


class FuxiCore(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.vocab_size = cfg.llm.vocab_size
        self.patch_size = cfg.patch_size
        self.image_latent_dim = cfg.image_latent_dim
        self.add_time_embeds = cfg.add_time_embeds
        self.bias_update_rate = cfg.rp_moe.bias_update_rate
        self.rq_res_enabled = cfg.rq_res.enabled

        # Construction order is kept from the trained model (same init RNG stream):
        # LLM -> vision tower -> projector -> time embed -> flow head -> reset -> RP-MoE -> RQ-Res.
        llm = cfg.llm
        if llm.load_pretrained:
            self.showo = Qwen2ForCausalLM.from_pretrained(
                llm.path, attn_implementation="sdpa"
            )
        else:
            config = (
                Qwen2Config.from_pretrained(llm.path) if llm.path else Qwen2Config()
            )
            config.update(OmegaConf.to_container(llm.config_overrides, resolve=True))
            self.showo = Qwen2ForCausalLM.from_config(config)
        self.showo.resize_token_embeddings(llm.vocab_size)

        self.vision_model = FuxiVisionTower(
            cfg.vision,
            cfg.vae,
            cfg.latent_grid,
            gradient_checkpointing=cfg.gradient_checkpointing,
        )
        hidden = self.showo.config.hidden_size
        if cfg.hidden_size != hidden:
            raise ValueError(
                f"hidden_size={cfg.hidden_size} must equal the LLM hidden size {hidden}"
            )
        self.register_buffer(
            "image_position_ids",
            torch.arange(cfg.latent_grid * cfg.latent_grid).expand((1, -1)),
            persistent=False,
        )
        self.siglip_proj = nn.Sequential(
            RMSNorm(cfg.clip_latent_dim),
            nn.Linear(cfg.clip_latent_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        head = cfg.flow_head
        self.diffusion_head_config = DiffusionHeadConfig(
            hidden_size=hidden,
            num_attention_heads=head.num_attention_heads,
            num_key_value_heads=head.num_key_value_heads,
            intermediate_size=head.intermediate_size,
            max_position_embeddings=self.showo.config.max_position_embeddings,
            head_dim=head.head_dim,
        )
        self.time_embed = TimestepEmbedder(hidden)
        self.diffusion_head_a = nn.ModuleList(
            [
                ModulatedAttentionBlock(self.diffusion_head_config, i)
                for i in range(head.num_layers)
            ]
        )
        self.diffusion_head_b = FinalLayer(hidden, cfg.patch_size, cfg.image_latent_dim)

        self.gradient_checkpointing = cfg.gradient_checkpointing
        if self.gradient_checkpointing:
            self.showo.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        self.reset_parameters()

        self._moe_holder = TaskMaskHolder()
        self._moe_layers = []
        if cfg.rp_moe.enabled:
            self._moe_layers = convert_qwen_ffn_to_moe_groups(
                self.showo,
                self._moe_holder,
                n_experts_u=cfg.rp_moe.n_experts_u,
                n_experts_g=cfg.rp_moe.n_experts_g,
                top_k=cfg.rp_moe.top_k,
            )
        if self.rq_res_enabled:
            convert_to_rq_res(self.showo.model, num_blocks=cfg.rq_res.num_blocks)

    def reset_parameters(self):
        weight = self.vision_model.embeddings.patch_embedding.weight.data
        nn.init.xavier_uniform_(weight.view([weight.shape[0], -1]))
        nn.init.constant_(self.vision_model.embeddings.patch_embedding.bias, 0)
        # siglip_proj and the flow-head blocks keep their default PyTorch init.
        nn.init.normal_(self.time_embed.mlp[0].weight, std=0.02)
        nn.init.normal_(self.time_embed.mlp[2].weight, std=0.02)
        nn.init.constant_(self.diffusion_head_b.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.diffusion_head_b.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.diffusion_head_b.linear.weight, 0)
        nn.init.constant_(self.diffusion_head_b.linear.bias, 0)

    # ---- U/G routing state (shared by RP-MoE routers and RQ-Res queries) ----

    def set_moe_task_mask(self, gen_mask, valid_mask=None):
        self._moe_holder.set(gen_mask, valid_mask)

    def set_blockattnres_routing(self, gen_mask):
        if self.rq_res_enabled:
            self.showo.model.set_bar_routing(gen_mask)

    def clear_routing(self):
        self._moe_holder.clear()
        self.set_blockattnres_routing(None)

    def set_moe_load_collection(self, enabled: bool):
        self._moe_holder.collect_load = enabled

    def moe_update_biases(self):
        if self._moe_layers:
            moe_step_end_groups(self._moe_layers, gamma=self.bias_update_rate)

    # ---- forward ----

    def unpatchify(self, x, h, w, T=0):
        c, p = self.image_latent_dim, self.patch_size
        if T == 0:
            x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
            return x.reshape(shape=(x.shape[0], h * p * w * p, c))
        x = x.reshape(shape=(x.shape[0], T, h, w, p, p, c))
        return x.reshape(shape=(x.shape[0], T, h * p * w * p, c))

    def forward(
        self,
        text_tokens,
        image_latents=None,
        t=None,
        attention_mask=None,
        diffhead_attention_mask=None,
        image_masks=None,
        text_labels=None,
        image_labels=None,
        modality_positions=None,
        return_input_embeds=False,
    ):
        """Training: returns ``(logits, loss_ntp, loss_flow)``; sampling (no labels):
        ``(logits, velocity [num_images, C, T, h, w])``; ``return_input_embeds``: the
        multimodal input embeddings only."""
        input_embeds = self.showo.model.embed_tokens(text_tokens)
        dtype = input_embeds.dtype
        device = text_tokens.device
        max_seq_len = text_tokens.size(1)
        image_embeds, time_embeds, rope_3d = self._prepare_embeds(
            image_latents, t, device, dtype
        )

        p = self.patch_size
        if image_latents is not None:
            b, c, T, h, w = image_latents.shape
            h_, w_ = h // p, w // p
        new_image_labels = None
        if image_labels is not None:
            image_labels = rearrange(image_labels, "b c t h w -> b (t h w) c")
            image_labels = image_labels.reshape(shape=(b, T, h_, w_, p, p, c))
            image_labels = image_labels.reshape(shape=(b, T * h_ * w_, p * p * c))
            new_image_labels = torch.zeros(
                [image_embeds.shape[0], max_seq_len, p * p * c],
                device=device,
                dtype=dtype,
            )
            image_masks = image_masks[:, :, None].repeat(1, 1, p * p * c)

        input_embeds, new_image_labels, image_masks = self._prepare_input(
            input_embeds, image_embeds, image_labels, image_masks, new_image_labels,
            modality_positions, time_embeds,
        )  # fmt: skip
        if return_input_embeds:
            return input_embeds

        outputs = self.showo(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        logits, hidden = outputs["logits"], outputs["hidden_states"][-1]
        position_ids = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(0)
        if diffhead_attention_mask is None:
            diffhead_attention_mask = attention_mask
        for layer in self.diffusion_head_a:
            kwargs = dict(
                hidden_states=hidden,
                adaln_input=time_embeds,
                attention_mask=diffhead_attention_mask,
                position_ids=position_ids,
                rope_3d=rope_3d,
                modality_positions=modality_positions,
            )
            if self.gradient_checkpointing and self.training:
                hidden = checkpoint(layer, use_reentrant=False, **kwargs)[0]
            else:
                hidden = layer(**kwargs)[0]
        v_pred = self.diffusion_head_b(hidden, time_embeds, modality_positions)

        if image_latents is None:
            loss_ntp = next_token_cross_entropy(logits, text_labels, self.vocab_size)
            return logits, loss_ntp, torch.tensor(0.0, device=device)

        if text_labels is not None and image_labels is not None:
            loss_ntp = next_token_cross_entropy(logits, text_labels, self.vocab_size)
            loss_flow = masked_mse_loss(
                v_pred, new_image_labels[: v_pred.shape[0]], image_masks
            )
            return logits, loss_ntp, loss_flow

        # Sampling: gather the velocity of every image span (time slot dropped).
        velocities = []
        for i, spans in enumerate(modality_positions):
            for offset, length in spans:
                if length <= 0:
                    break
                velocities.append(v_pred[i, offset : offset + length])
        v = torch.stack(velocities)
        if self.add_time_embeds:
            v = v[:, 1:, :]
        v = self.unpatchify(v, h_, w_, T=T).permute(0, 3, 1, 2)
        return logits, v.reshape(
            len(velocities), self.image_latent_dim, T, h_ * p, w_ * p
        )

    def _prepare_embeds(self, image_latents, t, device, dtype):
        image_embeds = rope_3d = None
        if image_latents is not None:
            _, _, T, h, w = image_latents.shape
            rope_3d = (
                build_rope(
                    [T, h, w],
                    patch_size=1,
                    attention_head_dim=self.diffusion_head_config.head_dim,
                )
                .to(device)
                .to(dtype)
            )
            image_embeds = self.siglip_proj(self.vision_model(image_latents.to(dtype)))
        time_embeds = self.time_embed(t, dtype)
        return image_embeds, time_embeds, rope_3d

    def _prepare_input(
        self, input_embeds, image_embeds, image_labels, image_masks, new_image_labels,
        modality_positions, time_embeds,
    ):  # fmt: skip
        """Write the time slot (span offset 0) and image embeddings into each image span."""
        num_spans = modality_positions.size(1)
        for i, spans in enumerate(modality_positions):
            for j, (offset, length) in enumerate(spans):
                if offset < 0 and length < 0:
                    continue
                k = i * num_spans + j
                if self.add_time_embeds:
                    input_embeds[i, offset] = time_embeds[k]
                    input_embeds[i, offset + 1 : offset + length] = image_embeds[
                        k, : max(length - 1, 0)
                    ]
                    if image_labels is not None:
                        image_masks[i, offset] = 0
                        new_image_labels[i, offset + 1 : offset + length] = (
                            image_labels[k, : max(length - 1, 0)]
                        )
                else:
                    input_embeds[i, offset : offset + length] = image_embeds[k, :length]
                    if image_labels is not None:
                        new_image_labels[i, offset : offset + length] = image_labels[
                            k, :length
                        ]
        return input_embeds, new_image_labels, image_masks

    # ---- sampling ----

    @torch.no_grad()
    def t2i_generate(
        self,
        image_latents,
        t,
        text_tokens,
        attention_mask=None,
        diffhead_attention_mask=None,
        modality_positions=None,
        guidance_scale=0.0,
    ):
        """ODE velocity for T2I; with CFG the batch is ``[cond; uncond]`` in one forward."""
        _, v = self(
            text_tokens,
            image_latents=image_latents,
            t=t,
            attention_mask=attention_mask,
            diffhead_attention_mask=diffhead_attention_mask,
            modality_positions=modality_positions,
        )
        if guidance_scale <= 0.0:
            return v
        v_cond, v_uncond = torch.chunk(v, 2)
        v = v_uncond + guidance_scale * (v_cond - v_uncond)
        return torch.cat([v, v], dim=0)

    @torch.no_grad()
    def t2i_generate_edit(
        self,
        image_latents,
        t,
        text_tokens,
        attention_mask=None,
        diffhead_attention_mask=None,
        modality_positions=None,
        guidance_scale=0.0,
        image_edit_original=None,
    ):
        """ODE velocity for editing. ``image_edit_original`` holds the clean source
        latents ``[rows, S, C, T, h, w]``; sources get t=1 and only the target velocity
        of every row is returned (CFG over ``[cond; uncond]`` rows as in T2I)."""
        rows, num_sources = image_edit_original.shape[:2]
        latents = torch.cat(
            [
                torch.cat([image_edit_original[r], image_latents[r : r + 1]], 0)
                for r in range(rows)
            ],
            0,
        )
        ones = torch.ones(num_sources, device=t.device, dtype=t.dtype)
        timesteps = torch.cat([torch.cat([ones, t[r : r + 1]]) for r in range(rows)])
        _, v = self(
            text_tokens,
            image_latents=latents,
            t=timesteps,
            attention_mask=attention_mask,
            diffhead_attention_mask=diffhead_attention_mask,
            modality_positions=modality_positions,
        )
        v = v[num_sources :: num_sources + 1]
        if guidance_scale <= 0.0:
            return v
        v_cond, v_uncond = torch.chunk(v, 2)
        v = v_uncond + guidance_scale * (v_cond - v_uncond)
        return torch.cat([v, v], dim=0)

    @torch.no_grad()
    def decode_step(self, inputs_embeds, attention_mask, past_key_values=None):
        """One LLM step with the KV cache; returns ``(logits, past_key_values)``."""
        outputs = self.showo(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
        )
        return outputs["logits"], outputs["past_key_values"]
