# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""SigLIP2 encoder over Wan2.2 latents, plus the VAE encode/decode helpers.

A thin wrapper over ``transformers.SiglipVisionModel``: with ``num_channels=48``,
``patch_size=1`` and ``image_size=latent_grid`` the HF patch embedding becomes the
1x1 latent projection, and its position embedding (bicubically interpolated for
non-square buckets) is reused as is. Only ``embeddings`` and the first
``feature_layer`` encoder layers are kept (no post-layernorm, no head).
"""

import logging

import torch
import torch.nn as nn
from einops import rearrange
from fuxi.model.vae import (
    build_wan22_vae,
    load_wan22_vae_weights,
    WAN_VAE_2_2_MEAN,
    WAN_VAE_2_2_STD,
)
from omegaconf import OmegaConf
from torch.utils.checkpoint import checkpoint
from transformers import SiglipVisionConfig, SiglipVisionModel

logger = logging.getLogger(__name__)


class FuxiVisionTower(nn.Module):
    def __init__(
        self,
        vision_cfg,
        vae_cfg,
        latent_grid: int,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        overrides = dict(
            num_channels=vae_cfg.z_dim,
            patch_size=1,
            image_size=latent_grid,
            vision_use_head=False,
            **OmegaConf.to_container(vision_cfg.config_overrides, resolve=True),
        )
        if vision_cfg.path:
            config = SiglipVisionConfig.from_pretrained(vision_cfg.path)
            config.update(overrides)
        else:
            config = SiglipVisionConfig(**overrides)
        config._attn_implementation = vision_cfg.attn_implementation
        if vision_cfg.load_pretrained:
            # The RGB 16x16 patch embedding does not fit the latent input and is
            # re-initialized (FuxiCore.reset_parameters re-inits it again).
            siglip = SiglipVisionModel.from_pretrained(
                vision_cfg.path,
                config=config,
                ignore_mismatched_sizes=True,
                attn_implementation=vision_cfg.attn_implementation,
            )
        else:
            siglip = SiglipVisionModel(config)
        tower = getattr(siglip, "vision_model", siglip)  # transformers 4.x nests the tower
        self.config = config
        self.embeddings = tower.embeddings
        self.encoder = tower.encoder
        num_layers = len(self.encoder.layers)
        feature_layer = vision_cfg.feature_layer
        keep = (
            num_layers + feature_layer + 1 if feature_layer < 0 else feature_layer + 1
        )
        self.encoder.layers = self.encoder.layers[:keep]
        self.gradient_checkpointing = gradient_checkpointing

        vae_kwargs = dict(
            z_dim=vae_cfg.z_dim,
            dim=vae_cfg.dim,
            dec_dim=vae_cfg.dec_dim,
            init_decoder=vae_cfg.init_decoder,
            fsdp2_clone_outputs=vae_cfg.fsdp2_clone_outputs,
            fast_image_conv2d=vae_cfg.fast_image_conv2d,
        )
        if vae_cfg.load_pretrained:
            # Weights are overwritten right away; keep the init RNG stream untouched.
            with torch.random.fork_rng(devices=[]):
                self.vae = build_wan22_vae(**vae_kwargs)
            load_wan22_vae_weights(self.vae, vae_cfg.path, strict=True)
        else:
            self.vae = build_wan22_vae(**vae_kwargs)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """Encode latents ``[N, C, T, h, w]`` (or ``[N, C, h, w]``) to ``[N, T*h*w, D]``."""
        if latents.ndim == 4:
            latents = latents.unsqueeze(2)
        batch_size, _, _, height, width = latents.shape
        hidden = rearrange(latents, "b c t h w -> (b t) c h w")
        interpolate = (
            self.embeddings.position_embedding.weight.shape[0] != height * width
        )
        hidden = self.embeddings(hidden, interpolate_pos_encoding=interpolate)
        hidden = rearrange(hidden, "(b t) n d -> b (t n) d", b=batch_size)
        for layer in self.encoder.layers:
            if self.gradient_checkpointing and self.training:
                out = checkpoint(layer, hidden, None, use_reentrant=False)
            else:
                out = layer(hidden, None)
            # transformers < 5 returns a tuple from encoder layers.
            hidden = out[0] if isinstance(out, tuple) else out
        return hidden

    def get_vae_scale(self, device, dtype):
        mean = torch.tensor(WAN_VAE_2_2_MEAN, dtype=dtype, device=device)
        std = torch.tensor(WAN_VAE_2_2_STD, dtype=dtype, device=device)
        return [mean, std.new_tensor(1.0) / std]

    def vae_encode_with_stats(self, pixels: torch.Tensor):
        """Return ``(sampled latent, posterior mean, log-variance, scale)`` for ``[N,3,H,W]`` images."""
        vae_input = pixels.unsqueeze(2) if pixels.ndim == 4 else pixels
        scale = self.get_vae_scale(pixels.device, pixels.dtype)
        mean, logvar = self.vae.encode(vae_input, scale=scale, return_logvar=True)
        return self.vae.reparameterize(mean, logvar), mean, logvar, scale

    def vae_decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode normalized latents ``[N, 48, T, h, w]`` to pixels ``[N, 3, T, H, W]`` in about [-1, 1]."""
        return self.vae.decode(
            latents, scale=self.get_vae_scale(latents.device, latents.dtype)
        )
