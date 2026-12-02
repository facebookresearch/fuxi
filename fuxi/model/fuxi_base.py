# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""FuxiBase: the top-level Fuxi model.

One class holds the core model, the flow-matching transport and the end-to-end
unified VAE path:

* one U/G token-role mask per batch drives both RP-MoE routers and RQ-Res queries
  (understanding tokens and generation-side text are U; generation image spans are G);
* image batches encode the VAE once; the task path sees the posterior mean, U rows
  keep the VAE graph (scale 1) and G rows are detached before the flow input/target
  are built, so the flow loss never updates the VAE;
* on VAE-update steps a few sampled latents are decoded for the reconstruction loss.
"""

import logging
from contextlib import nullcontext

import torch
import torch.nn as nn
from einops import rearrange
from fuxi.model.core import FuxiCore
from fuxi.model.e2e_vae import (
    cast_tensor_to_module_dtype,
    edit_image_layout,
    route_vae_gradients_by_task,
    select_vae_task_latents,
    valid_interleaved_image_indices,
)
from fuxi.model.omni_attention import omni_attn_mask_flexattention, omni_attn_mask_naive
from fuxi.model.routing import (
    build_role_masks,
    install_role_routing,
    UNDERSTANDING_DATA_TYPES,
)
from fuxi.model.transport import create_transport, Sampler

logger = logging.getLogger(__name__)

FSDP_MODULE_CLASSES = (
    "ModulatedAttentionBlock",
    "SiglipEncoderLayer",
    "Qwen2DecoderLayer",
    "ResidualBlock",
    "AttentionBlock",
)

# The trained model rounded the training timestep to bf16 before the time embedding.
_TIME_DTYPE = torch.bfloat16


class FuxiBase(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attention_backend = cfg.attention_backend
        self.ntp_coeff = cfg.loss.ntp_coeff
        self.flow_coeff = cfg.loss.flow_coeff
        self.und_max_t0 = cfg.loss.und_max_t0
        e2e = cfg.e2e_vae
        self.vae_trainable = bool(e2e.enabled and not e2e.freeze)
        self.task_use_posterior_mean = e2e.task_use_posterior_mean
        self.understanding_grad_scale = e2e.understanding_grad_scale
        self.generation_grad_scale = e2e.generation_grad_scale
        self.reconstruction_batch_size = (
            e2e.reconstruction_batch_size if self.vae_trainable else 0
        )
        self.preserve_uniform_task_graph = e2e.preserve_uniform_task_graph
        self.init_decoder = cfg.vae.init_decoder
        self._vae_gradient_enabled = False
        self._vae_reconstruction_enabled = False

        self.showo_model = FuxiCore(cfg)
        transport = cfg.transport
        self.transport = create_transport(
            path_type=transport.path_type,
            prediction=transport.prediction,
            snr_type=transport.snr_type,
            do_shift=transport.do_shift,
            seq_len=transport.shift_seq_len,
            train_eps=transport.train_eps,
            sample_eps=transport.sample_eps,
        )
        self.sampler = Sampler(self.transport)

        vae = self.showo_model.vision_model.vae
        self.frozen_time_conv_parameters = ()
        if self.vae_trainable:
            if self.reconstruction_batch_size > 0 and not self.init_decoder:
                raise ValueError("VAE reconstruction requires vae.init_decoder=true")
            if self.reconstruction_batch_size < 0:
                raise ValueError("reconstruction_batch_size must be non-negative")
            if self.understanding_grad_scale < 0.0 or self.generation_grad_scale < 0.0:
                raise ValueError("VAE gradient scales must be non-negative")
            if self.und_max_t0 != 1.0:
                raise ValueError(
                    "The end-to-end VAE requires loss.und_max_t0=1.0 so that only "
                    "understanding CE reaches the VAE"
                )
            vae.requires_grad_(True)
            if cfg.vae.freeze_time_conv:
                self.frozen_time_conv_parameters = self._freeze_time_conv(vae)
        else:
            vae.requires_grad_(False)
            vae.eval()

    @staticmethod
    def _freeze_time_conv(vae):
        """Freeze Wan's temporal resamplers, which a single image never executes.

        AdamW would never create moments for them, while a strict DCP resume
        expects optimizer state for every parameter of an optimizer group.
        """
        frozen = []
        for name, parameter in vae.named_parameters():
            if ".time_conv." in f".{name}":
                parameter.requires_grad_(False)
                frozen.append(name)
        if not frozen:
            raise RuntimeError(
                "freeze_time_conv is set but the VAE has no time_conv parameters"
            )
        return tuple(frozen)

    # ---- training hooks ----

    def train(self, mode: bool = True):
        super().train(mode)
        if not self.vae_trainable:
            self.showo_model.vision_model.vae.eval()
        return self

    def set_vae_update(self, enabled: bool):
        """Enable VAE task gradients and reconstruction for this step (no-op for a frozen VAE)."""
        if self.vae_trainable:
            self._vae_gradient_enabled = bool(enabled)
            self._vae_reconstruction_enabled = bool(enabled)

    def set_moe_load_collection(self, enabled: bool):
        self.showo_model.set_moe_load_collection(enabled)

    def moe_update_biases(self):
        self.showo_model.moe_update_biases()

    def create_attention_mask(
        self, batch_size, seq_len, modality_positions, device, dtype, backend=None
    ):
        """Omni-attention masks ``(llm_mask, flow_head_mask)``: causal OR same image span."""
        backend = backend or self.attention_backend
        if backend == "sdpa":
            mask = omni_attn_mask_naive(
                batch_size, seq_len, modality_positions, device
            ).to(dtype)
            return mask, None
        if backend == "flex":
            core = self.showo_model
            return (
                omni_attn_mask_flexattention(
                    modality_positions,
                    seq_len,
                    core.showo.config.num_attention_heads,
                    device=device,
                ),
                omni_attn_mask_flexattention(
                    modality_positions,
                    seq_len,
                    core.diffusion_head_config.num_attention_heads,
                    device=device,
                ),
            )
        raise ValueError(f"Unknown attention backend: {backend}")

    def vae_cudnn_warmup_forward(
        self, inputs: torch.Tensor, *, decode: bool
    ) -> torch.Tensor:
        """Synthetic VAE pass through a root-module method (registered as an FSDP2 forward)."""
        vae = self.showo_model.vision_model.vae
        if decode:
            return vae.decoder(
                inputs,
                feat_cache=vae._feat_map,
                feat_idx=vae._conv_idx,
                first_chunk=True,
            )
        return vae.encoder(
            inputs, feat_cache=vae._enc_feat_map, feat_idx=vae._enc_conv_idx
        )

    # ---- forward ----

    def forward(self, batch):
        gen_mask, valid_mask = build_role_masks(
            batch["data_type"], batch["modality_positions"], batch["text_masks"]
        )
        install_role_routing(self.showo_model, gen_mask, valid_mask)

        data_type = list(batch["data_type"])
        text_tokens = batch["text_tokens"]
        modality_positions = batch["modality_positions"]
        batch_size, seq_len = text_tokens.shape
        mask_dtype = self.showo_model.showo.model.embed_tokens.weight.dtype
        attention_mask, flow_mask = self.create_attention_mask(
            batch_size, seq_len, modality_positions, text_tokens.device, mask_dtype
        )

        if data_type[0] == "mmu_text":
            t = torch.zeros(batch_size, device=text_tokens.device)
            logits, loss_ntp, loss_flow = self.showo_model(
                text_tokens,
                t=t.to(_TIME_DTYPE),
                attention_mask=attention_mask,
                diffhead_attention_mask=flow_mask,
                text_labels=batch["text_labels"],
                modality_positions=modality_positions,
            )
            loss = self.flow_coeff * loss_flow + self.ntp_coeff * loss_ntp
            return {
                "loss": loss,
                "loss_ntp": loss_ntp,
                "loss_flow": loss_flow,
                "logits": logits,
            }

        pixel_values = batch["images"]
        edit_images_per_sample = None
        reconstruction_indices = None
        if data_type[0] in ("mmu_interleaved", "edit_interleaved"):
            rows, image_count = pixel_values.shape[:2]
            if data_type[0] == "edit_interleaved":
                edit_images_per_sample = image_count
            elif batch.get("image_count") is not None:
                reconstruction_indices = valid_interleaved_image_indices(
                    batch["image_count"], image_count, rows, pixel_values.device
                )
            pixel_values = rearrange(pixel_values, "b n c h w -> (b n) c h w")
            data_type = data_type * image_count

        vision = self.showo_model.vision_model
        # fp32 as in the trained model: FSDP2 casts root inputs (and the VAE params) to
        # bf16, but the Wan mean/std normalization must be built and applied in fp32.
        pixel_values = pixel_values.float()
        gradient_on = self._vae_gradient_enabled
        needs_task_grad = gradient_on and any(
            (kind in UNDERSTANDING_DATA_TYPES and self.understanding_grad_scale > 0.0)
            or (
                kind not in UNDERSTANDING_DATA_TYPES
                and self.generation_grad_scale > 0.0
            )
            for kind in data_type
        )
        needs_reconstruction = (
            self._vae_reconstruction_enabled and self.reconstruction_batch_size > 0
        )
        # Keep the VAE graph only when the VAE is updated this step.
        with (
            nullcontext()
            if (needs_task_grad or needs_reconstruction)
            else torch.no_grad()
        ):
            sampled_latents, posterior_mean, _, scale = vision.vae_encode_with_stats(
                pixel_values
            )

        # Task path: posterior mean; reconstruction decodes the sampled latent.
        task_latents = select_vae_task_latents(
            sampled_latents, posterior_mean, self.task_use_posterior_mean
        )
        routed_latents, _ = route_vae_gradients_by_task(
            task_latents,
            data_type,
            understanding_grad_scale=(
                self.understanding_grad_scale if gradient_on else 0.0
            ),
            generation_grad_scale=self.generation_grad_scale if gradient_on else 0.0,
            preserve_uniform_graph=self.preserve_uniform_task_graph,
        )
        image_latents, t, image_labels, image_masks = (
            self._prepare_latents_from_encoded(
                routed_latents, data_type, batch["image_masks"], edit_images_per_sample
            )
        )
        logits, loss_ntp, loss_flow = self.showo_model(
            text_tokens,
            image_latents=image_latents,
            t=t.to(_TIME_DTYPE),
            attention_mask=attention_mask,
            diffhead_attention_mask=flow_mask,
            image_masks=image_masks,
            text_labels=batch["text_labels"],
            image_labels=image_labels,
            modality_positions=modality_positions,
        )

        has_generation = any(kind not in UNDERSTANDING_DATA_TYPES for kind in data_type)
        if has_generation or self.preserve_uniform_task_graph:
            # An all-understanding batch keeps a graph-connected zero flow term, so
            # every FSDP2 rank traverses the same parameter groups.
            loss = self.flow_coeff * loss_flow + self.ntp_coeff * loss_ntp
        else:
            zero_flow = torch.zeros_like(loss_flow.detach())
            loss_flow = torch.zeros_like(loss_flow)
            loss = self.ntp_coeff * loss_ntp + zero_flow

        outputs = {
            "loss": loss,
            "loss_ntp": loss_ntp,
            "loss_flow": loss_flow,
            "logits": logits,
        }
        if self.training and self._vae_reconstruction_enabled:
            outputs.update(
                self._decode_reconstruction_subset(
                    sampled_latents, pixel_values, scale, reconstruction_indices
                )
            )
        return outputs

    def _prepare_latents_from_encoded(
        self, image_latents, data_type, image_masks, edit_images_per_sample=None
    ):
        """Build ``(x_t, t, u_t, flow_masks)`` per image row from (routed) clean latents.

        Understanding images get t=1 and a zero flow mask; edit conditions get t=1
        and only the last image of every edit sample is supervised.
        """
        t_list, xt_list, ut_list, masks = [], [], [], []
        edit_layout = None
        if any(kind == "edit_interleaved" for kind in data_type):
            if not all(kind == "edit_interleaved" for kind in data_type):
                raise ValueError(
                    "edit_interleaved rows cannot be mixed with other data types"
                )
            if edit_images_per_sample is None:
                raise ValueError(
                    "edit_images_per_sample is required for edit_interleaved"
                )
            edit_layout = edit_image_layout(len(data_type), edit_images_per_sample)
        for i, kind in enumerate(data_type):
            if kind == "edit_interleaved":
                sample_index, is_target = edit_layout[i]
                max_t0 = None if is_target else self.und_max_t0
            else:
                max_t0 = self.und_max_t0 if kind in UNDERSTANDING_DATA_TYPES else None
            t, x0, x1 = self.transport.sample(image_latents[i][None], max_t0)
            t, xt, ut = self.transport.path_sampler.plan(t, x0, x1)
            t_list.append(t)
            xt_list.append(xt)
            ut_list.append(ut)
            if kind in UNDERSTANDING_DATA_TYPES and self.und_max_t0 == 1.0:
                if i < image_masks.shape[0]:
                    masks.append(image_masks[i][None] * 0.0)
            elif kind == "edit_interleaved":
                if is_target:
                    masks.append(image_masks[sample_index][None])
            else:
                masks.append(image_masks[i][None])
        t = torch.stack(t_list, dim=0).squeeze(-1)
        masks_out = torch.cat(masks, dim=0) if masks else image_masks
        return torch.cat(xt_list, dim=0), t, torch.cat(ut_list, dim=0), masks_out

    def _decode_reconstruction_subset(
        self, latents, pixel_values, scale, valid_indices=None
    ):
        """Decode ``reconstruction_batch_size`` random sampled latents (padding slots excluded)."""
        if self.reconstruction_batch_size == 0:
            return {}
        candidates = (
            valid_indices
            if valid_indices is not None
            else torch.arange(latents.shape[0], device=latents.device)
        )
        if candidates.numel() == 0:
            return {}
        count = min(self.reconstruction_batch_size, candidates.numel())
        indices = candidates[
            torch.randperm(candidates.numel(), device=latents.device)[:count]
        ]
        reconstructions = self.showo_model.vision_model.vae.decode(
            latents[indices], scale=scale
        )
        return {
            "recon_pred": reconstructions[:, :, 0],
            "recon_target": pixel_values[indices],
        }

    # ---- inference / checkpoints ----

    @torch.no_grad()
    def encode_posterior_mean(self, pixels: torch.Tensor) -> torch.Tensor:
        """Posterior-mean latents ``[N, 48, 1, h, w]`` for images ``[N, 3, H, W]`` in [-1, 1]."""
        vision = self.showo_model.vision_model
        pixels = cast_tensor_to_module_dtype(pixels, vision.vae)
        scale = vision.get_vae_scale(pixels.device, pixels.dtype)
        return vision.vae.encode(pixels.unsqueeze(2), scale=scale)

    def load_checkpoint(self, path, strict: bool = True):
        """Load a full-wrapper state dict (``showo_model.*``) from .safetensors or a torch file."""
        path = str(path)
        if path.endswith(".safetensors"):
            from safetensors.torch import load_file

            state = load_file(path)
        else:
            state = torch.load(path, map_location="cpu", weights_only=True)
        for key in ("state_dict", "model", "module"):
            if isinstance(state.get(key), dict) and state[key]:
                state = state[key]
                break
        state = {
            k: v for k, v in state.items() if torch.is_tensor(v) and k != "n_averaged"
        }
        for prefix in ("_orig_mod.", "module."):
            if state and all(k.startswith(prefix) for k in state):
                state = {k[len(prefix) :]: v for k, v in state.items()}
        if self.init_decoder and not any(
            k.startswith("showo_model.vision_model.vae.decoder.") for k in state
        ):
            raise ValueError(
                f"{path} has no trained VAE decoder (showo_model.vision_model.vae.decoder.*)"
            )
        result = self.load_state_dict(state, strict=strict)
        logger.info("Loaded %d tensors from %s", len(state), path)
        return result


def build_model(cfg_model) -> FuxiBase:
    return FuxiBase(cfg_model)
