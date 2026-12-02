# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Adapted from Show-o2 (https://github.com/showlab/Show-o), NUS Show Lab.
"""Inference pipeline: text-to-image, image editing and multimodal understanding.

Every call installs the U/G routing its task was trained with (generation image
spans G; understanding all U) and feeds images through the VAE posterior mean.
"""

import numpy as np
import torch
from fuxi.config import load_config
from fuxi.data.transforms import (
    image_to_tensor,
    num_image_tokens,
    RESOLUTION_BUCKETS_512,
    select_bucket,
)
from fuxi.model import build_model
from fuxi.model.e2e_vae import cast_tensor_to_module_dtype
from fuxi.model.routing import (
    set_edit_routing,
    set_generation_routing,
    set_understanding_routing,
)
from fuxi.tokenizer import (
    build_tokenizer,
    EDIT_NEGATIVE_PROMPT,
    prepare_gen_input,
    prepare_gen_input_edit,
    SYSTEM_PROMPT,
)
from omegaconf import OmegaConf
from PIL import Image

LATENT_CHANNELS = 48
VAE_STRIDE = 16


def _seed(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


class FuxiPipeline:
    # T2I rows are padded to this length (padding follows EOS, so it never changes outputs).
    t2i_max_seq_len = 8192
    # Edit text budget = edit_max_seq_len - 2 * image tokens - 6 (the source/target layout).
    edit_max_seq_len = 3072
    # (H, W) buckets for edit/understanding inputs, chosen by the first image's aspect ratio.
    resolution_buckets = RESOLUTION_BUCKETS_512

    def __init__(
        self, model, tokenizer, special_ids, device="cuda", dtype=torch.bfloat16
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.special_ids = special_ids
        self.device = torch.device(device)
        self.dtype = dtype

    @classmethod
    def from_pretrained(
        cls,
        model_config,
        checkpoint=None,
        device="cuda",
        dtype=torch.bfloat16,
        tokenizer_path=None,
    ):
        """Build from a model (or full train) config; ``checkpoint`` is a full-wrapper state dict."""
        cfg = (
            load_config(model_config) if isinstance(model_config, str) else model_config
        )
        if "model" in cfg:
            cfg = cfg.model
        cfg = OmegaConf.merge(cfg, {"gradient_checkpointing": False})
        if checkpoint is not None:
            # The checkpoint holds every weight; only the architecture configs are needed.
            cfg = OmegaConf.merge(
                cfg, {k: {"load_pretrained": False} for k in ("llm", "vision", "vae")}
            )
        model = build_model(cfg)
        if checkpoint is not None:
            model.load_checkpoint(checkpoint, strict=True)
        model = model.to(device=device, dtype=dtype).eval().requires_grad_(False)
        tokenizer, special_ids = build_tokenizer(tokenizer_path or cfg.llm.path)
        return cls(model, tokenizer, special_ids, device, dtype)

    @property
    def core(self):
        return self.model.showo_model

    def _sampler(self, num_steps, time_shift):
        return self.model.sampler.sample_ode(
            sampling_method="euler",
            num_steps=num_steps,
            atol=1e-6,
            rtol=1e-3,
            time_shifting_factor=time_shift,
        )

    def _decode(self, latents):
        """Decode latents with the model's own (end-to-end trained) VAE decoder."""
        vision = self.core.vision_model
        images = vision.vae_decode(cast_tensor_to_module_dtype(latents, vision.vae))[
            :, :, 0
        ]
        images = (
            torch.clamp((images + 1.0) / 2.0, min=0.0, max=1.0).to(torch.float32)
            * 255.0
        )
        images = images.permute(0, 2, 3, 1).cpu().numpy().astype(np.uint8)
        return [Image.fromarray(image) for image in images]

    @torch.no_grad()
    def t2i(
        self,
        prompts,
        *,
        height=512,
        width=512,
        num_images_per_prompt=1,
        seed=42,
        guidance_scale=7.5,
        num_steps=50,
        time_shift=3.0,
        negative_prompt="",
        noise_scale=1.0,
    ):
        """Return ``images[prompt][j]``; image ``j`` uses ``torch.manual_seed(seed + j)``."""
        n_tokens = num_image_tokens(height, width)
        tokens, null_tokens, positions, null_positions = prepare_gen_input(
            prompts,
            self.tokenizer,
            n_tokens,
            self.special_ids,
            self.t2i_max_seq_len - n_tokens - 4,
            self.device,
            negative_prompt,
        )
        if guidance_scale > 0:
            tokens = torch.cat([tokens, null_tokens])
            positions = torch.cat([positions, null_positions])
        attention_mask, flow_mask = self.model.create_attention_mask(
            tokens.size(0), tokens.size(1), positions, self.device, self.dtype
        )
        sample_fn = self._sampler(num_steps, time_shift)
        results = [[] for _ in prompts]
        for j in range(num_images_per_prompt):
            _seed(seed + j)
            shape = (
                len(prompts),
                LATENT_CHANNELS,
                1,
                height // VAE_STRIDE,
                width // VAE_STRIDE,
            )
            z = noise_scale * torch.randn(shape).to(self.dtype).to(self.device)
            if guidance_scale > 0:
                z = torch.cat([z, z])
            set_generation_routing(
                self.core, tokens, positions, self.special_ids["pad_id"]
            )
            samples = sample_fn(
                z,
                self.core.t2i_generate,
                text_tokens=tokens,
                attention_mask=attention_mask,
                diffhead_attention_mask=flow_mask,
                modality_positions=positions,
                guidance_scale=guidance_scale,
            )[-1]
            if guidance_scale > 0:
                samples = samples.chunk(2)[0]
            for row, image in zip(results, self._decode(samples)):
                row.append(image)
        return results

    @torch.no_grad()
    def edit(
        self,
        sources,
        instructions,
        *,
        seed=42,
        guidance_scale=7.5,
        num_steps=50,
        time_shift=3.0,
        negative_prompt=EDIT_NEGATIVE_PROMPT,
    ):
        """Edit ``sources[i]`` (condition images) with ``instructions[i]``; one image each.

        The resolution bucket comes from the first source image. The default CFG null
        text is the fixed edit negative prompt the editing results were produced with.
        """
        if len(sources) != len(instructions):
            raise ValueError("sources and instructions must have the same length")
        sample_fn = self._sampler(num_steps, time_shift)
        outputs = []
        for images, instruction in zip(sources, instructions):
            height, width = select_bucket(*images[0].size, self.resolution_buckets)
            pixels = torch.stack(
                [image_to_tensor(image, (height, width)) for image in images]
            ).to(self.device)
            n_tokens = num_image_tokens(height, width)
            tokens, null_tokens, positions, null_positions = prepare_gen_input_edit(
                [instruction],
                self.tokenizer,
                n_tokens,
                self.special_ids,
                self.edit_max_seq_len - 2 * n_tokens - 6,
                self.device,
                negative_prompt,
                num_source_images=len(images),
            )
            source_latents = self.model.encode_posterior_mean(pixels)
            _seed(seed)
            # The reference edit path drew one CPU timestep normal per image span (sources +
            # target) between seeding and the noise draw; replay them so z matches per seed.
            for _ in range(len(images) + 1):
                torch.normal(mean=0.0, std=1.0, size=(1,))
            z = torch.randn(
                1, LATENT_CHANNELS, 1, height // VAE_STRIDE, width // VAE_STRIDE
            )
            z = z.to(self.dtype).to(self.device)
            if guidance_scale > 0:
                z = torch.cat([z, z])
                tokens = torch.cat([tokens, null_tokens])
                positions = torch.cat([positions, null_positions])
            attention_mask, flow_mask = self.model.create_attention_mask(
                tokens.size(0), tokens.size(1), positions, self.device, self.dtype
            )
            set_edit_routing(self.core, tokens, positions, self.special_ids["pad_id"])
            originals = source_latents.unsqueeze(0).expand(
                tokens.size(0), *source_latents.shape
            )
            samples = sample_fn(
                z,
                self.core.t2i_generate_edit,
                text_tokens=tokens,
                attention_mask=attention_mask,
                diffhead_attention_mask=flow_mask,
                modality_positions=positions,
                guidance_scale=guidance_scale,
                image_edit_original=originals,
            )[-1]
            if guidance_scale > 0:
                samples = samples.chunk(2)[0]
            outputs.append(self._decode(samples)[0])
        return outputs

    @torch.no_grad()
    def mmu(
        self,
        images,
        question,
        *,
        max_new_tokens=2048,
        max_context_tokens=16384,
        system_prompt=SYSTEM_PROMPT,
        return_trace=False,
    ):
        """Greedy answer to ``question`` about ``images`` (batch size 1).

        ``<image>`` marks image positions; missing placeholders are prepended. All
        images are resized to the bucket of the first one.
        """
        autocast = torch.autocast(
            device_type=self.device.type,
            dtype=self.dtype,
            enabled=self.device.type == "cuda" and self.dtype != torch.float32,
        )
        with autocast:
            input_embeds, positions = self._mmu_inputs(
                images, question, system_prompt, max_context_tokens
            )
            budget = min(max_new_tokens, max_context_tokens - input_embeds.shape[1])
            if max_new_tokens <= 0 or budget <= 0:
                raise ValueError(
                    "No output budget remains after the image/text context"
                )
            token_ids, ended_by_eos = self._greedy_decode(
                input_embeds, positions, budget
            )
        text = self.tokenizer.decode(token_ids, skip_special_tokens=True).strip()
        if not return_trace:
            return text
        if ended_by_eos:
            stop_reason = "eos"
        else:
            stop_reason = "context_limit" if budget != max_new_tokens else "length"
        return text, {"stop_reason": stop_reason, "num_tokens": len(token_ids)}

    def _mmu_inputs(self, images, question, system_prompt, max_context_tokens):
        if not images:
            raise ValueError("mmu requires at least one image")
        placeholders = question.count("<image>")
        if placeholders == 0:
            question = "<image>\n" * len(images) + question
        elif placeholders != len(images):
            raise ValueError(
                f"{placeholders} <image> placeholders for {len(images)} images"
            )
        height, width = select_bucket(*images[0].size, self.resolution_buckets)
        pixels = torch.stack(
            [image_to_tensor(image, (height, width)) for image in images]
        ).to(self.device)
        n_tokens = num_image_tokens(height, width)

        conversation = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]
        prompt = self.tokenizer.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True
        )
        ids = self.special_ids
        tokens, positions = [], []
        for token in self.tokenizer(prompt, add_special_tokens=False).input_ids:
            if token != ids["img_id"]:
                tokens.append(token)
                continue
            tokens.append(ids["boi_id"])
            positions.append([len(tokens), n_tokens])
            tokens.extend([ids["img_pad_id"]] * n_tokens)
            tokens.append(ids["eoi_id"])
        if len(positions) != len(images):
            raise RuntimeError("Image placeholders were lost by the chat template")
        if len(tokens) > max_context_tokens:
            raise ValueError(
                f"{len(tokens)} context tokens exceed max_context_tokens={max_context_tokens}"
            )

        text_tokens = torch.tensor([tokens], device=self.device)
        positions = torch.tensor([positions], device=self.device)
        latents = self.model.encode_posterior_mean(pixels)
        # Understanding images are clean: t = 1.
        timesteps = torch.ones(len(images), device=self.device)
        set_understanding_routing(self.core, 1, len(tokens), self.device)
        input_embeds = self.core(
            text_tokens,
            image_latents=latents,
            t=timesteps.to(self.dtype),
            modality_positions=positions,
            return_input_embeds=True,
        )
        return input_embeds, positions

    def _greedy_decode(self, input_embeds, positions, budget):
        """Greedy KV-cache decoding with all-U routing before every forward."""
        core = self.core
        mask, _ = self.model.create_attention_mask(
            1, input_embeds.shape[1], positions, self.device, self.dtype, backend="sdpa"
        )
        generated, past, embeds = [], None, input_embeds
        for _ in range(budget):
            set_understanding_routing(core, 1, embeds.shape[1], self.device)
            logits, past = core.decode_step(embeds, mask, past)
            token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            token_id = int(token.item())
            if token_id == self.special_ids["eos_id"]:
                return generated, True
            generated.append(token_id)
            embeds = core.showo.model.embed_tokens(token)
            mask = torch.cat([mask[0, 0, -1, :], mask.new_zeros(1)]).view(1, 1, 1, -1)
        return generated, False
