# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""End-to-end unified VAE utilities: posterior-mean task latents and task-routed VAE gradients."""

from collections.abc import Sequence

import torch
from fuxi.model.routing import UNDERSTANDING_DATA_TYPES


def edit_image_layout(
    flattened_image_count: int, images_per_sample: int
) -> list[tuple[int, bool]]:
    """Map flattened edit images to ``(sample_index, is_target)``.

    Edit tensors use row-major ``[B, N, ...]`` order: the first ``N - 1`` images of
    every sample are clean conditions and the final image is the noisy target.
    """
    if images_per_sample < 2:
        raise ValueError("Edit samples require at least one condition and target")
    if flattened_image_count <= 0:
        raise ValueError("flattened_image_count must be positive")
    if flattened_image_count % images_per_sample != 0:
        raise ValueError(
            f"{flattened_image_count} flattened edit images are not divisible "
            f"by images_per_sample={images_per_sample}"
        )
    return [
        (index // images_per_sample, index % images_per_sample == images_per_sample - 1)
        for index in range(flattened_image_count)
    ]


def valid_interleaved_image_indices(
    image_counts: Sequence[int] | torch.Tensor,
    images_per_sample: int,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Return flattened indices of the real images in a padded multi-image batch."""
    if images_per_sample <= 0 or batch_size <= 0:
        raise ValueError("images_per_sample and batch_size must be positive")
    if torch.is_tensor(image_counts):
        counts = [int(value) for value in image_counts.detach().cpu().reshape(-1)]
    else:
        counts = [int(value) for value in image_counts]
    if len(counts) != batch_size:
        raise ValueError(f"Expected {batch_size} image_count values, got {len(counts)}")
    if any(count <= 0 or count > images_per_sample for count in counts):
        raise ValueError(
            f"image_count values {counts} must be in [1, {images_per_sample}]"
        )
    indices = [
        sample_index * images_per_sample + image_index
        for sample_index, count in enumerate(counts)
        for image_index in range(count)
    ]
    return torch.tensor(indices, dtype=torch.long, device=device)


def cast_tensor_to_module_dtype(
    tensor: torch.Tensor, module: torch.nn.Module
) -> torch.Tensor:
    """Match a floating-point input to a module's parameter dtype (e.g. a bf16 VAE)."""
    if not tensor.is_floating_point():
        return tensor
    first_parameter = next(module.parameters(), None)
    if first_parameter is None or tensor.dtype == first_parameter.dtype:
        return tensor
    return tensor.to(dtype=first_parameter.dtype)


def select_vae_task_latents(
    sampled_latents: torch.Tensor,
    posterior_mean: torch.Tensor,
    use_posterior_mean: bool,
) -> torch.Tensor:
    """Select the task coordinates without changing the reconstruction coordinates."""
    if sampled_latents.shape != posterior_mean.shape:
        raise ValueError(
            "Sampled latent and posterior mean shapes must match, got "
            f"{sampled_latents.shape} and {posterior_mean.shape}"
        )
    return posterior_mean if use_posterior_mean else sampled_latents


def route_vae_gradients_by_task(
    latents: torch.Tensor,
    data_type: Sequence[str],
    understanding_grad_scale: float = 1.0,
    generation_grad_scale: float = 0.0,
    preserve_uniform_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Route task gradients into the VAE independently for U and G rows.

    The returned mask is ``True`` for generation rows. Routing happens before the
    flow-matching noise and targets are built, so neither side of the generation
    flow loss reaches the VAE unless enabled. The scales change only gradients,
    never forward values.
    """
    if understanding_grad_scale < 0.0:
        raise ValueError("understanding_grad_scale must be non-negative")
    if generation_grad_scale < 0.0:
        raise ValueError("generation_grad_scale must be non-negative")

    types = list(data_type)
    if len(types) == 1 and latents.shape[0] != 1:
        types = types * latents.shape[0]
    if len(types) != latents.shape[0]:
        raise ValueError(
            f"Expected one data_type per latent row, got {len(types)} for batch {latents.shape[0]}"
        )
    generation_flags = [
        sample_type not in UNDERSTANDING_DATA_TYPES for sample_type in types
    ]
    is_generation = torch.tensor(
        generation_flags, dtype=torch.bool, device=latents.device
    )

    def gradient_scaled(value: torch.Tensor, scale: float) -> torch.Tensor:
        if scale == 0.0:
            return value.detach()
        if scale == 1.0:
            return value
        return value.detach() + scale * (value - value.detach())

    understanding_latents = gradient_scaled(latents, understanding_grad_scale)
    generation_latents = gradient_scaled(latents, generation_grad_scale)
    if not preserve_uniform_graph:
        if all(generation_flags):
            return generation_latents, is_generation
        if not any(generation_flags):
            return understanding_latents, is_generation

    # FSDP2 needs every rank to traverse the sharded parameter groups in the same
    # backward order. Always emitting the ``where`` node keeps one autograd topology
    # for all-U, all-G and mixed local batches: masked rows contribute exact zeros
    # and the forward values are unchanged.
    broadcast_shape = (latents.shape[0],) + (1,) * (latents.ndim - 1)
    routed = torch.where(
        is_generation.view(broadcast_shape), generation_latents, understanding_latents
    )
    return routed, is_generation
