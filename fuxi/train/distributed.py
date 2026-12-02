# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Process-group init, FSDP2 wrapping, per-step reseeding and the VAE cuDNN warmup."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Sequence

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import (
    fully_shard,
    MixedPrecisionPolicy,
    register_fsdp_forward_method,
)

logger = logging.getLogger(__name__)

DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}
VAE_WARMUP_SEED = 120199


def init_distributed() -> tuple[int, int, torch.device]:
    """Initialize the default process group when launched by torchrun; return (rank, world, device)."""
    if "RANK" not in os.environ:
        device = (
            torch.device("cuda", 0)
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        if device.type == "cuda":
            torch.cuda.set_device(device)
        return 0, 1, device
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device)
    else:
        device = torch.device("cpu")
        dist.init_process_group("gloo")
    return dist.get_rank(), dist.get_world_size(), device


def barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


def apply_fsdp2(
    model: nn.Module,
    class_names: Sequence[str],
    device: torch.device,
    reshard_after_forward: bool = False,
    param_dtype: torch.dtype = torch.bfloat16,
    reduce_dtype: torch.dtype = torch.bfloat16,
) -> nn.Module:
    """fully_shard every module whose class name is in ``class_names`` (bottom-up), then the root.

    One-dimensional global mesh, no CPU offload. Also registers
    ``vae_cudnn_warmup_forward`` as an FSDP forward method on the root so the VAE
    warmup gathers the root-owned VAE parameters.
    """
    mesh = init_device_mesh(device.type, (dist.get_world_size(),))
    kwargs = dict(
        mesh=mesh,
        reshard_after_forward=reshard_after_forward,
        mp_policy=MixedPrecisionPolicy(
            param_dtype=param_dtype, reduce_dtype=reduce_dtype
        ),
    )
    names = set(class_names)
    num_sharded = 0
    for module in reversed(list(model.modules())):
        if type(module).__name__ in names:
            fully_shard(module, **kwargs)
            num_sharded += 1
    if num_sharded == 0:
        raise ValueError(f"No module matched the FSDP2 class names {sorted(names)}")
    fully_shard(model, **kwargs)
    if hasattr(model, "vae_cudnn_warmup_forward"):
        register_fsdp_forward_method(model, "vae_cudnn_warmup_forward")
    return model


def reseed(step: int, rank: int, world_size: int, base: int) -> None:
    """Key all training randomness (flow t/noise, dropout, VAE sampling) on (step, rank)."""
    seed = int(base) + int(step) * int(world_size) + int(rank)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def vae_cudnn_warmup(
    model: nn.Module,
    resolutions: Sequence[Sequence[int]],
    encoder_batch_size: int,
    decoder_batch_size: int,
) -> None:
    """Prime cuDNN autotuning for every image bucket synchronously on all ranks.

    Runs after the first training step of a process (once the FSDP2 root has done its
    lazy init), including after every resume. Per-rank aspect ratios otherwise expose
    each rank to the first-use cuDNN search at a different step, which stalls the
    collectives. Synthetic gradients are cleared and no optimizer step is taken; with
    a frozen VAE only the encoder runs, under no_grad.
    """
    vae = model.showo_model.vision_model.vae
    frozen = not any(p.requires_grad for p in vae.parameters())
    device = next(vae.parameters()).device
    started = time.perf_counter()
    with torch.random.fork_rng(devices=[device]):
        torch.manual_seed(VAE_WARMUP_SEED)
        for height, width in resolutions:
            encoder_input = torch.randn(
                encoder_batch_size,
                12,
                1,
                height // 2,
                width // 2,
                device=device,
                dtype=torch.bfloat16,
            )
            vae.clear_cache()
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16
            ), torch.set_grad_enabled(not frozen):
                encoded = model.vae_cudnn_warmup_forward(encoder_input, decode=False)
                encoder_loss = encoded.float().square().mean()
            if not frozen:
                encoder_loss.backward()
                model.zero_grad(set_to_none=True)
                decoder_input = torch.randn(
                    decoder_batch_size,
                    int(vae.z_dim),
                    1,
                    height // 16,
                    width // 16,
                    device=device,
                    dtype=torch.bfloat16,
                )
                vae.clear_cache()
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    decoded = model.vae_cudnn_warmup_forward(decoder_input, decode=True)
                    decoder_loss = decoded.float().square().mean()
                decoder_loss.backward()
                model.zero_grad(set_to_none=True)
            vae.clear_cache()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    barrier()
    logger.info(
        "VAE cuDNN warmup: resolutions=%s elapsed=%.1fs",
        list(map(tuple, resolutions)),
        time.perf_counter() - started,
    )
