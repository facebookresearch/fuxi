# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Resumable DCP checkpoints, per-rank data state, safetensors export and init-from loading.

Layout under ``output_dir``::

    ckpt/step_{N:08d}/      DCP shards of {model, optim, ema (module.* + n_averaged), sched, step}
    ckpt/step_{N:08d}/data/rank_{r:05d}.pt   per-rank data loader state
    ckpt/step_{N:08d}/meta.json              {step, world_size, config_sha}
    ckpt/latest                              name of the newest complete step directory
    export/step_{N:08d}/{model,ema}.safetensors   full FuxiBase state dicts

Usage: python -m fuxi.train.checkpoint export --ckpt DIR --out DIR [--bf16]
"""

from __future__ import annotations

import argparse
import json
import logging
import os

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from fuxi.train.distributed import barrier
from safetensors.torch import save_file
from torch import nn
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.metadata import TensorStorageMetadata
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
    StateDictOptions,
)

logger = logging.getLogger(__name__)


def _rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def step_dir(output_dir: str, step: int) -> str:
    return os.path.join(output_dir, "ckpt", f"step_{step:08d}")


def resolve_resume(output_dir: str, resume: str | None) -> str | None:
    """``auto`` -> the directory named in ckpt/latest (None if absent); a path -> that path."""
    if not resume:
        return None
    if resume != "auto":
        return resume
    latest = os.path.join(output_dir, "ckpt", "latest")
    if not os.path.exists(latest):
        return None
    with open(latest) as f:
        return os.path.join(output_dir, "ckpt", f.read().strip())


def _state(model, optimizer, ema, scheduler, step: int) -> dict:
    return {
        "model": get_model_state_dict(model),
        "optim": get_optimizer_state_dict(model, optimizer),
        "ema": get_model_state_dict(ema),
        "sched": scheduler.state_dict(),
        "step": step,
    }


def save_checkpoint(
    output_dir, step, model, optimizer, ema, scheduler, loader, config_sha
) -> str:
    """Collective. Writes the DCP shards and this rank's data state, then rank 0 moves ckpt/latest."""
    path = step_dir(output_dir, step)
    dcp.save(_state(model, optimizer, ema, scheduler, step), checkpoint_id=path)
    rank = _rank()
    os.makedirs(os.path.join(path, "data"), exist_ok=True)
    torch.save(loader.state_dict(), os.path.join(path, "data", f"rank_{rank:05d}.pt"))
    if rank == 0:
        world = dist.get_world_size() if dist.is_initialized() else 1
        with open(os.path.join(path, "meta.json"), "w") as f:
            json.dump({"step": step, "world_size": world, "config_sha": config_sha}, f)
    barrier()
    if rank == 0:
        latest = os.path.join(output_dir, "ckpt", "latest")
        with open(latest + ".tmp", "w") as f:
            f.write(os.path.basename(path))
        os.replace(latest + ".tmp", latest)
        logger.info("Saved checkpoint %s", path)
    return path


def load_checkpoint(
    path,
    model,
    optimizer,
    ema,
    scheduler,
    world_size: int,
    config_sha: str | None = None,
):
    """Restore model/optimizer/EMA/scheduler in place; return (step, this rank's data state)."""
    with open(os.path.join(path, "meta.json")) as f:
        meta = json.load(f)
    if meta["world_size"] != world_size:
        raise ValueError(
            f"Checkpoint {path} was written with world size {meta['world_size']}, "
            f"but this run has {world_size}; the per-rank data state requires the same world size"
        )
    if config_sha is not None and meta.get("config_sha") != config_sha:
        logger.warning("Resuming %s with a different resolved config", path)
    state = _state(model, optimizer, ema, scheduler, 0)
    dcp.load(state, checkpoint_id=path)
    set_model_state_dict(model, state["model"])
    set_optimizer_state_dict(model, optimizer, state["optim"])
    set_model_state_dict(ema, state["ema"])
    scheduler.load_state_dict(state["sched"])
    step = int(state["step"])
    _check_resumed(optimizer, scheduler, step)
    # Our own trainer-written loader state (RNG and bucket queues), hence weights_only=False.
    data_state = torch.load(
        os.path.join(path, "data", f"rank_{_rank():05d}.pt"),
        map_location="cpu",
        weights_only=False,
    )
    logger.info("Resumed from %s at step %d", path, step)
    return step, data_state


def _check_resumed(optimizer, scheduler, step: int) -> None:
    # get_optimizer_state_dict pre-creates zero Adam state, so check that real
    # momentum arrived on a bounded sample of non-empty local shards.
    found, checked = False, 0
    for values in optimizer.state.values():
        momentum = values.get("exp_avg")
        if momentum is None:
            continue
        local = momentum.to_local() if hasattr(momentum, "to_local") else momentum
        if local.numel() == 0:
            continue
        checked += 1
        if local.abs().max().item() > 0:
            found = True
            break
        if checked >= 16:
            break
    if not found:
        raise RuntimeError("Sampled Adam momentum is zero after checkpoint loading")
    if scheduler.last_epoch != step:
        raise RuntimeError(
            f"Scheduler restored at {scheduler.last_epoch}, expected {step}"
        )


def _save_safetensors(
    state_dict: dict, path: str, dtype: torch.dtype | None = None
) -> None:
    out, seen = {}, set()
    for key, value in state_dict.items():
        value = value.detach()
        if dtype is not None and value.is_floating_point():
            value = value.to(dtype)
        # safetensors rejects shared storage (tied lm_head / embed_tokens).
        if value.numel() and value.data_ptr() in seen:
            value = value.clone()
        seen.add(value.data_ptr())
        out[key] = value.contiguous()
    save_file(out, path)


def export_weights(
    output_dir: str, step: int, model: nn.Module, ema, dtype: torch.dtype | None = None
) -> str:
    """Collective. Rank 0 writes the full online and EMA state dicts as safetensors."""
    options = StateDictOptions(full_state_dict=True, cpu_offload=True)
    model_sd = get_model_state_dict(model, options=options)
    ema_sd = get_model_state_dict(ema.module, options=options)
    path = os.path.join(output_dir, "export", f"step_{step:08d}")
    if _rank() == 0:
        os.makedirs(path, exist_ok=True)
        _save_safetensors(model_sd, os.path.join(path, "model.safetensors"), dtype)
        _save_safetensors(ema_sd, os.path.join(path, "ema.safetensors"), dtype)
        logger.info("Exported %s", path)
    barrier()
    return path


def _dcp_template(metadata, prefix: str) -> dict:
    return {
        key[len(prefix) :]: torch.empty(meta.size, dtype=meta.properties.dtype)
        for key, meta in metadata.state_dict_metadata.items()
        if key.startswith(prefix) and isinstance(meta, TensorStorageMetadata)
    }


def load_dcp_weights(path: str, use_ema: bool) -> dict:
    """Read the full online (``model``) or EMA weights from a DCP step directory, without a model."""
    key = "ema" if use_ema else "model"
    weights = _dcp_template(FileSystemReader(path).read_metadata(), key + ".")
    if not weights:
        raise ValueError(f"{path} has no '{key}.*' tensors")
    dcp.load(
        {key: weights}, checkpoint_id=path
    )  # reads only these keys, not the optimizer
    if use_ema:  # module.* + n_averaged -> plain model keys
        weights = {
            k[len("module.") :]: v
            for k, v in weights.items()
            if k.startswith("module.")
        }
    return weights


def load_init_weights(model: nn.Module, path: str, use_ema: bool = True) -> None:
    """Initialize a fresh (unsharded) model before the EMA copy and FSDP.

    ``path`` is a safetensors/torch file, an export directory ({model,ema}.safetensors)
    or a DCP step directory. Loading is strict.
    """
    if os.path.isdir(path) and os.path.exists(os.path.join(path, ".metadata")):
        model.load_state_dict(load_dcp_weights(path, use_ema), strict=True)
    elif os.path.isdir(path):
        model.load_checkpoint(
            os.path.join(path, "ema.safetensors" if use_ema else "model.safetensors"),
            strict=True,
        )
    else:
        model.load_checkpoint(path, strict=True)
    logger.info("Initialized weights from %s (use_ema=%s)", path, use_ema)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m fuxi.train.checkpoint")
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser(
        "export", help="Convert a DCP step directory to {model,ema}.safetensors"
    )
    export.add_argument("--ckpt", required=True, help="ckpt/step_XXXXXXXX directory")
    export.add_argument("--out", required=True)
    export.add_argument(
        "--bf16", action="store_true", help="Cast floating tensors to bfloat16"
    )
    args = parser.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    dtype = torch.bfloat16 if args.bf16 else None
    for name, use_ema in (("model", False), ("ema", True)):
        _save_safetensors(
            load_dcp_weights(args.ckpt, use_ema),
            os.path.join(args.out, f"{name}.safetensors"),
            dtype,
        )
    print(f"Wrote {args.out}/model.safetensors and ema.safetensors")


if __name__ == "__main__":
    main()
