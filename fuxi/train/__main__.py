# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Fuxi training entry point.

    torchrun --nnodes N --nproc_per_node G -m fuxi.train \\
        --config configs/train/pretrain.yaml output_dir=/path/to/run [key=value ...]

Per-step order (s = completed steps): batch -> VAE update flag (s % vae_update_every == 0)
-> MoE load collection on + reseed(s) -> forward -> flags off -> loss (+ reconstruction)
-> backward -> clip main group, clip VAE group -> MoE bias update -> optimizer step
-> EMA update -> LR step -> (first step of the process) VAE cuDNN warmup -> save/export.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import logging
import os
import random
import signal
import time

import numpy as np
import torch
import torch.distributed as dist
from fuxi.config import load_config
from fuxi.data import build_train_loader, RESOLUTION_BUCKETS_512
from fuxi.model import build_model, ReconstructionLoss
from fuxi.tokenizer import build_tokenizer
from fuxi.train.checkpoint import (
    export_weights,
    load_checkpoint,
    load_init_weights,
    resolve_resume,
    save_checkpoint,
)
from fuxi.train.distributed import (
    apply_fsdp2,
    DTYPES,
    init_distributed,
    reseed,
    vae_cudnn_warmup,
)
from fuxi.train.ema import ShardedEMA
from fuxi.train.optim import (
    build_lr_scheduler,
    build_param_groups,
    clip_grad_norm_per_group,
)
from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger("fuxi.train")


def _to_device(batch: dict, device: torch.device) -> dict:
    return {
        k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }


def _any_rank(flag: bool, device: torch.device) -> bool:
    if not dist.is_initialized():
        return flag
    t = torch.tensor([int(flag)], device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item())


def train(cfg: DictConfig, tokenizer=None) -> list[dict]:
    """Run training; returns one record per step run by this process (rank-local losses)."""
    tc = cfg.train
    output_dir = cfg.output_dir
    rank, world, device = init_distributed()
    torch.backends.cudnn.benchmark = bool(tc.cudnn_benchmark)
    if tc.vae_warmup.enabled and not (
        device.type == "cuda" and torch.backends.cudnn.benchmark
    ):
        raise ValueError(
            "train.vae_warmup requires CUDA with train.cudnn_benchmark=true"
        )

    resolved = OmegaConf.to_yaml(cfg, resolve=True)
    config_sha = hashlib.sha256(resolved.encode()).hexdigest()
    if rank == 0:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "config.yaml"), "w") as f:
            f.write(resolved)

    # Seed before construction so initialization is identical across runs/variants.
    random.seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    torch.manual_seed(int(cfg.seed))
    model = build_model(cfg.model)
    if tc.init_from:
        # Before the EMA copy and FSDP, so the shadow starts from the init weights.
        load_init_weights(model, tc.init_from, use_ema=bool(tc.init_use_ema))
    ema_model = copy.deepcopy(model)

    if tc.fsdp.enabled:
        for m in (model, ema_model):
            apply_fsdp2(
                m,
                tc.fsdp.module_classes,
                device,
                reshard_after_forward=bool(tc.fsdp.reshard_after_forward),
                param_dtype=DTYPES[tc.fsdp.param_dtype],
                reduce_dtype=DTYPES[tc.fsdp.reduce_dtype],
            )
    else:
        if world > 1:
            raise ValueError("train.fsdp.enabled=false supports a single process only")
        model.to(device)
        ema_model.to(device)
    ema = ShardedEMA(
        ema_model,
        ema_decay=float(tc.ema.decay),
        use_buffers=bool(tc.ema.use_buffers),
        use_lit=bool(tc.ema.use_lit),
        device=device,
    )

    optimizer = torch.optim.AdamW(
        build_param_groups(
            model,
            float(tc.lr),
            float(tc.weight_decay),
            float(tc.vae_lr),
            float(tc.vae_weight_decay),
        ),
        lr=float(tc.lr),
        betas=tuple(tc.betas),
        eps=float(tc.eps),
        weight_decay=float(tc.weight_decay),
        amsgrad=False,
    )
    clip_norms = [tc.main_clip_grad_norm, tc.vae_clip_grad_norm][
        : len(optimizer.param_groups)
    ]
    scheduler = build_lr_scheduler(optimizer, tc.lr_schedule)

    step, data_state = 0, None
    resume_dir = resolve_resume(output_dir, tc.resume)
    if resume_dir:
        step, data_state = load_checkpoint(
            resume_dir, model, optimizer, ema, scheduler, world, config_sha
        )
    elif tc.get("continue_from"):
        # Next part of one schedule (e.g. sft -> sft_edit): model, optimizer, EMA, LR
        # schedule and step carry over; this config's data starts from its beginning.
        step, _ = load_checkpoint(
            tc.continue_from, model, optimizer, ema, scheduler, world
        )

    tokenizer, special_ids = build_tokenizer(
        tokenizer if tokenizer is not None else cfg.data.tokenizer
    )
    loader = build_train_loader(cfg.data, tokenizer, special_ids, rank, world)
    if data_state is not None:
        loader.load_state_dict(data_state)

    reconstruction_loss = ReconstructionLoss(
        w_l1=float(tc.reconstruction.w_l1),
        w_lpips=float(tc.reconstruction.w_lpips),
        lpips_path=tc.reconstruction.get("lpips_path"),
    )
    autocast_dtype = DTYPES[tc.precision]
    writer = None
    if rank == 0:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(os.path.join(output_dir, "tb"))

    stop_requested = False

    def _on_sigterm(signum, frame):
        nonlocal stop_requested
        stop_requested = True
        logger.warning("SIGTERM received; saving at the next step boundary")

    def save():
        save_checkpoint(
            output_dir, step, model, optimizer, ema, scheduler, loader, config_sha
        )

    previous_handler = signal.signal(signal.SIGTERM, _on_sigterm)
    start_step = step
    history: list[dict] = []
    warmup_pending = bool(tc.vae_warmup.enabled)
    model.train()
    try:
        last_time = time.perf_counter()
        while step < tc.max_steps:
            try:
                batch = _to_device(next(loader), device)
            except StopIteration:
                logger.info("Data exhausted at step %d", step)
                break
            vae_step = step % int(tc.vae_update_every) == 0
            model.set_vae_update(vae_step)
            model.set_moe_load_collection(True)
            reseed(step, rank, world, tc.training_rng_seed)
            # The reconstruction loss shares the forward's autocast.
            with torch.autocast(
                device.type,
                dtype=autocast_dtype,
                enabled=autocast_dtype != torch.float32,
            ):
                try:
                    out = model(batch)
                finally:
                    # Off before backward: non-reentrant checkpoint recomputation must
                    # not count the same tokens twice, and later forwards stay recon-free.
                    model.set_moe_load_collection(False)
                    model.set_vae_update(False)
                loss = out["loss"]
                recon_terms = {}
                if out.get("recon_pred") is not None:
                    recon_loss, recon_terms = reconstruction_loss(
                        out["recon_pred"], out["recon_target"]
                    )
                    loss = loss + float(tc.vae_reconstruction_coeff) * recon_loss
                    recon_terms = {"rec_loss": recon_loss.detach(), **recon_terms}
            loss.backward()

            # Separate clips: reconstruction gradients must not rescale the backbone.
            grad_norms = [
                clip_grad_norm_per_group(group["params"], max_norm, device)
                for group, max_norm in zip(optimizer.param_groups, clip_norms)
            ]
            total_norm = torch.stack(grad_norms).square().sum().sqrt()
            model.moe_update_biases()
            if tc.skip_nonfinite_grad and not torch.isfinite(total_norm):
                logger.warning(
                    "Non-finite gradient norm at step %d; skipping the update", step
                )
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            ema.update_parameters(model)
            scheduler.step()
            step += 1

            if warmup_pending:
                warmup_pending = False
                vae_cudnn_warmup(
                    model,
                    tc.vae_warmup.get(
                        "resolutions",
                        cfg.data.get("resolution_buckets", RESOLUTION_BUCKETS_512),
                    ),
                    int(tc.vae_warmup.encoder_batch_size),
                    int(tc.vae_warmup.decoder_batch_size),
                )

            record = {"step": step - 1, "loss": loss.item(), "recon": bool(recon_terms)}
            history.append(record)
            if step % int(tc.log_every) == 0 and rank == 0:
                now = time.perf_counter()
                scalars = {
                    "train/loss": record["loss"],
                    "train/loss_ntp": float(out["loss_ntp"].detach()),
                    "train/loss_flow": float(out["loss_flow"].detach()),
                    "train/grad_norm": float(total_norm),
                    "train/grad_norm_main": float(grad_norms[0]),
                    "train/lr": optimizer.param_groups[0]["lr"],
                    "train/step_time": (now - last_time) / int(tc.log_every),
                }
                if len(grad_norms) > 1:
                    scalars["train/grad_norm_vae"] = float(grad_norms[1])
                    scalars["train/lr_vae"] = optimizer.param_groups[1]["lr"]
                scalars.update({f"train/{k}": float(v) for k, v in recon_terms.items()})
                for key, value in scalars.items():
                    writer.add_scalar(key, value, step)
                logger.info(
                    "step %d loss %.4f ntp %.4f flow %.4f gnorm %.3f lr %.3g %.2fs/it",
                    step,
                    scalars["train/loss"],
                    scalars["train/loss_ntp"],
                    scalars["train/loss_flow"],
                    scalars["train/grad_norm"],
                    scalars["train/lr"],
                    scalars["train/step_time"],
                )
                last_time = now

            stop_requested = _any_rank(stop_requested, device)
            if step % int(tc.ckpt_every) == 0 or stop_requested:
                save()
            if step % int(tc.export_every) == 0:
                export_weights(output_dir, step, model, ema)
            if stop_requested:
                break
        # Normal end (max_steps or data exhausted): checkpoint and export the final step.
        if not stop_requested and step > start_step:
            if step % int(tc.ckpt_every):
                save()
            if step % int(tc.export_every):
                export_weights(output_dir, step, model, ema)
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
        if writer is not None:
            writer.close()
    return history


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m fuxi.train", description="Train Fuxi (launch with torchrun)."
    )
    parser.add_argument("--config", required=True, help="configs/train/*.yaml")
    parser.add_argument(
        "overrides",
        nargs="*",
        help="OmegaConf dotlist, e.g. output_dir=/path train.lr=1e-4",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    train(load_config(args.config, args.overrides))
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
