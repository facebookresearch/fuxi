# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""build_train_loader: per-stream StatefulDataLoaders (+ bucketing) under a stream mixer or a
fixed task schedule, exposed as one stateful iterator of flat batches.

data config (see configs/data/*.yaml):
  tokenizer, mode: weighted_streams | fixed_schedule, seed, total_steps (fixed_schedule),
  num_workers: 8, prefetch_factor: 8, cond_dropout_prob: 0.1, sync_check: false,
  resolution_buckets: [[H, W], ...] (default RESOLUTION_BUCKETS_512),
  streams: {name: {weight | steps, batch_size, bucketing, seed, replacement_seed,
                   max_replacement_attempts: 16, worker_seed (default: data seed + 1),
                   sources: {name: source config}}}
Source config keys are documented on SampleTransform; each also needs manifest, image_root, weight.
"""

import torch
from fuxi.data.bucketing import BucketBatcher
from fuxi.data.samplers import (
    FixedTaskSchedule,
    ranked_torch_generator,
    seed_worker_deterministic,
    StreamMixer,
    WeightedSourceSampler,
)
from fuxi.data.sources import ManifestDataset, WeightedMultiSourceDataset
from fuxi.data.transforms import RESOLUTION_BUCKETS_512, SampleTransform
from omegaconf import DictConfig, OmegaConf
from torchdata.stateful_dataloader import StatefulDataLoader


def collate(samples):
    """List of sample dicts -> dict of stacked tensors / lists (None stays None)."""
    batch = {}
    for key, first in samples[0].items():
        values = [s[key] for s in samples]
        if first is None:
            batch[key] = None
        elif isinstance(first, torch.Tensor):
            batch[key] = torch.stack(values)
        else:
            batch[key] = values
    return batch


class TrainLoader:
    """Iterator over flat training batches with a picklable, rank-local state_dict."""

    def __init__(self, streams):
        self.streams = streams
        self._iterator = None

    def __iter__(self):
        return self

    def __next__(self):
        if self._iterator is None:
            self._iterator = iter(self.streams)
        batch = next(self._iterator)
        batch.pop("source", None)
        return batch

    def state_dict(self):
        return self.streams.state_dict()

    def load_state_dict(self, state):
        self.streams.load_state_dict(state)
        self._iterator = None


def _build_stream(index, stream, cfg, tokenizer, special_ids, rank, world_size):
    buckets = cfg.get("resolution_buckets", RESOLUTION_BUCKETS_512)
    bucketing = bool(stream.get("bucketing", False))
    sources = {}
    for name, src in stream["sources"].items():
        if bucketing and src["type"] == "text":
            raise ValueError(f"Text source {name!r} cannot be in a bucketing stream")
        transform = SampleTransform(
            src, tokenizer, special_ids, cfg.get("cond_dropout_prob", 0.1), buckets
        )
        sources[name] = (
            ManifestDataset(src["manifest"], src.get("image_root", "")),
            transform,
        )
    dataset = WeightedMultiSourceDataset(
        sources, stream["replacement_seed"], stream.get("max_replacement_attempts", 16)
    )
    sampler = WeightedSourceSampler(
        sizes={name: len(manifest) for name, (manifest, _) in sources.items()},
        weights={name: float(src.get("weight", 1.0)) for name, src in stream["sources"].items()},
        batch_size=1 if bucketing else stream["batch_size"],
        seed=stream["seed"],
        rank=rank,
        world_size=world_size,
    )
    num_workers = int(cfg.get("num_workers", 8))
    worker_kwargs = {}
    if num_workers > 0:
        worker_kwargs = dict(
            prefetch_factor=cfg.get("prefetch_factor", 8),
            persistent_workers=True,
            multiprocessing_context="forkserver",
        )
    loader = StatefulDataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate,
        # Worker RNG seed, default data seed + 1; streams reused from an earlier stage keep theirs.
        generator=ranked_torch_generator(
            int(stream.get("worker_seed", int(cfg["seed"]) + 1)), stream=index, rank=rank
        ),
        worker_init_fn=seed_worker_deterministic,
        **worker_kwargs,
    )
    return BucketBatcher(loader, stream["batch_size"]) if bucketing else loader


def build_train_loader(data_cfg, tokenizer, special_ids, rank=0, world_size=1):
    """Build the training data iterator for this rank (see the module docstring for the config)."""
    cfg = (
        OmegaConf.to_container(data_cfg, resolve=True)
        if isinstance(data_cfg, DictConfig)
        else dict(data_cfg)
    )
    streams = {
        name: _build_stream(i, stream, cfg, tokenizer, special_ids, rank, world_size)
        for i, (name, stream) in enumerate(cfg["streams"].items())
    }
    if cfg["mode"] == "weighted_streams":
        weights = {name: float(s["weight"]) for name, s in cfg["streams"].items()}
        mixer = StreamMixer(streams, weights, cfg["seed"], sync_check=cfg.get("sync_check", False))
    elif cfg["mode"] == "fixed_schedule":
        counts = {name: int(s["steps"]) for name, s in cfg["streams"].items()}
        mixer = FixedTaskSchedule(streams, counts, int(cfg["total_steps"]), cfg["seed"], world_size)
    else:
        raise ValueError(f"Unknown data mode {cfg['mode']!r}")
    return TrainLoader(mixer)
