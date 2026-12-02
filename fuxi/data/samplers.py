# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Deterministic, resumable samplers.

Two levels: WeightedSourceSampler picks a source per batch inside one stream and walks a
rank-sharded permutation of that source; StreamMixer (weighted) or FixedTaskSchedule (exact
counts) picks the stream for each training step, identically on every rank.
"""

import hashlib
import json
import logging
import os
import random

import numpy as np
import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


def ranked_torch_generator(
    seed, stream=0, rank=None, rank_stride=1_000_003, stream_stride=10_000_019
):
    """CPU generator seeded from (seed, rank, stream); pass as StatefulDataLoader(generator=...).

    It makes worker RNG independent of model RNG while giving every rank different
    augmentation and U/G draws, with exact replay at a fixed world size.
    """
    if rank is None:
        rank = dist.get_rank() if dist.is_initialized() else int(os.environ.get("RANK", 0))
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed + rank * rank_stride + stream * stream_stride)
    return generator


def seed_worker_deterministic(worker_id):
    """Reset Python/NumPy/torch RNG from the per-worker torch seed (needed under forkserver,
    because the transforms use Python `random`)."""
    info = torch.utils.data.get_worker_info()
    if info is None:
        raise RuntimeError("seed_worker_deterministic must run in a data worker")
    worker_seed = int(info.seed) & 0xFFFFFFFF
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def _collective_device():
    return (
        torch.device("cuda", torch.cuda.current_device())
        if dist.get_backend() == "nccl"
        else torch.device("cpu")
    )


class WeightedSourceSampler:
    """Infinite batch sampler yielding [(source, row)] * batch_size, one source per batch.

    The source is drawn from a seeded generator over `weights`. Each source walks a seeded
    permutation of its rows, sharded across ranks with drop_last (rank r takes perm[r::world]);
    when a shard is exhausted it wraps around to the next epoch's permutation (seed row_seed + epoch).
    """

    def __init__(self, sizes, weights, batch_size, seed, rank=0, world_size=1, row_seed=1):
        if set(sizes) != set(weights):
            raise ValueError("Source sizes and weights must have the same names")
        total = float(sum(weights.values()))
        if total <= 0:
            raise ValueError("Source weights must sum to a positive value")
        for name, size in sizes.items():
            if size < world_size:
                raise ValueError(
                    f"Source {name!r} has {size} rows, fewer than world_size={world_size}"
                )
        self.names = list(sizes)
        self.sizes = dict(sizes)
        self.probabilities = torch.tensor(
            [weights[n] / total for n in self.names], dtype=torch.float64
        )
        self.batch_size = int(batch_size)
        self.rank, self.world_size = int(rank), int(world_size)
        # Every source in the reference recipes used row-order seed 1.
        self.row_seed = int(row_seed)
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(int(seed))
        self.cursors = {n: [0, 0] for n in self.names}  # [epoch, position in this rank's shard]
        self._shards = {}

    def _shard(self, name, epoch):
        cached = self._shards.get(name)
        if cached is None or cached[0] != epoch:
            # Materializes randperm(n) once per epoch; fine up to a few hundred million rows.
            generator = torch.Generator(device="cpu")
            generator.manual_seed(self.row_seed + epoch)
            n = self.sizes[name]
            perm = torch.randperm(n, generator=generator)
            cached = (
                epoch,
                perm[self.rank : n - n % self.world_size : self.world_size].tolist(),
            )
            self._shards[name] = cached
        return cached[1]

    def _next_row(self, name):
        epoch, position = self.cursors[name]
        shard = self._shard(name, epoch)
        if position >= len(shard):
            epoch, position = epoch + 1, 0
            shard = self._shard(name, epoch)
        self.cursors[name] = [epoch, position + 1]
        return shard[position]

    def __iter__(self):
        while True:
            index = int(
                torch.multinomial(self.probabilities, 1, replacement=True, generator=self.generator)
            )
            name = self.names[index]
            yield [(name, self._next_row(name)) for _ in range(self.batch_size)]

    def state_dict(self):
        return {
            "generator": self.generator.get_state(),
            "cursors": {n: list(c) for n, c in self.cursors.items()},
            "rank": self.rank,
            "world_size": self.world_size,
        }

    def load_state_dict(self, state):
        if (state["rank"], state["world_size"]) != (self.rank, self.world_size):
            raise ValueError(
                "Exact data resume requires the same rank and world size: "
                f"checkpoint={state['rank']}/{state['world_size']}, current={self.rank}/{self.world_size}"
            )
        if set(state["cursors"]) != set(self.names):
            raise ValueError("Checkpoint source names do not match the current configuration")
        self.generator.set_state(state["generator"])
        self.cursors = {n: list(c) for n, c in state["cursors"].items()}


class StreamMixer:
    """Draw one child stream per step from a private CPU generator (identical on all ranks).

    sync_check: when torch.distributed is initialized, broadcast rank 0's draw every step and
    fail if any rank disagrees. Exhausted children are restarted.
    """

    def __init__(self, loaders, weights, seed, sync_check=False):
        if set(loaders) != set(weights):
            raise ValueError("Stream names and weights must match")
        total = float(sum(weights.values()))
        if total <= 0:
            raise ValueError("Stream weights must sum to a positive value")
        self.loaders = dict(loaders)
        self.names = list(loaders)
        self.probabilities = torch.tensor(
            [weights[n] / total for n in self.names], dtype=torch.float64
        )
        self.sync_check = bool(sync_check)
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(int(seed))
        self._iterators = {}  # created lazily so a restored state applies before any worker starts
        self.draws = 0
        self.yielded = 0

    def _iterator(self, name):
        if name not in self._iterators:
            self._iterators[name] = iter(self.loaders[name])
        return self._iterators[name]

    def _draw(self):
        index = int(
            torch.multinomial(self.probabilities, 1, replacement=True, generator=self.generator)
        )
        self.draws += 1
        if self.sync_check and dist.is_initialized():
            rank0 = torch.tensor([index], dtype=torch.int64, device=_collective_device())
            dist.broadcast(rank0, src=0)
            if int(rank0.item()) != index:
                raise RuntimeError(f"Stream draw differs from rank 0 at draw {self.draws}")
        return index

    def __iter__(self):
        while True:
            name = self.names[self._draw()]
            try:
                batch = next(self._iterator(name))
            except StopIteration:
                logger.info("Stream %s exhausted; restarting it", name)
                self._iterators[name] = iter(self.loaders[name])
                try:
                    batch = next(self._iterators[name])
                except StopIteration:
                    logger.warning("Stream %s is empty; skipping it", name)
                    continue
            self.yielded += 1
            yield batch

    def state_dict(self):
        return {
            "version": 1,
            "generator": self.generator.get_state(),
            "streams": {n: loader.state_dict() for n, loader in self.loaders.items()},
            "draws": self.draws,
            "yielded": self.yielded,
        }

    def load_state_dict(self, state):
        if state.get("version") != 1:
            raise ValueError(f"Unsupported data state version: {state.get('version')}")
        if set(state["streams"]) != set(self.loaders):
            raise ValueError("Checkpoint stream names do not match the current configuration")
        self._iterators.clear()
        for name, child_state in state["streams"].items():
            self.loaders[name].load_state_dict(child_state)
        self.generator.set_state(state["generator"])
        self.draws = int(state["draws"])
        self.yielded = int(state["yielded"])


class FixedTaskSchedule(StreamMixer):
    """Exact, shuffled schedule of task_counts[name] steps per stream, shared by every rank.

    The schedule is randperm(total_steps, seed) over the expanded counts. Its sha256 fingerprint and
    the cursor are checked across ranks before reading; exhaustion of a child or of the schedule
    raises, and resume requires the same schedule and world size.
    """

    def __init__(self, loaders, task_counts, total_steps, seed, world_size=1):
        if list(loaders) != list(task_counts):
            raise ValueError(
                f"Task counts must name the streams in order: {list(loaders)} vs {list(task_counts)}"
            )
        if total_steps <= 0:
            raise ValueError("total_steps must be positive")
        if any(count <= 0 for count in task_counts.values()):
            raise ValueError("Every task must have a positive step count")
        if sum(task_counts.values()) != total_steps:
            raise ValueError(
                f"Task counts sum to {sum(task_counts.values())}, expected {total_steps}"
            )
        super().__init__(loaders, dict.fromkeys(loaders, 1.0), seed)
        self.task_counts = {n: int(c) for n, c in task_counts.items()}
        self.total_steps = int(total_steps)
        self.schedule_seed = int(seed)
        self.world_size = int(world_size)
        unshuffled = torch.cat(
            [
                torch.full((count,), index, dtype=torch.int16)
                for index, count in enumerate(self.task_counts.values())
            ]
        )
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.schedule_seed)
        self.schedule = unshuffled[torch.randperm(self.total_steps, generator=generator)].tolist()
        self.position = 0
        self.fingerprint = self._fingerprint()
        self._validated = False

    def _fingerprint(self):
        hasher = hashlib.sha256()
        metadata = {
            "names": self.names,
            "task_counts": self.task_counts,
            "total_steps": self.total_steps,
            "seed": self.schedule_seed,
        }
        hasher.update(json.dumps(metadata, sort_keys=True).encode())
        hasher.update(torch.tensor(self.schedule, dtype=torch.int16).numpy().tobytes())
        return hasher.hexdigest()

    def _validate_across_ranks(self):
        if self._validated or not dist.is_initialized():
            return
        device = _collective_device()
        digest = torch.tensor(
            list(bytes.fromhex(self.fingerprint)), dtype=torch.uint8, device=device
        )
        position = torch.tensor([self.position], dtype=torch.int64, device=device)
        digest0, position0 = digest.clone(), position.clone()
        dist.broadcast(digest0, src=0)
        dist.broadcast(position0, src=0)
        agrees = torch.tensor(
            [int(torch.equal(digest, digest0) and torch.equal(position, position0))],
            dtype=torch.int32,
            device=device,
        )
        dist.all_reduce(agrees, op=dist.ReduceOp.MIN)
        if int(agrees.item()) != 1:
            raise RuntimeError("Task schedule or resume cursor differs across ranks")
        self._validated = True

    def __iter__(self):
        self._validate_across_ranks()
        while self.position < self.total_steps:
            name = self.names[self.schedule[self.position]]
            try:
                batch = next(self._iterator(name))
            except StopIteration as error:
                raise RuntimeError(
                    f"Stream {name!r} exhausted at schedule position {self.position}"
                ) from error
            self.position += 1
            self.draws = self.yielded = self.position
            yield batch

    def state_dict(self):
        state = super().state_dict()
        state.update(
            task_counts=dict(self.task_counts),
            total_steps=self.total_steps,
            schedule_seed=self.schedule_seed,
            fingerprint=self.fingerprint,
            position=self.position,
            world_size=self.world_size,
        )
        return state

    def load_state_dict(self, state):
        expected = {
            "task_counts": self.task_counts,
            "total_steps": self.total_steps,
            "schedule_seed": self.schedule_seed,
            "fingerprint": self.fingerprint,
        }
        for key, value in expected.items():
            if state.get(key) != value:
                raise ValueError(
                    f"Task schedule changed across resume ({key}): checkpoint={state.get(key)!r}, config={value!r}"
                )
        if int(state.get("world_size", -1)) != self.world_size:
            raise ValueError(
                f"Exact data resume requires the same world size: checkpoint={state.get('world_size')}, current={self.world_size}"
            )
        position = int(state["position"])
        if not 0 <= position <= self.total_steps:
            raise ValueError(f"Invalid schedule position {position}")
        super().load_state_dict(state)
        if self.draws != position or self.yielded != position:
            raise ValueError(
                f"Data counters disagree with the schedule cursor: {self.draws}/{self.yielded}/{position}"
            )
        self.position = position
        self._validated = False
