# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared helpers for the evaluation entry points (torchrun or a single process)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence


def init_eval_dist() -> tuple[int, int, int]:
    """Return (rank, world_size, local_rank); join the torchrun process group if any.

    Evaluation only exchanges Python records and metrics, so the control plane
    uses Gloo while the model itself runs on the local device.
    """
    import torch.distributed as dist

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="gloo")
    rank = dist.get_rank() if dist.is_initialized() else 0
    return rank, world_size, int(os.environ.get("LOCAL_RANK", "0"))


def barrier() -> None:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def shard(items: Sequence[Any], rank: int, world_size: int) -> list[Any]:
    """Deterministic rank-strided slice: items[rank::world_size]."""
    if not 0 <= rank < world_size:
        raise ValueError(f"rank={rank} is invalid for world_size={world_size}")
    return list(items[rank::world_size])


def gather_to_rank0(
    records: list[dict[str, Any]], key: str
) -> list[dict[str, Any]] | None:
    """Gather per-rank records on rank 0, sorted by ``record[key]``; None elsewhere."""
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        rank = dist.get_rank()
        gathered = [None] * dist.get_world_size() if rank == 0 else None
        dist.gather_object(records, gathered, dst=0)
        dist.barrier()
        if rank != 0:
            return None
        records = [record for part in gathered if part for record in part]
    return sorted(records, key=lambda record: int(record[key]))


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, ensure_ascii=True, indent=2, sort_keys=True)
        handle.write("\n")


def write_jsonl(path: str | Path, records: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]
