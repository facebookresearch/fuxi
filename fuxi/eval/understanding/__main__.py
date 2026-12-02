# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Ten-benchmark understanding evaluation.

    torchrun --nproc_per_node 8 -m fuxi.eval.understanding \
        --config configs/model/fuxi_base.yaml --checkpoint /path/to/ema.safetensors \
        --data-root /path/to/understanding_benchmarks --tasks all --output /path/to/out

Examples are sharded across ranks; rank 0 writes <task>_predictions.jsonl,
<task>_metrics.json and summary.json.
"""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path

import torch
from fuxi.eval import (
    barrier,
    gather_to_rank0,
    init_eval_dist,
    shard,
    write_json,
    write_jsonl,
)
from fuxi.eval.understanding.tasks import EXPECTED, max_new_tokens, PROTOCOLS, TASKS

logger = logging.getLogger(__name__)


def parse_tasks(value: str) -> list[str]:
    if value == "all":
        return list(TASKS)
    tasks = [item.strip() for item in value.split(",") if item.strip()]
    unknown = sorted(set(tasks) - set(TASKS))
    if unknown:
        raise ValueError(f"Unsupported understanding tasks: {unknown}")
    return tasks


def evaluate_task(
    pipe, task, *, data_root, protocol, rank, world_size, local_rank, limit=None
):
    spec = TASKS[task]
    # Local rank 0 populates the dataset cache before the other ranks read it.
    if local_rank == 0:
        dataset, indices, aux = spec.load(data_root)
    barrier()
    if local_rank != 0:
        dataset, indices, aux = spec.load(data_root)
    barrier()
    if limit is not None:
        indices = indices[:limit]
    budget = max_new_tokens(protocol, task)
    context = PROTOCOLS[protocol]["max_context_tokens"]
    local_indices = shard(indices, rank, world_size)
    logger.info(
        "task=%s rank=%d local=%d global=%d",
        task,
        rank,
        len(local_indices),
        len(indices),
    )
    records = []
    for done, index in enumerate(local_indices, start=1):
        doc = dataset[index]
        prompt, visuals = spec.build_prompt(doc, aux)
        seed = 42 + index
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        prediction, trace = pipe.mmu(
            visuals,
            prompt,
            max_new_tokens=budget,
            max_context_tokens=context,
            return_trace=True,
        )
        record = spec.record(index, doc, prediction)
        record["generation_trace"] = trace
        records.append(record)
        if done % 100 == 0:
            logger.info(
                "task=%s rank=%d completed=%d/%d", task, rank, done, len(local_indices)
            )
    records = gather_to_rank0(records, key="dataset_index")
    if records is None:
        return None
    if limit is None and len(records) != EXPECTED[task]:
        raise ValueError(
            f"{task}: expected {EXPECTED[task]} examples, got {len(records)}"
        )
    return records, spec.aggregate(records)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", required=True, help="model config YAML")
    parser.add_argument(
        "--checkpoint", required=True, help="safetensors (EMA) checkpoint"
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        help="save_to_disk root from scripts/prepare_understanding_benchmarks.py "
        "(default: load from the Hugging Face hub)",
    )
    parser.add_argument(
        "--tasks", default="all", help=f"'all' or a comma list of {list(TASKS)}"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--protocol", choices=sorted(PROTOCOLS), default="main")
    parser.add_argument(
        "--limit", type=int, help="smoke test: first N examples per task"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    from fuxi.pipeline import FuxiPipeline

    rank, world_size, local_rank = init_eval_dist()
    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    if device != "cpu":
        torch.cuda.set_device(device)
    pipe = FuxiPipeline.from_pretrained(
        args.config, args.checkpoint, device=device, dtype=torch.bfloat16
    )
    summary = {}
    for task in parse_tasks(args.tasks):
        result = evaluate_task(
            pipe,
            task,
            data_root=args.data_root,
            protocol=args.protocol,
            rank=rank,
            world_size=world_size,
            local_rank=local_rank,
            limit=args.limit,
        )
        if result is not None:
            records, metrics = result
            write_jsonl(args.output / f"{task}_predictions.jsonl", records)
            write_json(args.output / f"{task}_metrics.json", metrics)
            summary[task] = metrics
            logger.info("task=%s metrics=%s", task, metrics)
        barrier()
    if rank == 0:
        write_json(
            args.output / "summary.json",
            {
                "checkpoint": str(args.checkpoint),
                "protocol": args.protocol,
                "decoding": {
                    "greedy": True,
                    "dtype": "bfloat16",
                    "batch_size": 1,
                    **PROTOCOLS[args.protocol],
                },
                "world_size": world_size,
                "limit": args.limit,
                "tasks": summary,
            },
        )
    barrier()


if __name__ == "__main__":
    main()
