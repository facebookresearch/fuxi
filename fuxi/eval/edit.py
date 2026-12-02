# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Editing benchmarks (ImgEdit Basic/UGE, GEdit-Bench-EN): manifests, generation, checks.

    python -m fuxi.eval.edit prepare-manifests --imgedit-repo /path/to/ImgEdit \
        --imgedit-benchmark-root /path/to/ImgEdit/Benchmark --gedit stepfun-ai/GEdit-Bench \
        --output-dir /path/to/edit_bench
    torchrun --nproc_per_node 8 -m fuxi.eval.edit generate \
        --manifest /path/to/edit_bench/imgedit_basic.jsonl --asset-root /path/to/ImgEdit/Benchmark \
        --config configs/model/fuxi_base.yaml --checkpoint /path/to/ema.safetensors \
        --output /path/to/edit_out
    python -m fuxi.eval.edit check --manifest /path/to/edit_bench/imgedit_basic.jsonl \
        --output /path/to/edit_out

Manifest rows: {benchmark, key, instruction, edit_type, source_path, save_path[, task_type]}.
``source_path`` is relative to the asset root; the edited image is written to
<output>/<save_path>.png. One edited image per case; sampling settings are in ``PROTOCOL``.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from fuxi.eval import (
    barrier,
    init_eval_dist,
    read_jsonl,
    shard,
    write_json,
    write_jsonl,
)
from fuxi.tokenizer import EDIT_NEGATIVE_PROMPT
from PIL import Image

logger = logging.getLogger(__name__)

EXPECTED_CASES = {"imgedit_basic": 737, "imgedit_uge": 47, "gedit_bench": 606}
GEDIT_TASKS = (
    "background_change", "color_alter", "material_alter", "motion_change", "ps_human",
    "style_change", "subject-add", "subject-remove", "subject-replace", "text_change",
    "tone_transfer",
)  # fmt: skip
PROTOCOL = {
    "seed": 42,
    "guidance_scale": 7.5,
    "num_steps": 50,
    "time_shift": 3.0,
    "negative_prompt": EDIT_NEGATIVE_PROMPT,
}


def _by_int_key(metadata: dict[str, dict[str, Any]]):
    return sorted(metadata.items(), key=lambda item: int(item[0]))


def build_imgedit_basic_records(
    metadata: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Records from ImgEdit's Benchmark/Basic/basic_edit.json."""
    return [
        {
            "benchmark": "imgedit_basic",
            "key": key,
            "instruction": value["prompt"],
            "edit_type": value["edit_type"],
            "source_path": "singleturn/" + value["id"],
            "save_path": "basic/" + key,
        }
        for key, value in _by_int_key(metadata)
    ]


def build_imgedit_uge_records(
    metadata: dict[str, dict[str, Any]], benchmark_root: Path | None = None
) -> list[dict[str, Any]]:
    """Records from ImgEdit's Benchmark/UGE/UGE_edit.json."""
    records = []
    for key, value in _by_int_key(metadata):
        source_path = "hard/" + value["id"]
        # The official Benchmark.tar omits two UGE copies, but byte-identical
        # sources ship in the multi-turn folder. Keep all 47 annotations.
        if benchmark_root is not None and not (benchmark_root / source_path).is_file():
            fallback = "multiturn/content_understand/" + value["id"]
            if not (benchmark_root / fallback).is_file():
                raise FileNotFoundError(benchmark_root / source_path)
            source_path = fallback
        records.append(
            {
                "benchmark": "imgedit_uge",
                "key": key,
                "instruction": value["prompt"],
                "edit_type": "uge",
                "source_path": source_path,
                "save_path": "uge/" + key,
            }
        )
    return records


def build_gedit_records(rows) -> list[dict[str, Any]]:
    """English GEdit-Bench rows -> records; sources live at fullset/<task>/en/<key>.png."""
    records = []
    for row in rows:
        if row["instruction_language"] != "en":
            continue
        path = f"fullset/{row['task_type']}/en/{row['key']}"
        records.append(
            {
                "benchmark": "gedit_bench",
                "key": str(row["key"]),
                "instruction": row["instruction"],
                "edit_type": row["task_type"],
                "task_type": row["task_type"],
                "language": "en",
                "source_path": path + ".png",
                # The key alone is not unique (two images appear under both
                # subject-remove and subject-replace); the task path is.
                "save_path": path,
            }
        )
    return sorted(records, key=lambda record: record["save_path"])


def _check_unique_and_count(records: list[dict[str, Any]], benchmark: str) -> None:
    if len({r["save_path"] for r in records}) != len(records):
        raise ValueError(f"{benchmark}: duplicate save_path values")
    if len(records) != EXPECTED_CASES[benchmark]:
        raise ValueError(
            f"{benchmark}: expected {EXPECTED_CASES[benchmark]} cases, got {len(records)}"
        )


def prepare_manifests(args: argparse.Namespace) -> None:
    out = args.output_dir
    summary = {}
    if args.imgedit_repo:
        root = args.imgedit_benchmark_root
        basic = build_imgedit_basic_records(
            json.loads(
                (args.imgedit_repo / "Benchmark/Basic/basic_edit.json").read_text()
            )
        )
        uge = build_imgedit_uge_records(
            json.loads((args.imgedit_repo / "Benchmark/UGE/UGE_edit.json").read_text()),
            root,
        )
        for name, records in (("imgedit_basic", basic), ("imgedit_uge", uge)):
            _check_unique_and_count(records, name)
            missing = [
                r["source_path"]
                for r in records
                if not (root / r["source_path"]).is_file()
            ]
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} {name} sources missing, e.g. {missing[:5]}"
                )
            write_jsonl(out / f"{name}.jsonl", records)
            summary[name] = len(records)
    if args.gedit:
        from datasets import load_dataset, load_from_disk

        local = Path(args.gedit)
        dataset = (
            load_from_disk(str(local))
            if local.is_dir()
            else load_dataset(args.gedit, split="train", revision=args.gedit_revision)
        )
        assets = out / "gedit_assets"
        rows = []
        for row in dataset:
            if row["instruction_language"] != "en":
                continue
            target = assets / f"fullset/{row['task_type']}/en/{row['key']}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            row["input_image"].convert("RGB").save(target)
            rows.append(
                {
                    k: row[k]
                    for k in ("key", "task_type", "instruction", "instruction_language")
                }
            )
        records = build_gedit_records(rows)
        _check_unique_and_count(records, "gedit_bench")
        if {r["task_type"] for r in records} != set(GEDIT_TASKS):
            raise ValueError(
                "GEdit-Bench-EN must cover exactly the 11 official task types"
            )
        write_jsonl(out / "gedit_bench.jsonl", records)
        summary["gedit_bench"] = len(records)
        summary["gedit_asset_root"] = str(assets)
    print(json.dumps(summary, indent=2))


def generate(
    pipe,
    records,
    asset_root: str | Path,
    output: str | Path,
    rank: int = 0,
    world_size: int = 1,
) -> int:
    """Edit this rank's share of ``records``; finished cases are skipped."""
    asset_root, output = Path(asset_root), Path(output)
    written = 0
    for record in shard(records, rank, world_size):
        target = output / f"{record['save_path']}.png"
        if target.exists():
            continue
        with Image.open(asset_root / record["source_path"]) as image:
            source = image.convert("RGB")
        edited = pipe.edit([[source]], [record["instruction"]], **PROTOCOL)[0]
        target.parent.mkdir(parents=True, exist_ok=True)
        edited.save(target)
        written += 1
    return written


def check_outputs(records, output: str | Path) -> dict[str, Any]:
    output = Path(output)
    missing = [
        r["save_path"]
        for r in records
        if not (output / f"{r['save_path']}.png").is_file()
    ]
    benchmarks = sorted({r["benchmark"] for r in records})
    expected = sum(EXPECTED_CASES.get(b, 0) for b in benchmarks)
    return {
        "benchmarks": benchmarks,
        "manifest_cases": len(records),
        "expected_cases": expected,
        "found": len(records) - len(missing),
        "missing": len(missing),
        "missing_preview": missing[:20],
        "ok": not missing and len(records) == expected,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Editing benchmark manifests, generation and checks"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare-manifests")
    prep.add_argument(
        "--imgedit-repo", type=Path, help="clone of the ImgEdit repository"
    )
    prep.add_argument(
        "--imgedit-benchmark-root", type=Path, help="extracted ImgEdit Benchmark.tar"
    )
    prep.add_argument(
        "--gedit", help="GEdit-Bench save_to_disk dir or hub id stepfun-ai/GEdit-Bench"
    )
    prep.add_argument("--gedit-revision", help="hub revision of GEdit-Bench")
    prep.add_argument("--output-dir", required=True, type=Path)
    gen = sub.add_parser("generate")
    gen.add_argument("--manifest", required=True, type=Path)
    gen.add_argument("--asset-root", required=True, type=Path)
    gen.add_argument("--config", required=True)
    gen.add_argument("--checkpoint", required=True)
    gen.add_argument("--output", required=True, type=Path)
    gen.add_argument("--limit", type=int)
    chk = sub.add_parser("check")
    chk.add_argument("--manifest", required=True, type=Path)
    chk.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    if args.command == "prepare-manifests":
        if bool(args.imgedit_repo) != bool(args.imgedit_benchmark_root):
            parser.error("--imgedit-repo and --imgedit-benchmark-root go together")
        prepare_manifests(args)
    elif args.command == "generate":
        import torch
        from fuxi.pipeline import FuxiPipeline

        records = read_jsonl(args.manifest)[: args.limit]
        rank, world_size, local_rank = init_eval_dist()
        device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
        if device != "cpu":
            torch.cuda.set_device(device)
        pipe = FuxiPipeline.from_pretrained(
            args.config, args.checkpoint, device=device, dtype=torch.bfloat16
        )
        written = generate(
            pipe, records, args.asset_root, args.output, rank, world_size
        )
        logger.info("rank %d wrote %d edits", rank, written)
        barrier()
    else:
        summary = check_outputs(read_jsonl(args.manifest), args.output)
        write_json(args.output / f"check_{args.manifest.stem}.json", summary)
        print(json.dumps(summary, indent=2, sort_keys=True))
        if not summary["ok"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
