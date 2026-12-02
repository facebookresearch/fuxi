# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Materialize the exact understanding-benchmark subsets for offline evaluation.

    python scripts/prepare_understanding_benchmarks.py --output-root /path/to/understanding_benchmarks

Writes one ``save_to_disk`` directory per task (the layout read by
``python -m fuxi.eval.understanding --data-root``), a protocol_metadata.json in
each, and manifest.json with example counts and a sha256 per directory.
Requires the ``eval`` extra (datasets) and network access to the Hugging Face hub.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, DatasetInfo, Features, Image, load_dataset, Value
from fuxi.eval.understanding.tasks import EXPECTED, MME_PERCEPTION_CATEGORIES, TASKS


def _tree_sha256(folder: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        if path.name == "protocol_metadata.json":
            continue
        digest.update(str(path.relative_to(folder)).encode())
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(4 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def _seed_image_only(seed: Dataset) -> Dataset:
    seed = seed.select([i for i, t in enumerate(seed["data_type"]) if t == "image"])
    names = ["answer", "choice_a", "choice_b", "choice_c", "choice_d", "data_id",
             "data_type", "question", "question_id", "question_type_id"]  # fmt: skip
    columns = {name: seed.data.table[name] for name in names}
    # One image per row: store a scalar Image instead of a one-element list.
    columns["image"] = pc.list_element(seed.data.table["image"], 0)
    features = Features(
        {
            **{name: Value("string") for name in names},
            "question_type_id": Value("int16"),
            "image": Image(),
        }
    )
    table = pa.table(columns).replace_schema_metadata(None)
    return Dataset(table, info=DatasetInfo(features=features))


def build(task: str) -> list[tuple[str, Dataset, str, str | None, str]]:
    """Return (directory name, dataset, hub id, revision, split) entries for one task."""
    spec = TASKS[task]
    if task == "mme_perception":
        mme = load_dataset(spec.hf_id, split=spec.split)
        keep = [
            i for i, c in enumerate(mme["category"]) if c in MME_PERCEPTION_CATEGORIES
        ]
        return [(task, mme.select(keep), spec.hf_id, None, spec.split)]
    if task == "gqa":
        instructions = load_dataset(
            spec.hf_id, "testdev_balanced_instructions", split="testdev"
        )
        images = load_dataset(spec.hf_id, "testdev_balanced_images", split="testdev")
        return [
            ("gqa_instructions", instructions.select_columns(["id", "imageId", "question", "answer"]),
             spec.hf_id, None, "testdev"),
            ("gqa_images", images, spec.hf_id, None, "testdev"),
        ]  # fmt: skip
    if task == "seed_image":
        seed = load_dataset(spec.hf_id, split=spec.split)
        return [(task, _seed_image_only(seed), spec.hf_id, None, spec.split)]
    dataset = load_dataset(spec.hf_id, split=spec.split, revision=spec.revision)
    return [(task, dataset, spec.hf_id, spec.revision, spec.split)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--tasks", default=",".join(TASKS))
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for task in args.tasks.split(","):
        for name, dataset, hf_id, revision, split in build(task):
            folder = args.output_root / name
            if folder.exists():
                raise FileExistsError(f"Refusing to overwrite {folder}")
            if name != "gqa_images" and len(dataset) != EXPECTED[task]:
                raise ValueError(
                    f"{name}: expected {EXPECTED[task]} examples, got {len(dataset)}"
                )
            dataset.save_to_disk(str(folder), num_proc=8)
            metadata = {
                "hf_id": hf_id,
                "revision": revision,
                "split": split,
                "num_examples": len(dataset),
            }
            (folder / "protocol_metadata.json").write_text(
                json.dumps(metadata, indent=2) + "\n"
            )
            manifest[name] = {**metadata, "sha256": _tree_sha256(folder)}
            manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n"
            )
            print(json.dumps({name: manifest[name]}), flush=True)


if __name__ == "__main__":
    main()
