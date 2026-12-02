# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Explicit registry of the ten understanding benchmarks.

Each TaskSpec loads its data (a ``save_to_disk`` directory written by
scripts/prepare_understanding_benchmarks.py, or the Hugging Face hub), builds
the prompt and visuals for one example, records one prediction, and aggregates
the records. Prompts, parsers and scorers follow lmms-eval exactly.
"""

from __future__ import annotations

import ast
import json
import re
import string
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from fuxi.eval.understanding.scoring import (
    chartqa_relaxed_correct,
    filter_realworldqa_prediction,
    mme_perception_aggregate,
    mmstar_exact_match,
    normalize_exact_match,
    ocrbench_correct,
    parse_ai2d_prediction,
    parse_mme_answer,
    score_mmmu,
)
from PIL import Image

MCQ_POST_PROMPT = "Answer with the option's letter from the given choices directly."
MME_PERCEPTION_CATEGORIES = {
    "existence",
    "count",
    "position",
    "color",
    "posters",
    "celebrity",
    "scene",
    "landmark",
    "artwork",
    "OCR",
}


@dataclass(frozen=True)
class TaskSpec:
    hf_id: str
    revision: str | None  # None: not pinned yet (see README)
    split: str
    expected_count: int
    # load(data_root) -> (dataset, candidate indices, auxiliary data)
    load: Callable[[Path | None], tuple[Any, list[int], Any]]
    # build_prompt(doc, auxiliary) -> (prompt, visuals)
    build_prompt: Callable[[dict[str, Any], Any], tuple[str, list[Image.Image]]]
    # record(dataset_index, doc, prediction) -> record dict with "correct"
    record: Callable[[int, dict[str, Any], str], dict[str, Any]]
    aggregate: Callable[[list[dict[str, Any]]], dict[str, Any]]


def _load_split(
    data_root: Path | None,
    local_name: str,
    hf_id: str,
    split: str,
    revision: str | None = None,
    config: str | None = None,
):
    if data_root is not None:
        from datasets import load_from_disk

        folder = Path(data_root) / local_name
        metadata = folder / "protocol_metadata.json"
        if revision is not None and metadata.exists():
            staged = json.loads(metadata.read_text())["revision"]
            if staged != revision:
                raise ValueError(
                    f"{folder} was staged at {staged}, expected {revision}"
                )
        return load_from_disk(str(folder))
    from datasets import load_dataset

    return load_dataset(hf_id, config, split=split, revision=revision)


def _all(dataset) -> list[int]:
    return list(range(len(dataset)))


def _rgb(doc: dict[str, Any]) -> list[Image.Image]:
    return [doc["image"].convert("RGB")]


def _accuracy(metric: str):
    def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
        accuracy = sum(bool(r["correct"]) for r in records) / len(records)
        return {"metric": metric, "value": accuracy, "num_examples": len(records)}

    return aggregate


# MME (perception) ---------------------------------------------------------------


def _mme_load(root):
    dataset = _load_split(root, "mme_perception", "lmms-lab/MME", "test")
    indices = [
        index
        for index, category in enumerate(dataset["category"])
        if category in MME_PERCEPTION_CATEGORIES
    ]
    return dataset, indices, None


def _mme_prompt(doc, _aux):
    question = doc["question"].strip().replace(" Please answer yes or no.", "")
    return f"{question}\nAnswer the question with Yes or No.", _rgb(doc)


def _mme_record(index, doc, prediction):
    parsed = parse_mme_answer(prediction)
    target = doc["answer"].lower().strip().replace(".", "")
    return {
        "dataset_index": index,
        "prediction": prediction,
        "id": doc["question_id"],
        "category": doc["category"],
        "target": target,
        "parsed_prediction": parsed,
        "correct": parsed == target,
    }


# GQA (testdev balanced, exact match) ------------------------------------------


def _gqa_load(root):
    hf_id = "lmms-lab/GQA"
    dataset = _load_split(
        root,
        "gqa_instructions",
        hf_id,
        "testdev",
        config="testdev_balanced_instructions",
    )
    images = _load_split(
        root, "gqa_images", hf_id, "testdev", config="testdev_balanced_images"
    )
    image_index = {image_id: index for index, image_id in enumerate(images["id"])}
    return dataset, _all(dataset), (images, image_index)


def _gqa_prompt(doc, aux):
    images, image_index = aux
    image = images[image_index[doc["imageId"]]]["image"].convert("RGB")
    return f"{doc['question']}\nAnswer the question using a single word or phrase.", [
        image
    ]


def _gqa_record(index, doc, prediction):
    target = str(doc["answer"])
    return {
        "dataset_index": index,
        "prediction": prediction,
        "id": doc["id"],
        "target": target,
        "correct": normalize_exact_match(prediction) == normalize_exact_match(target),
    }


# SEED-Bench (image only) --------------------------------------------------------


def _seed_load(root):
    dataset = _load_split(root, "seed_image", "lmms-lab/SEED-Bench", "test")
    indices = [
        i for i, data_type in enumerate(dataset["data_type"]) if data_type == "image"
    ]
    return dataset, indices, None


def _seed_prompt(doc, _aux):
    prompt = (
        f"{doc['question']}\n"
        f"A. {doc['choice_a']}\n"
        f"B. {doc['choice_b']}\n"
        f"C. {doc['choice_c']}\n"
        f"D. {doc['choice_d']}\n"
        f"{MCQ_POST_PROMPT}"
    )
    image_value = doc["image"]
    images = image_value if isinstance(image_value, (list, tuple)) else [image_value]
    return prompt, [image.convert("RGB") for image in images]


def _seed_record(index, doc, prediction):
    parsed = prediction.strip()[:1]
    target = str(doc["answer"])
    return {
        "dataset_index": index,
        "prediction": prediction,
        "id": doc["question_id"],
        "target": target,
        "parsed_prediction": parsed,
        "correct": parsed.lower() == target.lower(),
    }


# MMMU (validation) --------------------------------------------------------------


def _mmmu_load(root):
    dataset = _load_split(root, "mmmu_val", "lmms-lab/MMMU", "validation")
    return dataset, _all(dataset), None


def _mmmu_raw_prompt(doc):
    question = doc["question"]
    if doc["question_type"] == "multiple-choice":
        options = ast.literal_eval(doc["options"])
        choices = "\n".join(
            f"{chr(ord('A') + index)}. {option}" for index, option in enumerate(options)
        )
        return f"{question}\n{choices}\n\n{MCQ_POST_PROMPT}"
    return f"{question}\n\nAnswer the question using a single word or phrase."


def _mmmu_prompt(doc, _aux):
    raw_prompt = _mmmu_raw_prompt(doc)
    # Keep occurrence order and duplicates: a question may refer to the same
    # image twice and every <image> placeholder needs its own visual.
    image_tokens = [
        token.strip("<>").replace(" ", "_")
        for token in re.findall(r"<image \d+>", raw_prompt)
    ]
    visuals = [doc[token].convert("RGB") for token in image_tokens]
    prompt = raw_prompt
    for index in range(1, 8):
        prompt = prompt.replace(f"<image {index}>", "<image>")
    return prompt, visuals


def _mmmu_record(index, doc, prediction):
    final_prediction = str(prediction).rsplit("</think>", 1)[-1].strip()
    parsed, correct = score_mmmu(doc, final_prediction)
    return {
        "dataset_index": index,
        "prediction": prediction,
        "id": doc["id"],
        "question_type": doc["question_type"],
        "target": doc["answer"],
        "parsed_prediction": parsed,
        "correct": correct,
    }


# AI2D ---------------------------------------------------------------------------

AI2D_REPO = "lmms-lab-encoder/ai2d"
AI2D_REVISION = "c83a9b9692933aff8349157c88a413df9d02c4e5"


def _ai2d_load(root):
    dataset = _load_split(root, "ai2d", AI2D_REPO, "test", revision=AI2D_REVISION)
    return dataset, _all(dataset), None


def _ai2d_text(doc):
    choices = "\n".join(
        f"{chr(ord('A') + index)}. {choice}"
        for index, choice in enumerate(doc["options"])
    )
    return f"{doc['question']}\n{choices}\n{MCQ_POST_PROMPT}"


def _ai2d_prompt(doc, _aux):
    return _ai2d_text(doc), _rgb(doc)


def _ai2d_record(index, doc, prediction):
    answer = int(doc["answer"])
    if not 0 <= answer < len(doc["options"]):
        raise ValueError(f"AI2D answer index is out of bounds: {answer}")
    target = chr(ord("A") + answer)
    parsed = parse_ai2d_prediction(prediction)
    normalized = parsed.lower().translate(str.maketrans("", "", string.punctuation))
    return {
        "dataset_index": index,
        "id": index,
        "question": doc["question"],
        "options": list(doc["options"]),
        "prompt": _ai2d_text(doc),
        "prediction": prediction,
        "parsed_prediction": parsed,
        "target": target,
        "correct": normalized == target.lower(),
    }


def _ai2d_aggregate(records):
    indices = [int(r["dataset_index"]) for r in records]
    if len(set(indices)) != len(indices):
        raise ValueError("Duplicate AI2D examples")
    correct = sum(bool(r["correct"]) for r in records)
    return {
        "metric": "ai2d_exact_match",
        "value": correct / len(records),
        "value_percent": 100 * correct / len(records),
        "num_examples": len(records),
        "dataset_repo": AI2D_REPO,
        "dataset_revision": AI2D_REVISION,
        "split": "test",
    }


# RealWorldQA --------------------------------------------------------------------


def _rwqa_load(root):
    dataset = _load_split(root, "realworldqa", "lmms-lab/RealWorldQA", "test")
    return dataset, _all(dataset), None


def _rwqa_prompt(doc, _aux):
    # The released question already holds the choices and the answer
    # instruction (lmms-eval's empty pre/post prompt).
    return str(doc["question"]).strip(), _rgb(doc)


def _rwqa_record(index, doc, prediction):
    parsed = filter_realworldqa_prediction(prediction, str(doc["question"]))
    target = str(doc["answer"]).strip()
    return {
        "dataset_index": index,
        "prediction": prediction,
        "id": str(doc.get("image_path", index)),
        "target": target,
        "parsed_prediction": parsed,
        "correct": normalize_exact_match(parsed) == normalize_exact_match(target),
    }


def _rwqa_aggregate(records):
    accuracy = sum(bool(r["correct"]) for r in records) / len(records)
    return {
        "metric": "exact_match",
        "value": accuracy,
        "value_percent": 100.0 * accuracy,
        "num_examples": len(records),
    }


# MMStar -------------------------------------------------------------------------


def _mmstar_load(root):
    dataset = _load_split(root, "mmstar", "Lin-Chen/MMStar", "val")
    return dataset, _all(dataset), None


def _mmstar_prompt(doc, _aux):
    return f"{str(doc['question']).strip()}\n{MCQ_POST_PROMPT}", _rgb(doc)


def _mmstar_record(index, doc, prediction):
    target = str(doc["answer"]).strip()
    return {
        "dataset_index": index,
        "prediction": prediction,
        "id": int(doc["index"]),
        "target": target,
        "category": str(doc["category"]),
        "l2_category": str(doc["l2_category"]),
        "correct": mmstar_exact_match(prediction, target),
    }


def _mmstar_aggregate(records):
    l2_hits: dict[str, list[bool]] = defaultdict(list)
    category_hits: dict[str, list[bool]] = defaultdict(list)
    for record in records:
        correct = bool(record["correct"])
        l2_hits[record["l2_category"]].append(correct)
        category_hits[record["category"]].append(correct)
    l2_scores = {k: sum(v) / len(v) for k, v in sorted(l2_hits.items())}
    category_scores = {k: sum(v) / len(v) for k, v in sorted(category_hits.items())}
    macro = sum(l2_scores.values()) / len(l2_scores)
    return {
        "metric": "mmstar_macro_l2_accuracy",
        "value": macro,
        "value_percent": 100.0 * macro,
        "micro_accuracy": sum(bool(r["correct"]) for r in records) / len(records),
        "category_scores": category_scores,
        "l2_category_scores": l2_scores,
        "num_examples": len(records),
    }


# ChartQA ------------------------------------------------------------------------


def _chartqa_load(root):
    dataset = _load_split(root, "chartqa", "lmms-lab/ChartQA", "test")
    return dataset, _all(dataset), None


def _chartqa_prompt(doc, _aux):
    return f"{doc['question']}\nAnswer the question with a single word.", _rgb(doc)


def _chartqa_record(index, doc, prediction):
    target = str(doc["answer"])
    return {
        "dataset_index": index,
        "prediction": prediction,
        "id": index,
        "type": str(doc["type"]),
        "target": target,
        "correct": chartqa_relaxed_correct(prediction, target),
    }


def _chartqa_aggregate(records):
    split_hits: dict[str, list[bool]] = defaultdict(list)
    for record in records:
        split_hits[record["type"]].append(bool(record["correct"]))
    correct = sum(sum(values) for values in split_hits.values())
    return {
        "metric": "relaxed_accuracy",
        "value": correct / len(records),
        "value_percent": 100.0 * correct / len(records),
        "split_scores": {k: sum(v) / len(v) for k, v in sorted(split_hits.items())},
        "num_examples": len(records),
    }


# OCRBench -----------------------------------------------------------------------


def _ocrbench_load(root):
    dataset = _load_split(root, "ocrbench", "echo840/OCRBench", "test")
    return dataset, _all(dataset), None


def _ocrbench_prompt(doc, _aux):
    return str(doc["question"]).strip(), _rgb(doc)


def _ocrbench_record(index, doc, prediction):
    dataset = str(doc["dataset"])
    return {
        "dataset_index": index,
        "prediction": prediction,
        "id": index,
        "category": str(doc["question_type"]),
        "dataset": dataset,
        "target": doc["answer"],
        "correct": ocrbench_correct(prediction, doc["answer"], dataset),
    }


def _ocrbench_aggregate(records):
    category_scores: dict[str, int] = defaultdict(int)
    for record in records:
        category_scores[record["category"]] += int(bool(record["correct"]))
    correct = sum(category_scores.values())
    return {
        "metric": "ocrbench_accuracy",
        "value": correct / len(records),
        "score": correct,  # OCRBench reports the number correct out of 1000
        "category_scores": dict(sorted(category_scores.items())),
        "num_examples": len(records),
    }


# SEED-Bench-2-Plus --------------------------------------------------------------

SEED2_PLUS_REPO = "doolayer/SEED-Bench-2-Plus"
SEED2_PLUS_REVISION = "6bb3b4aa945669d3dc69dbb87fb244835ec979ff"


def _seed2_load(root):
    dataset = _load_split(
        root, "seedbench_2_plus", SEED2_PLUS_REPO, "test", revision=SEED2_PLUS_REVISION
    )
    return dataset, _all(dataset), None


def _seed2_text(doc):
    options = [str(doc[f"choice_{letter}"]) for letter in "ABCD"]
    # The pinned mirror embeds one question image; never invent visuals for
    # image-valued choices or inline image references.
    if any("jpg" in item or "png" in item for item in options):
        raise ValueError("SEED2+ image-choice references need their real assets")
    if "<img>" in str(doc["question"]):
        raise ValueError(
            "SEED2+ embedded image references need an explicit visual mapping"
        )
    choices = "\n".join(
        f"{letter}. {option}" for letter, option in zip("ABCD", options)
    )
    return f"{doc['question']}\n{choices}\n{MCQ_POST_PROMPT}"


def _seed2_prompt(doc, _aux):
    return _seed2_text(doc), _rgb(doc)


def _seed2_record(index, doc, prediction):
    category = str(doc["question_image_type"]).capitalize()
    if category not in ("Chart", "Map", "Web"):
        raise ValueError("Unknown SEED2+ domain")
    target = str(doc["answer"]).strip().upper()
    if target not in "ABCD" or len(target) != 1:
        raise ValueError("Invalid SEED2+ target")
    parsed = str(prediction).strip()[:1]
    return {
        "dataset_index": index,
        "prediction": prediction,
        "prompt": _seed2_text(doc),
        "dataset_repo": SEED2_PLUS_REPO,
        "dataset_revision": SEED2_PLUS_REVISION,
        "id": str(doc["question_id"]),
        "question": str(doc["question"]),
        "target": target,
        "category": category,
        "subcategory": str(doc["question_image_subtype"]),
        "parsed_prediction": parsed,
        "correct": parsed.lower() == target.lower(),
    }


def _seed2_aggregate(records):
    for field in ("dataset_index", "id"):
        if len({str(r[field]) for r in records}) != len(records):
            raise ValueError(f"Duplicate evaluation record: {field}")
    grouped: dict[str, list[bool]] = defaultdict(list)
    for record in records:
        grouped[record["category"]].append(bool(record["correct"]))
    value = sum(bool(r["correct"]) for r in records) / len(records)
    return {
        "metric": "seedbench_2_plus_all",
        "value": value,
        "value_percent": 100 * value,
        "num_examples": len(records),
        "dataset_repo": SEED2_PLUS_REPO,
        "dataset_revision": SEED2_PLUS_REVISION,
        "category_scores": {k: sum(v) / len(v) for k, v in sorted(grouped.items())},
        "category_counts": {k: len(v) for k, v in sorted(grouped.items())},
    }


TASKS: dict[str, TaskSpec] = {
    "mme_perception": TaskSpec(
        "lmms-lab/MME", None, "test", 2114,
        _mme_load, _mme_prompt, _mme_record, mme_perception_aggregate,
    ),
    "gqa": TaskSpec(
        "lmms-lab/GQA", None, "testdev", 12578,
        _gqa_load, _gqa_prompt, _gqa_record, _accuracy("exact_match"),
    ),
    "seed_image": TaskSpec(
        "lmms-lab/SEED-Bench", None, "test", 14233,
        _seed_load, _seed_prompt, _seed_record, _accuracy("seed_image"),
    ),
    "mmmu_val": TaskSpec(
        "lmms-lab/MMMU", None, "validation", 900,
        _mmmu_load, _mmmu_prompt, _mmmu_record, _accuracy("mmmu_acc"),
    ),
    "ai2d": TaskSpec(
        AI2D_REPO, AI2D_REVISION, "test", 3088,
        _ai2d_load, _ai2d_prompt, _ai2d_record, _ai2d_aggregate,
    ),
    "realworldqa": TaskSpec(
        "lmms-lab/RealWorldQA", None, "test", 765,
        _rwqa_load, _rwqa_prompt, _rwqa_record, _rwqa_aggregate,
    ),
    "mmstar": TaskSpec(
        "Lin-Chen/MMStar", None, "val", 1500,
        _mmstar_load, _mmstar_prompt, _mmstar_record, _mmstar_aggregate,
    ),
    "chartqa": TaskSpec(
        "lmms-lab/ChartQA", None, "test", 2500,
        _chartqa_load, _chartqa_prompt, _chartqa_record, _chartqa_aggregate,
    ),
    "ocrbench": TaskSpec(
        "echo840/OCRBench", None, "test", 1000,
        _ocrbench_load, _ocrbench_prompt, _ocrbench_record, _ocrbench_aggregate,
    ),
    "seedbench_2_plus": TaskSpec(
        SEED2_PLUS_REPO, SEED2_PLUS_REVISION, "test", 2277,
        _seed2_load, _seed2_prompt, _seed2_record, _seed2_aggregate,
    ),
}  # fmt: skip

EXPECTED = {
    name: spec.expected_count for name, spec in TASKS.items()
}  # 40,955 in total

# Decoding budgets: "main" (long answers) and "ablation" (short answers).
PROTOCOLS: dict[str, dict[str, Any]] = {
    "main": {"max_new_tokens": 2048, "max_context_tokens": 16384, "per_task": {}},
    "ablation": {
        "max_new_tokens": 16,
        "max_context_tokens": 8192,
        "per_task": {"ocrbench": 128},
    },
}


def max_new_tokens(protocol: str, task: str) -> int:
    spec = PROTOCOLS[protocol]
    return int(spec["per_task"].get(task, spec["max_new_tokens"]))
