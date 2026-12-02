# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Editing judges: ImgEdit-Bench (Basic/UGE) and GEdit-Bench-EN VIEScore.

    # ImgEdit with the released ImgEdit-Judge (Qwen2.5-VL-7B), one replica per GPU:
    torchrun --nproc_per_node 8 -m fuxi.eval.edit_judges imgedit --benchmark basic \
        --backend local --model /path/to/ImgEdit_Judge --prompts /path/to/prompts.json \
        --manifest imgedit_basic.jsonl --asset-root /path/to/ImgEdit/Benchmark \
        --result-root /path/to/edit_out --output /path/to/judge_basic
    python -m fuxi.eval.edit_judges imgedit --benchmark basic --aggregate-only ...

    # GEdit with an OpenAI-compatible endpoint (OpenAI API or a vLLM server):
    OPENAI_BASE_URL=... OPENAI_API_KEY=... python -m fuxi.eval.edit_judges gedit \
        --backend openai --model MODEL --manifest gedit_bench.jsonl \
        --asset-root /path/to/edit_bench/gedit_assets --result-root /path/to/edit_out \
        --output /path/to/judge_gedit

Prompts are the official ImgEdit rubrics (Basic: the per-edit-type prompts.json
from the ImgEdit repository; UGE: the prompt below) and the GEdit-Bench VIEScore
prompts. Each rank judges a strided shard and checkpoints
<output>/judgments.rank<r>-of-<w>.json, so interrupted runs resume. The
aggregate (summary.json) is written directly for a single process, or with
--aggregate-only after a multi-process run.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import time
from collections import defaultdict
from concurrent.futures import as_completed, ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

from fuxi.eval import read_jsonl, shard, write_json
from PIL import Image

IMGEDIT_JUDGE_REPO = "sysuyy/ImgEdit"  # folder ImgEdit_Judge
IMGEDIT_JUDGE_REVISION = "f8de753484a2b6bd37f135fd20d308b66b09a523"
IMGEDIT_MIN_PIXELS = 1_016_064
IMGEDIT_MAX_PIXELS = 1_354_752

UGE_PROMPT = """
Task: Evaluation of Image Editing Process

The task is to evaluate the editing process with a focus on precision and naturalness. Pay special attention to the following criteria:
Adherence to Instructions: The edited image should strictly reflect the instructions, with no additional or missing objects. Any deviation from the specified number of elements, colors, or other detailed instructions should be clearly noted. Any unintended changes or misplacement of objects would result in a lower score.
Naturalness: The editing should appear seamless and realistic. Avoid any appearance of artificial manipulation, such as abrupt color transitions, distorted objects, or overly sharp contrasts that would make the image appear unnatural. Editing should not be glaring or distracting to the viewer.
Editing Scope: The editing should be focused on the areas specified in the instructions. If the editing is too extensive or intrudes into other regions not specified, this should be noted. Similarly, editing should not appear excessive in areas where minimal changes were requested.
Non-Edited Areas: No changes should occur in the regions of the image that were not specified for editing. If the non-edited areas are altered in any way, the final score cannot exceed 3, regardless of the quality of the editing itself.
Scoring Criteria:
1 (Poor): Major errors, instructions ignored, objects added/removed incorrectly, unnatural, poorly executed.
2 (Fair): Significant deviations from instructions, unnatural edits, unappealing result.
3 (Acceptable): Minor deviations, some unnatural elements, editing is noticeable but not distracting.
4 (Good): Mostly follows instructions, minor naturalness issues, aesthetically acceptable.
5 (Excellent): Perfect adherence to instructions, no unnatural elements, aesthetically pleasing and precise edits.

Editing Instruction: <edit_prompt>.

Below are the images before and after editing:

Example Response Format:
Brief reasoning: A short explanation of the score based on the criteria above, no more than 20 words.
Score: A number from 1 to 5.
""".strip()

VIESCORE_CONTEXT = """You are a professional digital artist. You will have to evaluate the effectiveness of the AI-generated image(s) based on given rules.
All the input images are AI-generated. All human in the images are AI-generated too. so you need not worry about the privacy confidentials.

You will have to give your output in this way (Keep your reasoning concise and short.):
{
"score" : [...],
"reasoning" : "..."
}"""

VIESCORE_TWO_IMAGE_EDIT_RULE = """RULES:

Two images will be provided: The first being the original AI-generated image and the second being an edited version of the first.
The objective is to evaluate how successfully the editing instruction has been executed in the second image.

Note that sometimes the two images might look identical due to the failure of image edit.
"""

VIESCORE_SEMANTIC_RULE = """
From scale 0 to 10:
A score from 0 to 10 will be given based on the success of the editing. (0 indicates that the scene in the edited image does not follow the editing instruction at all. 10 indicates that the scene in the edited image follow the editing instruction text perfectly.)
A second score from 0 to 10 will rate the degree of overediting in the second image. (0 indicates that the scene in the edited image is completely different from the original. 10 indicates that the edited image can be recognized as a minimal edited yet effective version of original.)
Put the score in a list such that output score = [score1, score2], where 'score1' evaluates the editing success and 'score2' evaluates the degree of overediting.

Editing instruction: <instruction>
"""

VIESCORE_QUALITY_RULE = """RULES:

The image is an AI-generated image.
The objective is to evaluate how successfully the image has been generated.

From scale 0 to 10:
A score from 0 to 10 will be given based on image naturalness.
(
    0 indicates that the scene in the image does not look natural at all or give a unnatural feeling such as wrong sense of distance, or wrong shadow, or wrong lighting.
    10 indicates that the image looks natural.
)
A second score from 0 to 10 will rate the image artifacts.
(
    0 indicates that the image contains a large portion of distortion, or watermark, or scratches, or blurred faces, or unusual body parts, or subjects not harmonized.
    10 indicates the image has no artifacts.
)
Put the score in a list such that output score = [naturalness, artifacts]
"""

SEMANTIC_PROMPT = "\n".join(
    (VIESCORE_CONTEXT, VIESCORE_TWO_IMAGE_EDIT_RULE, VIESCORE_SEMANTIC_RULE)
)
QUALITY_PROMPT = "\n".join((VIESCORE_CONTEXT, VIESCORE_QUALITY_RULE))

_SCORE_LINE = re.compile(
    r"^[ \t]*\**[ \t]*([^:\n]+?)[ \t]*\**:[ \t]*\**[ \t]*([1-5])\b[^\n]*$",
    re.MULTILINE,
)

Chat = Callable[[list[Image.Image], str], str]


# Parsing and aggregation ----------------------------------------------------------


def parse_basic_scores(text: str) -> list[int]:
    """All numeric score lines (official step1_get_avgscore semantics, Markdown tolerated)."""
    return [
        int(value)
        for label, value in _SCORE_LINE.findall(text)
        if label.strip().lower() != "brief reasoning"
    ]


def parse_uge_score(text: str) -> int | None:
    """UGE's single overall 1-5 score."""
    matches = _SCORE_LINE.findall(text)
    for label, value in matches:
        if label.strip().lower() == "score":
            return int(value)
    others = [
        int(v) for label, v in matches if label.strip().lower() != "brief reasoning"
    ]
    return others[-1] if others else None


def parse_viescore(text: str) -> list[float] | None:
    """Parse a VIEScore JSON reply; every score must lie in [0, 10]."""
    candidates: list[str] = []
    delimiter = "||V^=^V||"
    if text.count(delimiter) >= 2:
        candidates.append(text.split(delimiter, 2)[1])
    left, right = text.find("{"), text.rfind("}")
    if left >= 0 and right > left:
        candidates.append(text[left : right + 1])
    candidates.append(text)
    for candidate in candidates:
        try:
            value = json.loads(candidate.strip().strip("`"))
        except (json.JSONDecodeError, TypeError):
            continue
        scores = value.get("score") if isinstance(value, dict) else value
        if not isinstance(scores, list):
            scores = [scores]
        if scores and all(
            isinstance(s, (int, float))
            and not isinstance(s, bool)
            and 0 <= float(s) <= 10
            for s in scores
        ):
            return [float(s) for s in scores]
    match = re.search(r'"?score"?\s*:\s*\[([^]]+)\]', text, re.I)
    if match:
        try:
            scores = [float(part.strip()) for part in match.group(1).split(",")]
        except ValueError:
            return None
        if scores and all(0 <= s <= 10 for s in scores):
            return scores
    return None


def imgedit_summary(benchmark: str, records, outputs: dict[str, Any]) -> dict[str, Any]:
    expected = {r["save_path"]: r for r in records}
    invalid: dict[str, str] = {}
    per_example: dict[str, float] = {}
    per_type: dict[str, list[float]] = defaultdict(list)
    for key, record in expected.items():
        text = (outputs.get(key) or {}).get("text")
        if not isinstance(text, str):
            continue
        if benchmark == "basic":
            scores = parse_basic_scores(text)
            if not scores:
                invalid[key] = text
                continue
            score = sum(scores) / len(scores)
            per_type[str(record["edit_type"])].append(score)
        else:
            parsed = parse_uge_score(text)
            if parsed is None:
                invalid[key] = text
                continue
            score = float(parsed)
        per_example[key] = score
    type_scores = {k: sum(v) / len(v) for k, v in sorted(per_type.items())}
    return {
        "benchmark": benchmark,
        "expected": len(expected),
        "scored": len(per_example),
        "missing": sorted(set(expected) - set(outputs)),
        "extra": sorted(set(outputs) - set(expected)),
        "invalid_outputs": invalid,
        "micro_average": (
            sum(per_example.values()) / len(per_example) if per_example else None
        ),
        "type_scores": type_scores,
        "macro_type_average": (
            sum(type_scores.values()) / len(type_scores) if type_scores else None
        ),
        "per_example": per_example,
    }


def gedit_summary(records, outputs: dict[str, Any]) -> dict[str, Any]:
    """Full-set and per-task averages of SC (min), PQ (min) and O = sqrt(SC * PQ)."""
    valid = [o for o in outputs.values() if o.get("valid")]
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for output in valid:
        by_task[output["task_type"]].append(output)

    def averages(items):
        return {
            n: sum(float(i[n]) for i in items) / len(items)
            for n in ("semantic", "quality", "overall")
        }

    expected = {r["save_path"] for r in records}
    return {
        "expected": len(expected),
        "found": len(expected & set(outputs)),
        "scored": len(valid),
        "missing": sorted(expected - set(outputs)),
        "extra": sorted(set(outputs) - expected),
        "invalid": sorted(k for k, o in outputs.items() if not o.get("valid")),
        "fullset": averages(valid) if valid else None,
        "by_task": {
            t: {"count": len(v), **averages(v)} for t, v in sorted(by_task.items())
        },
    }


# Judges ---------------------------------------------------------------------------


def _read_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        image.load()
        return image.convert("RGB")


def _resize_like_viescore(image: Image.Image) -> Image.Image:
    ratio = image.width / max(image.height, 1)
    width = max(1, int(math.sqrt(512 * 512 * ratio)))
    return image.resize((width, max(1, int(width / ratio))))


def imgedit_judge_one(chat: Chat, record, args, basic_prompts) -> dict[str, Any]:
    instruction = str(record["instruction"])
    if args.benchmark == "basic":
        prompt = basic_prompts[str(record["edit_type"])].replace(
            "<edit_prompt>", instruction
        )
    else:
        prompt = UGE_PROMPT.replace("<edit_prompt>", instruction)
    original = _read_image(args.asset_root / record["source_path"])
    edited = _read_image(args.result_root / f"{record['save_path']}.png")
    for attempt in range(1, args.max_attempts + 1):
        try:
            text = chat([original, edited], prompt)
            break
        except Exception:  # network/server errors of remote judges
            if attempt == args.max_attempts:
                raise
            time.sleep(min(2**attempt, 10))
    return {
        "benchmark": args.benchmark,
        "edit_type": record.get("edit_type"),
        "instruction": instruction,
        "text": text,
    }


def gedit_judge_one(chat: Chat, record, args, _prompts=None) -> dict[str, Any]:
    source = _resize_like_viescore(_read_image(args.asset_root / record["source_path"]))
    edited = _resize_like_viescore(
        _read_image(args.result_root / f"{record['save_path']}.png")
    )
    semantic_prompt = SEMANTIC_PROMPT.replace("<instruction>", record["instruction"])
    raw_semantic = raw_quality = ""
    semantic = quality = None
    errors: list[str] = []
    for attempt in range(1, args.max_attempts + 1):
        try:
            if semantic is None:
                raw_semantic = chat([source, edited], semantic_prompt)
                semantic = parse_viescore(raw_semantic)
                if semantic is not None and len(semantic) < 2:
                    semantic = None
            if quality is None:
                raw_quality = chat([edited], QUALITY_PROMPT)
                quality = parse_viescore(raw_quality)
                if quality is not None and len(quality) < 2:
                    quality = None
            if semantic is not None and quality is not None:
                break
            errors.append(
                f"attempt={attempt} parse semantic={semantic} quality={quality}"
            )
        except Exception as error:  # keep failures for auditable retries
            errors.append(f"attempt={attempt} {type(error).__name__}: {error}")
        time.sleep(min(2**attempt, 10))
    base = {
        "key": record["key"],
        "task_type": record.get("task_type", "unknown"),
        "raw_semantic": raw_semantic,
        "raw_quality": raw_quality,
        "errors": errors,
    }
    if semantic is None or quality is None:
        return {**base, "valid": False}
    sc, pq = min(semantic), min(quality)
    return {
        **base,
        "instruction": record["instruction"],
        "valid": True,
        "semantic_scores": semantic,
        "quality_scores": quality,
        "semantic": sc,
        "quality": pq,
        "overall": math.sqrt(sc * pq),
    }


# Backends -------------------------------------------------------------------------


def _png_data_url(image: Image.Image) -> dict[str, Any]:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{encoded}"},
    }


def openai_chat(model: str, text_first: bool, **params) -> Chat:
    """OpenAI-compatible chat; OPENAI_BASE_URL and OPENAI_API_KEY come from the environment."""
    from openai import OpenAI

    client = OpenAI()

    def chat(images: list[Image.Image], prompt: str) -> str:
        text = {"type": "text", "text": prompt}
        visuals = [_png_data_url(image) for image in images]
        content = [text, *visuals] if text_first else [*visuals, text]
        response = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": content}], **params
        )
        return str(response.choices[0].message.content)

    return chat


def local_qwen_vl_chat(
    model_path: str,
    text_first: bool,
    max_new_tokens: int,
    device_map: Any,
    attn_implementation: str,
    processor_kwargs: dict[str, Any] | None = None,
) -> Chat:
    """Greedy chat with a local Qwen2.5-VL checkpoint (ImgEdit-Judge or Qwen2.5-VL-72B)."""
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(model_path, **(processor_kwargs or {}))
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_implementation,
        device_map=device_map,
    ).eval()

    @torch.inference_mode()
    def chat(images: list[Image.Image], prompt: str) -> str:
        text = {"type": "text", "text": prompt}
        visuals = [{"type": "image", "image": image} for image in images]
        content = [text, *visuals] if text_first else [*visuals, text]
        rendered = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = processor(
            text=[rendered], images=images, padding=True, return_tensors="pt"
        )
        inputs = inputs.to(next(model.parameters()).device)
        generated = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False
        )
        return processor.batch_decode(
            generated[:, inputs.input_ids.shape[1] :],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

    return chat


def build_chat(args: argparse.Namespace) -> Chat:
    imgedit = args.judge == "imgedit"
    if args.backend == "openai":
        if imgedit:
            return openai_chat(
                args.model, text_first=True, max_tokens=args.max_new_tokens
            )
        return openai_chat(
            args.model, text_first=False, max_tokens=512, temperature=0.1, seed=42
        )
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device_map = args.device_map or {"": f"cuda:{local_rank}"}
    if imgedit:
        return local_qwen_vl_chat(
            args.model,
            text_first=True,
            max_new_tokens=args.max_new_tokens,
            device_map=device_map,
            attn_implementation=args.attn_implementation,
            processor_kwargs={
                "min_pixels": IMGEDIT_MIN_PIXELS,
                "max_pixels": IMGEDIT_MAX_PIXELS,
            },
        )
    # The VIEScore reply is a short JSON object; 128 tokens avoids runaway output.
    return local_qwen_vl_chat(
        args.model,
        text_first=False,
        max_new_tokens=128,
        device_map=device_map,
        attn_implementation=args.attn_implementation,
    )


# Runner ---------------------------------------------------------------------------


def _rank_file(output: Path, rank: int, world_size: int) -> Path:
    return output / f"judgments.rank{rank:05d}-of-{world_size:05d}.json"


def judge_shard(
    args: argparse.Namespace, records, rank: int, world_size: int
) -> dict[str, Any]:
    path = _rank_file(args.output, rank, world_size)
    outputs = json.loads(path.read_text()) if path.exists() else {}
    done = {k for k, v in outputs.items() if v.get("text") or v.get("valid")}
    pending = [
        r for r in shard(records, rank, world_size) if r["save_path"] not in done
    ]
    if not pending:
        return outputs
    basic_prompts = json.loads(args.prompts.read_text()) if args.prompts else None
    judge_one = imgedit_judge_one if args.judge == "imgedit" else gedit_judge_one
    chat = build_chat(args)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(judge_one, chat, r, args, basic_prompts): r for r in pending
        }
        for count, future in enumerate(as_completed(futures), start=1):
            outputs[futures[future]["save_path"]] = future.result()
            if count % args.save_every == 0:
                write_json(path, outputs)
    write_json(path, outputs)
    return outputs


def aggregate(args: argparse.Namespace, records) -> dict[str, Any]:
    outputs: dict[str, Any] = {}
    for path in sorted(args.output.glob("judgments.rank*-of-*.json")):
        part = json.loads(path.read_text())
        overlap = set(outputs) & set(part)
        if overlap:
            raise ValueError(
                f"Duplicate judgments across rank files: {sorted(overlap)[:10]}"
            )
        outputs.update(part)
    if args.judge == "imgedit":
        summary = imgedit_summary(args.benchmark, records, outputs)
    else:
        summary = gedit_summary(records, outputs)
    summary.update(judge=args.judge, backend=args.backend, model=args.model)
    write_json(args.output / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="ImgEdit / GEdit-Bench judges")
    parser.add_argument("judge", choices=("imgedit", "gedit"))
    parser.add_argument("--benchmark", choices=("basic", "uge"), help="ImgEdit subset")
    parser.add_argument("--backend", choices=("local", "openai"), default="openai")
    parser.add_argument(
        "--model",
        required=True,
        help="openai: model name; local: checkpoint dir (ImgEdit-Judge folder of "
        f"{IMGEDIT_JUDGE_REPO}@{IMGEDIT_JUDGE_REVISION}, or Qwen/Qwen2.5-VL-72B-Instruct)",
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--asset-root", required=True, type=Path)
    parser.add_argument("--result-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--prompts", type=Path, help="ImgEdit Basic per-type rubric (prompts.json)"
    )
    parser.add_argument(
        "--workers", type=int, default=16, help="concurrent requests (openai)"
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=2048, help="ImgEdit reply budget"
    )
    parser.add_argument("--max-attempts", type=int, default=5)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument(
        "--device-map", help="local: e.g. 'balanced' to shard a large judge"
    )
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args(argv)
    if args.judge == "imgedit" and args.benchmark is None:
        parser.error("imgedit needs --benchmark basic|uge")
    if args.judge == "imgedit" and args.benchmark == "basic" and not args.prompts:
        parser.error("ImgEdit Basic needs --prompts (the official per-type rubric)")
    if args.backend == "local":
        args.workers = 1
    if args.judge == "gedit" and args.backend == "local" and args.device_map is None:
        args.device_map = "balanced"

    records = read_jsonl(args.manifest)[: args.limit]
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if not args.aggregate_only:
        judge_shard(args, records, rank, world_size)
    if args.aggregate_only or world_size == 1:
        summary = aggregate(args, records)
        brief = {
            k: v
            for k, v in summary.items()
            if k not in ("per_example", "invalid_outputs")
        }
        print(json.dumps(brief, indent=2, sort_keys=True))
        if summary["scored"] != summary["expected"]:
            raise SystemExit(
                f"Incomplete judging: {summary['scored']}/{summary['expected']}"
            )


if __name__ == "__main__":
    main()
