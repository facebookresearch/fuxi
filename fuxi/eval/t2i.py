# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""GenEval and DPG-Bench: image generation plus hooks to the upstream scorers.

Generate (torchrun, rank-sharded, resumable):

    torchrun --nproc_per_node 8 -m fuxi.eval.t2i generate --benchmark geneval \
        --prompts /path/to/geneval/prompts/evaluation_metadata.jsonl \
        --config configs/model/fuxi_base.yaml --checkpoint /path/to/ema.safetensors \
        --output /path/to/geneval_images
    torchrun --nproc_per_node 8 -m fuxi.eval.t2i generate --benchmark dpg \
        --prompts /path/to/ELLA/dpg_bench/prompts ... --output /path/to/dpg_images

Score (in the scorer's own environment, see README):

    python -m fuxi.eval.t2i score --benchmark geneval --images /path/to/geneval_images \
        --geneval-repo /path/to/geneval --geneval-model-path /path/to/mask2former
    python -m fuxi.eval.t2i score --benchmark dpg --images /path/to/dpg_images \
        --ella-repo /path/to/ELLA

Sampling settings are in ``PROTOCOL``. GenEval output uses the official layout
<out>/<index:05d>/{metadata.jsonl, samples/0000-0003.png} (index = line of
evaluation_metadata.jsonl). DPG output is one 2x2 grid of the images per prompt,
<out>/<item_id>.png, the layout the ELLA scorer crops.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from fuxi.eval import barrier, init_eval_dist, read_jsonl, shard, write_json
from PIL import Image

logger = logging.getLogger(__name__)

PROTOCOL = {
    "height": 512,
    "width": 512,
    "num_images_per_prompt": 4,
    "seed": 42,
    "guidance_scale": 7.5,
    "num_steps": 50,
    "time_shift": 3.0,
    "negative_prompt": "",
}
EXPECTED_PROMPTS = {"geneval": 553, "dpg": 1065}


def load_prompts(
    benchmark: str, path: str | Path
) -> list[tuple[str, str, dict[str, Any] | None]]:
    """Return (output name, prompt, GenEval metadata or None) per prompt, in order."""
    path = Path(path)
    if benchmark == "geneval":
        rows = read_jsonl(path)
        return [(f"{index:05d}", row["prompt"], row) for index, row in enumerate(rows)]
    if benchmark == "dpg":
        return [
            (p.stem, p.read_text().strip(), None) for p in sorted(path.glob("*.txt"))
        ]
    raise ValueError(f"Unknown benchmark: {benchmark}")


def stitch_grid(images: list[Image.Image], cols: int = 2) -> Image.Image:
    width, height = images[0].size
    rows = (len(images) + cols - 1) // cols
    grid = Image.new("RGB", (width * cols, height * rows), color="white")
    for i, image in enumerate(images):
        grid.paste(image, ((i % cols) * width, (i // cols) * height))
    return grid


def _outputs_exist(benchmark: str, output: Path, name: str) -> bool:
    if benchmark == "dpg":
        return (output / f"{name}.png").exists()
    samples = output / name / "samples"
    return all(
        (samples / f"{j:04d}.png").exists()
        for j in range(PROTOCOL["num_images_per_prompt"])
    )


def generate(
    pipe, benchmark: str, items, output: str | Path, rank: int = 0, world_size: int = 1
) -> int:
    """Generate this rank's share of ``items``; already written prompts are skipped."""
    output = Path(output)
    written = 0
    for name, prompt, metadata in shard(items, rank, world_size):
        if _outputs_exist(benchmark, output, name):
            continue
        images = pipe.t2i([prompt], **PROTOCOL)[0]
        if benchmark == "dpg":
            output.mkdir(parents=True, exist_ok=True)
            stitch_grid(images).save(output / f"{name}.png")
        else:
            samples = output / name / "samples"
            samples.mkdir(parents=True, exist_ok=True)
            for j, image in enumerate(images):
                image.save(samples / f"{j:04d}.png")
            (output / name / "metadata.jsonl").write_text(json.dumps(metadata) + "\n")
        written += 1
    return written


def count_outputs(benchmark: str, images: str | Path) -> int:
    """GenEval: number of sample images; DPG: number of grids."""
    images = Path(images)
    if benchmark == "dpg":
        return len(list(images.glob("*.png")))
    return len(list(images.glob("*/samples/*.png")))


def check_outputs(benchmark: str, images: str | Path) -> int:
    expected = EXPECTED_PROMPTS[benchmark] * (
        1 if benchmark == "dpg" else PROTOCOL["num_images_per_prompt"]
    )
    found = count_outputs(benchmark, images)
    if found != expected:
        raise RuntimeError(
            f"{benchmark}: expected {expected} images in {images}, found {found}"
        )
    return found


def summarize_geneval(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Same statistics as GenEval's summary_scores.py (overall = mean over tags)."""
    tag_values: dict[str, list[bool]] = defaultdict(list)
    prompt_values: dict[str, list[bool]] = defaultdict(list)
    for record in records:
        tag_values[record["tag"]].append(bool(record["correct"]))
        prompt_values[record["metadata"]].append(bool(record["correct"]))
    task_scores = {tag: sum(v) / len(v) for tag, v in tag_values.items()}
    return {
        "overall": sum(task_scores.values()) / len(task_scores),
        "correct_images": sum(bool(r["correct"]) for r in records) / len(records),
        "correct_prompts": sum(any(v) for v in prompt_values.values())
        / len(prompt_values),
        "task_scores": task_scores,
        "num_images": len(records),
        "num_prompts": len(prompt_values),
    }


def _run(
    command: list[str], log_path: Path, cwd: Path | None = None, env: dict | None = None
) -> str:
    logger.info("running %s", " ".join(command))
    result = subprocess.run(
        command, cwd=cwd, env=env, check=False, capture_output=True, text=True
    )
    log_path.write_text(result.stdout + result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"scorer failed ({result.returncode}); see {log_path}")
    return result.stdout + result.stderr


def score_geneval(
    images: Path, out: Path, repo: Path, model_path: Path, python: str
) -> dict[str, Any]:
    check_outputs("geneval", images)
    results = out / "results.jsonl"
    _run(
        [python, str(repo / "evaluation/evaluate_images.py"), str(images),
         "--outfile", str(results), "--model-path", str(model_path)],
        out / "evaluate_images.log",
    )  # fmt: skip
    _run(
        [python, str(repo / "evaluation/summary_scores.py"), str(results)],
        out / "summary_scores.txt",
    )
    summary = summarize_geneval(read_jsonl(results))
    expected = EXPECTED_PROMPTS["geneval"] * PROTOCOL["num_images_per_prompt"]
    if summary["num_images"] != expected:
        raise RuntimeError(
            f"GenEval scored {summary['num_images']} images, expected {expected}"
        )
    return summary


_DPG_SCORE = re.compile(r"(?i)dpg[-_ ]?bench score[^0-9]*([0-9]+(?:\.[0-9]+)?)")


def score_dpg(
    images: Path, out: Path, repo: Path, num_processes: int
) -> dict[str, Any]:
    check_outputs("dpg", images)
    # The official entry point: dpg_bench/dist_eval.sh IMAGE_ROOT RESOLUTION
    # (accelerate launch compute_dpg_bench.py --pic-num 4 --vqa-model mplug).
    env = dict(os.environ, PIC_NUM="4", PROCESSES=str(num_processes))
    log = _run(
        ["bash", "dist_eval.sh", str(images.resolve()), "512"],
        out / "dpg_bench.log",
        cwd=repo / "dpg_bench",
        env=env,
    )
    matches = _DPG_SCORE.findall(log)
    if not matches:
        logger.warning(
            "No 'DPG-Bench score' line found; read %s", out / "dpg_bench.log"
        )
    return {
        "dpg_bench": float(matches[-1]) if matches else None,
        "generated_prompts": count_outputs("dpg", images),
        "log": str(out / "dpg_bench.log"),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="GenEval / DPG-Bench generation and scoring"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--benchmark", choices=sorted(EXPECTED_PROMPTS), required=True)
    gen.add_argument(
        "--prompts",
        required=True,
        help="evaluation_metadata.jsonl or dpg_bench/prompts",
    )
    gen.add_argument("--config", required=True)
    gen.add_argument("--checkpoint", required=True)
    gen.add_argument("--output", required=True, type=Path)
    gen.add_argument("--limit", type=int, help="smoke test: first N prompts")
    score = sub.add_parser("score")
    score.add_argument("--benchmark", choices=sorted(EXPECTED_PROMPTS), required=True)
    score.add_argument("--images", required=True, type=Path)
    score.add_argument("--output", type=Path, help="default: <images>_scores")
    score.add_argument("--geneval-repo", type=Path, help="clone of djghosh13/geneval")
    score.add_argument(
        "--geneval-model-path", type=Path, help="evaluation/download_models.sh output"
    )
    score.add_argument("--ella-repo", type=Path, help="clone of TencentQQGYLab/ELLA")
    score.add_argument(
        "--python", default=sys.executable, help="interpreter of the scorer environment"
    )
    score.add_argument("--num-processes", type=int, default=8, help="DPG scorer GPUs")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    if args.command == "generate":
        import torch
        from fuxi.pipeline import FuxiPipeline

        items = load_prompts(args.benchmark, args.prompts)
        if args.limit is None and len(items) != EXPECTED_PROMPTS[args.benchmark]:
            raise ValueError(
                f"expected {EXPECTED_PROMPTS[args.benchmark]} prompts, got {len(items)}"
            )
        items = items[: args.limit]
        rank, world_size, local_rank = init_eval_dist()
        device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
        if device != "cpu":
            torch.cuda.set_device(device)
        pipe = FuxiPipeline.from_pretrained(
            args.config, args.checkpoint, device=device, dtype=torch.bfloat16
        )
        written = generate(pipe, args.benchmark, items, args.output, rank, world_size)
        logger.info("rank %d wrote %d prompts", rank, written)
        barrier()
        if rank == 0 and args.limit is None:
            logger.info(
                "%s: %d images",
                args.benchmark,
                check_outputs(args.benchmark, args.output),
            )
        return

    out = args.output or args.images.with_name(args.images.name + "_scores")
    out.mkdir(parents=True, exist_ok=True)
    if args.benchmark == "geneval":
        if not (args.geneval_repo and args.geneval_model_path):
            parser.error("geneval needs --geneval-repo and --geneval-model-path")
        summary = score_geneval(
            args.images, out, args.geneval_repo, args.geneval_model_path, args.python
        )
    else:
        if not args.ella_repo:
            parser.error("dpg needs --ella-repo")
        summary = score_dpg(args.images, out, args.ella_repo, args.num_processes)
    summary.update(protocol=PROTOCOL, images=str(args.images))
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
