# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Quick sampling CLI.

python -m fuxi.sample t2i  --config configs/model/fuxi_base.yaml --checkpoint ema.safetensors --prompt "a red fox"
python -m fuxi.sample edit --config ... --checkpoint ... --image src.png --instruction "make it snowy"
python -m fuxi.sample mmu  --config ... --checkpoint ... --image photo.jpg --question "What is shown?"
"""

import argparse
import os

import torch
from PIL import Image

DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}


def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config", required=True, help="model (or full train) config YAML"
    )
    common.add_argument("--checkpoint", help="full-wrapper .safetensors state dict")
    common.add_argument(
        "--tokenizer", help="tokenizer path or hub id (default: model.llm.path)"
    )
    common.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    common.add_argument("--dtype", choices=sorted(DTYPES), default="bf16")

    gen = argparse.ArgumentParser(add_help=False)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--guidance-scale", type=float, default=7.5)
    gen.add_argument("--num-steps", type=int, default=50)
    gen.add_argument("--time-shift", type=float, default=3.0)
    gen.add_argument(
        "--negative-prompt",
        help="CFG null text (default: empty for t2i, the fixed edit prompt for edit)",
    )

    parser = argparse.ArgumentParser(
        prog="python -m fuxi.sample", description=__doc__.split("\n")[0]
    )
    sub = parser.add_subparsers(dest="task", required=True)
    t2i = sub.add_parser("t2i", parents=[common, gen])
    t2i.add_argument("--prompt", action="append", required=True)
    t2i.add_argument("--height", type=int, default=512)
    t2i.add_argument("--width", type=int, default=512)
    t2i.add_argument("--num-images", type=int, default=1)
    t2i.add_argument("--noise-scale", type=float, default=1.0)
    t2i.add_argument("--output-dir", default="samples")
    edit = sub.add_parser("edit", parents=[common, gen])
    edit.add_argument(
        "--image", action="append", required=True, help="source image(s), in order"
    )
    edit.add_argument("--instruction", required=True)
    edit.add_argument("--output", default="edit.png")
    mmu = sub.add_parser("mmu", parents=[common])
    mmu.add_argument("--image", action="append", required=True)
    mmu.add_argument("--question", required=True)
    mmu.add_argument("--max-new-tokens", type=int, default=2048)
    mmu.add_argument("--max-context-tokens", type=int, default=16384)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    from fuxi.pipeline import FuxiPipeline

    pipe = FuxiPipeline.from_pretrained(
        args.config, args.checkpoint, args.device, DTYPES[args.dtype], args.tokenizer
    )
    if args.task == "mmu":
        images = [Image.open(path).convert("RGB") for path in args.image]
        print(pipe.mmu(images, args.question, max_new_tokens=args.max_new_tokens,
                       max_context_tokens=args.max_context_tokens))  # fmt: skip
        return
    sampling = dict(
        seed=args.seed,
        guidance_scale=args.guidance_scale,
        num_steps=args.num_steps,
        time_shift=args.time_shift,
    )
    if args.negative_prompt is not None:
        sampling["negative_prompt"] = args.negative_prompt
    if args.task == "edit":
        sources = [Image.open(path).convert("RGB") for path in args.image]
        pipe.edit([sources], [args.instruction], **sampling)[0].save(args.output)
        print(args.output)
        return
    images = pipe.t2i(
        args.prompt,
        height=args.height,
        width=args.width,
        num_images_per_prompt=args.num_images,
        noise_scale=args.noise_scale,
        **sampling,
    )
    os.makedirs(args.output_dir, exist_ok=True)
    for i, row in enumerate(images):
        for j, image in enumerate(row):
            path = os.path.join(args.output_dir, f"{i:04d}_{j}.png")
            image.save(path)
            print(path)


if __name__ == "__main__":
    main()
