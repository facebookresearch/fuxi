# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Resolution buckets, image preprocessing, and per-source sample transforms.

Adapted from Show-o2 (showlab/Show-o, datasets/). Images are resized straight to the
nearest-aspect bucket (stretch, no crop) and normalized to [-1, 1].
"""

import json
import math
import random

import torch
import torchvision.transforms.functional as TF
from fuxi.data.formatting import (
    build_caption_sample,
    build_conversation_sample,
    build_edit_sample,
    build_interleaved_sample,
    build_t2i_sample,
    build_text_sample,
    normalize_conversation,
    ReplaceableSampleError,
)
from torchvision.transforms import InterpolationMode

# (H, W) resolution buckets.
RESOLUTION_BUCKETS_512 = [(512, 512), (448, 576), (576, 448), (384, 672), (672, 384)]
MAX_INTERLEAVED_IMAGES = 6
MIN_IMAGE_SIDE = 32  # smaller images are decoder placeholders, not real data
MIN_IMAGE_SIDE_INTERLEAVED = 5


def select_bucket(width, height, buckets=RESOLUTION_BUCKETS_512):
    """Bucket (H, W) whose aspect ratio W/H is closest to width/height (first one wins ties)."""
    aspect = width / max(height, 1e-6)
    return tuple(min(buckets, key=lambda hw: abs(aspect - hw[1] / hw[0])))


def num_image_tokens(height, width):
    """Latent positions for a 16x-downsampled image plus one time-embedding slot."""
    return (height // 16) * (width // 16) + 1


def _resize_center_crop(image, height, width):
    """Resize so the image covers (height, width), then center-crop (no padding)."""
    orig_w, orig_h = image.size
    if math.isclose(height / width, orig_h / orig_w, rel_tol=0.0, abs_tol=1e-12):
        return TF.resize(
            image,
            [height, width],
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        )
    scale = height / orig_h if height / width > orig_h / orig_w else width / orig_w
    new_w = max(int(math.ceil(orig_w * scale)), width)
    new_h = max(int(math.ceil(orig_h * scale)), height)
    image = TF.resize(
        image, [new_h, new_w], interpolation=InterpolationMode.BICUBIC, antialias=True
    )
    left = min(max(0, (new_w - width) // 2), new_w - width)
    top = min(max(0, (new_h - height) // 2), new_h - height)
    return TF.crop(image, top=top, left=left, height=height, width=width)


def image_to_tensor(image, size, center_crop=False):
    """PIL image -> Float[3, H, W] in [-1, 1]; BICUBIC antialiased resize straight to `size` (H, W).

    center_crop=True resizes to cover and center-crops instead.
    """
    if image.mode != "RGB":
        image = image.convert("RGB")
    height, width = size
    if center_crop:
        image = _resize_center_crop(image, height, width)
    else:
        image = TF.resize(
            image,
            [height, width],
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        )
    return TF.normalize(TF.to_tensor(image), [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])


def _check_min_side(images, min_side):
    for index, image in enumerate(images):
        width, height = image.size
        if width < min_side or height < min_side:
            raise ReplaceableSampleError(
                f"placeholder image at index {index} with size {width}x{height}"
            )


class SampleTransform:
    """Turn one manifest row and its decoded images into one sample of the batch contract.

    source_cfg keys: type (pairs | conversation | multi_image | text | edit), max_seq_len,
    p_und (pairs: probability of a captioning sample instead of T2I), caption_key (pairs; a list
    picks one key at random per sample), center_crop (default false), normalize_conversations
    (default false; strict alternation and <think> stripping, see normalize_conversation).
    """

    def __init__(
        self,
        source_cfg,
        tokenizer,
        special_ids,
        cond_dropout_prob=0.1,
        buckets=RESOLUTION_BUCKETS_512,
    ):
        self.type = source_cfg["type"]
        if self.type not in ("pairs", "conversation", "multi_image", "text", "edit"):
            raise ValueError(f"Unknown source type {self.type!r}")
        self.max_seq_len = int(source_cfg["max_seq_len"])
        self.p_und = float(source_cfg.get("p_und", 0.0))
        self.caption_key = source_cfg.get("caption_key", "caption")
        self.center_crop = bool(source_cfg.get("center_crop", False))
        self.normalize = bool(source_cfg.get("normalize_conversations", False))
        self.tokenizer = tokenizer
        self.special_ids = dict(special_ids)
        self.cond_dropout_prob = float(cond_dropout_prob)
        self.buckets = [tuple(b) for b in buckets]

    def __call__(self, row, images):
        return getattr(self, "_" + self.type)(row, images)

    def _conversations(self, row):
        value = row["conversations"]
        if self.normalize:
            return normalize_conversation(value)
        return json.loads(value) if isinstance(value, str) else value

    def _pixels(self, images, min_side):
        """Validate, pick the bucket from the first image, and resize every image to it."""
        _check_min_side(images, min_side)
        size = select_bucket(*images[0].size, self.buckets)
        pixels = [image_to_tensor(im, size, self.center_crop) for im in images]
        return pixels, num_image_tokens(*size)

    def _pairs(self, row, images):
        key = (
            random.choice(self.caption_key)
            if isinstance(self.caption_key, (list, tuple))
            else self.caption_key
        )
        caption = row[key]
        (pixels,), n = self._pixels(images[:1], MIN_IMAGE_SIDE)
        tok, ids = self.tokenizer, self.special_ids
        if random.random() < self.p_und:
            sample = build_caption_sample(tok, ids, caption, n, self.max_seq_len)
        else:
            sample = build_t2i_sample(
                tok, ids, caption, n, self.max_seq_len, self.cond_dropout_prob
            )
        sample["images"] = pixels
        return sample

    def _conversation(self, row, images):
        conversations = self._conversations(row)
        (pixels,), n = self._pixels(images[:1], MIN_IMAGE_SIDE)
        sample = build_conversation_sample(
            self.tokenizer, self.special_ids, conversations, n, self.max_seq_len
        )
        sample["images"] = pixels
        return sample

    def _text(self, row, images):
        sample = build_text_sample(
            self.tokenizer, self.special_ids, self._conversations(row), self.max_seq_len
        )
        sample["images"] = None
        return sample

    def _multi_image(self, row, images):
        conversations = self._conversations(row)
        count = len(images)
        if not 1 <= count <= MAX_INTERLEAVED_IMAGES:
            raise ValueError(
                f"multi_image rows need 1..{MAX_INTERLEAVED_IMAGES} images, got {count}"
            )
        pixels, n = self._pixels(images, MIN_IMAGE_SIDE_INTERLEAVED)
        pixels += [torch.zeros_like(pixels[0])] * (MAX_INTERLEAVED_IMAGES - count)
        sample = build_interleaved_sample(
            self.tokenizer,
            self.special_ids,
            conversations,
            count,
            MAX_INTERLEAVED_IMAGES,
            n,
            self.max_seq_len,
        )
        sample["images"] = torch.stack(pixels)
        sample["image_count"] = torch.tensor(count)
        return sample

    def _edit(self, row, images):
        instruction = row["instruction"]
        pixels, n = self._pixels(images, MIN_IMAGE_SIDE_INTERLEAVED)
        sample = build_edit_sample(
            self.tokenizer,
            self.special_ids,
            instruction,
            len(images),
            n,
            self.max_seq_len,
            self.cond_dropout_prob,
        )
        sample["images"] = torch.stack(pixels)
        return sample
