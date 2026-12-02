# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Adapted from Show-o2 (https://github.com/showlab/Show-o), models/misc.py.
"""Tokenizer construction, special-token ids, and inference-time T2I/edit sequence builders."""

import torch
from transformers import AutoTokenizer

SYSTEM_PROMPT = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

# Unconditional (CFG) text used by the original editing evaluation runs.
EDIT_NEGATIVE_PROMPT = (
    "poor edit quality, inconsistent style, wrong modification, unnatural changes, artifacts, "
    "distorted details, color mismatch, texture inconsistency, blurry edit, unrealistic "
    "transformation, failed edit, bad composition, incorrect proportions, ugly, low quality, "
    "worst quality, distorted, deformed, disfigured, blurry, noisy, pixelated"
)


def build_tokenizer(path_or_tokenizer):
    """Return ``(tokenizer, special_ids)`` for a Qwen2.5 tokenizer (path, hub id or instance).

    Adds ``[PAD]``, ``<image>``, ``<|vid_start|>`` and ``<|vid_end|>`` in that order, so
    Qwen2.5-1.5B-Instruct ends up with 151669 entries (``model.llm.vocab_size``).
    """
    if isinstance(path_or_tokenizer, str):
        tokenizer = AutoTokenizer.from_pretrained(path_or_tokenizer)
    else:
        tokenizer = path_or_tokenizer
    tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    tokenizer.add_tokens("<image>")
    tokenizer.add_tokens("<|vid_start|>")
    tokenizer.add_tokens("<|vid_end|>")
    vocab = tokenizer.get_vocab()
    if tokenizer.eos_token_id != vocab["<|im_end|>"]:
        raise ValueError(
            "The tokenizer's eos token must be <|im_end|> (use the Instruct tokenizer)"
        )
    special_ids = {
        "bos_id": vocab["<|im_start|>"],
        "eos_id": tokenizer.eos_token_id,
        "boi_id": vocab["<|vision_start|>"],
        "eoi_id": vocab["<|vision_end|>"],
        "img_pad_id": vocab["<|image_pad|>"],
        "img_id": vocab["<image>"],
        "pad_id": tokenizer.pad_token_id,
    }
    return tokenizer, special_ids


def _build(prompts, tokenizer, max_text_len, negative_prompt, sequence, device):
    def encode(text):
        if not text:
            return []
        return tokenizer(text, add_special_tokens=False)["input_ids"][:max_text_len]

    rows = [sequence(encode(prompt)) for prompt in prompts]
    null_rows = [sequence(encode(negative_prompt)) for _ in prompts]
    return tuple(
        torch.stack([row[i] for row in group], dim=0).to(device)
        for i, group in ((0, rows), (0, null_rows), (1, rows), (1, null_rows))
    )


def prepare_gen_input(
    prompts,
    tokenizer,
    num_image_tokens,
    special_ids,
    max_text_len,
    device="cpu",
    negative_prompt="",
):
    """Build T2I sequences ``[BOS] prompt [BOI] pad*N [EOI] [EOS] PAD...``.

    Returns ``(tokens, null_tokens, positions [B, 1, 2], null_positions)``; the null
    row uses ``negative_prompt`` (an empty prompt gives the unconditional sequence).
    Every row has length ``max_text_len + num_image_tokens + 4``.
    """
    ids = special_ids

    def sequence(text_ids):
        tokens = (
            [ids["bos_id"]]
            + text_ids
            + [ids["boi_id"]]
            + [ids["img_pad_id"]] * num_image_tokens
            + [ids["eoi_id"], ids["eos_id"]]
            + [ids["pad_id"]] * (max_text_len - len(text_ids))
        )
        return torch.tensor(tokens), torch.tensor([[len(text_ids) + 2, num_image_tokens]])

    return _build(prompts, tokenizer, max_text_len, negative_prompt, sequence, device)


def prepare_gen_input_edit(
    prompts,
    tokenizer,
    num_image_tokens,
    special_ids,
    max_text_len,
    device="cpu",
    negative_prompt="",
    num_source_images=1,
):
    """Build edit sequences ``[BOS] ([BOI] src [EOI])*S text [BOI] tgt [EOI] [EOS] PAD...``.

    ``S = num_source_images`` follows the training layout for any number of
    conditions (``S = 1`` is the source/target pair). Returns
    ``(tokens, null_tokens, positions [B, S+1, 2], null_positions)``.
    """
    ids = special_ids
    span = [ids["boi_id"]] + [ids["img_pad_id"]] * num_image_tokens + [ids["eoi_id"]]

    def sequence(text_ids):
        starts = [2 + k * (num_image_tokens + 2) for k in range(num_source_images)]
        starts.append(2 + num_source_images * (num_image_tokens + 2) + len(text_ids))
        tokens = (
            [ids["bos_id"]]
            + span * num_source_images
            + text_ids
            + span
            + [ids["eos_id"]]
            + [ids["pad_id"]] * (max_text_len - len(text_ids))
        )
        return torch.tensor(tokens), torch.tensor([[s, num_image_tokens] for s in starts])

    return _build(prompts, tokenizer, max_text_len, negative_prompt, sequence, device)
