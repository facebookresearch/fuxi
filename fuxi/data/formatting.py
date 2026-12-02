# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Token-sequence formatters for training samples.

Adapted from Show-o2 (showlab/Show-o, datasets/utils.py), Qwen2.5 layouts. Every
``format_*``/``build_*`` function returns one sample in the batch contract: text_tokens,
text_labels, modality_positions, text_masks, image_masks, data_type.

The assistant header and trailing newline are supervised; long prompts are right-truncated.
"""

import json
import random
import re

import torch
from fuxi.tokenizer import SYSTEM_PROMPT

IGNORE_INDEX = -100
SHORT_CAPTION_CHARS = 500


class ReplaceableSampleError(Exception):
    """A row with unusable media or malformed text; the loader swaps in a deterministic replacement."""


def remove_prefix(caption):
    return (
        caption.replace("The image features ", "")
        .replace("The image presents ", "")
        .replace("The image you've sent is, ", "")
        .replace("In the center of the image, ", "")
        .replace("The image showcases ", "")
        .replace("The image is ", "")
        .replace("The image captures ", "")
        .replace("In the given image ", "")
        .replace("The image portrays ", "")
        .replace("In the image, ", "")
        .replace("In this image, we see ", "")
        .replace("The image depicts ", "")
        .replace("This is ", "")
        .replace("In this image, ", "")
        .replace("This image captures ", "")
        .replace("This image showcases ", "")
        .replace("This suggests ", "")
        .replace("In the photo, we see ", "")
        .replace("This is ", "")
        .replace("This image is ", "")
        .replace("In the photo, we have ", "")
        .replace("The photo features ", "")
        .replace("The photo depicts ", "")
        .replace("The photo appears to be ", "")
    )


# List order matters: random.choice indexes into it.
captioning_templates = {
    "user_short": [
        "Describe what is happening in this {}.",
        "What is shown in the {}?",
        "Explain the content of this {}.",
        "What can be seen in the {}?",
        "Give a brief description of the {}.",
        "Briefly describe the {}.",
        "Provide a short description of the {}.",
        "Describe the contents in the {}.",
        "What can you observe in the {}?",
        "Explain the scenario in the {}.",
        "What is the main focus of the {}?",
        "Outline what happens in the {}.",
        "What is the highlight of the {}?",
        "Describe the activity in the {}.",
        "What is the {} showing?",
        "Give an overview of the {} content.",
        "What is captured in the {}?",
    ],
    "user_long": [
        "Describe the {} in detail.",
        "Give a detailed description of the {}.",
        "Describe the {} thoroughly.",
        "Tell me in detail what is shown in the {}.",
        "Provide a full account of the {}.",
        "Provide a detailed description of the {}.",
        "Give a comprehensive description of the {}.",
        "What does the {} show? Describe it in detail.",
        "Explain the scene in the {} with as much detail as possible.",
    ],
}


# ---------------------------------------------------------------------------
# Conversation normalization (opt-in per source: normalize_conversations: true)
# ---------------------------------------------------------------------------

_OPEN_THINK = re.compile(r"\A\s*<think>", re.IGNORECASE)
_CLOSE_THINK = re.compile(r"</think>", re.IGNORECASE)
_ANY_OPEN_THINK = re.compile(r"<think>", re.IGNORECASE)
_ROLE = {"human": "human", "user": "human", "gpt": "gpt", "assistant": "gpt"}


def strip_think_prefix(answer):
    """Remove complete leading <think>...</think> blocks; returns (answer, n_removed)."""
    remaining, count = answer, 0
    while match := _OPEN_THINK.match(remaining):
        close = _CLOSE_THINK.search(remaining, match.end())
        if close is None:
            raise ReplaceableSampleError("conversation: unclosed <think> prefix")
        if _ANY_OPEN_THINK.search(remaining, match.end(), close.start()):
            raise ReplaceableSampleError("conversation: nested <think> prefix")
        remaining = remaining[close.end() :].lstrip()
        count += 1
    if re.match(r"\A\s*</think>", remaining, re.IGNORECASE):
        raise ReplaceableSampleError("conversation: orphan </think>")
    if not remaining.strip():
        raise ReplaceableSampleError(
            "conversation: empty assistant turn after cleaning"
        )
    return remaining, count


def normalize_conversation(value):
    """Return a strictly alternating human/gpt list of {'from', 'value'} turns.

    Accepts a JSON string or a list, 'role'/'content' aliases, and strips leading <think>
    blocks from assistant turns. Malformed rows raise ReplaceableSampleError.
    """
    try:
        turns = json.loads(value) if isinstance(value, str) else value
    except json.JSONDecodeError as exc:
        raise ReplaceableSampleError("conversation: invalid JSON") from exc
    if not isinstance(turns, list) or not turns:
        raise ReplaceableSampleError("conversation: not a non-empty list")
    cleaned = []
    for index, turn in enumerate(turns):
        if not isinstance(turn, dict):
            raise ReplaceableSampleError("conversation: turn is not an object")
        turn = {
            k: v for k, v in turn.items() if v is not None
        }  # Arrow fills absent struct fields with None
        raw_role = turn.get("from", turn.get("role"))
        role = _ROLE.get(raw_role) if isinstance(raw_role, str) else None
        content = turn.get("value", turn.get("content"))
        if role is None or not isinstance(content, str):
            raise ReplaceableSampleError("conversation: invalid role or content")
        if role != ("human" if index % 2 == 0 else "gpt"):
            raise ReplaceableSampleError(
                "conversation: turns do not alternate human/assistant"
            )
        if (
            "from" in turn
            and "role" in turn
            and (not isinstance(turn["role"], str) or _ROLE.get(turn["role"]) != role)
        ):
            raise ReplaceableSampleError("conversation: conflicting role fields")
        if "value" in turn and "content" in turn and turn["content"] != content:
            raise ReplaceableSampleError("conversation: conflicting content fields")
        if role == "gpt":
            content, _ = strip_think_prefix(content)
        result = dict(turn)
        result.pop("role", None)
        result.pop("content", None)
        result.update({"from": role, "value": content})
        cleaned.append(result)
    if len(cleaned) % 2:
        raise ReplaceableSampleError("conversation: missing final assistant turn")
    return cleaned


# ---------------------------------------------------------------------------
# Sequence formatters
# ---------------------------------------------------------------------------


def _mask_turns(tokens, eos_id):
    """Labels for a rendered chat: the system turn and every user turn are ignored."""
    labels = list(tokens)
    seps = [i for i, t in enumerate(tokens) if t == eos_id]
    labels[: seps[0] + 1] = [IGNORE_INDEX] * (seps[0] + 1)
    curr, i = seps[0], 1
    for i in range(1, len(seps)):
        prev, curr = seps[i - 1], seps[i]
        if i % 2 == 1:
            labels[prev + 1 : curr + 1] = [IGNORE_INDEX] * (curr - prev)
    if curr != len(tokens) - 2 and i % 2 == 1:  # -2: the chat template ends with "\n"
        labels[curr + 1 :] = [IGNORE_INDEX] * (len(labels) - curr - 1)
    return labels


def _expand_images(tokens, special_ids, num_image_tokens):
    """Replace every <image> token with BOI + img_pad * N + EOI."""
    span = (
        [special_ids["boi_id"]]
        + [special_ids["img_pad_id"]] * num_image_tokens
        + [special_ids["eoi_id"]]
    )
    out = []
    for t in tokens:
        out.extend(span if t == special_ids["img_id"] else (t,))
    return out


def _finish(
    tokens,
    labels,
    modality_positions,
    special_ids,
    max_seq_len,
    data_type,
    image_masks=None,
):
    pad_id, img_pad_id = special_ids["pad_id"], special_ids["img_pad_id"]
    text_tokens = torch.tensor(tokens + [pad_id] * (max_seq_len - len(tokens)))
    text_labels = torch.tensor(labels + [IGNORE_INDEX] * (max_seq_len - len(labels)))
    if image_masks is None:
        image_masks = (text_tokens == img_pad_id).long()
    return {
        "text_tokens": text_tokens,
        "text_labels": text_labels,
        "modality_positions": torch.tensor(modality_positions, dtype=torch.long),
        "text_masks": ((text_tokens != img_pad_id) & (text_tokens != pad_id)).long(),
        "image_masks": image_masks,
        "data_type": data_type,
    }


def format_t2i(text_tokens, special_ids, num_image_tokens, max_seq_len):
    """[BOS] caption [BOI] img_pad*N [EOI] [EOS] PAD...; no text loss."""
    s = special_ids
    tokens = (
        [s["bos_id"]]
        + list(text_tokens)
        + [s["boi_id"]]
        + [s["img_pad_id"]] * num_image_tokens
        + [s["eoi_id"]]
        + [s["eos_id"]]
    )
    positions = [[len(text_tokens) + 2, num_image_tokens]]
    return _finish(
        tokens, [IGNORE_INDEX] * len(tokens), positions, s, max_seq_len, "t2i"
    )


def format_conversation_und(text_tokens, special_ids, num_image_tokens, max_seq_len):
    """Single-image chat: the first <image> token becomes the image span."""
    s = special_ids
    img_idx = text_tokens.index(s["img_id"])
    tokens = (
        text_tokens[:img_idx]
        + [s["boi_id"]]
        + [s["img_pad_id"]] * num_image_tokens
        + [s["eoi_id"]]
        + text_tokens[img_idx + 1 :]
    )
    labels = _mask_turns(tokens, s["eos_id"])
    return _finish(
        tokens, labels, [[img_idx + 1, num_image_tokens]], s, max_seq_len, "mmu"
    )


def format_conversation_und_interleaved(
    text_tokens, special_ids, num_image_tokens, max_seq_len, max_image_num
):
    """Multi-image chat: one span per <image> token, positions padded to max_image_num with [-1, -1]."""
    s = special_ids
    tokens = _expand_images(text_tokens, s, num_image_tokens)
    labels = _mask_turns(tokens, s["eos_id"])
    boi = [i for i, t in enumerate(tokens) if t == s["boi_id"]]
    positions = [
        [boi[i] + 1, num_image_tokens] if i < len(boi) else [-1, -1]
        for i in range(max_image_num)
    ]
    return _finish(tokens, labels, positions, s, max_seq_len, "mmu_interleaved")


def format_conversation_und_text(text_tokens, special_ids, max_seq_len):
    """Text-only chat; no image span."""
    labels = _mask_turns(text_tokens, special_ids["eos_id"])
    return _finish(
        list(text_tokens), labels, [[-1, -1]], special_ids, max_seq_len, "mmu_text"
    )


def format_edit(text_tokens, special_ids, num_image_tokens, max_seq_len, num_images):
    """[BOS] (BOI pads EOI) per condition, instruction, target (BOI pads EOI), [EOS].

    Every image gets a span; image_masks covers only the target span. No text loss.
    """
    if num_images < 2:
        raise ValueError("Edit formatting requires at least one condition and a target")
    s = special_ids
    tokens = [s["bos_id"]]
    positions = []

    def add_image():
        tokens.append(s["boi_id"])
        positions.append([len(tokens), num_image_tokens])
        tokens.extend([s["img_pad_id"]] * num_image_tokens)
        tokens.append(s["eoi_id"])

    for _ in range(num_images - 1):
        add_image()
    tokens.extend(text_tokens)
    add_image()
    tokens.append(s["eos_id"])
    if len(tokens) > max_seq_len:
        raise ValueError(
            f"Edit token sequence exceeds max_seq_len: {len(tokens)} > {max_seq_len}"
        )
    image_masks = torch.zeros(max_seq_len, dtype=torch.long)
    start, length = positions[-1]
    image_masks[start : start + length] = 1
    return _finish(
        tokens,
        [IGNORE_INDEX] * len(tokens),
        positions,
        s,
        max_seq_len,
        "edit_interleaved",
        image_masks,
    )


# ---------------------------------------------------------------------------
# Text -> sample builders (tokenizer + formatter). These consume Python `random`.
# ---------------------------------------------------------------------------


def _chat_messages(conversations, image_prefix=""):
    if not conversations or conversations[0].get("from") != "human":
        raise ReplaceableSampleError("First item must be from human")
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for i, item in enumerate(conversations):
        value = image_prefix + item["value"] if i == 0 else item["value"]
        messages.append(
            {
                "role": "user" if item["from"] == "human" else "assistant",
                "content": value,
            }
        )
    return messages


def _tokenize_chat(tokenizer, messages, max_length):
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    return tokenizer(
        prompt, add_special_tokens=False, truncation=True, max_length=max_length
    ).input_ids


def _tokenize(tokenizer, text, max_length):
    return tokenizer(
        text, add_special_tokens=False, truncation=True, max_length=max_length
    ).input_ids


def build_t2i_sample(
    tokenizer, special_ids, caption, num_image_tokens, max_seq_len, cond_dropout_prob
):
    caption = remove_prefix(caption)
    if random.random() < cond_dropout_prob:
        caption = ""
    tokens = _tokenize(tokenizer, caption, max_seq_len - num_image_tokens - 4)
    return format_t2i(tokens, special_ids, num_image_tokens, max_seq_len)


def build_caption_sample(
    tokenizer, special_ids, caption, num_image_tokens, max_seq_len
):
    """Captioning as understanding: a templated user question and the caption as the answer."""
    key = "user_short" if len(caption) < SHORT_CAPTION_CHARS else "user_long"
    question = "<image>\n" + random.choice(captioning_templates[key]).format("image")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
        {"role": "assistant", "content": caption},
    ]
    tokens = _tokenize_chat(tokenizer, messages, max_seq_len - num_image_tokens - 1)
    return format_conversation_und(tokens, special_ids, num_image_tokens, max_seq_len)


def build_conversation_sample(
    tokenizer, special_ids, conversations, num_image_tokens, max_seq_len
):
    prefix = (
        ""
        if conversations and "<image>" in conversations[0].get("value", "")
        else "<image>\n"
    )
    tokens = _tokenize_chat(
        tokenizer,
        _chat_messages(conversations, prefix),
        max_seq_len - num_image_tokens - 1,
    )
    return format_conversation_und(tokens, special_ids, num_image_tokens, max_seq_len)


def build_text_sample(tokenizer, special_ids, conversations, max_seq_len):
    tokens = _tokenize_chat(tokenizer, _chat_messages(conversations), max_seq_len - 1)
    return format_conversation_und_text(tokens, special_ids, max_seq_len)


def build_interleaved_sample(
    tokenizer,
    special_ids,
    conversations,
    num_images,
    max_image_num,
    num_image_tokens,
    max_seq_len,
):
    tags = sum(item.get("value", "").count("<image>") for item in conversations)
    prefix = "<image>\n" * max(0, num_images - tags)
    budget = max_seq_len - (num_image_tokens + 1) * num_images
    tokens = _tokenize_chat(tokenizer, _chat_messages(conversations, prefix), budget)
    return format_conversation_und_interleaved(
        tokens, special_ids, num_image_tokens, max_seq_len, max_image_num
    )


def build_edit_sample(
    tokenizer,
    special_ids,
    instruction,
    num_images,
    num_image_tokens,
    max_seq_len,
    cond_dropout_prob,
):
    instruction = remove_prefix(instruction)
    budget = (max_seq_len - num_image_tokens - 4) - (num_images - 1) * (
        num_image_tokens + 2
    )
    if budget <= 0:
        raise ValueError(
            f"No edit text budget left for {num_images} images and max_seq_len={max_seq_len}"
        )
    if random.random() < cond_dropout_prob:
        instruction = ""
    tokens = _tokenize(tokenizer, instruction, budget)
    return format_edit(tokens, special_ids, num_image_tokens, max_seq_len, num_images)
