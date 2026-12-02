# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""U/G token roles shared by RQ-Res and RP-MoE.

Every token has a role fixed by the data format: the image tokens of a
generation sample (its whole span, time slot included) are G; every other
token -- all text including BOI/EOI, and the image tokens of understanding
samples -- is U. Training installs the masks from the batch
(``build_role_masks`` + ``install_role_routing``); inference calls one of the
``set_*_routing`` helpers before each forward. Every installer overwrites the
whole routing state, so no mask from a previous call (possibly of another
shape) survives.

``core`` is any object with ``set_moe_task_mask(gen_mask, valid_mask)`` and
``set_blockattnres_routing(gen_mask_or_none)`` (``FuxiCore``).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

UNDERSTANDING_DATA_TYPES: frozenset[str] = frozenset(
    {"mmu", "mmu_text", "mmu_interleaved"}
)


def image_span_mask(
    modality_positions: torch.Tensor | None,
    batch_size: int,
    sequence_length: int,
    device: torch.device | str,
) -> torch.Tensor:
    """``[B, L]`` mask of all image spans; ``modality_positions`` is ``[B, S, 2]`` (offset, length), ``-1`` padded."""
    if modality_positions is None:
        return torch.zeros(batch_size, sequence_length, dtype=torch.bool, device=device)
    positions = modality_positions.to(device)
    offsets = positions[..., 0]
    lengths = positions[..., 1]
    token_index = torch.arange(sequence_length, device=device).view(1, 1, -1)
    valid = (offsets >= 0) & (lengths > 0)
    starts = offsets.clamp_min(0).unsqueeze(-1)
    ends = (offsets + lengths).clamp_min(0).unsqueeze(-1)
    return (valid.unsqueeze(-1) & (token_index >= starts) & (token_index < ends)).any(
        dim=1
    )


def generation_sample_mask(
    data_type: Sequence[str], batch_size: int, device: torch.device | str
) -> torch.Tensor:
    """``[B]`` True for generation samples (``data_type`` not in ``UNDERSTANDING_DATA_TYPES``)."""
    types = list(data_type)
    if len(types) == 1 and batch_size != 1:
        types = types * batch_size
    if len(types) != batch_size:
        raise ValueError(
            f"Expected one data_type per sample (batch={batch_size}), got {len(types)}."
        )
    return torch.tensor(
        [sample_type not in UNDERSTANDING_DATA_TYPES for sample_type in types],
        dtype=torch.bool,
        device=device,
    )


def build_role_masks(
    data_type: Sequence[str],
    modality_positions: torch.Tensor | None,
    text_masks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Training role masks ``(gen_mask, valid_mask)``, both ``[B, L]`` bool.

    ``gen_mask`` = image spans of generation samples; ``valid_mask`` =
    ``text_masks | image spans`` (False only for padding).
    """
    batch_size, sequence_length = text_masks.shape
    device = text_masks.device
    is_generation = generation_sample_mask(data_type, batch_size, device)
    image_tokens = image_span_mask(
        modality_positions, batch_size, sequence_length, device
    )
    valid_mask = text_masks.bool() | image_tokens
    gen_mask = image_tokens & is_generation.unsqueeze(1)
    return gen_mask, valid_mask


def install_role_routing(
    core, gen_mask: torch.Tensor, valid_mask: torch.Tensor
) -> None:
    """Write one role assignment to every RP-MoE layer and to RQ-Res."""
    core.set_moe_task_mask(gen_mask, valid_mask)
    core.set_blockattnres_routing(gen_mask)


def set_generation_routing(
    core, text_tokens: torch.Tensor, modality_positions: torch.Tensor, pad_id: int
) -> None:
    """Text-to-image sampling: every image span is G (also in the 2B CFG batch).

    The effective batch follows ``modality_positions`` (rows of ``text_tokens``
    beyond it are ignored).
    """
    effective_batch = modality_positions.shape[0]
    tokens = text_tokens[:effective_batch]
    gen_mask = image_span_mask(
        modality_positions, effective_batch, tokens.shape[1], tokens.device
    )
    install_role_routing(core, gen_mask, tokens.ne(pad_id) | gen_mask)


def set_edit_routing(
    core, text_tokens: torch.Tensor, modality_positions: torch.Tensor, pad_id: int
) -> None:
    """Editing: the source and target image spans are all G, as in edit training."""
    batch_size, sequence_length = text_tokens.shape
    if modality_positions.ndim == 2:
        modality_positions = modality_positions.unsqueeze(1)
    if modality_positions.shape[0] != batch_size:
        raise ValueError(
            "Edit routing expects one modality-position tensor per sequence: "
            f"tokens={tuple(text_tokens.shape)}, positions={tuple(modality_positions.shape)}"
        )
    gen_mask = image_span_mask(
        modality_positions, batch_size, sequence_length, text_tokens.device
    )
    install_role_routing(core, gen_mask, text_tokens.ne(pad_id) | gen_mask)


def set_understanding_routing(
    core, batch_size: int, sequence_length: int, device: torch.device | str
) -> None:
    """Understanding: every token is U (RQ-Res gets ``None`` = all U)."""
    core.set_moe_task_mask(
        torch.zeros(batch_size, sequence_length, dtype=torch.bool, device=device),
        torch.ones(batch_size, sequence_length, dtype=torch.bool, device=device),
    )
    core.set_blockattnres_routing(None)
