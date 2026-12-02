# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Manifest datasets, image decoding, deterministic bad-sample replacement, and the
weighted multi-source map dataset that turns (source, row) indices into samples."""

import hashlib
import logging
import os
import random

import numpy as np
import pyarrow as pa
import pyarrow.json as pa_json
import pyarrow.parquet as pq
import torch
from fuxi.data.formatting import ReplaceableSampleError
from PIL import Image

logger = logging.getLogger(__name__)

_REPLACEMENT_SALT = "fuxi-bad-sample-replacement-v1"


class ManifestDataset:
    """Integer-indexed rows of a JSONL, Parquet, or Arrow IPC (.arrow/.feather) manifest.

    Relative image paths are resolved against image_root.
    """

    # Each data worker holds its own copy of a JSONL/Parquet table; Arrow IPC files are
    # memory-mapped and shared through the page cache, so convert very large manifests to .arrow.

    def __init__(self, path, image_root=""):
        self.path = str(path)
        self.image_root = image_root or ""
        self._table = None
        self._len = self._load().num_rows
        if self._len < 2:
            raise ValueError(f"Manifest {self.path} needs at least 2 rows, got {self._len}")

    def _load(self):
        if self._table is None:
            ext = os.path.splitext(self.path)[1].lower()
            if ext in (".jsonl", ".json"):
                self._table = pa_json.read_json(self.path)
            elif ext == ".parquet":
                self._table = pq.read_table(self.path)
            elif ext in (".arrow", ".feather"):
                self._table = pa.ipc.open_file(pa.memory_map(self.path)).read_all()
            else:
                raise ValueError(f"Unsupported manifest format: {self.path}")
        return self._table

    def __getstate__(
        self,
    ):  # workers reload lazily instead of receiving a pickled table
        return {**self.__dict__, "_table": None}

    def __len__(self):
        return self._len

    def __getitem__(self, index):
        return self._load().slice(index, 1).to_pylist()[0]

    def image_path(self, relpath):
        return os.path.join(self.image_root, relpath)


def load_image(path):
    """Decode an image file to RGB; unreadable or corrupt files raise ReplaceableSampleError."""
    try:
        with Image.open(path) as image:
            return image.convert("RGB")
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise ReplaceableSampleError(f"cannot decode image {path}: {exc}") from exc


def deterministic_replacement_index(
    *,
    dataset_name,
    requested_index,
    dataset_size,
    retry_number,
    seed,
    forbidden_indices=(),
):
    """Stable pseudo-random replacement row, a pure function of its arguments, outside forbidden rows."""
    if dataset_size <= 1:
        raise ValueError("Cannot replace a sample from a dataset with fewer than 2 rows")
    if retry_number <= 0:
        raise ValueError("retry_number must be positive")
    forbidden = {int(i) for i in forbidden_indices}
    if len(forbidden) >= dataset_size:
        raise ValueError("No replacement row remains outside forbidden_indices")
    payload = (
        f"{_REPLACEMENT_SALT}\0{seed}\0{dataset_name}\0{requested_index}\0{retry_number}".encode(
            "utf-8"
        )
    )
    candidate = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % dataset_size
    while candidate in forbidden:
        candidate = (candidate + 1) % dataset_size
    return candidate


class WorkerRngStateMixin:
    """Checkpoint Python/NumPy/torch RNG inside each data worker so stochastic preprocessing
    (U/G draw, prompt templates, condition dropout) resumes exactly."""

    def state_dict(self):
        parent = getattr(super(), "state_dict", None)
        numpy_state = np.random.get_state()
        return {
            "worker_rng_version": 1,
            "parent_state": parent() if callable(parent) else None,
            "python_rng": random.getstate(),
            # A tensor rather than an ndarray: incremental snapshots compare tensors safely.
            "numpy_rng": (
                numpy_state[0],
                torch.from_numpy(numpy_state[1].astype(np.int64)),
                *numpy_state[2:],
            ),
            "torch_rng": torch.get_rng_state(),
        }

    def load_state_dict(self, state):
        if state.get("worker_rng_version") != 1:
            raise ValueError(
                "Missing worker RNG state; exact resume of stochastic preprocessing is impossible"
            )
        parent = getattr(super(), "load_state_dict", None)
        if state["parent_state"] is not None:
            if not callable(parent):
                raise TypeError("Parent dataset state has no restore method")
            parent(state["parent_state"])
        random.setstate(state["python_rng"])
        numpy_state = state["numpy_rng"]
        np.random.set_state(
            (
                numpy_state[0],
                numpy_state[1].cpu().numpy().astype(np.uint32),
                *numpy_state[2:],
            )
        )
        torch.set_rng_state(state["torch_rng"].cpu())


class WeightedMultiSourceDataset(WorkerRngStateMixin, torch.utils.data.Dataset):
    """Map-style dataset over (source_name, row) indices.

    sources: {name: (ManifestDataset, transform)} where transform(row, images) -> sample.
    A row raising ReplaceableSampleError is replaced by deterministic_replacement_index, skipping
    rows of the same source already in the batch, for up to max_attempts retries.
    """

    def __init__(self, sources, replacement_seed, max_attempts=16):
        if max_attempts < 0:
            raise ValueError("max_attempts must be non-negative")
        self.sources = dict(sources)
        self.replacement_seed = int(replacement_seed)
        self.max_attempts = int(max_attempts)

    def __getitem__(self, index):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices):
        effective = [(name, int(row)) for name, row in indices]
        return [self._load(position, effective) for position in range(len(effective))]

    def _load(self, position, effective):
        name, requested = effective[position]
        manifest, transform = self.sources[name]
        for retry in range(self.max_attempts + 1):
            try:
                row = manifest[effective[position][1]]
                paths = row.get("images") or ([row["image"]] if row.get("image") else [])
                sample = transform(row, [load_image(manifest.image_path(p)) for p in paths])
                sample["source"] = name
                return sample
            except ReplaceableSampleError as error:
                if retry >= self.max_attempts:
                    raise
                replacement = deterministic_replacement_index(
                    dataset_name=name,
                    requested_index=requested,
                    dataset_size=len(manifest),
                    retry_number=retry + 1,
                    seed=self.replacement_seed,
                    forbidden_indices={r for n, r in effective if n == name},
                )
                logger.warning(
                    "Replacing %s row %d with row %d: %s",
                    name,
                    effective[position][1],
                    replacement,
                    error,
                )
                effective[position] = (name, replacement)
