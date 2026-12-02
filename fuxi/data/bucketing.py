# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Online aspect-ratio bucketing.

The wrapped loader yields one-sample batches. Each sample is queued by (source, image shape);
when a queue reaches batch_size it is concatenated into one batch, so every batch has a single
source and a single resolution. Queued samples are part of the checkpoint state.
"""

import logging
from collections import defaultdict

import torch

logger = logging.getLogger(__name__)


def merge_batches(batches):
    """Concatenate tensors on dim 0 and lists end to end."""
    merged = {}
    for key, first in batches[0].items():
        if isinstance(first, torch.Tensor):
            merged[key] = torch.cat([b[key] for b in batches])
        else:
            merged[key] = [v for b in batches for v in b[key]]
    return merged


class BucketBatcher:
    """Group single-sample batches from `dataloader` into per-(source, shape) batches of batch_size.

    Incomplete queues are dropped when the inner loader ends (it is infinite in practice).
    """

    def __init__(self, dataloader, batch_size):
        self.dataloader = dataloader
        self.batch_size = int(batch_size)
        self.buckets = defaultdict(list)

    def __iter__(self):
        for sample in self.dataloader:
            key = (sample["source"][0], tuple(sample["images"].shape[1:]))
            queue = self.buckets[key]
            queue.append(sample)
            if len(queue) == self.batch_size:
                del self.buckets[key]
                yield merge_batches(queue)

    def state_dict(self):
        return {
            "version": 1,
            "dataloader": self.dataloader.state_dict(),
            "buckets": {key: list(queue) for key, queue in self.buckets.items()},
        }

    def load_state_dict(self, state):
        if state.get("version") != 1:
            raise ValueError(f"Unsupported bucketing state version: {state.get('version')}")
        self.dataloader.load_state_dict(state["dataloader"])
        self.buckets = defaultdict(
            list, {key: list(queue) for key, queue in state["buckets"].items()}
        )
