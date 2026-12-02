#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Usage: scripts/train.sh CONFIG OUTPUT_DIR [key=value ...]
# Multi-node: set NNODES, NODE_RANK, MASTER_ADDR and MASTER_PORT on every node.
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 CONFIG OUTPUT_DIR [key=value ...]" >&2
  exit 1
fi
CONFIG=$1
OUTPUT_DIR=$2
shift 2

NNODES=${NNODES:-1}
NPROC=${NPROC:-$(python -c "import torch; print(max(torch.cuda.device_count(), 1))")}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29500}

export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

exec torchrun \
  --nnodes "$NNODES" \
  --nproc_per_node "$NPROC" \
  --node_rank "$NODE_RANK" \
  --master_addr "$MASTER_ADDR" \
  --master_port "$MASTER_PORT" \
  -m fuxi.train --config "$CONFIG" output_dir="$OUTPUT_DIR" "$@"
