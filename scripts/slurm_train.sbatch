#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Generic SLURM example; adjust the resource lines to your cluster.
#   sbatch scripts/slurm_train.sbatch configs/train/pretrain.yaml /path/to/run [key=value ...]
#SBATCH --job-name=fuxi-train
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=64
#SBATCH --time=72:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail

CONFIG=$1
OUTPUT_DIR=$2
shift 2
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

# One torchrun per node; c10d rendezvous. Re-submitting with the same OUTPUT_DIR
# resumes from OUTPUT_DIR/ckpt/latest (train.resume=auto). Send SIGTERM before the
# time limit (e.g. --signal=TERM@300) to checkpoint at the next step boundary.
srun --kill-on-bad-exit=1 torchrun \
  --nnodes "$SLURM_NNODES" \
  --nproc_per_node "$GPUS_PER_NODE" \
  --rdzv_id "$SLURM_JOB_ID" \
  --rdzv_backend c10d \
  --rdzv_endpoint "$MASTER_ADDR:29500" \
  -m fuxi.train --config "$CONFIG" output_dir="$OUTPUT_DIR" "$@"
