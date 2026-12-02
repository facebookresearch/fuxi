#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Download the public model-construction assets into ${FUXI_ASSETS:-assets}:
# the Qwen2.5-1.5B-Instruct LLM, the SigLIP2 so400m/16 encoder, the Wan2.2 VAE and
# the LPIPS-VGG16 weights of the reconstruction loss.
# They are needed to build Fuxi for training and inference.
set -euo pipefail

ASSETS="${FUXI_ASSETS:-assets}"
mkdir -p "${ASSETS}"

huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
  --local-dir "${ASSETS}/Qwen2.5-1.5B-Instruct"
huggingface-cli download google/siglip2-so400m-patch16-512 \
  --local-dir "${ASSETS}/siglip2-so400m-patch16-512"
huggingface-cli download Wan-AI/Wan2.2-TI2V-5B --include Wan2.2_VAE.pth \
  --local-dir "${ASSETS}"
# torchvision VGG16 + the lpips package's v0.1 lin layers, saved as one local file.
python -c "import sys, torch; from fuxi.model.losses import LPIPS; torch.save(LPIPS().state_dict(), sys.argv[1])" \
  "${ASSETS}/lpips_vgg16.pth"

echo "Assets ready in ${ASSETS}. Export FUXI_ASSETS=${ASSETS} (the VAE path in"
echo "configs/model/fuxi_base.yaml); for offline runs also pass"
echo "  model.llm.path=${ASSETS}/Qwen2.5-1.5B-Instruct model.vision.path=${ASSETS}/siglip2-so400m-patch16-512"
