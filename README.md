# Fuxi: Conflict-Aware Tri-Level Coordination for Unified Multimodal Understanding and Generation

[Paper: coming soon]

Unified multimodal models understand, generate and edit images with one network, but the two
task families ask different things of a shared backbone: understanding emphasizes high-level
semantics, generation needs fine spatial detail. Their gradients are nearly orthogonal, yet the
two tasks prefer different depths of the network and compete for the same feed-forward capacity.
**Fuxi** keeps one shared backbone and coordinates the tasks at three levels. At the *depth*
level, **Role-Queried Attention Residuals (RQ-Res)** let understanding and generation tokens fuse
features from different depths. At the *width* level, **Role-Pooled Mixture-of-Experts (RP-MoE)**
give each task its own expert pool next to a shared expert. At the *representation* level, an
**End-to-End Unified VAE** is trained inside the model, so one latent space shaped by
understanding and reconstruction serves every task.

This repository contains the Fuxi model, data, training and evaluation code.

## Architecture

```
image -> Wan2.2 VAE encoder (16x down, 48 ch) -> latent z
      -> SigLIP2 so400m reading the latent (patch 1, 26 layers) -> projector
      -> Qwen2.5-1.5B (28 layers, omni-attention, RQ-Res, RP-MoE in every layer)
      -> LM head (text)            + 10-layer adaLN-Zero flow head (velocity on latent tokens)
generated latent -> Wan2.2 VAE decoder (trained end to end) -> image
```

- **Sequence.** Text and image tokens form one sequence. Each image span is
  `<|vision_start|> [time slot] latent tokens <|vision_end|>`; the time slot carries the
  flow-matching timestep (t = 1 for clean images) and the span has `(H/16)(W/16) + 1` positions.
- **Omni-attention.** Text attends causally; tokens of one image span also attend to each other
  bidirectionally. The flow head uses the same mask.
- **Flow matching.** `z_t = t z + (1 - t) eps`, the flow head predicts the velocity `z - eps`
  at the target tokens (Linear path, logit-normal timesteps with a resolution shift).
- **Token roles.** Every token is either **U** (understanding) or **G** (generation), fixed by the
  data format. G = the image tokens of a generation sample, including the time slot: the target
  span of a text-to-image sample and, for editing, the condition (source) spans and the target
  span. U = everything else: all text tokens including `<|vision_start|>`/`<|vision_end|>`, and
  the images of understanding samples. At inference, generation and editing mark every image span
  G and understanding marks every token U. RQ-Res and RP-MoE read this single role assignment
  (`fuxi/model/routing.py`: `build_role_masks`, `install_role_routing`,
  `set_generation_routing`, `set_edit_routing`, `set_understanding_routing`).

## The three contributions

### 1. RQ-Res: Role-Queried Attention Residuals (depth)

The 2L sublayers (attention and FFN) of the decoder are grouped into blocks of consecutive
layers. Before every sublayer, and once more before the output heads, a token builds its
input as a softmax-weighted sum over the candidate sources {input embedding, completed block
summaries, current partial block sum}. The weights are `softmax_i(q_r . RMSNorm(s_i))` with a
learned query `q_r` per readout point and per role r in {U, G}, so understanding and generation
tokens read the same residual history with different depth preferences. Queries start at zero,
which turns each readout into an equal-weight average; after the RMSNorm before each sublayer
this equals the standard residual input, so the pretrained LLM is unchanged at initialization.

Code: `fuxi/model/rq_res.py::convert_to_rq_res` (conversion of a Qwen2 decoder, queries
`bar_q_u`/`bar_q_g`), `_selected_normalized_logits` (per-token role-selected readout logits),
`_merge_partial_online` (exact online-softmax merge of the partial block sum).

### 2. RP-MoE: Role-Pooled Mixture-of-Experts (width)

Every FFN becomes one shared expert plus two disjoint pools of routed experts (one for U, one for
G), each with its own router. A token of role r scores the experts of its pool with
`s = sigmoid(W_r x)`, selects the top k by `s + b_r`, and mixes their outputs with the normalized
unbiased scores `s`; the shared expert is always active. The bias `b_r` only balances load: once
per optimizer step `b_r += gamma * sign(mean_load - load)`, then mean-centered, with loads counted
over the role's own tokens in the global batch. All experts are upcycled from the dense FFN with
their down projection rescaled so that each layer reproduces the dense FFN at initialization.

Code: `fuxi/model/rp_moe.py::MoEFFNTaskGroups` (routing and dispatch), `upcycle`,
`moe_step_end_groups` (per-pool bias update), `convert_qwen_ffn_to_moe_groups`.

### 3. End-to-End Unified VAE (representation)

The VAE is trained inside the model. Understanding and generation consume the posterior mean
`mu(x)`; a reconstruction branch decodes a posterior sample and trains encoder and decoder with
a weighted L1 + LPIPS loss (no KL term). The understanding cross-entropy back-propagates through
the LLM and SigLIP2 into the VAE encoder, while generation only reads the latent: the flow target
and trajectory are built from `stop_gradient(mu(x))`, which prevents the encoder from collapsing
latents to make the target easier. The VAE is updated every rho optimizer steps with its own
learning rate and gradient clipping; on the other steps the encoder runs without gradients and the
reconstruction branch is skipped.

Code: `fuxi/model/e2e_vae.py::route_vae_gradients_by_task` (U gradient kept, G detached),
`fuxi/model/fuxi_base.py::FuxiBase.forward` (posterior-mean task latents, reconstruction subset),
`FuxiBase.set_vae_update`, and the rho schedule (`train.vae_update_every`) in
`fuxi/train/__main__.py`.

Each contribution can be switched off for ablations with `model.rq_res.enabled=false`,
`model.rp_moe.enabled=false` and `model.e2e_vae.enabled=false` (frozen VAE, no reconstruction).

## Repository layout

```
configs/
  model/fuxi_base.yaml        model config (all three contributions on)
  data/*.yaml                 data streams and source manifests (placeholders)
  train/*.yaml                pretrain, sft, sft_edit, ablation_pretrain, ablation_sft
fuxi/
  config.py                   OmegaConf loader with _base_ inheritance and key=value overrides
  tokenizer.py                tokenizer, special-token ids, generation-input builders
  pipeline.py                 FuxiPipeline: t2i, edit, mmu (understanding)
  sample.py                   sampling CLI (python -m fuxi.sample)
  model/
    qwen2.py                  trimmed Qwen2 decoder (HF parameter names, KV cache)
    rq_res.py                 RQ-Res
    rp_moe.py                 RP-MoE
    e2e_vae.py                end-to-end VAE gradient routing helpers
    routing.py                U/G role masks for training and inference
    omni_attention.py         omni-attention masks (flex_attention and SDPA)
    flow_head.py              adaLN-Zero flow head
    transport.py              flow-matching transport and Euler ODE sampler
    vae.py                    Wan2.2 VAE
    vision.py                 SigLIP2 encoder on VAE latents
    losses.py                 CE, masked MSE, reconstruction loss (L1 + LPIPS)
    core.py                   FuxiCore: LLM + vision + projector + flow head
    fuxi_base.py              FuxiBase: training forward, VAE control, checkpoint loading
  data/
    formatting.py             sequence formatters and label masking
    transforms.py             aspect-ratio buckets, image preprocessing, per-sample U/G draw
    sources.py                JSONL/Parquet manifests, deterministic bad-sample replacement
    samplers.py               resumable samplers, stream mixer, fixed task schedule
    bucketing.py              online aspect-ratio bucketing queues
    loader.py                 build_train_loader
  train/
    __main__.py               training loop (python -m fuxi.train under torchrun)
    optim.py                  two-group AdamW, per-group clipping, LR schedules
    ema.py                    sharded EMA
    checkpoint.py             DCP checkpoints, safetensors export
    distributed.py            process group, FSDP2, reseeding, VAE cuDNN warmup
  eval/
    understanding/            understanding benchmarks
    t2i.py                    GenEval / DPG-Bench generation and scorer hooks
    edit.py                   ImgEdit / GEdit manifests, edit generation, checks
    edit_judges.py            ImgEdit and GEdit (VIEScore) judges
scripts/
  download_assets.sh          public LLM / SigLIP2 / Wan2.2 VAE weights
  prepare_understanding_benchmarks.py   offline benchmark snapshots
  train.sh, slurm_train.sbatch          launchers
```

## Installation

Python >= 3.10 and PyTorch >= 2.6 (FSDP2 and flex_attention).

```bash
git clone https://github.com/facebookresearch/fuxi.git && cd fuxi
pip install -e .            # model, training, inference
pip install -e ".[eval]"    # + datasets, openai, accelerate for the evaluation entry points
```

The GenEval and DPG-Bench scorers have their own dependencies (mmdetection/OpenCLIP and
ModelScope mPLUG); install them in separate environments following the upstream instructions.

### Assets

Training from scratch builds the model from public weights:

```bash
FUXI_ASSETS=/path/to/assets bash scripts/download_assets.sh
export FUXI_ASSETS=/path/to/assets
```

This downloads `Qwen/Qwen2.5-1.5B-Instruct`, `google/siglip2-so400m-patch16-512` and
`Wan2.2_VAE.pth` from `Wan-AI/Wan2.2-TI2V-5B`, and writes `lpips_vgg16.pth` for the
reconstruction loss. The configs read both files from `$FUXI_ASSETS`; the LLM and SigLIP2 come by
hub id (point `model.llm.path` and `model.vision.path` to local copies for offline use).

## Quick start: inference

`/path/to/ema.safetensors` is the EMA export of a training run (see Training).

```bash
python -m fuxi.sample t2i  --config configs/model/fuxi_base.yaml --checkpoint /path/to/ema.safetensors ...
python -m fuxi.sample edit --config configs/model/fuxi_base.yaml --checkpoint /path/to/ema.safetensors ...
python -m fuxi.sample mmu  --config configs/model/fuxi_base.yaml --checkpoint /path/to/ema.safetensors ...
```

Run `python -m fuxi.sample <command> --help` for the prompt, image and sampling flags.

```python
import torch
from PIL import Image
from fuxi.pipeline import FuxiPipeline

pipe = FuxiPipeline.from_pretrained("configs/model/fuxi_base.yaml", "/path/to/ema.safetensors",
                                    device="cuda", dtype=torch.bfloat16)
images = pipe.t2i(["a red fox in the snow"], num_images_per_prompt=4)[0]   # list of 4 PIL images
edited = pipe.edit([[Image.open("photo.jpg")]], ["make it a watercolor painting"])[0]
answer = pipe.mmu([Image.open("chart.png")], "What is the highest value?")
```

## Data preparation

Training data are JSONL or Parquet manifests plus an image root per source. Row schemas:

| Source type | Row | Used as |
|---|---|---|
| `pairs` | `{id, image, caption[, width, height]}` | T2I, or captioning with probability `p_und` |
| `conversation` | `{id, image, conversations: [{from: human\|gpt, value}, ...]}` | single-image understanding |
| `multi_image` | `{id, images: [up to 6], conversations}` | multi-image understanding |
| `text` | `{id, conversations}` | text-only |
| `edit` | `{id, images: [condition..., target], instruction}` | editing (1 or 2 references) |

`image` paths are relative to the source's `image_root`. Configure sources in `configs/data/*.yaml`
(every `/path/to` is a placeholder).

T2I, understanding (Qwen chat template) and editing samples are each packed into one sequence of
text and image spans (`fuxi/data/formatting.py`).

Images are resized to the closest aspect-ratio bucket and normalized to [-1, 1]; batches are formed
online per (source, bucket), so every batch has one resolution. Rows that fail to decode are
replaced by a deterministic row of the same source, and sampling is fully resumable (at the same
world size).

Public datasets used in training: FineVision, LLaVA-OneVision, LLaVA-OneVision-1.5, MAmmoTH-VL,
Honey-Data-15M, Honey-Data-V2 and Nemotron (understanding and text), and GPT-Image-Edit,
Pico-Banana-400K and ImgEdit (editing). The internal image-text and editing pairs are not
released.

## Training

Launch with torchrun (`scripts/train.sh CONFIG OUTPUT_DIR [key=value ...]`, or
`scripts/slurm_train.sbatch` for SLURM):

```bash
torchrun --nnodes N --nproc_per_node 8 -m fuxi.train \
  --config configs/train/pretrain.yaml output_dir=/path/to/run [key=value ...]
```

| Stage | Config | Note |
|---|---|---|
| Stage 1 pretraining | `configs/train/pretrain.yaml` | 200K steps, all parameters incl. the VAE |
| Stage 2 fine-tuning (part 1) | `configs/train/sft.yaml` | from the pretraining EMA (`train.init_from`) |
| Stage 2 fine-tuning (part 2) | `configs/train/sft_edit.yaml` | all part-1 data (text, understanding, T2I) plus editing; continues part 1 (`train.continue_from`) |
| Ablation pretraining | `configs/train/ablation_pretrain.yaml` | 70K steps, 1-layer flow head |
| Ablation fine-tuning | `configs/train/ablation_sft.yaml` | 27.2K steps from the ablation-pretraining EMA |

Stage 2 runs 200K steps in total: `sft_edit.yaml` continues the `sft.yaml` run (weights, optimizer,
EMA, LR schedule and step) with editing data added. Start it in a new output directory with the
same number of GPUs:

```bash
torchrun ... -m fuxi.train --config configs/train/sft_edit.yaml \
  output_dir=/path/to/run_edit train.continue_from=/path/to/run/ckpt/step_XXXXXXXX
```

`output_dir/ckpt/step_XXXXXXXX/` holds resumable checkpoints; `train.resume=auto` (the default)
continues from `ckpt/latest`. `output_dir/export/step_XXXXXXXX/{model,ema}.safetensors` are full
state dicts for inference and `train.init_from`; `python -m fuxi.train.checkpoint export --ckpt DIR
--out DIR` converts a checkpoint offline. TensorBoard logs go to `output_dir/tb`.

## Evaluation

All entry points run under torchrun (rank-sharded) or as a single process. Use the EMA weights.

### Understanding

```bash
python scripts/prepare_understanding_benchmarks.py --output-root /path/to/und_bench   # optional offline copy
torchrun --nproc_per_node 8 -m fuxi.eval.understanding --config configs/model/fuxi_base.yaml \
  --checkpoint /path/to/ema.safetensors --data-root /path/to/und_bench --tasks all \
  --output /path/to/und_out
```

### GenEval

```bash
torchrun --nproc_per_node 8 -m fuxi.eval.t2i generate --benchmark geneval \
  --prompts /path/to/geneval/prompts/evaluation_metadata.jsonl \
  --config configs/model/fuxi_base.yaml --checkpoint /path/to/ema.safetensors --output /path/to/geneval_images
# in the GenEval environment (djghosh13/geneval; models from evaluation/download_models.sh):
python -m fuxi.eval.t2i score --benchmark geneval --images /path/to/geneval_images \
  --geneval-repo /path/to/geneval --geneval-model-path /path/to/geneval_models
```

### DPG-Bench

```bash
torchrun --nproc_per_node 8 -m fuxi.eval.t2i generate --benchmark dpg \
  --prompts /path/to/ELLA/dpg_bench/prompts \
  --config configs/model/fuxi_base.yaml --checkpoint /path/to/ema.safetensors --output /path/to/dpg_images
# in the ELLA DPG-Bench environment:
python -m fuxi.eval.t2i score --benchmark dpg --images /path/to/dpg_images --ella-repo /path/to/ELLA
```

### Editing (ImgEdit-Bench, GEdit-Bench-EN)

```bash
python -m fuxi.eval.edit prepare-manifests --imgedit-repo /path/to/ImgEdit \
  --imgedit-benchmark-root /path/to/ImgEdit/Benchmark --gedit stepfun-ai/GEdit-Bench --output-dir /path/to/edit_bench
torchrun --nproc_per_node 8 -m fuxi.eval.edit generate --manifest /path/to/edit_bench/imgedit_basic.jsonl \
  --asset-root /path/to/ImgEdit/Benchmark --config configs/model/fuxi_base.yaml \
  --checkpoint /path/to/ema.safetensors --output /path/to/edit_out
python -m fuxi.eval.edit check --manifest /path/to/edit_bench/imgedit_basic.jsonl --output /path/to/edit_out
# judges (ImgEdit Basic/UGE, GEdit VIEScore); the openai backend reads OPENAI_BASE_URL and OPENAI_API_KEY:
python -m fuxi.eval.edit_judges imgedit --benchmark basic --backend openai --model MODEL \
  --prompts /path/to/ImgEdit/prompts.json --manifest /path/to/edit_bench/imgedit_basic.jsonl \
  --asset-root /path/to/ImgEdit/Benchmark --result-root /path/to/edit_out --output /path/to/judge_basic
python -m fuxi.eval.edit_judges gedit --backend openai --model MODEL \
  --manifest /path/to/edit_bench/gedit_bench.jsonl --asset-root /path/to/edit_bench/gedit_assets \
  --result-root /path/to/edit_out --output /path/to/judge_gedit
```

The same `generate`/`check` commands apply to `imgedit_uge.jsonl` and `gedit_bench.jsonl` (asset
root `/path/to/edit_bench/gedit_assets`). Run any entry point with `--help` for its options.

## Acknowledgements

Fuxi builds on Show-o2 (model structure and attribute names),
[TUNA](https://arxiv.org/abs/2512.02014) (unified visual representation and flow-head design),
Hugging Face Transformers (Qwen2), Qwen2.5, SigLIP2, Wan2.2 (VAE), SiT (transport),
transfusion-pytorch (omni-attention), GLIDE (timestep embedding) and LPIPS. RQ-Res extends
Attention Residuals; RP-MoE uses auxiliary-loss-free load balancing and sparse upcycling.
Evaluation follows lmms-eval, VLMEvalKit, GenEval, DPG-Bench (ELLA), ImgEdit-Bench and GEdit-Bench
(VIEScore). See [NOTICE](NOTICE) for licenses and the files derived from each project.

## License and citation

The code is released under the Apache License 2.0 (see [LICENSE](LICENSE)). Third-party components
keep their own licenses (see [NOTICE](NOTICE)).

The paper is under review; the BibTeX entry will be added here.
