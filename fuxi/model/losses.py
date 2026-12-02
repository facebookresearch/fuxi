# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Training losses: next-token CE, masked flow MSE, and the VAE reconstruction loss."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def next_token_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    vocab_size: int,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Next-token CE with a graph-connected zero for all-ignore labels."""
    shifted_logits = logits[:, :-1].contiguous().view(-1, vocab_size)
    shifted_labels = labels[:, 1:].contiguous().view(-1)
    if not torch.any(shifted_labels.ne(ignore_index)):
        return logits.sum() * 0.0
    loss = F.cross_entropy(shifted_logits, shifted_labels, ignore_index=ignore_index)
    if torch.isnan(loss):
        return logits.sum() * 0.0
    return loss


def masked_mse_loss(
    inputs: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    """MSE over active elements, with a graph-connected zero for an empty mask.

    Understanding-only batches have no active flow targets; a plain mean would be
    0 / 0. Summing and clamping the count keeps the loss finite and connected.
    """
    if mask is None:
        return F.mse_loss(inputs, targets)
    inputs, targets = torch.broadcast_tensors(inputs, targets)
    active = torch.broadcast_to(mask.bool(), inputs.shape)
    squared_error = (
        (inputs.masked_select(active) - targets.masked_select(active)).square().sum()
    )
    normalizer = active.sum().clamp_min(1).to(dtype=squared_error.dtype)
    return squared_error / normalizer


# VGG16 feature slices ending at relu1_2, relu2_2, relu3_3, relu4_3 and relu5_3.
_VGG16_SLICES = ((0, 4), (4, 9), (9, 16), (16, 23), (23, 30))


def _normalize_tensor(x: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    # The 1e-9 inside the sqrt keeps the gradient finite at all-zero feature columns.
    norm_factor = torch.sum(x.square(), dim=1, keepdim=True).add_(1e-9).sqrt_()
    return x / (norm_factor + eps)


class LPIPS(nn.Module):
    """LPIPS-VGG16 with v0.1 linear heads (richzhang/PerceptualSimilarity, BSD-2).

    Same forward as the copy used in training: both images go through VGG in one
    batch, and the per-layer means are summed into a scalar. ``weights_path`` is a
    state dict in this module's layout (scripts/download_assets.sh writes one).
    Without it, torchvision downloads VGG16 and the lin layers come from the
    ``lpips`` package.
    """

    def __init__(self, weights_path: str | None = None):
        super().__init__()
        from torchvision.models import vgg16

        features = vgg16().features
        self.net = nn.Module()
        for i, (start, stop) in enumerate(_VGG16_SLICES, 1):
            setattr(self.net, f"slice{i}", nn.Sequential(*features[start:stop]))
        # ``lins.{i}.model.1.weight``: the key layout of the original weight file.
        self.lins = nn.ModuleList(
            nn.ModuleDict(
                {"model": nn.Sequential(nn.Identity(), nn.Conv2d(c, 1, 1, bias=False))}
            )
            for c in (64, 128, 256, 512, 512)
        )
        if weights_path is None:
            self._load_public_weights()
        else:
            self.load_state_dict(torch.load(weights_path, map_location="cpu"))
        shift = torch.tensor([-0.030, -0.088, -0.188], dtype=torch.float32)
        scale = torch.tensor([0.458, 0.448, 0.450], dtype=torch.float32)
        self.register_buffer("shift", shift.view(1, 3, 1, 1), persistent=False)
        self.register_buffer(
            "scale_inv", 1.0 / scale.view(1, 3, 1, 1), persistent=False
        )
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def _load_public_weights(self):
        import lpips

        reference = lpips.LPIPS(net="vgg", version="0.1", verbose=False)
        for dst, src in zip(
            self.net.parameters(), reference.net.parameters(), strict=True
        ):
            dst.copy_(src)
        self.lins.load_state_dict(reference.lins.state_dict())

    def forward(self, inp: torch.Tensor, rec: torch.Tensor) -> torch.Tensor:
        """Scalar LPIPS between two image batches in [-1, 1]."""
        batch = inp.shape[0]
        x = torch.cat((inp, rec), dim=0).sub(self.shift).mul_(self.scale_inv)
        diff = 0.0
        for i, lin in enumerate(self.lins, 1):
            x = getattr(self.net, f"slice{i}")(x)
            diff += lin["model"](
                (_normalize_tensor(x[:batch]) - _normalize_tensor(x[batch:])).square_()
            ).mean()
        return diff


class ReconstructionLoss:
    """``w_l1 * L1 + w_lpips * LPIPS-VGG`` on images in [-1, 1] (no L2 or KL term).

    LPIPS is built lazily on first use and kept outside the model, so it never
    enters model checkpoints. ``lpips_path`` is passed to :class:`LPIPS`;
    ``lpips_fn`` replaces the metric.
    """

    def __init__(
        self,
        w_l1: float = 2.0,
        w_lpips: float = 0.4,
        lpips_path: str | None = None,
        lpips_fn=None,
    ):
        self.w_l1 = w_l1
        self.w_lpips = w_lpips
        self.lpips_path = lpips_path
        self._lpips = lpips_fn

    def _lpips_fn(self, device: torch.device):
        if self._lpips is None:
            self._lpips = LPIPS(self.lpips_path)
        if isinstance(self._lpips, nn.Module):
            self._lpips.to(device)
        return self._lpips

    def __call__(self, pred: torch.Tensor, target: torch.Tensor):
        l1 = F.l1_loss(pred, target)
        loss = self.w_l1 * l1
        terms = {"rec_l1": l1.detach()}
        if self.w_lpips:
            perceptual = self._lpips_fn(pred.device)(pred, target).mean()
            loss = loss + self.w_lpips * perceptual
            terms["rec_lpips"] = perceptual.detach()
        return loss, terms
