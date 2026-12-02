# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Fuxi model package. Exports are resolved lazily, so importing one submodule
(e.g. ``fuxi.model.rq_res``) does not build the whole model stack."""

__all__ = ["FSDP_MODULE_CLASSES", "FuxiBase", "ReconstructionLoss", "build_model"]


def __getattr__(name):
    if name == "ReconstructionLoss":
        from fuxi.model.losses import ReconstructionLoss

        return ReconstructionLoss
    if name in __all__:
        from fuxi.model import fuxi_base

        return getattr(fuxi_base, name)
    raise AttributeError(f"module 'fuxi.model' has no attribute {name!r}")
