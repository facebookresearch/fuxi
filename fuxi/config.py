# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""OmegaConf config loading with ``_base_`` inheritance and ``key=value`` overrides."""

import argparse
from pathlib import Path

from omegaconf import DictConfig, OmegaConf


def _load(path: Path) -> DictConfig:
    cfg = OmegaConf.load(path)
    bases = cfg.pop("_base_", None)
    if bases is None:
        return cfg
    bases = [bases] if isinstance(bases, str) else list(bases)
    return OmegaConf.merge(*(_load(path.parent / base) for base in bases), cfg)


def load_config(path, overrides=()) -> DictConfig:
    """Load ``path``: its ``_base_`` files (depth-first, in order), then the file, then overrides."""
    cfg = _load(Path(path))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    return cfg


def parse_cli(argv=None):
    """Parse ``--config X key=val ...`` into ``(config_path, overrides)``."""
    parser = argparse.ArgumentParser(usage="%(prog)s --config CONFIG [key=value ...]")
    parser.add_argument("--config", required=True, help="YAML config file")
    args, overrides = parser.parse_known_args(argv)
    bad = [item for item in overrides if "=" not in item or item.startswith("-")]
    if bad:
        parser.error(f"overrides must look like key=value, got {bad}")
    return args.config, overrides
