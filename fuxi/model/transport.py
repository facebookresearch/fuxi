# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Adapted from SiT (willisma/SiT, MIT License); the timestep shift follows FLUX / SD3.
"""Flow-matching transport (linear path, velocity target) and the ODE sampler.

Convention: ``t = 1`` is the clean latent and ``t = 0`` is pure noise,
``x_t = t * x1 + (1 - t) * x0`` and the velocity target is ``u_t = x1 - x0``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch


def expand_t_like_x(t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Reshape ``t`` ``[B]`` to broadcast against ``x`` ``[B, ...]``."""
    return t.view(t.size(0), *([1] * len(x[0].size())))


def time_shift(mu: float, sigma: float, t: torch.Tensor) -> torch.Tensor:
    """FLUX/SD3 timestep shift, written for this module's reversed time (t = 1 is clean)."""
    t = 1 - t
    t = math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)
    return 1 - t


def get_lin_function(
    x1: float = 256, y1: float = 0.5, x2: float = 4096, y2: float = 1.15
) -> Callable[[float], float]:
    m = (y2 - y1) / (x2 - x1)
    b = y1 - m * x1
    return lambda x: m * x + b


class ICPlan:
    """Linear coupling plan: ``alpha_t = t``, ``sigma_t = 1 - t``."""

    def compute_alpha_t(self, t: torch.Tensor) -> tuple[torch.Tensor, int]:
        return t, 1

    def compute_sigma_t(self, t: torch.Tensor) -> tuple[torch.Tensor, int]:
        return 1 - t, -1

    def compute_xt(
        self, t: torch.Tensor, x0: torch.Tensor, x1: torch.Tensor
    ) -> torch.Tensor:
        t = expand_t_like_x(t, x1)
        alpha_t, _ = self.compute_alpha_t(t)
        sigma_t, _ = self.compute_sigma_t(t)
        return alpha_t * x1 + sigma_t * x0

    def compute_ut(
        self, t: torch.Tensor, x0: torch.Tensor, x1: torch.Tensor
    ) -> torch.Tensor:
        t = expand_t_like_x(t, x1)
        _, d_alpha_t = self.compute_alpha_t(t)
        _, d_sigma_t = self.compute_sigma_t(t)
        return d_alpha_t * x1 + d_sigma_t * x0

    def plan(
        self, t: torch.Tensor, x0: torch.Tensor, x1: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return t, self.compute_xt(t, x0, x1), self.compute_ut(t, x0, x1)


class Transport:
    """Training-time sampling of ``(t, x0)`` for flow matching on the linear path."""

    def __init__(
        self,
        *,
        train_eps: float,
        sample_eps: float,
        snr_type: str,
        do_shift: bool,
        seq_len: int,
    ) -> None:
        self.path_sampler = ICPlan()
        self.train_eps = train_eps
        self.sample_eps = sample_eps
        self.snr_type = snr_type
        self.do_shift = do_shift
        self.seq_len = seq_len

    def sample(
        self, x1: torch.Tensor, max_t0: float | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draw noise ``x0 ~ N(0, I)`` and ``t`` for the data ``x1`` ``[B, ...]``.

        ``snr_type='lognorm'``: ``t = sigmoid(N(0, 1))``; ``'uniform'``: ``t ~ U(0, 1)``.
        ``max_t0`` raises the lower end of ``t`` (``max_t0=1`` gives clean
        ``t = 1`` inputs for understanding images). With ``do_shift`` the
        timesteps are shifted with ``mu = lin(seq_len)``.
        """
        x0 = torch.randn_like(x1)
        # Velocity prediction on the linear path is stable on the closed interval.
        t0, t1 = 0, 1
        if max_t0 is not None:
            t0 = max_t0

        if self.snr_type.startswith("uniform"):
            assert t0 == 0.0 and t1 == 1.0, "not implemented."
            if "_" in self.snr_type:
                _, t0, t1 = self.snr_type.split("_")
                t0, t1 = float(t0), float(t1)
            t = torch.rand((len(x1),)) * (t1 - t0) + t0
        elif self.snr_type == "lognorm":
            u = torch.normal(mean=0.0, std=1.0, size=(len(x1),))
            t = 1 / (1 + torch.exp(-u)) * (t1 - t0) + t0
        else:
            raise NotImplementedError(f"Not implemented snr_type {self.snr_type}")

        if self.do_shift:
            mu = get_lin_function(y1=0.5, y2=1.15)(self.seq_len)
            t = time_shift(mu, 1.0, t)
        t = t.to(x1[0])
        return t, x0, x1


def create_transport(
    path_type: str = "Linear",
    prediction: str = "velocity",
    snr_type: str = "uniform",
    do_shift: bool = True,
    seq_len: int = 1024,
    train_eps: float | None = None,
    sample_eps: float | None = None,
) -> Transport:
    """Create the transport. Only the linear path with velocity prediction is supported.

    ``seq_len`` fixes the training timestep shift (1024 corresponds to 512x512
    images and is used for every resolution). ``train_eps``/``sample_eps`` are
    accepted for config compatibility and are 0 for this path.
    """
    if path_type != "Linear":
        raise ValueError(f"Only path_type='Linear' is supported, got {path_type!r}.")
    if prediction != "velocity":
        raise ValueError(
            f"Only prediction='velocity' is supported, got {prediction!r}."
        )
    return Transport(
        train_eps=0.0,
        sample_eps=0.0,
        snr_type=snr_type,
        do_shift=do_shift,
        seq_len=seq_len,
    )


def _euler(fn: Callable, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    # Same update and output as torchdiffeq.odeint(method="euler") on this fixed grid.
    xs = [x]
    for t0, t1 in zip(t[:-1], t[1:]):
        x = x + (t1 - t0) * fn(t0, x)
        xs.append(x)
    return torch.stack(xs)


class Sampler:
    """ODE sampler for a velocity-predicting model."""

    def __init__(self, transport: Transport) -> None:
        self.transport = transport

    def sample_ode(
        self,
        *,
        sampling_method: str = "euler",
        num_steps: int = 50,
        atol: float = 1e-6,
        rtol: float = 1e-3,
        time_shifting_factor: float | None = 3.0,
    ) -> Callable[..., torch.Tensor]:
        """Return ``sample(x, model, **model_kwargs) -> trajectory [num_steps, *x.shape]``.

        Integrates from noise (t = 0) to data (t = 1) on
        ``t = linspace(0, 1, num_steps)``, shifted toward the noisy end by
        ``t / (t + s - s * t)`` with ``s = time_shifting_factor``.
        ``model(x, t, **model_kwargs)`` returns the velocity. ``euler`` is built
        in; other methods use ``torchdiffeq`` (``atol``/``rtol`` apply to
        adaptive solvers only).
        """
        t = torch.linspace(0, 1, num_steps)
        if time_shifting_factor:
            t = t / (t + time_shifting_factor - time_shifting_factor * t)

        def sample(
            x: torch.Tensor, model: Callable[..., torch.Tensor], **model_kwargs: Any
        ) -> torch.Tensor:
            x = x.float()
            device = x.device

            def _fn(ti: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
                tt = torch.ones(xi.size(0)).to(device) * ti
                model_output = model(xi, tt, **model_kwargs)
                assert (
                    model_output.shape == xi.shape
                ), "Output shape from ODE solver must match input shape"
                return model_output.float()

            grid = t.to(device)
            if sampling_method == "euler":
                return _euler(_fn, x, grid)
            from torchdiffeq import odeint

            return odeint(
                _fn, x, grid, method=sampling_method, atol=[atol], rtol=[rtol]
            )

        return sample
