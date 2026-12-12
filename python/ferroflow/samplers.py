"""Functional, differentiable solvers for model(x, t, condition)."""

from typing import NamedTuple

import torch

from ._tensor import actions, promote, scalar, valid_value
from .paths import _alpha


def euler_step(x, velocity, dt):
    actions(x, velocity)
    return x + scalar(dt, x) * velocity


def heun_step(model, x, t, dt, condition=None):
    actions(x)
    times = scalar(t, x).expand_as(x)[:, 0, 0]
    h = scalar(dt, x)
    first = model(x, times, condition)
    predicted = euler_step(x, first, dt)
    second = model(predicted, times + h.expand_as(x)[:, 0, 0], condition)
    actions(x, second)
    return x + (0.5 * h) * (first + second)


def ddim_step(x, noise_prediction, alpha_bar, prev_alpha_bar, *, eta=0.0, noise=None):
    """Reverse VP diffusion. Supply independent noise for eta > 0."""
    actions(x, noise_prediction)
    if not 0 <= eta <= 1 or (eta > 0 and noise is None):
        raise ValueError("eta must lie in [0,1] and stochastic steps require noise")
    state = promote(x)
    a, p = _alpha(alpha_bar, state), _alpha(prev_alpha_bar, state)
    a = valid_value(
        a, (a > 0) & (a < p), "expected 0 < alpha_bar < prev_alpha_bar <= 1"
    )
    variance = eta**2 * ((1 - p) / (1 - a)) * (1 - a / p)
    scale = (p / a).sqrt()
    out = scale * state + (
        (1 - p - variance).clamp_min(0).sqrt() - scale * (1 - a).sqrt()
    ) * promote(noise_prediction)
    if eta > 0:
        actions(x, noise)
        out = out + variance.sqrt() * promote(noise)
    return out.to(x.dtype)


def ddpm_step(x, noise_prediction, alpha_bar, prev_alpha_bar, noise):
    """Posterior (fixed-small) variance."""
    return ddim_step(
        x, noise_prediction, alpha_bar, prev_alpha_bar, eta=1.0, noise=noise
    )


class SamplingDiagnostics(NamedTuple):
    nfe: int
    trace_bytes: int


class SampleOutput(NamedTuple):
    actions: torch.Tensor
    trace: torch.Tensor | None
    diagnostics: SamplingDiagnostics


def solve_ode(
    model, noise, condition=None, *, steps=8, solver="euler", return_trace=False
):
    """Integrate from 0 to 1. Optional trace [B,K+1,H,A] includes the input."""
    actions(noise)
    if steps <= 0 or solver not in ("euler", "heun"):
        raise ValueError("expected positive steps and euler or heun")
    x = noise
    states = [x] if return_trace else None
    for i in range(steps):
        t = x.new_full((x.shape[0],), i / steps)
        if solver == "heun":
            x = heun_step(model, x, t, 1 / steps, condition)
        else:
            x = euler_step(x, model(x, t, condition), 1 / steps)
        if states is not None:
            states.append(x)
    trace = torch.stack(states, dim=1) if states is not None else None
    nfe = steps * (2 if solver == "heun" else 1)
    size = trace.numel() * trace.element_size() if trace is not None else 0
    return SampleOutput(x, trace, SamplingDiagnostics(nfe, size))
