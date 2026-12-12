"""Stochastic path densities and likelihood-free flow policy objectives."""

import math

import torch

from ._tensor import actions, floating, promote, scalar, valid_value
from .objectives import _mask


def transition_log_prob(x, mean, std, mask=None):
    """Diagonal Gaussian log density per batch row for one stochastic step."""
    actions(x, mean)
    valid = _mask(mask, x)
    delta = promote(x) - promote(mean)
    if isinstance(std, torch.Tensor) and std.ndim == 3:
        actions(x, std)
        s = promote(std)
    else:
        s = scalar(std, delta)
    if valid is not None:
        delta = torch.where(valid, delta, 0.0)
        s = torch.where(valid, s, 1.0)
    s = valid_value(s, (s > 0) & s.isfinite(), "expected positive finite std")
    logp = -0.5 * (delta / s).square() - s.log() - 0.5 * math.log(2 * math.pi)
    if valid is not None:
        logp = torch.where(valid, logp, 0.0)
    return logp.sum((1, 2))


def path_log_prob(initial, transitions):
    """Joint density of initial noise and all stochastic steps, never a marginal."""
    floating(initial)
    floating(transitions)
    if (
        transitions.ndim != 2
        or initial.shape != transitions.shape[:1]
        or initial.device != transitions.device
    ):
        raise ValueError("expected initial [B] and transitions [B,K] on one device")
    return promote(initial) + promote(transitions).sum(1)


def _pair(x, y):
    floating(x)
    floating(y)
    if x.ndim != 1 or x.shape != y.shape or x.device != y.device:
        raise ValueError("expected two [B] tensors on the same device")
    return promote(x), promote(y.detach())


def compute_flow_surrogate_ratio(new_loss, old_loss):
    """Matched per-example flow losses. This is a surrogate, not a density ratio."""
    new, old = _pair(new_loss, old_loss)
    ratio = (old - new).exp()
    return valid_value(
        ratio,
        (old >= 0) & (new >= 0) & new.isfinite() & ratio.isfinite(),
        "invalid flow losses or ratio",
    )


def ppo_clip_loss(ratio, advantage, epsilon=0.2, *, reduction="mean"):
    """Minimized clipped objective. Advantages are treated as constants."""
    if not 0 <= epsilon < 1:
        raise ValueError("epsilon must lie in [0,1)")
    r, a = _pair(ratio, advantage)
    r = valid_value(
        r, (r >= 0) & r.isfinite() & a.isfinite(), "invalid ratio or advantage"
    )
    loss = -torch.minimum(r * a, r.clamp(1 - epsilon, 1 + epsilon) * a)
    if reduction == "none":
        return loss
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    raise ValueError("expected none, mean or sum")
