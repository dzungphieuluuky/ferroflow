"""Shared flow-policy parts: velocity net, Euler sampler, per-draw CFM loss.

Conventions: flow time t=0 is pure noise, t=1 is the action.
Sampled actions live in clamped flow space. x_t = lerp(eps, action, t).
"""

import numpy as np
import torch
import torch.nn as nn

from .nets import layer_init


class VelocityNet(nn.Module):
    """Velocity field v(x_t, t, obs). Zero-init output gives identity-noise start."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int, time_dim: int = 8):
        super().__init__()
        self.time_dim = time_dim
        self.net = nn.Sequential(
            layer_init(nn.Linear(obs_dim + act_dim + time_dim, hidden_dim)),
            nn.SiLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.SiLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.SiLU(),
            layer_init(nn.Linear(hidden_dim, act_dim), std=0.0),
        )

    def time_features(self, t):
        freqs = torch.exp(torch.arange(0, self.time_dim, 2, device=t.device) * -np.log(10000.0) / self.time_dim)
        args = t.float().unsqueeze(-1) * freqs * 2 * np.pi
        return torch.cat([args.sin(), args.cos()], dim=-1)

    def forward(self, x_t, t, obs):
        return self.net(torch.cat([x_t, self.time_features(t), obs], dim=-1))


def euler_sample(velocity, obs, act_dim, steps):
    """Sample actions by Euler integration from noise. Output clamped to [-1, 1]."""
    with torch.no_grad():
        x = torch.randn(obs.shape[0], act_dim, device=obs.device)
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((obs.shape[0],), i * dt, device=obs.device)
            x = x + velocity(x, t, obs) * dt
        return x.clamp(-1.0, 1.0)


def sample_t_beta(shape, beta, device):
    """Beta(1, beta) flow times in (0, 1) via the upstream inverse CDF, mirrored to our convention."""
    u = torch.rand(shape, device=device)
    t_up = 0.005 + 0.99 * (1.0 - (1.0 - u) ** (1.0 / beta))
    return 1.0 - t_up


def cfm_loss_per_draw(velocity, actions, obs, t_draw, eps_draw, huber_delta=0.0, reduction="sqrt"):
    """CFM loss per (action, draw) pair -> [B, M]. t_draw is [B, M], eps_draw is [B, M, A]."""
    b, m, a_dim = eps_draw.shape
    act = actions.unsqueeze(1).expand(b, m, a_dim)
    x_t = torch.lerp(eps_draw, act, t_draw.unsqueeze(-1))
    obs_flat = obs.unsqueeze(1).expand(b, m, obs.shape[-1]).reshape(b * m, obs.shape[-1])
    diff = velocity(x_t.reshape(b * m, a_dim), t_draw.reshape(b * m), obs_flat)
    diff = diff - (act - eps_draw).reshape(b * m, a_dim)
    if huber_delta > 0:
        abs_d = diff.abs()
        sq = torch.where(abs_d > huber_delta, 2.0 * huber_delta * abs_d - huber_delta * huber_delta, diff.square())
    else:
        sq = diff.square()
    sq = sq.reshape(b, m, a_dim)
    if reduction == "mean":
        return sq.mean(dim=-1)
    if reduction == "sum":
        return sq.sum(dim=-1)
    return sq.sum(dim=-1) / np.sqrt(a_dim)


def clamp_ste(x, lo=None, hi=None):
    """Clamp with identity gradient (straight-through estimator)."""
    clamped = x.clamp(min=lo, max=hi)
    return x + (clamped - x).detach()
