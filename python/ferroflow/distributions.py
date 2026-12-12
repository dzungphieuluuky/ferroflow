"""Replay via explicit tensors or a device-local generator."""

import torch

from ._tensor import floating


def sample_noise(like, *, generator=None, distribution=None):
    """Draw Gaussian noise or call distribution(like, generator=...)."""
    floating(like)
    if distribution is None:
        return torch.randn(
            like.shape, device=like.device, dtype=like.dtype, generator=generator
        )
    z = distribution(like, generator=generator)
    if (z.shape, z.dtype, z.device) != (like.shape, like.dtype, like.device):
        raise ValueError("custom noise must match the reference")
    return z


def sample_timesteps(
    batch,
    distribution="uniform",
    *,
    device=None,
    dtype=torch.float32,
    generator=None,
    alpha=1.0,
    beta=1.0,
    mean=0.0,
    std=1.0,
    masses=None,
    return_weights=False,
):
    """Sample [B]. Importance proposals target uniform time and require weights."""
    if batch < 1 or not dtype.is_floating_point:
        raise ValueError("expected positive batch and floating dtype")
    work = torch.float64 if dtype == torch.float64 else torch.float32
    kw = {"device": device, "dtype": work, "generator": generator}
    weights = None
    if distribution == "uniform":
        t = torch.rand(batch, **kw)
    elif distribution == "logit_normal":
        if not std > 0:
            raise ValueError("std must be positive")
        t = (torch.randn(batch, **kw) * std + mean).sigmoid()
    elif distribution == "beta":
        if not (alpha > 0 and beta > 0):
            raise ValueError("beta concentrations must be positive")
        # Torch's Beta.sample does not take a generator. Use independent gamma draws.
        a = torch.full((batch,), alpha, dtype=work, device=device)
        x = torch._standard_gamma(a, generator=generator)
        y = torch._standard_gamma(torch.full_like(a, beta), generator=generator)
        t = x / (x + y)
    elif distribution == "importance":
        if not return_weights or masses is None:
            raise ValueError("importance requires masses and return_weights=True")
        floating(masses)
        u = torch.rand(batch, **kw)
        if masses.ndim != 1 or masses.device != u.device:
            raise ValueError("expected one mass per bin on the sampling device")
        p = masses.detach().to(work)
        if (
            p.device.type == "cpu"
            and not torch.compiler.is_compiling()
            and not ((p > 0) & p.isfinite()).all()
        ):
            raise ValueError("masses must be finite and positive")
        i = torch.multinomial(p, batch, replacement=True, generator=generator)
        t = (i + u) / p.numel()
        weights = p.sum() / (p.numel() * p[i])
    else:
        raise ValueError("unknown time distribution")
    t = t.to(dtype)
    if return_weights:
        return t, torch.ones_like(t) if weights is None else weights.to(dtype)
    return t
