"""Common validation and broadcasting, with no host reads from GPU tensors."""

import torch


def floating(x):
    if not x.is_floating_point() or x.numel() == 0:
        raise ValueError("expected a nonempty floating tensor")


def actions(x, *others):
    floating(x)
    if x.ndim != 3:
        raise ValueError("expected [batch, horizon, action]")
    for y in others:
        if y.shape != x.shape or y.device != x.device or y.dtype != x.dtype:
            raise ValueError("action tensors must match in shape, dtype and device")


def promote(x):
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def scalar(value, x):
    """Scalar or [B] to scalar or [B,1,...,1]."""
    if isinstance(value, (int, float)):
        return x.new_tensor(value)
    floating(value)
    if value.device != x.device:
        raise ValueError("coefficient is on a different device")
    if value.ndim == 0:
        return value.to(x.dtype)
    if value.shape != (x.shape[0],):
        raise ValueError("expected a scalar or [batch] coefficient")
    return value.to(x.dtype).reshape(-1, *([1] * (x.ndim - 1)))


def valid_value(x, valid, message):
    """Raise in eager CPU mode. Keep invalid lanes visible in graphs and on devices."""
    if x.device.type == "cpu" and not torch.compiler.is_compiling():
        if not valid.all():
            raise ValueError(message)
        return x
    return torch.where(valid, x, float("nan"))
