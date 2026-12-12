"""Masked training losses. Sensitive reductions accumulate in FP32 or FP64."""

import torch

from ._tensor import actions, promote, scalar, valid_value


def _mask(mask, x):
    if mask is None:
        return None
    if mask.shape != x.shape[:2] or mask.dtype != torch.bool or mask.device != x.device:
        raise ValueError("expected boolean [batch,horizon] mask on the input device")
    return mask.unsqueeze(-1)


def _reduce(x, valid, reduction):
    if reduction == "none":
        return x
    if reduction == "sum":
        return x.sum()
    if reduction not in ("mean", "batch"):
        raise ValueError("expected none, sum, mean or batch")
    dims = (1, 2) if reduction == "batch" else (0, 1, 2)
    if valid is None:
        return x.mean(dim=dims)
    count = valid.sum(dim=dims) * x.shape[-1]
    count = valid_value(count.to(x.dtype), count > 0, "mean over empty mask")
    return x.sum(dim=dims) / count


def masked_reduce(values, mask=None, *, reduction="mean"):
    """Reduce valid scalar elements. 'batch' returns one mean per example."""
    actions(values)
    valid = _mask(mask, values)
    values = promote(values)
    if valid is not None:
        values = torch.where(valid, values, 0.0)
    return _reduce(values, valid, reduction)


def diffusion_loss(prediction, target, mask=None, *, weight=1.0, reduction="mean"):
    """Weighted MSE. The target is detached. Weight is scalar or [B]."""
    actions(prediction, target)
    valid = _mask(mask, prediction)
    err = promote(prediction) - promote(target.detach())
    if valid is not None:
        # Mask before squaring so a padded NaN cannot poison the backward pass.
        err = torch.where(valid, err, 0.0)
    if isinstance(weight, (float, int)) and weight == 1.0:
        return _reduce(err.square(), valid, reduction)
    w = scalar(weight, err)
    w = valid_value(w, (w >= 0) & w.isfinite(), "expected finite nonnegative weight")
    return _reduce(err.square() * w, valid, reduction)


flow_matching_loss = diffusion_loss
consistency_loss = diffusion_loss
