"""Validate burn_lab stdout against independent PyTorch FP32 and autograd."""

import argparse
import json
import math
from pathlib import Path

import torch


def reference():
    pred = torch.tensor(
        [[[0.1, -0.4], [0.5, 0.9]], [[0.7, 0.3], [-0.1, 0.2]]],
        dtype=torch.float32,
        requires_grad=True,
    )
    target = torch.tensor(
        [[[0.2, 0.3], [0.6, 0.1]], [[0.9, -0.3], [0.4, 0.6]]],
        dtype=torch.float32,
        requires_grad=True,
    )
    t = torch.tensor([0.25, 0.7])[:, None, None]
    valid = torch.tensor([[True, False], [True, True]])[..., None].expand_as(pred)
    path = torch.lerp(pred, target, t)
    noisy = target * t.sqrt() + pred * (1 - t).sqrt()
    clean = (noisy - pred * (1 - t).sqrt()) / t.sqrt()
    error = (pred - target.detach()).square().masked_fill(~valid, 0)
    loss = (error * torch.tensor([0.5, 1.5])[:, None, None]).sum() / valid.sum()
    per = error.sum((1, 2)) / valid.sum((1, 2))
    ratio = (torch.tensor([0.3, 0.6]) - per).exp()
    adv = torch.tensor([-0.5, 1.2])
    ppo = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
    density = torch.distributions.Normal(pred, 0.8).log_prob(target)
    logp = density.masked_fill(~valid, 0).sum((1, 2))
    joint = torch.tensor([-0.2, -0.1]) + logp
    importance = (joint - torch.tensor([-2.0, -3.0])).exp()
    (loss + ppo + importance.mean() + noisy.mean() + path.mean()).backward()
    return {
        "grad": pred.grad,
        "target_grad": target.grad,
        "path": path,
        "noisy": noisy,
        "clean": clean,
        "loss": loss,
        "per": per,
        "ratio": ratio,
        "ppo": ppo,
        "logp": logp,
        "joint": joint,
        "importance": importance,
    }


def check(path, backend):
    outputs = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith("fixture "):
            _, key, data = line.split(" ", 2)
            if key in outputs:
                raise ValueError(f"duplicate fixture {key}")
            outputs[key] = torch.tensor(json.loads(data))
    expected = reference()
    if outputs.keys() != expected.keys():
        raise ValueError(f"fixture mismatch {outputs.keys() ^ expected.keys()}")
    errors = {}
    for key, ref in expected.items():
        ref = ref.detach().flatten()
        got = outputs[key]
        torch.testing.assert_close(
            got, ref, atol=1e-5 if backend == "cpu" else 1e-4, rtol=0
        )
        errors[key] = (got - ref).abs().max().item()
        if not math.isfinite(errors[key]):
            raise ValueError(key)
    return {
        "device": backend,
        "torch": torch.__version__,
        "errors": errors,
        "max_abs": max(errors.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=["cpu", "wgpu", "cuda"])
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.path, args.backend)))
