---
jupytext:
  formats: md:myst,ipynb
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.8
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Phase 4 GPU Spike

Question: at update batch 512 and up, how fast is GPU backprop on an
RTX PRO 6000, and does that make the PPO update negligible next to the
local Rust std training loop?

Method: torch actor plus critic with the exact Rust shapes
(actor 11-64-64-3, critic 11-64-64-1, tanh hidden). Measure forward only
and forward plus backward plus Adam at batch 64 to 8192. Plus a batched
Pendulum rollout at 8 to 2048 envs with the 64-wide policy.

Local Rust baselines measured before this run (same shapes):
actor forward std loops about 340k to 370k rows/s; candle CPU forward
369,769 rows/s at batch 512, 770,590 at 2048, 2,234,499 at 8192.
Rust training end to end: Pendulum 7,123 steps/s, Hopper 4,892 steps/s,
both update-bound at minibatch 64 (Phase 3, rust/README.md).

Offline by construction: no pip installs, no downloads, no Rust
toolchain assumed. Competition files are only listed.
Results land in /kaggle/working/phase4_results.csv.

```{code-cell}
import os, time, math
import numpy as np
import torch
import torch.nn as nn

dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev)
if dev == "cuda":
    print("gpu:", torch.cuda.get_device_name(0))
print("torch:", torch.__version__)

rows = []
def bench(fn, warmup=10, iters=100):
    for _ in range(warmup):
        fn()
    if dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    if dev == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0

def add(name, ms, extra=""):
    rows.append({"bench": name, "ms_per_call": round(ms, 4),
                 "calls_per_s": round(1000.0 / ms, 1) if ms > 0 else 0, "note": extra})
    print(f"{name:52s} {ms:10.3f} ms  {1000.0/ms:12.0f}/s  {extra}")
```

```{code-cell}
# Attached offline competition data (generalist-gaming-agent). Listing only.
cands = ["/kaggle/input/generalist-gaming-agent", "/kaggle/input/competitions/generalist-gaming-agent"]
if os.path.isdir("/kaggle/input"):
    print("input entries:", sorted(os.listdir("/kaggle/input"))[:30])
root = next((c for c in cands if os.path.isdir(c)), cands[0])
if os.path.isdir(root):
    tops = sorted(os.listdir(root))
    total = 0
    for dirpath, _, files in os.walk(root):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(dirpath, f))
            except OSError:
                pass
    print("competition top-level entries:", tops[:20])
    print("competition total size GB:", round(total / 1e9, 2))
else:
    print("competition input not found at", root)
```

```{code-cell}
# PPO update cost at the minibatch sizes Phase 3 uses (64) and the sizes
# where frameworks start winning (512 and up). Mirrors the Rust
# update_minibatch: actor loss plus critic loss, one Adam step, both nets.
torch.manual_seed(0)
actor = nn.Sequential(nn.Linear(11, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 3)).to(dev)
critic = nn.Sequential(nn.Linear(11, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1)).to(dev)
opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=3e-4)

for bs in [64, 256, 512, 1024, 2048, 4096, 8192]:
    x = torch.randn(bs, 11, device=dev)
    tgt_a = torch.randn(bs, 3, device=dev)
    tgt_v = torch.randn(bs, 1, device=dev)
    iters = min(500, max(20, 20000 // bs))
    def upd():
        loss = ((actor(x) - tgt_a) ** 2).mean() + ((critic(x) - tgt_v) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    add(f"torch update fwd+bwd+adam bs={bs}", bench(upd, warmup=3, iters=iters), f"{bs} samples/call")
    with torch.no_grad():
        add(f"torch actor fwd bs={bs}", bench(lambda: actor(x), warmup=3, iters=iters), f"{bs} rows/call")
```

```{code-cell}
# Compiled forward at the two decision batch sizes, if compile works offline.
try:
    cactor = torch.compile(nn.Sequential(nn.Linear(11, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 3)).to(dev).eval())
    for bs in [512, 2048]:
        x = torch.randn(bs, 11, device=dev)
        with torch.no_grad():
            add(f"torch.compile actor fwd bs={bs}", bench(lambda: cactor(x), warmup=5, iters=200), f"{bs} rows/call")
except Exception as e:
    print("compile failed:", type(e).__name__, str(e)[:200])
```

```{code-cell}
# Batched rollout with the 64-wide policy: act plus analytic Pendulum step,
# all envs in one tensor. This models a vectorized GPU rollout.
def pend_step(state, action):
    th, vel = state[:, 0], state[:, 1]
    u = action.squeeze(-1).clamp(-2.0, 2.0)
    nv = vel + (-14.7 * torch.sin(th) + 3.0 * u) * 0.05
    nt = torch.remainder(th + nv * 0.05 + math.pi, 2 * math.pi) - math.pi
    return torch.stack([nt, nv], dim=-1)

def make_tiny64():
    return nn.Sequential(nn.Linear(2, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1)).to(dev).eval()

tpol = make_tiny64()
for n_envs in [8, 64, 512, 2048]:
    steps = max(200, 200000 // n_envs)
    s = torch.zeros(n_envs, 2, device=dev)
    def run_batched():
        global s
        with torch.no_grad():
            a = 2.0 * torch.tanh(tpol(s))
        s = pend_step(s, a)
        return s
    ms = bench(run_batched, warmup=3, iters=steps)
    add(f"torch batched rollout n={n_envs} (per step, all envs)", ms, f"{ms * 1000.0 / n_envs:.2f} us/env-step")
```

```{code-cell}
# Why torch stands in for candle here: probe the Rust toolchain offline.
import shutil
print("rustc:", shutil.which("rustc"))
print("cargo:", shutil.which("cargo"))
print("note: candle itself is not benched in this kernel. The offline image")
print("has no Rust toolchain, so torch GPU rows are the ceiling proxy for a")
print("future candle CUDA backend at the same shapes and batch sizes.")
```

```{code-cell}
import csv
out = "/kaggle/working/phase4_results.csv" if os.path.isdir("/kaggle/working") else "phase4_results.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["bench", "ms_per_call", "calls_per_s", "note"])
    w.writeheader()
    w.writerows(rows)
print("saved", out, "rows:", len(rows))
```

## Read the Table This Way

- Compare update rows at batch 512 and up against local Rust training
  throughput (Pendulum 7,123 and Hopper 4,892 steps/s end to end).
  Update samples/s on GPU times batch size gives samples processed per
  second in the update phase alone.
- If GPU update throughput at batch 2048 is orders of magnitude above
  local training throughput, the update becomes negligible on GPU and
  rollout plus env stepping is the next bottleneck to attack in Rust.
- If GPU update rows are within a small factor of local throughput,
  stay on the std backend and spend effort on larger CPU update batches
  and a persistent env thread pool instead.
- Actor forward rows cross-check the Phase 2 local spike: candle CPU
  reached parity with std loops at batch 512 and won above it.
