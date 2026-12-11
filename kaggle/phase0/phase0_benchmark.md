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

# Generative-RL Phase 0: where does RL time go?

Question: at which batch sizes is RL overhead-bound (and a Rust fused loop can win big),
and at which sizes is it hardware-bound?

Method: one MLP policy (256x256), four batch sizes, eager vs compiled vs JAX.
Plus: Python-loop single-env stepping vs batched stepping, sync vs no-sync.
Plus: PPO-style update timing (forward, backward, Adam) at batch 2048.

Offline by construction: no pip installs, no downloads. Competition files are only listed.
Results land in /kaggle/working/phase0_results.csv.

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
try:
    import jax
    print("jax:", jax.__version__, "devices:", jax.devices())
except Exception as e:
    jax = None
    print("jax unavailable:", type(e).__name__, str(e)[:120])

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
# MLP policy forward: eager vs compiled, batch sweep. This isolates kernel-launch overhead.
torch.manual_seed(0)
def make_policy():
    return nn.Sequential(nn.Linear(11, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                         nn.Linear(256, 3)).to(dev).eval()
pol = make_policy()
for bs in [1, 16, 256, 4096]:
    x = torch.randn(bs, 11, device=dev)
    with torch.no_grad():
        add(f"torch fwd bs={bs}", bench(lambda: pol(x), iters=200))
try:
    cpol = torch.compile(make_policy())
    for bs in [1, 16, 256, 4096]:
        x = torch.randn(bs, 11, device=dev)
        with torch.no_grad():
            add(f"torch.compile fwd bs={bs}", bench(lambda: cpol(x), warmup=5, iters=200))
except Exception as e:
    print("compile failed:", type(e).__name__, str(e)[:200])

# PPO-style update: forward + backward + Adam step at batch 2048.
opt = torch.optim.Adam(pol.parameters(), lr=3e-4)
x = torch.randn(2048, 11, device=dev)
tgt = torch.randn(2048, 3, device=dev)
def upd():
    loss = ((pol(x) - tgt) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
add("torch update fwd+bwd+adam bs=2048", bench(upd, warmup=5, iters=50))
```

```{code-cell}
# Single-env Python loop vs batched tensor env. The loop rows model classic CleanRL-style stepping.
def pend_step(state, action):
    th, vel = state[:, 0], state[:, 1]
    u = action.squeeze(-1).clamp(-2.0, 2.0)
    nv = vel + (-14.7 * torch.sin(th) + 3.0 * u) * 0.05
    nt = torch.remainder(th + nv * 0.05 + math.pi, 2 * math.pi) - math.pi
    return torch.stack([nt, nv], dim=-1)

def make_tiny():
    return nn.Sequential(nn.Linear(2, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                         nn.Linear(256, 1)).to(dev).eval()

tpol = make_tiny()
def run_loop(n_steps, sync_each):
    s = torch.zeros(1, 2, device=dev)
    for _ in range(n_steps):
        with torch.no_grad():
            a = 2.0 * torch.tanh(tpol(s))
        s = pend_step(s, a)
        if sync_each:
            _ = s.sum().item()
    return s

def run_batched(n_steps, n_envs):
    s = torch.zeros(n_envs, 2, device=dev)
    for _ in range(n_steps):
        with torch.no_grad():
            a = 2.0 * torch.tanh(tpol(s))
        s = pend_step(s, a)
    return s

for sync_each, tag in [(True, "sync-per-step"), (False, "no-sync")]:
    t0 = time.perf_counter()
    run_loop(2000, sync_each)
    if dev == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / 2000 * 1000.0
    add(f"torch 1-env loop {tag} (per step)", ms)
for n_envs in [256, 1024]:
    t0 = time.perf_counter()
    run_batched(2000, n_envs)
    if dev == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / 2000 * 1000.0
    add(f"torch batched env n={n_envs} (per step, all envs)", ms, "divide ms by n for per-env cost")
```

```{code-cell}
# JAX rows, if jax exists in the image. Pure jax.numpy MLP, no flax needed.
if jax is not None:
    import jax.numpy as jnp
    rng = np.random.RandomState(0)
    P = {"w1": jnp.asarray(rng.randn(11, 256).astype("float32") * 0.1),
         "b1": jnp.zeros(256), "w2": jnp.asarray(rng.randn(256, 256).astype("float32") * 0.1),
         "b2": jnp.zeros(256), "w3": jnp.asarray(rng.randn(256, 3).astype("float32") * 0.1),
         "b3": jnp.zeros(3)}
    @jax.jit
    def jpol(p, x):
        h = jax.nn.relu(x @ p["w1"] + p["b1"])
        h = jax.nn.relu(h @ p["w2"] + p["b2"])
        return h @ p["w3"] + p["b3"]
    def jbench(fn, warmup=10, iters=200):
        for _ in range(warmup):
            fn().block_until_ready()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn().block_until_ready()
        return (time.perf_counter() - t0) / iters * 1000.0
    for bs in [1, 16, 256, 4096]:
        x = jnp.asarray(rng.randn(bs, 11).astype("float32"))
        add(f"jax fwd bs={bs}", jbench(lambda: jpol(P, x)))
    @jax.jit
    def jpend(s, u):
        th, vel = s[0], s[1]
        nv = vel + (-14.7 * jnp.sin(th) + 3.0 * jnp.clip(u, -2.0, 2.0)) * 0.05
        nt = jnp.arctan2(jnp.sin(th + nv * 0.05), jnp.cos(th + nv * 0.05))
        return jnp.array([nt, nv])
    def jloop(n_steps):
        s = jnp.zeros(2)
        for _ in range(n_steps):
            s = jpend(s, jnp.asarray(0.0))
            s.block_until_ready()
        return s
    t0 = time.perf_counter(); jloop(2000); ms = (time.perf_counter() - t0) / 2000 * 1000.0
    add("jax 1-env python loop sync-per-step (per step)", ms)
    def jscan_fn(carry, _):
        return jpend(carry, jnp.asarray(0.0)), carry
    t0 = time.perf_counter()
    jax.lax.scan(jscan_fn, jnp.zeros(2), None, length=2000)[0].block_until_ready()
    ms = (time.perf_counter() - t0) / 2000 * 1000.0
    add("jax 1-env lax.scan 2000 steps (per step)", ms)
else:
    print("skipping jax rows")
```

```{code-cell}
import csv
out = "/kaggle/working/phase0_results.csv" if os.path.isdir("/kaggle/working") else "phase0_results.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["bench", "ms_per_call", "calls_per_s", "note"])
    w.writeheader()
    w.writerows(rows)
print("saved", out, "rows:", len(rows))
```

## Read the table this way

- bs=1 rows show launch and dispatch cost. A fused persistent loop attacks exactly this cost.
- bs=4096 rows show hardware throughput. Expect small ratios between frameworks there.
- sync-per-step vs lax.scan shows the cost of Python in the loop at 1 environment.
- Decision rule: build the Rust learner only if bs=1 and bs=16 rows dominate total time
  in your target workload (online fine-tuning, real robots, evaluation).
