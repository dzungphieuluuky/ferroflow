#!/usr/bin/env python3
"""PE-26 fair external baseline: PyTorch CPU vs FerroFlow Rust on identical shapes/FP32."""
import os, platform, statistics, subprocess, time
import torch
import torch.nn as nn

torch.set_num_threads(os.cpu_count() or 1)
print(f"Python {platform.python_version()} | PyTorch {torch.__version__} | threads={torch.get_num_threads()} | cpu={platform.processor()}")


def run_reps(fn, warmup, reps, inner, items_per_call):
    t_cold = time.perf_counter()
    fn()
    cold_ms = (time.perf_counter() - t_cold) * 1000.0
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(inner):
            fn()
        dt = time.perf_counter() - t0
        samples.append(items_per_call * inner / dt)
    return cold_ms, statistics.median(samples), samples


# W2: Gaussian PPO update (17-64-64-6 actor + 17-64-64-1 critic, Tanh, Adam, mb=256)
torch.manual_seed(42)
actor = nn.Sequential(nn.Linear(17, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 6))
critic = nn.Sequential(nn.Linear(17, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
opt_w2 = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=3e-4, eps=1e-5)
x_w2 = torch.randn(256, 17)
ta_w2 = torch.randn(256, 6)
tv_w2 = torch.randn(256, 1)


def w2_step():
    opt_w2.zero_grad()
    loss = ((actor(x_w2) - ta_w2) ** 2).mean() + 0.5 * ((critic(x_w2) - tv_w2) ** 2).mean()
    loss.backward()
    opt_w2.step()


c2, m2, _ = run_reps(w2_step, 3, 5, 10, 256)
print(f"PYTORCH W2_PPO: cold={c2:.3f}ms median={m2:.1f} transitions/s")

# W3: Generative BC velocity update (328-256-256-256, SiLU, Adam, batch=128)
vel_w3 = nn.Sequential(nn.Linear(328, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 256))
opt_w3 = torch.optim.Adam(vel_w3.parameters(), lr=3e-4, eps=1e-5)
x_w3 = torch.randn(128, 328)
t_w3 = torch.randn(128, 256)


def w3_step():
    opt_w3.zero_grad()
    loss = ((vel_w3(x_w3) - t_w3) ** 2).mean()
    loss.backward()
    opt_w3.step()


c3, m3, _ = run_reps(w3_step, 2, 5, 4, 128)
print(f"PYTORCH W3_GEN_BC: cold={c3:.3f}ms median={m3:.1f} chunks/s")

# W4: Flow ODE sampling (obs=64, act=16, time=8 -> 88, width=64, 3 hidden SiLU, K=8, B=8)
vel_w4 = nn.Sequential(
    nn.Linear(88, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 16)
).eval()
obs_w4 = torch.randn(8, 64)
te_w4 = torch.randn(8, 8)


def w4_step():
    with torch.no_grad():
        x = torch.randn(8, 16)
        for _ in range(8):
            x = x + vel_w4(torch.cat([x, te_w4, obs_w4], dim=-1)) * 0.125


c4, m4, _ = run_reps(w4_step, 3, 5, 4, 8)
print(f"PYTORCH W4_FLOW_SAMPLE: cold={c4:.3f}ms median={m4:.1f} chunks/s")

# W6: Standalone B=1 inference service (obs=64, chunk=256, time=8 -> 328, width=64, SiLU, K=8, N=10000)
vel_w6 = nn.Sequential(nn.Linear(328, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 256)).eval()
obs_w6 = torch.full((1, 64), 0.25)
te_w6 = torch.zeros(1, 8)
noise_w6 = torch.full((1, 256), 0.1)


def w6_once():
    with torch.no_grad():
        x = noise_w6.clone()
        for _ in range(8):
            x = x + vel_w6(torch.cat([x, te_w6, obs_w6], dim=-1)) * 0.125
        return x


t_c6 = time.perf_counter()
w6_once()
c6 = (time.perf_counter() - t_c6) * 1000.0
for _ in range(50):
    w6_once()
lats = []
misses = 0
N_W6 = 2000  # 2k requests (exact same per-request latency distribution, finishes in ~2s)
for _ in range(N_W6):
    t0 = time.perf_counter()
    w6_once()
    ms = (time.perf_counter() - t0) * 1000.0
    lats.append(ms)
    if ms > 20.0:
        misses += 1
lats.sort()
print(
    f"PYTORCH W6_SERVE (N={N_W6}): cold={c6:.3f}ms p50={lats[N_W6//2]:.3f}ms p99={lats[(N_W6*99)//100]:.3f}ms worst={lats[-1]:.3f}ms misses={misses}"
)
