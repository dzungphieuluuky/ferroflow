"""Paired FP32 masked MSE plus output gradient. Run after installing both packages."""

import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import ferroflow as ff
import torch

SHAPES = [
    (1, 16, 7),
    (64, 16, 7),
    (128, 16, 16),
    (256, 16, 14),
    (1024, 32, 14),
    (256, 50, 32),
]
SEED = 42


def measure(shape, backend, repeats, device):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    x = torch.randn(shape, device=device, requires_grad=True)
    target = torch.randn_like(x)
    mask = torch.rand(shape[:2], device=device) > 0.2
    mask[:, 0] = True
    if backend == "rust":
        import ferroflow_lab as lab
        import numpy as np

        a, b, m = x.detach().numpy(), target.numpy(), mask.numpy()
        grad = np.empty_like(a)

        def run():
            return lab.flow_matching_loss_into(a, b, m, grad), grad
    else:
        loss = ff.flow_matching_loss
        if backend == "compiled":
            loss = torch.compile(loss, fullgraph=True)

        def run():
            value = loss(x, target, mask)
            return value, torch.autograd.grad(value, x)[0]

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    for _ in range(6):
        result = run()
    sync()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        result = run()
        sync()
        samples.append((time.perf_counter_ns() - start) / 1000)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_cuda = torch.cuda.max_memory_allocated() if device == "cuda" else None
    with torch.no_grad():
        e = (x.double() - target.double()).masked_fill(~mask[..., None], 0.0)
        n = mask.sum() * shape[-1]
        expected = e.square().sum() / n
        grad_error = (torch.as_tensor(result[1]) - 2 * e / n).abs().max().item()
        error = abs(
            float(result[0].detach() if backend != "rust" else result[0])
            - expected.item()
        )
    median = statistics.median(samples)
    return {
        "shape": shape,
        "backend": backend,
        "latency_us": median,
        "chunks_s": shape[0] * 1e6 / median,
        "peak_process_rss_kib": peak if sys.platform != "darwin" else peak / 1024,
        "cuda_peak_allocated_bytes": peak_cuda,
        "loss_abs_error": error,
        "grad_max_abs_error": grad_error,
        "raw_us": samples,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--repeats", type=int, default=51)
    ap.add_argument("--worker", nargs=2)
    args = ap.parse_args()
    if args.worker:
        idx, backend = args.worker
        print(json.dumps(measure(SHAPES[int(idx)], backend, args.repeats, args.device)))
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    run = Path("artifacts/runs") / f"torch-{time.time_ns()}"
    run.mkdir(parents=True)
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next(
            (
                s.split(":", 1)[1].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            cpu,
        )
    manifest = {
        "seed": SEED,
        "device": args.device,
        "cpu": cpu,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "python": sys.version,
        "torch_threads": 1,
        "warmup": 6,
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "repeats": args.repeats,
        "command": sys.argv,
        "rows": [],
    }
    print(run, flush=True)
    for i in range(len(SHAPES)):
        for backend in (
            ["rust", "eager", "compiled"]
            if args.device == "cpu"
            else ["eager", "compiled"]
        ):
            data = subprocess.check_output(
                [
                    sys.executable,
                    __file__,
                    "--worker",
                    str(i),
                    backend,
                    "--device",
                    args.device,
                    "--repeats",
                    str(args.repeats),
                ],
                text=True,
                env={**os.environ, "OMP_NUM_THREADS": "1"},
            )
            row = json.loads(data)
            manifest["rows"].append(row)
            (run / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            print(
                row["shape"],
                backend,
                round(row["latency_us"], 2),
                row["loss_abs_error"],
                flush=True,
            )


if __name__ == "__main__":
    main()
