"""Offline CPU learning screen. Run after cargo build --release -p ferroflow."""

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import platform
import re
import statistics
import subprocess
import time
from pathlib import Path

BUDGET = {
    "dqn": 51200,
    "ppo": 102400,
    "sac": 20480,
    "td3": 20480,
    "fpo": 102400,
    "fpo++": 102400,
    "qf3": 20480,
    "vrpi": 24000,
}
BINARY = Path("target/release/ferroflow")


def run(folder, algo, seed):
    cmd = [
        str(BINARY),
        "--algo",
        algo,
        "--seed",
        str(seed),
        "--steps",
        str(BUDGET[algo]),
    ]
    if algo in ("ppo", "fpo", "fpo++"):
        cmd += ["--vec-train", "--envs", "8", "--rollout", "128"]
    if algo == "ppo":
        cmd += ["--lr", "0.0005"]
    if algo == "vrpi":
        cmd += ["--save", str(folder / f"deployed-{seed}.bin")]
    start = time.monotonic()
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    wall = time.monotonic() - start
    log = folder / f"{algo}-{seed}.log"
    log.write_text(result.stdout + result.stderr)
    curve = [float(v) for v in re.findall(r"ep_return (\S+)", result.stdout)]
    # Require a complete curve at the requested budget (including rollout rounding).
    steps = re.findall(r"(?:steps |step )(\d+)(?:/\d+)? ep_return", result.stdout)
    if algo == "vrpi":
        # Exclude QF3 warmup and controller windows. Compare only paired deployments.
        match = re.search(
            r"vrpi steps (\d+) heldout before (\S+) after (\S+)", result.stdout
        )
        steps = [match[1]] if match else []
        curve = [float(match[2]), float(match[3])] if match else []
    valid = (
        steps
        and int(steps[-1]) == BUDGET[algo]
        and result.returncode == 0
        and len(curve) >= 2
        and all(map(math.isfinite, curve))
        and not re.search(
            r"\b(nan|inf)\b", result.stdout + result.stderr, re.IGNORECASE
        )
        and (
            algo == "vrpi"
            or result.stdout.strip().endswith(
                f"final avg episodic return: {curve[-1]:.1f}"
            )
        )
    )
    return {
        "seed": seed,
        "command": cmd,
        "wall_s": wall,
        "exit_code": result.returncode,
        "valid": bool(valid),
        "returns": curve if valid else [],
        "log": log.name,
        "sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--algos", nargs="+", choices=list(BUDGET), default=list(BUDGET)
    )
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    folder = Path("artifacts/runs") / f"learning-{time.time_ns()}"
    folder.mkdir(parents=True)
    print(folder, flush=True)
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next(
            (
                line.partition(":")[2].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    manifest = {
        "cpu": cpu,
        "timing": "process wall including startup and logging, no warmup, one run per seed",
        "schema_version": 1,
        "start": time.time(),
        "platform": platform.platform(),
        "rust": subprocess.check_output(["rustc", "-V"], text=True).strip(),
        "head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "binary_sha256": hashlib.sha256(BINARY.read_bytes()).hexdigest(),
        "jobs": args.jobs,
        "profile": os.getenv("FERROFLOW_PROFILE"),
        "groups": {},
    }
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for algo in args.algos:
            futures = [pool.submit(run, folder, algo, s) for s in range(1, 6)]
            rows = [f.result() for f in futures]
            if (
                hashlib.sha256(BINARY.read_bytes()).hexdigest()
                != manifest["binary_sha256"]
            ):
                raise RuntimeError("training binary changed during screen")
            curves = [r["returns"] for r in rows if r["valid"]]
            delta = (
                statistics.median(c[-1] - c[0] for c in curves)
                if len(curves) == 5
                else None
            )
            passed = delta is not None and delta > 0
            manifest["groups"][algo] = {
                "rows": rows,
                "median_change": delta,
                "passed": passed,
            }
            (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
            print(algo, [c[-1] for c in curves], delta, passed, flush=True)
    return int(not all(g["passed"] for g in manifest["groups"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
