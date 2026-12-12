"""Validate continuous batching CSVs and bootstrap the mixed-length throughput ratio."""

import argparse
import csv
import hashlib
import json
import math
import platform
import random
import statistics
import subprocess
from pathlib import Path

ENVS = (16, 32, 64, 128, 256)
LENGTHS = (0, 4, 8, 16, 32)
MODES = ("Static", "Continuous")


def expected_keys(modes):
    for n in ENVS:
        for steps in LENGTHS:
            for pair in range(1, 10 if steps == 0 else 4):
                for mode in modes:
                    yield n, steps, pair, mode


def report(path):
    with path.open() as data:
        rows = list(csv.DictReader(data))
    pairs = {}
    pools = {}
    modes = {
        "resident": ("Continuous", "Resident"),
        "resident_step": ("Continuous", "ResidentStep"),
    }.get(path.stem, MODES)
    tolerance = 1e-4 if path.stem != "cpu" else 1e-5
    for row in rows:
        n, steps, pair = (int(row[k]) for k in ("envs", "fixed_steps", "pair"))
        key = (n, steps, pair, row["admission"])
        size = int(row["pool_bytes"])
        if (
            key in pairs
            or int(row["completed"]) != n * 8
            or int(row["row_evals"]) != n * 8 * (steps or 15)
            or not 0 <= float(row["max_abs"]) <= tolerance
            or not 0 < float(row["seconds"]) < math.inf
            or pools.setdefault(n, size) != size
        ):
            raise ValueError(f"invalid measurements {key}")
        pairs[key] = row
    if set(pairs) != set(expected_keys(modes)):
        raise ValueError(f"incomplete or unexpected matrix in {path}")

    def series(n, length, mode, column):
        return [
            float(pairs[n, length, i, mode][column])
            for i in range(1, 4 if length else 10)
        ]

    summary = []
    mixed = []
    for n in ENVS:
        for length in LENGTHS:
            ratios = [
                a / b
                for a, b in zip(
                    series(n, length, modes[0], "seconds"),
                    series(n, length, modes[1], "seconds"),
                    strict=True,
                )
            ]
            if length == 0:
                mixed.append(ratios)
            item = {
                "envs": n,
                "fixed_steps": length,
                "paired_gain_pct": 100 * (statistics.median(ratios) - 1),
            }
            for mode in modes:
                item[mode] = {
                    key: statistics.median(series(n, length, mode, key))
                    for key in ("requests_s", "p99_ms", "ticks")
                }
            summary.append(item)
            if length == 0:
                print(n, item)
    rng = random.Random(42)
    # Resample pairs within each environment count, giving each count equal weight.
    boot = sorted(
        statistics.geometric_mean(
            statistics.median(rng.choices(r, k=len(r))) for r in mixed
        )
        for _ in range(10000)
    )
    gain = 100 * (statistics.geometric_mean(map(statistics.median, mixed)) - 1)
    ci = [100 * (boot[j] - 1) for j in (250, 9749)]
    print(path.stem, "geometric mean gain (%)", gain, "95% CI", ci)
    return {
        "paired_gain_pct": gain,
        "ci95_pct": ci,
        "pool_bytes": pools,
        "max_abs": max(float(r["max_abs"]) for r in rows),
        "measured_completions": sum(int(r["completed"]) for r in rows),
        "matrix": summary,
        "hardware_log": path.with_suffix(".log").read_text()
        if path.with_suffix(".log").exists()
        else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    args = ap.parse_args()
    root = args.directory
    cfg = {
        "obs": 64,
        "horizon": 16,
        "action_dim": 16,
        "width": 64,
        "batch": 16,
        "seed": 42,
        "envs": ENVS,
        "steps": LENGTHS[1:],
        "requests_per_env": 8,
        "mixed_pairs": 9,
        "control_pairs": 3,
        "warmup_pairs": 1,
    }
    if (root / "resident.csv").exists() or (root / "resident_step.csv").exists():
        cfg["resident_capacity"] = 256
        cfg["max_steps_per_dispatch"] = {"Resident": 32, "ResidentStep": 1}
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    src = Path("crates/ferroflow-runtime")
    sources = [
        src / "Cargo.toml",
        src / "examples/continuous.rs",
        *sorted((src / "src").rglob("*.*")),
    ]
    manifest = {
        "run_id": root.name,
        "platform": platform.platform(),
        "cpu_name": cpu,
        "rustc": subprocess.check_output(["rustc", "-Vv"], text=True),
        "config": cfg,
        "config_hash": hashlib.sha256(
            json.dumps(cfg, sort_keys=True).encode()
        ).hexdigest(),
        "source_hashes": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
        },
    }
    backends = ("vulkan", "cpu", "resident", "resident_step")
    for backend in backends:
        path = root / f"{backend}.csv"
        if path.exists():
            manifest[backend] = report(path)
    if not set(backends).intersection(manifest):
        raise SystemExit("no measurements found")
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
