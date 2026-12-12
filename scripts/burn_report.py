"""Validate release burn_lab logs and write a run manifest with parity and medians."""

import argparse
import hashlib
import json
import math
import platform
import random
import re
import statistics
import subprocess
from pathlib import Path

from burn_parity import check

CONFIG = {
    "seed": 42,
    "observation": 64,
    "horizon": 16,
    "actions": 16,
    "hidden": [64, 64],
    "optimizer": "Adam",
    "learning_rate": 0.001,
    "training_batch": 32,
    "updates": 20,
    "sampling_batch": 16,
    "steps": [4, 8, 16, 32],
    "repetitions": 3,
    "block_size": 5,
    "warmup_updates": 5,
    "warmup_samples_per_k": 1,
    "dtype": "float32",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def report(path, device=None):
    result = check(path, device or path.stem)
    rates = {f"w4_chunks_s_{k}": [] for k in CONFIG["steps"]}
    rates["w3_updates_s_32"] = []
    for line in path.read_text().splitlines():
        if line.startswith(("w3_updates_s ", "w4_chunks_s ")):
            metric, size, value = line.split()
            rates[f"{metric}_{size}"].append(float(value))
        elif line.startswith("training_mse "):
            result["mse"] = list(map(float, line.split()[1:]))
        elif line.startswith(("sampler_max_abs ", "trained_export_max_abs ")):
            key, value = line.split()
            result[key] = float(value)
    for key, samples in rates.items():
        if len(samples) != CONFIG["repetitions"] or not all(
            0 < s < math.inf for s in samples
        ):
            raise ValueError(f"incomplete benchmark {path} {key}")
    if not 0 <= result["mse"][1] < result["mse"][0] < math.inf:
        raise ValueError(f"training failure {path}")
    if not 0 <= result["sampler_max_abs"] <= 1e-4:
        raise ValueError(f"sampler mismatch {path}")
    # The initial remote CUDA bundle predates the trained export check.
    if (path.stem != "cuda" or "trained_export_max_abs" in result) and not 0 <= result[
        "trained_export_max_abs"
    ] <= 1e-4:
        raise ValueError(f"FFIF export mismatch {path}")
    checkpoint = path.with_suffix(".ffif")
    if checkpoint.exists():
        result["checkpoint_sha256"] = digest(checkpoint)
    result["medians"] = {
        key: statistics.median(values) for key, values in rates.items()
    }
    result["raw_sha256"] = digest(path)
    return result


def compare(directory):
    """Median of paired ratios, bootstrap complete alternating process pairs."""
    runs = {
        arm: [report(directory / f"{arm}-{i}.txt", "wgpu") for i in range(1, 6)]
        for arm in ("baseline", "autotune")
    }
    rng = random.Random(42)
    summary = {}
    for metric in runs["baseline"][0]["medians"]:
        base, tuned = (
            [r["medians"][metric] for r in runs[k]] for k in ("baseline", "autotune")
        )
        gains = [100 * (b / a - 1) for a, b in zip(base, tuned, strict=True)]
        boot = sorted(
            statistics.median(rng.choices(gains, k=len(gains))) for _ in range(10000)
        )
        summary[metric] = {
            "baseline": statistics.median(base),
            "autotune": statistics.median(tuned),
            "gain_pct": statistics.median(gains),
            "ci95_pct": [boot[250], boot[9749]],
        }
    return {"summary": summary, "runs": runs}


def kernel_times(path):
    times = {}
    for line in path.read_text().splitlines():
        match = re.match(r"\| ([.\d]+)(µs|ns|ms|s)\s+\| (\w+)", line)
        if match:
            value, unit, name = match.groups()
            times[name] = (
                times.get(name, 0.0)
                + float(value) * {"µs": 1, "ns": 0.001, "ms": 1000, "s": 1e6}[unit]
            )
    return times


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    sources = [
        Path("Cargo.lock"),
        Path("crates/gen-burn/Cargo.toml"),
        Path("scripts/burn_parity.py"),
        Path(__file__),
        *sorted(Path("crates/gen-burn").rglob("*.rs")),
        *sorted(Path("crates/ferroflow-runtime/src").rglob("*.rs")),
    ]
    results = {
        device: report(root / f"{device}.txt")
        for device in ("cpu", "wgpu", "cuda")
        if (root / f"{device}.txt").exists()
    }
    if not results:
        raise ValueError("no benchmark logs")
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
    manifest = {
        "cpu": cpu,
        "hardware_notes": (root / "hardware.txt").read_text()
        if (root / "hardware.txt").exists()
        else None,
        "run_id": root.name,
        "config": CONFIG,
        "results": results,
        "platform": platform.platform(),
        "rustc": subprocess.check_output(["rustc", "-Vv"], text=True),
        "config_hash": hashlib.sha256(
            json.dumps(CONFIG, sort_keys=True).encode()
        ).hexdigest(),
        "sources": {
            str(path.relative_to(Path.cwd()) if path.is_absolute() else path): digest(
                path
            )
            for path in sources
        },
    }
    if (root / "pairs").is_dir():
        manifest["paired_wgpu"] = compare(root / "pairs")
        print(json.dumps(manifest["paired_wgpu"]["summary"], indent=2))
    if (root / "cubecl.log").exists():
        manifest["kernel_microseconds"] = kernel_times(root / "cubecl.log")
    for log in root.glob("*.log"):
        if log.stem in results:
            results[log.stem]["runtime_log"] = log.read_text()
    manifest["git_head"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    manifest["dirty"] = bool(subprocess.check_output(["git", "status", "--porcelain"]))
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
