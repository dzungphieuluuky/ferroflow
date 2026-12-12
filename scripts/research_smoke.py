"""Reproduce paired CPU sampling timings and six conditional bandit training runs."""
import csv
import hashlib
import json
import os
import platform
import random
import statistics
import subprocess
import time
from pathlib import Path


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    run = root / "artifacts" / "runs" / f"research-{time.time_ns()}"
    run.mkdir(parents=True)
    config = root / "benchmarks/workloads/w4.toml"
    manifest = dict(
        run_id=run.name,
        sha=command("git", "rev-parse", "HEAD"),
        dirty=bool(command("git", "status", "--porcelain")),
        rustc=command("rustc", "-Vv"),
        cpu=next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                  if s.startswith("model name")), platform.processor()) if Path("/proc/cpuinfo").exists() else platform.processor(),
        platform=platform.platform(),
        rustflags=os.getenv("RUSTFLAGS", ""),
        config=config.read_text(),
        config_hash=hashlib.sha256(config.read_bytes()).hexdigest(),
        seed=42, pairs=21, batches_per_pair_per_arm=32,
        train_seeds=list(range(1, 6)), updates=2000, eval_episodes=512,
        objective="conditional bandit negative squared error",
        commands=[],
    )
    sources = sorted(Path("crates").glob("gen-*/**/*.rs")) + [
        Path("rust/src") / name for name in ("gen_policy.rs", "mlp.rs", "env.rs")
    ]
    manifest["source_hashes"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    for name in ("learning", "w4"):
        cmd = ["cargo", "run", "--quiet", "--locked", "--release", "-p", "gen-reference", "--example", name]
        manifest["commands"].append(cmd)
        with (run / f"{name}.csv").open("w") as out, (run / f"{name}.log").open("w") as log:
            subprocess.run(cmd, stdout=out, stderr=log, check=True)
    with (run / "w4.csv").open() as src:
        pairs = list(csv.DictReader(src))
    baseline = [float(p["baseline_chunks_s"]) for p in pairs]
    candidate = [float(p["candidate_chunks_s"]) for p in pairs]
    changes = [(b / a - 1) * 100 for a, b in zip(baseline, candidate)]
    rng = random.Random(42)
    boot = sorted(statistics.median(rng.choices(changes, k=len(pairs))) for _ in range(10000))
    with (run / "learning.csv").open() as src:
        scores = list(csv.DictReader(src))
    learning = {}
    for algo in sorted({p["algorithm"] for p in scores}):
        learning[algo] = [statistics.median(float(p[k]) for p in scores if p["algorithm"] == algo)
                          for k in ("initial", "final")]
    manifest["results"] = dict(
        baseline_median=statistics.median(baseline), candidate_median=statistics.median(candidate),
        paired_median_percent=statistics.median(changes), ci95_percent=[boot[250], boot[9749]],
        parity=(run / "w4.log").read_text().strip(), learning_medians=learning,
    )
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(run)
    print(json.dumps(manifest["results"], indent=2))


if __name__ == "__main__":
    main()
