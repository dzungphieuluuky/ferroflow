"""Validate paired health logs and summarize gains. This script never trains."""
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def fields(line):
    return dict(item.split("=", 1) for item in line.split()[1:])


def records(path):
    lines = path.read_text().splitlines()
    if lines[-1] != "DONE 0":
        raise ValueError(f"Incomplete run in {path}")
    for line in lines[:-1]:
        run = json.loads(line)
        if run["code"] != 0:
            raise ValueError(run["args"])
        yield run


def checkpoints(text):
    snapshots = [fields(l) for l in text.splitlines() if l.startswith("PE41_HEALTH ")]
    if not snapshots:
        raise ValueError("No evaluation checkpoints")
    first, last = snapshots[0], snapshots[-1]
    algo, seed = first["algorithm"], int(first["seed"])
    steps = int(last["steps"])
    interval = 1024 if steps == 2048 else steps // 4
    assert [int(r["steps"]) for r in snapshots] == list(range(0, steps + 1, interval))
    assert first["updates"] == "0" and float(first["probe_l2"]) == 0
    previous = -1
    for r in snapshots:
        assert r["algorithm"] == algo and int(r["seed"]) == seed
        assert int(r["episodes"]) == 16 and int(r["updates"]) > previous
        previous = int(r["updates"])
        assert all(math.isfinite(float(x)) for k, x in r.items() if k != "algorithm")
        gain = float(r["eval_return"]) - float(first["eval_return"])
        assert abs(gain - float(r["eval_gain"])) < 2e-6
    assert float(last["probe_l2"]) > 0
    assert f"PE41_HEALTH_DONE algorithm={algo} seed={seed} steps={steps} updates={previous}" in text
    return algo, seed, steps, first["eval_return"], last["eval_return"], previous, ""


def native(text):
    row, = (fields(l) for l in text.splitlines() if l.startswith("NATIVE_HEALTH "))
    gain = float(row["final"]) - float(row["initial"])
    assert math.isfinite(gain) and abs(gain - float(row["gain"])) < 5e-5
    if row["algorithm"] == "vrpi":
        assert row["warmup"] == "8192" and int(row["accepts"]) >= 0
    else:
        assert int(row["updates"]) > 0
    return (row["algorithm"], int(row["seed"]), int(row["steps"]), row["initial"],
            row["final"], row.get("updates", ""), row.get("accepts", ""))


def collect(root):
    for name in ("screen", "long", "a2c", "native", "follow", "deep"):
        for r in records(root / (name + ".log")):
            if r["exe"] == "learning":
                for row in csv.DictReader(r["out"].splitlines()):
                    assert int(row["eval_count"]) == 512 and int(row["updates"]) == 2000
                    assert float(row["final"]) > float(row["initial"])
                    yield ("bandit", row["algorithm"], int(row["seed"]), "",
                           row["initial"], row["final"], row["updates"], "")
            elif r["exe"] == "native_health":
                result = native(r["out"])
                assert r["args"].split() == list(map(str, result[:3]))
                yield ("native", *result)
            else:
                result = checkpoints(r["out"])
                assert r["args"].split()[1:6:2] == list(map(str, result[:3]))
                yield ("burn-cpu", *result)

    for algo in ("rnd", "tqc"):
        for seed in range(11, 21):
            path = root.parent / "pe41-learning-health-t4" / f"exp047-{algo}-seed{seed}-8192.log"
            text = path.read_text()
            assert text.rstrip().endswith(f"EXP047_EXIT algo={algo} seed={seed} status=0")
            result = checkpoints(text)
            assert result[:3] == (algo, seed, 8192)
            yield ("burn-t4", *result)

    with open("docs/pe39-colab-seeds.csv") as f:
        for r in csv.DictReader(f):
            assert r["episode_parity"] == r["update_parity"] == "true"
            yield ("pe39", r["algorithm"], int(r["seed"]), 102400,
                   r["initial"], r["final"], r["updates"], "")


def summarize(rows, output):
    groups = defaultdict(dict)
    for backend, algo, seed, steps, before, after, _, _ in rows:
        group = groups[backend, algo, steps]
        assert seed not in group
        group[seed] = float(after) - float(before)
        assert math.isfinite(group[seed])
    expected = {"pe39": range(201, 211), "bandit": range(1, 6), "native": range(11, 14)}
    for key, values in sorted(groups.items()):
        seeds = expected.get(key[0], range(11, 21))
        if key in (("native", "vrpi", 12288), ("native", "qf3", 20480)):
            seeds = [11]
        assert set(values) == set(seeds), key
        gains = values.values()
        print(*key, f"{sum(v > 0 for v in gains)}/{len(gains)}", round(statistics.median(gains), 6))
    assert len(groups) == 35
    with open("experiments/index.jsonl") as ledger:
        record, = (r for r in map(json.loads, ledger) if r["experiment_id"] == "EXP-047")
    assert record["status"] == "learning_pass_8192_only", "Stale EXP-047 status"
    for algo in ("rnd", "tqc"):
        gains = groups["burn-t4", algo, 8192].values()
        wins = sum(gain > 0 for gain in gains)
        median = round(statistics.median(gains), 6)
        assert wins >= 8 and median > 0
        assert record["observed"]["positive_out_of_ten"][algo] == wins
        assert record["observed"]["median_gain"][algo] == median
    with output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("backend algorithm seed steps initial final updates accepts".split())
        writer.writerows(sorted(rows))


def compare(root, output):
    """Check every reported checkpoint, ignoring elapsed-time diagnostics."""
    pairs = defaultdict(dict)
    for run in records(root / "paired.log"):
        key = (run["exe"], run["args"])
        assert run["name"] not in pairs[key]
        pairs[key][run["name"]] = run
    table = []
    for (exe, args), pair in sorted(pairs.items()):
        burn = exe == "pe41_health"
        reference = "base" if burn else "ref"
        assert set(pair) == {reference, "cand"}
        old, new = pair[reference], pair["cand"]
        marker = "PE41_HEALTH " if burn else "NATIVE_HEALTH "
        result = checkpoints(new["out"]) if burn else native(new["out"])
        expected = args.split()[1:6:2] if burn else args.split()
        assert list(map(str, result[:3])) == expected
        left, right = ([l for l in r["out"].splitlines() if l.startswith(marker)]
                       for r in (old, new))
        assert left and left == right, args
        a, b = old["seconds"], new["seconds"]
        assert a > 0 and b > 0 and math.isfinite(a + b)
        table.append((*result[:3], a, b, a / b))
    assert len(table) == 34
    with output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("algorithm seed steps reference_s candidate_s speedup".split())
        writer.writerows(sorted(table))


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Validation requires Python assertions")
    root, destination = map(Path, sys.argv[1:])
    summarize(list(collect(root)), destination / "pe53-health.csv")
    compare(root, destination / "pe53-speed.csv")
