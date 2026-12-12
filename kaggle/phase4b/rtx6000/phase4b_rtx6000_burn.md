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

# Phase 4b RTX PRO 6000 Burn Spike (Offline, Steady-State)

Question: What is Burn 0.22.1's true steady-state CUDA throughput on an
NVIDIA RTX PRO 6000 (excluding CubeCL JIT warmup and per-step host sync)
compared against Phase 4 PyTorch (`11.88M` update rows/s at `bs=8192`)?

Method:
- Offline kernel (`enable_internet: false`) attaching the vendored Rust +
  Burn 0.22.1 toolchain from `springlaugh/phase-4b-toolchain-t4`.
- Same MLP shape (`11-64-64-3`, 5,123 params) and Adam update.
- Fixes two artifacts from the initial T4 spike:
  1. Runs a warmup loop + `device.sync()` before `Instant::now()` per batch size.
  2. Removes per-iteration `.to_data()` host sync from the timed loop (syncs once after `reps`).
- Verifies model + optimizer checkpoint round-trip and cleans up build dirs.

```{code-cell}
import glob, os, shutil, subprocess
import torch

print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
print("nvcc:", shutil.which("nvcc"))
print("/kaggle/input entries:", sorted(os.listdir("/kaggle/input")) if os.path.isdir("/kaggle/input") else "missing")
```

```{code-cell}
# Locate the packaged dataset/ from springlaugh/phase-4b-toolchain-t4
ds_candidates = glob.glob("/kaggle/input/**/dataset/manifest.txt", recursive=True)
assert ds_candidates, "Could not find dataset/manifest.txt in /kaggle/input"
DS_DIR = os.path.dirname(ds_candidates[0])
print("Found toolchain dataset at:", DS_DIR)
print(open(os.path.join(DS_DIR, "manifest.txt")).read())

tc_bins = glob.glob(os.path.join(DS_DIR, "rustup", "toolchains", "*", "bin"))
assert tc_bins, "No toolchain bin dir found"
TC_BIN = tc_bins[0]
print("Using toolchain bin:", TC_BIN)

env = dict(os.environ)
env["CARGO_HOME"] = "/tmp/cargo-home"
env["CARGO_NET_OFFLINE"] = "true"
env["CARGO_TARGET_DIR"] = "/tmp/burn-target"
env["PATH"] = TC_BIN + os.pathsep + os.path.join(DS_DIR, "cargo-bin") + os.pathsep + env["PATH"]
os.makedirs(env["CARGO_HOME"], exist_ok=True)

for tool in ("rustc", "cargo"):
    r = subprocess.run([tool, "--version"], env=env, capture_output=True, text=True)
    print(tool, "->", r.stdout.strip(), r.stderr.strip())
    assert r.returncode == 0
```

```{code-cell}
# Set up offline crate in /tmp/burn-spike pointing to read-only vendored crates
WORK = "/tmp/burn-spike"
shutil.rmtree(WORK, ignore_errors=True)
os.makedirs(os.path.join(WORK, "src"), exist_ok=True)
os.makedirs(os.path.join(WORK, ".cargo"), exist_ok=True)

shutil.copy2(os.path.join(DS_DIR, "burn-spike", "Cargo.toml"), os.path.join(WORK, "Cargo.toml"))
orig_cfg = open(os.path.join(DS_DIR, "burn-spike", ".cargo", "config.toml")).read()
vendor_abs = os.path.join(DS_DIR, "vendor")
cfg_fixed = orig_cfg.replace('directory = "../vendor"', f'directory = "{vendor_abs}"')
with open(os.path.join(WORK, ".cargo", "config.toml"), "w") as f:
    f.write(cfg_fixed)

MAIN_RS = r"""
use burn::module::Module;
use burn::nn::{Initializer, Linear, LinearConfig};
use burn::optim::{AdamConfig, GradientsParams};
use burn::prelude::*;
use std::time::Instant;

#[derive(Module, Debug)]
struct Mlp {
    l1: Linear,
    l2: Linear,
    l3: Linear,
}

impl Mlp {
    fn new(device: &Device, last_std: f64) -> Self {
        let s1 = (2.0f64 / 11.0).sqrt();
        let s2 = (2.0f64 / 64.0).sqrt();
        Self {
            l1: LinearConfig::new(11, 64).with_initializer(Initializer::Normal { mean: 0.0, std: s1 }).init(device),
            l2: LinearConfig::new(64, 64).with_initializer(Initializer::Normal { mean: 0.0, std: s2 }).init(device),
            l3: LinearConfig::new(64, 3).with_initializer(Initializer::Normal { mean: 0.0, std: last_std }).init(device),
        }
    }
    fn forward(&self, x: Tensor::<2>) -> Tensor::<2> {
        self.l3.forward(self.l2.forward(self.l1.forward(x).tanh()).tanh())
    }
}

fn main() {
    let arg = std::env::args().nth(1).unwrap_or_else(|| "cuda".to_string());
    let device = match arg.as_str() {
        "cuda" => Device::cuda(0),
        _ => Device::cpu(),
    };
    println!("device-arg: {}", arg);
    let train_device = device.clone().autodiff();
    let mut model = Mlp::new(&train_device, 0.01).train();
    let valid_model = Mlp::new(&device, 0.01).valid();
    let mut opt = AdamConfig::new().init();
    println!("params: {}", model.num_params());

    for bs in [1usize, 64, 256, 512, 1024, 2048, 4096, 8192] {
        let warmup = 10usize;
        let reps = std::cmp::min(1000, std::cmp::max(50, 200_000 / bs));
        let data: Vec<f32> = (0..bs * 11).map(|i| ((i % 89) as f32) * 0.01 - 0.4).collect();
        let x = Tensor::<2>::from_data(TensorData::new(data.clone(), [bs, 11]), &device);

        // Warmup forward (excludes CubeCL JIT compile)
        for _ in 0..warmup {
            let _ = valid_model.forward(x.clone());
        }
        let _ = device.sync();

        let t0 = Instant::now();
        let mut last_y = valid_model.forward(x.clone());
        for _ in 1..reps {
            last_y = valid_model.forward(x.clone());
        }
        let _ = device.sync();
        let fwd_s = t0.elapsed().as_secs_f64();
        let fwd_sink = last_y.sum().to_data().as_slice::<f32>().unwrap()[0];

        let xt = Tensor::<2>::from_data(TensorData::new(data, [bs, 11]), &train_device);
        let tgt = Tensor::<2>::zeros([bs, 3], &train_device);

        // Warmup update (excludes CubeCL JIT compile)
        for _ in 0..warmup {
            let d = model.forward(xt.clone()) - tgt.clone();
            let loss = (d.clone() * d).mean();
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = opt.step(3e-4, model, grads);
        }
        let _ = train_device.sync();

        let t1 = Instant::now();
        let mut last_loss = Tensor::<1>::zeros([1], &train_device);
        for _ in 0..reps {
            let d = model.forward(xt.clone()) - tgt.clone();
            let loss = (d.clone() * d).mean();
            last_loss = loss.clone();
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = opt.step(3e-4, model, grads);
        }
        let _ = train_device.sync();
        let upd_s = t1.elapsed().as_secs_f64();
        let upd_sink = last_loss.to_data().as_slice::<f32>().unwrap()[0];

        let rows = (bs * reps) as f64;
        let fwd_ms = fwd_s / reps as f64 * 1000.0;
        let upd_ms = upd_s / reps as f64 * 1000.0;
        println!(
            "bs={:5} fwd {:10.0} rows/s ({:.4} ms) | update {:10.0} rows/s ({:.4} ms) [sinks {:.2},{:.4}]",
            bs, rows / fwd_s, fwd_ms, rows / upd_s, upd_ms, fwd_sink, upd_sink
        );
        println!("CSV,{},{},{:.0},{:.4},{:.0},{:.4}", arg, bs, rows / fwd_s, fwd_ms, rows / upd_s, upd_ms);
    }

    let path = "/tmp/burn-spike-model.bin";
    let opath = "/tmp/burn-spike-opt.bin";
    model.clone().save_file(path).expect("save model");
    opt.save(opath).expect("save optimizer");
    let mut model2 = Mlp::new(&train_device, 0.01).train();
    model2 = model2.load_file(path);
    let _opt2 = AdamConfig::new().init().load(opath).expect("load optimizer");
    let w1 = <Tensor<2> as Clone>::clone(&model.l1.weight).into_data().as_slice::<f32>().unwrap().to_vec();
    let w2 = <Tensor<2> as Clone>::clone(&model2.l1.weight).into_data().as_slice::<f32>().unwrap().to_vec();
    println!("checkpoint roundtrip weights equal: {}", w1 == w2);
}
"""
with open(os.path.join(WORK, "src", "main.rs"), "w") as f:
    f.write(MAIN_RS)
print("prepared offline crate in", WORK)
```

```{code-cell}
r = subprocess.run(["cargo", "build", "--release", "--offline"], cwd=WORK, env=env, capture_output=True, text=True)
print(r.stdout[-2500:])
print(r.stderr[-4000:])
print("build exit:", r.returncode)
assert r.returncode == 0, "offline cargo build failed"
```

```{code-cell}
import csv

bin_path = os.path.join(env["CARGO_TARGET_DIR"], "release", "burn-spike")
r = subprocess.run([bin_path, "cuda"], cwd=WORK, env=env, capture_output=True, text=True)
print(r.stdout)
print(r.stderr[-2000:])
print("run exit:", r.returncode)
assert r.returncode == 0, "burn-spike run failed"
assert "checkpoint roundtrip weights equal: true" in r.stdout, "checkpoint check failed"

with open("burn-spike-stdout.txt", "w") as f:
    f.write(r.stdout)

rows = []
for line in r.stdout.splitlines():
    if line.startswith("CSV,"):
        p = line.split(",")
        rows.append({
            "device": p[1],
            "bs": int(p[2]),
            "fwd_rows_s": float(p[3]),
            "fwd_ms": float(p[4]),
            "update_rows_s": float(p[5]),
            "update_ms": float(p[6]),
        })

with open("phase4b_rtx6000_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["device", "bs", "fwd_rows_s", "fwd_ms", "update_rows_s", "update_ms"])
    w.writeheader()
    w.writerows(rows)
print("saved phase4b_rtx6000_results.csv, rows:", len(rows))
```
