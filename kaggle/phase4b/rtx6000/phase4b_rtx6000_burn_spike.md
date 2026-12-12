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

Question: What is Burn 0.22 CUDA's **steady-state** forward and update
(fwd+bwd+Adam) throughput on an **NVIDIA RTX PRO 6000** for the FerroFlow
MLP (`11-64-64-3`, 5,123 params) once CubeCL JIT warmup and per-iteration
host syncs are removed?

Method:
- Uses the offline Rust + vendored Burn 0.22 toolchain attached via
  `kernel_sources: ["springlaugh/phase-4b-toolchain-t4"]` (`enable_internet: false`).
- Fixes the two benchmark artifacts from the T4 spike:
  1. Runs 5 warmup iterations + `device.sync()` before starting `Instant::now()`
     at each batch size (excludes CubeCL JIT compile time).
  2. Removes `.to_data()` from inside the timed loop (syncs once at loop end).
- Validates model + optimizer checkpoint round-trip (`weights equal: true`).
- Cleans up build directories before exit so only CSV/stdout remain in output.

```{code-cell}
import os, glob, shutil, subprocess
import torch

print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
print("nvcc:", shutil.which("nvcc"))
assert torch.cuda.is_available(), "CUDA GPU required for RTX PRO 6000 spike"
```

```{code-cell}
# Locate the attached toolchain dataset under /kaggle/input
cands = glob.glob("/kaggle/input/**/manifest.txt", recursive=True)
print("manifest candidates:", cands)
assert cands, "phase-4b-toolchain-t4 dataset/manifest.txt not found under /kaggle/input"
DS_ROOT = os.path.dirname(cands[0])
print("DS_ROOT:", DS_ROOT)
print(open(cands[0]).read())

# Find direct toolchain bin dir so rustc/cargo run without writing to RUSTUP_HOME
tc_bins = glob.glob(os.path.join(DS_ROOT, "rustup", "toolchains", "*", "bin"))
assert tc_bins, f"no toolchain bin dir under {DS_ROOT}/rustup/toolchains"
TC_BIN = tc_bins[0]
print("TC_BIN:", TC_BIN)

env = dict(os.environ)
env["PATH"] = TC_BIN + os.pathsep + env["PATH"]
env["RUSTUP_HOME"] = os.path.join(DS_ROOT, "rustup")
env["CARGO_HOME"] = os.path.join(os.getcwd(), ".cargo")
env["CARGO_NET_OFFLINE"] = "true"
os.makedirs(env["CARGO_HOME"], exist_ok=True)

print("rustc:", subprocess.run(["rustc", "--version"], env=env, capture_output=True, text=True).stdout.strip())
print("cargo:", subprocess.run(["cargo", "--version"], env=env, capture_output=True, text=True).stdout.strip())
```

```{code-cell}
# Stage burn-spike crate in writable /kaggle/working and point vendor to read-only DS_ROOT/vendor
shutil.rmtree("burn-spike", ignore_errors=True)
os.makedirs("burn-spike/src", exist_ok=True)
os.makedirs("burn-spike/.cargo", exist_ok=True)

shutil.copy2(os.path.join(DS_ROOT, "burn-spike", "Cargo.toml"), "burn-spike/Cargo.toml")

vendor_dir = os.path.join(DS_ROOT, "vendor")
with open("burn-spike/.cargo/config.toml", "w") as f:
    f.write(f'[source.crates-io]\nreplace-with = "vendored-sources"\n\n[source.vendored-sources]\ndirectory = "{vendor_dir}"\n')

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
    let device = Device::cuda(0);
    let train_device = device.clone().autodiff();
    let mut model = Mlp::new(&train_device, 0.01).train();
    let valid_model = Mlp::new(&device, 0.01).valid();
    let mut opt = AdamConfig::new().init();
    println!("device-arg: cuda");
    println!("params: {}", model.num_params());

    for bs in [1usize, 64, 512, 2048, 4096, 8192] {
        let warmup = 5usize;
        let reps = std::cmp::min(500, std::cmp::max(100, 200_000 / bs));
        let data: Vec<f32> = (0..bs * 11).map(|i| ((i % 89) as f32) * 0.01 - 0.4).collect();
        let x = Tensor::<2>::from_data(TensorData::new(data.clone(), [bs, 11]), &device);

        // Warmup forward (excludes CubeCL JIT compile)
        for _ in 0..warmup {
            let _y = valid_model.forward(x.clone());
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

        // Warmup update (excludes CubeCL JIT compile for backward + Adam)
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
            last_loss = (d.clone() * d).mean();
            let grads = GradientsParams::from_grads(last_loss.clone().backward(), &model);
            model = opt.step(3e-4, model, grads);
        }
        let _ = train_device.sync();
        let upd_s = t1.elapsed().as_secs_f64();
        let upd_sink = last_loss.to_data().as_slice::<f32>().unwrap()[0];

        let rows = (bs * reps) as f64;
        let fwd_ms = fwd_s / reps as f64 * 1000.0;
        let upd_ms = upd_s / reps as f64 * 1000.0;
        println!(
            "bs={:5} fwd {:10.0} rows/s ({:.3} ms) | update {:10.0} rows/s ({:.3} ms) (sink {:.2}/{:.2})",
            bs, rows / fwd_s, fwd_ms, rows / upd_s, upd_ms, fwd_sink, upd_sink
        );
        println!(
            "CSV,cuda,{},{:.0},{:.4},{:.0},{:.4}",
            bs, rows / fwd_s, fwd_ms, rows / upd_s, upd_ms
        );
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
with open("burn-spike/src/main.rs", "w") as f:
    f.write(MAIN_RS)
print("staged burn-spike crate")
```

```{code-cell}
r = subprocess.run(["cargo", "build", "--release", "--offline"], cwd="burn-spike", env=env, capture_output=True, text=True)
print(r.stdout[-2000:])
print(r.stderr[-4000:])
print("build exit:", r.returncode)
assert r.returncode == 0, "offline cargo build failed"
```

```{code-cell}
import csv

r = subprocess.run(["./target/release/burn-spike"], cwd="burn-spike", env=env, capture_output=True, text=True)
print(r.stdout)
print(r.stderr[-2000:])
print("run exit:", r.returncode)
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
print("saved phase4b_rtx6000_results.csv rows:", len(rows))
assert r.returncode == 0 and rows and "checkpoint roundtrip weights equal: true" in r.stdout
```

```{code-cell}
# Clean build artifacts so kernel output stays tiny
for p in ["burn-spike", ".cargo"]:
    shutil.rmtree(p, ignore_errors=True)
print("remaining top-level:", sorted(os.listdir(".")))
```
