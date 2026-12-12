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

# Phase 4b Toolchain T4

Question: does Burn run the FerroFlow MLP shapes natively on CPU and on
NVIDIA CUDA from one binary, and how do forward and update rows/s compare
with the local std baselines (actor forward about 340k to 370k rows/s;
candle CPU 369,769 rows/s at batch 512 and 2,234,499 at batch 8192)?

Method: this notebook writes a single-file Rust crate (MLP 11-64-64-3,
forward bench plus forward/backward/Adam update bench at batch
1, 64, 512, 2048, 8192, plus a model and optimizer checkpoint
round-trip), builds it with cargo features cpu and cuda, and runs it on
this T4 GPU. Then it vendors all crates, proves a from-scratch offline
rebuild, and packages rustup plus vendored sources plus the crate into
a dataset/ directory for reuse on RTX PRO 6000 kernels with internet
off. Download dataset/ from this kernel output and upload it as a
private Kaggle dataset.

Exception to the offline rule: internet is on in kernel metadata,
used only for rustup and crates.io. No pip installs.
Results land in phase4_results.csv in the working directory.

```{code-cell}
import os, shutil, subprocess
import torch

print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("burn device this kernel:", DEVICE)
print("nvcc:", shutil.which("nvcc"))
```

```{code-cell}
os.makedirs("burn-spike/src", exist_ok=True)
CARGO_TOML = r"""
[package]
name = "burn-spike"
version = "0.0.0"
edition = "2021"

[dependencies]
burn = { version = "0.22", features = ["cpu", "cuda"] }

[profile.release]
opt-level = 3
"""
with open("burn-spike/Cargo.toml", "w") as f:
    f.write(CARGO_TOML)

MAIN_RS_1 = r"""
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
    let arg = std::env::args().nth(1).unwrap_or_else(|| "cpu".to_string());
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
    for bs in [1usize, 64, 512, 2048, 8192] {
        let reps = std::cmp::min(500, std::cmp::max(20, 20000 / bs));
        let data: Vec<f32> = (0..bs * 11).map(|i| ((i % 89) as f32) * 0.01 - 0.4).collect();
        let x = Tensor::<2>::from_data(TensorData::new(data, [bs, 11]), &device);
        let t0 = Instant::now();
        let mut sink = 0.0f32;
        for _ in 0..reps {
            let y = valid_model.forward(x.clone());
            sink += y.clone().sum().to_data().as_slice::<f32>().unwrap()[0];
        }
        let _ = device.sync();
        let fwd_s = t0.elapsed().as_secs_f64();
        let xt = Tensor::<2>::from_data(TensorData::new((0..bs * 11).map(|i| ((i % 89) as f32) * 0.01 - 0.4).collect::<Vec<f32>>(), [bs, 11]), &train_device);
        let tgt = Tensor::<2>::zeros([bs, 3], &train_device);
        let t1 = Instant::now();
        for _ in 0..reps {
            let d = model.forward(xt.clone()) - tgt.clone();
            let loss = (d.clone() * d).mean();
            sink += loss.clone().to_data().as_slice::<f32>().unwrap()[0];
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = opt.step(3e-4, model, grads);
        }
        let _ = train_device.sync();
        let upd_s = t1.elapsed().as_secs_f64();
        let rows = (bs * reps) as f64;
        println!("bs={:5} fwd {:10.0} rows/s | update {:10.0} rows/s (sink {:.2})", bs, rows / fwd_s, rows / upd_s, sink);
        println!("CSV,{},{},{:.0},{:.0}", arg, bs, rows / fwd_s, rows / upd_s);
    }
"""
with open("burn-spike/src/main.rs", "w") as f:
    f.write(MAIN_RS_1)
print("wrote Cargo.toml and main.rs part 1")
```

```{code-cell}
MAIN_RS_2 = r"""
    let path = "/tmp/burn-spike-model.bin";
    let opath = "/tmp/burn-spike-opt.bin";
    model.clone().save_file(path).expect("save model");
    opt.save(opath).expect("save optimizer");
    let mut model2 = Mlp::new(&train_device, 0.01).train();
    model2 = model2.load_file(path);
    let opt2 = AdamConfig::new().init().load(opath).expect("load optimizer");
    let _ = opt2;
    let w1 = <Tensor<2> as Clone>::clone(&model.l1.weight).into_data().as_slice::<f32>().unwrap().to_vec();
    let w2 = <Tensor<2> as Clone>::clone(&model2.l1.weight).into_data().as_slice::<f32>().unwrap().to_vec();
    println!("checkpoint roundtrip weights equal: {}", w1 == w2);
}
"""
with open("burn-spike/src/main.rs", "a") as f:
    f.write(MAIN_RS_2)
print("appended main.rs part 2")
```

```{code-cell}
env = dict(os.environ)
env["CARGO_HOME"] = os.path.join(os.getcwd(), ".cargo")
env["RUSTUP_HOME"] = os.path.join(os.getcwd(), ".rustup")
env["PATH"] = os.path.join(env["CARGO_HOME"], "bin") + os.pathsep + env["PATH"]
if not shutil.which("cargo", path=env["PATH"]):
    print("installing rustup (minimal profile)...")
    r = subprocess.run("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal", shell=True, env=env, capture_output=True, text=True)
    print(r.stdout[-1500:])
    print(r.stderr[-1500:])
    print("rustup exit:", r.returncode)
print("cargo:", shutil.which("cargo", path=env["PATH"]))
```

```{code-cell}
r = subprocess.run(["cargo", "build", "--release"], cwd="burn-spike", env=env, capture_output=True, text=True)
print(r.stdout[-3000:])
print(r.stderr[-6000:])
print("build exit:", r.returncode)
if r.returncode != 0:
    raise RuntimeError("cargo build failed, see log above")
```

```{code-cell}
r = subprocess.run(["./target/release/burn-spike", DEVICE], cwd="burn-spike", env=env, capture_output=True, text=True)
print(r.stdout)
print(r.stderr[-2000:])
print("run exit:", r.returncode)
with open("burn-spike-stdout.txt", "w") as f:
    f.write(r.stdout)
rows = []
for line in r.stdout.splitlines():
    if line.startswith("CSV,"):
        parts = line.split(",")
        rows.append({"device": parts[1], "bs": int(parts[2]), "fwd_rows_s": float(parts[3]), "update_rows_s": float(parts[4])})
import csv
with open("phase4_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["device", "bs", "fwd_rows_s", "update_rows_s"])
    w.writeheader()
    w.writerows(rows)
print("rows:", len(rows))
if r.returncode != 0 or not rows:
    raise RuntimeError("burn spike run failed")
```

## Read the Table This Way

- Same binary, two kernels: CPU rows come from the CPU kernel, CUDA rows
  from the GPU kernel. Compare forward and update rows/s per batch size.
- Local std baselines: actor forward about 340k to 370k rows/s at all
  batch sizes; candle CPU forward 369,769 at batch 512, 770,590 at 2048,
  2,234,499 at batch 8192.
- The checkpoint line must print true. That validates the model record
  and optimizer record round-trip used by the Burn port checkpoint.

## Package the Toolchain Dataset

```{code-cell}
def run(cmd, cwd=None, extra_env=None):
    e = dict(env)
    if extra_env:
        e.update(extra_env)
    print("+", " ".join(cmd))
    r = subprocess.run(cmd, cwd=cwd, env=e, capture_output=True, text=True)
    print(r.stdout[-2500:])
    print(r.stderr[-2500:])
    print("exit:", r.returncode)
    return r

r = run(["cargo", "vendor", "vendor"], cwd="burn-spike")
assert r.returncode == 0, "cargo vendor failed"
idx = r.stdout.find("[source.crates-io]")
assert idx != -1, "vendor config snippet not found"
vendor_cfg = r.stdout[idx:]
print("vendor config head:")
print(vendor_cfg[:600])
```

```{code-cell}
os.makedirs("burn-spike/.cargo", exist_ok=True)
with open("burn-spike/.cargo/config.toml", "w") as f:
    f.write(vendor_cfg)
env_off = {"CARGO_NET_OFFLINE": "true", "CARGO_TARGET_DIR": os.path.join(os.getcwd(), "burn-spike-target-offline")}
r = run(["cargo", "build", "--release", "--offline"], cwd="burn-spike", extra_env=env_off)
assert r.returncode == 0, "offline rebuild failed"
r = subprocess.run(["./burn-spike-target-offline/release/burn-spike", DEVICE], capture_output=True, text=True)
print(r.stdout[-3000:])
print("offline run exit:", r.returncode)
assert r.returncode == 0 and "checkpoint roundtrip weights equal: true" in r.stdout, "offline run check failed"
```

```{code-cell}
ds = "dataset"
shutil.rmtree(ds, ignore_errors=True)
os.makedirs(ds)
shutil.copytree(os.path.join(env["RUSTUP_HOME"], "toolchains"), os.path.join(ds, "rustup", "toolchains"))
settings_src = os.path.join(env["RUSTUP_HOME"], "settings.toml")
if os.path.exists(settings_src):
    shutil.copy2(settings_src, os.path.join(ds, "rustup", "settings.toml"))
shutil.copytree(os.path.join(env["CARGO_HOME"], "bin"), os.path.join(ds, "cargo-bin"))
shutil.copytree("burn-spike/vendor", os.path.join(ds, "vendor"))
os.makedirs(os.path.join(ds, "burn-spike", ".cargo"))
os.makedirs(os.path.join(ds, "burn-spike", "src"))
shutil.copy2("burn-spike/Cargo.toml", os.path.join(ds, "burn-spike", "Cargo.toml"))
shutil.copy2("burn-spike/src/main.rs", os.path.join(ds, "burn-spike", "src", "main.rs"))
cfg = vendor_cfg.replace('directory = "vendor"', 'directory = "../vendor"')
with open(os.path.join(ds, "burn-spike", ".cargo", "config.toml"), "w") as f:
    f.write(cfg)
ver = subprocess.run(["rustc", "--version"], env=env, capture_output=True, text=True).stdout.strip()
lines = ["ferroflow-toolchain dataset", "rustc: " + ver, "device: " + DEVICE]
for name in ["rustup", "cargo-bin", "vendor", "burn-spike"]:
    out = subprocess.run(["du", "-sh", os.path.join(ds, name)], capture_output=True, text=True).stdout.strip()
    lines.append(out)
with open(os.path.join(ds, "manifest.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
```

```{code-cell}
for p in ["burn-spike", "burn-spike-target-offline", ".rustup", ".cargo"]:
    shutil.rmtree(p, ignore_errors=True)
r = subprocess.run(["du", "-sh", "dataset"], capture_output=True, text=True)
print(r.stdout)
print("remaining top-level:", sorted(os.listdir(".")))
```
