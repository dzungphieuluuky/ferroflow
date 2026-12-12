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

# FerroFlow Gate C GPU Benchmarks on RTX PRO 6000 (Offline)

Benchmarks Gate C synthetic workload proxies using the
offline vendored Rust + Burn 0.22.1 CUDA toolchain attached from
`springlaugh/phase-4b-toolchain-t4` (no internet):

- **W2 (`PE-14`, `EXP-004`):** PPO-shaped MLP update (fwd+bwd+Adam) at `bs = 64..8192`.
- **W3 (`PE-16`, `EXP-006`):** Generative BC velocity net update (`obs=64, act=16, H=16 -> chunk=256, width=256`) at `B = 32, 128, 256`.
- **W4 (`PE-02`/`PE-23`):** Fixed-input velocity evaluations (`K=8`, `H=16`, `width=256`) at `B = 1, 8, 64, 256` (reports chunks/s and NFE).
- Proper CubeCL JIT warmup before `Instant::now()` and single `device.sync()` after `reps` (no per-step `.to_data()` sync).
- Model and optimizer serialization with first-layer weight comparison.

```{code-cell}
import os, shutil, subprocess
import torch

print("torch:", torch.__version__, "cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
print("nvcc:", shutil.which("nvcc"))
print("/kaggle/input:", sorted(os.listdir("/kaggle/input")) if os.path.isdir("/kaggle/input") else "missing")
```

```{code-cell}
import tempfile
from pathlib import Path

# Avoid recursively scanning the vendored crate tree or the competition files.
datasets = list(Path("/kaggle/input/notebooks/springlaugh").glob("phase-4b-toolchain-t4/dataset/manifest.txt"))
assert len(datasets) == 1, "Expected the attached phase-4b-toolchain-t4 dataset"
dataset = datasets[0].parent
DS_DIR = str(dataset)
print("Toolchain dataset:", dataset, flush=True)
print(datasets[0].read_text())

# Kaggle input files may lack executable bits. Keep rustc's relative sysroot
# layout, including shared libraries and the bundled linker helpers.
sources = list((dataset / "rustup/toolchains").glob("*/bin/rustc"))
assert len(sources) == 1, "Expected one Rust toolchain"
source = sources[0].parent.parent
stage = Path(tempfile.mkdtemp(prefix="gate-c-", dir="/tmp"))
toolchain = stage / "toolchain"
for folder in ("bin", "lib"):
    shutil.copytree(source / folder, toolchain / folder, copy_function=shutil.copyfile)
for bindir in [toolchain / "bin", *(toolchain / "lib/rustlib").glob("*/bin")]:
    for binary in bindir.rglob("*"):
        if binary.is_file():
            binary.chmod(0o755)

env = dict(os.environ)
env["CARGO_HOME"] = str(stage / "cargo-home")
env["CARGO_NET_OFFLINE"] = "true"
env["CARGO_TARGET_DIR"] = str(stage / "target")
env["PATH"] = str(toolchain / "bin") + os.pathsep + env["PATH"]
env["RUSTC"] = str(toolchain / "bin/rustc")
for name in ("rustc", "cargo"):
    binary = toolchain / "bin" / name
    print(subprocess.check_output([binary, "--version"], env=env, text=True).strip(), flush=True)
```

```{code-cell}
# Cargo vendor does not include the LLVM archive fetched by the CUDA build script.
# The CPU helper prefetches it. The bundler still verifies the cached checksum.
llvm_source = Path("/kaggle/input/notebooks/dzung271828/ferroflow-llvm-cache")
env["HOME"] = str(stage)
llvm_cache = stage / ".cache/tracel"
llvm_cache.mkdir(parents=True)
for suffix in ("checksums.json", "tar.xz"):
    name = f"tracel-llvm-23.1.0-4-linux-x64.{suffix}"
    shutil.copyfile(llvm_source / name, llvm_cache / name)
env["TRACEL_LLVM_BUNDLER_SKIP_CHECKSUM_DOWNLOAD"] = "1"

WORK = str(stage / "bench")
os.makedirs(os.path.join(WORK, "src"), exist_ok=True)
os.makedirs(os.path.join(WORK, ".cargo"), exist_ok=True)

shutil.copy2(os.path.join(DS_DIR, "burn-spike", "Cargo.toml"), os.path.join(WORK, "Cargo.toml"))
orig_cfg = open(os.path.join(DS_DIR, "burn-spike", ".cargo", "config.toml")).read()
vendor_abs = os.path.join(DS_DIR, "vendor")
with open(os.path.join(WORK, ".cargo", "config.toml"), "w") as f:
    f.write(orig_cfg.replace('directory = "../vendor"', f'directory = "{vendor_abs}"'))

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
    fn new(device: &Device, in_d: usize, hid: usize, out_d: usize, last_std: f64) -> Self {
        let s1 = (2.0f64 / in_d.max(hid) as f64).sqrt();
        let s2 = (2.0f64 / hid as f64).sqrt();
        Self {
            l1: LinearConfig::new(in_d, hid).with_initializer(Initializer::Normal { mean: 0.0, std: s1 }).init(device),
            l2: LinearConfig::new(hid, hid).with_initializer(Initializer::Normal { mean: 0.0, std: s2 }).init(device),
            l3: LinearConfig::new(hid, out_d).with_initializer(Initializer::Normal { mean: 0.0, std: last_std }).init(device),
        }
    }
    fn forward(&self, x: Tensor::<2>) -> Tensor::<2> {
        self.l3.forward(self.l2.forward(self.l1.forward(x).tanh()).tanh())
    }
}

fn bench_mlp_update(tag: &str, device: &Device, in_d: usize, hid: usize, out_d: usize, batches: &[usize]) {
    let tdev = device.clone().autodiff();
    let mut model = Mlp::new(&tdev, in_d, hid, out_d, 0.01).train();
    let valid = Mlp::new(device, in_d, hid, out_d, 0.01).valid();
    let mut opt = AdamConfig::new().init();
    println!("=== {} ({}-{}-{}-{}, params={}) ===", tag, in_d, hid, hid, out_d, model.num_params());

    for &bs in batches {
        let warmup = 10usize;
        let reps = std::cmp::min(500, std::cmp::max(30, 100_000 / bs));
        let data: Vec<f32> = (0..bs * in_d).map(|i| ((i % 89) as f32) * 0.01 - 0.4).collect();
        let x = Tensor::<2>::from_data(TensorData::new(data.clone(), [bs, in_d]), device);

        for _ in 0..warmup { let _ = valid.forward(x.clone()); }
        device.sync().expect("CUDA sync");
        let t0 = Instant::now();
        let mut last_y = valid.forward(x.clone());
        for _ in 1..reps { last_y = valid.forward(x.clone()); }
        device.sync().expect("CUDA sync");
        let fwd_s = t0.elapsed().as_secs_f64();
        let _ = last_y.sum().to_data();

        let xt = Tensor::<2>::from_data(TensorData::new(data, [bs, in_d]), &tdev);
        let tgt = Tensor::<2>::zeros([bs, out_d], &tdev);
        for _ in 0..warmup {
            let d = model.forward(xt.clone()) - tgt.clone();
            let loss = (d.clone() * d).mean();
            let g = GradientsParams::from_grads(loss.backward(), &model);
            model = opt.step(3e-4, model, g);
        }
        tdev.sync().expect("training sync");
        let t1 = Instant::now();
        let mut last_l = Tensor::<1>::zeros([1], &tdev);
        for _ in 0..reps {
            let d = model.forward(xt.clone()) - tgt.clone();
            let loss = (d.clone() * d).mean();
            last_l = loss.clone();
            let g = GradientsParams::from_grads(loss.backward(), &model);
            model = opt.step(3e-4, model, g);
        }
        tdev.sync().expect("training sync");
        let upd_s = t1.elapsed().as_secs_f64();
        let _ = last_l.to_data();

        let rows = (bs * reps) as f64;
        let f_ms = fwd_s / reps as f64 * 1000.0;
        let u_ms = upd_s / reps as f64 * 1000.0;
        println!("{} bs={:5} fwd {:10.0}/s ({:.4}ms) | upd {:10.0}/s ({:.4}ms)", tag, bs, rows / fwd_s, f_ms, rows / upd_s, u_ms);
        println!("CSV,{},{},{:.0},{:.4},{:.0},{:.4}", tag, bs, rows / fwd_s, f_ms, rows / upd_s, u_ms);
    }
}

fn bench_w4_sampling(device: &Device, batches: &[usize], k_steps: usize) {
    // W4: obs=64, act=16, H=16 -> chunk=256, time=8 -> in_d = 328, width = 256, out_d = 256
    let (in_d, hid, cd) = (328usize, 256usize, 256usize);
    let vel = Mlp::new(device, in_d, hid, cd, 0.01).valid();
    println!("=== W4_FLOW_SAMPLE (in={}, hid={}, chunk={}, K={}) ===", in_d, hid, cd, k_steps);
    let dt = 1.0f32 / k_steps as f32;
    for &bs in batches {
        let warmup = 5usize;
        let reps = std::cmp::min(200, std::cmp::max(20, 20_000 / bs));
        let cond: Vec<f32> = (0..bs * in_d).map(|i| ((i % 73) as f32) * 0.01 - 0.3).collect();
        let inp = Tensor::<2>::from_data(TensorData::new(cond, [bs, in_d]), device);
        let run_k = || {
            let mut acc = Tensor::<2>::zeros([bs, cd], device);
            for _ in 0..k_steps {
                acc = acc + vel.forward(inp.clone()) * dt;
            }
            acc
        };
        for _ in 0..warmup { let _ = run_k(); }
        device.sync().expect("CUDA sync");
        let t0 = Instant::now();
        let mut last = run_k();
        for _ in 1..reps { last = run_k(); }
        device.sync().expect("CUDA sync");
        let secs = t0.elapsed().as_secs_f64();
        let _ = last.sum().to_data();
        let chunks_s = (bs * reps) as f64 / secs;
        let ms = secs / reps as f64 * 1000.0;
        println!("W4 bs={:4} K={} chunks/s {:10.0} ({:.4}ms/batch)", bs, k_steps, chunks_s, ms);
        println!("CSV,W4_K{},{},{:.0},{:.4},0,0", k_steps, bs, chunks_s, ms);
    }
}

fn main() {
    let device = Device::cuda(0);
    // W2: PPO Hopper/HalfCheetah actor/critic shapes
    bench_mlp_update("W2_PPO", &device, 17, 64, 6, &[64, 256, 512, 1024, 2048, 4096, 8192]);
    // W3: Generative BC velocity update (obs=64, chunk=256, time=8 -> 328, width=256)
    bench_mlp_update("W3_GEN_BC", &device, 328, 256, 256, &[32, 128, 256]);
    // W4: Fixed-input velocity evaluations (K=8)
    bench_w4_sampling(&device, &[1, 8, 64, 256], 8);

    // Checkpoint roundtrip
    let tdev = device.clone().autodiff();
    let model = Mlp::new(&tdev, 11, 64, 3, 0.01).train();
    let opt = AdamConfig::new().init();
    model.clone().save_file("/tmp/m.bin").expect("save model");
    opt.save("/tmp/o.bin").expect("save opt");
    let model2 = Mlp::new(&tdev, 11, 64, 3, 0.01).train().load_file("/tmp/m.bin");
    let _opt2 = AdamConfig::new().init().load("/tmp/o.bin").expect("load opt");
    let w1 = <Tensor<2> as Clone>::clone(&model.l1.weight).into_data().as_slice::<f32>().unwrap().to_vec();
    let w2 = <Tensor<2> as Clone>::clone(&model2.l1.weight).into_data().as_slice::<f32>().unwrap().to_vec();
    println!("checkpoint roundtrip weights equal: {}", w1 == w2);
}
"""
with open(os.path.join(WORK, "src", "main.rs"), "w") as f:
    f.write(MAIN_RS)
```

```{code-cell}
r = subprocess.run([str(toolchain / "bin/cargo"), "build", "--release", "--offline"], cwd=WORK, env=env, capture_output=True, text=True)
print(r.stdout[-2000:])
print(r.stderr[-12000:])
print("build exit:", r.returncode)
assert r.returncode == 0, "offline build failed"
```

```{code-cell}
import csv

bin_path = os.path.join(env["CARGO_TARGET_DIR"], "release", "burn-spike")
r = subprocess.run([bin_path], cwd=WORK, env=env, capture_output=True, text=True)
print(r.stdout)
print(r.stderr[-2000:])
assert r.returncode == 0 and "checkpoint roundtrip weights equal: true" in r.stdout

with open("gate_c_rtx6000_stdout.txt", "w") as f:
    f.write(r.stdout)

rows = []
for line in r.stdout.splitlines():
    if line.startswith("CSV,"):
        p = line.split(",")
        rows.append({
            "workload": p[1], "batch": int(p[2]),
            "fwd_or_chunks_s": float(p[3]), "fwd_ms": float(p[4]),
            "upd_rows_s": float(p[5]), "upd_ms": float(p[6]),
        })
assert len(rows) == 14, f"Expected 14 benchmark rows, got {len(rows)}"
with open("gate_c_rtx6000_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["workload", "batch", "fwd_or_chunks_s", "fwd_ms", "upd_rows_s", "upd_ms"])
    w.writeheader()
    w.writerows(rows)
print("saved gate_c_rtx6000_results.csv, rows:", len(rows))
```
