"""Build a private offline CUDA benchmark bundle in a fresh directory. No upload."""

import json
import sys
from pathlib import Path

# Whitelist only sources needed for the benchmark. Omit other backend dependencies
# from offline manifests since the attached Cargo vendor tree is CUDA-only.
FILES = [
    "gen-burn/src/lib.rs",
    "gen-burn/src/policy.rs",
    "gen-burn/examples/burn_lab.rs",
    "ferroflow-runtime/src/lib.rs",
    "ferroflow-runtime/src/batching.rs",
]
BOOTSTRAP = r"""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import torch

assert torch.cuda.is_available()
print(torch.cuda.get_device_name(0), torch.__version__, flush=True)
root = Path("/kaggle/input")
def mount(owner, slug):
    for path in (root / slug, root / "notebooks" / owner / slug):
        if path.is_dir():
            return path
    raise FileNotFoundError(slug)

dataset = mount("springlaugh", "phase-4b-toolchain-t4") / "dataset"
llvm = mount("dzung271828", "ferroflow-llvm-cache")
stage = Path(tempfile.mkdtemp(dir="/tmp"))
rustc, = (dataset / "rustup/toolchains").glob("*/bin/rustc")
toolchain = stage / "toolchain"
for name in ("bin", "lib"):
    shutil.copytree(rustc.parent.parent / name, toolchain / name, copy_function=shutil.copyfile)
for folder in [toolchain / "bin", *(toolchain / "lib/rustlib").glob("*/bin")]:
    for binary in folder.rglob("*"):
        if binary.is_file():
            binary.chmod(0o755)

cache = stage / ".cache/tracel"
cache.mkdir(parents=True)
for suffix in ("checksums.json", "tar.xz"):
    name = "tracel-llvm-23.1.0-4-linux-x64." + suffix
    shutil.copyfile(llvm / name, cache / name)
env = dict(os.environ, HOME=str(stage), CARGO_HOME=str(stage / "cargo"),
           PATH=str(toolchain / "bin") + os.pathsep + os.environ["PATH"],
           TRACEL_LLVM_BUNDLER_SKIP_CHECKSUM_DOWNLOAD="1")
files[".cargo/config.toml"] = (dataset / "burn-spike/.cargo/config.toml").read_text().replace(
    'directory = "../vendor"', f'directory = "{dataset / "vendor"}"')
for name, contents in files.items():
    path = stage / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents)
subprocess.run(["cargo", "build", "--offline", "--release", "-j", "4",
                "-p", "gen-burn", "--example", "burn_lab", "--features", "cuda"],
               env=env, cwd=stage, check=True)
shutil.copyfile(stage / "Cargo.lock", "burn-cuda.lock")
with open("cuda.txt", "w") as out:
    subprocess.run([stage / "target/release/examples/burn_lab", "cuda", "bench"],
                   stdout=out, env=env, check=True)
print(Path("cuda.txt").read_text())
subprocess.run(["python", stage / "burn_parity.py", "cuda", "cuda.txt"], check=True)
"""


def build(out):
    files = {p: (Path("crates") / p).read_text() for p in FILES}
    files["burn_parity.py"] = Path("scripts/burn_parity.py").read_text()
    files["Cargo.toml"] = (
        '[workspace]\nresolver="2"\nmembers=["gen-burn","ferroflow-runtime"]\n'
    )
    files["ferroflow-runtime/Cargo.toml"] = (
        '[package]\nname="ferroflow-runtime"\nversion="0.0.1"\nedition="2021"\n'
        "[features]\ngpu=[]\ndiffusion=[]\n"
    )
    manifest = Path("crates/gen-burn/Cargo.toml").read_text()
    files["gen-burn/Cargo.toml"] = manifest.replace(
        'version = "=0.22.0"', 'version = "0.22"'
    )
    bundle = "files = " + repr(files) + "\n" + BOOTSTRAP
    compile(bundle, "burn_cuda.py", "exec")
    out.mkdir(parents=True, exist_ok=False)
    (out / "burn_cuda.py").write_text(bundle)
    meta = {
        "id": "dzung271828/ferroflow-burn-resident-lab",
        "title": "FerroFlow Burn Resident Lab",
        "code_file": "burn_cuda.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_internet": "false",
        "machine_shape": "NvidiaRtxPro6000",
        "competition_sources": ["generalist-gaming-agent"],
        "kernel_sources": [
            "springlaugh/phase-4b-toolchain-t4",
            "dzung271828/ferroflow-llvm-cache",
        ],
        "dataset_sources": [],
        "model_sources": [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    build(Path(sys.argv[1]))
