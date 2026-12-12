"""Stage the two release files required by tracel-llvm-bundler for offline CUDA builds."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

VERSION = "23.1.0-4"
URL = f"https://github.com/tracel-ai/tracel-llvm/releases/download/v{VERSION}"


def fetch(name):
    path = Path(f"tracel-llvm-{VERSION}-{name}")
    urlretrieve(f"{URL}/{name}", path)
    return path


checks = json.loads(fetch("linux-x64.checksums.json").read_text(encoding="utf-8-sig"))
archive = fetch("linux-x64.tar.xz")
with archive.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
if digest != checks["archive_sha256"]:
    raise ValueError("LLVM release checksum mismatch")
print(archive, archive.stat().st_size, digest)
