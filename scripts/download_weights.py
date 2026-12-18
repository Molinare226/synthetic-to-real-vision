"""Fetch original upstream model weights; verify the published SHA-256 prefix."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import urllib.request
import shutil

ROOT = Path(__file__).resolve().parents[1] / "weights" / "pretrained"
URLS = [
    "https://download.pytorch.org/models/resnet18-f37072fd.pth",
    "https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth",
    "https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth",
]

def get(url):
    path = ROOT / url.rsplit("/", 1)[1]
    if not path.exists():
        temporary = path.with_suffix(".partial")
        with urllib.request.urlopen(url, timeout=180) as response, temporary.open("wb") as target:
            shutil.copyfileobj(response, target, 1024 * 1024)
        temporary.replace(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if not digest.startswith(path.stem.rsplit("-", 1)[1]):
        raise ValueError(f"Bad checksum: {path}")
    print(f"Verified {path.name}: {digest}", flush=True)
    return {"url": url, "filename": path.name, "sha256": digest, "bytes": path.stat().st_size}

if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(get, URLS))
    (ROOT / "sources.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
