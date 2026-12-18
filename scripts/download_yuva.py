"""Download the public CC0 YUVA EB release and verify publisher SHA-256 hashes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "raw" / "yuva_eb"
PAGE = "https://data.mendeley.com/datasets/fnn44p4mj8/1"
API = "https://data.mendeley.com/public-api/datasets/fnn44p4mj8/files?folder_id=root&version=1"
BUNDLE = "https://data.mendeley.com/public-api/zip/fnn44p4mj8/download/1"


def fetch(url: str):
    return urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Referer": PAGE}),
        timeout=90,
    )


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    metadata = DEST / "publisher_files.json"
    if metadata.exists():
        files = json.loads(metadata.read_text(encoding="utf-8"))
    else:
        with fetch(API) as response:
            files = json.load(response)
    if not isinstance(files, list):
        raise ValueError(f"Unexpected public file listing: {files}")
    (DEST / "publisher_files.json").write_text(json.dumps(files, indent=2), encoding="utf-8")
    bundle = DEST / "release.zip"
    if not zipfile.is_zipfile(bundle):
        offset = bundle.stat().st_size if bundle.exists() else 0
        request = urllib.request.Request(BUNDLE, headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={offset}-"})
        with urllib.request.urlopen(request, timeout=180) as response:
            append = response.status == 206 and response.headers.get("Content-Range", "").startswith(f"bytes {offset}-")
            if response.status == 206 and not append:
                raise ValueError("Invalid partial download response")
            print(f"Downloading official bundle; resume={append}, offset={offset}", flush=True)
            with bundle.open("ab" if append else "wb") as stream:
                shutil.copyfileobj(response, stream, 1024 * 1024)
    with zipfile.ZipFile(bundle) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"Corrupt archive member: {bad}")
        for record in files:
            name = record["filename"]
            matches = [item for item in archive.infolist() if Path(item.filename).name == name]
            if len(matches) != 1 or Path(name).name != name:
                raise ValueError(f"Ambiguous or unsafe bundle member: {name}")
            with archive.open(matches[0]) as source, (DEST / name).open("wb") as target:
                shutil.copyfileobj(source, target)
    records = []
    for record in files:
        name = record["filename"]
        if Path(name).name != name:
            raise ValueError("Unsafe filename in dataset listing")
        path = DEST / name
        expected = record["content_details"]["sha256_hash"]
        if not path.exists() or sha256(path) != expected:
            print(f"Downloading {name} ({record['size']:,} bytes)", flush=True)
            temporary = path.with_suffix(path.suffix + ".partial")
            with fetch(record["content_details"]["download_url"]) as response, temporary.open("wb") as stream:
                shutil.copyfileobj(response, stream, 1024 * 1024)
            if sha256(temporary) != expected:
                raise ValueError(f"SHA-256 mismatch: {name}")
            temporary.replace(path)
        print(f"Verified {name}: {expected}", flush=True)
        records.append({"file": name, "sha256": expected, "bytes": path.stat().st_size})
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as archive:
                root = DEST.resolve()
                for item in archive.infolist():
                    target = (DEST / item.filename).resolve()
                    if not target.is_relative_to(root):
                        raise ValueError(f"Unsafe archive member: {item.filename}")
                archive.extractall(DEST)
    manifest = {"source": PAGE, "doi": "10.17632/fnn44p4mj8.1", "version": 1,
                "license": "CC0-1.0", "authors": ["KARTHICK K", "Kavaskar S"], "files": records}
    (DEST / "provenance.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Dataset download complete", flush=True)


if __name__ == "__main__":
    main()
