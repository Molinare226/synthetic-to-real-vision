"""Package only the fixed real validation photos for remote crop benchmarking."""
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    records = json.loads((ROOT / "data/processed/manifest.json").read_text(encoding="utf-8"))["records"]
    chosen = [row for row in records if row["split"] == "val"]
    if len(chosen) != 19:
        raise ValueError(f"Expected 19 validation records, got {len(chosen)}")
    output = ROOT / "artifacts/paddle_detection_val.tar.gz"
    metadata = []
    with tarfile.open(output, "w:gz") as archive:
        for row in chosen:
            image = ROOT / row["path"]
            name = f"val_full/{row['id']}{image.suffix.lower()}"
            archive.add(image, arcname=name, recursive=False)
            metadata.append({"id": row["id"], "image": name, "box": row["box"], "reading": row["reading"]})
        raw = json.dumps(metadata, indent=2).encode("utf-8")
        item = tarfile.TarInfo("val_full/metadata.json")
        item.size = len(raw)
        archive.addfile(item, io.BytesIO(raw))
    print({"photos": len(chosen), "archive": str(output), "bytes": output.stat().st_size})


if __name__ == "__main__":
    main()
