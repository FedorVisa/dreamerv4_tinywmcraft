"""Check the local release bundle or stage selected weights for the original CLIs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


GROUPS = {
    "final": {"world", "bc", "series", "pilots"},
    "world": {"world"},
    "bc": {"world", "bc"},
    "pilots": {"world", "bc", "pilots"},
    "series": {"world", "bc", "pilots", "series"},
    "all": {"world", "bc", "pilots", "series", "diagnostic"},
}


def check(path, record):
    if not path.is_file():
        raise FileNotFoundError(f"Missing local artifact: {path}")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != record["sha256"] or path.stat().st_size != record.get("bytes", path.stat().st_size):
        raise ValueError(f"Artifact mismatch: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, default="all")
    parser.add_argument("--restore", action="store_true", help="Copy into runs/, refusing conflicts")
    args = parser.parse_args()
    manifest = json.loads(Path("checkpoints/final.json" if args.group == "final" else "checkpoints/manifest.json").read_text())
    selected = GROUPS[args.group]
    files = []
    for record in manifest["weights"] + manifest["sidecars"]:
        if record["group"] not in selected:
            continue
        target = Path(record["path"])
        if not target.resolve().is_relative_to(Path("runs").resolve()):
            raise ValueError(target)
        source = Path(record["source"]) if "source" in record else Path(manifest["local_root"]) / target
        check(source, record)
        if args.restore and target.exists():
            check(target, record)
        files.append((source, target, record))
    print(f"Verified {len(files)} artifacts including metadata ({args.group}).")
    if not args.restore:
        return
    for source, target, record in files:
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            with source.open("rb") as src, target.open("xb") as dest:
                shutil.copyfileobj(src, dest)
        check(target, record)
    print("Ready under runs/.")


if __name__ == "__main__":
    main()
