"""Fetch the two source archives, check fingerprints, or recover diagnostic inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np


def read(name):
    return json.loads(Path(name).read_text(encoding="utf-8"))


def check(data):
    for name, spec in read("configs/dataset.json").items():
        path = data / name
        with zipfile.ZipFile(path) as archive:
            crc = {Path(x.filename).stem: f"{x.CRC:08x}" for x in archive.infolist()}
        if path.stat().st_size != spec["size_bytes"] or crc != spec["array_crc32"]:
            raise ValueError(f"Archive fingerprint mismatch: {path}")
        if name == "train.npz":
            with np.load(path) as z:
                if hashlib.sha256(str(z["meta"]).encode()).hexdigest() != spec["meta_sha256"]:
                    raise ValueError("Training metadata mismatch")
        else:
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != spec["sha256"]:
                    raise ValueError("Evaluation archive mismatch")
        print("Verified", path)


def monitors(data):
    out = Path("runs/tokenizers-common-eval-seed20261207")
    out.mkdir(parents=True, exist_ok=True)
    with np.load(data / "eval.npz") as z:
        frames = z["play_frames"]
    for name, spec in read("configs/tokenizer/monitor.json").items():
        clips, times = np.array(spec["positions"]).T
        batch = frames[clips, times]
        if hashlib.sha256(batch.tobytes()).hexdigest() != spec["frames_sha256"]:
            raise ValueError(f"Monitor mismatch: {name}")
        np.savez_compressed(out / f"{name}-sample.npz", frames=batch)


def inventory(data):
    from dreamerv4.data.diamond_data import SLOTS, read_exact

    with np.load(data / "eval.npz") as z:
        slots = z["hud_tpl"][SLOTS].reshape(len(SLOTS), 10, 147)
    with np.load(data / "train.npz") as z:
        hud, _ = read_exact(z["frames"], slots)
        arrays = dict(hud=hud, slots=slots, starts=z["starts"], actions=z["actions"],
                      boundary=z["dones"] | z["truncated"])
    for key, digest in read("configs/sampling/inventory.json").items():
        if hashlib.sha256(arrays[key].tobytes()).hexdigest() != digest:
            raise ValueError(f"Inventory mismatch: {key}")
    dest = Path("runs/inventory/labels.npz")
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dest, **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--monitors", action="store_true")
    parser.add_argument("--inventory", action="store_true")
    args = parser.parse_args()
    data = Path("data")
    if args.download:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id="maharishiva/tinywmcraft-v3", repo_type="dataset",
                          local_dir=data, allow_patterns=["train.npz", "eval.npz"])
    check(data)
    if args.monitors:
        monitors(data)
    if args.inventory:
        inventory(data)


if __name__ == "__main__":
    main()
