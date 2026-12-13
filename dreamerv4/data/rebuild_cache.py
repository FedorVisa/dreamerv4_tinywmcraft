"""Recreate the recorded full raw cache from the frozen release model, without training."""
import json
from pathlib import Path
import tempfile

import numpy as np

from dreamerv4.world_model import train
from dreamerv4.data.cache_latents import channel_statistics, file_hash
from dreamerv4.world_model.train_original_ft_full import merge_streams


def main():
    model = Path("runs/original-ft-full-seed0/model.npz")
    data = Path("data/train.npz")
    output = model.parent / "latent-cache"
    if output.exists():
        raise FileExistsError(output)
    reference = Path("configs/world_model/cache.json")
    spec = json.loads(reference.read_text())
    meta = train.load_meta(model)
    if file_hash(reference) != meta["cache_manifest_sha256"] or meta["split"] != spec["split"]:
        raise ValueError("Expected the archived full250 model")
    split, train_ids, val_ids = train.load_split(data, train.DEFAULT_SPLIT, 250)
    if split != spec["source_split"]:
        raise ValueError("Source split mismatch")
    tok = train.load_model(model).tok
    original = [np.asarray(v[...]).copy() for v in (tok.mean, tok.std)]
    # Only the in-memory encoder copy is changed. Encode in raw coordinates.
    tok.mean[...] = train.jnp.zeros_like(tok.mean[...])
    tok.std[...] = train.jnp.ones_like(tok.std[...])
    with np.load(data) as archive:
        frames = archive["frames"]
    groups = train_ids, val_ids
    with tempfile.TemporaryDirectory(dir=model.parent) as tmp:
        stage = Path(tmp) / "latent-cache"
        stage.mkdir()
        blocks = [train.encode_frames(tok, frames, 256, stream_ids=ids) for ids in groups]
        full = merge_streams(stage / "train.npy", blocks, groups)
        if file_hash(stage / "train.npy") != spec["arrays"]["train"]["sha256"]:
            raise ValueError("Raw cache differs from recorded bytes. Check JAX, BF16 and hardware.")
        mean, std, count, _ = channel_statistics(full)
        np.testing.assert_array_equal(mean, original[0])
        np.testing.assert_array_equal(std, original[1])
        train.atomic_save_npz(stage / "statistics.npz", mean=mean, std=std, count=np.int64(count))
        if file_hash(stage / "statistics.npz") != spec["statistics_sha256"]:
            raise ValueError("Normalization archive hash mismatch")
        (stage / "manifest.json").write_bytes(reference.read_bytes())
        del full
        stage.rename(output)
    print("Verified full250 cache", output)


if __name__ == "__main__":
    main()
