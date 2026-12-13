# Checkpoints

## Install a delivery bundle

The full submission archive (`mini-dreamerv4-full.zip`) already contains the local weights. Extract it and enter `mini-dreamerv4/`. For a Git checkout or `mini-dreamerv4-source.zip`, obtain **one** companion archive from the sender. Extract it from the project root, alongside `README.md`. Both archives begin with `checkpoints/local/runs/`. Do not add a directory named after the ZIP. Verify the archive against the sender's SHA256SUMS.txt before extraction.

| Companion | Files | Use |
|---|---:|---|
| `weights-final.zip` | 12 | Final native evaluation and forecasts |
| `weights-all.zip` | 80 | Includes the final 12 and development checkpoints listed below |

```bash
# Example for a source checkout with the companion in its parent directory
unzip ../weights-final.zip
python checkpoints.py --group final --restore
```

For the larger archive, substitute `weights-all.zip` and restore with `python checkpoints.py --group all --restore`. Use a fresh project root for training. A release can attach these archives and their checksum list without committing any weights. The metadata sidecars are included with the source.

## Inventory

The [machine-readable manifest](../checkpoints/manifest.json) records 85 artifacts. Each entry gives the training stage, seed, update count, initialization, compatible architecture, configuration, file size, SHA-256 and runtime path. A null group identifies an intermediate or optional head that must be regenerated. The assembled raw tokenizer has no separate training seed.

The local bundle contains 80 NPZ files (161,604,074 bytes) under `checkpoints/local/runs/`. It is ignored by Git. There is no public weight download. For distribution, preserve that directory layout in a separate release or explicitly opt the selected weights into Git LFS. Include the manifest and matching configuration files.

| Cumulative group | Contents |
|---|---|
| `world` | OriginalFT full250 model with tokenizer, normalization, dynamics, reward and done |
| `bc` | Adds BC10000 |
| `pilots` | Adds H16-500, H8-1000 and H16-1000 actor/value pairs and the distinct H16 rerun actor at 500 |
| `series` | Adds 35 pairs required by Series 2, covering all five seeds and A500, A, B, C, D, A1500 and B1500 |
| `all` | Adds BC3000 for the early native comparison |

```bash
python checkpoints.py
python checkpoints.py --group pilots --restore
```

The first command verifies the local files and 44 metadata sidecars. The second copies the requested subset to `runs/`, rechecks hashes and refuses incompatible destinations. No network or JAX is needed. The default group is `all`. Use the first command with `--group world` to check a partial bundle. The archive is separate from fresh training outputs.

| Main file | SHA-256 |
|---|---|
| `runs/original-ft-full-seed0/model.npz` | `eb4b3e956cd54e701c8f2ff21eeb0e4dba367fbf726675b40b30fe6bac8b06d9` |
| `runs/bc-frozen-original-ft-full-seed0-10000/policy.npz` | `8eb20df33f5ebb7dcff7a32ac1d8810ddddfbeabf73d82b1a849db6ceb4ce271` |

## Loading

NPZ files contain ordered `arr_N` leaves and a JSON `meta` scalar. Some heads also retain `optimizer_N` leaves as part of the original file. The loader reconstructs the Flax NNX tree. Model and head files must come from the same backbone. Preserve exact plan bytes for protocol hashes. Use the following in the GPU environment after restoring `pilots`.

```python
from pathlib import Path
import train
import train_bc_frozen as bc
from train_imagination import load_value

path = Path("runs/original-ft-full-seed0/model.npz")
model = train.load_model(path)
backbone = bc.file_hash(path)
prior, _ = bc.load_policy(Path("runs/bc-frozen-original-ft-full-seed0-10000/policy.npz"), backbone)
run = Path("runs/imagination-h16-1000-seed20261208")
actor, _ = bc.load_policy(run / "policy.npz", backbone)
critic, metadata = load_value(run / "value.npz")
assert metadata["backbone_sha256"] == backbone
```

Series directories are keyed by actor updates. C and D at 1,000 actor updates have 1,500 critic updates. The [Series 2 weight list](../configs/signal/protocol.json) ties each pair to the exact Series 1 run. Earlier periodic snapshots, warmup boundaries and full optimizer histories are excluded. The release supports inference and the Series 2 evaluation route. Resuming interrupted Series 1 training requires the original training output tree produced by a new run.

## Final-only restoration

The [final manifest](../checkpoints/final.json) selects 12 NPZ files from the original manifest. Place each file at `checkpoints/local/<path>` where `path` includes the leading `runs/`. The restore command checks sizes and SHA-256, rejects existing conflicts, and copies a small [pilot plan](../configs/imagination/h16-1000.json) used during imports.

```bash
python checkpoints.py --group final --restore
```

- `runs/original-ft-full-seed0/model.npz` contains the tokenizer, dynamics, reward and termination weights.
- `runs/bc-frozen-original-ft-full-seed0-10000/policy.npz` supplies the common BC.
- `runs/imagination-improvements-20261212-v1/train/<seed>/A/1000/{policy,value}.npz` supplies five pairs, seeds 6121201 through 6121205. Value weights are loaded for integrity checks only. The restore check covers the original optimizer bytes as well.

The [training protocol](../configs/sampling/protocol.json) links the BC and WM hashes to the head metadata. [Series 3 metadata](../configs/series3/checkpoints.json) identifies 35 additional pairs from the diagnostic archive. Those files are outside both release bundles. No Series 3 weight enters final inference.
