"""Stage an isolated evaluation of locally trained heads, never overwrite the reference."""
from dreamerv4.sources import source_file
from pathlib import Path
import shutil
import json
import numpy as np
from evaluation.final_protocol import C, SEEDS, WM, BC, PARENT, read, sha, dump, sources

DEST = Path("runs/retrained-evaluation")
SERIES = Path("runs/imagination-improvements-20261212-v1")


def stage():
    manifest = read("checkpoints/final.json")
    parent = SERIES / "protocol.json"
    h16 = Path(manifest["sidecars"][0]["path"])
    plan = read(parent)
    assert plan["base_plan"] == read(h16)
    assert plan["seeds"] == SEEDS and plan["H"] == plan["B"] == 16
    assert plan["base_plan"]["weights"] == {p.as_posix(): sha(p) for p in (WM, BC)}
    assert len(manifest["weights"]) == 12
    for row in manifest["weights"]:
        path = Path(row["path"])
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
        assert meta["completed_steps"] == row["updates"]
        if path != WM:
            assert meta["backbone_sha256"] == sha(WM)
        if path not in (WM, BC):
            assert meta["protocol_sha256"] == sha(parent) and meta["arm"] == "A"
            assert meta["source_bc_sha256"] == sha(BC) and meta["seed"] == row["seed"]
        row.update(sha256=sha(path), bytes=path.stat().st_size)
    # This directory is a runtime tree, not another weight distribution.
    files = [Path(p) for p in sources()] + [source_file("check_forecasts.py"), Path("tools/__init__.py"), h16]
    files += [Path(row["path"]) for row in manifest["weights"]]
    DEST.mkdir(parents=True, exist_ok=False)
    for path in files:
        dest = DEST / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        assert sha(dest) == sha(path)
    (DEST / PARENT).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(parent, DEST / PARENT)
    dump(DEST / "checkpoints/final.json", dict(weights=manifest["weights"]))
    dump(DEST / "configs/evaluation/final.json",
         dict(C, run="runs/reproduction", scope="Reproduction on previously evaluated worlds"))
    (DEST / "results/final").mkdir(parents=True)
    print("Staged evaluation only in", DEST, "using previously evaluated worlds.")


if __name__ == "__main__":
    stage()
