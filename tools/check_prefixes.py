"""Export compact original forecasts or check their matched means without JAX."""
import argparse
import csv
from pathlib import Path
import numpy as np
from evaluation.final_protocol import ROOT, OUT, C, WORLDS, NAMES, read, sha

FILE = Path("checks/forecast-prefixes.npz")
MODES = ("closed", "open")
H = C["horizons"]
N = C["forecast_worlds"]
D = C["draws"]


def rows(name):
    with (OUT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def export():
    """Only original waves can supply this supplement. Never replace an export."""
    digest = sha(OUT / "protocol.json")
    assert digest == sha(ROOT / "protocol.json")
    for stage in ("native", "forecast"):
        for rel, expected in read(OUT / (stage + ".json"))["files"].items():
            assert sha(ROOT / rel) == expected, rel
    paths = {}
    native = []
    for name in NAMES:
        parts = []
        for j in range(0, N, C["batch"]):
            with np.load(ROOT / "native" / name / f"{j:04d}.npz") as z:
                np.testing.assert_array_equal(z["worlds"], WORLDS[j:j+C["batch"]])
                parts.append(np.stack([z["reward"][:h].sum(0, dtype=float) for h in H]))
        native.append(np.concatenate(parts, axis=1))
    for mode in MODES:
        for name in NAMES:
            parts = []
            for j in range(0, N, C["forecast_batch"]):
                with np.load(ROOT / mode / name / f"{j:04d}.npz") as z:
                    assert str(z["protocol"]) == digest
                    np.testing.assert_array_equal(z["worlds"], WORLDS[j:j+C["forecast_batch"]])
                    r, hit, p = z["raw_reward"].astype(float), z["hit"], z["prob"].astype(float)
                    live = (hit.cumsum(0) - hit) == 0
                    if mode == "open":
                        k = j % C["batch"]
                        with np.load(ROOT / "native" / name / f"{j-k:04d}.npz") as env:
                            lengths = env["length"][k:k+len(z["worlds"])]
                        live &= np.arange(len(hit))[:, None, None] < lengths[None, :, None]
                    np.testing.assert_array_equal(z["reward"], r * live)
                    parts.append(np.stack([np.stack([(r[:h]*live[:h]).sum(0), hit[:h].any(0),
                        1 - (1-p[:h]).prod(0)], -1) for h in H]))
            paths[mode, name] = np.concatenate(parts, axis=1)
    data = np.array([[paths[m, n] for n in NAMES] for m in MODES])
    with FILE.open("xb") as f:
        np.savez_compressed(f, protocol=digest, modes=MODES, names=NAMES, horizons=H,
            worlds=WORLDS[:N], fields=["return", "terminated", "soft_risk"], data=data, native=native)


def check():
    with np.load(FILE) as z:
        assert str(z["protocol"]) == sha(OUT / "protocol.json")
        for key, expected in [("names", NAMES), ("modes", MODES), ("worlds", WORLDS[:N]), ("horizons", H)]:
            np.testing.assert_array_equal(z[key], expected)
        x, y = z["data"], z["native"]
    episodes = {(r["policy"], int(r["world"])): r for r in rows("episodes.csv")}
    lengths = np.array([[float(episodes[n,w]["length"]) for w in WORLDS[:N]] for n in NAMES])
    for h in (32, 64, 128):
        np.testing.assert_allclose(y[:, H.index(h)], [[float(episodes[n,w][f"r{h}"])
            for w in WORLDS[:N]] for n in NAMES], atol=1e-11, rtol=0)
    assert x.shape == (2, 7, len(H), N, D, 3) and np.isfinite(x).all()
    assert np.isin(x[..., 1], [0, 1]).all() and (np.diff(x[..., 1], axis=2) >= 0).all()
    table = {(r["mode"], r["policy"], int(r["h"])): r for r in rows("forecast.csv")}
    gaps = {(r["mode"], int(r["h"])): r for r in rows("gaps.csv")}
    for mi, mode in enumerate(MODES):
        for j, h in enumerate(H):
            estimates = []
            for i, name in enumerate(NAMES + ["A997"]):
                sample = x[mi, i if i < 7 else slice(2, None), j].reshape(-1, 3)
                rec = table[mode, name, h]
                ix = i if i < 7 else slice(2, None)
                np.testing.assert_allclose([y[ix, j].mean(), (lengths[ix] <= h).mean()],
                    [float(rec["actual"]), float(rec["observed"])], atol=1e-11, rtol=0)
                np.testing.assert_allclose(sample.mean(0), [float(rec[k]) for k in ("predicted", "terminal", "soft")],
                                           rtol=0, atol=1e-11)
                estimates.append(sample[:, 0].mean())
            row = gaps[mode, h]
            delta = estimates[-1] - estimates[1]
            np.testing.assert_allclose(y[2:, j].mean() - y[1, j].mean(), float(row["delta_env"]),
                                       rtol=0, atol=1e-11)
            np.testing.assert_allclose([delta, delta - float(row["delta_env"])],
                                       [float(row["delta_wm"]), float(row["mean"])], atol=1e-11, rtol=0)
    print("Verified 11,200 model paths at five horizons against 80 forecast rows and 10 gaps.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Requires original raw waves and an absent export")
    if parser.parse_args().export:
        export()
    check()
