"""Recompute saved diagnostic estimates without JAX, Craftax or checkpoints."""
import argparse
import csv
import json
from pathlib import Path

from experiments.sampling.improvements_stats import ORDER, SEEDS, WORLDS, bootstrap, contrasts, score
from experiments.signal.signal_diagnostics_metrics import agree, centered, pairs
import numpy as np

FIRST = Path("results/sampling")
SECOND = Path("results/signal")


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def same(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-9, equal_nan=False)


def episodes(data, names, tag, field):
    selected = [r for r in data if r[field] == tag]
    expected = [(s, w) for s in ([0] if tag == "BC" else SEEDS) for w in WORLDS]
    if [(int(r["seed"]), int(r["world"])) for r in selected] != expected:
        raise ValueError(f"Unexpected seed/world pairing for {tag}")
    ret = np.array([float(r["ret"]) for r in selected]).reshape(-1, 300)
    ach = np.array([[float(r[k]) for k in names] for r in selected]).reshape(-1, 300, 22)
    if not np.isin(ach, [0, 1]).all():
        raise ValueError("Non-binary achievement")
    return np.broadcast_to(ret, (5, 300)), np.broadcast_to(ach, (5, 300, 22))


def horizons():
    from dreamerv4.reward.reward_choice_value import clustered_mean

    saved = json.loads(Path("results/ablations/horizon/result.json").read_text())
    policies = {}
    worlds = np.repeat(np.arange(920000, 920020), 3)
    for tag in ("H16-500", "H8-1000", "H16-1000", "H16-rerun500"):
        native = json.loads((Path("results/imagination") / tag.lower() / "native.json").read_text())
        by_policy = {}
        for name, summary in native["summary"].items():
            data = sorted((r for r in native["episodes"] if r["policy"] == name),
                          key=lambda r: (r["seed"], r["repeat"]))
            same([r["seed"] for r in data], worlds)
            same([r["repeat"] for r in data], np.tile(np.arange(3), 20))
            by_policy[name] = np.array([r["return"] for r in data])
            same(by_policy[name].mean(), summary["mean_return"])
            same(score(np.mean([r["achievements"] for r in data], axis=0)), summary["achievement_score"])
        policies[tag] = by_policy["rl_h16" if tag == "H16-500" else tag]
        if tag == "H16-500":
            policies["BC10000"] = by_policy["bc10000"]
        paired = clustered_mean(policies[tag] - by_policy["bc10000"], worlds)
        same(paired["world_bootstrap95"], native["delta_return_rl_minus_bc"]["world_bootstrap95"])
    for key, target in saved["paired_comparisons"].items():
        left, right = key.split(" minus ")
        result = clustered_mean(policies[left] - policies[right], worlds)
        same(result["mean"], target["mean"])
        same(result["world_bootstrap95"], target["world_bootstrap95"])
    print("Verified horizon comparisons and paired world intervals.")


def sampling(intervals):
    saved = json.loads((FIRST / "results.json").read_text())
    data = rows(FIRST / "episodes.csv")
    ret, ach = {}, {}
    for tag in ORDER:
        r, a = episodes(data, saved["names"], tag, "arm")
        ret[tag], ach[tag] = r, a
        target = saved["arms"][tag]
        same(r.mean(), target["ret"])
        same(a.mean((0, 1)), [target[k] for k in saved["names"]])
        same(score(a.mean(1)).mean(), target["score"])
        print(f"{tag:6s}  return {r.mean():.6f}  score {target['score']:.6f}")
    for key, delta in contrasts({k: v.mean(1) for k, v in ret.items()}).items():
        same(delta, saved["effects"][key]["per_seed"])
        same(delta.mean(), saved["effects"][key]["delta"])
    if intervals:
        spec = json.loads(Path("configs/sampling/protocol.json").read_text())
        effects, _ = bootstrap(ret, ach, spec["inference"]["primary"])
        for key, item in effects.items():
            for field in ("ci", "family_ci", "score_ci", "seed_ci"):
                if item[field] is not None:
                    same(item[field], saved["effects"][key][field])
        print("Verified crossed bootstrap intervals.")
    return saved["names"]


def diagnostics(names):
    ranking = rows(SECOND / "ranking.csv")
    for tag in ("BC", "C"):
        with np.load(SECOND / f"Q-{tag}.npz") as z, np.load(SECOND / f"subset-{tag}.npz") as subset:
            p = subset["subset"]
            same(p, np.take_along_axis(z["probs"][:256], z["order"][:256], axis=1))
            for h in (4, 8, 16, 32, 64):
                x, y = z[f"w{h}"][:256], z[f"e{h}"][:256]
                target = {r["metric"]: float(r["mean"]) for r in ranking
                          if r["tag"] == tag and r["group"] == "all" and r["mode"] == "closed"
                          and int(r["h"]) == h and r["mean"]}
                truth = centered(y, p)
                same(agree(pairs(x), pairs(y)).mean(), target["accuracy"])
                same(agree(centered(x, p), truth).mean(), target["sign"])
                if tag == "C":
                    same(agree(z[f"adv{h}"].mean(-1), truth).mean(), target["pmpo"])
                if h == 16:
                    print(tag, "H16 pair agreement", target["accuracy"], "PMPO", target.get("pmpo"))
    data = rows(SECOND / "sleep-episodes.csv")
    table = rows(SECOND / "sleep.csv")
    for tag in ("B", "C", "B_sleep_C", "C_sleep_B"):
        r, a = episodes(data, names, tag, "tag")
        ref = {row["metric"]: float(row["mean"]) for row in table if row["tag"] == tag and row["mean"]}
        same(r.mean(), ref["ret"])
        same(a.mean((0, 1)), [ref[k] for k in names])
        same(score(a.mean(1)).mean(), ref["score"])
    print("Verified ranking and sleep estimates.")


def series3():
    root = Path('results/series3')
    ref = json.loads((root/'verification.json').read_text())
    assert ref['episodes']==13800 and ref['replays']==138 and ref['train']['blocks']==70
    assert not json.loads(Path('configs/series3/calibrator.json').read_text())['passed']
    data = rows(root/'episodes.csv')
    assert len(data)==13800
    means = {}
    for r in rows(root/'summary.csv'):
        tag = r['method']
        part = [v for v in data if v['method']==tag]
        expected = [(s,w) for s in ([0] if tag=='BC' else SEEDS) for w in range(962000,962300)]
        assert [(int(v['seed']),int(v['world'])) for v in part]==expected
        bits = np.array([[int(v[k]) for k in ref['names']] for v in part]).reshape(-1,300,22)
        means[tag] = np.mean([float(v['ret']) for v in part])
        same(means[tag],float(r['ret']))
        same(score(bits.mean(1)).mean(),float(r['score']))
    for r in rows(root/'effects.csv'):
        if r['reference']=='interaction':
            value=means['K4-LOO-CRN']-means['K4-Control-CRN']-means['K4-LOO']+means['K4-Control']
        else:
            value=means[r['method']]-means[r['reference']]
        same(value,float(r['ret']))
    print('Verified Series 3 episode returns, scores and contrasts.')


def final(intervals):
    from evaluation.final_protocol import OUT, C, WORLDS, NAMES, read
    from evaluation.final_statistics import audit_primary, draws
    ref = read(OUT/'verification.json')
    summary = read(OUT/'summary.json')
    data = rows(OUT/'episodes.csv')
    assert len(data)==ref['episodes']==7000 and ref['forecast_paths']==11200
    assert ref['protocol']==(OUT/'protocol.sha256').read_text().strip()
    assert [(r['policy'],int(r['world'])) for r in data]==[(n,w) for n in NAMES for w in WORLDS]
    a = np.array([[float(r[k]) for k in summary['achievements']] for r in data]).reshape(7,1000,22)
    assert np.isin(a,[0,1]).all()
    def x(key):
        return np.array([float(r[key]) for r in data]).reshape(7,1000)
    ret=x('ret')
    np.testing.assert_allclose(ret,a.sum(2)+x('health'),atol=2e-6)
    same(ret,x('r64')+x('tail64'))
    same(ret,x('without_wake')+x('wake_up'))
    same(ret.mean(1),ref['returns'])
    same(score(a.mean(1)),ref['score'])
    def aggregate(x):
        return np.stack([x[0],x[1],x[2:].mean(0),x[2:].mean(0)-x[1]])
    main=rows(OUT/'main.csv')
    for key,v in [('ret',ret.mean(1)),('score',score(a.mean(1))),('length',x('length').mean(1))]:
        same(aggregate(v),[float(r[key+'_mean']) for r in main])
    for j,r in enumerate(rows(OUT/'achievements.csv')):
        assert r['achievement']==summary['achievements'][j]
        same(aggregate(a[:,:,j].mean(1)),[float(r[m['policy']+'_mean']) for m in main])
    for r in rows(OUT/'gaps.csv'):
        h=int(r['h'])
        subset=[v for v in rows(OUT/'forecast.csv') if v['mode']==r['mode'] and int(v['h'])==h]
        same(float(r['mean']),float(r['delta_wm'])-float(r['delta_env']))
        for key,d in [('actual','delta_env'),('predicted','delta_wm')]:
            same(float(r[d]),float(subset[2][key])-float(subset[1][key]))
        if h>=32:
            same(aggregate(x('r'+str(h))[:,:200].mean(1))[:3],[float(v['actual']) for v in subset[:3]])
    if intervals:
        reps=C['repetitions']
        raw=np.concatenate([b for b,_ in draws(np.concatenate([ret[:,:,None],a],2),reps,C['bootstrap_seed'],True)])
        for k,j in [('ret',0),('score',-1)]:
            means=aggregate(raw.transpose(1,0,2)[:,:,j])
            for index,r in enumerate(main):
                same(np.quantile(means[index],[.025,.975]),[float(r[k+'_lo']),float(r[k+'_hi'])])
        audit=audit_primary(ret,reps,C['bootstrap_seed'],raw[:,2,0]-raw[:,1,0])
        same(audit['interval'],summary['independent']['interval'])
    print('Verified final 7000 rows, score, decomposition, matched forecast differences and primary result.')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true", help="Repeat Series 1 and final 50,000-draw bootstrap checks")
    horizons()
    intervals=parser.parse_args().bootstrap
    diagnostics(sampling(intervals))
    series3()
    final(intervals)
