"""Real return of a frozen model's branch choice, clustered by world."""
import argparse
import json
from pathlib import Path
import numpy as np

EPS = 1e-5


def clustered_mean(values, worlds, draws=10000):
    """Resample worlds, keeping all anchors and model repeats together."""
    values, worlds = np.asarray(values, np.float64), np.asarray(worlds)
    if values.shape[0] != len(worlds) or not np.isfinite(values).all():
        raise ValueError('Expected finite values with one row per start.')
    groups = np.unique(worlds)
    means = np.asarray([values[worlds == w].mean() for w in groups])
    if len(set(int((worlds == w).sum()) for w in groups)) != 1:
        raise ValueError('Equal-sized world clusters required.')
    rng = np.random.default_rng(20261208)
    boot = means[rng.integers(len(groups), size=(draws, len(groups)))].mean(1)
    return dict(mean=float(values.mean()), world_bootstrap95=np.quantile(boot, [.025, .975]).tolist(),
                world_means={str(w): float(m) for w, m in zip(groups, means, strict=True)})


def choice_value(truth, predicted, worlds, baseline=None):
    """Branch0 wins predicted ties; single draw integrates the four saved draws.

    All starts, including real ties, remain in the denominator. Model draws are
    never treated as independent worlds. Positive delta favors model selection.
    """
    truth, predicted = np.asarray(truth, np.float64), np.asarray(predicted, np.float64)
    if predicted.ndim != 3 or truth.shape != (len(predicted), 2) or predicted.shape[-1] != 2:
        raise ValueError('Expected truth[start,2], prediction[start,draw,2].')
    baseline = truth[:, 0] if baseline is None else np.asarray(baseline)
    gap = predicted[..., 1] - predicted[..., 0]
    single_choice = (gap > EPS).astype(int)
    mean_choice = (predicted.mean(1)[:, 1] - predicted.mean(1)[:, 0] > EPS).astype(int)
    single_return = np.take_along_axis(truth[:, None, :], single_choice[..., None], -1)[..., 0]
    mean_return = truth[np.arange(len(truth)), mean_choice]
    result = dict(starts=len(truth), worlds=len(np.unique(worlds)), draws=predicted.shape[1],
                  informative=int((np.abs(truth[:, 0]-truth[:, 1]) > EPS).sum()),
                  baseline_return=float(baseline.mean()), oracle_gain=clustered_mean(truth.max(1)-baseline, worlds),
                  tie_rule='Choose branch0 if predicted gap <=1e-5; real ties retained.')
    for name, gain, chosen in (('single_draw', single_return-baseline[:, None], single_choice),
                              ('mean_four', mean_return-baseline, mean_choice)):
        result[name] = dict(clustered_mean(gain, worlds),
            wins=int((gain > EPS).sum()), losses=int((gain < -EPS).sum()), ties=int((np.abs(gain) <= EPS).sum()),
            positive_gain_sum=float(np.maximum(gain, 0).sum()), negative_gain_sum=float(np.minimum(gain, 0).sum()),
            branch1_choices=int(chosen.sum()))
    result['single_draw']['each_draw_mean'] = (single_return-baseline[:, None]).mean(0).tolist()
    cases = dict(single_choice=single_choice.tolist(), mean_choice=mean_choice.tolist(),
                 single_gain=(single_return-baseline[:, None]).tolist(), mean_gain=(mean_return-baseline).tolist())
    return result, cases


def run(out):
    source = json.loads((out/'ranking-cases.json').read_text())
    report, cases = {}, []
    for h in sorted({v['horizon'] for v in source}):
        rows = [v for v in source if v['horizon'] == h]
        truth = [[v['true_bc'], v['true_random']] for v in rows]
        predicted = np.asarray([[v['predicted_bc'], v['predicted_random']] for v in rows]).transpose(0, 2, 1)
        report[str(h)], detail = choice_value(truth, predicted, [v['seed'] for v in rows])
        for i, row in enumerate(rows):
            cases.append(dict(row, **{k: v[i] for k, v in detail.items()}))
    result = dict(status='complete', source='ranking-cases.json; inherited generated soft returns',
                  cluster='10 reused worlds, 4 anchors/world, all40 starts retained', horizons=report)
    (out/'choice-value.json').write_text(json.dumps(result, indent=2)+'\n')
    (out/'choice-value-cases.json').write_text(json.dumps(cases, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/reward-control-probes-seed20261208'))
    run(parser.parse_args().out)
