"""Saved-array-only statistics and figures for reward control probes."""
import argparse
import json
from pathlib import Path
import numpy as np

HORIZONS = (8, 16, 32)
EPS = 1e-5


def survival(probability):
    """S_after[t] includes hazard t; S_before[t] keeps terminal-step reward."""
    p = np.asarray(probability, np.float64)
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    after = np.cumprod(1-p, axis=-1)
    before = np.concatenate((np.ones_like(after[..., :1]), after[..., :-1]), axis=-1)
    hard_before = np.cumprod(np.concatenate((np.ones_like(p[..., :1]),
        (p[..., :-1] < .5).astype(float)), axis=-1), axis=-1)
    return before, after, hard_before


def average_precision(score, positive):
    """Group equal scores before computing step-wise precision/recall."""
    score, y = np.asarray(score), np.asarray(positive, bool)
    if not y.any():
        return None
    order = np.argsort(-score, kind='stable')
    score, y = score[order], y[order]
    ends = np.flatnonzero(np.r_[score[1:] != score[:-1], True])
    tp = np.cumsum(y)[ends]
    recall = tp/y.sum()
    return float(np.sum(np.diff(np.r_[0, recall]) * tp/(ends+1)))


def returns(truth, predicted):
    truth, predicted = np.asarray(truth, np.float64), np.asarray(predicted, np.float64)
    error = predicted-truth
    return dict(n=int(len(truth)), mae=float(np.abs(error).mean()), bias=float(error.mean()),
        rmse=float(np.sqrt(np.square(error).mean())), mean_true=float(truth.mean()),
        mean_predicted=float(predicted.mean()))


def sign(value):
    return np.where(np.abs(value) <= EPS, 0, np.sign(value)).astype(np.int32)


def ranking(truth, predicted, worlds):
    """Truth [pair,branch], predictions [pair,repeat,branch]; ties stay explicit."""
    actual = sign(truth[:, 0]-truth[:, 1])
    choice = sign(predicted[:, :, 0]-predicted[:, :, 1])
    informative = actual != 0
    same = choice == actual[:, None]
    mean_choice = sign(predicted.mean(1)[:, 0]-predicted.mean(1)[:, 1])
    n = int(informative.sum())
    flip = (choice.min(1) < 0) & (choice.max(1) > 0)
    changed = choice.min(1) != choice.max(1)
    # Resample entire worlds: anchors and draws from one world are dependent.
    rng = np.random.default_rng(20261208)
    clusters = np.unique(worlds)
    bootstrap = []
    for _ in range(2000):
        idx = np.concatenate([np.flatnonzero(worlds == w) for w in rng.choice(clusters, len(clusters))])
        valid = informative[idx]
        if valid.any():
            bootstrap.append(float((mean_choice[idx][valid] == actual[idx][valid]).mean()))
    return dict(pairs=len(truth), informative_pairs=n, tied_true_pairs=int((~informative).sum()),
        both_zero_pairs=int(np.all(np.abs(truth) <= EPS, axis=1).sum()),
        bc_better=int((actual == 1).sum()), random_better=int((actual == -1).sum()),
        always_choose_bc_accuracy=float((actual[informative] == 1).mean()) if n else None,
        repeat_draws=predicted.shape[1], strict_correct_draws=int(same[informative].sum()),
        informative_draws=n*predicted.shape[1],
        strict_accuracy=float(same[informative].mean()) if n else None,
        predicted_tie_rate=float((choice[informative] == 0).mean()) if n else None,
        accuracy_with_half_credit_for_ties=float((same[informative]+.5*(choice[informative] == 0)).mean()) if n else None,
        mean_score_correct_pairs=int((mean_choice[informative] == actual[informative]).sum()),
        mean_score_accuracy=float((mean_choice[informative] == actual[informative]).mean()) if n else None,
        mean_score_world_bootstrap95=list(map(float, np.quantile(bootstrap, [.025, .975]))) if bootstrap else None,
        choice_flip_pairs=int(flip.sum()), choice_flip_rate=float(flip.mean()),
        any_choice_change_pairs=int(changed.sum()),
        informative_choice_flip_pairs=int(flip[informative].sum()),
        informative_choice_flip_rate=float(flip[informative].mean()) if n else None,
        return_error_mean_score=returns(truth.reshape(-1), predicted.mean(1).reshape(-1)))


def risk_metrics(end_survival, deaths):
    y = (~deaths).astype(float)
    mean = end_survival.mean(1)
    clipped = np.clip(mean, 1e-12, 1-1e-12)
    bins = []
    for lo, hi in zip(np.arange(0, 1, .2), np.arange(.2, 1.01, .2), strict=True):
        mask = (mean >= lo) & ((mean < hi) if hi < .99 else (mean <= 1))
        bins.append(dict(lo=float(lo), hi=float(hi), n=int(mask.sum()),
            predicted_survival=float(mean[mask].mean()) if mask.any() else None,
            observed_survival=float(y[mask].mean()) if mask.any() else None))
    return dict(n=len(deaths), deaths=int(deaths.sum()), ordinary=int((~deaths).sum()),
        death_mean_survival=float(mean[deaths].mean()), ordinary_mean_survival=float(mean[~deaths].mean()),
        death_survival_ge_half=int((mean[deaths] >= .5).sum()),
        death_survival_min=float(mean[deaths].min()), death_survival_max=float(mean[deaths].max()),
        mean_within_window_sample_std=float(end_survival.std(1).mean()),
        brier=float(np.square(mean-y).mean()), log_loss=float(-(y*np.log(clipped)+(1-y)*np.log(1-clipped)).mean()),
        death_risk_ap=average_precision(1-mean, deaths), death_base_rate=float(deaths.mean()),
        survival_bins=bins)


def load(path):
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def summarize(out):
    plan = json.loads((out/'plan.json').read_text())
    selection = json.loads((out/'death-selection.json').read_text())
    rt, rp = load(out/'ranking.npz'), load(out/'ranking-predictions.npz')
    dt, dp = load(out/'death-windows.npz'), load(out/'death-predictions.npz')
    worlds = np.tile(np.asarray(plan['worlds']), len(plan['anchors']))
    report = dict(status='complete', optimizer_updates=0, ranking={}, death={}, limitations=[
        'Ten reused diagnostic worlds; four anchors per world and four model draws are dependent, not new worlds.',
        'BC/random continuations are sampled once per common start; no action search, fitting or threshold tuning.',
        'Short true-return ties are excluded from ranking accuracy, but counted explicitly.',
        'Teacher is a real-post-state control, not an available oracle during imagination.',
        'Survival is the product of inherited conditional survival probabilities along each sampled latent path.',
        'Death/ordinary windows are a balanced case-control set: Brier, log loss and bins describe this set, not population calibration.',
        'Ordinary windows share source episodes with death windows; horizons overlap; full-context subset is reported separately.',
        'The fine-tuned head is a secondary frozen comparator; done head is inherited and identical for both reward heads.',
        'Generated post-death frames are counterfactual; NOOP is forced after real death and real reward is absorbing zero.',
        'No policy optimization or final held-out test is performed.'])
    rank_cases = []
    for h in HORIZONS:
        truth = rt['true_reward'][..., :h].sum(-1, dtype=np.float64).reshape(-1, 2)
        info = {}
        for condition in ('generated', 'teacher'):
            b, _, hard = survival(rp['done_'+condition][..., :h])
            for head in ('inherited', 'finetuned'):
                reward = rp[head+'_'+condition][..., :h]
                for mode, weights in (('raw', 1), ('soft', b), ('hard05', hard)):
                    predicted = (reward*weights).sum(-1, dtype=np.float64).reshape(-1, plan['model_repeats'], 2)
                    info[f'{head}_{condition}_{mode}'] = ranking(truth, predicted, worlds)
                    if head == 'inherited' and condition == 'generated' and mode == 'soft':
                        for i in range(len(truth)):
                            rank_cases.append(dict(horizon=h, anchor=plan['anchors'][i//10], seed=int(worlds[i]),
                                true_bc=float(truth[i, 0]), true_random=float(truth[i, 1]),
                                predicted_bc=predicted[i, :, 0].tolist(), predicted_random=predicted[i, :, 1].tolist()))
        report['ranking'][str(h)] = info
    death_cases = []
    for h in HORIZONS:
        hmask = dt['horizon'] == h
        indices = np.flatnonzero(hmask)
        deaths = np.asarray([selection[i]['kind'] == 'death' for i in indices])
        truth = dt['true_reward'][indices, :h].sum(-1, dtype=np.float64)
        data = dict(n=len(indices), full_context=int((dt['context_length'][indices] == 32).sum()),
            contexts_below32=[selection[i] for i in indices if dt['context_length'][i] < 32],
            risk={}, returns={}, returns_with_tail={}, post_death={}, terminal_reward={})
        for condition in ('generated', 'teacher'):
            probability = dp['done_'+condition][indices, :, :h+16]
            before, after, hard = survival(probability)
            data['risk'][condition] = risk_metrics(after[:, :, h-1], deaths)
            full = dt['context_length'][indices] == 32
            data['risk'][condition+'_full_context'] = risk_metrics(after[full, :, h-1], deaths[full])
            alive = dt['true_active'][indices, None, :h+16]
            post_mask = (~alive) & deaths[:, None, None]
            post_mask = np.broadcast_to(post_mask, before.shape)
            for head in ('inherited', 'finetuned'):
                reward = dp[head+'_'+condition][indices, :, :h+16]
                for mode, weights in (('raw', 1), ('soft', before), ('hard05', hard), ('oracle_real_stop', alive)):
                    predicted = (reward*weights)[..., :h].sum(-1, dtype=np.float64)
                    data['returns'][f'{head}_{condition}_{mode}'] = {
                        name: returns(truth[mask], predicted.mean(1)[mask])
                        for name, mask in (('all', np.ones(len(indices), bool)), ('death', deaths), ('ordinary', ~deaths))}
                    tail_truth = dt['true_reward'][indices, :h+16].sum(-1, dtype=np.float64)
                    tail_prediction = (reward*weights).sum(-1, dtype=np.float64)
                    data['returns_with_tail'][f'{head}_{condition}_{mode}'] = {
                        name: returns(tail_truth[mask], tail_prediction.mean(1)[mask])
                        for name, mask in (('all', np.ones(len(indices), bool)), ('death', deaths), ('ordinary', ~deaths))}
                # All death cases have exactly16 absorbing steps after the real terminal transition.
                positive = np.maximum(reward, 0)*post_mask
                positive_soft = positive*before
                totals = positive.sum(-1)[deaths]
                soft_totals = positive_soft.sum(-1)[deaths]
                data['post_death'][f'{head}_{condition}'] = dict(
                    death_windows=int(deaths.sum()), repeats=plan['model_repeats'], tail_steps=16,
                    mean_positive_return_raw=float(totals.mean()),
                    mean_positive_return_soft=float(soft_totals.mean()),
                    raw_return_gt005_rate=float((totals > .05).mean()),
                    soft_return_gt005_rate=float((soft_totals > .05).mean()),
                    step_reward_gt005_rate=float((reward[post_mask] > .05).mean()),
                    mean_signed_return_raw=float((reward*post_mask).sum(-1)[deaths].mean()),
                    mean_signed_return_soft=float((reward*before*post_mask).sum(-1)[deaths].mean()))
                target = dt['true_reward'][indices[deaths], h-1]
                terminal = reward[deaths, :, h-1].mean(1)
                data['terminal_reward'][f'{head}_{condition}'] = returns(target, terminal)
                if head == 'inherited' and condition == 'generated':
                    for local in np.flatnonzero(deaths):
                        i = indices[local]
                        for draw in range(plan['model_repeats']):
                            death_cases.append(dict(selection[i], draw=draw,
                                true_return=float(truth[local]),
                                predicted_survival_end=float(after[local, draw, h-1]),
                                positive_return_after_death_raw=float(positive[local, draw].sum()),
                                positive_return_after_death_soft=float(positive_soft[local, draw].sum()),
                                true_rewards=dt['true_reward'][i, :h+16].tolist(),
                                predicted_rewards=reward[local, draw].tolist(),
                                predicted_done=probability[local, draw].tolist(),
                                predicted_survival=after[local, draw].tolist()))
        report['death'][str(h)] = data
    (out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    (out/'ranking-cases.json').write_text(json.dumps(rank_cases, indent=2, allow_nan=False)+'\n')
    death_cases.sort(key=lambda x: -x['positive_return_after_death_soft'])
    (out/'death-cases.json').write_text(json.dumps(death_cases, indent=2, allow_nan=False)+'\n')
    render(out, report, death_cases)
    return report


def render(out, report, cases):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout='constrained')
    for key, label in (('inherited_generated_raw', 'Generated / raw'),
                       ('inherited_generated_soft', 'Generated / survival-weighted'),
                       ('inherited_teacher_raw', 'Real post-frames / raw')):
        axes[0].plot(HORIZONS, [report['ranking'][str(h)][key]['mean_score_accuracy'] for h in HORIZONS], 'o-', label=label)
    axes[0].plot(HORIZONS, [report['ranking'][str(h)]['inherited_generated_raw']['always_choose_bc_accuracy'] for h in HORIZONS], ':', label='Always choose BC')
    axes[0].set(title='Common-start ranking / inherited reward', xlabel='Horizon', ylabel='Accuracy on unequal true returns', ylim=(-.02, 1.02))
    for condition, style in (('generated', '-'), ('teacher', ':')):
        for group, color in (('death', 'tab:red'), ('ordinary', 'tab:blue')):
            axes[1].plot(HORIZONS, [report['death'][str(h)]['risk'][condition][group+'_mean_survival'] for h in HORIZONS],
                'o'+style, color=color, label=f'{group} / {condition}')
    axes[1].set(title='Predicted survival to end of window', xlabel='Horizon', ylabel='Mean probability', ylim=(-.02, 1.02))
    for mode in ('raw', 'soft'):
        axes[2].plot(HORIZONS, [report['death'][str(h)]['post_death']['inherited_generated']['mean_positive_return_'+mode] for h in HORIZONS], 'o-', label=mode)
    axes[2].set(title='Imaginary positive reward after real death', xlabel='Horizon before death (+16-step tail)', ylabel='Mean positive return after death')
    for ax in axes:
        ax.grid(alpha=.2); ax.legend(fontsize=8); ax.set_xticks(HORIZONS)
    fig.savefig(out/'control-diagnostics.png', dpi=160); plt.close(fig)
    case = cases[0]
    h = case['horizon']; t = np.arange(1, h+17)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), layout='constrained', sharex=True)
    axes[0].plot(t, np.cumsum(case['true_rewards']), label='True cumulative reward')
    axes[0].plot(t, np.cumsum(case['predicted_rewards']), label='Model cumulative reward')
    pbefore = np.r_[1, case['predicted_survival'][:-1]]
    axes[0].plot(t, np.cumsum(np.asarray(case['predicted_rewards'])*pbefore), label='Survival-weighted model reward')
    axes[1].plot(t, case['predicted_done'], label='Model next-step death probability')
    axes[1].plot(t, case['predicted_survival'], label='Model survival probability')
    for ax in axes:
        ax.axvline(h, color='tab:red', ls='--', label='Actual terminal transition'); ax.grid(alpha=.2); ax.legend(fontsize=8)
    axes[1].set(xlabel='Future action steps', ylabel='Probability', ylim=(-.02, 1.02))
    axes[0].set(ylabel='Cumulative reward', title=f'Largest soft post-death reward: seed {case["seed"]}, {case["policy"]}, H={h}, draw={case["draw"]}')
    fig.savefig(out/'death-example.png', dpi=160); plt.close(fig)
    rows = ''
    for h in HORIZONS:
        raw = report['ranking'][str(h)]['inherited_generated_raw']
        soft = report['ranking'][str(h)]['inherited_generated_soft']
        rows += f'<tr><td>{h}</td><td>{raw["informative_pairs"]}/40</td><td>{raw["bc_better"]}/{raw["random_better"]}</td><td>{raw["mean_score_accuracy"]:.1%}</td><td>{soft["mean_score_accuracy"]:.1%}</td><td>{soft["choice_flip_pairs"]}/40</td></tr>'
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Reward control diagnostics</title>'
        '<style>body{font:16px system-ui;max-width:1300px;margin:32px auto;padding:20px}img{width:100%}td,th{padding:9px;border-bottom:1px solid #bbb}table{border-collapse:collapse}</style>'
        '<h1>Reward control diagnostics: 8 / 16 / 32</h1><p>40 common native-state BC/random pairs in10 reused diagnostic worlds; four model draws per continuation. '
        'Frozen inherited reward is primary. No optimizer updates. Mean-score accuracy averages four predicted returns before choosing a branch. '
        'True ties are excluded from accuracy. BC/random column counts unequal-return wins. Noise flips count pairs with both strict choices across draws.</p>'
        '<table><tr><th>H</th><th>Unequal real returns</th><th>BC/random wins</th><th>Raw ranking</th><th>Survival-weighted ranking</th><th>Soft choice flips</th></tr>'
        +rows+'</table><img src="control-diagnostics.png"><p>Death study:30 death windows and30 ordinary windows per horizon. '
        'Risk is continuous survival, not a threshold-only metric. Balanced, dependent case-control data; not population calibration. '
        'True terminal reward is included; after real death actions are NOOP and true rewards are zero.</p><img src="death-example.png">'
        '<p><a href="summary.json">Full metrics, all comparators and caveats</a> · <a href="ranking-cases.json">All ranking pairs</a> · '
        '<a href="death-cases.json">Death traces sorted by soft post-death reward</a> · <a href="plan.json">Fixed protocol</a></p>', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/reward-control-probes-seed20261208'))
    args = parser.parse_args()
    result = summarize(args.out)
    for h in HORIZONS:
        print(h, json.dumps(dict(ranking=result['ranking'][str(h)]['inherited_generated_soft'],
            risk=result['death'][str(h)]['risk']['generated'],
            post_death=result['death'][str(h)]['post_death']['inherited_generated'])))
