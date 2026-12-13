"""Frozen reward diagnostics on replayed real episodes and matched64/128 rollouts."""
import argparse
import json
import time
from pathlib import Path
from dreamerv4.reward import train_reward_twohot as r

bc, np, jnp, jax, nnx = r.bc, r.np, r.jnp, r.jax, r.nnx
CONTEXT, HORIZON = 8, 128


@nnx.jit
def encode(model, frames):
    return model.tok.encode(frames)


def encode_replay(model, frames, batch=256):
    """Encode real replay RGB once; output already uses checkpoint normalization."""
    flat = frames.reshape(-1, 63, 63, 3)
    result = np.empty((len(flat), 4, 4, 32), np.float32)
    for start in range(0, len(flat), batch):
        block = flat[start:start + batch]
        padded = np.pad(block, ((0, batch - len(block)), (0, 0), (0, 0), (0, 0)))
        result[start:start + len(block)] = np.asarray(encode(model, jnp.asarray(padded)))[:len(block)]
    return result.reshape(*frames.shape[:2], 4, 4, 32)


def real_episode_metrics(model, head, latents, traces, episodes, batch=64):
    """All real targets, including deaths; dense-window train-style prefixes."""
    windows = np.asarray([(start, e, min(32, episode['length'] - start), int(start == 0))
        for e, episode in enumerate(episodes) for start in range(0, episode['length'], 32)], np.int32)
    raw, actions, rewards = jnp.asarray(latents), jnp.asarray(traces['actions']), jnp.asarray(traces['rewards'])
    predictions, targets, ces, coordinates, done_predictions = [], [], [], [], []
    for start in range(0, len(windows), batch):
        block = windows[start:start+batch]
        padded = np.pad(block, ((0, batch-len(block)), (0, 0)))
        z, incoming, a, valid = bc.make_batch(raw, actions, jnp.zeros(32), jnp.ones(32),
                                            jnp.asarray(padded), jnp.arange(batch) < len(block))
        reward = r.batch_rewards(rewards, jnp.asarray(padded))
        h = bc.frozen_features(model.wm, z, incoming, jax.random.fold_in(jax.random.key(719), start))
        logits = r.read(head, h, a)
        done_probability = jax.nn.sigmoid(model.wm.done(jnp.concatenate((h, model.wm.embed(a)), -1)).astype(jnp.float32)[..., 0])
        ce = -jnp.sum(r.twohot(reward) * jax.nn.log_softmax(logits), -1)
        prediction, target, ce, mask = map(np.asarray, (r.decode(logits), reward, ce, valid))
        predictions.append(prediction[mask]); targets.append(target[mask]); ces.append(ce[mask])
        done_predictions.append(np.asarray(done_probability)[mask])
        times = padded[:, 0, None] + np.arange(32)
        streams = np.broadcast_to(padded[:, 1, None], times.shape)
        coordinates.append(np.stack((times[mask], streams[mask]), -1))
    prediction, target, ce, coordinates = map(np.concatenate, (predictions, targets, ces, coordinates))
    terminal = traces['done'][coordinates[:, 0], coordinates[:, 1]]
    done_prediction = np.concatenate(done_predictions)
    report = r.metrics(target, prediction, terminal)
    report.update(ce=float(ce.mean(dtype=np.float64)),
                  scope='Reused real development episodes, dense <=32-frame prefixes; no fitting on these targets')
    report['inherited_done'] = dict(ap=r.average_precision(done_prediction, terminal), positives=int(terminal.sum()),
        base_rate=float(terminal.mean()), brier=float(np.square(done_prediction-terminal).mean()),
        false_positive_rate=float((done_prediction[~terminal] > .5).mean()),
        terminal_recall=float((done_prediction[terminal] > .5).mean()))
    return report, dict(prediction=prediction, target=target, ce=ce, coordinates=coordinates, terminal=terminal,
                        done_probability=done_prediction)


@nnx.jit
def state_read(model, head, state, action, key):
    """New reward reads pre-action h,a; inherited reward reads current-frame h."""
    z, incoming, n, _ = state
    h = bc.frozen_features(model.wm, z, incoming, key)[:, n - 1]
    new_reward = r.decode(head(h, action))
    inherited = r.decode(model.wm.reward(h).astype(jnp.float32))
    done = jax.nn.sigmoid(model.wm.done(jnp.concatenate((h, model.wm.embed(action)), -1)).astype(jnp.float32)[..., 0])
    return new_reward, inherited, done


@jax.jit
def append_real(state, latent, action):
    z, a, n, _ = state
    z, a = (jnp.where(n == 32, jnp.roll(v, -1, axis=1), v) for v in (z, a))
    n = jnp.minimum(n, 31)
    return z.at[:, n].set(latent), a.at[:, n].set(action), n+1, n+1


@jax.jit
def imagine(model, state, action, key):
    """Original eight-step latent sampler with sliding context, no RGB round trip."""
    z, a, n, real = state
    z, a = (jnp.where(n == 32, jnp.roll(v, -1, axis=1), v) for v in (z, a))
    real = jnp.where(n == 32, jnp.maximum(real - 1, 0), real)
    n = jnp.minimum(n, 31)
    a = a.at[:, n].set(action)
    latent = bc.train.sample(model.wm, z, a, n, real, key)
    return (z.at[:, n].set(latent), a, n+1, real), latent


def return_metrics(truth, predicted):
    error = predicted - truth
    correlation = float(np.corrcoef(truth, predicted)[0, 1]) if len(truth)>1 and truth.std()>1e-8 and predicted.std()>1e-8 else None
    return dict(n=len(truth), mae=float(np.abs(error).mean()), bias=float(error.mean()),
                rmse=float(np.sqrt(np.square(error).mean())), correlation=correlation,
                mean_predicted_return=float(predicted.mean()), mean_true_return=float(truth.mean()),
                overestimate_gt1_rate=float((error > 1).mean()))


def render(out, arrays, selection, summary):
    """Saved-data-only figures/HTML: cumulative error, return scatter and evidence."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = ('new_real', 'new_generated', 'old_real', 'old_generated')
    labels = ('New head / real states', 'New head / generated states', 'Inherited head / real post-states', 'Inherited head / generated post-states')
    actual = arrays['true_reward'].cumsum(1)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), layout='constrained')
    for name, label in zip(names, labels, strict=True):
        predicted = arrays[name].cumsum(1)
        axes[0].plot(np.arange(1, 129), np.abs(predicted-actual).mean(0), label=label)
        axes[1].plot(np.arange(1, 129), (predicted-actual).mean(0), label=label)
        axes[2].scatter(actual[:, -1], predicted[:, -1], label=label, alpha=.7)
    axes[0].plot(np.arange(1, 129), np.abs(actual).mean(0), '--', label='Zero reward baseline')
    axes[0].set(title='Cumulative return MAE', xlabel='Rollout steps', ylabel='Absolute error')
    axes[1].set(title='Cumulative return bias', xlabel='Rollout steps', ylabel='Predicted minus recorded')
    axes[1].axhline(0, color='gray', ls=':')
    limits = axes[2].get_xlim()
    axes[2].plot(limits, limits, ':', color='gray')
    axes[2].set(title='128-step return', xlabel='Recorded', ylabel='Predicted')
    for axis in axes:
        axis.grid(alpha=.2); axis.legend(fontsize=7)
    for axis in axes[:2]:
        axis.axvline(64, color='gray', ls=':', alpha=.5)
    fig.suptitle(f'{len(selection)} clips / matched4 diagnostic worlds; context32, not a held-out final test')
    fig.savefig(out / 'long-return-diagnostics.png', dpi=150)
    plt.close(fig)
    rows = ''
    for horizon, data in summary['horizons'].items():
        for method, values in data['all'].items():
            rows += f'<tr><td>{horizon}</td><td>{method}</td><td>{values["mae"]:.4f}</td><td>{values["bias"]:.4f}</td><td>{values["mean_predicted_return"]:.4f}</td></tr>'
    (out / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Reward horizons64/128</title>'
        '<style>body{font:16px system-ui;max-width:1300px;margin:32px auto;padding:20px}img{width:100%}td,th{padding:9px;border-bottom:1px solid #bbb}table{border-collapse:collapse}</style>'
        '<h1>Reward model: horizons64 /128</h1><p>Frozen backbone and BC. Real replay targets were not used for fitting. '
        'Recorded actions are shared by teacher-forced and generated continuations. New reward is pre-action; inherited reward is post-state. '
        'These are reused development episodes; long clips select survivors, not all episodes.</p>'
        '<img src="long-return-diagnostics.png"><table><tr><th>Horizon</th><th>Method</th><th>Return MAE</th><th>Bias</th><th>Mean predicted return</th></tr>'
        + rows + '</table><p><a href="summary.json">Full metrics</a> · <a href="selection.json">Fixed selection</a></p>')


def run(args):
    started = time.perf_counter()
    training = json.loads((args.reward.parent / 'result.json').read_text())
    if training['status'] != 'complete':
        raise ValueError('Reward training not complete.')
    source_result = json.loads((args.source / 'result.json').read_text())
    source_plan = json.loads((args.source / 'plan.json').read_text())
    replay = json.loads((args.source / 'rgb-replay/replay.json').read_text())
    if not replay['replay_rewards_dones_positions_health_achievements_exact']:
        raise ValueError('Replay not validated.')
    if bc.file_hash(args.source / 'rgb-replay/frames.npy') != replay['frames_sha256']:
        raise ValueError('Replay RGB fingerprint mismatch.')
    episodes = source_result['episodes']
    # Select matched worlds only by saved episode lengths, before any reward inference.
    shared = [seed for seed in source_plan['diagnostic_seeds']
              if all(e['length'] >= CONTEXT + HORIZON for e in episodes if e['seed'] == seed)]
    selection = [dict(episode=i, policy=e['policy'], seed=e['seed'], length=e['length'])
                 for i, e in enumerate(episodes) if e['seed'] in shared]
    if not selection:
        raise ValueError('No matched128-step real continuations.')
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'selection.json').write_text(json.dumps(selection, indent=2) + '\n')
    model_hash, reward_hash = bc.file_hash(args.model), bc.file_hash(args.reward)
    plan = dict(model_sha256=model_hash, reward_sha256=reward_hash, context_frames=8, window=32, horizons=[64, 128],
        selection_rule='All matched diagnostic worlds with each policy length>=136, selected before reward inference; terminal reward excluded from long clips',
        selected_worlds=shared, clips=len(selection), optimizer_updates=0, fitting_data='train.npz only',
        eval_source=str(args.source), replay_frames_sha256=replay['frames_sha256'],
        actions='recorded outgoing actions shared by real/generated continuations',
        stopping='Fixed horizons, no early model-done stop; selected recorded episodes survive both horizons',
        comparison='New pre-action readout vs inherited post-state reward head; information availability differs')
    (args.out / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    model = bc.train.load_model(args.model)
    head, _ = r.load_reward(args.reward, model_hash)
    before = [bc.state_hash(model), bc.state_hash(head)]
    frames = np.load(args.source / 'rgb-replay/frames.npy', mmap_mode='r', allow_pickle=False)
    latents = encode_replay(model, frames)
    with np.load(args.source / 'transitions.npz', allow_pickle=False) as archive:
        traces = {k: archive[k] for k in archive.files}
    external, external_arrays = real_episode_metrics(model, head, latents, traces, episodes)
    np.savez_compressed(args.out / 'real-episode-predictions.npz', **external_arrays)
    indices = np.asarray([s['episode'] for s in selection])
    real_z = np.swapaxes(latents[:CONTEXT+HORIZON, indices], 0, 1)
    incoming = np.concatenate((np.zeros((1, len(indices)), np.int32), traces['actions'][:CONTEXT+HORIZON-1, indices]), 0).T
    actions = traces['actions'][CONTEXT-1:CONTEXT-1+HORIZON, indices].T
    targets = traces['rewards'][CONTEXT-1:CONTEXT-1+HORIZON, indices].T
    assert not traces['done'][CONTEXT-1:CONTEXT-1+HORIZON, indices].any()
    z = jnp.zeros((len(indices), 32, 4, 4, 32)).at[:, :CONTEXT].set(jnp.asarray(real_z[:, :CONTEXT]))
    a = jnp.zeros((len(indices), 32), jnp.int32).at[:, :CONTEXT].set(jnp.asarray(incoming[:, :CONTEXT]))
    real_state = generated_state = (z, a, jnp.int32(CONTEXT), jnp.int32(CONTEXT))
    arrays = dict(true_reward=targets, actions=actions)
    collected = {k: [] for k in ('new_real', 'new_generated', 'old_real', 'old_generated', 'done_real', 'done_generated', 'latent_mse')}
    for i in range(HORIZON):
        action = jnp.asarray(actions[:, i])
        key = jax.random.fold_in(jax.random.key(318), i)
        real_pre = state_read(model, head, real_state, action, key)
        gen_pre = state_read(model, head, generated_state, action, key)
        real_state = append_real(real_state, jnp.asarray(real_z[:, CONTEXT+i]), action)
        generated_state, generated_z = imagine(model, generated_state, action, jax.random.fold_in(jax.random.key(827), i))
        real_post = state_read(model, head, real_state, action, jax.random.fold_in(key, 1))
        gen_post = state_read(model, head, generated_state, action, jax.random.fold_in(key, 1))
        for name, value in zip(('new_real', 'new_generated', 'old_real', 'old_generated', 'done_real', 'done_generated'),
                (real_pre[0], gen_pre[0], real_post[1], gen_post[1], real_pre[2], gen_pre[2]), strict=True):
            collected[name].append(np.asarray(value))
        collected['latent_mse'].append(np.asarray(jnp.square(generated_z - real_z[:, CONTEXT+i]).mean((1, 2, 3))))
        if (i+1) % 32 == 0:
            print(f'[reward long] {i+1}/128, clips={len(indices)}', flush=True)
    arrays.update({k: np.stack(v, 1) for k, v in collected.items()})
    assert all(np.isfinite(v).all() for v in arrays.values())
    np.savez_compressed(args.out / 'long-predictions.npz', **arrays)
    summary = dict(external_real_steps=external, horizons={}, limitations=[
        'Small reused real development set; no fitting or checkpoint selection from these targets',
        'Matched long-cohort selection excludes early deaths; only4 worlds/12 clips',
        'Imagined errors combine state-generation drift and readout extrapolation; no RL utility established yet',
        '64-step results are the exact prefix of the same128-step rollout, not independent samples'])
    groups = {'all': np.ones(len(selection), bool)}
    groups.update({name: np.asarray([s['policy'] == name for s in selection]) for name in source_plan['policies']})
    for horizon in (64, 128):
        truth = targets[:, :horizon].sum(1, dtype=np.float64)
        methods = {name: arrays[name][:, :horizon].sum(1, dtype=np.float64) for name in ('new_real','new_generated','old_real','old_generated')}
        methods['zero'] = np.zeros_like(truth)
        summary['horizons'][str(horizon)] = {group: {method: return_metrics(truth[mask], pred[mask])
            for method, pred in methods.items()} for group, mask in groups.items()}
        summary['horizons'][str(horizon)]['step_metrics'] = {name: r.metrics(targets[:, :horizon].ravel(), arrays[name][:, :horizon].ravel())
            for name in ('new_real','new_generated','old_real','old_generated')}
        summary['horizons'][str(horizon)]['done_false_positive_rate'] = {name: float((arrays[name][:, :horizon] > .5).mean())
            for name in ('done_real', 'done_generated')}
    after = [bc.state_hash(model), bc.state_hash(head)]
    assert before == after and bc.file_hash(args.model) == model_hash and bc.file_hash(args.reward) == reward_hash
    summary.update(status='complete', optimizer_updates=0, state_hash_before=before, state_hash_after=after,
                   elapsed_s=time.perf_counter()-started, clips=len(selection), worlds=len(shared))
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    render(args.out, arrays, selection, summary)
    print(json.dumps({h: summary['horizons'][h]['all'] for h in ('64','128')}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('runs/original-ft-full-seed0/model.npz'))
    parser.add_argument('--reward', type=Path, default=Path('runs/reward-twohot-full-seed0/reward.npz'))
    parser.add_argument('--source', type=Path, default=Path('runs/bc-real-diagnostic-seeds910000'))
    parser.add_argument('--out', type=Path, default=Path('runs/reward-twohot-full-seed0/evaluation'))
    run(parser.parse_args())
