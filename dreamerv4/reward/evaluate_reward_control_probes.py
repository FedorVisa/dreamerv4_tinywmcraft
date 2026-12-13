"""Frozen common-start ranking and death-window inference. No optimizer or fitting."""
from dreamerv4.sources import source_file
import argparse
import json
import shutil
import time
from pathlib import Path
from dreamerv4.reward import evaluate_reward_long as long
from dreamerv4.reward import finetune_reward_post as post

bc, r, np, jnp, jax, nnx = post.bc, post.r, post.np, post.jnp, post.jax, post.nnx
NAMES = ('inherited_generated', 'finetuned_generated', 'done_generated',
         'inherited_teacher', 'finetuned_teacher', 'done_teacher', 'latent_mse')


@nnx.jit
def state_features(model, state, key):
    z, incoming, n, _ = state
    return bc.frozen_features(model.wm, z, incoming, key)[:, n - 1]


@nnx.jit
def read_values(model, head, features, outgoing):
    """Rewards belong to current post-state; done refers to next outgoing action."""
    fine, inherited = post.pair_logits(model, head, features, outgoing)
    hazard = jax.nn.sigmoid(model.wm.done(jnp.concatenate(
        (features, model.wm.embed(outgoing)), -1)).astype(jnp.float32)[..., 0])
    return r.decode(inherited), r.decode(fine), hazard


def repeat_batch(array, repeats):
    return jnp.asarray(np.concatenate([array] * repeats, axis=0))


def rollout(model, head, z, incoming, context_length, actions, future, repeats, seed):
    """Open-loop action replay with independent batch-row noise and teacher control.

    Reusing seed and the same batch shape for the two branches gives common random
    numbers. Teacher states receive real post-frames; generated states never do.
    Done is read before each action, reward after it. We continue past predicted
    death so raw, survival-weighted and hard-stop returns can share the same draws.
    """
    count, steps = actions.shape
    state = (repeat_batch(z, repeats), repeat_batch(incoming, repeats),
             jnp.int32(context_length), jnp.int32(context_length))
    generated = teacher = state
    base = jax.random.key(seed)
    initial_key = jax.random.fold_in(base, 10000)
    hg = ht = state_features(model, state, initial_key)
    arrays = {k: [] for k in NAMES}
    for t in range(steps):
        action = repeat_batch(actions[:, t], repeats)
        dg = read_values(model, head, hg, action)[2]
        dt = read_values(model, head, ht, action)[2]
        generated, next_z = long.imagine(model, generated, action, jax.random.fold_in(base, t))
        true_z = repeat_batch(future[:, t], repeats)
        teacher = long.append_real(teacher, true_z, action)
        feature_key = jax.random.fold_in(base, 20000 + t)
        hg = state_features(model, generated, feature_key)
        ht = state_features(model, teacher, feature_key)
        rg, fg, _ = read_values(model, head, hg, action)
        rt, ft, _ = read_values(model, head, ht, action)
        error = jnp.square(next_z - true_z).mean((1, 2, 3))
        for name, value in zip(NAMES, (rg, fg, dg, rt, ft, dt, error), strict=True):
            arrays[name].append(np.asarray(value).reshape(repeats, count).T)
    result = {k: np.stack(v, -1) for k, v in arrays.items()}
    assert all(np.isfinite(v).all() for v in result.values())
    return result


def run(args):
    started = time.perf_counter()
    plan = json.loads((args.out / 'plan.json').read_text())
    prep = json.loads((args.out / 'preparation.json').read_text())
    assert prep['status'] == 'complete' and prep['native_fork_states_equal']
    for filename, fingerprint in plan['protected_files'].items():
        if bc.file_hash(Path(filename)) != fingerprint:
            raise ValueError(f'Protected checkpoint changed: {filename}')
    for name in ('ranking', 'death'):
        filename = 'ranking.npz' if name == 'ranking' else 'death-windows.npz'
        if bc.file_hash(args.out / filename) != prep[f'{name}_sha256']:
            raise ValueError(f'Prepared input changed: {filename}')
    for name in ('evaluate_reward_control_probes.py', 'finetune_reward_post.py', 'train_reward_twohot.py'):
        shutil.copyfile(source_file(name), args.out / 'source' / name)
    model = bc.train.load_model(args.model)
    head, _ = post.load_post_head(args.reward, model, bc.file_hash(args.model))
    before = [bc.state_hash(model), bc.state_hash(head)]
    repeats = plan['model_repeats']
    rank_file = args.out / 'ranking-predictions.npz'
    if not rank_file.exists():
        with np.load(args.out / 'ranking.npz', allow_pickle=False) as d:
            data = {k: d[k] for k in d.files}
        results = {k: [] for k in NAMES}
        for anchor_index, anchor in enumerate(plan['anchors']):
            branches = []
            for branch in range(2):
                branches.append(rollout(model, head, data['context_z'][anchor_index],
                    data['context_actions'][anchor_index], data['context_length'][anchor_index],
                    data['actions'][anchor_index, :, branch], data['future_z'][anchor_index, :, branch],
                    repeats, 20261208 + anchor_index))
            for name in NAMES:
                results[name].append(np.stack([v[name] for v in branches], axis=2))
            print(f'[ranking] anchor={anchor}, 10 pairs x {repeats} samples complete', flush=True)
        np.savez_compressed(rank_file, **{k: np.stack(v) for k, v in results.items()})
    death_file = args.out / 'death-predictions.npz'
    if not death_file.exists():
        with np.load(args.out / 'death-windows.npz', allow_pickle=False) as d:
            data = {k: d[k] for k in d.files}
        results = {k: np.zeros((len(data['horizon']), repeats, 48), np.float32) for k in NAMES}
        groups = sorted(set(zip(map(int, data['horizon']), map(int, data['context_length']))))
        for horizon, context in groups:
            indices = np.flatnonzero((data['horizon'] == horizon) & (data['context_length'] == context))
            for offset in range(0, len(indices), args.batch):
                block = indices[offset:offset + args.batch]
                # Pad only inference rows to keep one bounded batch shape; discard padding.
                padded = np.pad(block, (0, args.batch - len(block)), mode='edge')
                steps = horizon + plan['death_tail']
                values = rollout(model, head, data['context_z'][padded], data['context_actions'][padded],
                    context, data['actions'][padded, :steps], data['future_z'][padded, :steps],
                    repeats, 30261208 + horizon * 10000 + context * 100 + offset)
                for name in NAMES:
                    results[name][block, :, :steps] = values[name][:len(block)]
                print(f'[death] H={horizon}, context={context}, {min(offset+args.batch,len(indices))}/{len(indices)} windows', flush=True)
        np.savez_compressed(death_file, **results)
    after = [bc.state_hash(model), bc.state_hash(head)]
    assert before == after, 'Evaluation mutated frozen modules.'
    for filename, fingerprint in plan['protected_files'].items():
        assert bc.file_hash(Path(filename)) == fingerprint
    result = dict(status='complete', optimizer_updates=0, frozen_state_before=before, frozen_state_after=after,
        protected_files_unchanged=True, elapsed_s=time.perf_counter()-started,
        source_sha256={v.name: bc.file_hash(v) for v in (args.out/'source').iterdir()},
        output_sha256={v.name: bc.file_hash(v) for v in (rank_file, death_file)})
    (args.out / 'inference.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/reward-control-probes-seed20261208'))
    parser.add_argument('--model', type=Path, default=Path('runs/original-ft-full-seed0/model.npz'))
    parser.add_argument('--reward', type=Path, default=Path('runs/reward-post-ft-full-seed0/reward.npz'))
    parser.add_argument('--batch', type=int, default=16)
    run(parser.parse_args())
