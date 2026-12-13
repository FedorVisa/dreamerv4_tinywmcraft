"""Frozen-backbone, action-conditioned reward readout on all250 train streams."""
from dreamerv4.sources import source_file
import argparse
import csv
import json
import shutil
import time
import zipfile
import hashlib
from pathlib import Path

from dreamerv4.policy import train_bc_frozen as bc
from dreamerv4.data.cache_latents import memory_snapshot

np, jnp, jax, nnx, optax = bc.np, bc.jnp, bc.jax, bc.nnx, bc.optax
BINS, LIMIT = bc.train.RBINS, bc.train.RLIM


def twohot(rewards):
    """Linearly interpolate symlog rewards between two adjacent fixed bins."""
    y = jnp.sign(rewards) * jnp.log1p(jnp.abs(rewards))
    position = (jnp.clip(y, -LIMIT, LIMIT) + LIMIT) * ((BINS - 1) / (2 * LIMIT))
    low = jnp.clip(jnp.floor(position).astype(jnp.int32), 0, BINS - 2)
    return (jax.nn.one_hot(low, BINS) * (low + 1 - position)[..., None]
            + jax.nn.one_hot(low + 1, BINS) * (position - low)[..., None])


def decode(logits):
    """Match inherited head convention: symexp of the mean symlog-bin value."""
    y = jax.nn.softmax(logits.astype(jnp.float32)) @ jnp.linspace(-LIMIT, LIMIT, BINS)
    return jnp.sign(y) * jnp.expm1(jnp.abs(y))


class RewardHead(nnx.Module):
    def __init__(self, seed=0):
        rng = nnx.Rngs(seed)
        self.norm = nnx.RMSNorm(256, dtype=jnp.float32, rngs=rng)
        self.hidden = bc.train.Linear(256 + 17, 256, rngs=rng)
        self.output = bc.train.Linear(256, BINS, kernel_init=nnx.initializers.zeros, rngs=rng)

    def __call__(self, features, actions):
        x = jnp.concatenate((self.norm(features), jax.nn.one_hot(actions, 17)), -1)
        return self.output(nnx.gelu(self.hidden(x))).astype(jnp.float32)


def loss(head, features, actions, rewards, valid):
    """Unweighted masked mean two-hot CE; rewards are outgoing transition labels."""
    logits = head(features, actions)
    ce = -jnp.sum(twohot(rewards) * jax.nn.log_softmax(logits), -1)
    count = jnp.maximum(valid.sum(), 1)
    return (jnp.sum(jnp.where(valid, ce, 0.)) / count,
            jnp.sum(jnp.where(valid, jnp.abs(decode(logits) - rewards), 0.)) / count)


@nnx.jit
def update(head, optimizer, features, actions, rewards, valid):
    (ce, mae), grads = nnx.value_and_grad(loss, has_aux=True)(head, features, actions, rewards, valid)
    norm = optax.global_norm(grads)
    optimizer.update(head, grads)
    return ce, mae, norm


@nnx.jit
def read(head, features, actions):
    return head(features, actions)


@jax.jit
def batch_rewards(rewards, windows):
    start, stream = windows[:, 0], windows[:, 1]
    index = jnp.minimum(start[:, None] + jnp.arange(32), len(rewards) - 1)
    return rewards[index, stream[:, None]]


def average_precision(scores, events):
    """Threshold-grouped AP; tied scores share a threshold, no positive events -> None."""
    if not events.any():
        return None
    order = np.argsort(-scores, kind='stable')
    sorted_scores, events = scores[order], events[order]
    ends = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), len(events) - 1]
    positives = np.cumsum(events, dtype=np.int64)[ends]
    recall = positives / events.sum()
    return float(np.sum(np.diff(np.r_[0., recall]) * positives / (ends + 1)))


def metrics(target, prediction, terminal=None):
    """Separate magnitude/sign/event errors; event threshold0.05 declared upfront."""
    target, prediction = np.asarray(target), np.asarray(prediction)
    if not np.isfinite(target).all() or not np.isfinite(prediction).all():
        raise FloatingPointError('Nonfinite reward prediction.')
    event = np.abs(target) > 1e-6
    positive = target > 1e-6
    zero = ~event
    result = dict(n=int(target.size), mae=float(np.abs(prediction - target).mean()),
        rmse=float(np.sqrt(np.square(prediction - target).mean())), bias=float((prediction - target).mean()),
        event_support=int(event.sum()), positive_support=int(positive.sum()), negative_support=int((target < -1e-6).sum()),
        event_ap=average_precision(np.abs(prediction).ravel(), event.ravel()),
        event_sign_accuracy=float((np.sign(prediction[event]) == np.sign(target[event])).mean()) if event.any() else None,
        zero_false_positive_rate=float((prediction[zero] > .05).mean()) if zero.any() else None,
        positive_miss_rate=float((prediction[positive] <= .05).mean()) if positive.any() else None,
        zero_baseline_mae=float(np.abs(target).mean()), target_mean=float(target.mean()),
        predicted_mean=float(prediction.mean()))
    if terminal is not None and np.asarray(terminal).any():
        terminal = np.asarray(terminal, bool)
        result['terminal'] = metrics(target[terminal], prediction[terminal])
    return result


def load_reward(path, backbone_sha256):
    head = RewardHead()
    leaves, structure = jax.tree.flatten(head)
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive['meta']))
        if (meta.get('kind'), meta.get('backbone_sha256')) != ('transition_reward_twohot_v1', backbone_sha256):
            raise ValueError('Wrong reward checkpoint kind/backbone.')
        if {k for k in archive.files if k.startswith('arr_')} != {f'arr_{i}' for i in range(len(leaves))}:
            raise ValueError('Reward state schema mismatch.')
        values = [archive[f'arr_{i}'] for i in range(len(leaves))]
        for value, expected in zip(values, leaves, strict=True):
            if value.shape != expected.shape or value.dtype != expected.dtype or not np.isfinite(value).all():
                raise ValueError('Invalid reward state.')
    return jax.tree.unflatten(structure, [jnp.asarray(v) for v in values]), meta


def diagnose(model, head, raw, actions, rewards, windows, batch=64, seed=817):
    """Read-only measurements on specified windows; each valid target is retained."""
    predicted, targets, losses, coordinates = [], [], [], []
    for offset in range(0, len(windows), batch):
        block = windows[offset:offset + batch]
        padded = np.pad(block, ((0, batch - len(block)), (0, 0)))
        active = jnp.arange(batch) < len(block)
        z, incoming, action, valid = bc.make_batch(raw, actions, model.tok.mean[...], model.tok.std[...], jnp.asarray(padded), active)
        r = batch_rewards(rewards, jnp.asarray(padded))
        h = bc.frozen_features(model.wm, z, incoming, jax.random.fold_in(jax.random.key(seed), offset))
        logits = read(head, h, action)
        ce = -jnp.sum(twohot(r) * jax.nn.log_softmax(logits), -1)
        pred, truth, ce, mask = map(np.asarray, (decode(logits), r, ce, valid))
        predicted.append(pred[mask]); targets.append(truth[mask]); losses.append(ce[mask])
        times = padded[:, 0, None] + np.arange(32)
        streams = np.broadcast_to(padded[:, 1, None], times.shape)
        coordinates.append(np.stack((times[mask], streams[mask]), -1))
    predicted, targets, losses, coordinates = map(np.concatenate, (predicted, targets, losses, coordinates))
    result = metrics(targets, predicted)
    result['ce'] = float(losses.mean(dtype=np.float64))
    return result, dict(prediction=predicted, target=targets, ce=losses, coordinates=coordinates)


def run(args):
    """Validate the all-source cache; fit only a new reward head for a fixed budget."""
    started = time.perf_counter()
    if args.steps < 2 or args.batch < 1:
        raise ValueError('Expected positive batch and steps>=2.')
    cache = args.model.parent / 'latent-cache'
    manifest = json.loads((cache / 'manifest.json').read_text())
    if manifest['split']['train_stream_ids'] != list(range(250)) or manifest['split']['validation_stream_ids']:
        raise ValueError('Expected all250 streams, no holdout.')
    if bc.file_hash(cache / 'train.npy') != manifest['arrays']['train']['sha256']:
        raise ValueError('Cache fingerprint mismatch.')
    if bc.file_hash(cache / 'statistics.npz') != manifest['statistics_sha256']:
        raise ValueError('Normalization file mismatch.')
    with zipfile.ZipFile(args.data) as archive:
        crc = {Path(v.filename).stem: f'{v.CRC:08x}' for v in archive.infolist()}
    source = manifest['split']['source']
    with np.load(args.data, allow_pickle=False) as archive:
        meta_hash = hashlib.sha256(str(archive['meta']).encode()).hexdigest()
        actions, rewards = archive['actions'].astype(np.int32), archive['rewards']
        deaths = archive['dones'].astype(bool)
        boundary = deaths | archive['truncated'].astype(bool)
    if (args.data.stat().st_size != source['size_bytes'] or crc != source['array_crc32'] or meta_hash != source['meta_sha256']):
        raise ValueError('Dataset/cache mismatch.')
    if actions.shape != (2000, 250) or not np.isfinite(rewards).all():
        raise ValueError('Unexpected source rewards/actions.')
    windows = bc.episode_windows(actions, boundary)
    backbone_hash = bc.file_hash(args.model)
    if bc.train.load_meta(args.model)['split'] != manifest['split']:
        raise ValueError('Model/cache split provenance mismatch.')
    model = bc.train.load_model(args.model)
    with np.load(cache / 'statistics.npz', allow_pickle=False) as stats:
        np.testing.assert_array_equal(np.asarray(model.tok.mean[...]), stats['mean'])
        np.testing.assert_array_equal(np.asarray(model.tok.std[...]), stats['std'])
    protected = {str(p): bc.file_hash(p) for p in (args.model, args.bc_policy)}
    model_before = bc.state_hash(model)
    head = RewardHead(args.seed)
    head_before = bc.state_hash(head)
    warmup = min(100, max(1, args.steps // 10))
    schedule = optax.warmup_cosine_decay_schedule(0., args.lr, warmup, args.steps, end_value=args.lr * .1)
    optimizer = nnx.Optimizer(head, optax.chain(optax.clip_by_global_norm(1.), optax.adamw(schedule, weight_decay=0.)), wrt=nnx.Param)
    raw_host = np.load(cache / 'train.npy', mmap_mode='r', allow_pickle=False)
    if raw_host.shape != (2001, 250, 4, 4, 32) or raw_host.dtype != np.float32:
        raise ValueError('Raw cache layout mismatch.')
    raw, a_gpu, r_gpu = jax.device_put(np.asarray(raw_host)), jnp.asarray(actions), jnp.asarray(rewards)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'source').mkdir()
    for name in ('train_reward_twohot.py', 'train_bc_frozen.py', 'train.py', 'original_ft_tokenizer.py', 'kernels.py'):
        shutil.copyfile(source_file(name), args.out / 'source' / name)
    plan = dict(kind='transition_reward_twohot_v1', backbone_sha256=backbone_hash, model=str(args.model),
        protected_files=protected, data_fingerprint=source, raw_cache_sha256=manifest['arrays']['train']['sha256'],
        architecture='RMSNorm256 + onehot17 -> Linear273,256 -> GELU -> Linear256,255',
        bins=BINS, symlog_limit=LIMIT, action_conditioning='outgoing action supplied only to reward head',
        total_steps=args.steps, batch_windows=args.batch, peak_lr=args.lr, warmup=warmup, seed=args.seed,
        train_streams=250, holdout_streams=0, loss='unweighted masked twohot symlog CE',
        terminal_targets_included=int(deaths.sum()), nonzero_terminal_targets=int(np.count_nonzero(rewards[deaths])),
        reward_event_threshold=.05, selection='final fixed step, not selected by diagnostic loss',
        long_evaluation='replayed real diagnostic episodes, never used for updates; horizons64/128, context32',
        updates=dict(reward=True, tokenizer=False, dynamics=False, policy=False))
    (args.out / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    np.save(args.out / 'windows.npy', windows)
    ids = np.random.default_rng(20261208).choice(len(windows), min(256, len(windows)), replace=False)
    np.save(args.out / 'diagnostic-window-ids.npy', ids)
    diagnostics = []

    def monitor(step):
        report, _ = diagnose(model, head, raw, a_gpu, r_gpu, windows[ids], args.batch)
        report['step'] = step
        diagnostics.append(report)
        (args.out / 'train-diagnostics.json').write_text(json.dumps(diagnostics, indent=2) + '\n')
        print(f'[reward train diagnostic] step={step} CE={report["ce"]:.5f} MAE={report["mae"]:.5f}', flush=True)

    monitor(0)
    rng = np.random.default_rng(args.seed)
    order, cursor, seen = rng.permutation(len(windows)), 0, 0
    fit_started = time.perf_counter()
    with (args.out / 'components.csv').open('x', newline='') as handle, bc.train.TrainingTrace(
            args.out / 'traces/reward.csv', args.steps, log_every=100, plot_every=1000) as trace:
        writer = csv.writer(handle)
        writer.writerow(['step', 'ce', 'mae', 'grad_norm', 'lr', 'valid_targets'])
        for i in range(args.steps):
            if cursor == len(order):
                order, cursor = rng.permutation(len(windows)), 0
            selected = order[cursor:cursor + args.batch]
            cursor += len(selected)
            block = jnp.asarray(np.pad(windows[selected], ((0, args.batch - len(selected)), (0, 0))))
            z, incoming, action, valid = bc.make_batch(raw, a_gpu, model.tok.mean[...], model.tok.std[...], block, jnp.arange(args.batch) < len(selected))
            targets = batch_rewards(r_gpu, block)
            h = bc.frozen_features(model.wm, z, incoming, jax.random.fold_in(jax.random.key(args.seed), i))
            values = np.asarray(update(head, optimizer, h, action, targets, valid), np.float64)
            if not np.isfinite(values).all():
                raise FloatingPointError('Nonfinite reward update.')
            count = int(valid.sum()); seen += count
            writer.writerow([i + 1, *values.tolist(), float(schedule(i)), count])
            trace.record(values[0])
            if (i + 1) % 100 == 0:
                handle.flush()
            if (i + 1) % 2000 == 0 or i + 1 == args.steps:
                bc.train.save_model_checkpoint(head, args.out / f'checkpoints/reward-step{i+1:05d}.npz',
                    dict(plan, completed_steps=i + 1), optimizer_state=optimizer)
                monitor(i + 1)
    fit_s = time.perf_counter() - fit_started
    bc.train.save_model_checkpoint(head, args.out / 'reward.npz', dict(plan, completed_steps=args.steps), optimizer_state=optimizer)
    full, predictions = diagnose(model, head, raw, a_gpu, r_gpu, windows, args.batch, seed=991)
    coords = predictions['coordinates']
    full = dict(full, **{'terminal': metrics(predictions['target'][deaths[coords[:, 0], coords[:, 1]]],
                                             predictions['prediction'][deaths[coords[:, 0], coords[:, 1]]])})
    np.savez_compressed(args.out / 'full-train-predictions.npz', **predictions)
    restored, _ = load_reward(args.out / 'reward.npz', backbone_hash)
    np.testing.assert_array_equal(np.asarray(read(head, h, action)), np.asarray(read(restored, h, action)))
    model_after = bc.state_hash(model)
    assert model_before == model_after and bc.state_hash(head) != head_before
    assert all(bc.file_hash(p) == digest for p, digest in protected.items())
    assert int(optimizer.step[...]) == args.steps and full['n'] == 500000
    result = dict(status='complete', optimizer_updates=args.steps, seen_targets=seen, fit_s=fit_s,
        total_s=time.perf_counter()-started, full_train=full, frozen_before=model_before, frozen_after=model_after,
        protected_files_unchanged=True, reward_roundtrip_exact=True, reward_sha256=bc.file_hash(args.out / 'reward.npz'),
        memory=memory_snapshot(jax.devices('gpu')[0]))
    (args.out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('runs/original-ft-full-seed0/model.npz'))
    parser.add_argument('--bc-policy', type=Path, default=Path('runs/bc-frozen-original-ft-full-seed0-10000/policy.npz'))
    parser.add_argument('--data', type=Path, default=Path('data/train.npz'))
    parser.add_argument('--out', type=Path, default=Path('runs/reward-twohot-full-seed0'))
    parser.add_argument('--steps', type=int, default=10000)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--seed', type=int, default=0)
    run(parser.parse_args())
