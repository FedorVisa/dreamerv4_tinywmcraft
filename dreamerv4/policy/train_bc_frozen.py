"""One-step action MLE on all offline streams, with a frozen world model.

Run with the existing WSL GPU environment. No reward/value/RL updates or holdout.
Windows tile episodes into <=32-frame pieces; each outgoing action is used once
per shuffled epoch. Features at each position see only its causal window prefix.
"""
from dreamerv4.sources import source_file
import argparse
import csv
import hashlib
import json
import shutil
import time
import zipfile
from pathlib import Path

from dreamerv4.world_model import train
from dreamerv4.data.cache_latents import file_hash, memory_snapshot

np, jnp, jax, nnx, optax = train.np, train.jnp, train.jax, train.nnx, train.optax


def state_hash(module):
    """Fingerprint every parameter/variable, including tokenizer normalization."""
    digest = hashlib.sha256()
    for leaf in jax.tree.leaves(nnx.state(module)):
        value = np.asarray(leaf)
        digest.update(str((value.shape, value.dtype)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def episode_windows(actions, boundary):
    """Return [start, stream, length, reset] windows covering every action once.

    boundary[t,e] ends the transition from frame t; frame t+1 resets context.
    Chunk starts inside an episode retain their recorded incoming action.
    """
    if actions.ndim != 2 or boundary.shape != actions.shape:
        raise ValueError('Expected corresponding [time, stream] labels.')
    if not np.isin(actions, np.arange(train.ACTIONS)).all():
        raise ValueError('Action outside the categorical action space.')
    windows = []
    for stream in range(actions.shape[1]):
        cuts = np.unique(np.r_[0, np.flatnonzero(boundary[:, stream]) + 1, len(actions)])
        for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
            for start in range(int(lo), int(hi), train.WIN):
                windows.append((start, stream, min(train.WIN, int(hi) - start), int(start == lo)))
    return np.asarray(windows, np.int32)


@jax.jit
def make_batch(raw, actions, mean, std, windows, active):
    """Gather/normalize raw latents once; shift outgoing actions into inputs.

    Returns normalized z[B,32,4,4,32], incoming actions, targets, valid mask.
    End padding is future-only and never influences a preceding causal feature.
    """
    start, stream, length, reset = windows.T
    offsets = jnp.arange(train.WIN)[None]
    times = start[:, None] + offsets
    valid = (offsets < length[:, None]) & active[:, None]
    safe = jnp.minimum(times, actions.shape[0] - 1)
    z = (raw[safe, stream[:, None]] - mean) / std
    incoming = actions[jnp.maximum(safe - 1, 0), stream[:, None]]
    incoming = jnp.where((times == 0) | ((offsets == 0) & reset[:, None].astype(bool)), 0, incoming)
    targets = actions[safe, stream[:, None]]
    return (jnp.where(valid[..., None, None, None], z, 0.),
            jnp.where(valid, incoming, 0), targets, valid)


@nnx.jit
def frozen_features(wm, z, incoming, key):
    """Causal 256-d hidden summaries at CTX_SIGNAL; no actor target input."""
    tau = jnp.full(incoming.shape, train.CTX_SIGNAL)
    x = train.noised(z, tau[..., None, None, None], key)
    return jax.lax.stop_gradient(wm(x, tau, incoming, delta=0.)[1])


class PolicyHead(nnx.Module):
    """Small categorical actor; logits are FP32, linear compute is BF16."""
    def __init__(self, seed=0):
        rngs = nnx.Rngs(seed)
        self.norm = nnx.RMSNorm(train.D, dtype=jnp.float32, rngs=rngs)
        self.hidden = train.Linear(train.D, train.D, rngs=rngs)
        self.output = train.Linear(train.D, train.ACTIONS, rngs=rngs)

    def __call__(self, h):
        return self.output(nnx.gelu(self.hidden(self.norm(h)))).astype(jnp.float32)


def bc_loss(head, h, targets, valid):
    """Plain action NLL; mask only padding, with no reward/class weighting."""
    logits = head(h)
    count = jnp.maximum(valid.sum(), 1)
    ce = optax.softmax_cross_entropy_with_integer_labels(logits, targets)
    loss = jnp.sum(jnp.where(valid, ce, 0.)) / count
    accuracy = jnp.sum(valid & (logits.argmax(-1) == targets)) / count
    return loss, accuracy


@nnx.jit
def update(head, optimizer, h, targets, valid):
    """Differentiate only the head: world-model state is not an argument."""
    (loss, accuracy), grads = nnx.value_and_grad(bc_loss, has_aux=True)(head, h, targets, valid)
    norm = optax.global_norm(grads)
    optimizer.update(head, grads)
    return loss, accuracy, norm


@nnx.jit
def predict(head, h):
    """Read logits without updates, for diagnostics and checkpoint round trips."""
    return head(h)


def load_policy(path, backbone_sha256=None):
    """Restore an explicitly identified head and reject incompatible backbone."""
    head = PolicyHead()
    leaves, structure = jax.tree.flatten(head)
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive['meta']))
        if meta.get('kind') != 'frozen_bc_policy_v1':
            raise ValueError('Expected a frozen BC policy checkpoint.')
        if backbone_sha256 is not None and meta['backbone_sha256'] != backbone_sha256:
            raise ValueError('Policy was trained on a different world model.')
        if {k for k in archive.files if k.startswith('arr_')} != {f'arr_{i}' for i in range(len(leaves))}:
            raise ValueError('Policy state count mismatch.')
        values = [archive[f'arr_{i}'] for i in range(len(leaves))]
        for value, expected in zip(values, leaves, strict=True):
            if value.shape != expected.shape or value.dtype != expected.dtype or not np.isfinite(value).all():
                raise ValueError('Invalid policy state.')
    return jax.tree.unflatten(structure, [jnp.asarray(v) for v in values]), meta


def diagnostic(model, head, raw, actions, windows, batch, seed):
    """Read-only train metrics; full confusion and accuracy by context position."""
    confusion = np.zeros((train.ACTIONS, train.ACTIONS), np.int64)
    position_correct, position_count = np.zeros(train.WIN, np.int64), np.zeros(train.WIN, np.int64)
    total_loss, total = 0., 0
    for start in range(0, len(windows), batch):
        block = windows[start:start + batch]
        padded = np.pad(block, ((0, batch - len(block)), (0, 0)))
        values = make_batch(raw, actions, model.tok.mean[...], model.tok.std[...],
                            jnp.asarray(padded), jnp.arange(batch) < len(block))
        z, incoming, target, valid = values
        h = frozen_features(model.wm, z, incoming, jax.random.fold_in(jax.random.key(seed), start))
        logits = predict(head, h)
        ce = optax.softmax_cross_entropy_with_integer_labels(logits, target)
        target, valid, predicted, ce = map(np.asarray, (target, valid, logits.argmax(-1), ce))
        np.add.at(confusion, (target[valid], predicted[valid]), 1)
        total_loss += float(ce[valid].sum(dtype=np.float64))
        total += int(valid.sum())
        position_correct += ((predicted == target) & valid).sum(0)
        position_count += valid.sum(0)
    support, predicted_support = confusion.sum(1), confusion.sum(0)
    recall = np.divide(confusion.diagonal(), support, out=np.zeros(train.ACTIONS), where=support > 0)
    precision = np.divide(confusion.diagonal(), predicted_support, out=np.zeros(train.ACTIONS), where=predicted_support > 0)
    return dict(scope='train diagnostic; no held-out data', n=total, nll=total_loss / total,
                accuracy=float(confusion.trace() / total), macro_recall=float(recall[support > 0].mean()),
                per_action_support=support.tolist(), per_action_recall=recall.tolist(),
                per_action_precision=precision.tolist(), confusion=confusion.tolist(),
                position_correct=position_correct.tolist(), position_count=position_count.tolist())


def run(args):
    """Validate provenance, train the head, save artifacts, verify frozen state."""
    if args.steps < 2 or args.batch < 1 or args.lr <= 0:
        raise ValueError('Expected steps>=2, batch>=1, lr>0.')
    started = time.perf_counter()
    device = jax.devices('gpu')[0]
    backbone_hash = file_hash(args.model)
    cache = args.model.parent / 'latent-cache'
    manifest = json.loads((cache / 'manifest.json').read_text())
    model_meta = train.load_meta(args.model)
    if manifest['split'] != model_meta['split'] or manifest['split']['train_stream_ids'] != list(range(250)):
        raise ValueError('Expected the compatible all250 full-data world model/cache.')
    if manifest['split']['validation_stream_ids']:
        raise ValueError('This run does not use a holdout.')
    if file_hash(cache / 'train.npy') != manifest['arrays']['train']['sha256']:
        raise ValueError('Raw latent cache fingerprint mismatch.')
    if file_hash(cache / 'statistics.npz') != manifest['statistics_sha256']:
        raise ValueError('Statistics fingerprint mismatch.')
    source = manifest['split']['source']
    with zipfile.ZipFile(args.data) as archive:
        crc = {Path(item.filename).stem: f'{item.CRC:08x}' for item in archive.infolist()}
    with np.load(args.data, allow_pickle=False) as archive:
        meta_hash = hashlib.sha256(str(archive['meta']).encode()).hexdigest()
        actions = archive['actions'].astype(np.int32)
        boundary = archive['dones'].astype(bool) | archive['truncated'].astype(bool)
    if (args.data.stat().st_size != source['size_bytes'] or crc != source['array_crc32']
            or meta_hash != source['meta_sha256'] or actions.shape != (2000, 250)):
        raise ValueError('Source dataset/cache alignment mismatch.')
    windows = episode_windows(actions, boundary)
    if int(windows[:, 2].sum()) != actions.size:
        raise ValueError('Windows do not cover every outgoing action.')
    raw_host = np.load(cache / 'train.npy', mmap_mode='r', allow_pickle=False)
    if raw_host.shape != (2001, 250, 4, 4, 32) or raw_host.dtype != np.float32:
        raise ValueError('Unexpected raw cache shape/dtype.')
    model = train.load_model(args.model)
    with np.load(cache / 'statistics.npz', allow_pickle=False) as stats:
        np.testing.assert_array_equal(np.asarray(model.tok.mean[...]), stats['mean'])
        np.testing.assert_array_equal(np.asarray(model.tok.std[...]), stats['std'])
    frozen_before = state_hash(model)
    raw, gpu_actions = jax.device_put(np.asarray(raw_host)), jax.device_put(actions)
    head = PolicyHead(args.seed)
    head_before = state_hash(head)
    warmup = min(100, max(1, args.steps // 10))
    schedule = optax.warmup_cosine_decay_schedule(0., args.lr, warmup, args.steps, end_value=args.lr * .1)
    optimizer = nnx.Optimizer(head, optax.chain(optax.clip_by_global_norm(1.),
                              optax.adamw(schedule, weight_decay=0.)), wrt=nnx.Param)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'source').mkdir()
    source_names = ('train_bc_frozen.py', 'train.py', 'original_ft_tokenizer.py', 'kernels.py')
    for name in source_names:
        shutil.copyfile(source_file(name), args.out / 'source' / name)
    support = np.bincount(actions.ravel(), minlength=train.ACTIONS)
    freq = support / actions.size
    plan = dict(kind='frozen_bc_policy_v1', model=str(args.model), backbone_sha256=backbone_hash,
                latent_cache=str(cache), raw_cache_sha256=manifest['arrays']['train']['sha256'],
                data=str(args.data), source_fingerprint=source, seed=args.seed,
                total_steps=args.steps, batch_windows=args.batch, context=train.WIN, signal=train.CTX_SIGNAL,
                architecture='RMSNorm256 -> Linear256,256 -> GELU -> Linear256,17',
                loss='plain masked categorical action NLL; no class/reward weighting',
                optimizer=dict(name='AdamW', peak_lr=args.lr, warmup_steps=warmup, end_lr=args.lr * .1,
                               weight_decay=0., gradient_clip=1.), train_streams=250, holdout_streams=0,
                sampling='episode-bounded nonoverlapping windows, shuffled once per epoch; all positions supervised',
                windows=len(windows), targets_per_epoch=int(windows[:, 2].sum()),
                feature_prefix='Each position sees the available prefix within its <=32-frame window; not always32 frames.',
                checkpoint_selection='last predeclared step, no validation selection',
                majority_action=int(support.argmax()), majority_accuracy=float(freq.max()),
                empirical_frequency_nll=float(-(freq[freq > 0] * np.log(freq[freq > 0])).sum()),
                updates=dict(policy=True, tokenizer=False, dynamics=False, reward=False),
                source_sha256={n: file_hash(args.out / 'source' / n) for n in source_names})
    (args.out / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    np.save(args.out / 'windows.npy', windows)
    rng = np.random.default_rng(args.seed)
    diagnostic_ids = np.random.default_rng(20261207).choice(len(windows), min(256, len(windows)), replace=False)
    np.save(args.out / 'diagnostic-window-ids.npy', diagnostic_ids)
    diagnostics = []

    def monitor(step):
        result = diagnostic(model, head, raw, gpu_actions, windows[diagnostic_ids], args.batch, 817)
        result['step'] = step
        diagnostics.append(result)
        (args.out / 'train-diagnostics.json').write_text(json.dumps(diagnostics, indent=2) + '\n')
        print(f'[train diagnostic] step={step} nll={result["nll"]:.5f} accuracy={result["accuracy"]:.3%}', flush=True)

    def save(step, name):
        meta = dict(plan, completed_steps=step, frozen_state_sha256=frozen_before)
        train.save_model_checkpoint(head, args.out / name, meta, optimizer_state=optimizer)

    print(f'[BC] all250; {len(windows)} windows; {actions.size} targets/epoch; head-only {args.steps} updates', flush=True)
    monitor(0)
    order, cursor, epochs = rng.permutation(len(windows)), 0, 0
    keys = jax.random.split(jax.random.key(args.seed), args.steps)
    seen_targets = 0
    fit_started = time.perf_counter()
    with (args.out / 'components.csv').open('x', newline='') as handle, train.TrainingTrace(
            args.out / 'traces' / 'bc.csv', args.steps, log_every=100, plot_every=500) as trace:
        writer = csv.writer(handle)
        writer.writerow(['step', 'loss', 'accuracy', 'grad_norm', 'lr', 'valid_targets', 'elapsed_s'])
        for i in range(args.steps):
            if cursor == len(order):
                order, cursor, epochs = rng.permutation(len(windows)), 0, epochs + 1
            ids = order[cursor:cursor + args.batch]
            cursor += len(ids)
            block = np.pad(windows[ids], ((0, args.batch - len(ids)), (0, 0)))
            z, incoming, target, valid = make_batch(raw, gpu_actions, model.tok.mean[...], model.tok.std[...],
                                                   jnp.asarray(block), jnp.arange(args.batch) < len(ids))
            h = frozen_features(model.wm, z, incoming, keys[i])
            values = np.asarray(update(head, optimizer, h, target, valid), np.float64)
            if not np.isfinite(values).all():
                raise FloatingPointError(f'Nonfinite BC update at step{i + 1}.')
            count = int(valid.sum())
            seen_targets += count
            writer.writerow([i + 1, *values.tolist(), float(schedule(i)), count, time.perf_counter() - fit_started])
            trace.record(values[0])
            if (i + 1) % 100 == 0:
                handle.flush()
            if (i + 1) % 1000 == 0 or i + 1 == args.steps:
                save(i + 1, f'checkpoints/policy-step{i + 1:05d}.npz')
                monitor(i + 1)
    fit_s = time.perf_counter() - fit_started
    save(args.steps, 'policy.npz')
    final = diagnostic(model, head, raw, gpu_actions, windows, args.batch, 991)
    (args.out / 'full-train-metrics.json').write_text(json.dumps(final, indent=2) + '\n')
    restored, _ = load_policy(args.out / 'policy.npz', backbone_hash)
    np.testing.assert_array_equal(np.asarray(predict(head, h)), np.asarray(predict(restored, h)))
    frozen_after, head_after = state_hash(model), state_hash(head)
    if frozen_after != frozen_before or file_hash(args.model) != backbone_hash:
        raise AssertionError('Frozen world model changed.')
    if head_after == head_before or int(optimizer.step[...]) != args.steps or final['n'] != actions.size:
        raise AssertionError('Policy update or final coverage verification failed.')
    result = dict(status='complete', optimizer_updates=args.steps, seen_targets=seen_targets,
                  equivalent_target_epochs=seen_targets / actions.size, fit_s=fit_s,
                  total_s=time.perf_counter() - started, initial_train_diagnostic=diagnostics[0],
                  final_train_diagnostic=diagnostics[-1], full_train=final,
                  backbone_sha256=backbone_hash, frozen_state_before=frozen_before,
                  frozen_state_after=frozen_after, backbone_unchanged=True, policy_changed=True,
                  policy_roundtrip_exact=True, policy_sha256=file_hash(args.out / 'policy.npz'),
                  memory=memory_snapshot(device))
    (args.out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(f'[complete] {args.steps} updates; train nll={final["nll"]:.5f} accuracy={final["accuracy"]:.3%}; frozen weights exact', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('runs/original-ft-full-seed0/model.npz'))
    parser.add_argument('--data', type=Path, default=Path('data/train.npz'))
    parser.add_argument('--out', type=Path, default=Path('runs/bc-frozen-original-ft-full-seed0'))
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--seed', type=int, default=0)
    run(parser.parse_args())
