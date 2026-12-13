"""Full-data tokenizer with a learned HUD-codebook auxiliary head.

Targets are exact RGB patch categories fitted ONLY from train.npz. No evaluator
templates, renderer, digit parser or eval labels enter any optimizer update.
Only the joint arm is run. Its auxiliary CE reaches the fresh encoder.
"""
import argparse
import csv
import json
import time
from pathlib import Path

from dreamerv4.world_model import train
from dreamerv4.world_model.tokenizer_experiments import decode_frames, file_hash, state_hash
from dreamerv4.training_trace import TrainingTrace

jax, jnp, nnx, np, optax = train.jax, train.jnp, train.nnx, train.np, train.optax


def hud_patches(frames, slot):
    row, col = divmod(slot, 9)
    return np.ascontiguousarray(frames[..., 49 + 7 * row:56 + 7 * row, 7 * col:7 * (col + 1), :]).reshape(-1, 147)


def patch_keys(patches):
    return np.ascontiguousarray(patches).reshape(-1, 147).view(np.dtype('V147')).reshape(-1)


def fit_codebook(frames, output):
    """Learn per-slot pixel dictionaries and category IDs from all source frames."""
    labels = np.empty(frames.shape[:2] + (16,), np.uint8)
    banks, frequencies = [], []
    for slot in range(16):
        unique, inverse, counts = np.unique(patch_keys(hud_patches(frames, slot)), return_inverse=True, return_counts=True)
        if len(unique) > 32:
            raise ValueError(f'Slot{slot} has {len(unique)} exact RGB variants; inspect before using categorical targets')
        labels[..., slot] = inverse.reshape(frames.shape[:2])
        banks.append(unique.view(np.uint8).reshape(-1, 7, 7, 3))
        frequencies.append(counts)
        print(f'[train-only codebook] slot{slot}: {len(unique)} pixel categories', flush=True)
    classes = max(map(len, banks))
    prototypes = np.zeros((16, classes, 7, 7, 3), np.uint8)
    mask = np.zeros((16, classes), bool)
    counts = np.zeros((16, classes), np.int64)
    for slot, bank in enumerate(banks):
        prototypes[slot, :len(bank)], mask[slot, :len(bank)], counts[slot, :len(bank)] = bank, True, frequencies[slot]
    train.atomic_save_npz(output / 'hud-codebook.npz', prototypes=prototypes, mask=mask, counts=counts)
    np.save(output / 'hud-training-labels.npy', labels)
    return labels, prototypes, mask, counts


def codebook_targets(frames, prototypes, mask):
    """Unknown external RGB patterns stay -1, never get coerced to a known class."""
    targets = np.full((len(frames), 16), -1, np.int32)
    for slot in range(16):
        bank = patch_keys(prototypes[slot, mask[slot]])
        values = patch_keys(hud_patches(frames, slot))
        index = np.searchsorted(bank, values)
        safe = np.minimum(index, len(bank) - 1)
        known = (index < len(bank)) & (bank[safe] == values)
        targets[known, slot] = index[known]
    return targets


class HUDHead(nnx.Module):
    def __init__(self, mask, seed=1):
        rng = nnx.Rngs(seed)
        self.norm = nnx.RMSNorm(512, dtype=jnp.float32, rngs=rng)
        self.hidden = train.Linear(512, 256, rngs=rng)
        self.output = train.Linear(256, int(mask.shape[1]) * 16, rngs=rng)
        self.mask = nnx.Variable(jnp.asarray(mask))

    def __call__(self, z):
        logits = self.output(nnx.gelu(self.hidden(self.norm(z.reshape(len(z), 512))))).astype(jnp.float32)
        logits = logits.reshape(len(z), 16, self.mask[...].shape[1])
        return jnp.where(self.mask[...][None], logits, -1e9)


def loss_components(tok, head, frames, labels, key, encoder_scale, weight):
    """Original RGB objective; extra CE sees only clean-input latents."""
    _, km, ks, kn = jax.random.split(key, 4)
    x, n = frames / 255., len(frames) // 3
    keep = jnp.repeat(jnp.repeat(jax.random.uniform(km, (n, 9, 9, 1)) > .5, 7, 1), 7, 2)
    noise = .2 * jax.random.uniform(ks, (len(frames) - 2 * n, 1, 1, 1)) * jax.random.normal(kn, x[2*n:].shape)
    inp = jnp.concatenate((x[:n], jnp.where(keep, x[n:2*n], .5), jnp.clip(x[2*n:] + noise, 0, 1)))
    z = tok.encode(inp * 255.)
    rgb = jnp.mean((tok.decode(z) - x) ** 2)
    logits = head(train.scaled_grad(z[:n], encoder_scale))
    ce = optax.softmax_cross_entropy_with_integer_labels(logits, labels[:n]).mean()
    accuracy = (logits.argmax(-1) == labels[:n]).mean()
    return rgb + weight * ce, (rgb, ce, accuracy)


@nnx.jit
def update(tok, head, tok_opt, head_opt, frames, labels, key, encoder_scale, weight):
    (total, parts), (tok_grads, head_grads) = nnx.value_and_grad(
        loss_components, argnums=(0, 1), has_aux=True)(tok, head, frames, labels, key, encoder_scale, weight)
    # Head fits unweighted CE; lambda controls its influence on encoder only.
    head_grads = jax.tree.map(lambda g: g / weight, head_grads)
    grad_norm = jnp.sqrt(sum(jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree.leaves(tok_grads)))
    tok_opt.update(tok, tok_grads)
    head_opt.update(head, head_grads)
    return total, *parts, grad_norm


@nnx.jit
def read_head(tok, head, frames):
    return head(tok.encode(frames)).argmax(-1)


def monitor(tok, head, samples, targets, batch):
    result = {}
    for name, frames in samples.items():
        rgb = decode_frames(tok, frames, batch)
        classes = []
        for start in range(0, len(frames), batch):
            block = frames[start:start + batch]
            padded = np.pad(block, ((0, batch - len(block)), (0, 0), (0, 0), (0, 0)))
            classes.append(np.asarray(read_head(tok, head, jax.device_put(padded)))[:len(block)])
        predicted = np.concatenate(classes)
        known = targets[name] >= 0
        result[name] = dict(mse=float((((rgb.astype(np.float32) - frames) / 255.) ** 2).mean()),
                            head_known_accuracy=float((predicted[known] == targets[name][known]).mean()) if known.any() else None,
                            known_slots=int(known.sum()), unknown_slots=int((~known).sum()))
    return result


def head_optimizer(steps, lr):
    schedule = optax.join_schedules((optax.linear_schedule(0., lr, 300), optax.constant_schedule(lr),
                                    optax.linear_schedule(lr, 0., steps // 5)), (300, steps - steps // 5))
    return optax.chain(optax.clip_by_global_norm(1.), optax.adamw(schedule, weight_decay=0.))


def save_pair(tok, head, folder, meta):
    folder.mkdir(parents=True, exist_ok=True)
    train.save_model_checkpoint(tok, folder / 'tokenizer.npz', meta)
    train.save_model_checkpoint(head, folder / 'hud-head.npz', meta)


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    common = Path('runs/tokenizers-common-eval-seed20261207')
    with np.load(args.data, allow_pickle=False) as archive:
        original_split, _, _ = train.load_split(args.data, train.DEFAULT_SPLIT, archive['actions'].shape[1])
        print('[data] Loading all250 training streams into host RAM once.', flush=True)
        frames = archive['frames']
    if (args.out / 'hud-codebook.npz').exists():
        with np.load(args.out / 'hud-codebook.npz', allow_pickle=False) as archive:
            prototypes, mask, counts = (archive[k] for k in ('prototypes', 'mask', 'counts'))
        labels = np.load(args.out / 'hud-training-labels.npy', allow_pickle=False)
    else:
        labels, prototypes, mask, counts = fit_codebook(frames, args.out)
    assert labels.shape == frames.shape[:2] + (16,)
    cfg = train.Config(seed=0, tok_steps=args.steps, tok_batch=args.batch)
    plan = dict(cfg=train.asdict(cfg), train_streams=list(range(250)), source=original_split['source'],
                codebook_sha256=file_hash(args.out / 'hud-codebook.npz'),
                category_counts=mask.sum(1).tolist(), classes=int(mask.shape[1]),
                head='RMSNorm512 -> Linear512,256 -> GELU -> Linear256,16*K; float32 masked CE',
                category_meaning='Arbitrary IDs of exact training RGB patches, not semantic digits or eval labels',
                head_seed=1, encoder_ce_weight=args.weight, head_clean_only=True,
                head_optimizer='AdamW, wd0, same warmup/decay LR as tokenizer, separate clipping/state',
                arms=dict(joint_aux=1.),
                old_validation='All250 streams now train; previous held-out source frames cannot evaluate this run',
                external_samples=str(common), external_samples_used_for_updates=False,
                optimizer_tokenizer='Unchanged Muon/AdamW, RGB recipe,9000 steps,batch256,lr9e-4',
                limits=['Training RGB/category labels use train.npz only; no eval templates, renderer or semantic parser in fitting',
                        'Known-class head accuracy excludes external pixel patterns absent from the learned dictionary',
                        'Head predicts training category IDs; it is auxiliary and does not replace the RGB decoder',
                        'External eval samples are reused development diagnostics, not untouched final test',
                        'Changing encoder requires a new compatible cache/dynamics run; baseline is preserved'])
    plan_path = args.out / 'plan.json'
    if plan_path.exists():
        assert json.loads(plan_path.read_text()) == plan, 'Refusing incompatible resume'
    else:
        plan_path.write_text(json.dumps(plan, indent=2) + '\n')
    samples, target_ids = {}, {}
    for name in ('uniform', 'rare', 'known_probe'):
        with np.load(common / f'{name}-sample.npz', allow_pickle=False) as archive:
            samples[name] = archive['frames']
        target_ids[name] = codebook_targets(samples[name], prototypes, mask)
    np.savez_compressed(args.out / 'external-target-ids.npz', **target_ids)
    keys = jax.random.split(jax.random.key(0), args.steps)
    sampler = jax.jit(lambda key: jax.random.randint(jax.random.split(key, 4)[0], (args.batch,), 0, int(np.prod(frames.shape[:2]))))
    all_indices = np.asarray(jax.jit(jax.vmap(sampler))(keys))
    np.save(args.out / 'training-indices.npy', all_indices)
    initial_tok, initial_head, histories = None, None, {}
    for name, encoder_scale in plan['arms'].items():
        folder = args.out / name
        if (folder / 'complete.json').exists():
            completed = json.loads((folder / 'complete.json').read_text())
            assert completed['completed_steps'] == args.steps
            assert all(file_hash(folder / path) == digest for path, digest in completed['checkpoint_sha256'].items())
            if initial_tok is None:
                initial_tok, initial_head = completed['initial_tokenizer_sha256'], completed['initial_head_sha256']
            assert (initial_tok, initial_head) == (completed['initial_tokenizer_sha256'], completed['initial_head_sha256'])
            print('[resume] completed arm', name, flush=True)
            continue
        tok, head = train.Tokenizer(nnx.Rngs(0)), HUDHead(mask, seed=1)
        t_hash, h_hash = state_hash(tok), state_hash(head)
        if initial_tok is None:
            initial_tok, initial_head = t_hash, h_hash
        assert (t_hash, h_hash) == (initial_tok, initial_head)
        folder.mkdir(exist_ok=True)
        tok_opt = nnx.Optimizer(tok, train.optimizer(args.steps, 300, cfg.lr, 0.), wrt=nnx.Param)
        head_opt = nnx.Optimizer(head, head_optimizer(args.steps, cfg.lr), wrt=nnx.Param)
        history = []
        print(f'\n[arm] {name}; encoder HUD gradient scale={encoder_scale}; classes={mask.sum(1).tolist()}', flush=True)
        trial_trace = folder / ('trace-' + str(time.time_ns()))
        (args.out / 'status.json').write_text(json.dumps(dict(status='running', arm=name, trace=str(trial_trace / 'tokenizer.csv'))) + '\n')
        with (folder / 'components.csv').open('w', newline='') as handle, TrainingTrace(
                trial_trace / 'tokenizer.csv', args.steps, log_every=500, plot_every=1000) as trace:
            writer = csv.writer(handle)
            writer.writerow(('step', 'total_loss', 'rgb_mse', 'hud_ce', 'clean_head_accuracy', 'tokenizer_gradient_norm'))
            for i, index in enumerate(all_indices):
                images = train.frame_batch(frames, index)
                targets = labels.reshape(-1, 16)[index].astype(np.int32)
                values = tuple(map(float, update(tok, head, tok_opt, head_opt, jax.device_put(images), jax.device_put(targets),
                          keys[i], jnp.float32(encoder_scale), jnp.float32(args.weight))))
                assert np.isfinite(values).all(), (name, i, values)
                writer.writerow((i + 1, *values))
                trace.record(values[1])  # Same RGB metric in both traces, not differently scaled total losses.
                if (i + 1) % 1000 == 0 or i + 1 == args.steps:
                    handle.flush()
                    scores = monitor(tok, head, samples, target_ids, args.batch)
                    history.append(dict(step=i + 1, cohorts=scores))
                    (folder / 'monitor.json').write_text(json.dumps(history, indent=2) + '\n')
                    trace.validation(scores['uniform']['mse'])
                    print('[external-dev monitor]', name, i + 1, json.dumps(scores), flush=True)
                if (i + 1) % 3000 == 0 and i + 1 < args.steps:
                    save_pair(tok, head, folder / f'step{i+1:05d}', dict(stage='partial_tokenizer_hud', completed_steps=i+1))
        assert int(tok_opt.step[...]) == int(head_opt.step[...]) == args.steps
        assert state_hash(tok) != t_hash and state_hash(head) != h_hash
        assert np.all(np.asarray(tok.mean[...]) == 0) and np.all(np.asarray(tok.std[...]) == 1)
        metadata = dict(stage='tokenizer_hud_experiment', completed_steps=args.steps, cfg=train.asdict(cfg),
                        train_stream_ids=list(range(250)), latent_statistics='not_fitted',
                        encoder_hud_gradient_scale=encoder_scale, head_weight=args.weight,
                        initial_tokenizer_sha256=t_hash, initial_head_sha256=h_hash,
                        codebook_sha256=plan['codebook_sha256'], category_counts=mask.sum(1).tolist(),
                        trace_dir=str(trial_trace), source=original_split['source'])
        save_pair(tok, head, folder, metadata)
        train.save_model_checkpoint((tok, head), folder / 'final-training-state.npz', metadata, optimizer_state=(tok_opt, head_opt))
        metadata['checkpoint_sha256'] = {p: file_hash(folder / p) for p in ('tokenizer.npz', 'hud-head.npz', 'final-training-state.npz')}
        (folder / 'complete.json').write_text(json.dumps(metadata, indent=2) + '\n')
        histories[name] = history
        del tok, head, tok_opt, head_opt
    (args.out / 'verification.json').write_text(json.dumps(dict(status='training_complete', steps_per_arm=args.steps,
        total_tokenizer_updates=args.steps, total_head_updates=args.steps,
        train_only_pixel_categories=True, eval_labels_in_optimizer=False, arms=list(plan["arms"]),
        inference_tokenizer_decoder_unchanged_architecture=True, elapsed_s=time.perf_counter() - started,
        data_file=str(args.data)), indent=2) + '\n')
    (args.out / 'status.json').write_text(json.dumps(dict(status='training_complete')) + '\n')
    print('[training complete]', args.out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/train.npz'))
    parser.add_argument('--out', type=Path, default=Path('runs/tokenizer-hud-head-seed0'))
    parser.add_argument('--steps', type=int, default=9000)
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--weight', type=float, default=1e-3)
    args = parser.parse_args()
    if args.steps < 1000 or args.batch < 3 or args.weight <= 0:
        parser.error('steps>=1000, batch>=3, weight>0 required')
    run(args)
