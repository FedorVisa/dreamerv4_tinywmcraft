"""Frozen-encoder pixel-only HUD decoder experiment. No evaluator targets in fitting.

Train only the original_ft arm. Its HUD replaces the bottom 14 rows.
"""
from dreamerv4.sources import source_file
import argparse
import csv
import gc
import hashlib
import json
import shutil
import time
from pathlib import Path

from dreamerv4.world_model import train
from dreamerv4.world_model.compare_saved_tokenizers import load_saved
from dreamerv4.world_model.tokenizer_experiments import decoder_parameters, file_hash, state_hash, decode_frames
from dreamerv4.training_trace import TrainingTrace

jax, jnp, nnx, np, optax = train.jax, train.jnp, train.nnx, train.np, train.optax
ARMS = ('original_ft',)


def patches_to_hud(patches):
    """Arrange18 RGB7x7 patches into the two-row HUD, preserving leading axes."""
    leading = patches.shape[:-4]
    return patches.reshape(-1, 2, 9, 7, 7, 3).transpose(0, 1, 3, 2, 4, 5).reshape(leading + (14, 63, 3))


class SharedHUDDecoder(nnx.Module):
    def __init__(self, seed=17):
        rng = nnx.Rngs(seed)
        self.norm = nnx.RMSNorm(512, dtype=jnp.float32, rngs=rng)
        self.trunk = train.Linear(512, 512, rngs=rng)
        self.slots = nnx.Param(jax.random.normal(rng.params(), (18, 64)) * .02)
        self.slot_norm = nnx.RMSNorm(576, dtype=jnp.float32, rngs=rng)
        self.hidden = train.Linear(576, 256, rngs=rng)
        self.output = train.Linear(256, 147, rngs=rng)

    def __call__(self, z):
        leading = z.shape[:-3]
        z = z.reshape(-1, 512)
        feature = nnx.gelu(self.trunk(self.norm(z)))
        features = jnp.broadcast_to(feature[:, None], (len(z), 18, 512))
        slots = jnp.broadcast_to(self.slots[...][None], (len(z), 18, 64))
        hidden = nnx.gelu(self.hidden(self.slot_norm(jnp.concatenate((features, slots), -1))))
        patches = jax.nn.sigmoid(self.output(hidden).astype(jnp.float32)).reshape(leading + (18, 7, 7, 3))
        return patches_to_hud(patches)


class CompositeTokenizer(nnx.Module):
    def __init__(self, base, branch, kind):
        self.base, self.branch, self.kind = base, branch, kind

    def encode(self, frames):
        return self.base.encode(frames)

    def decode(self, z):
        original = self.base.decode(z)
        hud = self.branch.decode(z)[..., 49:, :, :] if self.kind == 'original_ft' else self.branch(z)
        return jnp.concatenate((original[..., :49, :, :], hud), axis=-3)


def read_hud_rgb(branch, z, kind):
    return branch.decode(z)[..., 49:, :, :] if kind == 'original_ft' else branch(z)


def make_update(kind, steps, lr):
    """Only original decoder Params or shared branch Params are differentiated."""
    selected = decoder_parameters if kind == 'original_ft' else nnx.Param
    schedule = optax.join_schedules((optax.linear_schedule(0., lr, 300), optax.constant_schedule(lr),
        optax.linear_schedule(lr, 0., steps // 5)), (300, steps - steps // 5))
    tx = optax.chain(optax.clip_by_global_norm(1.), optax.adamw(schedule, weight_decay=0.))

    def loss(branch, z, target):
        return jnp.mean((read_hud_rgb(branch, jax.lax.stop_gradient(z), kind) - target / 255.) ** 2)

    @nnx.jit
    def update(branch, optimizer, z, target):
        value, grads = nnx.value_and_grad(loss, argnums=nnx.DiffState(0, selected))(branch, z, target)
        norm = jnp.sqrt(sum(jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree.leaves(grads)))
        optimizer.update(branch, grads)
        return value, norm

    return update, lambda branch: nnx.Optimizer(branch, tx, wrt=selected), loss


def restore(module, path):
    leaves, structure = jax.tree.flatten(module)
    with np.load(path, allow_pickle=False) as archive:
        assert {k for k in archive.files if k.startswith('arr_')} == {f'arr_{i}' for i in range(len(leaves))}
        values = []
        for i, leaf in enumerate(leaves):
            value = archive[f'arr_{i}']
            assert value.shape == leaf.shape and value.dtype == leaf.dtype and np.isfinite(value).all()
            values.append(jax.device_put(value))
    return jax.tree.unflatten(structure, values)


def load_composite(root, arm):
    plan = json.loads((root / 'plan.json').read_text())
    assert file_hash(plan['base']) == plan['base_sha256']
    base = load_saved(dict(path=plan['base'], kind='tokenizer'))
    module = train.Tokenizer(nnx.Rngs(0)) if arm == 'original_ft' else SharedHUDDecoder(plan['branch_seed'])
    branch = restore(module, root / arm / 'decoder.npz')
    return CompositeTokenizer(base, branch, arm)


@jax.jit
def gather_latents(z, indices):
    return z[indices]


def monitor(model, samples, batch):
    result = {}
    for name, frames in samples.items():
        rgb = decode_frames(model, frames, batch)
        result[name] = float((((rgb[:, 49:].astype(np.float32) - frames[:, 49:]) / 255.) ** 2).mean())
    return result


def fit(args, base, originals):
    started = time.perf_counter()
    with np.load(args.data, allow_pickle=False) as archive:
        split, _, _ = train.load_split(args.data, train.DEFAULT_SPLIT, archive['actions'].shape[1])
        frames = archive['frames']
    assert frames.shape == (2001, 250, 63, 63, 3)
    print('[data] RGB loaded in RAM. Encoding fixed clean latents once.', flush=True)
    last_progress = -1

    def progress(done, total):
        nonlocal last_progress
        percent = int(done * 100 / total)
        if percent // 10 > last_progress // 10:
            print(f'[encode] {percent}% ({done}/{total})', flush=True)
            last_progress = percent

    host_z = train.encode_frames(base, frames, args.batch, progress=progress).reshape(-1, 4, 4, 32)
    targets = frames.reshape(-1, 63, 63, 3)[:, 49:].copy()
    del frames
    gc.collect()
    assert np.isfinite(host_z).all()
    z = jax.device_put(host_z)
    z.block_until_ready()
    cache_hash = hashlib.sha256(memoryview(host_z).cast('B')).hexdigest()
    del host_z
    gc.collect()
    keys = jax.random.split(jax.random.key(args.seed), args.steps)
    indices = np.asarray(jax.jit(jax.vmap(lambda k: jax.random.randint(k, (args.batch,), 0, len(targets))))(keys))
    np.save(args.out / 'training-indices.npy', indices)
    base_hash, encoder_hash = state_hash(base), state_hash(base.enc)
    plan = dict(base=str(args.base), base_sha256=file_hash(args.base), source=split['source'],
        steps=args.steps, batch=args.batch, seed=args.seed, branch_seed=17, lr=args.lr,
        train_streams=list(range(250)), original_checkpoints=originals,
        frozen_encoder_sha256=encoder_hash, frozen_source_sha256=base_hash,
        cache_shape=[500250, 4, 4, 32], cache_bytes=int(z.size * z.dtype.itemsize), cache_sha256=cache_hash,
        cache_storage='GPU resident; no disk latent cache needed',
        training_indices_sha256=file_hash(args.out / 'training-indices.npy'),
        arms=list(ARMS), optimizer='AdamW, wd0, clip1, warm300, decay last20%',
        objective='Mean RGB squared error over bottom14 rows, clean fixed latents only',
        source_decoder='Copied pretrained RGB decoder; only dec/tile/bias Params updated',
        map_output='Upper49 rows always from frozen source decoder',
        head_output='18 RGB7x7 patches, including two unused HUD slots; no categorical vocabulary',
        eval_used_for_updates=False, latent_statistics='source mean/std preserved',
        limits=['All250 streams used for updates; old source validation is now training',
                'External samples are repeated development diagnostics, not untouched test',
                'Successful decoding shows usable predictive information on those examples; failure is inconclusive about encoder information loss',
                'This clean reconstruction diagnostic does not establish behavior on generated/noisy latents'])
    (args.out / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    samples = {}
    common = Path('runs/tokenizers-common-eval-seed20261207')
    for name in ('uniform', 'rare', 'known_probe'):
        with np.load(common / f'{name}-sample.npz', allow_pickle=False) as archive:
            samples[name] = archive['frames']
    for kind in ARMS:
        folder = args.out / kind
        folder.mkdir()
        branch = load_saved(dict(path=str(args.base), kind='tokenizer')) if kind == 'original_ft' else SharedHUDDecoder(17)
        selected = decoder_parameters if kind == 'original_ft' else nnx.Param
        selected_before = state_hash(nnx.state(branch, selected))
        encoder_before = state_hash(branch.enc) if kind == 'original_ft' else None
        update, optimizer_factory, _ = make_update(kind, args.steps, args.lr)
        optimizer = optimizer_factory(branch)
        history = []
        model = CompositeTokenizer(base, branch, kind)
        print(f'\n[arm] {kind}, {args.steps} steps, lr{args.lr}', flush=True)
        (args.out / 'status.json').write_text(json.dumps(dict(status='training', arm=kind)) + '\n')
        with (folder / 'components.csv').open('w', newline='') as handle, TrainingTrace(
            folder / 'training.csv', args.steps, log_every=500, plot_every=1000) as trace:
            writer = csv.writer(handle)
            writer.writerow(('step', 'hud_mse', 'gradient_norm'))
            for step, index in enumerate(indices, 1):
                latent = gather_latents(z, jax.device_put(index))
                target = jax.device_put(targets[index])
                value, norm = map(float, update(branch, optimizer, latent, target))
                assert np.isfinite((value, norm)).all(), (kind, step, value, norm)
                writer.writerow((step, value, norm))
                trace.record(value)
                if step % 1000 == 0 or step == args.steps:
                    handle.flush()
                    scores = monitor(model, samples, args.batch)
                    history.append(dict(step=step, hud_mse=scores))
                    (folder / 'monitor.json').write_text(json.dumps(history, indent=2) + '\n')
                    trace.validation(scores['uniform'])
                    print('[external-dev HUD MSE]', kind, step, json.dumps(scores), flush=True)
                if step % 3000 == 0 and step < args.steps:
                    train.save_model_checkpoint(branch, folder / f'decoder-step{step:05d}.npz', dict(stage='partial_decoder_probe', completed_steps=step))
        assert int(optimizer.step[...]) == args.steps
        assert selected_before != state_hash(nnx.state(branch, selected))
        assert encoder_before is None or state_hash(branch.enc) == encoder_before
        assert state_hash(base) == base_hash
        meta = dict(stage='frozen_encoder_decoder_probe', arm=kind, completed_steps=args.steps,
            optimizer_steps=int(optimizer.step[...]), base_sha256=plan['base_sha256'], frozen_encoder_sha256=encoder_hash,
            source_state_unchanged=True, control_encoder_unchanged=encoder_before is None or state_hash(branch.enc) == encoder_before,
            initial_trainable_sha256=selected_before, final_trainable_sha256=state_hash(nnx.state(branch, selected)))
        train.save_model_checkpoint(branch, folder / 'decoder.npz', meta)
        train.save_model_checkpoint(branch, folder / 'training-state.npz', meta, optimizer_state=optimizer)
        meta['checkpoint_sha256'] = {name: file_hash(folder / name) for name in ('decoder.npz', 'training-state.npz')}
        (folder / 'complete.json').write_text(json.dumps(meta, indent=2) + '\n')
        del model, branch, optimizer
    assert state_hash(base) == base_hash
    assert all(file_hash(p) == digest for p, digest in originals.items())
    (args.out / 'training-verification.json').write_text(json.dumps(dict(status='complete', total_optimizer_steps=args.steps,
        encoder_and_source_decoder_unchanged=True, arms=list(ARMS),
        eval_targets_in_loss=False, original_checkpoints_unchanged=True, elapsed_s=time.perf_counter()-started), indent=2) + '\n')


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    protected = (args.base,)
    originals = {str(path): file_hash(path) for path in protected}
    base = load_saved(dict(path=str(args.base), kind='tokenizer'))
    assert np.all(np.asarray(base.mean[...]) == 0) and np.all(np.asarray(base.std[...]) == 1)
    source_folder = args.out / 'source'
    source_folder.mkdir()
    hashes = {}
    for filename in ('decoder_probe.py', 'train.py', 'kernels.py', 'compare_saved_tokenizers.py', 'tokenizer_experiments.py', 'training_trace.py'):
        shutil.copyfile(source_file(filename), source_folder / filename)
        hashes[filename] = file_hash(source_file(filename))
    (source_folder/'sha256.json').write_text(json.dumps(hashes, indent=2)+'\n')
    fit(args, base, originals)
    del base
    gc.collect()
    print('[complete]', args.out/'original_ft/decoder.npz', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=Path('runs/tokenizer-hud-head-seed0/joint_aux/tokenizer.npz'))
    parser.add_argument('--data', type=Path, default=Path('data/train.npz'))
    parser.add_argument('--out', type=Path, default=Path('runs/decoder-probe-joint-seed19'))
    parser.add_argument('--steps', type=int, default=9000)
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--seed', type=int, default=19)
    parser.add_argument('--lr', type=float, default=3e-4)
    args = parser.parse_args()
    if args.steps < 1000 or args.batch < 1 or args.lr <= 0:
        parser.error('steps>=1000, batch>=1, lr>0 required')
    run(args)
