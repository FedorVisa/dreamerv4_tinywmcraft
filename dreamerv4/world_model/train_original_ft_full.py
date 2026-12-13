"""Train fresh dynamics on all source streams with the selected frozen OriginalFT.

Reuses verified raw split caches, restores original stream order, then fits full-train
normalization. No internal validation or RGB re-encoding. Uses train.py's unchanged
loss, RNG schedule, optimizer and trace/checkpoint implementation.
"""
from dreamerv4.sources import source_file
import argparse
import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path

from dreamerv4.world_model import train
from dreamerv4.data.cache_latents import channel_statistics, file_hash, load_cache, memory_snapshot
from dreamerv4.world_model.original_ft_tokenizer import KIND, load_tokenizer

np, jnp, jax, nnx = train.np, train.jnp, train.jax, train.nnx
SCOPE = 'All source streams used for dynamics and normalization; no internal validation. External development evaluation is reused.'


def merge_streams(path, arrays, groups, block_times=32):
    """Write raw [time, original stream, ...] memmap and verify every copied block."""
    if block_times < 1 or len(arrays) != len(groups) or not arrays:
        raise ValueError('Expected corresponding arrays/ID groups and positive block size.')
    ids = [int(i) for group in groups for i in group]
    if sorted(ids) != list(range(len(ids))):
        raise ValueError('IDs must cover each original stream exactly once.')
    first = arrays[0]
    for array, group in zip(arrays, groups, strict=True):
        if (array.dtype != np.float32 or array.ndim != 5 or
                array.shape != (first.shape[0], len(group), *first.shape[2:])):
            raise ValueError('Raw cache shapes/dtypes disagree.')
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    full = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32,
                                    shape=(len(first), len(ids), *first.shape[2:]))
    for start in range(0, len(first), block_times):
        stop = min(start + block_times, len(first))
        for array, group in zip(arrays, groups, strict=True):
            full[start:stop, group] = array[start:stop]
            if not np.array_equal(full[start:stop, group], array[start:stop]):
                raise ValueError('Full-cache stream mapping failed.')
    full.flush()
    del full
    return np.load(path, mmap_mode='r', allow_pickle=False)


def run(args):
    """Validate sources, build full cache, train only dynamics, and save provenance."""
    started = time.perf_counter()
    cfg = train.Config()
    device = jax.devices('gpu')[0]
    checkpoint = args.source / 'tokenizer.npz'
    source_hash = file_hash(checkpoint)
    tok = load_tokenizer(checkpoint, cfg=cfg)
    with np.load(args.data, allow_pickle=False) as archive:
        steps, streams = archive['actions'].shape
        if (steps, streams) != (2000, 250) or steps * streams > train.BUDGET:
            raise ValueError('Expected the original 500000-transition source dataset.')
        split, train_ids, val_ids = train.load_split(args.data, args.split, streams)
        old_manifest, raw_train, raw_val, _, _ = load_cache(
            args.source / 'latent-cache', checkpoint, split)
        if raw_train.shape[0] != steps + 1 or raw_val.shape[0] != steps + 1:
            raise ValueError('Cache/label time axes disagree.')
        labels = train.incoming_labels(archive, np.arange(streams, dtype=np.int32))
    args.out.mkdir(parents=True, exist_ok=False)
    status_path = args.out / 'status.json'
    status_path.write_text(json.dumps(dict(status='preparing_full_cache')) + '\n')
    source = args.out / 'source'
    source.mkdir()
    names = ('train_original_ft_full.py', 'train.py', 'cache_latents.py',
             'original_ft_tokenizer.py', 'kernels.py', 'training_trace.py', 'eval.py')
    for name in names:
        shutil.copyfile(source_file(name), source / name)
    (source / 'sha256.json').write_text(json.dumps({n: file_hash(source_file(n)) for n in names}, indent=2) + '\n')
    cache_dir = args.out / 'latent-cache'
    cache_dir.mkdir()
    print('[cache] restoring all250 original stream IDs from verified raw225/raw25 caches', flush=True)
    full = merge_streams(cache_dir / 'train.npy', (raw_train, raw_val), (train_ids, val_ids))
    mean, std, count, value_range = channel_statistics(full)
    if count != (steps + 1) * streams * train.LAT ** 2:
        raise ValueError('Full-train normalization count mismatch.')
    train.atomic_save_npz(cache_dir / 'statistics.npz', mean=mean, std=std, count=np.int64(count))
    full_split = dict(version=1, mode='all_source_train', axis=1, unit='packed_stream',
                      source=split['source'], train_stream_ids=list(range(streams)), validation_stream_ids=[])
    manifest = dict(version=1, status='complete', representation='raw_float32',
                    tokenizer_sha256=source_hash, tokenizer_path=str(checkpoint), tokenizer_kind=KIND,
                    split=full_split, source_split=split, source_cache_manifest_sha256=file_hash(
                        args.source / 'latent-cache' / 'manifest.json'),
                    source_arrays=old_manifest['arrays'],
                    arrays=dict(train=dict(shape=list(full.shape), dtype=str(full.dtype),
                                           payload_bytes=full.nbytes, sha256=file_hash(cache_dir / 'train.npy'))),
                    normalization=dict(fit_subset='all250_train_only', count_per_channel=count,
                                       raw_value_range=value_range),
                    statistics_sha256=file_hash(cache_dir / 'statistics.npz'), validation_scope=SCOPE)
    (cache_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    # Keep Model construction order identical to the native seed0 training recipe.
    model = train.Model(nnx.Rngs(cfg.seed))
    model.tok = tok
    tok.mean[...], tok.std[...] = jnp.asarray(mean), jnp.asarray(std)
    tok_meta = train.load_meta(checkpoint) | dict(split=full_split, source_split=split,
        latent_statistics='fitted_train_only', normalization_count_per_channel=count,
        statistics_sha256=manifest['statistics_sha256'], raw_tokenizer_sha256=source_hash,
        validation_scope=SCOPE)
    train.save_model_checkpoint(tok, args.out / 'tokenizer-normalized.npz', tok_meta)
    z = (jnp.asarray(full) - tok.mean[...]) / tok.std[...]
    jax.block_until_ready(z)
    memory = dict(cache_resident=memory_snapshot(device))
    print(f'[cache] {full.shape}, {full.nbytes / 2**20:.2f} MiB; statistics count/channel={count}', flush=True)
    print('[memory]', json.dumps(memory), flush=True)
    trace_path = args.out / 'traces' / 'world_model.csv'
    fit_started = time.perf_counter()

    def metadata(completed):
        """Describe this full-train dynamics run without inventing validation scores."""
        return dict(stage='world_model', completed_steps=completed, total_steps=cfg.wm_steps,
                    tokenizer_kind=KIND, cfg=asdict(cfg), split=full_split,
                    validation_scope=SCOPE, validation_one_batch=None,
                    train_s=round(time.perf_counter() - started, 1),
                    timing_scope='Current cache preparation and dynamics only; prior tokenizer/head/decoder training excluded. Not a complete contest training budget.',
                    tokenizer_checkpoint=str(checkpoint), tokenizer_sha256=source_hash,
                    latent_cache=str(cache_dir), cache_manifest_sha256=file_hash(cache_dir / 'manifest.json'),
                    trace_dir=str(trace_path.parent), tracking=None)

    def save_checkpoint(wm, opt, completed):
        """Save recoverable optimizer/model state and actual training-memory counters."""
        model.wm = wm
        train.save_model_checkpoint(model, args.out / 'checkpoints' / f'model-step{completed:05d}.npz',
                                    metadata(completed), optimizer_state=opt)
        memory[f'step{completed}'] = memory_snapshot(device)
        (args.out / 'memory-report.json').write_text(json.dumps(memory, indent=2) + '\n')
        status_path.write_text(json.dumps(dict(status='training', completed_steps=completed,
                                              total_steps=cfg.wm_steps)) + '\n')
        print(f'[checkpoint] step {completed}/{cfg.wm_steps}', flush=True)

    status_path.write_text(json.dumps(dict(status='training', completed_steps=0, total_steps=cfg.wm_steps)) + '\n')
    loss_fn = lambda wm, data, key, step: train.wm_loss(wm, data, key, step, cfg.wm_batch, cfg.wm_steps)
    with train.TrainingTrace(trace_path, cfg.wm_steps, log_every=100, plot_every=500) as trace:
        losses = train.fit(model.wm, loss_fn, (z, *labels), cfg.wm_steps, cfg,
                           train.optimizer(cfg.wm_steps, 100, cfg.lr, .01), trace=trace,
                           validate=None, checkpoint=save_checkpoint, checkpoint_every=1000)
    fit_s = time.perf_counter() - fit_started
    final = args.out / 'model.npz'
    train.save_model_checkpoint(model, final, metadata(cfg.wm_steps))
    if file_hash(checkpoint) != source_hash:
        raise ValueError('Source tokenizer changed during training.')
    report = dict(status='trained', optimizer_updates=len(losses), cfg=asdict(cfg),
                  first_loss=float(losses[0]), last_loss=float(losses[-1]),
                  last100_mean=float(losses[-100:].mean()), fit_s=fit_s,
                  preparation_and_fit_s=time.perf_counter() - started,
                  model_sha256=file_hash(final), source_tokenizer_unchanged=True,
                  cache_stream_mapping_exact=True, normalization_count_per_channel=count,
                  train_stream_count=streams, validation_stream_count=0,
                  validation_scope=SCOPE, evaluation_completed=False)
    (args.out / 'training-result.json').write_text(json.dumps(report, indent=2) + '\n')
    status_path.write_text(json.dumps(dict(status='trained', next_step='Full external eval.py')) + '\n')
    print('[trained]', json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/train.npz'))
    parser.add_argument('--split', type=Path, default=Path('splits/data-split-v1.json'))
    parser.add_argument('--source', type=Path, default=Path('runs/original-ft-seed0'))
    parser.add_argument('--out', type=Path, default=Path('runs/original-ft-full-seed0'))
    args = parser.parse_args()
    run(args)
