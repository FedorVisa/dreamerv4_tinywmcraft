"""Build persistent raw latent caches and measure their full GPU residency; no training.

    python -m dreamerv4.data.cache_latents --tokenizer runs/part1_seed0/tokenizer.npz

train.npy/validation.npy keep (time, selected stream, 4, 4, 32) float32 raw
encodings. statistics.npz contains train-only per-channel mean/std. A consumer
must standardize each subset exactly once and assign the same statistics to its
tokenizer. The original tokenizer checkpoint remains unchanged.
"""
import argparse
import gc
import hashlib
import json
import resource
import shutil
import subprocess
import time
from datetime import datetime, timezone
from dataclasses import asdict
from pathlib import Path

from dreamerv4.world_model import train

jax, jnp, np = train.jax, train.jnp, train.np


def file_hash(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def channel_statistics(latents, block_frames=4096):
    """Stable float64 population moments over frames/spatial cells, one result per channel.

    Only the train cache is passed when fitting normalization. Blocks bound RAM use;
    finite-value checks cover every element, not a sample.
    """
    if block_frames < 1:
        raise ValueError('Statistics block size must be positive.')
    flat = latents.reshape(-1, train.LAT, train.LAT, train.TOK)
    count, mean, m2 = 0, np.zeros(train.TOK, np.float64), np.zeros(train.TOK, np.float64)
    low, high = float('inf'), -float('inf')
    for start in range(0, len(flat), block_frames):
        values = np.asarray(flat[start:start + block_frames], dtype=np.float64).reshape(-1, train.TOK)
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite latents in cache.')
        n = len(values)
        block_mean = values.mean(0)
        delta = block_mean - mean
        total = count + n
        m2 += np.square(values - block_mean).sum(0) + delta ** 2 * count * n / total
        mean += delta * n / total
        count = total
        low, high = min(low, float(values.min())), max(high, float(values.max()))
    if count == 0:
        raise ValueError('Cannot fit statistics on an empty cache.')
    std = np.sqrt(m2 / count)
    if not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError('Latent channels must have finite, positive standard deviations.')
    return mean.astype(np.float32), std.astype(np.float32), count, [low, high]


def memory_snapshot(device):
    """JAX allocator counters plus current/peak host RSS and a shared-GPU snapshot."""
    status = Path('/proc/self/status').read_text()
    rss = next(line for line in status.splitlines() if line.startswith('VmRSS:'))
    result = dict(jax={k: int(v) for k, v in device.memory_stats().items() if v is not None},
                  host_rss_bytes=int(rss.split()[1]) * 1024,
                  host_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    smi = shutil.which('nvidia-smi')
    if smi:
        try:
            result['nvidia_smi_memory_used_total_mib'] = subprocess.check_output(
                [smi, '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
                text=True, timeout=10).strip()
        except (OSError, subprocess.SubprocessError):
            result['nvidia_smi_memory_used_total_mib'] = None
    return result


def progress_printer(label):
    started, last = time.perf_counter(), [0.0]

    def report(completed, total):
        now = time.perf_counter()
        if now - last[0] >= 5 or completed == total:
            elapsed = now - started
            rate = completed / elapsed if elapsed else 0
            print(f'[{label}] {completed}/{total} ({100 * completed / total:.1f}%) | '
                  f'{rate:.0f} frames/s | elapsed {elapsed:.1f}s', flush=True)
            last[0] = now
    return report


def load_cache(directory, checkpoint, split, verify_hashes=True):
    """Reopen raw memmaps and fitted stats, requiring exact checkpoint/split provenance."""
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    if (manifest['version'], manifest['status'], manifest['representation']) != (1, 'complete', 'raw_float32'):
        raise ValueError('Cache is incomplete or has an unsupported representation.')
    if manifest['tokenizer_sha256'] != file_hash(checkpoint) or manifest['split'] != split:
        raise ValueError('Cache tokenizer or dataset split mismatch.')
    arrays = []
    for name in ('train', 'validation'):
        path = directory / f'{name}.npy'
        if verify_hashes and file_hash(path) != manifest['arrays'][name]['sha256']:
            raise ValueError(f'{name} cache hash mismatch.')
        value = np.load(path, mmap_mode='r', allow_pickle=False)
        ids = split[f'{name}_stream_ids']
        if (list(value.shape) != manifest['arrays'][name]['shape'] or value.dtype != np.float32 or
                value.ndim != 5 or value.shape[1:] != (len(ids), train.LAT, train.LAT, train.TOK)):
            raise ValueError(f'{name} cache shape/dtype mismatch.')
        arrays.append(value)
    path = directory / 'statistics.npz'
    if verify_hashes and file_hash(path) != manifest['statistics_sha256']:
        raise ValueError('Cache statistics hash mismatch.')
    with np.load(path, allow_pickle=False) as archive:
        mean, std = archive['mean'], archive['std']
        count = int(archive['count'])
    expected_count = int(np.prod(arrays[0].shape[:-1]))
    if arrays[0].shape[0] != arrays[1].shape[0]:
        raise ValueError('Train/validation caches have different time dimensions.')
    if (mean.shape != (train.TOK,) or std.shape != (train.TOK,) or count != expected_count or
            not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0)):
        raise ValueError('Invalid train-only normalization statistics.')
    return manifest, *arrays, mean, std


def build_cache(data_path, checkpoint, output, *, split_path=train.DEFAULT_SPLIT, batch_size=None):
    """Encode both subsets, fit train statistics, save/reopen and profile actual full GPU arrays."""
    started = time.perf_counter()
    data_path, checkpoint, output = Path(data_path), Path(checkpoint), Path(output)
    if output.exists():
        raise FileExistsError(f'Cache destination already exists; choose a new path: {output}')
    original_hash = file_hash(checkpoint)
    cfg = train.Config(**train.load_meta(checkpoint)['cfg'])
    batch_size = cfg.tok_batch if batch_size is None else batch_size
    if batch_size < 1:
        raise ValueError('Encoding batch size must be positive.')
    device = jax.devices('gpu')[0]
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    staging = output.with_name(output.name + '.partial-' + stamp)
    staging.mkdir(parents=True)
    memory, timings = {}, {}
    with np.load(data_path, allow_pickle=False) as archive:
        actions_shape = archive['actions'].shape
        split, train_ids, val_ids = train.load_split(data_path, split_path, actions_shape[1])
        tok = train.load_tokenizer(checkpoint, cfg, split)
        memory['tokenizer_loaded'] = memory_snapshot(device)
        load_start = time.perf_counter()
        print('[data] loading RGB once into host RAM', flush=True)
        frames = archive['frames']
        rgb_source_bytes = int(frames.nbytes)
        timings['load_rgb_s'] = time.perf_counter() - load_start
    memory['rgb_loaded'] = memory_snapshot(device)
    arrays, details = {}, {}
    for name, ids in [('train', train_ids), ('validation', val_ids)]:
        shape = (len(frames), len(ids), train.LAT, train.LAT, train.TOK)
        target = np.lib.format.open_memmap(staging / f'{name}.npy', mode='w+', dtype=np.float32, shape=shape)
        encode_start = time.perf_counter()
        train.encode_frames(tok, frames, batch_size, stream_ids=ids, out=target, progress=progress_printer(name))
        target.flush()
        timings[f'encode_{name}_s'] = time.perf_counter() - encode_start
        arrays[name] = target
        details[name] = dict(shape=list(shape), dtype='float32', payload_bytes=int(target.nbytes))
        memory[f'{name}_encoded'] = memory_snapshot(device)
    del frames, target
    gc.collect()
    memory['rgb_released'] = memory_snapshot(device)
    print('[statistics] fitting mean/std from all train frames and spatial cells only', flush=True)
    stats_start = time.perf_counter()
    mean, std, count, train_range = channel_statistics(arrays['train'])
    np.savez(staging / 'statistics.npz', mean=mean, std=std, count=np.int64(count))
    timings['fit_train_statistics_s'] = time.perf_counter() - stats_start
    for name in arrays:
        details[name]['sha256'] = file_hash(staging / f'{name}.npy')
    manifest = dict(version=1, status='complete', representation='raw_float32',
                    tokenizer_sha256=original_hash, tokenizer_path=str(checkpoint), cfg=asdict(cfg),
                    tokenizer_kind=getattr(tok, 'checkpoint_kind', 'standard'),
                    validation_scope=getattr(tok, 'validation_scope', 'Held-out streams for tokenizer and dynamics; packed source episode overlap remains possible.'),
                    split=split, arrays=details, encoding_batch_size=batch_size,
                    normalization=dict(fit_subset='train', axes=[0, 1, 2, 3], population=True,
                                       count_per_channel=count, mean=mean.tolist(), std=std.tolist()),
                    statistics_sha256=file_hash(staging / 'statistics.npz'))
    (staging / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    # Reopen saved bytes, not just the writer objects, before the full-cache GPU probe.
    del arrays
    gc.collect()
    manifest, raw_train, raw_val, mean, std = load_cache(staging, checkpoint, split)
    memory['cache_reopened'] = memory_snapshot(device)
    print('[memory] transferring complete train and validation caches to GPU', flush=True)
    Z, V = jax.device_put(raw_train), jax.device_put(raw_val)
    jax.block_until_ready((Z, V))
    memory['raw_cache_on_gpu'] = memory_snapshot(device)
    tok.mean[...], tok.std[...] = jnp.asarray(mean), jnp.asarray(std)
    # Match the production normalization path: no donated input buffers here.
    Z = (Z - tok.mean[...]) / tok.std[...]
    V = (V - tok.mean[...]) / tok.std[...]
    jax.block_until_ready((Z, V))
    gc.collect()
    memory['normalized_cache_on_gpu'] = memory_snapshot(device)

    @jax.jit
    def inspect(z):
        return jnp.isfinite(z).all(), z.mean((0, 1, 2, 3)), z.std((0, 1, 2, 3))

    normalized = {}
    for name, value in [('train', Z), ('validation', V)]:
        finite, observed_mean, observed_std = (np.asarray(v) for v in inspect(value))
        if not bool(finite):
            raise ValueError(f'Nonfinite standardized {name} cache.')
        normalized[name] = dict(all_finite=True, mean=observed_mean.tolist(), std=observed_std.tolist())
    np.testing.assert_allclose(normalized['train']['mean'], 0, atol=1e-3)
    np.testing.assert_allclose(normalized['train']['std'], 1, atol=1e-3)
    memory['full_cache_checked'] = memory_snapshot(device)
    if file_hash(checkpoint) != original_hash:
        raise ValueError('Tokenizer checkpoint changed while building cache.')
    report = dict(status='passed', device=str(device), device_kind=device.device_kind, jax_version=jax.__version__,
                  optimizer_updates=0, world_model_initialized=False, checkpoint_unchanged=True,
                  payload_bytes=int(Z.nbytes + V.nbytes), rgb_source_bytes=rgb_source_bytes,
                  arrays=details, raw_train_range=train_range, train_mean=mean.tolist(), train_std=std.tolist(),
                  statistics_count_per_channel=count, normalized=normalized, timings=timings, memory=memory,
                  elapsed_s=time.perf_counter() - started,
                  limits=['Only tokenizer/cache, no dynamics, optimizer state or training activations.',
                          'JAX peak counters are cumulative over this process, including encoding and checks.',
                          'nvidia-smi snapshots include other processes and are not a measured per-process peak.',
                          'Validation mean/std are diagnostic after applying train statistics, not refitted values.',
                          'Encoding timings include compilation, transfer, CPU gather and cache writes.'])
    (staging / 'memory-report.json').write_text(json.dumps(report, indent=2) + '\n')
    # Windows/WSL drive mounts lock directory renames while these files are mapped.
    # All device transfers/checks have completed, so release their host mappings first.
    del raw_train, raw_val
    gc.collect()
    staging.rename(output)
    print(json.dumps(dict(output=str(output), payload_mib=report['payload_bytes'] / 2**20,
                          elapsed_s=report['elapsed_s'], final_jax=memory['full_cache_checked']['jax']), indent=2), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/train.npz'))
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--split', type=Path, default=train.DEFAULT_SPLIT)
    parser.add_argument('--batch', type=int)
    args = parser.parse_args()
    build_cache(args.data, args.tokenizer, args.out or args.tokenizer.parent / 'latent-cache',
                split_path=args.split, batch_size=args.batch)
