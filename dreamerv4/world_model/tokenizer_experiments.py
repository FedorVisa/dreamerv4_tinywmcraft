"""Shared hashing, parameter filters and reconstruction utilities."""
import hashlib
from pathlib import Path

from dreamerv4.world_model import train

jax, jnp, nnx, np = train.jax, train.jnp, train.nnx, train.np


def file_hash(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def state_hash(module):
    digest = hashlib.sha256()
    for leaf in jax.tree.leaves(nnx.state(module)):
        value = np.asarray(leaf)
        digest.update(str((value.shape, value.dtype)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def decoder_parameters(path, value):
    return isinstance(value, nnx.Param) and path[0] in ('dec', 'tile', 'bias')


@nnx.jit
def reconstruct(tok, frames):
    return tok.decode(tok.encode(frames))


def decode_frames(tok, frames, batch):
    result = np.empty(frames.shape, np.uint8)
    for start in range(0, len(frames), batch):
        block = frames[start:start + batch]
        padded = np.pad(block, ((0, batch - len(block)), (0, 0), (0, 0), (0, 0)))
        decoded = np.asarray(reconstruct(tok, jax.device_put(padded)))[:len(block)]
        assert np.isfinite(decoded).all()
        result[start:start + len(block)] = np.clip(np.rint(decoded * 255), 0, 255).astype(np.uint8)
    return result
