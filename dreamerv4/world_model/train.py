"""train.py: iteration 3 of the tinywmcraft world model. A tokenizer maps 63x63 Craftax frames to 4x4x32 latents: each
7x7 tile is a token, transformer blocks mix the 9x9 tiles, a stride-2 conv and residual convs reach 4x4. A transformer
with spatial attention in frames, causal attention across them and adaLN-zero on the action and each frame's noise
level (diffusion forcing) predicts the next latent by flow matching, with reward and episode-end heads. Also: the
tokenizer learns from masked and noised frames too; a shortcut loss (told the step size, one Euler step learns to land
where two half steps land); the heads' gradient into the trunk is cut to a tenth in the second half; an eighth of the
windows start a game; Muon; Pallas kernels (kernels.py). RGB frames stay in host RAM during training and encoding.
The default fixed split holds out 25 of 250 packed streams from all parameter updates and latent statistics.

    python -m dreamerv4.world_model.train --data data/train.npz --out runs/base/model.npz --seed 0

Stage boundary (run with the WSL project Python):
    python -m dreamerv4.world_model.train --tokenizer-only
    python -m dreamerv4.world_model.train --tokenizer-checkpoint runs/base/tokenizer.npz
The tokenizer stage is saved before latent statistics; continuation fits those on train only.
Add --wandb-mode online --no-local-plots for W&B curves plus local CSV (requires WSL wandb login).
"""
import argparse
import hashlib
import json
import os
import tempfile
import time
import zipfile
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_gpu_enable_triton_gemm=false")  # cuBLAS matmuls compile much faster
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # match the GPU memory probes on a shared desktop GPU
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from dreamerv4.world_model import kernels
from dreamerv4.training_trace import TrainingTrace
from dreamerv4.wandb_tracking import WandbTracker

jax.config.update("jax_default_matmul_precision", "tensorfloat32")
H = W = 63
TILE, GRID, LAT, TOK = 7, 9, 4, 32  # 7x7 pixel tiles on a 9x9 grid; latents are 4x4 tokens of 32 channels
CH, TBLOCKS, RBLOCKS = 128, 6, 4  # tokenizer width, transformer blocks at 9x9, residual blocks at 4x4
D, DEPTH, HEADS, WIN = 256, 6, 8, 32  # transformer width, blocks, heads, frames per window
ACTIONS, STEPS, CTX_SIGNAL, BUDGET = 17, 8, 0.9, 500_000
RBINS, RLIM = 255, 20.0  # reward head: two-hot over symlog(reward) in [-RLIM, RLIM]
DEFAULT_SPLIT = Path(__file__).resolve().parents[2] / "splits" / "data-split-v1.json"
TOKENIZER_ARCHITECTURE = dict(H=H, W=W, TILE=TILE, GRID=GRID, LAT=LAT, TOK=TOK,
                              CH=CH, TBLOCKS=TBLOCKS, RBLOCKS=RBLOCKS)
Linear, Conv = partial(nnx.Linear, dtype=jnp.bfloat16), partial(nnx.Conv, dtype=jnp.bfloat16)
Norm, zeros = partial(nnx.RMSNorm, dtype=jnp.float32), nnx.initializers.zeros

@dataclass(frozen=True)
class Config:
    seed: int = 0
    tok_steps: int = 9000
    tok_batch: int = 256
    wm_steps: int = 19000
    wm_batch: int = 64
    lr: float = 9e-4

def noised(z, tau, key): return tau * z + (1 - tau) * jax.random.normal(key, z.shape)

def scaled_grad(x, s): return jax.lax.stop_gradient(x) + s * (x - jax.lax.stop_gradient(x))

class ResBlock(nnx.Module):
    def __init__(self, rngs):
        self.n1, self.c1 = Norm(CH, rngs=rngs), Conv(CH, CH, (3, 3), rngs=rngs)
        self.n2, self.c2 = Norm(CH, rngs=rngs), Conv(CH, CH, (3, 3), rngs=rngs)

    def __call__(self, h):
        return h + self.c2(nnx.gelu(self.n2(self.c1(nnx.gelu(self.n1(h))))))

class TileBlock(nnx.Module):
    """Pre-norm transformer block over the 9x9 tile tokens of a frame."""
    def __init__(self, rngs):
        self.n1, self.qkv, self.o = Norm(CH, rngs=rngs), Linear(CH, 3 * CH, rngs=rngs), Linear(CH, CH, rngs=rngs)
        self.n2 = Norm(CH, rngs=rngs)
        self.mlp = nnx.Sequential(Linear(CH, 4 * CH, rngs=rngs), nnx.gelu, Linear(4 * CH, CH, rngs=rngs))
        self.pos = nnx.Param(0.02 * jax.random.normal(rngs.params(), (GRID, GRID, CH)))

    def __call__(self, h):
        h = h + self.pos[...].astype(h.dtype)
        qkv = self.qkv(self.n1(h)).reshape(-1, 1, GRID * GRID, 3 * CH)
        h = h + self.o(kernels.attention(qkv, HEADS, False).reshape(h.shape))
        return h + self.mlp(self.n2(h))

class Tokenizer(nnx.Module):
    """uint8 frames (..., 63, 63, 3) <-> standardized latents (..., 4, 4, TOK); the decoder mirrors the encoder and
    maps each 9x9 token back to its tile."""
    def __init__(self, rngs):
        tiles, res = lambda: [TileBlock(rngs) for _ in range(TBLOCKS)], lambda: [ResBlock(rngs) for _ in range(RBLOCKS)]
        down = Conv(CH, CH, (3, 3), strides=2, padding="VALID", rngs=rngs)
        up = nnx.ConvTranspose(CH, CH, (3, 3), strides=2, padding="VALID", dtype=jnp.bfloat16, rngs=rngs)
        self.enc = nnx.Sequential(Linear(3 * TILE**2, 64, rngs=rngs), nnx.gelu, Linear(64, CH, rngs=rngs), *tiles(),
                                  down, nnx.gelu, *res(), Linear(CH, TOK, rngs=rngs))
        self.dec = nnx.Sequential(Linear(TOK, CH, rngs=rngs), nnx.gelu, *res(), up, nnx.gelu, *tiles())
        self.tile = nnx.Param(nnx.initializers.lecun_normal()(rngs.params(), (TILE, TILE, CH, 3)))  # a 7x7 conv
        self.bias = nnx.Param(jnp.zeros(3))
        self.mean, self.std = nnx.Variable(jnp.zeros(TOK)), nnx.Variable(jnp.ones(TOK))

    def encode(self, frames):
        x = frames.reshape(-1, GRID, TILE, GRID, TILE, 3).swapaxes(2, 3).reshape(-1, GRID, GRID, 3 * TILE**2)
        z = (self.enc(x / 255.0).astype(jnp.float32) - self.mean[...]) / self.std[...]
        return z.reshape(frames.shape[:-3] + z.shape[1:])

    def decode(self, z):
        h = self.dec((z * self.std[...] + self.mean[...]).reshape(-1, LAT, LAT, TOK))
        x = h @ self.tile[...].astype(h.dtype).transpose(2, 0, 1, 3).reshape(CH, -1) + jnp.tile(self.bias[...], TILE**2)
        x = jax.nn.sigmoid(x.astype(jnp.float32))
        return x.reshape(-1, GRID, GRID, TILE, TILE, 3).swapaxes(2, 3).reshape(z.shape[:-3] + (H, W, 3))

class Attention(nnx.Module):
    """Attention over the tokens of each frame of x (B, L, N, D), or causally over its frames; also returns the keys
    and values. Given those of a whole window as a cache, x is the one frame at slot n."""
    def __init__(self, rngs):
        self.qkv, self.out = Linear(D, 3 * D, rngs=rngs), Linear(D, D, rngs=rngs)

    def __call__(self, x, temporal=False, cache=None, n=0):
        qkv = self.qkv(x)
        if cache is None:
            return self.out(kernels.attention(qkv, HEADS, temporal)), qkv[..., D:]
        kv = jax.lax.dynamic_update_slice_in_dim(cache, qkv[..., D:], n, axis=1)
        q, (k, v) = qkv[:, 0, :, :D].reshape(x.shape[0], -1, HEADS, D // HEADS), jnp.split(
            kv.reshape(kv.shape[:3] + (2 * HEADS, -1)), 2, axis=3)
        s = jnp.einsum("bnhd,blnhd->bnhl", q, k, preferred_element_type=jnp.float32) * (D // HEADS) ** -0.5
        p = jax.nn.softmax(jnp.where(jnp.arange(WIN) <= n, s, -1e30), -1).astype(v.dtype)
        return self.out(jnp.einsum("bnhl,blnhd->bnhd", p, v).reshape(x.shape)), kv

class Block(nnx.Module):
    """adaLN-zero: spatial attention within each frame, causal attention across frames, MLP."""
    def __init__(self, rngs):
        self.mod = Linear(D, 9 * D, kernel_init=zeros, rngs=rngs)
        self.space, self.time = Attention(rngs), Attention(rngs)
        self.mlp = nnx.Sequential(Linear(D, 2 * D, rngs=rngs), nnx.gelu, Linear(2 * D, D, rngs=rngs))

    def __call__(self, h, cond, cache=None, n=0):
        s1, b1, g1, s2, b2, g2, s3, b3, g3 = jnp.split(self.mod(cond)[:, :, None], 9, axis=-1)
        h, x = kernels.residual_norm(h, jnp.zeros_like(g1), h, s1, b1)  # the first norm, with nothing to add
        h, x = kernels.residual_norm(h, g1, self.space(x)[0], s2, b2)
        y, kv = self.time(x, True, cache, n)
        h, x = kernels.residual_norm(h, g2, y, s3, b3)
        return h + g3 * self.mlp(x), kv

class WorldModel(nnx.Module):
    """Clean latents (B, L, 4, 4, TOK) from latents noised to levels tau (B, L) under the action into each frame
    (B, L), from window slot n on, told the Euler step size delta; also each frame's mean token and the temporal keys
    and values of every block."""
    def __init__(self, rngs):
        self.inp, self.level = Linear(TOK, D, rngs=rngs), Linear(D, D, rngs=rngs)
        self.spos = nnx.Param(0.02 * jax.random.normal(rngs.params(), (LAT * LAT, D)))
        self.tpos = nnx.Param(0.02 * jax.random.normal(rngs.params(), (WIN, 1, D)))
        self.act, self.step = nnx.Embed(ACTIONS, D, rngs=rngs), nnx.Param(jnp.zeros(D))
        self.blocks = nnx.List([Block(rngs) for _ in range(DEPTH)])
        self.out = Linear(D, TOK, kernel_init=zeros, rngs=rngs)
        self.reward = nnx.Sequential(Linear(D, D, rngs=rngs), nnx.gelu, Linear(D, RBINS, kernel_init=zeros, rngs=rngs))
        self.done = nnx.Sequential(Linear(2 * D, D, rngs=rngs), nnx.gelu, Linear(D, 1, kernel_init=zeros, rngs=rngs))

    def embed(self, a):  # a one-hot matmul: the gather's gradient would be a slow scatter-add
        return (jax.nn.one_hot(a, ACTIONS) @ self.act.embedding[...]).astype(jnp.bfloat16)

    def __call__(self, x, tau, a, cache=None, n=0, delta=0.0):
        B, L = a.shape
        freqs = tau[..., None] * jnp.exp(jnp.linspace(0.0, jnp.log(1000.0), D // 2))
        cond = self.level(jnp.concatenate([jnp.sin(freqs), jnp.cos(freqs)], -1)) + self.embed(a)
        cond = (cond + STEPS * delta * self.step[...]).astype(jnp.bfloat16)
        pos = jax.lax.dynamic_slice_in_dim(self.tpos[...], n, L) + self.spos[...]
        h, kvs = self.inp(x.reshape(B, L, LAT * LAT, TOK)) + pos.astype(jnp.bfloat16) + self.embed(a)[:, :, None], []
        for block, c in zip(self.blocks, cache or [None] * DEPTH):
            h, kv = block(h, cond, c, n)
            kvs.append(kv)
        h = h * jax.lax.rsqrt(jnp.mean(jnp.square(h.astype(jnp.float32)), -1, keepdims=True) + 1e-6)
        return self.out(h).reshape(x.shape).astype(jnp.float32), h.mean(2), kvs

    def heads(self, s, a, grad=1.0):
        """Reward logits from each frame's mean token s, episode-end logits of each next transition."""
        done = self.done(jnp.concatenate([s[:, :-1], scaled_grad(self.embed(a[:, 1:]), grad)], -1))[..., 0]
        return self.reward(s).astype(jnp.float32), done.astype(jnp.float32)

class Model(nnx.Module):
    def __init__(self, rngs):
        self.tok, self.wm = Tokenizer(rngs), WorldModel(rngs)

def sample(wm, z, a, n, real, key):
    """The latent at slot n of the window z (B, WIN, ...): the past (the first `real` frames real and clean, the rest
    generated, noised to CTX_SIGNAL) runs once to cache its keys and values, then STEPS Euler steps carry slot n
    alone from noise to a clean latent."""
    kc, kx = jax.random.split(key)
    tau = jnp.broadcast_to(jnp.where(jnp.arange(WIN) < real, 1.0, CTX_SIGNAL), a.shape)
    cache = wm(noised(z, tau[..., None, None, None], kc), tau, a)[2]
    an = jax.lax.dynamic_slice_in_dim(a, n, 1, axis=1)

    def euler(x, t):
        x1 = wm(x[:, None], jnp.full(an.shape, t), an, cache, n, 1 / STEPS)[0][:, 0]
        return x + (x1 - x) / (STEPS * (1 - t)), None
    return jax.lax.scan(euler, jax.random.normal(kx, z[:, 0].shape), jnp.arange(STEPS) / STEPS)[0]

@jax.jit
def start(model, frames, actions):
    """Real frames uint8 (B, n0, 63, 63, 3) and the action into each (B, n0) -> rollout state."""
    n = min(frames.shape[1], WIN)
    z = jnp.zeros((frames.shape[0], WIN, LAT, LAT, TOK)).at[:, :n].set(model.tok.encode(frames[:, -n:]))
    return z, jnp.zeros(z.shape[:2], jnp.int32).at[:, :n].set(actions[:, -n:]), jnp.int32(n), jnp.int32(n)

@jax.jit
def step(model, state, action, key):
    """The frame (B, 63, 63, 3) uint8 that follows the actions (B,); the window slides once full."""
    z, a, n, real = state
    z, a = (jnp.where(n == WIN, jnp.roll(v, -1, axis=1), v) for v in (z, a))
    real = jnp.where(n == WIN, jnp.maximum(real - 1, 0), real)
    n = jnp.minimum(n, WIN - 1)
    a = a.at[:, n].set(action)
    x = sample(model.wm, z, a, n, real, key)
    return jnp.round(model.tok.decode(x) * 255).astype(jnp.uint8), (z.at[:, n].set(x), a, n + 1, real)

@jax.jit
def heads(model, frames, actions, key):
    """Teacher-forced reward and episode-end probability (B, L) of the step into each frame (L <= WIN, padded to WIN
    for the kernels)."""
    L, pad = frames.shape[1], ((0, 0), (0, WIN - frames.shape[1]))
    x, a = noised(jnp.pad(model.tok.encode(frames), pad + ((0, 0),) * 3), CTX_SIGNAL, key), jnp.pad(actions, pad)
    reward, done = model.wm.heads(model.wm(x, jnp.full(a.shape, CTX_SIGNAL), a)[1][:, :L], a[:, :L])
    reward = jax.nn.softmax(reward) @ jnp.linspace(-RLIM, RLIM, RBINS)
    return jnp.sign(reward) * jnp.expm1(jnp.abs(reward)), jnp.pad(jax.nn.sigmoid(done), ((0, 0), (1, 0)))

def tok_loss(tok, frames, key, step, batch):
    """Original interface: select random frames, then apply tokenizer reconstruction loss."""
    ki = jax.random.split(key, 4)[0]
    return tok_batch_loss(tok, frames[jax.random.randint(ki, (batch,), 0, frames.shape[0])], key)


def tok_batch_loss(tok, frames, key):
    """Reconstruct a selected uint8 batch (B, 63, 63, 3), with the original corruption mixture."""
    _, km, ks, kn = jax.random.split(key, 4)
    batch = frames.shape[0]
    x, n = frames / 255.0, batch // 3
    keep = jnp.repeat(jnp.repeat(jax.random.uniform(km, (n, GRID, GRID, 1)) > 0.5, TILE, 1), TILE, 2)
    noise = 0.2 * jax.random.uniform(ks, (batch - 2 * n, 1, 1, 1)) * jax.random.normal(kn, x[2 * n:].shape)
    inp = jnp.concatenate([x[:n], jnp.where(keep, x[n:2 * n], 0.5), jnp.clip(x[2 * n:] + noise, 0, 1)])
    return jnp.mean((tok.decode(tok.encode(inp * 255.0)) - x) ** 2)

def shortcut_loss(wm, z, a, valid, key):
    """On 8 windows at a random slot after a past at CTX_SIGNAL: one Euler step told its size 1/STEPS learns to land
    where two half steps of the plain model land."""
    z, a, valid = z[:8], a[:8], valid[:8]
    ks, kt, kn = jax.random.split(key, 3)
    n, tau = jax.random.randint(ks, (), 0, WIN), jax.random.randint(kt, (8, 1), 0, STEPS) / STEPS
    eps, t5, h = jax.random.normal(kn, z.shape), tau[..., None, None, None], 1 / (2 * STEPS)
    cache = jax.lax.stop_gradient(wm(CTX_SIGNAL * z + (1 - CTX_SIGNAL) * eps, jnp.full(a.shape, CTX_SIGNAL), a)[2])
    x, an = t5 * z[:, n][:, None] + (1 - t5) * eps[:, n][:, None], a[:, n][:, None]
    flow = lambda x, t: (jax.lax.stop_gradient(wm(x, t, an, cache, n)[0]) - x) / (1 - t[..., None, None, None])
    v1 = flow(x, tau)
    target = x + (1 - t5) * (v1 + flow(x + h * v1, tau + h)) / 2
    err = (0.1 + 0.9 * tau[:, 0]) * jnp.mean((wm(x, tau, an, cache, n, 1 / STEPS)[0] - target) ** 2, (1, 2, 3, 4))
    return jnp.sum(err * valid[:, n]) / (jnp.sum(valid[:, n]) + 1e-6)

def wm_loss(wm, data, key, step, batch, steps):
    """Flow matching on windows at independent per-frame signal levels, weighted up with the signal, plus the heads on
    the same pass; an eighth of the windows start a game; frames after an episode end are masked out; a truncation is no
    death. Every 4th step after the first quarter adds the shortcut loss; the heads' gradient into the trunk is cut
    to a tenth in the second half."""
    Z, A, R, Dn, Tr, starts = data
    kt, ks, kn, kd, kp, kq, kc = jax.random.split(key, 7)
    rand = jax.random.randint(kt, (batch, 2), 0, jnp.array([Z.shape[0] - WIN + 1, Z.shape[1]]))
    first = starts[jax.random.randint(kp, (batch,), 0, len(starts))]
    t, e = jnp.where(jax.random.bernoulli(kq, 0.125, (batch, 1)), first, rand).T
    i = t[:, None] + jnp.arange(WIN)
    z, a, r, d, tr = Z[i, e[:, None]], A[i, e[:, None]], R[i, e[:, None]], Dn[i, e[:, None]], Tr[i, e[:, None]]
    a, r = (v.at[:, 0].set(jnp.where(d[:, 0] > 0, 0, v[:, 0])) for v in (a, r))
    valid = jnp.cumprod(1 - d.at[:, 0].set(0), axis=1)
    tau = jax.random.uniform(ks, (batch, WIN))
    pred, s, _ = wm(noised(z, tau[..., None, None, None], kn), tau, a, delta=jax.random.bernoulli(kd) / STEPS)
    grad = jnp.where(step < steps // 2, 1.0, 0.1)
    reward, done = wm.heads(scaled_grad(s, grad), a, grad)
    pos = (jnp.clip(jnp.sign(r) * jnp.log1p(jnp.abs(r)), -RLIM, RLIM) + RLIM) / (2 * RLIM) * (RBINS - 1)
    lo = jnp.clip(jnp.floor(pos).astype(jnp.int32), 0, RBINS - 2)
    hot = lambda i, w: w[..., None] * jax.nn.one_hot(i, RBINS)
    two_hot = hot(lo, lo + 1 - pos) + hot(lo + 1, pos - lo)
    rew = -jnp.sum(jax.nn.log_softmax(reward) * two_hot, -1)
    flow = jnp.mean((pred - z) ** 2, axis=(2, 3, 4))
    end = optax.sigmoid_binary_cross_entropy(done, d[:, 1:] * (1 - tr[:, 1:]))
    w = valid * (0.9 * tau + 0.1)
    loss = (jnp.sum(w * (flow + 0.1 * rew)) + 0.1 * jnp.sum(w[:, :-1] * (1 - tr[:, 1:]) * end)) / valid.sum()
    shortcut = lambda: shortcut_loss(wm, z, a, valid, kc)
    return loss + 0.25 * jax.lax.cond((step >= steps // 4) & (step % 4 == 0), shortcut, lambda: jnp.zeros(()))

def polar(g):
    """Five Polar Express steps in bf16: the nearest semi-orthogonal matrix of each of a stack (n, rows, columns)."""
    x = (g / (1.02 * jnp.linalg.norm(g, axis=(-2, -1), keepdims=True) + 1e-7)).astype(jnp.bfloat16)
    x = x.mT if x.shape[-2] > x.shape[-1] else x
    for a, b, c in ((8.15655, -22.48329, 15.87877), (4.04293, -2.80892, 0.500018), (3.89167, -2.77248, 0.506065),
                    (3.28575, -2.36813, 0.464490), (2.34654, -1.70978, 0.423236)):
        aa = x @ x.mT
        x = a * x + (b * aa + c * aa @ aa) @ x
    return (x.mT if g.shape[-2] > g.shape[-1] else x).astype(jnp.float32)

def muon(lr, wd, beta=0.95):
    """Muon: Nesterov momentum, orthogonalized (conv kernels flattened, same-shape matrices as one stack), RMS 0.2."""
    def update(grads, state, params):
        mu, count = jax.tree.map(lambda m, g: beta * m + g, state[0], grads), state[1]
        flat, tdef = jax.tree.flatten(jax.tree.map(lambda m, g: (g + beta * m).reshape(-1, g.shape[-1]), mu, grads))
        out = list(flat)
        for shape in {f.shape for f in flat}:
            idx = [i for i, f in enumerate(flat) if f.shape == shape]
            for i, o in zip(idx, polar(jnp.stack([flat[i] for i in idx]))):
                out[i] = 0.2 * max(shape) ** 0.5 * o
        new = [-lr(count) * (o.reshape(p.shape) + wd * p) for o, p in zip(out, jax.tree.leaves(params))]
        return jax.tree.unflatten(tdef, new), (mu, count + 1)
    return optax.GradientTransformation(lambda p: (jax.tree.map(jnp.zeros_like, p), jnp.zeros((), jnp.int32)), update)

def optimizer(steps, warm, lr, wd):
    """Muon on the matrices, AdamW on the action embedding, biases and norms; warmup, then linear decay over the last
    fifth."""
    sched = optax.join_schedules([optax.linear_schedule(0.0, lr, warm), optax.constant_schedule(lr),
                                  optax.linear_schedule(lr, 0.0, steps // 5)], [warm, steps - steps // 5])
    label = lambda path, p: "muon" if p.ndim > 1 and "act" not in str(path) else "adam"
    return optax.chain(optax.clip_by_global_norm(1.0), optax.partition(
        {"muon": muon(sched, wd), "adam": optax.adamw(sched, weight_decay=wd)},
        lambda params: jax.tree_util.tree_map_with_path(label, params)))

def fit(model, loss_fn, data, steps, cfg, opt, *, trace=None, validate=None, val_every=500,
        checkpoint=None, checkpoint_every=1000):
    """Fit in one scan, or trace completed chunks with persistent optimizer/RNG/step state."""
    if val_every < 1 or checkpoint_every < 1:
        raise ValueError("Validation/checkpoint intervals must be positive.")
    if checkpoint is not None and trace is None:
        raise ValueError("Periodic checkpoints require the traced/chunked fit path.")
    @nnx.scan(in_axes=(nnx.Carry, None, 0, 0), out_axes=(nnx.Carry, 0))
    def one(carry, data, key, i):
        model, opt = carry
        loss, grads = nnx.value_and_grad(lambda m: loss_fn(m, data, key, i))(model)
        opt.update(model, grads)
        return (model, opt), loss
    keys = jax.random.split(jax.random.key(cfg.seed), steps)
    run = nnx.jit(one)
    carry = (model, nnx.Optimizer(model, opt, wrt=nnx.Param))
    if trace is None:
        return run(carry, data, keys, jnp.arange(steps))[1]
    losses, start = np.empty(steps, dtype=np.float32), 0
    while start < steps:
        stop = min((start // trace.log_every + 1) * trace.log_every, steps)
        if validate is not None:
            stop = min(stop, (start // val_every + 1) * val_every)
        if checkpoint is not None:
            stop = min(stop, (start // checkpoint_every + 1) * checkpoint_every)
        carry, values = run(carry, data, keys[start:stop], jnp.arange(start, stop))
        losses[start:stop] = np.asarray(values)  # Wait for the GPU before reporting completion.
        trace.record(losses[start:stop])
        if not np.isfinite(losses[start:stop]).all():
            raise FloatingPointError(f"Nonfinite world-model loss in steps {start + 1}..{stop}.")
        if validate is not None and (stop % val_every == 0 or stop == steps):
            trace.validation(validate(model, stop - 1))
        if checkpoint is not None and (stop % checkpoint_every == 0 or stop == steps):
            checkpoint(carry[0], carry[1], stop)
        start = stop
    return losses

def load_split(data_path, split_path, stream_count):
    """Validate a fixed manifest against the archive; return manifest and original stream IDs.

    Checks stored CRCs/metadata without reading RGB. IDs must partition all streams.
    The manifest uses whole packed streams, not independent source episodes.
    """
    manifest = json.loads(Path(split_path).read_text(encoding="utf-8"))
    if (manifest["version"], manifest["axis"], manifest["unit"]) != (1, 1, "packed_stream"):
        raise ValueError("Split must be a version-1 partition of packed streams on axis 1.")
    groups = [manifest[k] for k in ("train_stream_ids", "validation_stream_ids")]
    if any(not ids or any(type(i) is not int for i in ids) for ids in groups):
        raise ValueError("Both split groups must contain integer stream IDs.")
    if sorted(groups[0] + groups[1]) != list(range(stream_count)):
        raise ValueError("Split IDs must be disjoint and cover every stream exactly once.")
    source = manifest["source"]
    with zipfile.ZipFile(data_path) as archive:
        crc = {Path(item.filename).stem: f"{item.CRC:08x}" for item in archive.infolist()}
    with np.load(data_path, allow_pickle=False) as archive:
        meta_hash = hashlib.sha256(str(archive["meta"]).encode()).hexdigest()
    if (Path(data_path).stat().st_size != source["size_bytes"] or
            crc != source["array_crc32"] or meta_hash != source["meta_sha256"]):
        raise ValueError("Dataset does not match the split manifest's archive fingerprint.")
    return manifest, *(np.asarray(ids, dtype=np.int32) for ids in groups)


def frame_batch(frames, indices, stream_ids=None):
    """Gather flat subset indices into one contiguous host batch, without copying all RGB.

    With IDs, frames is (time, original streams, H, W, 3) and flat indices address
    (time, selected streams). Without IDs, preserve the original flat-frame interface.
    """
    indices = np.asarray(indices)
    if stream_ids is None:
        return np.ascontiguousarray(frames.reshape(-1, H, W, 3)[indices])
    t, e = np.divmod(indices, len(stream_ids))
    return np.ascontiguousarray(frames[t, stream_ids[e]])


def incoming_labels(data, stream_ids):
    """Subset outgoing labels, pad to incoming slots, and remap game starts locally.

    Returns GPU arrays (A, R, boundary, truncation, starts) for wm_loss. starts are
    (time, subset-local stream), already frame-aligned; every initial frame resets.
    """
    def incoming(name, initial):
        return jnp.asarray(np.pad(data[name][:, stream_ids].astype(np.float32),
                                  ((1, 0), (0, 0)), constant_values=initial))
    a, r, death = incoming("actions", 0).astype(jnp.int32), incoming("rewards", 0), incoming("dones", 1)
    trunc = incoming("truncated", 0) if "truncated" in data.files else jnp.zeros_like(r)
    boundary = jnp.maximum(death, trunc)
    first = data["starts"][:, stream_ids] if "starts" in data.files else np.asarray(boundary)
    starts = np.argwhere(first[:boundary.shape[0] - WIN + 1] > 0).astype(np.int32)
    if not len(starts):
        raise ValueError("Each split needs an eligible game start for the world-model sampler.")
    return a, r, boundary, trunc, jnp.asarray(starts)


def fit_tokenizer(tok, frames, cfg, *, max_steps=None, stream_ids=None,
                  trace=None, validate=None, val_every=500):
    """Train on host-resident uint8 frames (N, 63, 63, 3); transfer only each selected batch.

    Mutates tok and returns host losses. max_steps limits a diagnostic run while retaining
    the full recipe's RNG and optimizer schedules. With stream_ids the source is
    (time, streams, H, W, 3) and only that subset is sampled. NumPy gathers RGB.
    """
    if not isinstance(frames, np.ndarray):
        raise TypeError("Tokenizer source frames must be a NumPy array in host RAM.")
    if val_every < 1:
        raise ValueError("Validation interval must be positive.")
    steps = cfg.tok_steps if max_steps is None else max_steps
    if not 1 <= steps <= cfg.tok_steps:
        raise ValueError("Tokenizer steps must be between 1 and cfg.tok_steps.")
    opt = nnx.Optimizer(tok, optimizer(cfg.tok_steps, 300, cfg.lr, 0), wrt=nnx.Param)
    keys = jax.random.split(jax.random.key(cfg.seed), cfg.tok_steps)
    frame_count = len(frames) if stream_ids is None else frames.shape[0] * len(stream_ids)
    indices = jax.jit(lambda key: jax.random.randint(
        jax.random.split(key, 4)[0], (cfg.tok_batch,), 0, frame_count))

    @nnx.jit
    def update(tok, opt, batch, key, i):
        loss, grads = nnx.value_and_grad(lambda m: tok_batch_loss(m, batch, key))(tok)
        opt.update(tok, grads)
        return loss

    losses = np.empty(steps, dtype=np.float32)
    for i in range(steps):
        host_batch = frame_batch(frames, np.asarray(indices(keys[i])), stream_ids)
        losses[i] = float(update(tok, opt, jax.device_put(host_batch), keys[i], jnp.int32(i)))
        if trace is not None:
            trace.record(losses[i])
            if validate is not None and ((i + 1) % val_every == 0 or i + 1 == steps):
                trace.validation(validate(tok))
        elif (i + 1) % 1000 == 0 or i + 1 == steps:
            print(f"[tokenizer] step {i + 1}/{steps}, loss {losses[i]:.5f}", flush=True)
    return losses


def encode_frames(tok, frames, batch_size, *, stream_ids=None, out=None, progress=None):
    """Encode host uint8 frames (..., 63, 63, 3) in GPU batches; return float32 latents on CPU.

    Preserves leading dimensions (or time, selected streams when stream_ids is supplied).
    The last batch is padded and its extra outputs discarded,
    keeping one compiled shape without transferring the full RGB dataset to the accelerator.
    out optionally supplies a float32 NumPy/memmap destination of the complete output
    shape; progress(completed_frames, total_frames) observes completed CPU writes.
    """
    if not isinstance(frames, np.ndarray):
        raise TypeError("Encoder source frames must be a NumPy array in host RAM.")
    if batch_size < 1:
        raise ValueError("Encoding batch_size must be positive.")
    leading = frames.shape[:-3] if stream_ids is None else (frames.shape[0], len(stream_ids))
    count = int(np.prod(leading))
    shape = leading + (LAT, LAT, TOK)
    if out is not None and (not isinstance(out, np.ndarray) or out.shape != shape or
                            out.dtype != np.float32 or not out.flags.c_contiguous or not out.flags.writeable):
        raise ValueError(f"Encoder destination must be a writable contiguous float32 array of shape {shape}.")
    latents = np.empty((count, LAT, LAT, TOK), dtype=np.float32) if out is None else out.reshape(-1, LAT, LAT, TOK)
    encode = nnx.jit(lambda tok, batch: tok.encode(batch))
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        batch = frame_batch(frames, np.arange(start, stop), stream_ids)
        if len(batch) < batch_size:
            batch = np.pad(batch, ((0, batch_size - len(batch)), (0, 0), (0, 0), (0, 0)), mode="edge")
        latents[start:stop] = np.asarray(encode(tok, jax.device_put(batch)))[:stop - start]
        if progress is not None:
            progress(stop, count)
    return latents.reshape(shape)


def atomic_save_npz(path, **arrays):
    """Write a complete sibling temporary file and replace the target after flushing."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
            temporary = Path(handle.name)
            np.savez(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_model_checkpoint(model, path, meta, *, optimizer_state=None):
    """Save inference-compatible model state plus optional optimizer-state leaves.

    Metadata records state paths for later recovery tooling. Loading for inference
    uses only arr_*; the optimizer is not silently reset or resumed by load_model.
    """
    arrays = {f"arr_{i}": np.asarray(value) for i, value in enumerate(jax.tree.leaves(model))}
    meta = dict(meta)
    if optimizer_state is not None:
        paths_and_leaves, _ = jax.tree_util.tree_flatten_with_path(nnx.state(optimizer_state))
        arrays.update({f"optimizer_{i}": np.asarray(value) for i, (_, value) in enumerate(paths_and_leaves)})
        meta["optimizer_state_paths"] = [str(path) for path, _ in paths_and_leaves]
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise FloatingPointError("Refusing to save nonfinite model/optimizer state.")
    atomic_save_npz(path, **arrays, meta=json.dumps(meta))


def save_tokenizer(tok, path, cfg, split, loss, *, trace_dir=None, tracking=None):
    """Atomically save a completed tokenizer stage, before fitting latent statistics.

    Stores all parameters/variables, recipe and split. This is a stage boundary;
    optimizer state for resuming an interrupted tokenizer fit is not included.
    """
    leaves = [np.asarray(value) for value in jax.tree.leaves(tok)]
    if not all(np.isfinite(value).all() for value in leaves):
        raise ValueError("Cannot checkpoint a tokenizer with nonfinite state.")
    if not (np.all(np.asarray(tok.mean[...]) == 0) and np.all(np.asarray(tok.std[...]) == 1)):
        raise ValueError("Tokenizer stage checkpoint must precede latent normalization.")
    meta = dict(format_version=1, stage="tokenizer", completed_steps=cfg.tok_steps,
                latent_statistics="not_fitted", architecture=TOKENIZER_ARCHITECTURE,
                cfg=asdict(cfg), split=split,
                train_loss=dict(first=float(loss[0]), last=float(loss[-1])),
                trace_dir=str(trace_dir) if trace_dir is not None else None, tracking=tracking)
    atomic_save_npz(path, **{f"arr_{i}": value for i, value in enumerate(leaves)}, meta=json.dumps(meta))


def load_tokenizer(path, cfg, split):
    """Load a completed raw tokenizer stage, requiring matching data and training recipe.

    World-model settings may change. Stage, architecture, split, tokenizer settings,
    leaf count/shapes/dtypes and finite values are checked before using the weights.
    """
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["meta"]))
        if meta.get("stage") == "original_ft_tokenizer":
            from dreamerv4.world_model.original_ft_tokenizer import load_tokenizer as load_original_ft
            return load_original_ft(path, cfg=cfg, split=split)
        if (meta.get("format_version"), meta.get("stage"), meta.get("latent_statistics")) != (
                1, "tokenizer", "not_fitted"):
            raise ValueError("Expected a completed, pre-normalization tokenizer stage checkpoint.")
        if meta["architecture"] != TOKENIZER_ARCHITECTURE:
            raise ValueError("Tokenizer checkpoint architecture does not match this implementation.")
        if meta["split"] != split:
            raise ValueError("Tokenizer checkpoint uses a different dataset or train/validation split.")
        for name in ("seed", "tok_steps", "tok_batch", "lr"):
            if meta["cfg"][name] != getattr(cfg, name):
                raise ValueError(f"Tokenizer checkpoint config mismatch: {name}.")
        if meta["completed_steps"] != cfg.tok_steps:
            raise ValueError("Tokenizer checkpoint is not a completed stage.")
        tok = Tokenizer(nnx.Rngs(cfg.seed))
        template, structure = jax.tree.flatten(tok)
        if set(archive.files) != {"meta", *(f"arr_{i}" for i in range(len(template)))}:
            raise ValueError("Tokenizer checkpoint has unexpected state arrays.")
        leaves = []
        for i, expected in enumerate(template):
            value = archive[f"arr_{i}"]
            if value.shape != expected.shape or value.dtype != expected.dtype or not np.isfinite(value).all():
                raise ValueError(f"Tokenizer checkpoint state mismatch at arr_{i}.")
            leaves.append(jnp.asarray(value))
    tok = jax.tree.unflatten(structure, leaves)
    if not (np.all(np.asarray(tok.mean[...]) == 0) and np.all(np.asarray(tok.std[...]) == 1)):
        raise ValueError("Tokenizer stage checkpoint already contains fitted latent statistics.")
    return tok


def train(data_path, out, cfg, split_path=DEFAULT_SPLIT, *, tokenizer_out=None,
          tokenizer_checkpoint=None, tokenizer_only=False, trace_dir=None,
          log_every=100, plot_every=500, val_every=500, tracker=None, local_plots=True,
          latent_cache=None, checkpoint_every=1000):
    """Fit stages or reuse a completed tokenizer; tokenizer_only stops before cache generation."""
    t0 = time.time()
    if tokenizer_checkpoint is not None and tokenizer_out is not None:
        raise ValueError("Use tokenizer_out for a fresh fit or tokenizer_checkpoint to reuse a stage.")
    tok_path = Path(tokenizer_checkpoint) if tokenizer_checkpoint is not None else (
        Path(tokenizer_out) if tokenizer_out is not None else Path(out).with_name("tokenizer.npz"))
    if tok_path.resolve() == Path(out).resolve():
        raise ValueError("Tokenizer checkpoint and final model must have different paths.")
    if min(log_every, plot_every, val_every, checkpoint_every) < 1:
        raise ValueError("Logging, plotting, validation and checkpoint intervals must be positive.")
    if latent_cache is not None and (tokenizer_checkpoint is None or tokenizer_only):
        raise ValueError("A saved latent cache requires tokenizer_checkpoint and a dynamics run.")
    trace_root = Path(trace_dir) if trace_dir is not None else Path(out).parent / "traces"
    trace_dir = trace_root / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    trace_dir.mkdir(parents=True)
    print(f"[trace] {trace_dir}", flush=True)
    print("[data] loading labels and saved cache" if latent_cache is not None else
          "[data] loading archive into host RAM (no step percentage during decompression)", flush=True)
    with np.load(data_path, allow_pickle=False) as data:
        assert data["actions"].size <= BUDGET, f"the data budget is {BUDGET} transitions"
        split, train_ids, val_ids = load_split(data_path, split_path, data["actions"].shape[1])
        # Reject incompatible checkpoints before loading the 5.55-GiB RGB source.
        tok = load_tokenizer(tokenizer_checkpoint, cfg, split) if tokenizer_checkpoint is not None else None
        if not tokenizer_only:
            train_labels, val_labels = incoming_labels(data, train_ids), incoming_labels(data, val_ids)
        if latent_cache is not None:
            from dreamerv4.data.cache_latents import load_cache
            cache_manifest, host_latents, host_val, cache_mean, cache_std = load_cache(
                latent_cache, tokenizer_checkpoint, split)
            if host_latents.shape[0] != data["actions"].shape[0] + 1:
                raise ValueError("Latent cache frame count does not match labels.")
        else:
            frames = data["frames"]  # One full RGB source in host RAM; gather only selected batches.
    print(f"[split] {len(train_ids)} train / {len(val_ids)} validation streams", flush=True)
    if tracker is not None:
        tracker.update_config(dict(split=split, trace_dir=str(trace_dir)))
    (trace_dir / "run.json").write_text(json.dumps(dict(
        cfg=asdict(cfg), split=split, tokenizer_checkpoint=str(tokenizer_checkpoint),
        tokenizer_only=tokenizer_only, log_every=log_every, plot_every=plot_every, val_every=val_every,
        latent_cache=str(latent_cache) if latent_cache is not None else None, checkpoint_every=checkpoint_every,
        local_plots=local_plots, tracking=tracker.info if tracker is not None else None),
        indent=2) + "\n", encoding="utf-8")
    # Full Model construction preserves the original RNG schedule for fresh dynamics.
    model = None if tokenizer_only else Model(nnx.Rngs(cfg.seed))
    if tok is None:
        tok = Tokenizer(nnx.Rngs(cfg.seed)) if model is None else model.tok
    if model is not None:
        model.tok = tok
    tok_val = None
    # The held-out frames/key stay fixed and do not consume the training RNG stream.
    val_key = jax.random.key(cfg.seed + 1)
    if latent_cache is None:
        print(f"[data] frames {frames.shape} in host RAM, {time.time() - t0:.0f} s", flush=True)
        val_indices = np.asarray(jax.random.randint(val_key, (cfg.tok_batch,), 0, len(frames) * len(val_ids)))
        val_frames = jax.device_put(frame_batch(frames, val_indices, val_ids))
        tok_validation_loss = nnx.jit(tok_batch_loss)

        def validate_tokenizer(tok):
            return float(tok_validation_loss(tok, val_frames, val_key))

        if tokenizer_checkpoint is None:
            with TrainingTrace(trace_dir / "tokenizer.csv", cfg.tok_steps,
                               log_every=log_every, plot_every=plot_every,
                               tracker=tracker, local_plots=local_plots) as trace:
                loss = fit_tokenizer(tok, frames, cfg, stream_ids=train_ids,
                                     trace=trace, validate=validate_tokenizer, val_every=val_every)
            print(f"[tokenizer] loss {loss[0]:.4f} -> {loss[-1]:.5f}, {time.time() - t0:.0f} s", flush=True)
            save_tokenizer(tok, tok_path, cfg, split, loss, trace_dir=trace_dir,
                           tracking=tracker.info if tracker is not None else None)
            print(f"[tokenizer] saved stage to {tok_path}", flush=True)
        else:
            print(f"[tokenizer] loaded completed stage from {tok_path}; skipping tokenizer fit", flush=True)
        tok_val = validate_tokenizer(tok)
        del val_frames
        print(f"[validation] tokenizer one-batch loss {tok_val:.5f}", flush=True)
        if tracker is not None:
            tracker.summarize({"tokenizer/final_validation_loss": tok_val, "tokenizer/checkpoint": str(tok_path)})
            if tokenizer_checkpoint is not None:
                tracker.log("tokenizer", cfg.tok_steps, dict(validation_loss=tok_val))
        if tokenizer_only:
            print("[tokenizer] stage complete; stopped before latent cache and dynamics", flush=True)
            return
        host_latents = encode_frames(model.tok, frames, cfg.tok_batch, stream_ids=train_ids)
        host_val = encode_frames(model.tok, frames, cfg.tok_batch, stream_ids=val_ids)
        del frames
    else:
        print(f"[cache] verified raw cache {host_latents.shape} / {host_val.shape}; RGB and tokenizer fit skipped", flush=True)
    Z, V = jnp.asarray(host_latents), jnp.asarray(host_val)
    del host_latents, host_val
    if latent_cache is None:
        model.tok.mean[...], model.tok.std[...] = Z.mean((0, 1, 2, 3)), Z.std((0, 1, 2, 3))
    else:
        model.tok.mean[...], model.tok.std[...] = jnp.asarray(cache_mean), jnp.asarray(cache_std)
    Z = (Z - model.tok.mean[...]) / model.tok.std[...]
    V = (V - model.tok.mean[...]) / model.tok.std[...]
    jax.block_until_ready((Z, V))
    print(f"[memory] normalized cache resident: {jax.devices()[0].memory_stats()}", flush=True)
    wm = lambda m, d, k, i: wm_loss(m, d, k, i, cfg.wm_batch, cfg.wm_steps)
    wm_validation_loss = nnx.jit(wm)

    def validate_world_model(wm, step):
        return float(wm_validation_loss(wm, (V, *val_labels), val_key, jnp.int32(step)))

    def metadata(completed_steps):
        return dict(stage="world_model", completed_steps=completed_steps, total_steps=cfg.wm_steps,
                    tokenizer_kind=getattr(model.tok, "checkpoint_kind", "standard"),
                    validation_scope=getattr(model.tok, "validation_scope", "Held-out streams for tokenizer and dynamics; packed source episode overlap remains possible."),
                    cfg=asdict(cfg), train_s=round(time.time() - t0, 1), split=split,
                    tokenizer_checkpoint=str(tok_path), latent_cache=str(latent_cache) if latent_cache is not None else None,
                    trace_dir=str(trace_dir), tracking=tracker.info if tracker is not None else None,
                    validation_one_batch=dict(tokenizer=tok_val, world_model=last_validation[0]))

    last_validation = [None]

    def checkpoint_world_model(wm, opt, completed_steps):
        model.wm = wm
        last_validation[0] = trace.last_validation
        path = Path(out).parent / "checkpoints" / trace_dir.name / f"model-step{completed_steps:05d}.npz"
        save_model_checkpoint(model, path, metadata(completed_steps), optimizer_state=opt)
        print(f"[checkpoint] saved step {completed_steps}: {path}", flush=True)
        print(f"[memory] step {completed_steps}: {jax.devices()[0].memory_stats()}", flush=True)

    with TrainingTrace(trace_dir / "world_model.csv", cfg.wm_steps,
                       log_every=log_every, plot_every=plot_every,
                       tracker=tracker, local_plots=local_plots) as trace:
        loss = fit(model.wm, wm, (Z, *train_labels), cfg.wm_steps, cfg,
                   optimizer(cfg.wm_steps, 100, cfg.lr, 0.01), trace=trace,
                   validate=validate_world_model, val_every=val_every,
                   checkpoint=checkpoint_world_model, checkpoint_every=checkpoint_every)
    print(f"[world model] loss {loss[0]:.4f} -> {loss[-1]:.4f}, {time.time() - t0:.0f} s", flush=True)
    wm_val = validate_world_model(model.wm, cfg.wm_steps - 1)
    print(f"[validation] world model one-batch loss {wm_val:.5f}", flush=True)
    last_validation[0] = wm_val
    save_model_checkpoint(model, out, metadata(cfg.wm_steps))
    if tracker is not None:
        tracker.summarize({"world_model/final_validation_loss": wm_val, "world_model/checkpoint": str(out)})

def load_meta(path): return json.loads(str(np.load(path)["meta"]))

def load_model(path):
    model = Model(nnx.Rngs(0))
    with np.load(path, allow_pickle=False) as z:
        kind = json.loads(str(z["meta"])).get("tokenizer_kind", "standard")
        if kind == "original_ft_split_v1":
            from dreamerv4.world_model.original_ft_tokenizer import OriginalFTTokenizer
            model.tok = OriginalFTTokenizer(nnx.Rngs(0))
        elif kind != "standard":
            raise ValueError(f"Unsupported tokenizer kind: {kind}.")
        count = len(jax.tree.leaves(model))
        if {k for k in z.files if k.startswith("arr_")} != {f"arr_{i}" for i in range(count)}:
            raise ValueError("Checkpoint model state count mismatch.")
        leaves = [jnp.asarray(z[f"arr_{i}"]) for i in range(count)]
    return jax.tree.unflatten(jax.tree.structure(model), leaves)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/train.npz")
    p.add_argument("--out", default="runs/base/model.npz")
    p.add_argument("--split", default=str(DEFAULT_SPLIT), help="Fixed packed-stream split manifest")
    p.add_argument("--tokenizer-out", help="Fresh tokenizer stage output (default: tokenizer.npz beside --out)")
    p.add_argument("--tokenizer-checkpoint", help="Reuse a completed tokenizer stage and skip its fit")
    p.add_argument("--tokenizer-only", action="store_true", help="Stop before latent cache and dynamics")
    p.add_argument("--trace-dir", help="Trace root (default: traces beside --out); creates a unique run directory")
    p.add_argument("--log-every", type=int, default=100, help="Progress interval / dynamics chunk size")
    p.add_argument("--plot-every", type=int, default=500, help="Training curve refresh interval")
    p.add_argument("--val-every", type=int, default=500, help="Fixed-batch validation interval")
    p.add_argument("--latent-cache", help="Verified raw cache directory; skip all RGB loading/reencoding")
    p.add_argument("--checkpoint-every", type=int, default=1000, help="Save model and optimizer state every N dynamics steps")
    p.add_argument("--wandb-mode", choices=("disabled", "offline", "online"), default="disabled")
    p.add_argument("--wandb-project", default="dreamerv4-craftax-classic")
    p.add_argument("--wandb-entity", help="W&B account/team (default: SDK's default entity)")
    p.add_argument("--wandb-name", help="Display name for this experiment")
    p.add_argument("--wandb-group", default="part1")
    p.add_argument("--no-local-plots", action="store_true", help="Keep CSV and console, skip local PNG rendering")
    for f in fields(Config):
        p.add_argument(f"--{f.name.replace('_', '-')}", type=type(f.default), default=f.default)
    args = vars(p.parse_args())
    data_path, out, split_path = args.pop("data"), args.pop("out"), args.pop("split")
    tokenizer_options = {name: args.pop(name) for name in (
        "tokenizer_out", "tokenizer_checkpoint", "tokenizer_only", "trace_dir", "log_every", "plot_every", "val_every",
        "latent_cache", "checkpoint_every")}
    tracking_options = {name: args.pop(f"wandb_{name}") for name in ("mode", "project", "entity", "name", "group")}
    local_plots = not args.pop("no_local_plots")
    cfg = Config(**args)
    with WandbTracker(Path(out).parent, config=dict(
            recipe=asdict(cfg), tokenizer_only=tokenizer_options["tokenizer_only"],
            tokenizer_checkpoint=tokenizer_options["tokenizer_checkpoint"]), **tracking_options) as tracker:
        train(data_path, out, cfg, split_path, **tokenizer_options, tracker=tracker, local_plots=local_plots)
