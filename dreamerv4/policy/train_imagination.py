"""Frozen TinyWMCraft imagination pilot: one fresh rollout and one update/head.

Run from the repository in its WSL GPU environment. No real environment data is
used for fitting. Reward is inherited post-state; done is inherited pre-state,a.
"""
from dreamerv4.sources import source_file
import argparse
import csv
import hashlib
import json
import shutil
import time
import zipfile
from functools import partial
from pathlib import Path

from dreamerv4.reward import evaluate_reward_long as long
from dreamerv4.reward import train_reward_twohot as reward

bc, train = reward.bc, reward.bc.train
np, jnp, jax, nnx, optax = bc.np, bc.jnp, bc.jax, bc.nnx, bc.optax


class ValueHead(nnx.Module):
    """Independent two-hot value MLP, initially predicting zero expected value."""
    def __init__(self, seed=0):
        rng = nnx.Rngs(seed)
        self.norm = nnx.RMSNorm(train.D, dtype=jnp.float32, rngs=rng)
        self.hidden = train.Linear(train.D, train.D, rngs=rng)
        self.output = train.Linear(train.D, train.RBINS, kernel_init=train.zeros, rngs=rng)

    def __call__(self, h):
        barrier = jax.lax.optimization_barrier
        x = barrier(self.norm(h))
        x = barrier(self.hidden(x))
        x = barrier(nnx.gelu(x))
        return barrier(self.output(x)).astype(jnp.float32)


def masked_mean(values, valid):
    """Empty sets contribute zero, without transferring their objective weight."""
    return jnp.where(valid, values, 0.).sum() / jnp.maximum(valid.sum(), 1)


def policy_logits(head, h):
    """Original BC layers with explicit boundaries for consistent BF16 rounding.

    AD and no-AD branches can otherwise fuse different BF16 epilogues, producing
    a spurious nonzero initial KL despite identical parameters and input arrays.
    """
    barrier = jax.lax.optimization_barrier
    x = barrier(head.norm(h))
    x = barrier(head.hidden(x))
    x = barrier(nnx.gelu(x))
    return barrier(head.output(x)).astype(jnp.float32)


def lambda_returns(rewards, continuation, values, gamma=.997, lam=.95):
    """[B,H] rewards/c_t and [B,H+1] pre-update values; last value bootstraps.

    c_t describes the transition s_t,a_t -> s_(t+1); horizon is not termination.
    """
    def backwards(carry, inputs):
        r, c, next_v = inputs
        result = r + gamma * c * ((1. - lam) * next_v + lam * carry)
        return result, result
    _, targets = jax.lax.scan(backwards, values[:, -1],
        (rewards.T, continuation.T, values[:, 1:].T), reverse=True)
    return jax.lax.stop_gradient(targets.T)


def actor_loss(head, h, actions, advantages, prior_logp, valid):
    """Exact PMPO group means and categorical KL on the same saved features."""
    logp = jax.nn.log_softmax(policy_logits(head, jax.lax.stop_gradient(h)))
    selected = jnp.take_along_axis(logp, actions[..., None], -1)[..., 0]
    advantages, prior_logp = jax.lax.stop_gradient(advantages), jax.lax.stop_gradient(prior_logp)
    positive, negative = valid & (advantages >= 0), valid & (advantages < 0)
    positive_logp = masked_mean(selected, positive)
    negative_logp = masked_mean(selected, negative)
    kl = masked_mean((jnp.exp(logp) * (logp - prior_logp)).sum(-1), valid)
    entropy = masked_mean(-(jnp.exp(logp) * logp).sum(-1), valid)
    loss = .5 * negative_logp - .5 * positive_logp + .3 * kl
    return loss, dict(kl=kl, entropy=entropy, positive_logp=positive_logp,
        negative_logp=negative_logp, positive_count=positive.sum(), negative_count=negative.sum())


def value_loss(head, h, targets, valid):
    logits = head(jax.lax.stop_gradient(h))
    ce = -(reward.twohot(jax.lax.stop_gradient(targets)) * jax.nn.log_softmax(logits)).sum(-1)
    return masked_mean(ce, valid)


@nnx.jit
def update_heads(actor, value, prior, actor_opt, value_opt, rollout, gamma, lam):
    """Build both gradient trees before applying either optimizer update."""
    h, actions, rewards, continuation, valid, hazards = rollout
    h = jax.lax.stop_gradient(h)
    value_logits = value(h)
    values = reward.decode(value_logits)
    targets = lambda_returns(rewards, continuation, values, gamma, lam)
    advantages = jax.lax.stop_gradient(targets - values[:, :-1])
    prior_logp = jax.lax.stop_gradient(jax.nn.log_softmax(policy_logits(prior, h[:, :-1])))
    (aloss, metrics), ag = nnx.value_and_grad(actor_loss, has_aux=True)(
        actor, h[:, :-1], actions, advantages, prior_logp, valid)
    vloss, vg = nnx.value_and_grad(value_loss)(value, h[:, :-1], targets, valid)
    metrics.update(actor_loss=aloss, value_loss=vloss, actor_grad_norm=optax.global_norm(ag),
        value_grad_norm=optax.global_norm(vg), active_transitions=valid.sum(),
        positive_fraction=masked_mean((advantages >= 0).astype(jnp.float32), valid),
        predicted_return=jnp.where(valid, rewards, 0.).sum(1).mean(),
        mean_lambda_return=masked_mean(targets, valid), mean_value=masked_mean(values[:, :-1], valid),
        done_fraction=jnp.any(valid & (continuation == 0), axis=1).mean(),
        mean_done_probability=masked_mean(hazards, valid))
    audit = dict(values=values, value_logp=jax.nn.log_softmax(value_logits[:, :-1]),
        actor_logp=jax.nn.log_softmax(policy_logits(actor, h[:, :-1])), prior_logp=prior_logp)
    actor_opt.update(actor, ag)
    value_opt.update(value, vg)
    return metrics, targets, advantages, audit


def current_features(model, state, key):
    z, incoming, n, _ = state
    tau = jnp.full(incoming.shape, train.CTX_SIGNAL)
    x = train.noised(z, tau[..., None, None, None], key)
    return jax.lax.stop_gradient(model.wm(x, tau, incoming, delta=0.)[1][:, n - 1])


@partial(nnx.jit, static_argnames=('horizon',))
def imagine(model, actor, state, key, *, horizon):
    """Closed-loop T1 rollout; always generate terminal post-state for reward.

    Returns detached h[B,H+1,D], actions/rewards/continuation/active/hazards[B,H].
    Dead rows continue as masked NOOP padding for a fixed JIT shape.
    """
    kf, kr = jax.random.split(key)
    initial = current_features(model, state, kf)

    def transition(carry, step_key):
        state, h, alive = carry
        ka, kd, kz, kh = jax.random.split(step_key, 4)
        action = jax.random.categorical(ka, policy_logits(actor, h), axis=-1).astype(jnp.int32)
        action = jnp.where(alive, action, 0)
        hazard = jax.nn.sigmoid(model.wm.done(jnp.concatenate(
            (h, model.wm.embed(action)), -1)).astype(jnp.float32)[..., 0])
        done = jax.random.bernoulli(kd, hazard)
        next_state, _ = long.imagine(model, state, action, kz)
        next_h = current_features(model, next_state, kh)
        r = reward.decode(model.wm.reward(next_h).astype(jnp.float32))
        r = jnp.where(alive, r, 0.)
        continuation = alive & ~done
        return (next_state, next_h, continuation), (next_h, action, r, continuation, alive, hazard)

    _, (future_h, actions, rewards, continuation, valid, hazards) = jax.lax.scan(
        transition, (state, initial, jnp.ones(initial.shape[0], bool)), jax.random.split(kr, horizon))
    h = jnp.concatenate((initial[:, None], future_h.swapaxes(0, 1)), axis=1)
    return jax.tree.map(jax.lax.stop_gradient,
        (h, actions.T, rewards.T, continuation.T, valid.T, hazards.T))


def context_index(boundary):
    """Every offline outgoing transition -> [context_start,stream,length,reset]."""
    rows = []
    for stream in range(boundary.shape[1]):
        episode_start = 0
        for endpoint in range(boundary.shape[0]):
            start = max(episode_start, endpoint - train.WIN + 1)
            rows.append((start, stream, endpoint - start + 1, int(start == episode_start)))
            if boundary[endpoint, stream]:
                episode_start = endpoint + 1
    return np.asarray(rows, np.int32)


def sample_contexts(index, groups, batch, rng):
    """Common length per batch; each row marginally uniform over all endpoints.

    Select length from one uniform endpoint, then independently sample B endpoints
    of that exact length with replacement. No cross-episode prefix or left padding.
    """
    length = int(index[rng.integers(len(index)), 2])
    ids = rng.choice(groups[length], batch, replace=True)
    return ids, length


@jax.jit
def gather_context(raw, actions, mean, std, windows):
    z, incoming, _, _ = bc.make_batch(raw, actions, mean, std, windows, jnp.ones(len(windows), bool))
    length = windows[0, 2]
    return z, incoming, length, length


def optimizer(head, lr):
    return nnx.Optimizer(head, optax.chain(optax.clip_by_global_norm(1.), optax.adam(lr)), wrt=nnx.Param)


def write_json(path, value):
    temp = path.with_suffix('.tmp.json')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def load_value(path):
    template = ValueHead()
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive['meta']))
        if meta['kind'] != 'imagination_value_v1':
            raise ValueError('Expected imagination value checkpoint.')
        leaves, structure = jax.tree.flatten(template)
        values = [archive[f'arr_{i}'] for i in range(len(leaves))]
        for a, b in zip(values, leaves, strict=True):
            if a.shape != b.shape or a.dtype != b.dtype or not np.isfinite(a).all():
                raise ValueError('Invalid value state.')
    return jax.tree.unflatten(structure, [jnp.asarray(v) for v in values]), meta


def run(args):
    if min(args.steps, args.batch, args.horizon) < 1 or min(args.actor_lr, args.value_lr) <= 0:
        raise ValueError('Positive budget and learning rates required.')
    if not (0 <= args.lam <= 1 and 0 <= args.gamma <= 1):
        raise ValueError('gamma/lambda outside [0,1].')
    started = time.perf_counter()
    device = jax.devices('gpu')[0]
    hashes = {str(p): bc.file_hash(p) for p in (args.model, args.policy)}
    cache = args.model.parent / 'latent-cache'
    manifest = json.loads((cache / 'manifest.json').read_text())
    meta = train.load_meta(args.model)
    if manifest['split'] != meta['split'] or manifest['split']['train_stream_ids'] != list(range(250)):
        raise ValueError('Expected matching all250 cache/model.')
    if manifest['split']['validation_stream_ids']:
        raise ValueError('This protocol has no internal holdout.')
    for name, digest in (('train.npy', manifest['arrays']['train']['sha256']),
                         ('statistics.npz', manifest['statistics_sha256'])):
        if bc.file_hash(cache / name) != digest:
            raise ValueError(f'Cache fingerprint mismatch: {name}')
    with zipfile.ZipFile(args.data) as archive:
        crc = {Path(item.filename).stem: f'{item.CRC:08x}' for item in archive.infolist()}
    with np.load(args.data, allow_pickle=False) as archive:
        mh = hashlib.sha256(str(archive['meta']).encode()).hexdigest()
        actions = archive['actions'].astype(np.int32)
        boundary = archive['dones'].astype(bool) | archive['truncated'].astype(bool)
    source = manifest['split']['source']
    if args.data.stat().st_size != source['size_bytes'] or crc != source['array_crc32'] or mh != source['meta_sha256']:
        raise ValueError('Offline source/cache alignment mismatch.')
    if actions.shape != (2000, 250) or not np.isin(actions, np.arange(train.ACTIONS)).all():
        raise ValueError('Unexpected offline actions.')
    model = train.load_model(args.model)
    with np.load(cache / 'statistics.npz', allow_pickle=False) as stats:
        np.testing.assert_array_equal(np.asarray(model.tok.mean[...]), stats['mean'])
        np.testing.assert_array_equal(np.asarray(model.tok.std[...]), stats['std'])
    actor, policy_meta = bc.load_policy(args.policy, hashes[str(args.model)])
    prior, _ = bc.load_policy(args.policy, hashes[str(args.model)])
    if policy_meta['completed_steps'] != 10000:
        raise ValueError('Expected BC10000 initialization.')
    value = ValueHead(args.seed)
    frozen_before, prior_before = bc.state_hash(model), bc.state_hash(prior)
    actor_before, value_before = bc.state_hash(actor), bc.state_hash(value)
    aopt, vopt = optimizer(actor, args.actor_lr), optimizer(value, args.value_lr)
    raw_host = np.load(cache / 'train.npy', mmap_mode='r', allow_pickle=False)
    if raw_host.shape != (2001, 250, 4, 4, 32) or raw_host.dtype != np.float32:
        raise ValueError('Unexpected cache array.')
    raw, gpu_actions = jax.device_put(np.asarray(raw_host)), jax.device_put(actions)
    index = context_index(boundary)
    groups = {length: np.flatnonzero(index[:, 2] == length) for length in range(1, train.WIN + 1)}
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'source').mkdir()
    source_names = ('train_imagination.py', 'train_bc_frozen.py', 'train_reward_twohot.py',
        'evaluate_reward_long.py', 'train.py', 'original_ft_tokenizer.py', 'kernels.py', 'cache_latents.py',
        'training_trace.py', 'wandb_tracking.py')
    for name in source_names:
        shutil.copyfile(source_file(name), args.out / 'source' / name)
    plan = dict(kind='imagination_pmpo_v1', stage=args.stage, B=args.batch, H=args.horizon, U=args.steps,
        seed=args.seed, temperature=1., gamma=args.gamma, lambda_=args.lam,
        initialized_from=str(args.policy), weights=hashes, source_fingerprint=source,
        raw_cache_sha256=manifest['arrays']['train']['sha256'],
        optimizer_actor=dict(name='Adam', lr=args.actor_lr, clip_global_norm=1., b1=.9, b2=.999, eps=1e-8),
        optimizer_value=dict(name='Adam', lr=args.value_lr, clip_global_norm=1., b1=.9, b2=.999, eps=1e-8),
        schedules='constant learning rates, no warmup, no weight decay',
        update='Fresh B contexts, one rollout/context, one actor and one value optimizer step; both gradients before either update; no rollout reuse',
        sampling='Uniform marginal over all500000 offline outgoing endpoints with replacement; shared context length per batch selected proportional to endpoint counts',
        context_length_counts={str(k): len(v) for k, v in groups.items()}, context_count=len(index),
        starts=args.batch*args.steps, planned_transitions=args.batch*args.horizon*args.steps,
        reward='Inherited reward(h_(t+1)), including terminal transition; no separate FT heads',
        done='Bernoulli(sigmoid(inherited_done(h_t, a_t))); mask starts only on following transition',
        value='RMSNorm256 -> Linear256,GELU -> Linear255 zero output init; symlog bins[-20,20], symexp(mean symlog); twohot cross entropy',
        lambda_indexing='G_H=V(s_H); G_t=r_t+gamma*c_t*((1-lambda)*V(s_(t+1))+lambda*G_(t+1)); differs from printed v1 v_t',
        actor_loss='0.5 mean_negative(logpi)-0.5 mean_nonnegative(logpi)+0.3 mean_active(KL(pi||BC)); empty group=0',
        gradient='Detached rollout features, targets, advantages and prior; actor/value called inside their loss; advantages before value update',
        frozen=['tokenizer', 'normalization', 'dynamics', 'reward', 'done', 'BC prior'],
        adaptations=['TinyWMCraft summary features instead of agent tokens', 'Existing one-step BC10000',
            'Horizon and optimization budget reduced', 'lambda0.95 and explicit transition indexing',
            'Sampled done and masked terminal padding', 'Shared length batches with uniform endpoint marginals',
            'Explicit head layer boundaries preserve BF16 rounding across AD/no-AD branches'],
        selection='Last predeclared checkpoint only; smoke is separate and main starts from BC10000',
        final_policy_test_used=False, source_sha256={n: bc.file_hash(args.out/'source'/n) for n in source_names})
    write_json(args.out/'plan.json', plan)
    np.save(args.out/'context-index.npy', index)
    selected = np.empty((args.steps, args.batch), np.int32)
    lengths = np.empty(args.steps, np.int32)
    rng = np.random.default_rng(args.seed)
    fit_started = time.perf_counter()
    records, initial_check = [], None
    print(f'[imagination] {device}; {args.stage}; B={args.batch} H={args.horizon} U={args.steps}', flush=True)
    with (args.out/'components.csv').open('x', newline='') as handle:
        writer = None
        for i in range(args.steps):
            t0 = time.perf_counter()
            ids, length = sample_contexts(index, groups, args.batch, rng)
            selected[i], lengths[i] = ids, length
            state = gather_context(raw, gpu_actions, model.tok.mean[...], model.tok.std[...], jnp.asarray(index[ids]))
            rollout = imagine(model, actor, state, jax.random.fold_in(jax.random.key(args.seed), i), horizon=args.horizon)
            if i == 0:
                h = rollout[0][:, :-1]
                logits, prior_logits = np.asarray(bc.predict(actor, h)), np.asarray(bc.predict(prior, h))
                np.testing.assert_array_equal(logits, prior_logits)
                logp = jax.nn.log_softmax(jnp.asarray(logits))
                prior_logp = jax.nn.log_softmax(jnp.asarray(prior_logits))
                initial_kl = float(masked_mean((jnp.exp(logp)*(logp-prior_logp)).sum(-1), rollout[4]))
                assert initial_kl == 0.
                initial_check = dict(logits_exact=True, kl=initial_kl)
            metrics, targets, advantages, audit = update_heads(actor, value, prior, aopt, vopt, rollout,
                jnp.float32(args.gamma), jnp.float32(args.lam))
            metrics = {k: float(v) for k, v in metrics.items()}
            if i == 0:
                assert metrics['kl'] == 0., 'Initial differentiated KL must be exactly zero.'
            if not np.isfinite(list(metrics.values())).all():
                raise FloatingPointError(f'Nonfinite update {i+1}: {metrics}')
            record = dict(step=i+1, context_length=length, **metrics, update_s=time.perf_counter()-t0,
                elapsed_s=time.perf_counter()-fit_started)
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(record)); writer.writeheader()
            writer.writerow(record); handle.flush(); records.append(record)
            if i in (0, args.steps-1) or (i+1) % 25 == 0:
                train.atomic_save_npz(args.out/f'rollout-step{i+1:05d}.npz',
                    h=np.asarray(rollout[0]), actions=np.asarray(rollout[1]), rewards=np.asarray(rollout[2]),
                    continuation=np.asarray(rollout[3]), active=np.asarray(rollout[4]), hazards=np.asarray(rollout[5]),
                    targets=np.asarray(targets), advantages=np.asarray(advantages), context_ids=ids,
                    **{k: np.asarray(v) for k, v in audit.items()},
                    meta=json.dumps(dict(step=i+1, context_length=length, metrics=metrics)))
                write_json(args.out/'live.json', record)
                print(f'[update{i+1}] R={metrics["predicted_return"]:.4f} KL={metrics["kl"]:.5f} '
                    f'+/-={int(metrics["positive_count"])}/{int(metrics["negative_count"])} '
                    f'Vloss={metrics["value_loss"]:.4f} seconds={record["update_s"]:.3f}', flush=True)
            if (i+1) % 100 == 0 or i+1 == args.steps:
                policy_info = dict(kind='frozen_bc_policy_v1', training='imagination_pmpo_v1',
                    completed_steps=i+1, backbone_sha256=hashes[str(args.model)], source_bc_sha256=hashes[str(args.policy)],
                    protocol_sha256=bc.file_hash(args.out/'plan.json'))
                train.save_model_checkpoint(actor, args.out/f'checkpoints/policy-step{i+1:05d}.npz', policy_info, optimizer_state=aopt)
    train.atomic_save_npz(args.out/'sampled-contexts.npz', ids=selected, lengths=lengths)
    train.save_model_checkpoint(actor, args.out/'policy.npz', policy_info, optimizer_state=aopt)
    train.save_model_checkpoint(value, args.out/'value.npz', dict(kind='imagination_value_v1', completed_steps=args.steps,
        backbone_sha256=hashes[str(args.model)], protocol_sha256=bc.file_hash(args.out/'plan.json')), optimizer_state=vopt)
    restored, _ = bc.load_policy(args.out/'policy.npz', hashes[str(args.model)])
    restored_value, _ = load_value(args.out/'value.npz')
    np.testing.assert_array_equal(np.asarray(bc.predict(actor, h)), np.asarray(bc.predict(restored, h)))
    np.testing.assert_array_equal(np.asarray(bc.predict(value, h)), np.asarray(bc.predict(restored_value, h)))
    assert frozen_before == bc.state_hash(model) and prior_before == bc.state_hash(prior)
    assert actor_before != bc.state_hash(actor) and value_before != bc.state_hash(value)
    assert int(aopt.step[...]) == int(vopt.step[...]) == args.steps
    assert all(bc.file_hash(p) == digest for p, digest in hashes.items())
    steady = [v['update_s'] for v in records[2:]]
    result = dict(status='complete', stage=args.stage, actor_updates=args.steps, value_updates=args.steps,
        starts=args.steps*args.batch, planned_transitions=plan['planned_transitions'],
        active_transitions=int(sum(v['active_transitions'] for v in records)),
        fit_s=time.perf_counter()-fit_started, total_s=time.perf_counter()-started,
        first_update_s=records[0]['update_s'], steady_mean_update_s=float(np.mean(steady)) if steady else None,
        initial_actor_prior=initial_check, frozen_state_before=frozen_before, frozen_state_after=bc.state_hash(model),
        prior_state_before=prior_before, prior_state_after=bc.state_hash(prior),
        actor_changed=True, value_changed=True, checkpoint_roundtrip_exact=True,
        policy_sha256=bc.file_hash(args.out/'policy.npz'), value_sha256=bc.file_hash(args.out/'value.npz'),
        last_metrics=records[-1], memory=bc.memory_snapshot(device))
    write_json(args.out/'result.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('runs/original-ft-full-seed0/model.npz'))
    parser.add_argument('--policy', type=Path, default=Path('runs/bc-frozen-original-ft-full-seed0-10000/policy.npz'))
    parser.add_argument('--data', type=Path, default=Path('data/train.npz'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stage', choices=('smoke', 'pilot'), default='smoke')
    parser.add_argument('--steps', type=int, default=25)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--horizon', type=int, default=16)
    parser.add_argument('--actor-lr', type=float, default=3e-5)
    parser.add_argument('--value-lr', type=float, default=3e-4)
    parser.add_argument('--gamma', type=float, default=.997)
    parser.add_argument('--lam', type=float, default=.95)
    parser.add_argument('--seed', type=int, default=20261208)
    run(parser.parse_args())
