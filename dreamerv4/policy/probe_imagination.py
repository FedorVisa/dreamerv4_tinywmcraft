"""Paired BC/RL model-return diagnostic on fixed sampled offline train starts."""
from dreamerv4.sources import source_file
import argparse
import json
from pathlib import Path
from dreamerv4.policy import train_imagination as m

np, jnp, jax = m.np, m.jnp, m.jax


def run(out, batches, *, horizon=None, policies=None, output=None):
    """Use legacy paired mode or compare named checkpoints on the source starts.

    Explicit output prevents modifying the original training run. The same source
    IDs, B, horizon and PRNG keys are used for every head in one process.
    """
    plan = json.loads((out/'plan.json').read_text())
    result = json.loads((out/'result.json').read_text())
    assert result['status'] == 'complete' and plan['stage'] == 'pilot'
    model_path, bc_path = map(Path, plan['weights'])
    model = m.train.load_model(model_path)
    prior, _ = m.bc.load_policy(bc_path, m.bc.file_hash(model_path))
    policies = policies or {'bc10000': str(bc_path), 'rl_h16': str(out/'policy.npz')}
    if next(iter(policies)) != 'bc10000' or Path(policies['bc10000']) != bc_path:
        raise ValueError('First probe policy must be the fixed BC10000 prior.')
    names = list(policies)
    heads = [prior if name == 'bc10000' else m.bc.load_policy(Path(path), m.bc.file_hash(model_path))[0]
        for name, path in policies.items()]
    fingerprints = {p: m.bc.file_hash(Path(p)) for p in policies.values()}
    before = [m.bc.state_hash(x) for x in (model, prior, *heads)]
    diagnostic_horizon = plan['H'] if horizon is None else horizon
    destination = out if output is None else output
    if output is not None:
        destination.mkdir(parents=True, exist_ok=False)
    index = np.load(out/'context-index.npy', allow_pickle=False)
    with np.load(out/'sampled-contexts.npz', allow_pickle=False) as archive:
        selections = archive['ids'][:batches]
    raw = jnp.asarray(np.load(model_path.parent/'latent-cache/train.npy', allow_pickle=False))
    with np.load('data/train.npz', allow_pickle=False) as archive:
        actions = jnp.asarray(archive['actions'], jnp.int32)
    rows = []
    arrays = {k: [] for k in ('rewards', 'active', 'continuation', 'kl', 'entropy', 'actions')}
    for batch_id, ids in enumerate(selections):
        state = m.gather_context(raw, actions, model.tok.mean[...], model.tok.std[...], jnp.asarray(index[ids]))
        for policy_id, head in enumerate(heads):
            rollout = m.imagine(model, head, state, jax.random.fold_in(jax.random.key(81261209), batch_id), horizon=diagnostic_horizon)
            h, a, r, c, valid, _ = rollout
            features = h[:, :-1]
            logp = jax.nn.log_softmax(m.policy_logits(head, features))
            prior_logp = jax.nn.log_softmax(m.policy_logits(prior, features))
            kl = (jnp.exp(logp)*(logp-prior_logp)).sum(-1)
            entropy = -(jnp.exp(logp)*logp).sum(-1)
            for name, value in (('rewards', r), ('active', valid), ('continuation', c),
                                ('kl', kl), ('entropy', entropy), ('actions', a)):
                arrays[name].append(np.asarray(value))
            rows.append(dict(batch=batch_id, policy=names[policy_id],
                predicted_return=float(r.sum(1).mean()), kl=float(m.masked_mean(kl, valid)),
                entropy=float(m.masked_mean(entropy, valid)), done_fraction=float(jnp.any(valid & ~c, 1).mean())))
    # [batch,policy,B,H] keeps paired start coordinates explicit.
    arrays = {k: np.stack(v).reshape(len(selections), len(names), plan['B'], diagnostic_horizon) for k, v in arrays.items()}
    m.train.atomic_save_npz(destination/'fixed-model-probe.npz', **arrays, context_ids=selections)
    by_policy = {}
    for policy_id, name in enumerate(names):
        mask = arrays['active'][:, policy_id]
        by_policy[name] = dict(predicted_return=float(arrays['rewards'][:, policy_id].sum(-1).mean()),
            kl=float(arrays['kl'][:, policy_id][mask].mean()), entropy=float(arrays['entropy'][:, policy_id][mask].mean()),
            done_fraction=float(np.any(mask & ~arrays['continuation'][:, policy_id], -1).mean()))
    assert before == [m.bc.state_hash(x) for x in (model, prior, *heads)]
    assert all(m.bc.file_hash(Path(p)) == digest for p, digest in fingerprints.items())
    summary = dict(scope='Train diagnostic on fixed offline contexts, not independent validation or real return',
        starts=len(selections)*plan['B'], H=diagnostic_horizon, seed=81261209, optimizer_updates=0,
        policies=names, policy_sha256=fingerprints, starts_source=str(out),
        context_index_sha256=m.bc.file_hash(out/'context-index.npy'),
        pairing='Same offline prefix, rollout key and batch shape across BC/RL; one rollout per start/policy',
        summary=by_policy, batches=rows, frozen_hashes_equal=True,
        predicted_return_delta=by_policy[names[-1]]['predicted_return']-by_policy['bc10000']['predicted_return'],
        source_sha256={name: m.bc.file_hash(source_file(name)) for name in
            ('probe_imagination.py', 'train_imagination.py')},
        training_policy_sha256=m.bc.file_hash(out/'policy.npz'),
        arrays_sha256=m.bc.file_hash(destination/'fixed-model-probe.npz'))
    m.write_json(destination/'fixed-model-probe.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=Path('runs/imagination-h16-pilot-seed20261208'))
    p.add_argument('--batches', type=int, default=4)
    p.add_argument('--horizon', type=int)
    p.add_argument('--policies', type=Path, help='Ordered JSON name->checkpoint paths; first is bc10000')
    p.add_argument('--out', type=Path, help='Fresh diagnostic directory; leaves training controls untouched')
    args = p.parse_args()
    if args.batches < 1:
        raise ValueError('Positive batch count required.')
    if args.horizon is not None and args.horizon < 1:
        raise ValueError('Positive diagnostic horizon required.')
    policies = json.loads(args.policies.read_text()) if args.policies else None
    run(args.run, args.batches, horizon=args.horizon, policies=policies, output=args.out)
