"""Frozen BC10000 temperature sweep in matched real Craftax worlds."""
from dreamerv4.sources import source_file
import argparse
import json
import shutil
import time
from pathlib import Path
from dreamerv4.policy import evaluate_bc_real as real
from dreamerv4.reward.reward_choice_value import clustered_mean

bc, np, jnp, jax, nnx = real.bc, real.np, real.jnp, real.jax, real.nnx
TEMPERATURES = (0., .25, .5, .75, 1., 1.25, 1.5, 2.)


@nnx.jit
def actor(model, head, observations, previous_actions, context, key, temperature):
    """One fixed batch shape and key across temperatures couples actor noise."""
    z, incoming, n = context
    pixels = jnp.round(jnp.clip(observations*255., 0, 255)).astype(jnp.uint8)
    current = model.tok.encode(pixels)
    z, incoming = (jnp.where(n == 32, jnp.roll(v, -1, axis=1), v) for v in (z, incoming))
    n = jnp.minimum(n, 31)
    z, incoming = z.at[:, n].set(current), incoming.at[:, n].set(previous_actions)
    kf, ka = jax.random.split(key)
    h = bc.frozen_features(model.wm, z, incoming, kf)[:, n]
    logits = head(h)
    scaled = logits/jnp.maximum(temperature, 1e-8)
    chosen = jax.lax.cond(temperature == 0., lambda: logits.argmax(-1),
                         lambda: jax.random.categorical(ka, scaled, axis=-1)).astype(jnp.int32)
    logp = jax.nn.log_softmax(scaled)
    entropy = jnp.where(temperature == 0., 0., -(jnp.exp(logp)*logp).sum(-1))
    return chosen, (z, incoming, n+1), entropy


def run(args):
    if args.worlds < 1 or args.repeats < 1 or not 1 <= args.max_steps <= 10000:
        raise ValueError('Positive worlds/repeats and max_steps within1..10000 required.')
    temps = list(TEMPERATURES)
    started = time.perf_counter()
    paths = (args.model, args.policy)
    hashes = {str(p): bc.file_hash(p) for p in paths}
    model = bc.train.load_model(args.model)
    head, _ = bc.load_policy(args.policy, hashes[str(args.model)])
    before = [bc.state_hash(model), bc.state_hash(head)]
    seeds = list(range(args.seed_start, args.seed_start+args.worlds))
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'source').mkdir()
    for name in ('evaluate_bc_temperature.py', 'evaluate_bc_real.py', 'reward_choice_value.py',
                 'train_bc_frozen.py', 'train.py', 'original_ft_tokenizer.py', 'kernels.py'):
        shutil.copyfile(source_file(name), args.out/'source'/name)
    plan = dict(environment='Craftax-Classic-Pixels-v1', auto_reset=False, diagnostic_seeds=seeds,
        temperatures=temps, actor_repeats=args.repeats, max_steps=args.max_steps,
        policy='Frozen BC10000; real RGB and own executed past actions only; sliding32-frame context',
        temperature_rule='T>0 categorical(logits/T); T=0 argmax(logits), no actor architecture changes',
        feature_noise='Unchanged CTX_SIGNAL0.9 delta0; T=0 still has noisy features',
        rng='Each temperature uses the same actor key and batch shape; independent rows for repeats/worlds; same env keys across temperatures AND repeats',
        actor_key_base=71261208, row_order='temperature, then actor_repeat, then world',
        weights=hashes, optimizer_updates=0, final_policy_test_used=False,
        seed_scope='Ten reused development worlds; source offline world-seed disjointness unknown',
        baseline='Fresh T=1 in this same sweep; historical T1 is not paired with the current draws',
        uncertainty='10000 world-cluster bootstrap draws; keep all actor repeats within each world',
        selection='Exploratory sweep; best temperature is selected on these worlds, no independent confirmation',
        source_sha256={p.name: bc.file_hash(p) for p in (args.out/'source').iterdir()})
    real.write_json(args.out/'plan.json', plan)
    env = real.make_craftax_env_from_name(plan['environment'], auto_reset=False)
    params = env.default_params
    assert args.max_steps <= params.max_timesteps
    reset = jax.jit(jax.vmap(lambda k: env.reset(k, params)))
    advance = jax.jit(jax.vmap(lambda k, s, a: env.step(k, s, a, params)))
    world_rows = np.tile(seeds, args.repeats)
    base_keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(world_rows, jnp.uint32))
    keys = jnp.tile(base_keys, (len(temps), 1))
    obs, state = reset(keys)
    n = len(world_rows); total = n*len(temps)
    first = jax.tree.map(lambda v: v[:args.worlds], state)
    for i in range(len(temps)*args.repeats):
        for original, block in zip(jax.tree.leaves(first), jax.tree.leaves(state), strict=True):
            np.testing.assert_array_equal(original, block[i*args.worlds:(i+1)*args.worlds])
    contexts = [(jnp.zeros((n, 32, 4, 4, 32)), jnp.zeros((n, 32), jnp.int32), jnp.int32(0)) for _ in temps]
    previous = jnp.zeros(total, jnp.int32)
    alive = np.ones(total, bool)
    trace = {k: [] for k in ('actions', 'rewards', 'active', 'done', 'positions', 'health', 'entropy')}
    step = 0
    print(f'[temperature]GPU={jax.devices()}; {len(temps)} temperatures x {args.repeats} draws x {args.worlds} worlds', flush=True)
    while alive.any() and step < args.max_steps:
        key = jax.random.fold_in(jax.random.key(plan['actor_key_base']), step)
        chosen, entropies = [], []
        for ti, temp in enumerate(temps):
            sl = slice(ti*n, (ti+1)*n)
            action, contexts[ti], entropy = actor(model, head, obs[sl], previous[sl], contexts[ti], key, jnp.float32(temp))
            chosen.append(action); entropies.append(entropy)
        action = jnp.where(jnp.asarray(alive), jnp.concatenate(chosen), 0)
        step_keys = jax.vmap(lambda k: jax.random.fold_in(k, step+1))(keys)
        fresh_obs, fresh_state, reward, done, _ = advance(step_keys, state, action)
        reward, done = np.asarray(reward), np.asarray(done, bool)
        active = alive.copy()
        state = jax.tree.map(lambda new, old: jnp.where(jnp.asarray(active).reshape(
            (total,)+(1,)*(new.ndim-1)), new, old), fresh_state, state)
        obs = jnp.where(jnp.asarray(active)[:, None, None, None], fresh_obs, obs)
        for name, value in (('actions', action), ('rewards', np.where(active, reward, 0.)),
                            ('active', active), ('done', active & done), ('positions', state.player_position),
                            ('health', state.player_health), ('entropy', np.where(active, np.asarray(jnp.concatenate(entropies)), 0.))):
            trace[name].append(np.asarray(value))
        alive &= ~done
        previous = action
        step += 1
        if step % 100 == 0 or not alive.any() or step == args.max_steps:
            cumulative = np.sum(trace['rewards'], axis=0, dtype=np.float64).reshape(len(temps), n).mean(1)
            live = dict(step=step, alive=alive.reshape(len(temps), n).sum(1).tolist(), mean_return=cumulative.tolist(),
                        temperatures=temps, elapsed_s=time.perf_counter()-started)
            real.write_json(args.out/'live.json', live)
            print(f'[temperature]step={step}; alive={live["alive"]}; R={np.round(cumulative, 3).tolist()}', flush=True)
    trace = {k: np.stack(v) for k, v in trace.items()}
    achievements = np.asarray(state.achievements, bool)
    bc.train.atomic_save_npz(args.out/'transitions.npz', **trace, final_achievements=achievements)
    episode_return = trace['rewards'].sum(0, dtype=np.float64)
    lengths = trace['active'].sum(0)
    baseline = episode_return.reshape(len(temps), n)[temps.index(1.)]
    episodes, summary = [], {}
    for ti, temp in enumerate(temps):
        group = []
        for row, seed in enumerate(world_rows):
            i = ti*n+row
            achievement = achievements[i]
            episode = dict(temperature=temp, repeat=row//args.worlds, seed=int(seed),
                **{'return': float(episode_return[i])}, length=int(lengths[i]), terminated=not bool(alive[i]),
                truncated=bool(alive[i]), health=float(state.player_health[i]), achievements=achievement.tolist(),
                env_score=float(np.expm1(np.log1p(100*achievement.astype(float)).mean())))
            episodes.append(episode); group.append(episode)
        aggregate = real.aggregate(group)
        aggregate['return_ci'] = clustered_mean(episode_return[ti*n:(ti+1)*n], world_rows)
        aggregate['delta_return_vs_T1'] = clustered_mean(episode_return[ti*n:(ti+1)*n]-baseline, world_rows)
        aggregate['returns_by_actor_repeat'] = episode_return[ti*n:(ti+1)*n].reshape(args.repeats, args.worlds).mean(1).tolist()
        aggregate['terminated'] = int((~alive[ti*n:(ti+1)*n]).sum())
        aggregate['truncated'] = int(alive[ti*n:(ti+1)*n].sum())
        mask = trace['active'][:, ti*n:(ti+1)*n]
        aggregate['mean_action_entropy'] = float(trace['entropy'][:, ti*n:(ti+1)*n][mask].mean())
        aggregate['action_counts'] = np.bincount(trace['actions'][:, ti*n:(ti+1)*n][mask], minlength=17).tolist()
        summary[str(temp)] = aggregate
    after = [bc.state_hash(model), bc.state_hash(head)]
    assert before == after
    assert all(bc.file_hash(p) == hashes[str(p)] for p in paths)
    result = dict(status='complete', optimizer_updates=0, summary=summary, episodes=episodes,
        frozen_state_before=before, frozen_state_after=after, checkpoints_unchanged=True, initial_worlds_matched=True,
        total_steps=step, total_s=time.perf_counter()-started, native_params=str(params),
        achievement_names=real.ACHIEVEMENTS, transitions_sha256=bc.file_hash(args.out/'transitions.npz'))
    real.write_json(args.out/'result.json', result)
    print(json.dumps({t: {k: v[k] for k in ('mean_return', 'achievement_score', 'mean_length', 'delta_return_vs_T1')}
                      for t, v in summary.items()}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('runs/original-ft-full-seed0/model.npz'))
    parser.add_argument('--policy', type=Path, default=Path('runs/bc-frozen-original-ft-full-seed0-10000/policy.npz'))
    parser.add_argument('--out', type=Path, default=Path('runs/bc-temperature-seed20261208'))
    parser.add_argument('--worlds', type=int, default=10)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--seed-start', type=int, default=910000)
    parser.add_argument('--max-steps', type=int, default=10000)
    run(parser.parse_args())
