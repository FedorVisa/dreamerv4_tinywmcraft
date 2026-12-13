"""Paired last-checkpoint RL vs BC10000, new diagnostic worlds, sampling T=1."""
from dreamerv4.sources import source_file
import argparse
import json
import shutil
import time
from pathlib import Path
from dreamerv4.policy import evaluate_bc_temperature as temperature
from dreamerv4.policy import train_imagination as imagination

real, bc = temperature.real, temperature.bc
np, jnp, jax = bc.np, bc.jnp, bc.jax
NAMES = ('bc10000', 'rl_h16')


@bc.nnx.jit
def actor(model, head, observations, previous_actions, context, key):
    """Real-observation actor with the pilot's explicit BF16 layer boundaries."""
    z, incoming, n = context
    pixels = jnp.round(jnp.clip(observations*255., 0, 255)).astype(jnp.uint8)
    current = model.tok.encode(pixels)
    z, incoming = (jnp.where(n == 32, jnp.roll(v, -1, axis=1), v) for v in (z, incoming))
    n = jnp.minimum(n, 31)
    z, incoming = z.at[:, n].set(current), incoming.at[:, n].set(previous_actions)
    kf, ka = jax.random.split(key)
    h = bc.frozen_features(model.wm, z, incoming, kf)[:, n]
    logits = imagination.policy_logits(head, h)
    action = jax.random.categorical(ka, logits, axis=-1).astype(jnp.int32)
    logp = jax.nn.log_softmax(logits)
    return action, (z, incoming, n+1), -(jnp.exp(logp)*logp).sum(-1)


def run(args):
    if args.worlds < 2 or args.repeats < 1 or not 1 <= args.max_steps <= 10000:
        raise ValueError('worlds>=2, repeats>=1 and max_steps within1..10000 required.')
    started = time.perf_counter()
    paths = (args.model, args.bc, args.rl)
    hashes = {str(p): bc.file_hash(p) for p in paths}
    training_dir = args.rl.parent.parent if args.rl.parent.name == 'checkpoints' else args.rl.parent
    training = json.loads((training_dir/'result.json').read_text())
    training_plan = json.loads((training_dir/'plan.json').read_text())
    if training['status'] != 'complete' or training_plan['stage'] != 'pilot':
        raise ValueError('Evaluate only completed predeclared main pilot.')
    checkpoint_step = args.checkpoint_step if args.checkpoint_step is not None else training_plan['U']
    checkpoint_meta = bc.train.load_meta(args.rl)
    if checkpoint_meta['completed_steps'] != checkpoint_step:
        raise ValueError('Checkpoint step differs from predeclared evaluation step.')
    if checkpoint_meta['protocol_sha256'] != bc.file_hash(training_dir/'plan.json'):
        raise ValueError('Checkpoint/training protocol mismatch.')
    if checkpoint_step == training_plan['U'] and training['policy_sha256'] != hashes[str(args.rl)]:
        raise ValueError('Last checkpoint fingerprint mismatch.')
    if checkpoint_step != training_plan['U'] and not (checkpoint_step == 500 and training_plan['U'] == 1000):
        raise ValueError('Only predeclared rerun500 diagnostic or final checkpoint allowed.')
    if training_plan['weights'][str(args.bc)] != hashes[str(args.bc)]:
        raise ValueError('RL provenance or prior mismatch.')
    names = ('bc10000', args.name)
    if args.name == 'bc10000':
        raise ValueError('RL policy needs a distinct name.')
    model = bc.train.load_model(args.model)
    heads = [bc.load_policy(p, hashes[str(args.model)])[0] for p in (args.bc, args.rl)]
    before = [bc.state_hash(m) for m in (model, *heads)]
    seeds = list(range(args.seed_start, args.seed_start+args.worlds))
    if set(seeds) & set(range(910000, 910010)):
        raise ValueError('Use fresh worlds, not reused temperature/ranking worlds.')
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'source').mkdir()
    for name in ('evaluate_imagination.py', 'evaluate_bc_temperature.py', 'evaluate_bc_real.py',
                 'reward_choice_value.py', 'train_bc_frozen.py', 'train.py', 'original_ft_tokenizer.py', 'kernels.py',
                 'train_imagination.py', 'train_reward_twohot.py', 'evaluate_reward_long.py'):
        shutil.copyfile(source_file(name), args.out/'source'/name)
    plan = dict(environment='Craftax-Classic-Pixels-v1', auto_reset=False, diagnostic_seeds=seeds,
        policies=names, actor_repeats=args.repeats, max_steps=args.max_steps, temperature=1.,
        rng='Matched native states and env keys across policies/repeats. Same actor key and B shape across policies; independent actor draws across repeat rows.',
        actor_key_base=81261208, row_order='policy, then actor_repeat, then world',
        actor_inputs='Real RGB, own past executed actions, <=32-frame context, CTX_SIGNAL0.9 delta0',
        weights=hashes, optimizer_updates=0, final_policy_test_used=False,
        source_offline_world_seed_disjointness='Unknown; offline source world seeds unavailable',
        selection='Predeclared final checkpoint or conditional rerun500 diagnostic; reused diagnostic worlds, not final test',
        training_run=str(training_dir), checkpoint_step=checkpoint_step,
        primary='Full episode return paired RL minus BC, 95% percentile bootstrap over worlds keeping repeats together',
        source_sha256={p.name: bc.file_hash(p) for p in (args.out/'source').iterdir()})
    real.write_json(args.out/'plan.json', plan)
    env = real.make_craftax_env_from_name(plan['environment'], auto_reset=False)
    params = env.default_params
    reset = jax.jit(jax.vmap(lambda k: env.reset(k, params)))
    advance = jax.jit(jax.vmap(lambda k, s, a: env.step(k, s, a, params)))
    world_rows = np.tile(seeds, args.repeats)
    keys = jnp.tile(jax.vmap(jax.random.PRNGKey)(jnp.asarray(world_rows, jnp.uint32)), (2, 1))
    obs, state = reset(keys)
    n, total = len(world_rows), 2*len(world_rows)
    for original in jax.tree.leaves(state):
        for i in range(2*args.repeats):
            np.testing.assert_array_equal(np.asarray(original[:args.worlds]),
                np.asarray(original[i*args.worlds:(i+1)*args.worlds]))
    contexts = [(jnp.zeros((n, 32, 4, 4, 32)), jnp.zeros((n, 32), jnp.int32), jnp.int32(0)) for _ in heads]
    previous, alive = jnp.zeros(total, jnp.int32), np.ones(total, bool)
    trace = {k: [] for k in ('actions', 'rewards', 'active', 'done', 'positions', 'health', 'entropy')}
    step = 0
    print(f'[paired real] {args.worlds} new worlds x {args.repeats} repeats x BC/RL, T=1', flush=True)
    while alive.any() and step < args.max_steps:
        key = jax.random.fold_in(jax.random.key(plan['actor_key_base']), step)
        chosen, entropies = [], []
        for i, head in enumerate(heads):
            sl = slice(i*n, (i+1)*n)
            action, contexts[i], entropy = actor(model, head, obs[sl], previous[sl], contexts[i], key)
            chosen.append(action); entropies.append(entropy)
        action = jnp.where(jnp.asarray(alive), jnp.concatenate(chosen), 0)
        step_keys = jax.vmap(lambda k: jax.random.fold_in(k, step+1))(keys)
        new_obs, new_state, r, done, _ = advance(step_keys, state, action)
        r, done = np.asarray(r), np.asarray(done, bool)
        active = alive.copy()
        state = jax.tree.map(lambda new, old: jnp.where(jnp.asarray(active).reshape(
            (total,)+(1,)*(new.ndim-1)), new, old), new_state, state)
        obs = jnp.where(jnp.asarray(active)[:, None, None, None], new_obs, obs)
        for name, a in (('actions', action), ('rewards', np.where(active, r, 0.)), ('active', active),
                       ('done', active & done), ('positions', state.player_position), ('health', state.player_health),
                       ('entropy', np.where(active, np.asarray(jnp.concatenate(entropies)), 0.))):
            trace[name].append(np.asarray(a))
        alive &= ~done
        previous = action
        step += 1
        if step % 100 == 0 or not alive.any() or step == args.max_steps:
            live = dict(step=step, alive=alive.reshape(2, n).sum(1).tolist(),
                mean_return=np.sum(trace['rewards'], axis=0, dtype=np.float64).reshape(2, n).mean(1).tolist(),
                elapsed_s=time.perf_counter()-started)
            real.write_json(args.out/'live.json', live)
            print(f'[real step{step}] {live}', flush=True)
    trace = {k: np.stack(v) for k, v in trace.items()}
    achievements = np.asarray(state.achievements, bool)
    bc.train.atomic_save_npz(args.out/'transitions.npz', **trace, final_achievements=achievements)
    returns = trace['rewards'].sum(0, dtype=np.float64)
    episodes, summary = [], {}
    for group, name in enumerate(names):
        rows = []
        for row, seed in enumerate(world_rows):
            i = group*n+row
            achievement = achievements[i]
            episode = dict(policy=name, repeat=row//args.worlds, seed=int(seed),
                **{'return': float(returns[i])}, length=int(trace['active'][:, i].sum()),
                terminated=not bool(alive[i]), truncated=bool(alive[i]), achievements=achievement.tolist(),
                env_score=float(np.expm1(np.log1p(100*achievement.astype(float)).mean())))
            episodes.append(episode); rows.append(episode)
        aggregate = real.aggregate(rows)
        aggregate['return_ci'] = temperature.clustered_mean(returns[group*n:(group+1)*n], world_rows)
        aggregate['terminated'], aggregate['truncated'] = int((~alive[group*n:(group+1)*n]).sum()), int(alive[group*n:(group+1)*n].sum())
        active = trace['active'][:, group*n:(group+1)*n]
        aggregate['mean_action_entropy'] = float(trace['entropy'][:, group*n:(group+1)*n][active].mean())
        aggregate['action_counts'] = np.bincount(trace['actions'][:, group*n:(group+1)*n][active], minlength=17).tolist()
        summary[name] = aggregate
    after = [bc.state_hash(m) for m in (model, *heads)]
    assert before == after and all(bc.file_hash(p) == hashes[str(p)] for p in paths)
    result = dict(status='complete', optimizer_updates=0, summary=summary, episodes=episodes,
        delta_return_rl_minus_bc=temperature.clustered_mean(returns[n:]-returns[:n], world_rows),
        frozen_state_before=before, frozen_state_after=after, initial_worlds_matched=True,
        checkpoints_unchanged=True, total_steps=step, total_s=time.perf_counter()-started,
        native_params=str(params), achievement_names=real.ACHIEVEMENTS,
        transitions_sha256=bc.file_hash(args.out/'transitions.npz'))
    real.write_json(args.out/'result.json', result)
    print(json.dumps(dict(summary=summary, delta=result['delta_return_rl_minus_bc']), indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=Path('runs/original-ft-full-seed0/model.npz'))
    p.add_argument('--bc', type=Path, default=Path('runs/bc-frozen-original-ft-full-seed0-10000/policy.npz'))
    p.add_argument('--rl', type=Path, default=Path('runs/imagination-h16-pilot-seed20261208/policy.npz'))
    p.add_argument('--out', type=Path, default=Path('runs/imagination-h16-real-seed920000'))
    p.add_argument('--worlds', type=int, default=20)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--seed-start', type=int, default=920000)
    p.add_argument('--max-steps', type=int, default=10000)
    p.add_argument('--name', default='rl_h16')
    p.add_argument('--checkpoint-step', type=int)
    run(p.parse_args())
