"""Recover exact RGB from the previously saved diagnostic actions/seeds only.

No policy calls and no new training data: each reward, done and position must
match the existing real evaluation before the RGB cache is accepted.
"""
import argparse
import json
import time
from pathlib import Path
from dreamerv4.policy import train_bc_frozen as bc
from craftax.craftax_env import make_craftax_env_from_name

np, jnp, jax = bc.np, bc.jnp, bc.jax


def run(source, out):
    started = time.perf_counter()
    plan = json.loads((source / 'plan.json').read_text())
    result = json.loads((source / 'result.json').read_text())
    with np.load(source / 'transitions.npz', allow_pickle=False) as archive:
        traces = {k: archive[k] for k in archive.files}
    env = make_craftax_env_from_name(plan['environment'], auto_reset=False)
    params = env.default_params
    if str(params) != result['native_params']:
        raise ValueError('Environment parameters changed since the saved evaluation.')
    n = len(plan['diagnostic_seeds'])
    total, steps = 3 * n, len(traces['actions'])
    keys = jnp.tile(jax.vmap(jax.random.PRNGKey)(jnp.asarray(plan['diagnostic_seeds'], jnp.uint32)), (3, 1))
    reset = jax.jit(jax.vmap(lambda key: env.reset(key, params)))
    advance = jax.jit(jax.vmap(lambda key, state, action: env.step(key, state, action, params)))
    obs, state = reset(keys)
    out.mkdir(parents=True, exist_ok=False)
    frames = np.lib.format.open_memmap(out / 'frames.npy', mode='w+', dtype=np.uint8,
                                      shape=(steps + 1, total, 63, 63, 3))
    frames[0] = np.asarray(jnp.round(jnp.clip(obs * 255., 0, 255)).astype(jnp.uint8))
    for t in range(steps):
        step_keys = jax.vmap(lambda k: jax.random.fold_in(k, t + 1))(keys)
        next_obs, next_state, reward, done, _ = advance(step_keys, state, jnp.asarray(traces['actions'][t]))
        active = traces['active'][t]
        np.testing.assert_array_equal(np.asarray(reward)[active], traces['rewards'][t, active])
        np.testing.assert_array_equal(np.asarray(done)[active], traces['done'][t, active])
        state = jax.tree.map(lambda new, old: jnp.where(jnp.asarray(active).reshape((total,) + (1,) * (new.ndim - 1)), new, old), next_state, state)
        obs = jnp.where(jnp.asarray(active)[:, None, None, None], next_obs, obs)
        np.testing.assert_array_equal(np.asarray(state.player_position), traces['positions'][t])
        np.testing.assert_array_equal(np.asarray(state.player_health), traces['health'][t])
        frames[t + 1] = np.asarray(jnp.round(jnp.clip(obs * 255., 0, 255)).astype(jnp.uint8))
        if (t + 1) % 100 == 0:
            print(f'[replay] {t+1}/{steps}; rewards/dones/positions exact', flush=True)
    np.testing.assert_array_equal(np.asarray(state.achievements), traces['final_achievements'])
    frames.flush()
    del frames
    report = dict(status='complete', source=str(source), source_trace_sha256=bc.file_hash(source / 'transitions.npz'),
                  frames_sha256=bc.file_hash(out / 'frames.npy'), shape=[steps + 1, total, 63, 63, 3],
                  optimizer_updates=0, policy_calls=0, replay_rewards_dones_positions_health_achievements_exact=True,
                  new_training_data=False, elapsed_s=time.perf_counter()-started)
    (out / 'replay.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('runs/bc-real-diagnostic-seeds910000'))
    parser.add_argument('--out', type=Path, default=Path('runs/bc-real-diagnostic-seeds910000/rgb-replay'))
    args = parser.parse_args()
    run(args.source, args.out)
