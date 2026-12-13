"""Read-only real Craftax comparison of frozen BC3000, BC10000 and random.

Policies consume only real RGB observations and past actions. No fitting, no
imagined frames, no offline data loading. Development seeds are declared first.
Record selected episodes as MP4 with FFmpeg.
"""
from dreamerv4.sources import source_file
import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

from dreamerv4.policy import train_bc_frozen as bc
from craftax.craftax_env import make_craftax_env_from_name
from craftax.craftax_classic.constants import Achievement
from PIL import Image, ImageDraw, ImageFont

jax, jnp, np, nnx = bc.jax, bc.jnp, bc.np, bc.nnx
NAMES = ('bc3000', 'bc10000', 'random')
ACTIONS = ('noop', 'left', 'right', 'up', 'down', 'do', 'sleep', 'place_stone',
           'place_table', 'place_furnace', 'place_plant', 'wood_pickaxe',
           'stone_pickaxe', 'iron_pickaxe', 'wood_sword', 'stone_sword', 'iron_sword')
ACHIEVEMENTS = tuple(a.name.lower() for a in Achievement)


def write_json(path, value):
    """Atomically replace a JSON file so a browser never reads a partial update."""
    path = Path(path)
    temporary = path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def frame_image(frame, policy, seed, step, action, reward, alive):
    """Nearest-neighbor real RGB with readable action/return annotations."""
    canvas = Image.new('RGB', (384, 440), '#131923')
    canvas.paste(Image.fromarray(frame).resize((378, 378), Image.Resampling.NEAREST), (3, 32))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', 13)
    draw.text((6, 8), f'{policy} | seed {seed} | step {step}', font=font, fill='white')
    draw.text((6, 416), f'{ACTIONS[action]} | R={reward:.2f} | {"alive" if alive else "ended"}', font=font, fill='white')
    return canvas


class Recorder:
    """Stream annotated RGB to the existing system ffmpeg, without new packages."""
    def __init__(self, path, executable, fps):
        output = str(path.resolve())
        if str(executable).endswith('.exe'):
            output = subprocess.check_output(['wslpath', '-w', output], text=True).strip()
        self.path = path
        self.frames = 0
        self.log = path.with_suffix('.ffmpeg.log').open('wb')
        self.process = subprocess.Popen([str(executable), '-hide_banner', '-loglevel', 'error', '-y',
            '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', '384x440',
            '-framerate', str(fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
            '-preset', 'veryfast', '-crf', '23', '-pix_fmt', 'yuv420p', output],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.log)

    def append(self, image):
        self.process.stdin.write(np.asarray(image, np.uint8).tobytes())
        self.frames += 1

    def close(self):
        self.process.stdin.close()
        code = self.process.wait(timeout=60)
        self.log.close()
        if code != 0 or not self.path.exists() or self.frames < 1:
            raise RuntimeError(f'Video recording failed: {self.path}')


@nnx.jit
def actor(model, head3000, head10000, observations, previous_actions, context, key):
    """Encode current real frames and sample actions; no env state or future input.

    The first half is BC3000, the second BC10000. The <=32-frame buffer slides
    once full, preserving the incoming action of the new observation.
    """
    z, incoming, n = context
    pixels = jnp.round(jnp.clip(observations * 255., 0, 255)).astype(jnp.uint8)
    current = model.tok.encode(pixels)
    z, incoming = (jnp.where(n == bc.train.WIN, jnp.roll(v, -1, axis=1), v) for v in (z, incoming))
    n = jnp.minimum(n, bc.train.WIN - 1)
    z, incoming = z.at[:, n].set(current), incoming.at[:, n].set(previous_actions)
    feature_key, action_key = jax.random.split(key)
    h = bc.frozen_features(model.wm, z, incoming, feature_key)[:, n]
    half = len(h) // 2
    logits = jnp.concatenate((head3000(h[:half]), head10000(h[half:])))
    chosen = jax.random.categorical(action_key, logits, axis=-1).astype(jnp.int32)
    return chosen, (z, incoming, n + 1)


def aggregate(episodes):
    """Return/length and geometric achievement score from per-achievement rates."""
    rates = np.asarray([e['achievements'] for e in episodes], np.float64).mean(0)
    returns = np.asarray([e['return'] for e in episodes])
    return dict(episodes=len(episodes), mean_return=float(returns.mean()),
                std_return=float(returns.std(ddof=1)) if len(episodes) > 1 else 0.,
                achievement_score=float(np.expm1(np.log1p(100 * rates).mean())),
                mean_episode_env_score=float(np.mean([e['env_score'] for e in episodes])),
                mean_length=float(np.mean([e['length'] for e in episodes])),
                achievement_success_rate=dict(zip(ACHIEVEMENTS, rates.tolist(), strict=True)))


def run(args):
    """Freeze protocol, execute matched real worlds, stream viewing, audit weights."""
    if args.episodes < 1 or args.max_steps < 1 or args.record_every < 1:
        raise ValueError('Positive episode count, horizon and record stride required.')
    started = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=False)
    source = args.out / 'source'
    source.mkdir()
    for name in ('evaluate_bc_real.py', 'train_bc_frozen.py', 'train.py', 'original_ft_tokenizer.py', 'kernels.py'):
        shutil.copyfile(source_file(name), source / name)
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    paths = (args.model, args.bc3000, args.bc10000)
    hashes = {str(p): bc.file_hash(p) for p in paths}
    backbone_hash = hashes[str(args.model)]
    plan = dict(environment='Craftax-Classic-Pixels-v1', auto_reset=False,
                diagnostic_seeds=seeds, seed_scope='New local development seeds, not the reserved final policy test.',
                dataset_world_seed_disjointness='Unknown: source dataset seed provenance unavailable.',
                max_steps=args.max_steps, policies=NAMES, action_selection='categorical sampling, temperature1; random uniform17',
                env_rng='same seed and step key across policies; no autoreset',
                actor_inputs='Real RGB and executed past actions only; sliding32-frame context; CTX_SIGNAL0.9 delta0',
                weights=hashes, optimizer_updates=0, record_seed_indices=list(range(min(2, args.episodes))),
                video_fps=10, video_step_stride=args.record_every,
                achievement_score='expm1(mean(log1p(100 * per_achievement_episode_success_rate)))',
                final_policy_test_used=False,
                source_sha256={p.name: bc.file_hash(p) for p in source.iterdir()})
    write_json(args.out / 'plan.json', plan)
    write_json(args.out / 'live.json', dict(status='compiling', step=0, max_steps=args.max_steps, policies=[]))
    env = make_craftax_env_from_name(plan['environment'], auto_reset=False)
    params = env.default_params
    if args.max_steps > params.max_timesteps:
        raise ValueError('Requested horizon exceeds the native episode limit.')
    model = bc.train.load_model(args.model)
    head3000, _ = bc.load_policy(args.bc3000, backbone_hash)
    head10000, _ = bc.load_policy(args.bc10000, backbone_hash)
    modules = (model, head3000, head10000)
    state_before = [bc.state_hash(m) for m in modules]
    reset = jax.jit(jax.vmap(lambda key: env.reset(key, params)))
    advance = jax.jit(jax.vmap(lambda key, state, action: env.step(key, state, action, params)))
    count = args.episodes
    reset_keys = jnp.tile(jax.vmap(jax.random.PRNGKey)(jnp.asarray(seeds, jnp.uint32)), (3, 1))
    observations, state = reset(reset_keys)
    jax.block_until_ready(observations)
    if observations.shape != (count * 3, 63, 63, 3):
        raise ValueError(f'Unexpected real pixel observation shape: {observations.shape}')
    # The three policies must start in identical worlds for each seed.
    np.testing.assert_array_equal(np.asarray(observations[:count]), np.asarray(observations[count:2*count]))
    np.testing.assert_array_equal(np.asarray(observations[:count]), np.asarray(observations[2*count:]))
    total = count * 3
    context = (jnp.zeros((2*count, 32, 4, 4, 32)), jnp.zeros((2*count, 32), jnp.int32), jnp.int32(0))
    previous = jnp.zeros(2 * count, jnp.int32)
    alive, returns, lengths = np.ones(total, bool), np.zeros(total, np.float64), np.zeros(total, np.int32)
    recorders, recordings = {}, []
    for group, name in enumerate(NAMES):
        for i in range(min(2, count)):
            path = args.out / f'{name}-seed{seeds[i]}.mp4'
            recorders[group * count + i] = Recorder(path, args.ffmpeg, 10)
            recordings.append(dict(policy=name, seed=seeds[i], path=path.name))
    trace = dict(actions=[], rewards=[], active=[], done=[], positions=[], health=[])
    final_info = None
    step = 0
    print(f'[real eval] seeds={seeds}, samplingT1, native limit={params.max_timesteps}; no updates', flush=True)
    try:
        while alive.any() and step < args.max_steps:
            actor_key = jax.random.fold_in(jax.random.key(20261208), step)
            chosen_bc, context = actor(model, head3000, head10000, observations[:2*count], previous, context, actor_key)
            random_actions = jax.random.randint(jax.random.fold_in(jax.random.key(20261209), step), (count,), 0, 17)
            actions = jnp.concatenate((chosen_bc, random_actions))
            actions = jnp.where(jnp.asarray(alive), actions, 0)
            keys = jax.vmap(lambda k: jax.random.fold_in(k, step + 1))(reset_keys)
            before = alive.copy()
            obs_next, state_next, reward, done, info = advance(keys, state, actions)
            reward, done = np.asarray(reward), np.asarray(done, bool)
            returns += np.where(before, reward, 0.)
            lengths += before
            trace['actions'].append(np.asarray(actions))
            trace['rewards'].append(np.where(before, reward, 0.))
            trace['active'].append(before)
            trace['done'].append(done & before)
            state = jax.tree.map(lambda new, old: jnp.where(jnp.asarray(before).reshape((total,) + (1,) * (new.ndim - 1)), new, old), state_next, state)
            observations = jnp.where(jnp.asarray(before)[:, None, None, None], obs_next, observations)
            alive &= ~done
            previous = actions[:2*count]
            step += 1
            trace['positions'].append(np.asarray(state.player_position))
            trace['health'].append(np.asarray(state.player_health))
            final_info = info
            if step == 1 or step % args.record_every == 0 or step == args.max_steps or (before & ~alive).any():
                pixels = np.asarray(jnp.round(jnp.clip(observations * 255., 0, 255)).astype(jnp.uint8))
                for index, recorder in recorders.items():
                    if before[index] and (step == 1 or step % args.record_every == 0 or step == args.max_steps or not alive[index]):
                        group, seed_index = divmod(index, count)
                        image = frame_image(pixels[index], NAMES[group], seeds[seed_index], int(lengths[index]),
                                            int(actions[index]), returns[index], alive[index])
                        recorder.append(image)
                if step == 1 or step % 10 == 0 or step == args.max_steps or not alive.any():
                    cards = []
                    for group, name in enumerate(NAMES):
                        index = group * count
                        image = frame_image(pixels[index], name, seeds[0], int(lengths[index]), int(actions[index]), returns[index], alive[index])
                        temporary = args.out / f'.live-{name}.png'
                        image.save(temporary)
                        temporary.replace(args.out / f'live-{name}.png')
                        cards.append(dict(name=name, seed=seeds[0], episode_step=int(lengths[index]),
                                          return_value=float(returns[index]), alive=bool(alive[index]),
                                          completed=int((~alive[group*count:(group+1)*count]).sum())))
                    write_json(args.out / 'live.json', dict(status='running', step=step, max_steps=args.max_steps,
                        elapsed_s=time.perf_counter() - started, policies=cards, episodes_per_policy=count))
            if step % 100 == 0:
                print(f'[real eval] step={step}, alive={alive.sum()}/{total}, elapsed={time.perf_counter()-started:.1f}s', flush=True)
    finally:
        for recorder in recorders.values():
            recorder.close()
    achievements = np.asarray(state.achievements, bool)
    episodes = []
    for group, name in enumerate(NAMES):
        for i, seed in enumerate(seeds):
            index = group * count + i
            achievements_i = achievements[index]
            episodes.append(dict(policy=name, seed=seed, return_value=float(returns[index]),
                **{'return': float(returns[index])}, length=int(lengths[index]),
                terminated=not bool(alive[index]), truncated=bool(alive[index]),
                health=float(state.player_health[index]), achievements=achievements_i.tolist(),
                env_score=float(np.expm1(np.log1p(100 * achievements_i.astype(float)).mean()))))
    summary = {name: aggregate([e for e in episodes if e['policy'] == name]) for name in NAMES}
    np.savez_compressed(args.out / 'transitions.npz', **{k: np.asarray(v) for k, v in trace.items()}, final_achievements=achievements)
    for recording, recorder in zip(recordings, recorders.values(), strict=True):
        recording['video_frames'] = recorder.frames
    state_after = [bc.state_hash(m) for m in modules]
    if state_before != state_after or any(bc.file_hash(p) != hashes[str(p)] for p in paths):
        raise AssertionError('Read-only evaluation changed a checkpoint or in-memory weights.')
    result = dict(status='complete', optimizer_updates=0, total_s=time.perf_counter()-started,
                  total_steps=step, episodes=episodes, summary=summary, recordings=recordings,
                  frozen_state_before=state_before, frozen_state_after=state_after,
                  checkpoints_unchanged=True, initial_worlds_matched=True,
                  native_params=str(params), achievement_names=ACHIEVEMENTS)
    write_json(args.out / 'result.json', result)
    write_json(args.out / 'live.json', dict(status='complete', step=step, max_steps=args.max_steps,
        policies=cards, episodes_per_policy=count, summary=summary, recordings=recordings))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('runs/original-ft-full-seed0/model.npz'))
    parser.add_argument('--bc3000', type=Path, default=Path('runs/bc-frozen-original-ft-full-seed0/policy.npz'))
    parser.add_argument('--bc10000', type=Path, default=Path('runs/bc-frozen-original-ft-full-seed0-10000/policy.npz'))
    parser.add_argument('--out', type=Path, default=Path('runs/bc-real-diagnostic-seeds910000'))
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--seed-start', type=int, default=910000)
    parser.add_argument('--max-steps', type=int, default=10000)
    parser.add_argument('--record-every', type=int, default=2)
    parser.add_argument('--ffmpeg', type=Path, required=True)
    run(parser.parse_args())
