"""Register once, then validate the exact design and evaluation sources on resume."""
from dreamerv4.sources import source_file
import hashlib
import json
import os
from pathlib import Path
import sys
import importlib.metadata as md

def read(path):
    return json.loads(Path(path).read_bytes())

def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)

C = read('configs/evaluation/final.json')
ROOT = Path(C['run'])
OUT = Path('results/final')
SMOKE = Path('runs/part4-smoke')
SEEDS = C['training_seeds']
NAMES = ['Random','BC10000'] + [f'A997-{s}' for s in SEEDS]
WM = Path('runs/original-ft-full-seed0/model.npz')
BC = Path('runs/bc-frozen-original-ft-full-seed0-10000/policy.npz')
PARENT = Path('configs/sampling/protocol.json')
WEIGHTS = {r['path']:r['sha256'] for r in read('checkpoints/final.json')['weights']}
B = C['batch']
F = C['forecast_batch']
D = C['draws']
H = max(C['horizons'])
WORLDS = list(range(C['start'], C['start']+C['worlds']))

def policy(i):
    if i < 2:
        return BC if i else None
    return Path('runs/imagination-improvements-20261212-v1/train') / str(SEEDS[i-2]) / 'A/1000/policy.npz'

def weights():
    assert len(WEIGHTS)==12 and read(PARENT)['seeds']==SEEDS
    for p,v in WEIGHTS.items():
        assert sha(p)==v,p
    assert read(PARENT)['base_plan']['weights']=={str(p):WEIGHTS[str(p)] for p in (WM,BC)}

def sources():
    names = ['final_protocol','final_evaluate','final_forecast','improvements_real','train',
             'train_imagination','train_bc_frozen','evaluate_reward_long','train_reward_twohot',
             'evaluate_bc_real','kernels','original_ft_tokenizer','improvements_train','improvements_audit',
             'diamond_data','training_trace','wandb_tracking','cache_latents',
             'final_statistics','final_verify','final_videos']
    paths = [source_file(n + '.py') for n in names + ['sources']]
    for p in paths.copy():
        paths.extend(d / '__init__.py' for d in p.parents if d != Path('.'))
    return {p.as_posix(): sha(p) for p in sorted(set(paths))}

def locked():
    path=ROOT/'protocol.json'
    digest=sha(path)
    assert digest==(ROOT/'protocol.sha256').read_text().strip()
    plan=read(path)
    assert plan['config']==C and plan['sources']==sources() and plan['weights']==WEIGHTS
    assert plan['policies']==NAMES and plan['worlds']==WORLDS
    assert plan['training_protocol']==sha(PARENT)
    weights()
    return digest

def register():
    from evaluation.final_evaluate import load, PARAMS, ACH, jax
    assert len(WORLDS)==1000 and len(NAMES)==7 and len(WORLDS)%B==C['forecast_worlds']%F==B%F==0
    assert md.version('craftax')=='1.5.0' and jax.default_backend()=='gpu'
    weights()
    load()
    plan=dict(config=C, sources=sources(), weights=WEIGHTS, training_protocol=sha(PARENT),
        policies=NAMES, worlds=WORLDS, episodes=7000, achievements=list(ACH),
        environment='Craftax-Classic-Pixels-v1', params=str(PARAMS),auto_reset=False,
        versions={k:md.version(k) for k in ['numpy','optax','jax','jaxlib','flax','craftax','scipy','matplotlib','pillow']},
        python=sys.version, device=jax.devices()[0].device_kind,
        flags={k:os.getenv(k) for k in ['XLA_FLAGS','XLA_PYTHON_CLIENT_PREALLOCATE']},
        history='No match in known evaluations, plans, source, CSV, JSON or saved world arrays. Offline collector seeds unknown.',
        native='One empty reset per policy/world. RGB only, incoming NOOP, causal last 32. T=1 categorical, Random uniform logits. Include first terminal reward, then mask to zero through padding.',
        rng='PRNGKey(world) reset, fold_in(world key,t+1) environment. Native fold world then zero-based t into key(actor_key), split feature then action per row. Matched across policies.',
        forecast='First 200 worlds. One H128 path per draw and mode. Mode-shared key(forecast_key) folded with first world of each ten, world-major 4 draws, split initial/scan then action/done/latent/feature per step. Closed uses generated context only. Open uses recorded actions and stops accumulating after real terminal, NOOP padding. Both use sampled pre-transition done inclusive and post-transition reward. Continuous paths for soft survival. Report uncensored model terminal incidence separately from open return cutoff.',
        videos='First world, first RL seed, Random and BC. Full native and synchronized, first draw both modes through min(H128, real length, sampled WM length).',
        replay='First ten per policy plus every iron pickaxe or diamond via step_env.',
        primary='Mean full native episode return, A997 minus shared BC10000. Average all five seeds equally.',
        secondary='Mean per-seed geometric score, 22 rates, length, quantiles, sleep, pickaxe times, reward components, prefixes/tail, forecast errors, terminal incidence. Exploratory.',
        uncertainty='Percentile 95%, PCG64 seed+1 for training, seed for worlds, add 10 for forecasts. Independent training and world resampling with replacement, paired worlds for all arms, BC once. Nonlinear score recomputed per seed. Secondary CIs nominal.',
        resume='Atomic NPZ with protocol digest, exact world order and policy. Validate and skip completed waves. Never replace a completed wave or change worlds.')
    path=ROOT/'protocol.json'
    ROOT.mkdir(parents=True,exist_ok=True)
    if path.exists():
        return locked()
    assert not list(ROOT.glob('**/*.npz'))
    dump(path,plan)
    (ROOT/'protocol.sha256').write_text(sha(path)+'\n')
    return locked()

if __name__=='__main__':
    print(register())
