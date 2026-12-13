"""Shared experiment configuration, read-only references and registration."""
from dreamerv4.sources import source_file
from experiments.sampling.improvements_train import (m, jax, jnp, nnx, np, bc, train, SEEDS, MH, PH, BASE,
    MODEL, BC, CACHE, LABELS, H16, ROOT as OLD, Sampler, inputs, read, dump, sha)
from pathlib import Path
import importlib.metadata as md
import shutil
R=Path('runs/imagination-series3-20261212-v1')
S2=Path('runs/imagination-signal-diagnostics-20261212-v1')
WORLDS=list(range(962000,962300))
ACTOR_KEY=470513
ARMS=['G990','G970','K4-Control','K4-LOO','K4-LOO-CRN','K4-Control-CRN']
PRIMARY=[['G990','A997'],['G970','A997'],['K4-LOO','K4-Control'],['K4-LOO-CRN','K4-LOO']]
def gamma(a):return {'G990':.99,'G970':.97}.get(a,.997)
def arms():return ARMS+(['CAL997'] if read(R/'calibrator.json')['passed'] else [])
def methods():return ['BC','A997',*arms(),'A1500','A-sync']
def path(a,s):
    if a=='BC':return BC
    if a in ('A997','A1500'):return OLD/'train'/str(s)/'A'/('1500' if a=='A1500' else '1000')/'policy.npz'
    return R/'train'/str(s)/a/'1000/policy.npz'
def candidates():
    for a in methods():
        for s in ([0] if a=='BC' else SEEDS):
            yield a,s,path(a,s)
def coefficients(a):
    if a!='CAL997':return (1.,0.)
    rec=read(R/'calibrator.json')
    assert rec['passed']
    return tuple(rec['ab'])
def register():
    p1,p2=[read(d/'protocol.json') for d in [OLD,S2]]
    assert p1['base_plan']==BASE and SEEDS==p1['seeds']
    assert all(sha(source_file(k))==v for k,v in p1['source'].items())
    assert all(sha(k)==v for k,v in p2['weights'].items())
    assert not set(WORLDS).intersection(p1['real']['worlds'])
    versions={k:md.version(k) for k in p1['versions']}
    assert versions==p1['versions']
    files=[*p1['source'],'improvements_real.py','improvements_stats.py','signal_diagnostics_metrics.py',
        *sorted(k.name for k in Path(__file__).parent.glob('series3_*.py'))]
    assert read(R/'smoke.json')['passed']
    spec=dict(base=BASE,legacy_protocols=[sha(d/'protocol.json') for d in [OLD,S2]],weights=p2['weights'],
        versions=versions,device=jax.devices('gpu')[0].device_kind,
        hypotheses=['smaller gamma reduces long horizon bias but may hurt planning','first action LOO improves signs',
                    'CRN may reduce paired variance','offline affine or bias may improve hazard'],
        arms=ARMS+['CAL997 conditional'],controls=['BC','A997','A1500','A-sync'],seeds=SEEDS,
        sensitivity='Additional 5 A-sync fits (.997, identical optimizer and new runtime) because archival first-step advantage differs by max .069 despite same-function parity. A997 remains primary. Show deltas vs A-sync separately.',
        gamma={a:gamma(a) for a in ARMS+['A997','CAL997']},
        budget='30 + 5 synchronized + conditional 5 new fits, 16x16x1000 each, sequential; 500 backup, 1000 only primary, A from series 1',
        sampling='previous A PCG64 and fold_in, group first 4 distinct in order (refill within length if needed), repeat each 4 times; common h0; iid categorical at all steps; CRN shares latent cache+Euler, feature noise and uniform done within groups, LOO replaces only actor t0',
        real=dict(worlds=WORLDS,actor_seed=ACTOR_KEY,env='Craftax-Classic-Pixels-v1',batch=30,
              design='default no autoreset T1 full, same RNG scheme as series1, replay first 3 and all iron pickaxes and diamonds'),
        inference=dict(primary=PRIMARY,conditional=['CAL997','A997'],secondary='all vs BC and A997, CRN controls interaction exploratory',
          method='paired crossed percentile bootstrap B=50000 seed 321612, shared BC, 95% nominal + Bonferroni over 4 or 5 eligible primary comparisons',
          outcome='undiscounted full native episode return; secondary standard score from 22 rates individually per seed then mean (series 1); also pooled score, each achievement, length, prefixes 32/64/128, tail64, sleep, wake, health residual'),
        calibration='death only, exclude truncation, causal z draw 0. PCG64 13612 shuffled 250 streams, first 50 locked, 5 folds on 200. Select lowest pooled OOF NLL of bias/positive affine vs identity. Require >=4/5 wins vs identity, finite positive slopes, heldout paired stream bootstrap upper 95% NLL delta <0 (10000, seed 312), no worse heldout Brier and absolute total death count error. Freeze dev fit without refit. H16/64 descriptive.',
        diagnostics='H4/8/16/32/64/128. paired native resets vs continuous WM, open recorded actions until actual terminal. fixed offline common probe 256 endpoints. CRN fixed 64 contexts x4 actions x16 draws. No tuning on real data.',
        smoke=sha(R/'smoke.json'),sources={source_file(f).as_posix():sha(source_file(f)) for f in files})
    dest=R/'protocol.json'
    assert not dest.exists()
    (R/'source').mkdir(exist_ok=True)
    for f in files:shutil.copyfile(source_file(f),R/'source'/f)
    dump(dest,spec)
    print(sha(dest),versions)
if __name__=='__main__':register()
