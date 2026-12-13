from pathlib import Path
import time,sys,os
from experiments.sampling import improvements_real as real
from experiments.sampling.improvements_real import (RUN as OLD,MODEL,BC,PH,MH,SEEDS,NAMES,WORLDS,ACTOR_KEY,
    train,bc,jax,jnp,nnx,np,read,dump,sha,im,ENV,PARAMS,ACH,inventory,reset)
from functools import partial
from dataclasses import fields
from craftax.craftax_classic import game_logic
R=Path('runs/imagination-signal-diagnostics-20261212-v1')
R.mkdir(exist_ok=True,parents=True)
ARMS=['A500','A','A1500','B','C','D','B1500']
WAKE=ACH.index('wake_up')
def ck(a,s):
    return OLD/'train'/str(s)/a[0]/(a[1:] or '1000')
def weights():
    out={str(MODEL):MH,str(BC):PH}
    for a in ARMS:
        for s in SEEDS:
            d=ck(a,s)
            rec=read(d/'verified.json')
            assert rec['protocol']==sha(OLD/'protocol.json') and rec['seed']==s
            for f in ('policy.npz','value.npz'): out[str(d/f)]=rec['sha256'][f]
    assert all(sha(p)==v for p,v in out.items())
    return out
def load(a,s):
    d=ck(a,s)
    actor,m=bc.load_policy(d/'policy.npz',MH)
    v,n=im.load_value(d/'value.npz')
    assert m['seed']==s and m['arm']==a[0] and m['completed_steps']==int(d.name)
    return actor,v
def oldwave(a,s,b):
    d=OLD/'real'/f'{a}-{s}'
    f=d/f'wave-{b}.npz'
    assert sha(f)==read(d/'verified.json')['files'][f.name]
    with np.load(f) as z: return dict(z)
def save(path,**kw):
    assert not path.exists(),path
    train.atomic_save_npz(path,**kw)
def pixels(obs):
    return jnp.rint(jnp.clip(obs*255.,0,255)).astype(jnp.uint8)
def keys(ids):
    return jax.vmap(jax.random.PRNGKey)(jnp.asarray(ids,jnp.uint32))
def envstep(s,a,k):
    return jax.vmap(lambda key,x,u:ENV.step_env(key,x,u,PARAMS))(k,s,a)
def perstep(k,t):
    return jax.vmap(lambda x:jax.random.fold_in(x,t+1))(k)
def check():
    assert read(R/'protocol.json')['weights']==weights()
def flush(msg,t):
    print(msg,round(time.perf_counter()-t,3),flush=True)
def asnp(z):
    return jax.tree.map(np.asarray,z)
def keep(mask,x,y):
    return jax.tree.map(lambda a,b:jnp.where(mask.reshape((-1,)+(1,)*(a.ndim-1)),a,b),x,y)
def old_audit():
    from experiments.sampling.improvements_stats import score,bootstrap,contrasts
    rec=read(OLD/'analysis'/'results.json')
    assert not read(OLD/'audit.json')['changed_sources']
    arms={}; ach={}; ret={}; vals={}; metrics={}
    # A release restore has weights but no training trajectories. The compact
    # export contains only the BC rewards and critic predictions for this audit.
    def probe(name, key):
        path = OLD/'probe'/(name+'.npz')
        if path.exists():
            with np.load(path) as z:
                return z[key]
        if sha(OLD/'protocol.json') != sha('configs/sampling/protocol.json'):
            raise FileNotFoundError(path)
        with np.load('results/sampling/probe-inputs.npz') as z:
            return z[name]
    y=(probe('BC','reward')*.997**np.arange(16)).sum(2).mean(1)
    for a in ['BC']+NAMES:
        arrays=[]; ev=[]
        for s in (SEEDS if a!='BC' else [0]):
            rows=[]
            for b in range(10):
                z=oldwave(a,s,b)
                assert np.array_equal(z['seeds'],WORLDS[b*30:b*30+30])
                r=z['reward'].astype(float); t=z['first'][:,WAKE]
                assert np.array_equal(z['achievements'],z['first']>0)
                rows.append(np.column_stack([r.sum(0),r.sum(0)-(t>0),r[:64].sum(0)-((t>0)&(t<=64)),z['achievements']]))
            arrays.append(np.concatenate(rows))
            if s:
                p=probe(f'{a[0]}-{s}-{a[1:] or "1000"}','pred').astype(float)
                ev.append(1-(p-y).var()/y.var())
        x=np.stack(arrays)
        if not s:x=np.repeat(x,5,0)
        ret[a]=x[:,:,0];ach[a]=x[:,:,3:];vals[a]=x[:,:,:3].mean((0,1))
        m=[x[:,:,0].mean(),score(ach[a].mean(1)).mean(),ach[a][:,:,WAKE].mean()]
        np.testing.assert_allclose(m,[rec['arms'][a][k] for k in ['ret','score','wake_up']],atol=1e-8)
        metrics[a]=m+[vals[a][1]-vals['BC'][1],np.mean(ev) if ev else None]
    effects,_=bootstrap(ret,ach,read(OLD/'protocol.json')['inference']['primary'])
    np.testing.assert_allclose(effects['C-BC']['family_ci'],rec['effects']['C-BC']['family_ci'])
    d=contrasts(vals)['balanced']
    dump(R/'previous.json',dict(arms=metrics,balanced=[*d,d[1]-d[2]],C=effects['C-BC']))
if __name__=='__main__':
    t=time.perf_counter()
    w=weights()
    info=dict(weights=w,device=jax.devices('gpu')[0].device_kind,jax=jax.__version__,
              craftax=sha(game_logic.__file__),old=sha(OLD/'protocol.json'))
    if (R/'inputs.json').exists():assert info==read(R/'inputs.json')
    else:dump(R/'inputs.json',info)
    for a in ARMS:
        for s in SEEDS:load(a,s)
    old_audit()
    flush('audit ok',t)
