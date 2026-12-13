"""Frozen native rollouts. No training data, optimizer or control heuristics."""
import sys
import time
from dataclasses import fields
import numpy as np
from evaluation.final_protocol import (C, NAMES, SEEDS, B, WM, BC, PARENT, WEIGHTS, ROOT, SMOKE,
                            WORLDS, locked, weights, policy, sha, dump)
from experiments.sampling.improvements_real import ENV, PARAMS, ACH, inventory, reset, im, bc, train, jax, jnp, nnx

def load():
    weights()
    model=train.load_model(WM)
    assert train.load_meta(WM)['completed_steps']==19000
    heads=[None]
    for i in range(1,len(NAMES)):
        p=policy(i)
        head,meta=bc.load_policy(p,WEIGHTS[str(WM)])
        if i==1:
            assert meta['completed_steps']==10000 and meta['seed']==0
        else:
            _,vm=im.load_value(p.with_name('value.npz'))
            for rec in (meta,vm):
                assert rec['seed']==SEEDS[i-2] and rec['arm']=='A' and rec['completed_steps']==1000
                assert rec['protocol_sha256']==sha(PARENT) and rec['source_bc_sha256']==WEIGHTS[str(BC)]
                assert rec['backbone_sha256']==WEIGHTS[str(WM)]
        heads.append(head)
    for module, loaded in tuple(sys.modules.items()):
        if module.split('.')[0] in ('dreamerv4', 'evaluation', 'experiments'):
            path = train.Path(*module.split('.'))
            expected = path / '__init__.py' if hasattr(loaded, '__path__') else path.with_suffix('.py')
            assert train.Path(loaded.__file__).resolve() == expected.resolve(), module
    return model,heads

def frozen(model,heads):
    return [bc.state_hash(x) for x in [model,*heads[1:]]]

def pixels(obs):
    return jnp.rint(jnp.clip(obs*255.,0,255)).astype(jnp.uint8)

def append(ctx,current,prev):
    z,a,n=ctx
    z,a=(jnp.where(n==32,jnp.roll(x,-1,1),x) for x in (z,a))
    n=jnp.minimum(n,31)
    return z.at[:,n].set(current),a.at[:,n].set(prev),n+1

def hazard(model,h,a):
    x=jnp.concatenate((h,model.wm.embed(a)),-1)
    return jax.nn.sigmoid(model.wm.done(x).astype(jnp.float32)[:,0])

def choose(head,h,random):
    assert h.shape[-1]==256
    logits=im.policy_logits(head,h)
    assert logits.shape[-1]==17
    return jnp.where(random,jnp.zeros_like(logits),logits)

@nnx.jit
def advance(model,head,random,keys,actors,carry):
    def one(carry,_):
        state,obs,prev,ctx,alive,t=carry
        ctx=append(ctx,model.tok.encode(pixels(obs)),prev)
        z,a,n=ctx
        kf,ka=jax.vmap(lambda k:jax.random.split(jax.random.fold_in(k,t)))(actors).swapaxes(0,1)
        tau=jnp.full(a.shape,train.CTX_SIGNAL)
        x=jax.vmap(train.noised)(z,tau[...,None,None,None],kf)
        h=model.wm(x,tau,a,delta=0.)[1][:,n-1]
        logits=choose(head,h,random)
        sampled=jax.vmap(jax.random.categorical)(ka,logits).astype(jnp.int32)
        action=jnp.where(alive,sampled,0)
        step_keys=jax.vmap(lambda k:jax.random.fold_in(k,t+1))(keys)
        rgb,new,r,d,_=jax.vmap(lambda k,s,u:ENV.step(k,s,u,PARAMS))(step_keys,state,action)
        trace=dict(action=action.astype(jnp.uint8),reward=r,done=d,inventory=inventory(new),
            bits=new.achievements,health=state.player_health,post_health=new.player_health,
            energy=state.player_energy,post_energy=new.player_energy,asleep=state.is_sleeping,
            post_sleep=new.is_sleeping,prob=hazard(model,h,action),finite=jnp.isfinite(logits).all(1))
        trace={k:jnp.where(alive.reshape((-1,)+(1,)*(v.ndim-1)),v,0).astype(v.dtype) for k,v in trace.items()}
        return (new,rgb,action,ctx,alive&~d,t+1),dict(trace,active=alive)
    return jax.lax.scan(one,carry,None,length=C['block'])

def identity(i,ids,digest):
    return dict(policy=NAMES[i],training_seed=SEEDS[i-2] if i>=2 else -1,worlds=np.array(ids),
                policy_sha256=WEIGHTS[str(policy(i))] if i else 'none',wm_sha256=WEIGHTS[str(WM)],protocol=digest)

def check(path,meta):
    with np.load(path) as z:
        for k,v in meta.items():
            np.testing.assert_array_equal(z[k],v)
        for k in z.files:
            x=z[k]
            if x.dtype.kind=='f':
                assert np.isfinite(x).all(),(path,k)
        if 'length' in z:
            length=z['length']
            assert ((length>0)&(length<=PARAMS.max_timesteps)).all()
            t=np.arange(len(z['active']))[:,None]
            np.testing.assert_array_equal(z['active'],t<length)
            np.testing.assert_array_equal(z['done'],t==length-1)
            assert not z['reward'][~z['active']].any() and (z['action']<17).all()
        return int(z['active'].sum())

def wave(path,model,head,random,meta):
    start=time.perf_counter()
    ids=jnp.array(meta['worlds'],jnp.uint32)
    keys=jax.vmap(jax.random.PRNGKey)(ids)
    actors=jax.vmap(lambda w:jax.random.fold_in(jax.random.key(C['actor_key']),w))(ids)
    obs,state=reset(keys)
    assert not np.asarray(inventory(state)).any() and not np.asarray(state.achievements).any()
    initial=np.asarray(pixels(obs))
    ctx=(jnp.zeros((B,32,4,4,32)),jnp.zeros((B,32),jnp.int32),jnp.int32(0))
    carry=(state,obs,jnp.zeros(B,jnp.int32),ctx,jnp.ones(B,bool),jnp.int32(0))
    blocks=[]
    while np.asarray(carry[4]).any():
        assert int(carry[5])<PARAMS.max_timesteps
        carry,block=advance(model,head,jnp.asarray(random),keys,actors,carry)
        blocks.append(jax.device_get(block))
    a=jax.tree.map(lambda *vs:np.concatenate(vs),*blocks)
    alive=a['active']
    assert a.pop('finite')[alive].all()
    bits=a.pop('bits')
    first=np.where(bits.any(0),bits.argmax(0)+1,-1).astype(np.int16)
    train.atomic_save_npz(path,**meta,**a,reset_rgb=initial,items=[k.name for k in fields(state.inventory)],
        achievement_names=ACH,packed=np.packbits(bits,axis=-1),first=first,achievements=first>0,
        entered=alive & ~a['asleep'] & a['post_sleep'],woke=alive & a['asleep'] & ~a['post_sleep'],
        episode_return=a['reward'].sum(0,dtype=float),length=alive.sum(0),seconds=time.perf_counter()-start)

def finish(root,stage,started,model,heads,before,files,count):
    assert frozen(model,heads)==before
    weights()
    mem=jax.devices()[0].memory_stats() or {}
    record=dict(seconds=time.perf_counter()-started,peak_jax_bytes=mem.get('peak_bytes_in_use'),
                active=count,states=before,files=files)
    path=root/(stage+'.json')
    if path.exists():
        prior=train.json.loads(path.read_bytes())
        assert all(record[k]==prior[k] for k in ('states','files','active'))
    else:
        dump(path,record)
    print(stage,len(files),count,record['seconds'])

def run(smoke=False):
    started=time.perf_counter()
    root,worlds,digest=(SMOKE,list(range(958000,958000+B)),'smoke') if smoke else (ROOT,WORLDS,locked())
    model,heads=load()
    before=frozen(model,heads)
    files={}
    count=0
    for i,name in enumerate(NAMES):
        for j in range(0,len(worlds),B):
            path=root/'native'/name/f'{j:04d}.npz'
            meta=identity(i,worlds[j:j+B],digest)
            if not path.exists():
                wave(path,model,heads[max(i,1)],i==0,meta)
            count+=check(path,meta)
            files[str(path.relative_to(root))]=sha(path)
            print(name,j,count,flush=True)
    finish(root,'native',started,model,heads,before,files,count)

if __name__=='__main__':
    run('--smoke' in sys.argv)
