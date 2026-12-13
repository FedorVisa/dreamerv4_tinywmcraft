"""Evaluation only. Default Craftax Classic, matched waves, replay saved actions."""
from dreamerv4.sources import source_file
import time
import shutil
import importlib.metadata
from dataclasses import fields
from experiments.sampling.improvements_train import (RUN,MODEL,BC,PH,MH,SEEDS,NAMES,WORLDS,ACTOR_KEY,
    train,bc,jax,jnp,nnx,np,read,dump,sha)
from dreamerv4.policy import train_imagination as im
from dreamerv4.policy.evaluate_bc_real import ACHIEVEMENTS as ACH,make_craftax_env_from_name

ENV=make_craftax_env_from_name('Craftax-Classic-Pixels-v1',auto_reset=False)
PARAMS=ENV.default_params
BATCH=30
BLOCK=20

def inventory(state):
    return jnp.stack([getattr(state.inventory,k.name) for k in fields(state.inventory)],-1).astype(jnp.int16)

@jax.jit
def reset(keys):
    return jax.vmap(lambda k:ENV.reset(k,PARAMS))(keys)

@nnx.jit
def advance(model,head,keys,policy_key,carry):
    def one(carry,_):
        state,obs,prev,ctx,alive,t,first=carry
        # Inline the H16 forward pass to avoid nested nnx.jit mutation inside lax.scan.
        z,incoming,n=ctx
        pixels=jnp.round(jnp.clip(obs*255.,0,255)).astype(jnp.uint8)
        current=model.tok.encode(pixels)
        z,incoming=(jnp.where(n==32,jnp.roll(x,-1,axis=1),x) for x in (z,incoming))
        n=jnp.minimum(n,31)
        z,incoming=z.at[:,n].set(current),incoming.at[:,n].set(prev)
        ctx=z,incoming,n+1
        kf,ka=jax.random.split(jax.random.fold_in(policy_key,t))
        h=im.current_features(model,(*ctx,n+1),kf)
        chosen=jax.random.categorical(ka,im.policy_logits(head,h),axis=-1).astype(jnp.int32)
        action=jnp.where(alive,chosen,0)
        step_keys=jax.vmap(lambda k:jax.random.fold_in(k,t+1))(keys)
        rgb,new,r,done,_=jax.vmap(lambda k,s,a:ENV.step(k,s,a,PARAMS))(step_keys,state,action)
        first=jnp.where(alive[:,None] & (first<0) & new.achievements,t+1,first)
        # Inactive rows are never read by another episode.
        trace=(action.astype(jnp.uint8),jnp.where(alive,r,0.),alive,alive&done,
               jnp.where(alive[:,None],inventory(new),0))
        return (new,rgb,action,ctx,alive&~done,t+1,first),trace
    return jax.lax.scan(one,carry,None,length=BLOCK)

@jax.jit
def replay_block(state,keys,offset,actions):
    def one(s,x):
        t,a=x
        rk=jax.vmap(lambda k:jax.random.fold_in(k,t+1))(keys)
        _,post,r,d,_=jax.vmap(lambda k,s,a:ENV.step_env(k,s,a,PARAMS))(rk,s,a)
        return post,(r,d,post.achievements,inventory(post))
    return jax.lax.scan(one,state,(offset+jnp.arange(BLOCK),actions))

def verify_replay(cases):
    # Independent step_env, different batch size, no policy or saved state inputs.
    replayed=[]
    for i in range(0,len(cases),8):
        rows=cases[i:i+8]
        keys=jax.vmap(jax.random.PRNGKey)(jnp.array([v[0] for v in rows]+[rows[0][0]]*(8-len(rows))))
        _,state=reset(keys)
        n=max(len(v[1]) for v in rows)
        act=np.zeros((((n+BLOCK-1)//BLOCK)*BLOCK,8),np.int32)
        for j,(_,a,*_) in enumerate(rows): act[:len(a),j]=a
        out=[]
        for t in range(0,n,BLOCK):
            state,x=replay_block(state,keys,jnp.int32(t),jnp.asarray(act[t:t+BLOCK]))
            out.append(jax.device_get(x))
        r,d,ach,inv=[np.concatenate(v) for v in zip(*out)]
        for j,(seed,a,rewards,first,items) in enumerate(rows):
            l=len(a)
            np.testing.assert_array_equal(np.flatnonzero(d[:l,j]),[l-1])
            np.testing.assert_allclose(r[:l,j],rewards,rtol=0,atol=1e-6)
            bits=ach[:l,j]
            np.testing.assert_array_equal(np.where(bits.any(0),bits.argmax(0)+1,-1),first)
            np.testing.assert_array_equal(inv[:l,j],items)
            replayed.append(seed)
    return replayed

def candidates():
    yield 'BC',0,BC
    for seed in SEEDS:
        for name in NAMES:
            yield name,seed,RUN/'train'/str(seed)/name[0]/('1500' if name.endswith('1500') else '1000')/'policy.npz'

def evaluate(model,name,seed,path):
    dest=RUN/'real'/f'{name}-{seed}'
    dest.mkdir(exist_ok=True,parents=True)
    head,meta=bc.load_policy(path,MH)
    digest=sha(path)
    if seed:
        assert digest==read(path.parent/'verified.json')['sha256']['policy.npz']
        assert meta['seed']==seed and meta['arm']==name[0] and meta['completed_steps']==int(path.parent.name)
        assert meta['protocol_sha256']==sha(RUN/'protocol.json')
    else: assert digest==PH
    before=bc.state_hash(head)
    if (dest/'verified.json').exists():
        rec=read(dest/'verified.json')
        assert rec['sha256']==digest and all(sha(dest/k)==v for k,v in rec['files'].items())
        return
    cases,files=[],{}
    started=time.perf_counter()
    for b in range(10):
        ids=WORLDS[b*BATCH:(b+1)*BATCH]
        target=dest/f'wave-{b}.npz'
        if not target.exists():
            t0=time.perf_counter()
            keys=jax.vmap(jax.random.PRNGKey)(jnp.asarray(ids,jnp.uint32))
            obs,state=reset(keys)
            slots=[k.name for k in fields(state.inventory)]
            assert not np.asarray(inventory(state)).any() and not np.asarray(state.achievements).any()
            ctx=(jnp.zeros((BATCH,32,4,4,32)),jnp.zeros((BATCH,32),jnp.int32),jnp.int32(0))
            carry=(state,obs,jnp.zeros(BATCH,jnp.int32),ctx,jnp.ones(BATCH,bool),jnp.int32(0),
                   jnp.full((BATCH,22),-1,jnp.int32))
            key=jax.random.fold_in(jax.random.key(ACTOR_KEY),b)
            blocks=[]
            while np.asarray(carry[4]).any() and int(carry[5])<PARAMS.max_timesteps:
                carry,trace=advance(model,head,keys,key,carry)
                blocks.append(jax.device_get(trace))
            assert not np.asarray(carry[4]).any()
            action,reward,valid,done,after=[np.concatenate(x) for x in zip(*blocks)]
            first=np.asarray(carry[-1])
            train.atomic_save_npz(target,seeds=ids,training_seed=seed,arm=name,policy_sha256=digest,action=action,
                reward=reward,active=valid,done=done,inventory_post=after,items=slots,length=valid.sum(0),
                achievements=first>0,achievement_names=ACH,first=first,seconds=time.perf_counter()-t0)
        with np.load(target) as z:
            assert z['policy_sha256']==digest and z['training_seed']==seed
            np.testing.assert_array_equal(z['seeds'],ids)
            lengths=z['length']
            tt=np.arange(len(z['active']))[:,None]
            np.testing.assert_array_equal(z['active'],tt<lengths)
            np.testing.assert_array_equal(z['done'],tt==lengths-1)
            assert np.isfinite(z['reward']).all() and (z['action']<17).all()
            assert ((z['first']==-1)|((z['first']>0)&(z['first']<=lengths[:,None]))).all()
            for j,world in enumerate(ids):
                if world in WORLDS[:3] or z['achievements'][j,[ACH.index('make_iron_pickaxe'),ACH.index('collect_diamond')]].any():
                    l=lengths[j]
                    cases.append((world,z['action'][:l,j],z['reward'][:l,j],z['first'][j],z['inventory_post'][:l,j]))
        files[target.name]=sha(target)
    replayed=verify_replay(cases)
    assert before==bc.state_hash(head)
    rec=dict(name=name,seed=seed,sha256=digest,files=files,replayed=replayed,seconds=time.perf_counter()-started)
    dump(dest/'verified.json',rec)
    print('native',name,seed,len(replayed),round(rec['seconds'],1),flush=True)

def main():
    assert read(RUN/'trained.json')['protocol']==sha(RUN/'protocol.json')
    assert sha(MODEL)==MH and sha(BC)==PH and len(ACH)==22
    info=dict(params=str(PARAMS),craftax=importlib.metadata.version('craftax'),source=sha(__file__),
              policy_source=sha(source_file('train_imagination.py')),worlds=WORLDS,actor_seed=ACTOR_KEY)
    if (RUN/'native-plan-v2.json').exists():
        assert read(RUN/'native-plan-v2.json')==info
    else:
        dump(RUN/'native-plan-v2.json',info)
        (RUN/'source'/'native-v2').mkdir(exist_ok=True,parents=True)
        for f in ['improvements_real.py','evaluate_imagination.py','evaluate_bc_real.py']:
            shutil.copyfile(source_file(f),RUN/'source'/'native-v2'/f)
    model=train.load_model(MODEL)
    frozen=bc.state_hash(model)
    for name,seed,path in candidates():
        evaluate(model,name,seed,path)
        assert bc.state_hash(model)==frozen
    dump(RUN/'evaluated.json',dict(frozen=frozen,policies=31,episodes=9300))

if __name__=='__main__': main()
