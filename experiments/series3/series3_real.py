"""One full matched episode per world. Diagnostic observations have no path to the actor."""
from experiments.series3.series3_common import *
from experiments.series3.series3_model import logit
from experiments.sampling.improvements_real import ENV,PARAMS,ACH,reset,verify_replay,inventory,BATCH,BLOCK,fields,im
import time,sys
RUN=R
KEYS='health post_health energy post_energy asleep post_sleep food drink danger sleep_probability raw_done_logit'.split()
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
        def danger(mob):
            return (mob.mask&(jnp.abs(mob.position-state.player_position[:,None,:]).sum(-1)<=3)).any(-1)
        logits=im.policy_logits(head,h)
        trace=(action.astype(jnp.uint8),jnp.where(alive,r,0.),alive,alive&done,
               jnp.where(alive[:,None],inventory(new),0),
               state.player_health,new.player_health,state.player_energy,new.player_energy,
               state.is_sleeping,new.is_sleeping,state.player_food,state.player_drink,
               danger(state.zombies)|danger(state.skeletons),jax.nn.softmax(logits)[:,6],logit(model,h,action))
        return (new,rgb,action,ctx,alive&~done,t+1,first),trace
    return jax.lax.scan(one,carry,None,length=BLOCK)


def evaluate(model,name,seed,path):
    dest=RUN/'real'/f'{name}-{seed}'
    dest.mkdir(exist_ok=True,parents=True)
    head,meta=bc.load_policy(path,MH)
    digest=sha(path)
    if seed:
        assert digest==read(path.parent/'verified.json')['sha256']['policy.npz']
        assert meta['seed']==seed and meta['arm']==('A' if name in ('A997','A1500') else name) and meta['completed_steps']==int(path.parent.name)
        assert meta['protocol_sha256']==sha((OLD if name in ('A997','A1500') else RUN)/'protocol.json')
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
            action,reward,valid,done,after,*other=[np.concatenate(x) for x in zip(*blocks)]
            diagnostics=dict(zip(KEYS,other,strict=True))
            for k,x in diagnostics.items():assert np.isfinite(x[valid]).all(),k
            sl=diagnostics['asleep'];post=diagnostics['post_sleep']
            entry=valid&~sl&post
            wake=valid&sl&~post
            np.testing.assert_array_equal(entry,valid&~sl&(diagnostics['energy']<9)&(action==6))
            first=np.asarray(carry[-1])
            train.atomic_save_npz(target,seeds=ids,training_seed=seed,arm=name,policy_sha256=digest,action=action,
                **diagnostics,entered=entry,woke=wake,episode_return=reward.sum(0,dtype=float),reward=reward,active=valid,done=done,inventory_post=after,items=slots,length=valid.sum(0),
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


if __name__=='__main__':
    assert sha(MODEL)==MH and sha(BC)==PH
    assert all(sha(k)==v for k,v in read(R/'protocol.json')['weights'].items())
    assert all((R/'train'/str(s)/a/'complete.json').exists() for a in arms()+['A-sync'] for s in SEEDS)
    info=dict(params=str(PARAMS),craftax=md.version('craftax'),source=sha(__file__),worlds=WORLDS,actor_seed=ACTOR_KEY,
        inputs={str(p):sha(p) for _,_,p in candidates()},calibrator=sha(R/'calibrator.json'))
    dest=R/'native.json'
    if dest.exists():assert info==read(dest)
    else:
        dump(dest,info)
        shutil.copyfile(__file__,R/'source/series3_real.py')
    model=train.load_model(MODEL)
    frozen=bc.state_hash(model)
    for name,seed,p in candidates():
        evaluate(model,name,seed,p)
        assert bc.state_hash(model)==frozen
        if 'first' in sys.argv:sys.exit(0)
    n=len(info['inputs'])
    dump(R/'evaluated.json',dict(frozen=frozen,policies=n,episodes=n*300))
    print(n,n*300)
