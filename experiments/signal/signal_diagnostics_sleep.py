"""Matched SLEEP intervention and diagnostic-only native measurements."""
from experiments.signal.signal_diagnostics_common import *

def mix(base,donor):
    # Work in logits. Keep ratios even when softmax rounds p_sleep to 1.
    def odds(l):
        other=l.at[:,6].set(-jnp.inf)
        return l[:,6]-jax.scipy.special.logsumexp(other,axis=-1)
    return base.at[:,6].add(odds(donor)-odds(base))
def tests():
    a,b=jax.random.normal(jax.random.key(42),(2,512,17))*3
    a=a.at[:3,6].set(jnp.array([1000.,-1000.,200.]))
    b=b.at[3:5,6].set(jnp.array([-1000.,1000.]))
    u=mix(a,b)
    norm=jax.nn.softmax
    np.testing.assert_allclose(norm(u).sum(-1),1,atol=2e-6)
    np.testing.assert_allclose(norm(u)[:,6],norm(b)[:,6],atol=3e-5)
    np.testing.assert_array_equal(mix(a,a),a)
    idx=np.arange(17)!=6
    np.testing.assert_array_equal(u[:,idx],a[:,idx])
    assert np.isfinite(u).all()
def attacked(s,k):
    # For sleeping rows effective action is NOOP, so no change before update_mobs.
    m=jax.random.split(jax.random.split(k)[0])[1]
    return ~game_logic.update_mobs(m,s,PARAMS,ENV.static_env_params).is_sleeping

@nnx.jit
def advance(model,b,c,k,pk,mode,carry):
    def one(carry,_):
        s,obs,prev,ctx,alive,t=carry
        z,a,n=ctx
        z,a=(jnp.where(n==32,jnp.roll(x,-1,1),x) for x in (z,a))
        n=jnp.minimum(n,31)
        ctx=(z.at[:,n].set(model.tok.encode(pixels(obs))),a.at[:,n].set(prev),n+1)
        kf,ka=jax.random.split(jax.random.fold_in(pk,t))
        h=im.current_features(model,(*ctx,n+1),kf)
        lb,lc=im.policy_logits(b,h),im.policy_logits(c,h)
        base=jnp.where(mode%2==0,lb,lc)
        donor=jnp.where(mode%2==0,lc,lb)
        logits=jnp.where(mode>=2,mix(base,donor),base)
        act=jnp.where(alive,jax.random.categorical(ka,logits).astype(jnp.int32),0)
        step=perstep(k,t)
        rgb,new,r,d,_=envstep(s,act,step)
        woke=s.is_sleeping&~new.is_sleeping
        attack=woke&jax.vmap(attacked)(s,step)
        out=dict(action=act.astype(jnp.uint8),reward=jnp.where(alive,r,0.),active=alive,done=d&alive,
            asleep=s.is_sleeping,post=new.is_sleeping,attack=attack,energy=s.player_energy,after=new.player_energy,
            health=new.player_health,ach=new.achievements,inv=inventory(new),prob=jax.nn.softmax(logits)[:,6],
            expected=jax.nn.softmax(jnp.where(mode>=2,donor,base))[:,6])
        return (new,rgb,act,ctx,alive&~d,t+1),out
    return jax.lax.scan(one,carry,None,length=20)
TAGS=['B','C','B_sleep_C','C_sleep_B']
def wave(model,b,c,i,mode):
    k=keys(WORLDS[i*30:i*30+30]);obs,s=reset(k)
    ctx=(jnp.zeros((30,32,4,4,32)),jnp.zeros((30,32),jnp.int32),jnp.int32(0))
    carry=(s,obs,jnp.zeros(30,jnp.int32),ctx,jnp.ones(30,bool),jnp.int32(0))
    pk=jax.random.fold_in(jax.random.key(ACTOR_KEY),i)
    arr=[]
    while np.asarray(carry[4]).any() and int(carry[5])<PARAMS.max_timesteps:
        carry,u=advance(model,b,c,k,pk,jnp.int32(mode),carry)
        arr.append(asnp(u))
    z=jax.tree.map(lambda *v:np.concatenate(v),*arr)
    assert (z['done'].sum(0)==1).all()
    np.testing.assert_allclose(z['expected'],z['prob'],atol=2e-6)
    valid=z['active']
    entry=~z['asleep']&z['post']
    np.testing.assert_array_equal(entry[valid],((z['action']==6)&(z['energy']<9)&~z['asleep'])[valid])
    wake=z['asleep']&~z['post']&~z['attack']
    assert (z['energy'][wake&valid]>=9).all()
    assert (z['attack']|wake)[valid&z['ach'][:,:,WAKE]&~np.vstack([np.zeros((1,30),bool),z['ach'][:-1,:,WAKE]])].all()
    return z
def main():
    tests()
    smoke='smoke' in sys.argv
    if not smoke:check()
    model=train.load_model(MODEL)
    start=time.perf_counter()
    for s in SEEDS:
        b=load('B',s)[0];c=load('C',s)[0]
        if smoke:
            timing=[]
            for mode in [2,0]:
                t=time.perf_counter();z=wave(model,b,c,0,mode)
                timing.append([len(z['active']),time.perf_counter()-t])
            dump(R/'sleep-smoke.json',dict(timing=timing))
            return
        for mode,tag in enumerate(TAGS):
            cases=[]
            for i in range(10):
                p=R/'sleep'/f'{tag}-{s}-{i}.npz'
                if not p.exists():
                    t=time.perf_counter()
                    z=wave(model,b,c,i,mode)
                    save(p,**z,seconds=time.perf_counter()-t)
                with np.load(p) as f:z=dict(f)
                if i==0:
                    for j in range(3):
                        n=int(z['active'][:,j].sum())
                        a=z['ach'][:n,j]
                        cases.append((WORLDS[j],z['action'][:n,j].astype(np.int32),z['reward'][:n,j],
                            np.where(a.any(0),a.argmax(0)+1,-1),z['inv'][:n,j]))
                flush((s,tag,i,z['active'].sum()),start)
            assert len(real.verify_replay(cases))==3
    dump(R/'sleep.json',dict(seconds=time.perf_counter()-start,episodes=6000,replayed=60))
if __name__=='__main__':main()
