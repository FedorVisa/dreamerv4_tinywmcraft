"""Paired offline probes, continuous imagined paths and CRN variance."""
from experiments.series3.series3_model import *
from experiments.sampling.improvements_real import reset
from experiments.signal.signal_diagnostics_common import keys,pixels
from experiments.signal.signal_diagnostics_metrics import returns,advantage
import sys,time,shutil
D=R/'probe'
D.mkdir(exist_ok=True)
@partial(nnx.jit,static_argnames=('crn',))
def coupled(model,actor,state,key,initial,forced,*,crn):
    kr=key
    def step(c,pair):
        k,t=pair
        state,h,alive=c
        ka,kd,kz,kh=jax.random.split(k,4)
        a=jax.random.categorical(ka,policy_logits(actor,h)).astype(jnp.int32)
        a=jnp.where(t==0,forced,jnp.where(alive,a,0))
        hazard=jax.nn.sigmoid(logit(model,h,a))
        if crn:
            done=uniform(kd,len(a))<hazard
            state=crn_state(model,state,a,kz)
            z,inc,n,_=state
            t=jnp.full(inc.shape,train.CTX_SIGNAL)
            tau=t[...,None,None,None]
            h1=model.wm(tau*z+(1-tau)*noise(kh,z),t,inc,delta=0.)[1][:,n-1]
        else:
            done=jax.random.bernoulli(kd,hazard)
            state,_=m.long.imagine(model,state,a,kz)
            h1=m.current_features(model,state,kh)
        r=jnp.where(alive,reward.decode(model.wm.reward(h1).astype(jnp.float32)),0.)
        live=alive&~done
        return (state,h1,live),(h1,a,r,live,alive,hazard)
    _,(future,a,r,c,valid,p)=jax.lax.scan(step,(state,initial,jnp.ones(len(initial),bool)),(jax.random.split(kr,16),jnp.arange(16)))
    h=jnp.concatenate((initial[:,None],future.swapaxes(0,1)),axis=1)
    return jax.tree.map(jax.lax.stop_gradient,(h,a.T,r.T,c.T,valid.T,p.T))


def variance(env):
    # Fixed offline states, independent of training, four fixed candidate actions.
    a=bc.load_policy(path('A997',SEEDS[0]),MH)[0]
    v=m.load_value(path('A997',SEEDS[0]).with_name('value.npz'))[0]
    ids=schedule(env,81631,16,True)['ids']
    rows=[]
    for i,ix in enumerate(ids):
        state=env.state(ix)
        h=jnp.repeat(m.current_features(env.model,state,jax.random.key(211000+i))[::4],4,0)
        first=jnp.argsort(-policy_logits(a,h[::4]),axis=1)[:,:4].reshape(-1).astype(jnp.int32)
        row=[]
        for crn in [False,True]:
            for j in range(16):
                roll=coupled(env.model,a,state,jax.random.key(212000+16*i+j),h,first,crn=crn)
                hh,act,r,c,live,_=roll
                np.testing.assert_array_equal(act[:,0],first)
                y=m.lambda_returns(r,c,reward.decode(v(hh)))
                row.append(np.stack([np.asarray(y[:,0]),np.asarray(r).sum(1)]).reshape(2,4,4))
        rows.append(np.array(row).reshape(2,16,2,4,4))
    x=np.concatenate(rows,axis=3)
    train.atomic_save_npz(D/'crn.npz',ids=ids,returns=x)
    l,r=np.triu_indices(4,1)
    var=(x[...,l]-x[...,r]).var(axis=1,ddof=1).mean(-1)
    ratio=var[1].mean(1)/var[0].mean(1)
    idx=np.random.default_rng(9382).integers(64,size=(10000,64))
    ci=np.quantile(var[1][:,idx].mean(-1)/var[0][:,idx].mean(-1),[.025,.975],axis=1)
    out=dict(mean=var.mean(2).tolist(),ratio=ratio.tolist(),ci=ci.tolist(),lower=(var[1]<var[0]).mean(1).tolist())
    dump(D/'variance.json',out)
    print(out)

@nnx.jit
def inspect_roll(a,v,prior,roll):
    h,act,r,c,mask,haz=roll
    lp=jax.nn.log_softmax(policy_logits(a,h[:,:-1]))
    ref=jax.nn.log_softmax(policy_logits(prior,h[:,:-1]))
    p=jnp.exp(lp)
    return dict(reward=r,act=act,active=mask,done=mask&~c,hazard=haz,v=reward.decode(v(h)),sleep=p[:,:,6],
                entropy=-(p*lp).sum(-1),kl=(p*(lp-ref)).sum(-1))
def fixed(env):
    sch=schedule(env,837461,16,False)
    schedule_file=D/'offline_ids.npz'
    if not schedule_file.exists():train.atomic_save_npz(schedule_file,**sch)
    for name,s,file in candidates():
        dest=D/f'{name}-{s}.npz'
        if dest.exists():continue
        a,v=heads(name,s,file)
        rows=[]
        for i,ids in enumerate(sch['ids']):
            roll=imagine(env,a,env.state(ids),jax.random.key(843000+i),name if name=='CAL997' else 'A997',coefficients(name))
            rows.append(jax.device_get(inspect_roll(a,v,env.prior,roll)))
        data={k:np.concatenate([z[k] for z in rows]) for k in rows[0]}
        assert all(np.isfinite(x).all() for x in data.values())
        train.atomic_save_npz(dest,**data)
        print(name,s,data['reward'].sum(1).mean())

def heads(name,s,p):
    return bc.load_policy(p,MH)[0],(m.load_value(p.with_name('value.npz'))[0] if s else m.ValueHead(0))

@nnx.jit
def continuous(model,a,v,state,h,pk,mk,forced):
    def one(c,pair):
        state,h=c
        t,f=pair
        _,ka=jax.random.split(jax.random.fold_in(pk,t))
        kz,kh,kd=jax.random.split(jax.random.fold_in(mk,t),3)
        choice=jax.random.categorical(ka,policy_logits(a,h)).astype(jnp.int32)
        act=jnp.where(f>=0,f,choice)
        z=logit(model,h,act)
        state,_=m.long.imagine(model,state,act,kz)
        nxt=m.current_features(model,state,kh)
        r=reward.decode(model.wm.reward(nxt).astype(jnp.float32))
        return (state,nxt),dict(z=z,u=jax.random.uniform(kd,z.shape),action=act,reward=r,v=reward.decode(v(h)))
    _,out=jax.lax.scan(one,(state,h),(jnp.arange(128),forced))
    return {k:x.T for k,x in out.items()}

def paths(env):
    folder=D/'paths'
    folder.mkdir(exist_ok=True)
    starts=[]
    for b in range(10):
        obs,_=reset(keys(WORLDS[b*30:b*30+30]))
        state=(jnp.zeros((30,32,4,4,32)).at[:,0].set(env.model.tok.encode(pixels(obs))),jnp.zeros((30,32),jnp.int32),jnp.int32(1),jnp.int32(1))
        pk=jax.random.fold_in(jax.random.key(ACTOR_KEY),b)
        kf,_=jax.random.split(jax.random.fold_in(pk,0))
        h=m.current_features(env.model,state,kf)
        starts.append((state,h,pk,jax.random.key(743000+b)))
    for name,s,p in candidates():
        a,v=heads(name,s,p)
        for mode in (['closed','open'] if name in ['BC','A997'] else ['closed']):
            f=folder/f'{mode}-{name}-{s}.npz'
            if f.exists():continue
            rows=[]
            for b,start in enumerate(starts):
                with np.load(R/'real'/f'{name}-{s}'/f'wave-{b}.npz') as z:
                    force=np.full((128,30),-1,np.int32)
                    if mode=='open':
                        u=z['action'][:128]
                        force[:len(u)]=u
                    data=jax.device_get(continuous(env.model,a,v,*start,jnp.asarray(force)))
                    if mode=='open':np.testing.assert_array_equal(data['action'][:,:len(u)],u.T)
                    data['first_mismatch']=data['action'][:,0]!=z['action'][0]
                    rows.append(data)
            data={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
            assert all(np.isfinite(x).all() for x in data.values())
            train.atomic_save_npz(f,**data)
            print(name,s,mode,data['first_mismatch'].sum())
if __name__=='__main__':
    env=Setup()
    start=time.perf_counter()
    shutil.copyfile(__file__,R/'source/series3_probe.py')
    for stage in sys.argv[1:]:
        globals()[stage](env)
        assert env.frozen==env.hashes()
        print(stage,time.perf_counter()-start)
