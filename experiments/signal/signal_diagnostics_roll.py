"""Frozen matched continuations. Shapes on disk [start,draw,time]."""
from experiments.signal.signal_diagnostics_common import *

B=32
L=16
def features(model,ctx,key):
    z,a,n,_=ctx
    tau=jnp.full(a.shape,train.CTX_SIGNAL)
    x=train.noised(z,tau[...,None,None,None],key)
    return model.wm(x,tau,a,delta=0.)[1][jnp.arange(len(n)),n-1]

def real_append(ctx,z,act):
    x,a,n,_=ctx
    i=jnp.minimum(n,31)
    row=jnp.arange(len(i))
    def add(x,v):
        x=jnp.where((n==32).reshape((-1,)+(1,)*(x.ndim-1)),jnp.roll(x,-1,1),x)
        return x.at[row,i].set(v)
    return add(x,z),add(a,act),i+1,i+1

def generate(model,ctx,act,k):
    def one(z,a,n,real_count,u,key):
        state,_=im.long.imagine(model,(z[None],a[None],n,real_count),u[None],key)
        return state[0][0],state[1][0],state[2],state[3]
    return jax.vmap(one)(*ctx,act,jax.random.split(k,len(act)))

@nnx.jit
def init_features(model,actor,ctx,k):
    h=features(model,ctx,k)
    return h,jax.nn.softmax(im.policy_logits(actor,h))

@partial(nnx.jit,static_argnames=('wm',))
def block(model,actor,value,prior,carry,forced,kr,*,wm):
    def step(c,x):
        ctx,state,h,alive=c
        forced_act,k=x
        ka,kd,kz,kh,ke=jax.random.split(k,5)
        logit=im.policy_logits(actor,h)
        lp=jax.nn.log_softmax(logit)
        ref=jax.nn.log_softmax(im.policy_logits(prior,h))
        p=jnp.exp(lp)
        kl=(p*(lp-ref)).sum(-1)
        ent=-(p*lp).sum(-1)
        chosen=jax.random.categorical(ka,logit).astype(jnp.int32)
        a=jnp.where(alive,jnp.where(forced_act<0,chosen,forced_act),0)
        if wm:
            prob=jax.nn.sigmoid(model.wm.done(jnp.concatenate([h,model.wm.embed(a)],-1)).astype(jnp.float32)[:,0])
            d=jax.random.bernoulli(kd,prob)
            ctx=generate(model,ctx,a,kz)
            success=jnp.zeros_like(alive)
        else:
            obs,post,r,d,_=envstep(state,a,jax.random.key_data(jax.random.split(ke,len(a))))
            success=((a==8)&(state.inventory.wood-post.inventory.wood==2))|((a==9)&(state.inventory.stone-post.inventory.stone==1))
            state=post
            ctx=real_append(ctx,model.tok.encode(pixels(obs)),a)
        nxt=features(model,ctx,kh)
        if wm:r=im.reward.decode(model.wm.reward(nxt).astype(jnp.float32))
        out=dict(reward=jnp.where(alive,r,0.),active=alive,done=alive&d,action=a.astype(jnp.uint8),
                 v=im.reward.decode(value(h)),sleep=p[:,6],entropy=ent,kl=kl,placed=alive&success)
        return (ctx,state,nxt,alive&~d),out
    carry,arr=jax.lax.scan(step,carry,(forced,kr))
    return carry,arr,im.reward.decode(value(carry[2]))

def rollout(m,a,v,prior,ctx,state,h,seed,H,wm,force=None,terminal=False):
    c=(ctx,None if wm else state,h,jnp.ones(B,bool))
    arr=[]; k=jax.random.key(seed)
    for t in range(0,H,L):
        f=np.full((L,B),-1,np.int32)
        if force is not None and t<len(force):f[:len(force[t:t+L])]=force[t:t+L]
        kr=jax.random.split(jax.random.fold_in(k,t),L)
        c,z,last=block(m,a,v,prior,c,jnp.asarray(f),kr,wm=wm)
        arr.append(asnp(z))
        if terminal and not np.asarray(c[-1]).any():break
    z=jax.tree.map(lambda *xs:np.concatenate(xs).T,*arr)
    z['v']=np.column_stack([z['v'],np.asarray(last)])
    assert all(np.isfinite(u).all() for u in z.values())
    assert np.array_equal(z['active'][:,1:],~np.maximum.accumulate(z['done'],1)[:,:-1])
    assert not z['reward'][~z['active']].any()
    if terminal:assert z['done'].sum()==B or z['done'].shape[1]==H
    return z

def smoke():
    start=time.perf_counter()
    model=train.load_model(MODEL);prior=bc.load_policy(BC,MH)[0];a,v=load('C',SEEDS[0])
    obs,state=reset(keys(WORLDS[:B]))
    z=model.tok.encode(pixels(obs))
    ctx=(jnp.zeros((B,32,4,4,32)).at[:,0].set(z),jnp.zeros((B,32),jnp.int32),jnp.ones(B,jnp.int32),jnp.ones(B,jnp.int32))
    h,p=init_features(model,a,ctx,jax.random.key(42))
    np.testing.assert_allclose(np.asarray(p.sum(1)),1,atol=2e-6)
    result={}
    for wm in [True,False]:
        dt=[]
        for i in range(3):
            t=time.perf_counter()
            out=rollout(model,a,v,prior,ctx,state,h,801+i,32,wm,np.full((1,B),5))
            assert (out['action'][:,0]==5).all()
            dt.append(time.perf_counter()-t)
            print(wm,dt[-1],out['reward'].sum())
        result['wm' if wm else 'env']=dt
    result.update(seconds=time.perf_counter()-start,batch=B,horizon=32)
    dump(R/'smoke.json',result)
if __name__=='__main__':smoke()
