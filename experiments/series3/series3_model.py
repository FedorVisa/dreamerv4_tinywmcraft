"""Paired PMPO and coupled generators. Original arm uses original functions."""
from experiments.series3.series3_common import *
from dreamerv4.policy.train_imagination import (reward, lambda_returns, policy_logits, actor_loss, value_loss, optax, masked_mean)
from functools import partial

class Setup:
    def __init__(self):
        self.digest=sha(R/'protocol.json') if (R/'protocol.json').exists() else 'smoke'
        assert sha(MODEL)==MH and sha(BC)==PH and sha(CACHE/'train.npy')==BASE['raw_cache_sha256']
        man=read(CACHE/'manifest.json')
        assert man['split']==train.load_meta(MODEL)['split'] and man['split']['train_stream_ids']==list(range(250))
        self.model=train.load_model(MODEL)
        with np.load(CACHE/'statistics.npz') as stats:
            for k in ['mean','std']: np.testing.assert_array_equal(getattr(self.model.tok,k)[...],stats[k])
        self.prior,meta=bc.load_policy(BC,MH)
        assert meta['completed_steps']==10000
        self.frozen=self.hashes()
        a,b,h=inputs()
        idx=m.context_index(b)
        np.testing.assert_array_equal(idx,np.load(H16/'context-index.npy'))
        s,e,n,_=idx.T
        self.sampler=Sampler(idx,h[s+n-1,e])
        self.raw=jax.device_put(np.load(CACHE/'train.npy',mmap_mode='r'))
        self.actions=jax.device_put(a)
        assert self.raw.shape==(2001,250,4,4,32) and self.raw.dtype==jnp.float32

    def hashes(self):
        return [bc.state_hash(self.model),bc.state_hash(self.prior)]

    def state(self,ids):
        return m.gather_context(self.raw,self.actions,self.model.tok.mean[...],self.model.tok.std[...],
                                jnp.asarray(self.sampler.index[ids]))


def relative(targets,adv):
    # Sum pair differences to get exact zero even for tied non-binary floats.
    x=targets[:,0].reshape(-1,4)
    loo=(x[:,:,None]-x[:,None,:]).sum(2)/3.
    return jax.lax.stop_gradient(adv.at[:,0].set(loo.ravel()))

@nnx.jit
def update_loo(actor, value, prior, actor_opt, value_opt, rollout, gamma, lam):
    """Build both gradient trees before applying either optimizer update."""
    h, actions, rewards, continuation, valid, hazards = rollout
    h = jax.lax.stop_gradient(h)
    value_logits = value(h)
    values = reward.decode(value_logits)
    targets = lambda_returns(rewards, continuation, values, gamma, lam)
    advantages = jax.lax.stop_gradient(targets - values[:, :-1])
    advantages = relative(targets, advantages)
    prior_logp = jax.lax.stop_gradient(jax.nn.log_softmax(policy_logits(prior, h[:, :-1])))
    (aloss, metrics), ag = nnx.value_and_grad(actor_loss, has_aux=True)(
        actor, h[:, :-1], actions, advantages, prior_logp, valid)
    vloss, vg = nnx.value_and_grad(value_loss)(value, h[:, :-1], targets, valid)
    metrics.update(actor_loss=aloss, value_loss=vloss, actor_grad_norm=optax.global_norm(ag),
        value_grad_norm=optax.global_norm(vg), active_transitions=valid.sum(),
        positive_fraction=masked_mean((advantages >= 0).astype(jnp.float32), valid),
        predicted_return=jnp.where(valid, rewards, 0.).sum(1).mean(),
        mean_lambda_return=masked_mean(targets, valid), mean_value=masked_mean(values[:, :-1], valid),
        done_fraction=jnp.any(valid & (continuation == 0), axis=1).mean(),
        mean_done_probability=masked_mean(hazards, valid))
    audit = dict(values=values, value_logp=jax.nn.log_softmax(value_logits[:, :-1]),
        actor_logp=jax.nn.log_softmax(policy_logits(actor, h[:, :-1])), prior_logp=prior_logp)
    actor_opt.update(actor, ag)
    value_opt.update(value, vg)
    return metrics, targets, advantages, audit



def noise(key,x):
    return jnp.repeat(jax.random.normal(key,(len(x)//4,*x.shape[1:])),4,axis=0)

def crn_state(model,state,action,key):
    # train.sample and long.imagine with group-shared normals in both draws.
    z,a,n,real=state
    z,a=(jnp.where(n==32,jnp.roll(v,-1,axis=1),v) for v in (z,a))
    real=jnp.where(n==32,jnp.maximum(real-1,0),real)
    n=jnp.minimum(n,31)
    a=a.at[:,n].set(action)
    kc,kx=jax.random.split(key)
    tau=jnp.broadcast_to(jnp.where(jnp.arange(32)<real,1.,train.CTX_SIGNAL),a.shape)
    t=tau[...,None,None,None]
    wm=model.wm
    cache=wm(t*z+(1-t)*noise(kc,z),tau,a)[2]
    an=jax.lax.dynamic_slice_in_dim(a,n,1,axis=1)
    def euler(x,t):
        x1=wm(x[:,None],jnp.full(an.shape,t),an,cache,n,1/train.STEPS)[0][:,0]
        return x+(x1-x)/(train.STEPS*(1-t)),None
    latent=jax.lax.scan(euler,noise(kx,z[:,0]),jnp.arange(train.STEPS)/train.STEPS)[0]
    return z.at[:,n].set(latent),a,n+1,real

def logit(model,h,a):
    return model.wm.done(jnp.concatenate([h,model.wm.embed(a)],-1)).astype(jnp.float32)[:,0]

def uniform(k,b):
    return jnp.repeat(jax.random.uniform(k,(b//4,)),4)

@partial(nnx.jit,static_argnames=('group','crn'))
def rollout(model,actor,state,key,ab,*,group,crn):
    kf,kr=jax.random.split(key)
    initial=m.current_features(model,state,kf)
    if group: initial=jnp.repeat(initial[::4],4,axis=0)
    def step(c,k):
        state,h,alive=c
        ka,kd,kz,kh=jax.random.split(k,4)
        a=jax.random.categorical(ka,policy_logits(actor,h)).astype(jnp.int32)
        a=jnp.where(alive,a,0)
        hazard=jax.nn.sigmoid(ab[0]*logit(model,h,a)+ab[1])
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
    _,(future,a,r,c,valid,p)=jax.lax.scan(step,(state,initial,jnp.ones(len(initial),bool)),jax.random.split(kr,16))
    h=jnp.concatenate((initial[:,None],future.swapaxes(0,1)),axis=1)
    return jax.tree.map(jax.lax.stop_gradient,(h,a.T,r.T,c.T,valid.T,p.T))

@nnx.jit
def grads(actor,value,prior,roll,gamma):
    h,a,r,c,mask,_=roll
    v=reward.decode(value(h))
    y=lambda_returns(r,c,v,gamma,jnp.float32(.95))
    x=y-v[:,:-1]
    lp=jax.nn.log_softmax(policy_logits(prior,h[:,:-1]))
    def g(adv):
        return nnx.value_and_grad(actor_loss,has_aux=True)(actor,h[:,:-1],a,adv,lp,mask)
    return g(x),g(relative(y,x)),nnx.value_and_grad(value_loss)(value,h[:,:-1],y,mask),y,x

def schedule(env,seed,steps,group):
    sch=env.sampler.schedule(seed,False,steps)
    if seed in SEEDS:
        with np.load(OLD/'train'/str(seed)/'A/main.npz') as z:
            for k in ('keys','ids','lengths'):np.testing.assert_array_equal(sch[k],z[k][:steps])
    if group:
        for i,row in enumerate(sch['ids']):
            distinct=list(dict.fromkeys(row))[:4]
            assert len(distinct)==4
            row[:]=np.repeat(distinct,4)
        sch['inventory']=env.sampler.inv[sch['ids']]
    return sch
def init(seed):
    a=bc.load_policy(BC,MH)[0]
    v=m.ValueHead(seed)
    return a,v,m.optimizer(a,3e-5),m.optimizer(v,3e-4)
def imagine(env,actor,state,key,name,ab):
    if name.startswith('K4') or name=='CAL997':
        return rollout(env.model,actor,state,key,jnp.array(ab,jnp.float32),group=name.startswith('K4'),crn=name.endswith('CRN'))
    return m.imagine(env.model,actor,state,key,horizon=16)
def update(env,heads,roll,name):
    a,v,ao,vo=heads
    fn=update_loo if 'LOO' in name else m.update_heads
    return fn(a,v,env.prior,ao,vo,roll,jnp.float32(gamma(name)),jnp.float32(.95))
