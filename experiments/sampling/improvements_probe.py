"""Matched H16 diagnostic and independent fixed BC Monte Carlo targets."""
import time
import shutil
from experiments.sampling.improvements_train import (RUN,SEEDS,NAMES,BC,PH,MH,m,bc,train,nnx,jax,jnp,np,Setup,read,sha,dump)

@nnx.jit
def repeat_bc(model,actor,state,h0,key):
    # Hold the realized initial feature fixed. Only the future key changes.
    def one(carry,k):
        state,h,alive=carry
        ka,kd,kz,kh=jax.random.split(k,4)
        a=jnp.where(alive,jax.random.categorical(ka,m.policy_logits(actor,h)),0).astype(jnp.int32)
        prob=jax.nn.sigmoid(model.wm.done(jnp.concatenate([h,model.wm.embed(a)],-1)).astype(jnp.float32)[...,0])
        done=jax.random.bernoulli(kd,prob)
        state,_=m.long.imagine(model,state,a,kz)
        h=m.current_features(model,state,kh)
        r=jnp.where(alive,m.reward.decode(model.wm.reward(h).astype(jnp.float32)),0.)
        return (state,h,alive&~done),(a,r,alive)
    _,out=jax.lax.scan(one,(state,h0,jnp.ones(16,bool)),jax.random.split(key,16))
    return tuple(x.T for x in out)

def sample(env,actor,ids,reference):
    all_h,all_a,all_r,all_active=[],[],[],[]
    for i,ix in enumerate(ids):
        state=env.state(ix)
        key=jax.random.fold_in(jax.random.key(818013),i)
        h,a,r,c,mask,_=m.imagine(env.model,actor,state,key,horizon=16)
        all_h.append(np.asarray(h[:,0]))
        draws=[(a,r,mask)]
        if reference:
            for d in (1,2,3):
                draws.append(repeat_bc(env.model,actor,state,h[:,0],jax.random.fold_in(key,d)))
        for arr,out in zip(zip(*draws),[all_a,all_r,all_active]): out.append(np.stack(arr,1))
    return dict(h=np.concatenate(all_h),action=np.concatenate(all_a),reward=np.concatenate(all_r),active=np.concatenate(all_active))

def scores(pred,y):
    err=pred-y
    return dict(mean=float(pred.mean()),target=float(y.mean()),bias=float(err.mean()),mae=float(np.abs(err).mean()),
                rmse=float(np.sqrt((err**2).mean())),ev=float(1-err.var()/y.var()))

def main():
    start=time.perf_counter()
    assert read(RUN/'trained.json')['protocol']==sha(RUN/'protocol.json')
    env=Setup()
    dest=RUN/'probe'
    dest.mkdir(exist_ok=True)
    src=RUN/'source'/'improvements_probe.py'
    if src.exists(): assert sha(src)==sha(__file__)
    else: shutil.copyfile(__file__,src)
    sch=env.sampler.schedule(818012,False,16)
    ids=sch['ids']
    path=dest/'BC.npz'
    if not path.exists():
        train.atomic_save_npz(path,**sample(env,env.prior,ids,True),ids=ids,inventory=sch['inventory'])
    ref=np.load(path)
    np.testing.assert_array_equal(ids,ref['ids'])
    mc=(ref['reward']*(.997**np.arange(16))).sum(2)
    y=mc.mean(1)
    h=jnp.asarray(ref['h'])
    early=(ref['inventory'].reshape(256,8)[:,5:]==0).all(1)
    base=ref['reward'][:,0].sum(1)
    results={'BC':dict(predicted_return=float(base.mean()),mc_mean=float(y.mean()),n_early=int(early.sum()),
                       mc_single_sd=float(np.sqrt(mc.var(1,ddof=1).mean())),initial=scores(np.zeros(256),y))}
    for seed in SEEDS:
        for arm in 'ABCD':
            run=RUN/'train'/str(seed)/arm
            for point in (['warmup','500','1000'] if arm in 'CD' else ['500','1000','1500']):
                tag=f'{arm}-{seed}-{point}'
                target=dest/(tag+'.npz')
                ck=run/point
                verify=read(ck/'verified.json')
                assert verify['protocol']==env.digest and all(sha(ck/k)==v for k,v in verify['sha256'].items())
                if not target.exists():
                    critic,_=m.load_value(ck/'value.npz')
                    pred=np.asarray(m.reward.decode(bc.predict(critic,h)))
                    arrays={}
                    if point in ['1000','1500']:
                        actor,_=bc.load_policy(ck/'policy.npz',MH)
                        arrays=sample(env,actor,ids,False)
                        np.testing.assert_allclose(arrays['h'],ref['h'],atol=1e-5,rtol=0.)
                    train.atomic_save_npz(target,pred=pred,**arrays)
                with np.load(target) as z:
                    p=z['pred'].astype(float)
                    rec=dict(all=scores(p,y),early=scores(p[early],y[early]),late=scores(p[~early],y[~early]))
                    if 'reward' in z:
                        r=z['reward'][:,0].sum(1)
                        rec.update(predicted_return=float(r.mean()),paired=float((r-base).mean()),
                                   early_delta=float((r-base)[early].mean()),late_delta=float((r-base)[~early].mean()))
                    results[tag]=rec
        print('probe',seed,time.perf_counter()-start,flush=True)
    assert env.hashes()==env.frozen and sha(BC)==PH
    dump(dest/'results.json',dict(records=results,seconds=time.perf_counter()-start))

if __name__=='__main__': main()
