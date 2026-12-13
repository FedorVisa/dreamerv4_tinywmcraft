from experiments.signal.signal_diagnostics_roll import *
from experiments.signal.signal_diagnostics_contexts import cache
from experiments.signal.signal_diagnostics_metrics import returns,advantage

def pack(out,d):
    return {k:x.reshape(-1,d,x.shape[-1]) for k,x in out.items()}
def combine(env,wm,d):
    return {prefix+k:x for prefix,out in [('e_',env),('w_',wm)] for k,x in pack(out,d).items()}
def inputs(model,actor,ctx,state,i,d,key):
    n=B//d
    ix=np.arange(i*n,(i+1)*n).clip(max=len(ctx[0])-1)
    sub=jax.tree.map(lambda x:jnp.asarray(x[ix]),ctx)
    h,p=init_features(model,actor,sub,jax.random.key(key+i))
    repeat=lambda x:jnp.repeat(x,d,axis=0)
    return jax.tree.map(repeat,sub),jax.tree.map(lambda x:jnp.asarray(np.repeat(x[ix],d,axis=0)),state),repeat(h),np.asarray(p)
def actions(model,prior,ctx,state,rows,start):
    for tag in ['BC','C']:
        actor,v=load('C',SEEDS[0])
        if tag=='BC':actor=prior
        N=len(rows) if tag=='BC' else 256
        for i in range((N+3)//4):
            path=R/'actions'/f'{tag}-{i:03}.npz'
            if path.exists():continue
            t=time.perf_counter()
            c,s,h,p=inputs(model,actor,ctx,state,i,8,631000)
            order=np.argsort(-p,axis=-1,kind='stable')[:,:4]
            prob=np.take_along_axis(p,order,axis=1)
            parts=[]
            for act in order.T:
                forced=np.repeat(act,8)[None].astype(np.int32)
                def run(wm,f):
                    return rollout(model,actor,v,prior,c,s,h,701000+i+500*wm,64,wm,f)
                e=run(False,forced);w=run(True,forced)
                for out in [e,w]:np.testing.assert_array_equal(out['action'][:,0],forced[0])
                z=combine(e,w,8)
                if tag=='BC':
                    o=run(True,e['action'].T.astype(np.int32))
                    np.testing.assert_array_equal(o['action'][o['active']],e['action'][o['active']])
                    for k in ['reward','done','active']:z['o_'+k]=pack(o,8)[k]
                parts.append(z)
            arrays={k:np.stack([v[k] for v in parts],1) for k in parts[0]}
            if tag=='BC':
                # BC has no critic. Do not retain dummy value outputs.
                for k in ['w_v','e_v']:arrays.pop(k)
            else:
                y=advantage(arrays['w_reward'],arrays['w_done'],arrays['w_v'],16)
                val=arrays['w_v'].reshape(-1,65)[:,:17]
                ref=im.lambda_returns(jnp.asarray(arrays['w_reward'].reshape(-1,64)[:,:16]),
                    jnp.asarray((arrays['w_active']&~arrays['w_done']).reshape(-1,64)[:,:16]),jnp.asarray(val))
                np.testing.assert_allclose(y.ravel(),np.asarray(ref[:,0])-val[:,0],atol=2e-5)
            save(path,**arrays,order=order,probs=p,subset=prob,mass=prob.sum(1),entropy=-(p*np.log(p.clip(1e-30))).sum(1),
                 seconds=time.perf_counter()-t)
            flush((tag,i),start)
        verify('actions',tag,(N+3)//4,64)
def verify(folder,tag,count,H):
    totals=np.zeros(2,dtype=int)
    for i in range(count):
        with np.load(R/folder/f'{tag}-{i:03}.npz') as z:
            for j,k in enumerate(['e_','w_']):
                r,d,a=[z[k+x] for x in ('reward','done','active')]
                assert r.shape[-1]==H and a[...,0].all() and (d.sum(-1)<=1).all()
                assert np.array_equal(a[...,1:],a[...,:-1]&~d[...,:-1])
                assert np.isfinite(r).all() and not r[~a].any()
                totals[j]+=a.sum()
                if folder=='actions':
                    assert np.all(z[k+'action'][...,0]==z['order'][:,:,None])
                    np.testing.assert_allclose(z['probs'].sum(1),1,atol=2e-6)
                else: assert np.isfinite(z[k+'v']).all()
    print('verified',tag,totals)
    return totals
def policies(model,prior,ctx,state,rows,start):
    for tag,sid in [('BC',0)]+[(tag,s) for s in SEEDS for tag in ARMS]:
        a,v=load(tag if sid else 'A',sid or SEEDS[0])
        if not sid:a=prior
        name=f'{tag}-{sid}'
        for i in range(24):
            p=R/'policies'/f'{name}-{i:03}.npz'
            if p.exists():continue
            t=time.perf_counter()
            c,s,h,prob=inputs(model,a,ctx,state,i,4,632000)
            e,w=[rollout(model,a,v,prior,c,s,h,702000+i+500*wm,128,wm) for wm in [False,True]]
            np.testing.assert_allclose(e['v'][:,0],w['v'][:,0],atol=1e-4)
            z=combine(e,w,4)
            if not sid:
                for k in ('e_v','w_v'):z[k]=np.zeros_like(z[k])
            save(p,**z,probs=prob,seconds=time.perf_counter()-t)
            flush((name,i),start)
        verify('policies',name,24,128)
def terminal(model,prior,ctx,state,rows,start):
    for tag in ARMS[1:]:
        a,v=load(tag,SEEDS[0])
        for i in range(2):
            c,s,h,prob=inputs(model,a,ctx,state,i,4,632000)
            for wm in [False,True]:
                p=R/'terminal'/f'{tag}-{i}-{int(wm)}.npz'
                if p.exists():continue
                t=time.perf_counter()
                z=rollout(model,a,v,prior,c,s,h,702000+i+500*wm,2048,wm,terminal=True)
                pre='w_' if wm else 'e_'
                with np.load(R/'policies'/f'{tag}-{SEEDS[0]}-{i:03}.npz') as f:
                    for k in ('reward','active','done','action'):
                        n=min(128,z[k].shape[1])
                        # Recompilation may change BF16 rounding and subsequent decisions.
                        old=f[pre+k][...,:n]
                        new=pack(z,4)[k][...,:n]
                        print('prefix',tag,i,wm,k,int((new!=old).sum()),old.size)
                    np.testing.assert_allclose(pack(z,4)['v'][...,0],f[pre+'v'][...,0],atol=.1,rtol=.05)
                save(p,**pack(z,4),seconds=time.perf_counter()-t)
                flush((tag,i,wm,z['done'].sum()),start)
def main():
    task=sys.argv[1]
    check()
    start=time.perf_counter()
    model=train.load_model(MODEL);prior=bc.load_policy(BC,MH)[0]
    frozen=[bc.state_hash(x) for x in [model,prior]]
    ctx,state,rows=cache()
    assert rows.tolist()==read(R/'contexts.json')['rows']
    dict(actions=actions,policies=policies,terminal=terminal)[task](model,prior,ctx,state,rows,start)
    assert frozen==[bc.state_hash(x) for x in [model,prior]]
    dump(R/(task+'.json'),dict(seconds=time.perf_counter()-start,verified=True))
if __name__=='__main__':main()
