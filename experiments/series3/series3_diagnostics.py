"""Additional evaluation after training, never used for fitting or selection."""
from experiments.series3.series3_probe import *
from experiments.signal.signal_diagnostics_contexts import collect,encode
from experiments.signal.signal_diagnostics_common import oldwave, perstep,envstep
from experiments.signal.signal_diagnostics_roll import init_features,rollout as branch
from experiments.signal.signal_diagnostics_metrics import agree,centered,pairs
from experiments.series3.series3_calibration import metrics,expit
import time
@nnx.jit
def replay(model,c,wk,t,actions):
    def one(c,x):
        s,obs,prev,z,inc,n=c
        i,a=x
        z,inc=(jnp.where(n==32,jnp.roll(q,-1,1),q) for q in (z,inc))
        n=jnp.minimum(n,31)
        z=z.at[:,n].set(model.tok.encode(pixels(obs)))
        inc=inc.at[:,n].set(prev)
        n=n+1
        ctx=z,inc,n,n
        def predict(k):
            h=m.current_features(model,ctx,jax.random.fold_in(k,i))
            return logit(model,h,a)
        logits=jax.vmap(predict)(jax.random.split(jax.random.fold_in(jax.random.key(67212),wk[0,1]),2))
        rgb,post,r,d,_=envstep(s,a,perstep(wk,i))
        return (post,rgb,a,z,inc,n),(logits,r,d)
    return jax.lax.scan(one,c,(t+jnp.arange(len(actions)),actions))
def archive(model):
    ab=read(R/'calibrator.json')['ab']
    results={}
    for tag,s in [('BC',0),('C',SEEDS[0])]:
        path=D/f'archive-{tag}.npz'
        if not path.exists():
            arr=[];truth=[]
            for b in range(10):
                data=oldwave(tag,s,b)
                wk=keys(data['seeds'])
                obs,state=reset(wk)
                c=state,obs,jnp.zeros(30,jnp.int32),jnp.zeros((30,32,4,4,32)),jnp.zeros((30,32),jnp.int32),jnp.int32(0)
                blocks=[]
                for t in range(0,len(data['action']),20):
                    c,rows=replay(model,c,wk,jnp.int32(t),jnp.asarray(data['action'][t:t+20],jnp.int32))
                    blocks.append(jax.device_get(rows))
                z,r,d=[np.concatenate(x) for x in zip(*blocks)]
                live=data['active']
                np.testing.assert_array_equal(r[live],data['reward'][live])
                np.testing.assert_array_equal(d[live],data['done'][live])
                arr.append(z.transpose(0,2,1)[live]);truth.append(d[live])
            train.atomic_save_npz(path,z=np.concatenate(arr),y=np.concatenate(truth))
        with np.load(path) as f:
            x,y=f['z'].astype(float),f['y']
            results[tag]={name:[metrics(y,expit(a*q+b)) for q in x.T] for name,(a,b) in [('original',[1,0]),('bias',ab)]}
            results[tag]['mad']=abs(np.diff(expit(x),axis=1)).mean()
            print(tag,y.sum(),results[tag]['original'][0]['ratio'])
    dump(D/'archive.json',results)
def capture(model):
    rng=np.random.default_rng(942672)
    cache=[]
    for b in range(10):
        with np.load(R/'real/BC-0'/f'wave-{b}.npz') as f:cache.append(dict(f))
    ids=rng.choice(300,128,replace=False)
    target=np.array([rng.integers(cache[w//30]['length'][w%30]) for w in ids],np.int32)
    actions=np.zeros((((target.max()+19)//20)*20,len(ids)),np.int32)
    for i,(w,t) in enumerate(zip(ids,target)):actions[:t,i]=cache[w//30]['action'][:t,w%30]
    wk=keys(WORLDS[0]+ids)
    obs,s=reset(wk)
    c=(s,jnp.zeros((len(ids),32,63,63,3),jnp.uint8).at[:,0].set(pixels(obs)),jnp.zeros((len(ids),32),jnp.int32))
    for t in range(0,len(actions),20):c=collect(c,wk,jnp.asarray(target),jnp.int32(t),jnp.asarray(actions[t:t+20]))
    state,buf,inc=c
    np.testing.assert_array_equal(state.timestep,target)
    for key,field in [('energy',state.player_energy),('health',state.player_health),('asleep',state.is_sleeping)]:
        np.testing.assert_array_equal(field,[cache[w//30][key][t,w%30] for w,t in zip(ids,target)])
    n=np.minimum(32,target+1).astype(np.int32)
    z=np.concatenate([np.asarray(encode(model,x)) for x in jnp.split(buf,8)])
    z[np.arange(32)[None]>=n[:,None]]=0.
    train.atomic_save_npz(D/'sign-starts.npz',worlds=ids+WORLDS[0],t=target,actions=actions)
    return (z,np.asarray(inc),n,n),state
def sign(model,prior):
    ctx,state=capture(model)
    results={}
    for name in ['A997','K4-Control','K4-LOO','K4-LOO-CRN']:
        p=path(name,SEEDS[0])
        a,v=heads(name,SEEDS[0],p)
        dest=D/f'sign-{name}.npz'
        if not dest.exists():
            rows=[]
            for i in range(32):
                sl=slice(4*i,4*i+4)
                sub=jax.tree.map(lambda x:jnp.asarray(x[sl]),ctx)
                h,prob=init_features(model,a,sub,jax.random.key(387010+i))
                repeat=lambda x:jnp.repeat(x,8,axis=0)
                c=jax.tree.map(repeat,sub)
                state_i=jax.tree.map(lambda x:repeat(x[sl]),state)
                order=np.argsort(-np.asarray(prob),axis=1)[:,:4]
                acts=[]
                for u in order.T:
                    def run(w):
                        return branch(model,a,v,prior,c,state_i,repeat(h),583000+i+500*w,16,w,np.repeat(u,8)[None].astype(np.int32))
                    e=run(False);w=run(True)
                    acts.append(np.stack([returns(e['reward'],e['done'],16),returns(w['reward'],w['done'],16),
                        advantage(w['reward'],w['done'],w['v'],16)]).reshape(3,4,8))
                rows.append(dict(scores=np.stack(acts,axis=2),order=order,p=np.take_along_axis(np.asarray(prob),order,1)))
            train.atomic_save_npz(dest,scores=np.concatenate([r['scores'] for r in rows],1),order=np.concatenate([r['order'] for r in rows]),p=np.concatenate([r['p'] for r in rows]))
        with np.load(dest) as f:
            e,w,x=f['scores'];p=f['p']
        y=centered(e.mean(-1),p)
        rng=np.random.default_rng(9127)
        p=p/p.sum(1,keepdims=True)
        sampled=(rng.random((128,256,4,1))>p.cumsum(1)[:,None,None,:]).sum(-1)
        ii=np.arange(128)[:,None,None]
        rep=np.argsort(rng.random((128,256,8)),axis=-1)[:,:,:4]
        q=x[ii,sampled,rep]
        shared=x[ii,sampled,rep[:,:,:1]]
        env=y[ii,sampled]
        results[name]=dict(raw=agree(x,y[...,None]).mean(),mean8=agree(x.mean(-1),y).mean(),
            centered=agree(centered(x.mean(-1),p),y).mean(),mc=agree(centered(w.mean(-1),p),y).mean(),
            raw_sample=agree(q,env).mean(),loo=agree(q-q.mean(-1,keepdims=True),env).mean(),
            shared=agree(shared-shared.mean(-1,keepdims=True),env).mean(),
            pair=agree(pairs(w.mean(-1)),pairs(y)).mean())
        print(name,results[name])
    dump(D/'sign.json',results)
if __name__=='__main__':
    shutil.copyfile(__file__,R/'source/series3_diagnostics.py')
    model=train.load_model(MODEL)
    prior=bc.load_policy(BC,MH)[0]
    archive(model)
    sign(model,prior)
