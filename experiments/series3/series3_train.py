"""One sequential fit at a time. Resume from verified optimizer checkpoints."""
from experiments.series3.series3_model import *
from experiments.sampling.improvements_train import log_step, checkpoint, restore_opt, schedule_file
import time, csv, sys

def flat(tree):
    return np.concatenate([np.asarray(x).reshape(-1).astype(float) for x in jax.tree.leaves(tree)])
def gradient_check(heads,env,roll):
    (_,g),(_,h),_,_,_=grads(heads[0],heads[1],env.prior,roll,jnp.float32(.997))
    a,b=flat(g),flat(h)
    na,nb=np.linalg.norm(a),np.linalg.norm(b)
    return dict(original=na,loo=nb,change=np.linalg.norm(a-b),cosine=a@b/(na*nb))
def group_log(roll,y,adv,audit,mask,loo):
    v,lp,ref,acts,y,h0=jax.device_get((audit['values'],audit['actor_logp'][:,0],audit['prior_logp'][:,0],roll[1][:,0],y,roll[0][:,0]))
    assert not np.ptp(h0.reshape(4,4,-1),axis=1).any() and not np.ptp(v[:,0].reshape(4,4),axis=1).any()
    x=y[:,0].reshape(4,4)
    base=y-v[:,:-1]
    expected=base.copy()
    expected[:,0]=np.array([row[i]-np.delete(row.astype(float),i).mean() for row in x for i in range(4)])
    np.testing.assert_allclose(adv,expected if loo else base,atol=2e-6)
    flip=((base>=0)!=(adv>=0)).sum()
    uniq=np.array([len(set(row)) for row in acts.reshape(4,4)])
    return dict(flip_first=flip/16,flip_all=flip/mask.sum(),unique_actions=uniq.mean(),different=(uniq>1).mean(),
        same_sign=(np.ptp((base[:,0]>=0).astype(int).reshape(4,4),axis=1)==0).mean(),
        ties=(np.ptp(x,axis=1)==0).mean(),sd_g0=x.std(1).mean(),
        first_kl=(np.exp(lp)*(lp-ref)).sum(1).mean(),first_tv=np.abs(np.exp(lp)-np.exp(ref)).sum(1).mean()/2,
        first_vs_bc_top1=(acts!=ref.argmax(1)).mean()),np.stack([y[:,0],base[:,0],adv[:,0],acts])
def fit(env,name,seed,smoke=False):
    base=R/('smoke' if smoke else 'train')/str(seed)/name
    base.mkdir(exist_ok=True,parents=True)
    size=6 if smoke else 500
    group=name.startswith('K4')
    sch=schedule(env,seed,size*2,group)
    schedule_file(base/'main.npz',sch)
    heads=init(seed)
    assert bc.state_hash(heads[0])==env.frozen[1]
    ab=(.85,-.7) if smoke and name=='CAL997' else coefficients(name)
    for start in [0,size]:
        dest=base/str(start+size)
        dest.mkdir(exist_ok=True)
        marker=dest/'verified.json'
        if marker.exists():
            rec=read(marker)
            assert rec['protocol']==env.digest and all(sha(dest/k)==v for k,v in rec['sha256'].items())
            a=bc.load_policy(dest/'policy.npz',MH)[0]
            v=m.load_value(dest/'value.npz')[0]
            heads=a,v,m.optimizer(a,3e-5),m.optimizer(v,3e-4)
            for opt,k in zip(heads[2:],['policy','value']):restore_opt(opt,dest/(k+'.npz'))
            continue
        assert all(int(x.step[...])==start for x in heads[2:])
        advs,masks,first,checks=[],[],[],[]
        t0=time.perf_counter()
        with (dest/'updates.csv').open('w',newline='') as f:
            for i in range(start,start+size):
                t=time.perf_counter()
                ids=sch['ids'][i]
                state=env.state(ids)
                key=jax.random.wrap_key_data(jnp.asarray(sch['keys'][i]))
                roll=imagine(env,heads[0],state,key,name,ab)
                if group and i-start in [0,1,size//2,size-1]:
                    checks.append(dict(step=i+1,**gradient_check(heads,env,roll)))
                metrics,y,x,audit=update(env,heads,roll,name)
                stats,adv,mask=log_step(metrics,y,x,roll,audit)
                if i==0:
                    assert abs(stats['kl'])<1e-6 and abs(stats['mean_value'])<1e-5
                    assert all(np.isfinite(np.asarray(v)).all() for v in roll)
                if group:
                    extra,g=group_log(roll,y,adv,audit,mask,'LOO' in name)
                    stats.update(extra)
                    first.append(g)
                advs.append(adv)
                masks.append(mask)
                row=dict(step=i+1,length=int(sch['lengths'][i]),unique=len(set(ids)),**stats,seconds=time.perf_counter()-t)
                assert np.isfinite(list(row.values())).all()
                if i==start:
                    w=csv.DictWriter(f,fieldnames=row)
                    w.writeheader()
                w.writerow(row)
                if (i+1)%100==0:f.flush()
        step=start+size
        assert all(int(x.step[...])==step for x in heads[2:])
        train.atomic_save_npz(dest/'advantages.npz',adv=np.array(advs),valid=np.array(masks),first=np.array(first))
        checkpoint(env,dest,*heads,seed,name,step)
        rec=dict(seed=seed,arm=name,actor_steps=step,value_steps=step,frozen=env.frozen,gradients=checks,
            seconds=time.perf_counter()-t0,active=int(np.sum(masks)),protocol=env.digest,ab=ab,
            sha256={k:sha(dest/k) for k in ['policy.npz','value.npz','updates.csv','advantages.npz']})
        dump(marker,rec)
        print(seed,name,step,round(rec['seconds'],2),rec['active'])
    dump(base/'complete.json',dict(protocol=env.digest,memory=bc.memory_snapshot(jax.devices()[0])))
def run(names):
    spec=read(R/'protocol.json')
    assert all(sha(k)==v for k,v in spec['sources'].items())
    env=Setup()
    for name in names:
        for seed in SEEDS:fit(env,name,seed)
    assert env.hashes()==env.frozen and sha(MODEL)==MH and sha(BC)==PH
    print('verified',names,len(names)*5)
if __name__=='__main__':
    run({'discount':['A-sync',*ARMS[:2]],'group':ARMS[2:4],'crn':ARMS[4:],'cal':['CAL997']}[sys.argv[1]])
