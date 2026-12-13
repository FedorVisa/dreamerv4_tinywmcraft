"""Paired H16 factorial experiment. Run from the repository root in WSL."""
from dreamerv4.sources import source_file
import csv
import importlib.metadata
import os
import shutil
import time
from pathlib import Path
from dreamerv4.policy import train_imagination as m
from experiments.sampling.improvements_audit import (ROOT, H16, MODEL, BC, CACHE, LABELS, WORLDS, SEEDS,
                                NAMES, ACTOR_KEY, inputs, inventory_stats, sha, read, dump)

jax,jnp,np,nnx,bc,train = m.jax,m.jnp,m.np,m.nnx,m.bc,m.train
BASE=read(H16/'plan.json')
MH=BASE['weights'][str(MODEL)]
PH=BASE['weights'][str(BC)]
RUN=Path(os.environ.get('IMPROVEMENTS_DIR',ROOT))

def protocol():
    audit=read(ROOT/'audit.json')
    assert not audit['changed_sources'] and sha(LABELS)==audit['labels_sha256']
    files=list(BASE['source_sha256'])+['improvements_train.py','improvements_audit.py','test_improvements.py']
    sources={f:sha(source_file(f)) for f in files}
    assert all(sources[k]==v for k,v in BASE['source_sha256'].items())
    spec=dict(base_plan=BASE,source=sources,audit=sha(ROOT/'audit.json'),seeds=SEEDS,
        execution='one run at a time, A/B 1500 joint, C/D 500 critic then 1000 joint, checkpoints every 500',
        B=16,H=16,temperature=1,arms=NAMES,balanced='B,D: Bernoulli(0.5) per batch, early iff no pickaxe at endpoint',
        rng='main PCG64(seed), fold_in(key(seed),i); warmup seed+100000000; independent sampler coin PCG64(seed+200000000)',
        mc='fixed 256 uniform train endpoints (seed 818012), four BC H16 continuations, common initial feature, independent future keys 818013, gamma .997 zero tail. Paired policy H16 uses draw 0.',
        real=dict(worlds=WORLDS,environment='Craftax-Classic-Pixels-v1',params='default, empty inventory, no auto reset',
            actor_seed=ACTOR_KEY,batch=30,rng='reset PRNGKey(world), step fold_in(world key,t+1), policy fold_in(fold_in(key(actor_seed),batch_id),t)',
            checkpoints=['BC']+NAMES,replay='first 3 worlds per policy plus every iron pickaxe or diamond',
            measures='total return primary; achievement score and rates, time, prefixes, tail, repeated successful placements / all successes beyond first, first craft conditional and min(time,length) exploratory'),
        inference=dict(primary=['A-BC','B-BC','C-BC','D-BC','balanced','warmup','interaction'],
            secondary=['B-A','C-A','D-B','D-C','C-A1500','D-B1500','A1500-BC','B1500-BC'],
            method='50000 paired crossed seed and world percentile bootstrap, rng 71802. Nominal 95% and Bonferroni simultaneous 95% for seven primary contrasts. Others exploratory.',
            factors='balanced=(B-A+D-C)/2; warmup=(C-A+D-B)/2; interaction=D-C-B+A'),
        versions={k:importlib.metadata.version(k) for k in ['numpy','jax','flax','optax','craftax']},
        device=jax.devices('gpu')[0].device_kind)
    path=RUN/'protocol.json'
    if path.exists():
        assert spec==read(path),'Protocol drift'
    else:
        (RUN/'source').mkdir(parents=True,exist_ok=True)
        for f in files: shutil.copyfile(source_file(f),RUN/'source'/f)
        dump(path,spec)
    return sha(path)

class Sampler:
    def __init__(self,index,inv):
        self.index,self.inv=index,inv
        self.early=(inv[:,5:]==0).all(1)
        self.pool=[np.arange(len(index)),np.flatnonzero(self.early)]
        self.groups=[{k:p[index[p,2]==k] for k in range(1,33)} for p in self.pool]

    def schedule(self,seed,balanced,steps):
        rng=np.random.default_rng(seed)
        coin=np.random.default_rng(seed+200000000)
        branch=(coin.random(steps)<.5)&balanced
        ids=np.empty((steps,16),np.int32)
        for i,k in enumerate(branch.astype(int)):
            p=self.pool[k]
            length=self.index[p[rng.integers(len(p))],2]
            ids[i]=rng.choice(self.groups[k][length],16,replace=True)
        lens=self.index[ids,2]
        assert (lens==lens[:,:1]).all() and self.early[ids[branch]].all()
        return dict(ids=ids,lengths=lens[:,0],early_batch=branch,inventory=self.inv[ids],
            keys=np.asarray(jax.vmap(lambda i:jax.random.fold_in(jax.random.PRNGKey(seed),i))(jnp.arange(steps))),
            rng_seed=np.int64(seed))

def distribution(sch):
    return dict(**inventory_stats(sch['inventory']),unique=int(np.unique(sch['ids']).size),
                length_counts=np.bincount(sch['lengths'],minlength=33).tolist(),early_batch=float(sch['early_batch'].mean()))

def schedule_file(path,sch):
    if not path.exists(): train.atomic_save_npz(path,**sch)
    with np.load(path) as old:
        for k,v in sch.items(): np.testing.assert_array_equal(old[k],v)

class Setup:
    def __init__(self):
        self.digest=protocol()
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

@nnx.jit
def warm_step(actor,value,prior,vopt,rollout,gamma,lam):
    h,a,r,c,valid,haz=rollout
    v=m.reward.decode(value(h))
    target=m.lambda_returns(r,c,v,gamma,lam)
    adv=target-v[:,:-1]
    pl=jax.nn.log_softmax(m.policy_logits(prior,h[:,:-1]))
    loss,stats=m.actor_loss(actor,h[:,:-1],a,adv,pl,valid)
    vl,grad=nnx.value_and_grad(m.value_loss)(value,h[:,:-1],target,valid)
    stats.update(actor_loss=loss,actor_grad_norm=jnp.float32(0.),value_loss=vl,value_grad_norm=m.optax.global_norm(grad),
        active_transitions=valid.sum(),positive_fraction=m.masked_mean((adv>=0).astype(jnp.float32),valid),
        predicted_return=jnp.where(valid,r,0.).sum(1).mean(),mean_lambda_return=m.masked_mean(target,valid),
        mean_value=m.masked_mean(v[:,:-1],valid),done_fraction=jnp.any(valid&~c,axis=1).mean(),
        mean_done_probability=m.masked_mean(haz,valid))
    vopt.update(value,grad)
    return stats,target,adv,dict(values=v)

def restore_opt(opt,path):
    state=nnx.state(opt)
    leaves,tree=jax.tree.flatten(state)
    with np.load(path) as z:
        saved=[z[f'optimizer_{i}'] for i in range(len(leaves))]
        assert all(x.shape==y.shape and x.dtype==y.dtype and np.isfinite(y).all() for x,y in zip(leaves,saved))
    nnx.update(opt,jax.tree.unflatten(tree,[jnp.asarray(y) for y in saved]))

def checkpoint(env,path,actor,value,ao,vo,seed,arm,step):
    primary=dict(backbone_sha256=MH,source_bc_sha256=PH,protocol_sha256=env.digest,seed=seed,arm=arm)
    for name,obj,opt,kind,loader in [('policy',actor,ao,'frozen_bc_policy_v1',bc.load_policy),
                                    ('value',value,vo,'imagination_value_v1',m.load_value)]:
        file=path/(name+'.npz')
        train.save_model_checkpoint(obj,file,dict(primary,kind=kind,completed_steps=int(opt.step[...])),optimizer_state=opt)
        copy,meta=loader(file)
        assert bc.state_hash(copy)==bc.state_hash(obj)
        other=m.optimizer(copy,3e-5 if name=='policy' else 3e-4)
        restore_opt(other,file)
        assert bc.state_hash(other)==bc.state_hash(opt)
    assert env.hashes()==env.frozen and sha(BC)==PH
    assert int(ao.step[...])==step and bc.state_hash(value)!=bc.state_hash(m.ValueHead(seed))
    assert (bc.state_hash(actor)==env.frozen[1])==(step==0)

def log_step(stats,tgt,adv,rollout,audit):
    stats,tgt,adv,(r,c,mask),vals=jax.device_get((stats,tgt,adv,rollout[2:5],audit['values']))
    assert np.isfinite(vals).all() and np.isfinite(tgt).all() and np.isfinite(adv).all()
    stats={k:float(v) for k,v in stats.items()}
    y,x=tgt[mask].astype(float),adv[mask].astype(float)
    assert (mask[:,1:]==c[:,:-1]).all() and (r[~mask]==0).all() and mask[:,0].all()
    stats.update(negative_fraction=float((x<0).mean()),adv_mean=x.mean(),adv_std=x.std(),
        mae=np.abs(x).mean(),ev=1-x.var()/max(y.var(),1e-12),mean_reward=float(r[mask].mean()),
        pmpo=stats['actor_loss']-.3*stats['kl'])
    for k,v in zip(['q05','q25','q50','q75','q95'],np.quantile(x,[.05,.25,.5,.75,.95])): stats[k]=v
    assert np.isfinite(list(stats.values())).all()
    return stats,adv,mask

def fit(env,arm,seed,smoke=False):
    base=RUN/('smoke' if smoke else 'train')/str(seed)/arm
    base.mkdir(exist_ok=True,parents=True)
    segment=2 if smoke else 500
    warm=arm in 'CD'
    balanced=arm in 'BD'
    total=segment*(2 if warm else 3)
    actor,_=bc.load_policy(BC,MH)
    value=m.ValueHead(seed)
    ao,vo=m.optimizer(actor,3e-5),m.optimizer(value,3e-4)
    assert bc.state_hash(actor)==env.frozen[1]
    assert np.max(np.abs(np.asarray(m.reward.decode(value(jnp.zeros((2,256)))))))<1e-5
    schedules={'main':env.sampler.schedule(seed,balanced,total)}
    if warm: schedules['warm']=env.sampler.schedule(seed+100000000,balanced,segment)
    for name,sch in schedules.items():
        schedule_file(base/(name+'.npz'),sch)
    if warm:
        with np.load(base.parent/('A' if arm=='C' else 'B')/'main.npz') as ref:
            for k in ['ids','keys','lengths','early_batch']: np.testing.assert_array_equal(ref[k][:total],schedules['main'][k])
    if (base/'complete.json').exists():
        assert read(base/'complete.json')['protocol']==env.digest
        return
    for block in range(3):
        iswarm=warm and block==0
        start=max(0,(block-int(warm))*segment)
        step=0 if iswarm else start+segment
        phase='warm' if iswarm else 'main'
        sch=schedules[phase]
        target=base/('warmup' if iswarm else str(step))
        target.mkdir(exist_ok=True)
        marker=target/'verified.json'
        if marker.exists():
            rec=read(marker)
            assert all(sha(target/k)==v for k,v in rec['sha256'].items())
            actor,_=bc.load_policy(target/'policy.npz',MH)
            value,_=m.load_value(target/'value.npz')
            ao,vo=m.optimizer(actor,3e-5),m.optimizer(value,3e-4)
            restore_opt(ao,target/'policy.npz')
            restore_opt(vo,target/'value.npz')
            continue
        t0=time.perf_counter()
        assert int(ao.step[...])==start and int(vo.step[...])==block*segment
        if start==0: assert bc.state_hash(actor)==env.frozen[1]
        advs,masks=[],[]
        with (target/'updates.csv').open('w',newline='') as f:
            for i in range(start,start+segment):
                state=env.state(sch['ids'][i])
                key=jax.random.wrap_key_data(jnp.asarray(sch['keys'][i]))
                rollout=m.imagine(env.model,actor,state,key,horizon=16)
                args=(vo,rollout,jnp.float32(.997),jnp.float32(.95))
                result=warm_step(actor,value,env.prior,*args) if iswarm else m.update_heads(actor,value,env.prior,ao,*args)
                stats,adv,mask=log_step(*result[:3],rollout,result[-1])
                advs.append(adv)
                masks.append(mask)
                if i==0:
                    assert abs(stats['kl'])<1e-6
                    assert all(np.isfinite(np.asarray(v)).all() for v in rollout)
                    if iswarm: assert abs(stats['mean_value'])<1e-5
                record=dict(step=i+1,phase=phase,length=int(sch['lengths'][i]),**stats)
                if i==start:
                    writer=csv.DictWriter(f,fieldnames=record)
                    writer.writeheader()
                writer.writerow(record)
                if (i+1)%100==0 or i==start:
                    f.flush()
                    dump(RUN/'live.json',dict(arm=arm,seed=seed,elapsed=time.perf_counter()-t0,**record))
        assert int(vo.step[...])==(block+1)*segment
        train.atomic_save_npz(target/'advantages.npz',adv=np.array(advs),valid=np.array(masks))
        checkpoint(env,target,actor,value,ao,vo,seed,arm,step)
        rec=dict(seed=seed,arm=arm,actor_steps=step,value_steps=int(vo.step[...]),frozen=env.frozen,
                 seconds=time.perf_counter()-t0,active=int(np.sum(masks)),protocol=env.digest,
                 sha256={k:sha(target/k) for k in ['policy.npz','value.npz','updates.csv','advantages.npz']})
        dump(marker,rec)
        print(seed,arm,phase,step,round(rec['seconds'],2),rec['active'],flush=True)
    summary={k:distribution(v) for k,v in schedules.items()}
    summary['main1000']=distribution({k:v[:2*segment] for k,v in schedules['main'].items() if v.ndim})
    dump(base/'complete.json',dict(protocol=env.digest,sampling=summary,memory=bc.memory_snapshot(jax.devices()[0])))

def main():
    env=Setup()
    print('preflight',env.frozen,env.digest,flush=True)
    for arm in 'ABCD': fit(env,arm,6121299,True)
    print('Smoke passed. Starting main.',flush=True)
    for seed in SEEDS:
        for arm in 'ABCD': fit(env,arm,seed)
    assert sha(MODEL)==MH and sha(BC)==PH and env.hashes()==env.frozen
    dump(RUN/'trained.json',dict(protocol=env.digest,complete=20,frozen=env.frozen))

if __name__=='__main__': main()
