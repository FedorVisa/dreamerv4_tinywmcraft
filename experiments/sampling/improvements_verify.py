"""Independent offline audit. Read checkpoints and traces without loading JAX."""
import os
from pathlib import Path
import numpy as np
from experiments.sampling.improvements_audit import (ROOT,SEEDS,NAMES,H16,MODEL,BC,LABELS,read,dump,sha,inputs,WORLDS)
R=Path(os.environ.get('IMPROVEMENTS_DIR',ROOT))

def audit_train():
    spec=read(R/'protocol.json')
    assert all(sha(k)==v for k,v in spec['base_plan']['weights'].items())
    assert sha(LABELS)==read(ROOT/'audit.json')['labels_sha256']
    a,b,h=inputs()
    idx=np.load(H16/'context-index.npy')
    early=(h[:-1,:,5:]==0).all(-1).T.ravel()
    available=np.arange(len(idx))
    opt=[]
    total=0
    for seed in SEEDS:
        refs={}
        for arm in 'ABCD':
            run=R/'train'/str(seed)/arm
            warm=arm in 'CD'
            balanced=arm in 'BD'
            for mode in (['main','warm'] if warm else ['main']):
                with np.load(run/(mode+'.npz')) as z:
                    ids=z['ids']
                    s,e,l,reset=np.moveaxis(idx[ids],-1,0)
                    assert np.array_equal(e*2000+s+l-1,ids)
                    np.testing.assert_array_equal(l,np.broadcast_to(z['lengths'][:,None],l.shape))
                    np.testing.assert_array_equal(h[s+l-1,e],z['inventory'])
                    assert early[ids[z['early_batch']]].all()
                    key=seed+100000000*(mode=='warm')
                    rng=np.random.default_rng(key)
                    branches=(np.random.default_rng(key+200000000).random(len(ids))<.5)&balanced
                    np.testing.assert_array_equal(branches,z['early_batch'])
                    pools=[available,available[early]]
                    groups=[{n:p[idx[p,2]==n] for n in range(1,33)} for p in pools]
                    for i,k in enumerate(branches.astype(int)):
                        n=idx[rng.choice(pools[k]),2]
                        assert np.array_equal(rng.choice(groups[k][n],16),ids[i])
                    if mode=='main':
                        refs[arm]=(ids,z['keys'])
                        if warm:
                            for q,v in zip(refs[arm],refs['B' if balanced else 'A']):
                                np.testing.assert_array_equal(q,v[:1000])
                    else:
                        assert not set(map(tuple,z['keys']))&set(map(tuple,refs[arm][1]))
            for step in (['warmup','500','1000'] if warm else ['500','1000','1500']):
                folder=run/step
                meta=read(folder/'verified.json')
                assert all(sha(folder/f)==v for f,v in meta['sha256'].items())
                assert meta['protocol']==sha(R/'protocol.json')
                for name in ['policy','value']:
                    with np.load(folder/(name+'.npz')) as z:
                        assert all(np.isfinite(z[k]).all() for k in z.files if k!='meta')
                        steps=([0,500,1000] if name=='policy' and warm else [500,1000,1500])
                        actual=steps[(['warmup','500','1000'] if warm else ['500','1000','1500']).index(step)]
                        counters=[int(z[k]) for k in z.files if k.startswith('optimizer_') and z[k].shape==()]
                        assert counters and all(x==actual for x in counters)
                        if name=='policy' and step=='warmup':
                            with np.load(BC) as ref:
                                for k in z.files:
                                    if k.startswith('arr_'): np.testing.assert_array_equal(z[k],ref[k])
                opt.append((arm,seed,step))
                data=np.genfromtxt(folder/'updates.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
                with np.load(folder/'advantages.npz') as z:
                    a,mask=z['adv'],z['valid']
                    np.testing.assert_array_equal(mask.sum((1,2)),data['active_transitions'])
                    np.testing.assert_array_equal((mask&(a>=0)).sum((1,2)),data['positive_count'])
                    np.testing.assert_array_equal((mask&(a<0)).sum((1,2)),data['negative_count'])
                    total+=int(mask.sum())
                    np.testing.assert_allclose(data['actor_loss'],.5*(data['negative_logp']-data['positive_logp'])+.3*data['kl'],atol=2e-6)
                    if step=='warmup': assert not data['actor_grad_norm'].any()
    assert len(opt)==60
    return dict(pairs=len(opt),active=total)

def audit_real():
    res=read(R/'analysis'/'results.json')
    replay=worlds=transitions=0
    rare=[]
    for arm in ['BC']+NAMES:
        returns=[]
        for seed in ([0] if arm=='BC' else SEEDS):
            dest=R/'real'/f'{arm}-{seed}'
            audit=read(dest/'verified.json')
            replay+=len(audit['replayed'])
            rr=[]
            rates=[]
            for b in range(10):
                with np.load(dest/f'wave-{b}.npz') as z:
                    length=z['length']
                    assert np.array_equal(z['seeds'],WORLDS[b*30:(b+1)*30])
                    assert np.array_equal(length,z['done'].argmax(0)+1)
                    assert (z['done'].sum(0)==1).all()
                    assert np.array_equal(z['achievements'],z['first']>0)
                    for i,world in enumerate(z['seeds']):
                        r=sum(map(float,z['reward'][:length[i],i]))
                        rr.append(r)
                        rates.append(z['achievements'][i])
                        if rates[-1][[19,20]].any():
                            assert world in audit['replayed']
                            rare.append([arm,seed,int(world)])
                    transitions+=int(length.sum())
                    worlds+=len(length)
            row=next(x for x in res['seeds'] if x['arm']==arm and x['seed']==seed)
            expected=np.prod(1+100*np.mean(rates,axis=0))**(1/22)-1
            np.testing.assert_allclose([row['ret'],row['score']],[np.mean(rr),expected],atol=1e-8)
            returns.append(rr)
        if arm=='BC': base=np.array(returns)
        else:
            d=(np.array(returns)-base).mean(1)
            np.testing.assert_allclose(d,res['effects'][arm+'-BC']['per_seed'],atol=1e-10)
    assert worlds==9300
    return dict(replayed=replay,episodes=worlds,rare=rare,transitions=transitions)

def main():
    report=audit_train()
    print(report)
    if (R/'analysis'/'results.json').exists():
        report.update(audit_real())
        print(report)
        dump(R/'analysis'/'verification.json',report)

if __name__=='__main__': main()
