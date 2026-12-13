"""Paired crossed bootstrap on episodes, aggregated at policy-training-seed level."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import csv
from pathlib import Path
import numpy as np
from experiments.sampling.improvements_audit import ROOT, NAMES, SEEDS, WORLDS, read, dump, sha
RUN=Path(os.environ.get('IMPROVEMENTS_DIR',ROOT))
ORDER=['BC']+NAMES

def table(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def episode_arrays(folder,seed):
    info=read(folder/'verified.json')
    assert all(sha(folder/f)==v for f,v in info['files'].items())
    rows,curves=[],[]
    for b in range(10):
        with np.load(folder/f'wave-{b}.npz') as z:
            assert int(z['training_seed'])==seed
            items=z['items'].tolist()
            names=z['achievement_names'].tolist()
            act=z['action']
            r=z['reward'].astype(float)
            length=z['length']
            post=z['inventory_post'].astype(int)
            first=z['first']
            checks=[]
            for name,k,cost,resource in [('table',8,2,'wood'),('furnace',9,1,'stone')]:
                change=np.diff(post[:,:,items.index(resource)],axis=0,prepend=0)
                placed=(act==k)&(change==-cost)&z['active']
                np.testing.assert_array_equal(np.where(placed.any(0),placed.argmax(0)+1,-1),first[:,names.index('place_'+name)])
                checks.append(placed.sum(0))
            for j,world in enumerate(z['seeds']):
                l=int(length[j])
                rr=r[:l,j]
                assert np.all(r[l:,j]==0) and np.isfinite(rr).all()
                curve=np.cumsum(rr)
                curves.append(curve)
                row=dict(seed=seed,world=int(world),ret=rr.sum(),length=l,
                         r32=rr[:32].sum(),r64=rr[:64].sum(),r128=rr[:128].sum(),tail=rr[64:].sum(),
                         table=int(checks[0][j]),furnace=int(checks[1][j]))
                for tool in ['wood','stone']:
                    t=int(first[j,names.index('make_'+tool+'_pickaxe')])
                    row[tool+'_time']=t
                    row[tool+'_exposure']=t if t>0 else l
                for name,t in zip(names,first[j]):
                    row[name]=int(t>0)
                    if name in ['make_iron_pickaxe','collect_diamond'] and t>0:
                        assert int(world) in info['replayed']
                rows.append(row)
    assert [r['world'] for r in rows]==WORLDS and set(WORLDS[:3])<=set(info['replayed'])
    return rows,names,curves

def score(rate): return np.expm1(np.log1p(100*rate).mean(-1))

def summarize(rows,names):
    d={k:np.asarray([r[k] for r in rows]) for k in rows[0]}
    stats={k:float(d[k].mean()) for k in ['ret','length','r32','r64','r128','tail']}
    for tool in ['wood','stone']:
        t=d[tool+'_time']
        stats[tool+'_conditional']=float(t[t>0].mean()) if (t>0).any() else None
        stats[tool+'_exposure']=float(d[tool+'_exposure'].mean())
        stats[tool+'_pre_fraction']=float(d[tool+'_exposure'].sum()/d['length'].sum())
        for h in [32,64,128]: stats[tool+f'_by{h}']=float(((t>0)&(t<=h)).mean())
    for name in ['table','furnace']:
        x=d[name]
        stats[name+'_total']=int(x.sum())
        stats[name+'_extra']=int(np.maximum(0,x-1).sum())
        stats[name+'_repeat']=stats[name+'_extra']/int(x.sum()) if x.sum() else None
        stats[name+'_episodes']=float((x>1).mean())
    rates=np.array([d[k].mean() for k in names])
    return dict(**stats,score=float(score(rates)),**dict(zip(names,rates.tolist())))

def contrasts(d):
    out={k+'-BC':d[k]-d['BC'] for k in NAMES}
    for l,r in [('B','A'),('C','A'),('D','B'),('D','C'),('C','A1500'),('D','B1500')]:
        out[l+'-'+r]=d[l]-d[r]
    out['balanced']=(out['B-A']+out['D-C'])/2
    out['warmup']=(out['C-A']+out['D-B'])/2
    out['interaction']=out['D-C']-out['B-A']
    return out

def interval(a,n=1):
    return np.quantile(a,[.025/n,1-.025/n],axis=0).T.tolist()

def bootstrap(ret,ach,primary):
    rng=np.random.default_rng(71802)
    rep=50000
    # Matrices [arm,training seed,world]. Reuse the same resampled indices for all arms.
    rr=np.stack([ret[k] for k in ORDER])
    aa=np.stack([ach[k] for k in ORDER]).astype(float)
    assert rr.shape==(7,5,300) and aa.shape==(7,5,300,22)
    mean,sc,per,rate=[],[],[],[]
    for _ in range(rep//500):
        w=rng.multinomial(300,np.full(300,1/300),size=500)/300
        s=rng.multinomial(5,np.full(5,.2),size=500)/5
        x=(w@rr.reshape(-1,300).T).reshape(500,7,5)
        y=(w@aa.transpose(0,1,3,2).reshape(-1,300).T).reshape(500,7,5,22)
        mean.append((x*s[:,None,:]).sum(2))
        per.append(x)
        sc.append((score(y)*s[:,None,:]).sum(2))
        rate.append((y*s[:,None,:,None]).sum(2))
    mu=dict(zip(ORDER,np.concatenate(mean).T))
    geo=dict(zip(ORDER,np.concatenate(sc).T))
    seed=dict(zip(ORDER,np.concatenate(per).transpose(1,0,2)))
    rs=dict(zip(ORDER,np.concatenate(rate).transpose(1,0,2)))
    real=contrasts({k:v.mean(1) for k,v in ret.items()})
    ci=contrasts(mu)
    byseed=contrasts(seed)
    point=contrasts({k:score(v.mean(1)).mean() for k,v in ach.items()})
    score_ci=contrasts(geo)
    effects={}
    for k,v in real.items():
        effects[k]=dict(delta=float(v.mean()),per_seed=v.tolist(),ci=interval(ci[k]),seed_ci=interval(byseed[k]),
            family_ci=interval(ci[k],len(primary)) if k in primary else None,
            score_delta=float(point[k]),score_ci=interval(score_ci[k]))
    bounds={k:dict(ret=interval(mu[k]),score=interval(geo[k]),per_seed=interval(seed[k]),
                   achievements=interval(rs[k])) for k in ORDER}
    return effects,bounds

def main():
    assert read(RUN/'evaluated.json')['episodes']==9300
    dest=RUN/'analysis'
    dest.mkdir(exist_ok=True)
    records,per_seed,agg,returns,ach,curves=[],[],{},{},{},{}
    for arm in ORDER:
        rows,cc=[],[]
        for seed in ([0] if arm=='BC' else SEEDS):
            r,names,c=episode_arrays(RUN/'real'/f'{arm}-{seed}',seed)
            per_seed.append(dict(arm=arm,seed=seed,**summarize(r,names)))
            records.extend([dict(arm=arm,**x) for x in r])
            rows.extend(r)
            cc.extend(c)
        curves[arm]=cc
        agg[arm]=summarize(rows,names)
        agg[arm]['pooled_score']=agg[arm]['score']
        agg[arm]['score']=float(np.mean([x['score'] for x in per_seed if x['arm']==arm]))
        returns[arm]=np.broadcast_to(np.array([x['ret'] for x in rows]).reshape(-1,300),(5,300))
        ach[arm]=np.broadcast_to(np.array([[x[k] for k in names] for x in rows]).reshape(-1,300,22),(5,300,22))
    assert len(records)==9300 and len(per_seed)==31
    table(dest/'episodes.csv',records)
    table(dest/'by-seed.csv',per_seed)
    table(dest/'aggregate.csv',[dict(arm=k,**v) for k,v in agg.items()])
    L=max(len(x) for v in curves.values() for x in v)
    np.savez(dest/'curves.npz',**{k:np.mean([np.pad(x,(0,L-len(x)),mode='edge') for x in v],0) for k,v in curves.items()})
    spec=read(RUN/'protocol.json')['inference']
    effects,bounds=bootstrap(returns,ach,spec['primary'])
    assert set(effects)==set(spec['primary']+spec['secondary'])
    dump(dest/'results.json',dict(arms=agg,seeds=per_seed,names=names,effects=effects,intervals=bounds))
    for k in ORDER: print(k,agg[k]['ret'],agg[k]['score'],bounds[k]['ret'])
    for k,v in effects.items(): print(k,v['delta'],v['ci'],v['family_ci'])

if __name__=='__main__': main()
