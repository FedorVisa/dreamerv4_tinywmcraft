"""Paired crossed bootstrap. Arrays are [policy, world, metric] unless noted."""
import csv
import sys
import numpy as np
from evaluation.final_protocol import (NAMES,SEEDS,C,B,D,F,H,ROOT,OUT,SMOKE,read,dump,locked)

GROUPS=['Random','BC10000','A997']
def table(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def score(p):
    return np.expm1(np.log1p(100*p).mean(-1))

def ci(x):
    return np.quantile(x,[.025,.975],axis=0)

def group(x):
    return np.concatenate([x[:2],x[2:].mean(axis=0,keepdims=True)])

def draws(x,reps,seed,ach=False):
    p,n,k=x.shape
    wgen=np.random.default_rng(seed)
    sgen=np.random.default_rng(seed+1)
    mat=x.transpose(1,0,2).reshape(n,-1).copy()
    for i in range(0,reps,500):
        size=min(500,reps-i)
        wi=wgen.integers(n,size=(size,n))
        si=sgen.integers(5,size=(size,5))
        w=np.array([np.bincount(r,minlength=n) for r in wi])/n
        raw=(w@mat).reshape(size,p,k)
        if ach:
            raw=np.concatenate([raw,score(raw[:,:,-22:])[:,:,None]],axis=-1)
        rl=raw[np.arange(size)[:,None],si+2].mean(1)
        if not i:
            example=x[si[0]+2][:,wi[0]].mean(1)
            np.testing.assert_allclose(rl[0,:k],example.mean(0),atol=1e-10)
            if ach:
                np.testing.assert_allclose(rl[0,-1],score(example[:,-22:]).mean())
        yield np.concatenate([raw[:,:2],rl[:,None]],axis=1),raw

def audit_primary(x,reps,seed,reference):
    # Independent episode-index implementation. No weights or matrix product.
    w=np.random.Generator(np.random.PCG64(seed))
    s=np.random.Generator(np.random.PCG64(seed+1))
    delta=x[2:]-x[1]
    result=[]
    for i in range(0,reps,100):
        m=min(100,reps-i)
        cols=w.integers(x.shape[1],size=(m,1,x.shape[1]))
        rows=s.integers(5,size=(m,5,1))
        result.extend(delta[rows,cols].mean((1,2)))
    np.testing.assert_allclose(result,reference,atol=1e-11)
    return dict(mean=float(delta.mean()),interval=ci(result).tolist(),replicates=len(result),
                maximum_error=float(np.max(np.abs(reference-result))))

def collect(root):
    data=[]
    curves=[]
    times=[]
    for name in NAMES:
        rows=[]
        series=[]
        timing=[]
        for path in sorted((root/'native'/name).glob('*.npz')):
            with np.load(path) as z:
                labels=list(map(str,z['achievement_names']))
                r=z['reward'].astype(float)
                first=z['first']
                a=(first>0).astype(float)
                wake=first[:,labels.index('wake_up')]
                w=wake>0
                total=r.sum(0)
                early=r[:64].sum(0)
                health=.1*(z['post_health'][z['length']-1,np.arange(B)].astype(float)-z['health'][0])
                other=a.sum(1)-w
                np.testing.assert_allclose(total,other+w+health,atol=2e-6)
                wp=first[:,labels.index('make_wood_pickaxe')]
                sp=first[:,labels.index('make_stone_pickaxe')]
                timing.append(np.stack([wp,sp],1))
                metrics=dict(ret=total,length=z['length'],r32=r[:32].sum(0),r64=early,r128=r[:128].sum(0),
                    tail64=total-early,without_wake=total-w,early_without=early-(w&(wake<=64)),
                    late_without=total-early-(wake>64),other=other,health=health,
                    sleep=z['entered'].any(0),sleep_entries=z['entered'].sum(0),wake_events=z['woke'].sum(0),
                    any_pickaxe=(wp>0)|(sp>0)|(first[:,labels.index('make_iron_pickaxe')]>0))
                rows.append(np.column_stack([*metrics.values(),a]))
                series.extend(r.T)
        data.append(np.concatenate(rows))
        curves.append(series)
        times.append(np.concatenate(timing))
    length=max(len(v) for row in curves for v in row)
    y=np.array([[np.pad(v,(0,length-len(v))) for v in row] for row in curves])
    return np.array(data),list(metrics)+labels,labels,y.cumsum(2),np.array(times)

def interval(v,samples):
    lo,hi=ci(samples)
    return dict(mean=float(v),lo=float(lo),hi=float(hi))

def native(root,out,reps):
    x,keys,labels,y,times=collect(root)
    m=x.mean(1)
    pts=np.column_stack([m,score(m[:,-22:])])
    ref=read(out/'verification.json')
    np.testing.assert_allclose(pts[:,0],ref['returns'])
    np.testing.assert_allclose(pts[:,-1],ref['score'])
    keys.append('score')
    g,raw=map(np.concatenate,zip(*draws(x,reps,C['bootstrap_seed'],True)))
    contrast=g[:,2]-g[:,1]
    delta=group(pts)[2]-pts[1]
    audit=audit_primary(x[:,:,0],reps,C['bootstrap_seed'],contrast[:,0])
    assert abs(audit['mean']-delta[0])<1e-10
    rows=[]
    def record(name,v,boot):
        lo,hi=ci(boot)
        for k,a,b,c in zip(keys,v,lo,hi,strict=True):
            rows.append(dict(policy=name,metric=k,mean=a,lo=b,hi=c))
    for i,name in enumerate(GROUPS):
        record(name,group(pts)[i],g[:,i])
    record('A997-BC10000',delta,contrast)
    for i,name in enumerate(NAMES[2:],2):
        record(name,pts[i],raw[:,i])
        record(name+'-BC10000',pts[i]-pts[1],raw[:,i]-raw[:,1])
    table(out/'intervals.csv',rows)
    summary=dict(primary=interval(delta[0],contrast[:,0]),
        relative_percent=interval(100*delta[0]/pts[1,0],100*contrast[:,0]/g[:,1,0]),
        positive=int(sum(pts[2:,0]>pts[1,0])),independent=audit,
        zero_event_upper_95=float(1-.05**(1/x.shape[1])),unit='world with any success among fixed heads',
        achievements=labels)
    dump(out/'summary.json',summary)
    print(summary)
    descr=[]
    for i,name in enumerate(NAMES+['A997']):
        r=(x[i] if i<7 else x[2:])[...,0].ravel()
        t=(times[i] if i<7 else times[2:]).reshape(-1,2)
        def conditional(z):
            return z[z>0].mean() if (z>0).any() else ''
        descr.append(dict(policy=name,n=len(r),std=r.std(ddof=1),median=np.median(r),
            q05=np.quantile(r,.05),q25=np.quantile(r,.25),q75=np.quantile(r,.75),q95=np.quantile(r,.95),
            wood_step=conditional(t[:,0]),stone_step=conditional(t[:,1])))
    table(out/'distribution.csv',descr)
    table(out/'cumulative.csv',[dict(step=i+1,**dict(zip(GROUPS,a))) for i,a in enumerate(group(y.mean(1)).T)])
    table(out/'episodes.csv',[dict(policy=name,world=(C['start'] if root==ROOT else 958000)+j,
        **dict(zip(keys[:-1],v))) for i,name in enumerate(NAMES) for j,v in enumerate(x[i])])
    return y

def forecasts(root,out,y,reps):
    with (out/'episodes.csv').open() as f:
        records=list(csv.DictReader(f))
    from scipy.stats import rankdata
    def corr(a,b):
        if a.std()<1e-12 or b.std()<1e-12:
            return ''
        return np.corrcoef(a,b)[0,1]
    metrics=[]
    gaps=[]
    for mode in ('closed','open'):
        paths=[]
        for name in NAMES:
            row=[]
            for path in sorted((root/mode/name).glob('*.npz')):
                with np.load(path) as z:
                    p=z['prob'].astype(float)
                    row.append(np.stack([z['reward'].cumsum(0,dtype=float),np.maximum.accumulate(z['hit'],0),
                              1-np.cumprod(1-p,axis=0)],-1).mean(2))
            paths.append(np.concatenate(row,1))
        a=np.array(paths)
        n=a.shape[2]
        lengths=np.array([[int(float(v['length'])) for v in records if v['policy']==name][:n] for name in NAMES])
        for h in C['horizons']:
            actual=y[:,:n,h-1]
            pred,terminal,soft=a[:,h-1].transpose(2,0,1)
            done=(lengths<=h).astype(float)
            x=np.stack([pred,actual,terminal,done,soft],axis=-1)
            pts=group(x.mean(1))
            boot=np.concatenate([b for b,_ in draws(x,reps,C['bootstrap_seed']+10)])
            for i,name in enumerate(GROUPS+NAMES[2:]):
                ix=[0,1,slice(2,None),2,3,4,5,6][i]
                u,v=pred[ix].ravel(),actual[ix].ravel()
                e=u-v
                record=dict(mode=mode,h=h,policy=name,predicted=u.mean(),actual=v.mean(),
                    bias=e.mean(),mae=np.abs(e).mean(),rmse=np.sqrt((e**2).mean()),pearson=corr(u,v),
                    spearman=corr(rankdata(u),rankdata(v)),terminal=terminal[ix].mean(),
                    observed=done[ix].mean(),soft=soft[ix].mean())
                for j,k in enumerate(['predicted','actual','terminal','observed','soft']):
                    record[k+'_lo'],record[k+'_hi']=ci(boot[:,i,j]) if i<3 else ('','')
                metrics.append(record)
            effect=pts[2]-pts[1]
            b=boot[:,2]-boot[:,1]
            gaps.append(dict(mode=mode,h=h,delta_wm=effect[0],delta_env=effect[1],
                        **interval(effect[0]-effect[1],b[:,0]-b[:,1])))
    table(out/'forecast.csv',metrics)
    table(out/'gaps.csv',gaps)

if __name__=='__main__':
    smoke='--smoke' in sys.argv
    if not smoke:
        locked()
    root,out,reps=(SMOKE,SMOKE,1000) if smoke else (ROOT,OUT,C['repetitions'])
    assert np.isclose(score(np.ones(22)),100) and score(np.zeros(22))==0
    curves=native(root,out,reps)
    forecasts(root,out,curves,reps)
