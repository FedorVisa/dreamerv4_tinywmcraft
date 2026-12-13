"""Paired inference over training runs and worlds. No inference from live progress."""
from experiments.series3.series3_common import *
from experiments.sampling.improvements_stats import score
import pandas as pd
import json
A=R/'analysis'
A.mkdir(exist_ok=True)
M=methods()
def write(name,obj):
    file=A/(name+'.json')
    file.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda x:x.tolist()))
def save(name,df):
    df.to_csv(A/(name+'.csv'),index=False)
    df.to_json(A/(name+'.json'),orient='records',indent=1,double_precision=12)
def wave(name,s,b):
    with np.load(R/'real'/f'{name}-{s}'/f'wave-{b}.npz') as f:return dict(f)
def native():
    rows=[];curves={};replays=0;elapsed=0
    for name,s,file in candidates():
        d=R/'real'/f'{name}-{s}'
        info=read(d/'verified.json')
        assert info['sha256']==sha(file) and all(sha(d/k)==v for k,v in info['files'].items())
        replays+=len(info['replayed']);elapsed+=info['seconds']
        for b in range(10):
            z=wave(name,s,b)
            names=z['achievement_names'].tolist()
            l=z['length'];mask=z['active'];t=np.arange(len(mask))[:,None]
            np.testing.assert_array_equal(mask,t<l)
            np.testing.assert_array_equal(z['done'],t==l-1)
            np.testing.assert_array_equal(z['seeds'],WORLDS[b*30:b*30+30])
            assert z['training_seed']==s and z['arm']==name and z['policy_sha256']==sha(file)
            assert all(np.isfinite(v).all() for v in z.values() if v.dtype.kind=='f')
            assert not z['reward'][~mask].any() and np.all(l<10000)
            ach=z['achievements'].astype(int)
            np.testing.assert_array_equal(ach,z['first']>0)
            for i in np.flatnonzero(ach[:,names.index('make_iron_pickaxe')]|ach[:,names.index('collect_diamond')]):
                assert z['seeds'][i] in info['replayed']
            for k,post in [('health','post_health'),('energy','post_energy'),('asleep','post_sleep')]:
                np.testing.assert_array_equal(z[k][1:][mask[1:]],z[post][:-1][mask[1:]])
            r=z['reward'].astype(float);ret=r.sum(0)
            np.testing.assert_allclose(ret,z['episode_return'])
            health=ret-ach.sum(1)
            np.testing.assert_allclose(health,.1*(z['post_health'][l-1,np.arange(30)].astype(float)-z['health'][0]),atol=2e-5)
            wake=ach[:,names.index('wake_up')]
            sleep=(z['action']==6)&mask
            row=dict(method=name,seed=s,world=z['seeds'],ret=ret,length=l,r32=r[:32].sum(0),r64=r[:64].sum(0),
                r128=r[:128].sum(0),tail64=r[64:].sum(0),without=ret-wake,other=ach.sum(1)-wake,health=health,
                sleep_p=(z['sleep_probability']*mask).sum(0)/l,sleep_rate=sleep.sum(0)/l,sleep_any=sleep.any(0).astype(int),
                entries=z['entered'].sum(0),wakes=z['woke'].sum(0),sleep_steps=(z['asleep']&mask).sum(0),
                **dict(zip(names,ach.T)),**{f't_{k}':v for k,v in zip(names,z['first'].T)})
            rows.append(pd.DataFrame(row))
            curves.setdefault(name,[]).append(np.pad(r[:1024],((0,max(0,1024-len(r))),(0,0))).cumsum(0))
    df=pd.concat(rows,ignore_index=True)
    assert len(df)==read(R/'evaluated.json')['episodes'] and not df.duplicated(['method','seed','world']).any()
    assert df.groupby(['method','seed']).size().eq(300).all()
    save('episodes',df)
    pd.DataFrame({k:np.hstack(v).mean(1) for k,v in curves.items()}).to_csv(A/'curves.csv',index=False)
    write('native-audit',dict(replays=replays,seconds=elapsed,steps=int(df.length.sum()),episodes=len(df),max_length=int(df.length.max()),names=names))
    return df,names
def bootstrap(df,names):
    fields=[k for k in df.columns[3:] if not k.startswith('t_')]
    cols=fields+['score']
    X=[]
    for a in M:
        sub=df[df.method==a]
        x=sub[fields].to_numpy(float).reshape(-1,300,len(fields))
        X.append(np.broadcast_to(x,(5,300,len(fields))))
    X=np.stack(X)
    assert fields[-22:]==names
    def add(x):return np.concatenate([x,score(x[...,-22:])[...,None]],axis=-1)
    point=add(X.mean(2))
    draws=np.empty((50000,len(M),len(cols)))
    rng=np.random.default_rng(321612)
    mat=X.transpose(2,0,1,3).reshape(300,-1)
    for i in range(0,50000,500):
        w=rng.multinomial(300,np.full(300,1/300),size=500)/300
        s=rng.multinomial(5,np.full(5,.2),size=500)/5
        raw=add((w@mat).reshape(500,len(M),5,-1))
        draws[i:i+500]=(raw*s[:,None,:,None]).sum(2)
        if i==0:
            for j in [0,5,11]:
                x=np.repeat(X,(w[j]*300).round().astype(int),axis=2)
                np.testing.assert_allclose(np.repeat(add(x.mean(2)),(s[j]*5).round().astype(int),axis=1).mean(1),draws[j],atol=1e-10)
    primary=PRIMARY+([['CAL997','A997']] if 'CAL997' in M else [])
    pairs=primary+[[a,b] for a in M for b in ('BC','A997','A-sync') if a!=b and a!='BC']+[
        ['K4-Control-CRN','K4-Control'],['K4-LOO-CRN','K4-Control-CRN']]
    pairs=list(dict.fromkeys(tuple(x) for x in pairs))
    rows=[];by=[];compact=[];intervals=[];effects=[]
    def record(a,b,pts,arr,primary=False):
        delta=pts.mean(0)
        low,high=np.quantile(arr,[.025,.975],axis=0)
        for k,d,l,h in zip(cols,delta,low,high):
            intervals.append(dict(method=a,reference=b,metric=k,estimate=d,lo=l,hi=h))
        row=dict(method=a,reference=b,ret=delta[0],lo=low[0],hi=high[0],score=delta[-1],score_lo=low[-1],score_hi=high[-1])
        if b:
            row.update(primary=primary,positive=int((pts[:,0]>0).sum()),**{str(seed):v for seed,v in zip(SEEDS,pts[:,0])})
            if primary:
                row['adj_lo'],row['adj_hi']=np.quantile(arr[:,0],[.025/len(PRIMARY_USED),1-.025/len(PRIMARY_USED)])
            effects.append(row)
        else:
            row.update(dict(zip(cols,delta)))
            row['pooled_score']=score(point[M.index(a),:,-23:-1].mean(0))
            rows.append(row)
    PRIMARY_USED=primary
    for i,a in enumerate(M):
        record(a,'',point[i],draws[:,i])
        for j,s in enumerate([0] if a=='BC' else SEEDS):
            by.append(dict(method=a,seed=s,**dict(zip(cols,point[i,j])),delta_BC=point[i,j,0]-point[0,j,0],delta_A997=point[i,j,0]-point[1,j,0]))
        r=rows[-1]
        compact.append(dict(Method=a,Return=r['ret'],ΔBC=r['ret']-rows[0]['ret'],ΔA997=r['ret']-point[1,:,0].mean(),Score=r['score'],
            **{k:100*r[f] for k,f in zip(['Wood','Table','Wood pickaxe','Stone','Stone pickaxe','Iron','Diamond','Wake up'],
                ['collect_wood','place_table','make_wood_pickaxe','collect_stone','make_stone_pickaxe','collect_iron','collect_diamond','wake_up'])}))
    for a,b in pairs:
        i,j=M.index(a),M.index(b)
        record(a,b,point[i]-point[j],draws[:,i]-draws[:,j],[a,b] in primary)
    i,j,k,l=[M.index(a) for a in ['K4-LOO-CRN','K4-Control-CRN','K4-LOO','K4-Control']]
    record('CRN × LOO','interaction',point[i]-point[j]-point[k]+point[l],draws[:,i]-draws[:,j]-draws[:,k]+draws[:,l])
    for name,records in [('summary',rows),('by-seed',by),('compact',compact),('effects',effects),('intervals',intervals)]:save(name,pd.DataFrame(records))
    print(pd.DataFrame(compact).round(3))
    print(pd.DataFrame(effects).head(len(primary)))
if __name__=='__main__':
    shutil.copyfile(__file__,R/'source/series3_stats.py')
    bootstrap(*native())
