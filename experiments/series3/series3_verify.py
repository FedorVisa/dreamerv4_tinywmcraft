from dreamerv4.sources import source_file
from experiments.series3.series3_stats import *
from scipy.special import expit
from scipy.stats import rankdata
import csv
def training():
    spec=read(R/'protocol.json')
    assert all(sha(k)==v for k,v in {**spec['sources'],**spec['weights']}.items())
    assert sha(source_file('series3_group.py'))==read(R/'group-amendment.json')['sha']
    assert sha(R/'calibrator.json')==read(R/'native.json')['calibrator']
    assert sha(CACHE/'train.npy')==BASE['raw_cache_sha256']
    frames=[];hist=[];grads=[];recs=[];mismatches=[];peak=0;paired={}
    bins=np.linspace(-1.,1.,201)
    for name,s,file in candidates():
        if not s:continue
        d=file.parent.parent
        histo=np.zeros(200,int)
        old=name in ('A997','A1500')
        n=1500 if name=='A1500' else 1000
        with np.load(d/'main.npz') as z,np.load(OLD/'train'/str(s)/'A/main.npz') as ref:
            np.testing.assert_array_equal(z['keys'][:n],ref['keys'][:n])
            np.testing.assert_array_equal(z['lengths'][:n],ref['lengths'][:n])
            assert len(np.unique(z['keys'][:n],axis=0))==n
            ids=z['ids'][:n]
            if name.startswith('K4'):
                ids0=np.array([list(dict.fromkeys(row))[:4] for row in ref['ids'][:n]])
                np.testing.assert_array_equal(ids,np.repeat(ids0,4,axis=1))
            else:np.testing.assert_array_equal(ids,ref['ids'][:n])
            unique=np.array([len(set(row)) for row in ids])
        if not old:peak=max(peak,read(d/'complete.json')['memory']['jax']['peak_bytes_in_use'])
        for step in range(500,n+1,500):
            root=d/str(step)
            v=read(root/'verified.json')
            assert v['protocol']==sha((OLD if old else R)/'protocol.json') and all(sha(root/k)==h for k,h in v['sha256'].items())
            assert v['actor_steps']==v['value_steps']==step and v['seed']==s
            assert v['frozen']==read(OLD/'train'/str(s)/'A/500/verified.json')['frozen']
            for f in ['policy.npz','value.npz']:
                with np.load(root/f) as z:
                    assert json.loads(str(z['meta']))['completed_steps']==step
                    assert all(np.isfinite(z[k]).all() for k in z.files if k.startswith(('optimizer_','arr_')))
            for row in v.get('gradients',[]):grads.append(dict(method=name,seed=s,**row))
            df=pd.read_csv(root/'updates.csv')
            np.testing.assert_array_equal(df.step,np.arange(step-499,step+1))
            assert np.isfinite(df.select_dtypes('number')).all().all()
            assert int(df.active_transitions.sum())==v['active']
            if step==500:assert abs(df.kl.iloc[0])<1e-6
            np.testing.assert_allclose(df.actor_loss,.5*(df.negative_logp-df.positive_logp)+.3*df.kl,atol=5e-7)
            with np.load(root/'advantages.npz') as z:
                valid=z['valid'];x=z['adv']
                assert x.shape==(500,16,16) and np.isfinite(x).all()
                assert valid[:,:,0].all() and not (valid[:,:,1:]&~valid[:,:,:-1]).any()
                np.testing.assert_array_equal((valid&(x>=0)).sum((1,2)),df.positive_count)
                np.testing.assert_array_equal((valid&(x<0)).sum((1,2)),df.negative_count)
                histo+=np.histogram(x[valid].clip(-1,1),bins)[0]
                if name.startswith('K4'):
                    y,orig,adv,act=z['first'].transpose(1,0,2)
                    np.testing.assert_array_equal(adv,x[:,:,0])
                    q=y.reshape(-1,4).astype(float)
                    loo=np.stack([q[:,i]-np.delete(q,i,axis=1).mean(1) for i in range(4)],1).reshape(500,16)
                    np.testing.assert_allclose(adv,loo if 'LOO' in name else orig,atol=2e-6)
                    np.testing.assert_allclose(((adv>=0)!=(orig>=0)).mean(1),df.flip_first)
                    if step==500:
                        key=(s,name.endswith('CRN'))
                        ref=np.stack([y[0],act[0]])
                        if key in paired:np.testing.assert_allclose(ref,paired[key],atol=2e-5)
                        paired[key]=ref
            df['method']=name;df['seed']=s;df['unique']=unique[step-500:step]
            frames.append(df)
            recs.append(dict(method=name,seed=s,step=step,seconds=v['seconds'],active=v['active'],new=not old))
        hist.append(histo)
    df=pd.concat(frames,ignore_index=True)
    df.to_csv(A/'training.csv',index=False)
    save('train-summary',df[df.step>df.groupby(['method','seed']).step.transform('max')-100].groupby('method').mean(numeric_only=True).reset_index())
    save('group-summary',df[df.method.str.startswith('K4')].groupby('method').mean(numeric_only=True).reset_index())
    save('gradients',pd.DataFrame(grads))
    save('blocks',pd.DataFrame(recs))
    np.savez(A/'hist.npz',bins=bins,hist=np.array(hist).reshape(len(M)-1,5,200).sum(1))
    new=pd.DataFrame(recs).query('new')
    return dict(blocks=len(new),updates=len(new)*500,active=int(new.active.sum()),planned=len(new)*500*256,
        seconds=new.seconds.sum(),peak=peak,max_v_spread=df.raw_v0_range.max(),grad_batches=len(grads))
def calibration():
    rec=read(R/'calibrator.json')
    assert sha(R/'offline.npz')==rec['offline']
    with np.load(R/'offline.npz') as z:
        ids=rec['test']
        x,y,t=z['z'][0,ids].astype(float),z['y'][ids],z['trunc'][ids]
    assert len(set(ids))==50 and sorted(ids+[i for r in rec['folds'] for i in r['streams']])==list(range(250))
    for k,(a,b) in rec['params'].items():
        z=a*x[~t]+b
        p=1/(1+np.exp(-z));u=y[~t]
        ref=rec['holdout'][k]
        pos=rankdata(-p,method='max')[u]
        calc=dict(nll=np.logaddexp(0.,np.where(u,-z,z)).mean(),brier=((u-p)**2).mean(),ratio=p.sum()/u.sum(),
            ap=np.mean(rankdata(pos,method='max')/pos))
        for key,val in calc.items():np.testing.assert_allclose(ref[key],val,atol=1e-10)
    assert rec['ci'][1]>0 and not rec['passed']
    return True
def stats():
    df=pd.read_csv(A/'episodes.csv')
    names=read(A/'native-audit.json')['names']
    rows=pd.read_csv(A/'summary.csv').set_index('method')
    assert len(df)==13800
    for name in M:
        sub=df[df.method==name]
        np.testing.assert_allclose(sub.ret.mean(),rows.loc[name,'ret'])
        np.testing.assert_allclose(np.mean([np.prod(1+100*g[names].mean().values)**(1/22)-1 for _,g in sub.groupby('seed')]),rows.loc[name,'score'])
    # Independent check using explicit sampling with replacement (different RNG).
    rng=np.random.default_rng(45108)
    errs={}
    for _,row in pd.read_csv(A/'effects.csv').query('primary').iterrows():
        a,b=row.method,row.reference
        pair=[df[df.method==k].pivot(index='seed',columns='world',values='ret') for k in (a,b)]
        x=(pair[0]-pair[1]).to_numpy()
        np.testing.assert_allclose(x.mean(),row.ret)
        draws=[]
        for _ in range(100):
            i=rng.integers(5,size=(500,5,1));j=rng.integers(300,size=(500,1,300))
            draws.extend(x[i,j].mean((1,2)))
        q=np.quantile(draws,[.025,.975,.00625,.99375])
        errs[a]=np.abs(q-[row.lo,row.hi,row.adj_lo,row.adj_hi]).max()
        assert errs[a]<.015
    return errs
if __name__=='__main__':
    shutil.copyfile(__file__,R/'source/series3_verify.py')
    result=dict(train=training(),calibration=calibration(),independent_bootstrap_max_abs=stats(),**read(A/'native-audit.json'))
    write('verification',result)
    print(result['train'],result['independent_bootstrap_max_abs'])
