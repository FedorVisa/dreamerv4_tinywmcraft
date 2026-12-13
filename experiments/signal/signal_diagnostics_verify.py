"""Audit without importing statistical estimators. Read every block, recompute central estimates."""
from experiments.signal.signal_diagnostics_common import *
import pandas as pd
import itertools,shutil
D=R/'analysis'
def metric(name,**where):
    df=pd.read_csv(D/(name+'.csv'))
    for k,v in where.items():df=df[df[k]==v]
    assert df.metric.is_unique and len(df)>0
    return dict(zip(df.metric,df['mean']))
def test(x,y):
    np.testing.assert_allclose(x,y,atol=2e-6,rtol=1e-6)
def val(z,k,h,boot=False):
    a=z[k+'_active'];r=z[k+'_reward'];d=z[k+'_done']
    assert np.all(a[...,0]) and np.array_equal(a[...,1:],a[...,:-1]&~d[...,:-1]) and not r[~a].any()
    u=z[k+'_v'][...,h].astype(float) if boot else np.zeros(r.shape[:-1])
    for t in reversed(range(h)):u=np.where(a[...,t],r[...,t]+.997*np.where(d[...,t],0,u),0)
    return u
def compare():
    total=len(read(R/'contexts.json')['rows'])
    counts=dict(actions=[0,0],policies=[0,0],sleep=0,terminal=[0,0],extra=[0,0])
    for tag in ['BC','C']:
        data=[]
        for i,p in enumerate(sorted((R/'actions').glob(tag+'-*.npz'))):
            with np.load(p) as f:z=dict(f)
            n=min(4,(total if tag=='BC' else 256)-4*i)
            for j,k in enumerate(['e','w']):counts['actions'][j]+=int(z[k+'_active'][:n].sum())
            if i>=64:continue
            u,v=[val(z,k,16).mean(-1) for k in ['w','e']]
            for ix,(x,y) in enumerate(zip(u,v)):
                acc=[]
                for l,r in itertools.combinations(range(4),2):
                    a,b=x[l]-x[r],y[l]-y[r]
                    acc.append(.5 if min(abs(a),abs(b))<=1e-6 else int(a*b>0))
                p=z['subset'][ix].astype(float)
                pair=lambda a,b:np.mean([.5 if min(abs(j),abs(k))<=1e-6 else float(j*k>0) for j,k in zip(a,b)])
                dy=y-np.average(y,weights=p)
                out=[np.mean(acc),pair(x-np.average(x,weights=p),dy),y.max()-y[x>=x.max()-1e-6].mean()]
                if tag=='C':
                    # Forward expansion of G_lambda as weighted n-step returns.
                    rt=np.zeros((4,8))
                    for t in range(1,17):
                        rt+=val(z,'w',t,True)[ix]*(.95**(t-1))*(.05 if t<16 else 1.)
                    out.append(pair((rt-z['w_v'][ix,...,0]).mean(-1),dy))
                data.append(out)
        ref=metric('ranking',tag=tag,h=16,mode='closed',group='all')
        test(np.mean(data,0),[ref[k] for k in ['accuracy','sign','regret']+(['pmpo'] if tag=='C' else [])])
    for tag in ['B','C','B_sleep_C','C_sleep_B']:
        data=[]
        for s in SEEDS:
            series=[]
            for i in range(10):
                with np.load(R/'sleep'/f'{tag}-{s}-{i}.npz') as f:z=dict(f)
                m=z['active'];counts['sleep']+=int(m.sum())
                assert (z['done'].sum(0)==1).all()
                test(z['prob'],z['expected'])
                bits=z['ach'][m.sum(0)-1,np.arange(30)]
                raw=z['reward'].astype(float).sum(0)
                test(raw,bits.sum(1)+.1*(z['health'][m.sum(0)-1,np.arange(30)]-9))
                series.append(np.column_stack([raw,bits]))
            u=np.concatenate(series).mean(0)
            data.append([u[0],np.prod(1+100*u[1:])**(1/22)-1,*u[1:]])
        ref=metric('sleep',tag=tag)
        test(np.mean(data,0),[ref[k] for k in ['ret','score']+list(ACH)])
    df=pd.read_csv(D/'policies.csv')
    for tag in ['BC']+ARMS:
        data=[]
        for s in SEEDS if tag!='BC' else [0]:
            for i in range(24):
                with np.load(R/'policies'/f'{tag}-{s}-{i:03}.npz') as f:z=dict(f)
                for j,k in enumerate(['e','w']):counts['policies'][j]+=int(z[k+'_active'].sum())
                data.append(np.stack([val(z,'w',64),val(z,'e',64),val(z,'w',128,True),val(z,'e',128,True),z['w_v'][...,0]],-1).mean(1))
        w,e,b,c,v=np.concatenate(data).T
        if tag=='BC':base=(w-e).mean()
        ref=metric('policies',tag=tag,mode='gap',h=64)
        test((w-e).mean()-base,ref['derror'])
        if tag!='BC':
            for mode,y in [('V-W',b),('V-E',c)]:
                ref=metric('policies',tag=tag,mode=mode,target='boot',h=128,group='all')
                test([1-(v-y).var()/y.var(),(v-y).mean(),np.corrcoef(v,y)[0,1]],[ref[k] for k in ['ev','bias','pearson']])
    for p in (R/'terminal').glob('*.npz'):
        with np.load(p) as z:
            assert z['done'].sum()==32
            counts['terminal'][int(p.stem[-1])]+=int(z['active'].sum())
    for p in (R/'extra').glob('*.npz'):
        with np.load(p) as z:
            ix=np.arange(4)+4*int(p.stem);m=(ix<256)|((ix>=total-64)&(ix<total))
            for j in range(2):
                for tag in ['alt','sleep']:
                    counts['extra'][j]+=int(z[f'{tag}_{j}_active'][m].sum())
    return counts
def main():
    check()
    before=read(R/'protocol.json')
    assert before['craftax']==sha(game_logic.__file__) and before['old']==sha(OLD/'protocol.json')
    counts=compare()
    after=weights()
    assert after==before['weights']==read(R/'inputs.json')['weights']
    src=R/'source';src.mkdir(exist_ok=True)
    for p in Path(__file__).parent.glob('signal_diagnostics_*.py'):
        q=src/p.name
        if not q.exists():shutil.copyfile(p,q)
        else:assert sha(p)==sha(q)
    files={str(f.relative_to(R)):sha(f) for f in R.rglob('*.npz')}
    dump(D/'files.json',files)
    prefix=pd.read_csv(D/'prefix.csv').groupby('wm')[['common','diff','censored','steps']].sum()
    dump(D/'verification.json',dict(checkpoints=len(after),protocol=sha(R/'protocol.json'),counts=counts,files=len(files),
         prefix=prefix.to_dict('index'),source={p.name:sha(p) for p in src.glob('*.py')},
         tests='all weights and native inputs, H16 pair/sign/regret and lambda expansion, four sleep reward identities/score/22 rates, H64 gaps, H128 boot EV/bias/r, terminal completion'))
if __name__=='__main__':main()
