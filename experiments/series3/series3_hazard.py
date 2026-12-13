"""Observed-path, open-loop and free generation hazards. No parameter tuning."""
from experiments.series3.series3_stats import *
from experiments.series3.series3_calibration import metrics,H,expit
D=R/'probe'
cal=read(R/'calibrator.json')
ab=cal['ab']
curves={};rates=[];horizons=[];pred=[];probes=[]
def evaluate(tag,mode,y,z,group='all'):
    if not len(y):return
    for name,p in [('original',expit(z)),('bias',expit(ab[0]*z+ab[1])),('constant',np.full(len(y),cal['prior']))]:
        result=metrics(y,p)
        if name!='constant':
            logits=z if name=='original' else ab[0]*z+ab[1]
            result['nll_clipped']=result['nll']
            result['nll']=np.logaddexp(0.,np.where(y,-logits,logits)).mean()
        key='|'.join([tag,mode,group,name])
        curves[key]={k:result.pop(k) for k in ('curve','pr')}
        rates.append(dict(method=tag,mode=mode,group=group,transform=name,**result))
def horizon(tag,mode,y,x,u,live=None):
    if live is None:live=np.ones_like(y)
    for name,(a,b) in [('original',(1,0)),('bias',ab),('constant',(0,np.log(cal['prior']/(1-cal['prior']))))]:
        p=expit(a*x+b)
        for h in H:
            ix=live[:,:h]
            prob=1-np.prod(np.where(ix,1-p[:,:h],1.),axis=1)
            event=(y[:,:h]&ix).any(1)
            sample=((u[:,:h]<p[:,:h])&ix).any(1)
            eligible=(ix.sum(1)==h)|event
            if not eligible.any():continue
            horizons.append(dict(method=tag,mode=mode,transform=name,h=h,n=int(eligible.sum()),actual=event[eligible].mean(),
                soft=prob[eligible].mean(),sample=sample[eligible].mean(),brier=((event[eligible]-prob[eligible])**2).mean()))
def offline():
    with np.load(R/'offline.npz') as z:
        ids=cal['test']
        x,y,t=z['z'][0,ids].astype(float),z['y'][ids],z['trunc'][ids]
    evaluate('offline','observed',y[~t],x[~t])
    # Starts every 8 transitions; reject censoring at cuts; keep observed deaths, never step across a boundary.
    def windows(q):return np.lib.stride_tricks.sliding_window_view(q,128,axis=1)[:,::8].reshape(-1,128)
    x,y,t=map(windows,(x,y,t))
    live=np.c_[np.ones(len(y),bool),~np.maximum.accumulate((y|t)[:,:-1],axis=1)]&~t
    horizon('offline','observed',y,x,np.random.default_rng(92).random(x.shape),live)
def probe(a,s):
    with np.load(D/f'{a}-{s}.npz') as f:z=dict(f)
    for h in (8,16):
        live=z['active'][:,:h];d=z['done'][:,:h]
        assert np.array_equal(live[:,1:],live[:,:-1]&~d[:,:-1])
        def avg(k):return z[k][:,:h][live].mean()
        probes.append(dict(method=a,seed=s,h=h,ret=z['reward'][:,:h].sum(1).mean(),entropy=avg('entropy'),
            kl=avg('kl'),sleep=avg('sleep'),sleep_action=(z['act'][:,:h][live]==6).mean(),done=d.any(1).mean(),
            hazard=avg('hazard'),v0=z['v'][:,0].mean() if s else None,v=avg('v') if s else None))
def run(a):
    rows=[];zs=[];us=[];op=[];ou=[];ys=[];rs=[];ls=[]
    for s in ([0] if a=='BC' else SEEDS):
        probe(a,s)
        ys0=[];rs0=[];ls0=[];raw0=[]
        for i in range(10):
            z=wave(a,s,i);mask=z['active']
            def select(k):return z[k][mask]
            rows.append(pd.DataFrame(dict(y=select('done'),x=select('raw_done_logit').astype(float),health=select('health')<=2,
                energy=select('energy')<=2,hunger=select('food')<=2,thirst=select('drink')<=2,sleep=select('asleep'),danger=select('danger'))))
            def prefix(k):
                x=z[k][:128].T
                return np.pad(x,((0,0),(0,128-x.shape[1])))
            ys0.append(prefix('done'));rs0.append(prefix('reward'));ls0.append(prefix('active'));raw0.append(prefix('raw_done_logit'))
        y,r,l,raw=map(np.concatenate,(ys0,rs0,ls0,raw0))
        ys.append(y);rs.append(r);ls.append(l);zs.append(raw.astype(float))
        with np.load(D/'paths'/f'closed-{a}-{s}.npz') as f:
            x=f['z'].astype(float);u=f['u'];us.append(u)
            d=u<expit(x)
            on=np.c_[np.ones(300,bool),~np.maximum.accumulate(d[:,:-1],axis=1)]
            for h in H:
                def ret(v,g):return (v[:,:h]*g**np.arange(h)).sum(1).mean()
                q=f['reward']*on
                pred.append(dict(method=a,seed=s,h=h,wm=ret(q,1),env=ret(r,1),wm997=ret(q,.997),env997=ret(r,.997),
                    wm_gamma=ret(q,gamma(a)),env_gamma=ret(r,gamma(a)),v0=f['v'][:,0].mean() if s else None,
                    first_mismatch=int(f['first_mismatch'].sum())))
            if s==0 or s==SEEDS[0]:closed=[]
            closed.append(x)
        if a in ['BC','A997']:
            with np.load(D/'paths'/f'open-{a}-{s}.npz') as f:
                op.append(f['z'].astype(float));ou.append(f['u'])
    df=pd.concat(rows)
    evaluate(a,'real',df.y.values,df.x.values)
    for key in ['health','energy','hunger','thirst','sleep','danger']:
        sub=df[df[key]]
        evaluate(a,'real',sub.y.values,sub.x.values,key)
    y,l,x,u,c=map(np.concatenate,(ys,ls,zs,us,closed))
    horizon(a,'real',y,x,u,l)
    horizon(a,'closed',y,c,u)
    # Here target is another policy path on the same reset seed, not a label for the generated state.
    evaluate(a,'closed_paired_proxy',y[l],c[l])
    if op:
        o=np.concatenate(op)
        horizon(a,'open',y,o,np.concatenate(ou),l)
        evaluate(a,'open',y[l],o[l])
if __name__=='__main__':
    shutil.copyfile(__file__,R/'source/series3_hazard.py')
    offline()
    for a in M:run(a)
    for name,data in [('hazard',rates),('survival',horizons),('model',pred),('fixed',probes)]:save(name,pd.DataFrame(data))
    write('calibration-curves',curves)
    print(pd.DataFrame(horizons).query("method=='A997' and transform=='original' and h==128"))
    print(pd.DataFrame(pred).query('h==128').groupby('method')[['wm','env','first_mismatch']].mean())
