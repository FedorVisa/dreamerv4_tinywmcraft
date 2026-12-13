"""Crossed paired bootstrap. MC replicates, actions and checkpoints remain inside clusters."""
from pathlib import Path
import numpy as np, pandas as pd, json,sys
from scipy.stats import rankdata
from functools import lru_cache
from experiments.signal.signal_diagnostics_metrics import *
from experiments.sampling.improvements_stats import score
from experiments.sampling.improvements_audit import ROOT as OLD,read,SEEDS
R=Path('runs/imagination-signal-diagnostics-20261212-v1')
D=R/'analysis';D.mkdir(exist_ok=True)
ARMS=['A500','A','A1500','B','C','D','B1500']
TAGS=['B','C','B_sleep_C','C_sleep_B']
ACH=read(OLD/'analysis/results.json')['names']
W=ACH.index('wake_up')
rows=np.array(read(R/'contexts.json')['rows'])
rep=5000
records=[]
@lru_cache(maxsize=12)
def samples(n,m):
    rng=np.random.default_rng(819201)
    w=rng.multinomial(n,np.full(n,1/n),size=rep)/n
    s=rng.multinomial(m,np.full(m,1/m),size=rep)/m
    return np.vstack([np.ones(n)/n,w]),np.vstack([np.ones(m)/m,s])
def avg(x):
    x=np.asarray(x,float)
    if x.ndim==1:x=x[None]
    m,n=x.shape[:2]
    w,s=samples(n,m)
    out=(w@x.swapaxes(0,1).reshape(n,-1)).reshape(rep+1,m,-1)
    return (out*s[:,:,None]).sum(1).reshape((rep+1,)+x.shape[2:])
def div(x,y):
    return np.divide(x,y,out=np.full_like(x,np.nan,dtype=float),where=np.abs(y)>1e-12)
def put(tag,h,group,n,data,**extra):
    for k,a in data.items():
        a=np.array(a)
        assert a.shape==(rep+1,), (tag,k,a.shape)
        good=a[1:][np.isfinite(a[1:])]
        ci=np.quantile(good,[.025,.975]) if len(good)>=rep*.8 and n>=2 else [np.nan]*2
        records.append(dict(tag=tag,h=h,group=group,n=n,metric=k,mean=a[0],lo=ci[0],hi=ci[1],valid=len(good),**extra))
def write(name):
    df=pd.DataFrame(records)
    df.to_csv(D/(name+'.csv'),index=False)
    print(name,len(df));records.clear()
def collect(folder,tag,n,limit=None):
    data=[]
    for i in range(n):
        with np.load(R/folder/f'{tag}-{i:03}.npz') as z:data.append(dict(z))
    return {k:np.concatenate([z[k] for z in data])[:limit] for k in data[0] if k!='seconds'}
def moments(x,y):
    return np.stack([x,y,x*x,y*y,x*y],-1)
def corr(a):
    x,y,u,v,p=a.T
    return div(p-x*y,np.sqrt(np.maximum(0,(u-x*x)*(v-y*y))))
def stages(r):
    return dict(all=np.ones(len(r),bool),empty=r[:,2]==0,wood=r[:,2]==1,pick=r[:,2]==2,stone=r[:,2]==3,
        asleep=r[:,4]==1,eligible=(r[:,4]==0)&(r[:,3]<9),low=(r[:,4]==0)&(r[:,3]<=5),mid=(r[:,4]==0)&(r[:,3]>=6)&(r[:,3]<9))
def rankcalc(x,y,p,adv=None):
    # [state,action,draw]
    X=x.mean(-1);Y=y.mean(-1)
    dx,dy=pairs(X),pairs(Y)
    ax,ay=centered(X,p),centered(Y,p)
    sel=weights_max(X); oracle=weights_max(Y)
    single=x.transpose(0,2,1)
    single_sign=agree(centered(single,p[:,None]),ay[:,None]).mean((1,2))
    single_pair=agree(pairs(single),dy[:,None]).mean((1,2))
    cross=0.; repeat=0.
    for a,b in [(slice(0,4),slice(4,8)),(slice(4,8),slice(0,4))]:
        l=y[:,:,a].mean(-1);r=y[:,:,b].mean(-1)
        cross+=((weights_max(l)-sel)*r).sum(1)/2
        repeat+=agree(pairs(l),pairs(r)).mean(1)/2
    acc=agree(dx,dy).mean(1);sig=agree(ax,ay).mean(1)
    truth=(np.abs(dy)>1e-6)
    rx=rankdata(np.round(X,6),axis=1)-2.5;ry=rankdata(np.round(Y,6),axis=1)-2.5
    rho=div((rx*ry).sum(1),np.linalg.norm(rx,axis=1)*np.linalg.norm(ry,axis=1))
    out=dict(accuracy=acc,sign=sig,top1=(sel*oracle).sum(1),tie=(~truth).mean(1),
        wm_tie=(np.abs(dx)<=1e-6).mean(1),distinct=truth.any(1),regret=Y.max(1)-(Y*sel).sum(1),
        cross=cross,gain=((sel-p/p.sum(1,keepdims=True))*Y).sum(1),pair_mae=np.abs(dx-dy).mean(1),
        wm=X.mean(1),env=Y.mean(1),bias=(X-Y).mean(1),acc05=agree(dx,dy,.05).mean(1),
        sign05=agree(ax,ay,.05).mean(1),single_pair=single_pair,single_sign=single_sign,
        extra_pair=acc-single_pair,extra_sign=sig-single_sign,env_half=repeat,
        sign_tie=(np.abs(ay)<=1e-6).mean(1),mass=p.sum(1),
        single_regret=Y.max(1)-(weights_max(single)*Y[:,None]).sum(-1).mean(1))
    if adv is not None:
        out.update(pmpo=agree(adv.mean(-1),ay).mean(1),pmpo1=agree(adv,ay[...,None]).mean((1,2)),
            positive=(adv>=0).mean((1,2)),mc_vs_pmpo=agree(adv.mean(-1),ax).mean(1))
        out['pmpo_gain']=out['pmpo']-out['pmpo1']
    return out,dict(strict=(agree(dx,dy)*truth,truth),rho=(np.nan_to_num(rho)[:,None],np.isfinite(rho)[:,None]),
        strict_sign=(agree(ax,ay)*(np.abs(ay)>1e-6),np.abs(ay)>1e-6)),X,Y
def ranking():
    for tag in ['BC','C']:
        N=len(rows) if tag=='BC' else 256
        z=collect('actions',tag,(N+3)//4,N)
        main=rows[:256]
        groups={k:np.pad(v,(0,N-256)) for k,v in stages(main).items()}
        if tag=='BC':
            cut=256+read(R/'contexts.json')['counts'][1]
            groups.update(late=(np.arange(N)>=256)&(np.arange(N)<cut),sleep_extra=np.arange(N)>=cut)
            for k,mask in stages(rows).items():
                if k in ['low','mid','stone']:groups['extra_'+k]=(np.arange(N)>= (256 if k=='stone' else cut))&mask
        qs={}
        result={}
        for h in [4,8,16,32,64]:
            def mc(k,g=G):
                r=z[k+'_reward'];d=z[k+'_done']
                if k=='o':d=d|z['e_done']
                return returns(r,d,h,g)
            y=mc('e');x=mc('w')
            adv=advantage(z['w_reward'],z['w_done'],z['w_v'],h) if tag=='C' else None
            for k in ['w','e']:
                qs[k+str(h)]=mc(k).mean(-1);qs[k+'raw'+str(h)]=mc(k,1).mean(-1)
            if adv is not None:qs['adv'+str(h)]=adv
            for kind,u in [('closed',x)]+([('open',mc('o'))] if tag=='BC' else []):
                out,rat,X,Y=rankcalc(u,y,z['subset'],adv)
                if kind=='closed':
                    result[h]=out
                    out.update(raw_wm=mc('w',1).mean((1,2)),raw_env=mc('e',1).mean((1,2)))
                for group,mask in groups.items():
                    if not mask.any() or (kind=='open' and group!='all'):continue
                    assert len(np.unique(rows[:N][mask,0]))==mask.sum()
                    data={k:avg(a[mask]) for k,a in out.items()}
                    data.update({k:div(avg(a[mask].sum(1)),avg(b[mask].sum(1))) for k,(a,b) in rat.items()})
                    data['pearson']=corr(avg(moments(X,Y)[mask].mean(1)[None]))
                    data['within_r']=corr(avg(moments(X-X.mean(1,keepdims=True),Y-Y.mean(1,keepdims=True))[mask].mean(1)[None]))
                    put(tag,h,group,mask.sum(),data,mode=kind)
                if kind=='open':continue
                a=z['order'][:256];p=z['subset'][:256]
                xx=X[:256];yy=Y[:256]
                i,j=np.triu_indices(4,1)
                for name,ids in dict(move=[1,2,3,4],interact=[5],sleep=[6],place=[7,8,9,10],craft=range(11,17),noop=[0]).items():
                    mask=np.isin(a,list(ids));pm=mask[:,i]|mask[:,j]
                    if not mask.any():continue
                    ratio=lambda u,m:div(avg((u*m).sum(1)),avg(m.sum(1)))
                    data=dict(accuracy=ratio(agree(pairs(xx),pairs(yy)),pm),tie=ratio(abs(pairs(yy))<1e-6,pm),
                        sign=ratio(agree(centered(xx,p),centered(yy,p)),mask),bias=ratio(xx-yy,mask))
                    if adv is not None:data['pmpo']=ratio(agree(adv[:256].mean(-1),centered(yy,p)),mask)
                    put(tag,h,name,mask.any(1).sum(),data,mode='type',actions=int(mask.sum()))
        for h,o in result.items():
            put(tag,h,'all',256,{k:avg((o[k]-result[16][k])[:256]) for k in ['accuracy','sign','strict_sign'] if k in o},mode='minus16')
        np.savez(D/f'Q-{tag}.npz',**qs,probs=z['probs'],order=z['order'],rows=rows[:N])
    write('ranking')

def sleep():
    episode=[]; all_data={}; paired={}
    for tag in TAGS:
        blocks=[]
        for s in SEEDS:
            for i in range(10):
                with np.load(R/'sleep'/f'{tag}-{s}-{i}.npz') as f:z=dict(f)
                m=z['active'];L=m.sum(0); bits=z['ach']&m[...,None]
                entry=~z['asleep']&z['post']&m
                wake=z['asleep']&~z['post']&m
                attack=wake&z['attack'];natural=wake&~attack
                death=z['done']&(z['health']<=0)&(z['asleep']|z['post'])
                first=np.where(entry.any(0),entry.argmax(0)+1,0)
                reward=z['reward'].astype(float);ach=bits.any(0)
                np.testing.assert_array_equal(entry.sum(0),wake.sum(0)+(z['post']&z['done']).sum(0))
                wake_bit=bits[:,:,W]
                wakenow=wake_bit&~np.vstack([np.zeros((1,30),bool),wake_bit[:-1]])
                np.testing.assert_array_equal((wakenow&(natural|attack)).sum(0),ach[:,W])
                early=reward[:64].sum(0)-wake_bit[:64].any(0)
                data=dict(ret=reward.sum(0),without=reward.sum(0)-ach[:,W],early=early,tail=reward.sum(0)-ach[:,W]-early,
                    length=L,commands=((z['action']==6)&m).sum(0),ignored=((z['action']==6)&m&z['asleep']).sum(0),
                    entries=entry.sum(0),has_sleep=entry.any(0),first_total=first,
                    duration=(z['post']&m).sum(0),wakes=wake.sum(0),before_total=(entry*z['energy']).sum(0),
                    after_total=(wake*z['after']).sum(0),natural=natural.any(0),attack=attack.any(0),death=death.any(0),
                    natural_count=natural.sum(0),attack_count=attack.sum(0),attack_bit=(wakenow&attack).any(0),
                    natural_bit=(wakenow&natural).any(0),repeat=(entry&wake_bit).any(0),
                    health_return=reward.sum(0)-ach.sum(1),other_ach=ach.sum(1)-ach[:,W],
                    sleep_prob=(z['prob']*m).sum(0)/L)
                data.update(dict(zip(ACH,ach.T)))
                if tag in ['B','C']:
                    with np.load(OLD/'real'/f'{tag}-{s}'/f'wave-{i}.npz') as f:
                        data['original_delta']=reward.sum(0)-f['reward'].astype(float).sum(0)
                        a=f['action'];n=max(len(a),len(m))
                        data['same_trace']=(L==f['length'])&np.all(np.pad(a,((0,n-len(a)),(0,0)))==np.pad(z['action'],((0,n-len(m)),(0,0))),axis=0)
                df=pd.DataFrame(data,dtype=float);blocks.append(df)
                episode.append(df.assign(tag=tag,seed=s,world=np.arange(30)+958000+i*30))
        df=pd.concat(blocks)
        x=df.to_numpy().reshape(5,300,-1)
        vals=dict(zip(df.columns,avg(x).T))
        w,ss=samples(300,5)
        ach=df[ACH].to_numpy().reshape(5,300,22)
        vals['score']=(score((w@ach.transpose(1,0,2).reshape(300,-1)).reshape(rep+1,5,22))*ss).sum(1)
        for k,f,g in [('first','first_total','has_sleep'),('before','before_total','entries'),('after','after_total','wakes'),
                      ('duration_entry','duration','entries'),('repeat_cond','repeat','wake_up'),('attack_share','attack_count','wakes')]:
            vals[k]=div(vals[f],vals[g])
        all_data[tag]=vals
        put(tag,0,'episode',300,vals)
    for a,b in [('C','B'),('B_sleep_C','B'),('C_sleep_B','C'),('B_sleep_C','C'),('C_sleep_B','B'),('B_sleep_C','C_sleep_B')]:
        u,v=all_data[a],all_data[b]
        put(a+'-'+b,0,'contrast',300,{k:u[k]-v[k] for k in u.keys()&v.keys()})
    b,c,x,y=[all_data[a] for a in TAGS]
    for label,sign in [('donor',1),('base',-1)]:
        put(label,0,'contrast',300,{k:((c[k]-b[k])+sign*(x[k]-y[k]))/2 for k in x})
    pd.concat(episode).to_csv(D/'sleep-episodes.csv',index=False)
    write('sleep')
def calibration(tag,h,group,x,y,mode,kind):
    # [seed,start,draw], paired draw residuals for WM-ENV.
    a=x.mean(-1);b=y.mean(-1);e=a-b
    nz=(x-y).var(-1,ddof=1)/x.shape[-1]
    raw=np.stack([a,b,a*a,b*b,a*b,np.abs(e),e**2,nz,y.var(-1,ddof=1),x.var(-1,ddof=1)],-1)
    vals=avg(raw)
    p,t,pp,tt,pt,mae,mse,noise,sd,sp=vals.T
    ve=mse-(p-t)**2;vy=tt-t*t
    data=dict(pred=p,target=t,bias=p-t,mae=mae,rmse=np.sqrt(mse),ev=1-div(ve,vy),pearson=corr(vals[:,:5]),
              mc_sd=np.sqrt(sd),pred_sd=np.sqrt(sp),mc_se=np.sqrt(noise),adjusted_mse=mse-noise)
    put(tag,h,group,a.shape[1],data,mode=mode,target=kind)
def policies():
    delta={}; raw=[]; cal=[]
    for tag in ['BC']+ARMS:
        seeds=SEEDS if tag!='BC' else [0]
        paths=[collect('policies',f'{tag}-{s}',24) for s in seeds]
        z={k:np.stack([f[k] for f in paths]) for k in paths[0]}
        v=z['w_v'][...,:1].astype(float)
        np.testing.assert_allclose(v,v.mean(2,keepdims=True)+np.zeros_like(v),atol=1e-5)
        if tag!='BC':
            for h in [16,32,64,128]:
                for kind in ['trunc','boot']:
                    def mc(k):
                        return returns(z[k+'reward'],z[k+'done'],h,boot=z[k+'v'] if kind=='boot' else None)
                    e=mc('e_');w=mc('w_');p=np.broadcast_to(v[...,0],w.shape)
                    for name,u in stages(rows[:192]).items():
                        if not u.any():continue
                        for mode,x,y in [('V-W',p,w),('W-E',w,e),('V-E',p,e)]:
                            calibration(tag,h,name,x[:,u],y[:,u],mode,kind)
                    rank=np.argsort(np.argsort(p[:,:,0],axis=1),axis=1)//48
                    for q in range(4):
                        # Fixed strata per critic, retain common world weights even for differing ranks.
                        den=avg((rank==q).astype(float))
                        vals={k:div(avg((rank==q)*a.mean(-1)),den) for k,a in [('V',p),('W',w),('E',e)]}
                        put(tag,h,'Q'+str(q+1),192,vals,mode='cal',target=kind)
                    for j,s in enumerate(seeds):
                        cal.append(dict(tag=tag,seed=s,h=h,target=kind,V=p[j].mean(),W=w[j].mean(),E=e[j].mean(),
                           ev_w=1-(p[j]-w[j]).mean(1).var()/w[j].mean(1).var(),ev_e=1-(p[j]-e[j]).mean(1).var()/e[j].mean(1).var()))
        for h in [8,16,32,64]:
            data={};rates={}
            for k in ['w','e']:
                sub=lambda name:z[k+'_'+name][...,:h]
                r=sub('reward');a=sub('action');m=sub('active');d=sub('done')
                data[k]=returns(r,d,h).mean(-1)
                data[k+'_raw']=returns(r,d,h,1).mean(-1)
                data[k+'_terminal']=d.any(-1).mean(-1)
                for name in ['kl','sleep','entropy']:
                    data[k+'_'+name]=((sub(name)*m).sum(-1)/m.sum(-1)).mean(-1)
                attempt=np.isin(a,[7,8,9,10])&m
                repeat=np.zeros_like(m)
                placed=np.zeros_like(m)
                for j in [7,8,9,10]:
                    act=(a==j)&m
                    repeat|=act&(act.cumsum(-1)>1)
                    ok=act&sub('placed')
                    placed|=ok&(ok.cumsum(-1)>1)
                for name,u in [('attempt',attempt),('repeat',repeat),('paid',repeat&(r>.5)),('first_paid',(attempt&~repeat)&(r>.5))]:
                    data[k+'_'+name]=u.sum(-1).mean(-1)
                if k=='e':data['successful_repeat']=placed.sum(-1).mean(-1)
                if k=='w':
                    for j in [7,8,9,10]:
                        flag=repeat&(a==j)
                        data['repeat'+str(j)]=flag.sum(-1).mean(-1)
                        data['paid'+str(j)]=(flag&(r>.5)).sum(-1).mean(-1)
            data['error']=data['w']-data['e']
            if tag=='BC':delta[h]=data.copy()
            for k in ['w','e','w_raw','e_raw','error']:data['d'+k]=data[k]-delta[h][k]
            if tag=='A':delta['A',h]=data.copy()
            if tag=='A1500':
                for k in ['w','e','error']:data[k+'-A']=data[k]-delta['A',h][k]
            vals={k:avg(a) for k,a in data.items()}
            for k in ['e','w']:
                vals[k+'_repeat_rate']=div(vals[k+'_paid'],vals[k+'_repeat'])
                vals[k+'_first_rate']=div(vals[k+'_first_paid'],vals[k+'_attempt']-vals[k+'_repeat'])
            vals['kl_error_r']=corr(avg(moments(data['w_kl'],data['error'])))
            vals['kl_gap_r']=corr(avg(moments(data['w_kl'],data['derror'])))
            put(tag,h,'all',192,vals,mode='gap',target='trunc')
            for j,s in enumerate(seeds):raw.append(dict(tag=tag,seed=s,h=h,**{k:a[j].mean() for k,a in data.items()}))
        print(tag)
    pd.DataFrame(cal).to_csv(D/'critic-seeds.csv',index=False)
    pd.DataFrame(raw).to_csv(D/'gap-seeds.csv',index=False)
    write('policies')

def terminal():
    detail=[]
    for tag in ARMS[1:]:
        pred=[];targ=[];stop=[]
        for wm in [0,1]:
            tmp=[];value=[];end=[]
            for i in [0,1]:
                with np.load(R/'terminal'/f'{tag}-{i}-{wm}.npz') as f:z=dict(f)
                k='w_' if wm else 'e_'
                with np.load(R/'policies'/f'{tag}-{SEEDS[0]}-{i:03}.npz') as f:
                    h=min(128,z['active'].shape[-1])
                    both=f[k+'active'][...,:h]&z['active'][...,:h]
                    detail.append(dict(tag=tag,wm=wm,batch=i,common=both.sum(),diff=((z['action'][...,:h]!=f[k+'action'][...,:h])&both).sum(),
                      reward_mae=np.abs(z['reward'][...,:h]-f[k+'reward'][...,:h])[both].mean(),censored=32-z['done'].sum(),
                      steps=z['active'].sum(),vmax=np.abs(z['v'][...,0]-f[k+'v'][...,0]).max()))
                tmp.append(returns(z['reward'],z['done'],z['active'].shape[-1]))
                end.append(z['done'].any(-1));value.append(z['v'][...,0].astype(float))
            pred.append(np.concatenate(value)[None]);targ.append(np.concatenate(tmp)[None]);stop.append(np.concatenate(end)[None])
        e,w=targ
        for mode,x,y in [('V-E',pred[0],e),('V-W',pred[1],w),('W-E',w,e)]:
            calibration(tag,2048,'all',x,y,mode,'terminal' if all(m.all() for m in stop) else 'capped')
    pd.DataFrame(detail).to_csv(D/'prefix.csv',index=False)
    write('terminal')
if __name__=='__main__':
    for job in sys.argv[1:] or ['ranking','sleep','policies','terminal']:
        globals()[job]()
