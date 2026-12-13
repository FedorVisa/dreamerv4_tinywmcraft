"""Death calibration. This file reads only packed training data for fitting and selection."""
from experiments.series3.series3_model import *
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
import time, shutil
H=[4,8,16,32,64,128]
def metrics(y,p):
    y=np.asarray(y,dtype=int).ravel()
    p=np.asarray(p,dtype=float).ravel()
    assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
    n=len(p); d=int(y.sum())
    pe=p.clip(1e-14,1-1e-14)
    out=dict(n=n,deaths=d,rate=d/n,mean=p.mean(),ratio=p.sum()/d if d else None,
             nll=-np.where(y,np.log(pe),np.log1p(-pe)).mean(),brier=np.mean((y-p)**2),
             total_error=abs(p.sum()-d),auc=None,ap=None,pr=[])
    if 0<d<n:
        idx=np.argsort(-p)
        i=np.r_[np.flatnonzero(np.diff(p[idx])),n-1]
        tp=np.cumsum(y[idx])[i];fp=i+1-tp
        pr=tp/(i+1);rec=tp/d
        out['ap']=np.diff(rec,prepend=0.)@pr
        out['auc']=np.trapezoid(np.r_[0.,rec],np.r_[0.,fp/(n-d)])
        np.testing.assert_allclose(out['auc'],(rankdata(p)[y==1].sum()-d*(d+1)/2)/(d*(n-d)),atol=1e-10)
        keep=np.unique(np.linspace(0,len(i)-1,min(len(i),512)).astype(int))
        out['pr']=np.c_[rec[keep],pr[keep],p[idx[i[keep]]]].tolist()
    edges=np.array([0,1e-6,1e-5,1e-4,3e-4,.001,.003,.01,.03,.1,.3,.6,1.01])
    bins=[]
    for lo,hi in zip(edges,edges[1:]):
        ix=(p>=lo)&(p<hi)
        if ix.any():bins.append([lo,hi,int(ix.sum()),p[ix].mean(),y[ix].mean()])
    out['curve']=bins
    out['ece']=sum(k*abs(a-b) for _,_,k,a,b in bins)/n
    return out

@nnx.jit
def batch(model,raw,actions,windows,key):
    z,inc,target,_=bc.make_batch(raw,actions,model.tok.mean[...],model.tok.std[...],windows,jnp.ones(len(windows),bool))
    ix=jnp.arange(len(z)),windows[:,2]-1
    tau=jnp.full(inc.shape,train.CTX_SIGNAL)
    h=model.wm(train.noised(z,tau[...,None,None,None],key),tau,inc,delta=0.)[1][ix]
    return logit(model,h,target[ix]),target[ix]

def collect():
    file=R/'offline.npz'
    if file.exists():return
    env=Setup()
    x=env.sampler.index
    actors=np.asarray(env.actions).T.ravel()
    zz=[]
    for d in range(2):
        data=[]
        for i in range(0,len(x),128):
            ids=np.arange(i,i+128).clip(max=len(x)-1)
            k=jax.random.fold_in(jax.random.key(136120+d),i)
            u,a=batch(env.model,env.raw,env.actions,jnp.asarray(x[ids]),k)
            np.testing.assert_array_equal(a,actors[ids])
            data.append(np.asarray(u))
        zz.append(np.concatenate(data)[:len(x)].reshape(250,2000))
        print('draw',d)
    with np.load('data/train.npz') as z:
        y,t=z['dones'].T,z['truncated'].T
        assert y.sum()==802 and t.sum()==508 and np.isfinite(zz).all()
        train.atomic_save_npz(file,z=np.stack(zz),y=y,trunc=t)
    assert env.hashes()==env.frozen

def loss(z,y):return np.logaddexp(0.,z)-y*z
def fit(z,y,mode):
    if mode=='original':return [1.,0.]
    def objective(x):
        a,b=x
        v=a*z+b
        e=expit(v)-y
        return loss(v,y).mean(),np.array([(e*z).mean(),e.mean()])
    res=minimize(objective,[1.,0.],jac=True,method='L-BFGS-B',bounds=[(1e-6,None) if mode=='affine' else (1.,1.),(None,None)],
                 options={'gtol':1e-12,'ftol':1e-15})
    assert res.success and np.isfinite(res.x).all() and res.x[0]>0
    return res.x.tolist()
def horizons(p,y,t):
    # Observed exposure only. Never extrapolate past an actual death / cut.
    out={}
    for h in H:
        surv=np.ones(len(p))
        death=np.zeros(len(p),bool)
        live=~death
        for j in range(h):
            live=live&~t[:,j]
            surv*=np.where(live,1-p[:,j],1.)
            death|=live&y[:,j]
            live=live&~death
        keep=live|death
        out[h]=dict(n=int(keep.sum()),actual=death[keep].mean(),soft=1-surv[keep].mean())
    return out
def main():
    shutil.copyfile(__file__,R/'source/series3_calibration.py')
    collect()
    with np.load(R/'offline.npz') as f:z,other=f['z'].astype(float); y,t=f['y'],f['trunc']
    ids=np.random.default_rng(13612).permutation(250)
    test,dev=ids[:50],ids[50:]
    def rows(i):return z[i][~t[i]],y[i][~t[i]]
    names=['original','bias','affine']
    folds=[]
    for i in np.split(dev,5):
        a,b=rows(np.setdiff1d(dev,i));x,u=rows(i)
        fold={'streams':i.tolist()}
        for name in names:
            slope,bias=fit(a,b,name)
            fold[name]=dict(ab=[slope,bias],sum=loss(slope*x+bias,u).sum(),n=len(x))
        folds.append(fold)
    cv={name:sum(f[name]['sum'] for f in folds)/sum(f[name]['n'] for f in folds) for name in names}
    winner=min(names,key=cv.get)
    wins=int(sum(f[winner]['sum']<f['original']['sum'] for f in folds))
    params={name:fit(*rows(dev),name) for name in names}
    a,b=params[winner]
    delta=np.where(t[test],0.,loss(a*z[test]+b,y[test])-loss(z[test],y[test])).sum(1)
    ix=np.random.default_rng(312).integers(50,size=(10000,50))
    ci=np.quantile(delta[ix].sum(1)/(~t[test]).sum(1)[ix].sum(1),[.025,.975])
    x,u=rows(test)
    prior=float(rows(dev)[1].mean())
    hold={'constant':metrics(u,np.full(len(x),prior))}
    for name,(s,c) in params.items():
        p=expit(s*x+c)
        np.testing.assert_allclose(p,1/(1+np.exp(-s*x-c)),atol=1e-14)
        hold[name]=metrics(u,p)
        np.testing.assert_allclose(hold[name]['nll'],loss(s*x+c,u).mean(),atol=1e-10)
        hold[name]['exposure']=horizons(expit(s*z[test]+c),y[test],t[test])
        hold[name]['draw1']=metrics(u,expit(s*other[test][~t[test]]+c))
    passed=bool(wins>=4 and ci[1]<0 and all(hold[winner][k]<=hold['original'][k] for k in ['brier','total_error']))
    result=dict(protocol=sha(R/'protocol.json'),offline=sha(R/'offline.npz'),dev=dev.tolist(),test=test.tolist(),
        folds=folds,cv=cv,params=params,winner=winner,wins=wins,ci=ci.tolist(),ab=[a,b],passed=passed,prior=prior,
        all_original=metrics(y[~t],expit(z[~t])),holdout=hold,
        mean_abs_noise=np.abs(expit(z)-expit(other))[~t].mean())
    print(cv,params,wins,ci,passed)
    assert not (R/'calibrator.json').exists()
    dump(R/'calibrator.json',result)
if __name__=='__main__':main()
