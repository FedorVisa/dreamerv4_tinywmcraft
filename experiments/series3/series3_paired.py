"""Paired uncertainty of exploratory forecast gaps, not part of confirmatory family."""
from experiments.series3.series3_stats import *
from scipy.special import expit
D=R/'probe'
def forecasts():
    arr=[];n=0
    episodes=pd.read_csv(A/'episodes.csv')
    for a in M:
        sub=episodes[episodes.method==a]
        z=[]
        for s in sub.seed.unique():
            with np.load(D/'paths'/f'closed-{a}-{s}.npz') as u:
                hit=u['u']<expit(u['z'].astype(float))
                active=np.c_[np.ones(300,bool),~np.maximum.accumulate(hit,1)[:,:-1]]
                r=u['reward']*active
                n+=int(u['first_mismatch'].sum())
            z.append(np.stack([np.stack([r[:,:h].sum(1,dtype=float),sub[sub.seed==s]['r'+str(h)].to_numpy()]) for h in [32,64,128]]))
        arr.append(np.broadcast_to(np.array(z),(5,3,2,300)))
    x=np.stack(arr)
    means=x.mean((1,4))
    df=pd.read_csv(A/'model.csv')
    for i,a in enumerate(M):
        ref=df[df.method==a].groupby('h')[['wm','env']].mean().loc[[32,64,128]]
        np.testing.assert_allclose(means[i],ref,atol=1e-6)
    mat=x.reshape(-1,300).T.copy()
    rng=np.random.default_rng(83257)
    samples=[]
    for i in range(100):
        w=rng.multinomial(300,np.full(300,1/300),size=500)/300
        s=rng.multinomial(5,np.full(5,.2),size=500)/5
        raw=(w@mat).reshape(500,len(M),5,3,2)
        samples.append((raw*s[:,None,:,None,None]).sum(2))
    arr=np.concatenate(samples)
    rows=[]
    for i,a in enumerate(M[1:],1):
        for j,h in enumerate([32,64,128]):
            y=arr[:,i,j]-arr[:,0,j]
            v=means[i,j]-means[0,j]
            row=dict(method=a,h=h)
            for k,point,draw in [('pred',v[0],y[:,0]),('actual',v[1],y[:,1]),('gap',v[0]-v[1],y[:,0]-y[:,1])]:
                row[k]=point
                row[k+'_lo'],row[k+'_hi']=np.quantile(draw,[.025,.975])
            rows.append(row)
    save('forecast',pd.DataFrame(rows))
    print('first action mismatch',n,rows[2])
def oldscore():
    df=pd.read_csv(OLD/'analysis/by-seed.csv')
    data=read(R/'audit.json')['previous']
    a=[]
    for k,sub in df.groupby('arm'):
        r,v=data[k]
        np.testing.assert_allclose(sub.ret.mean(),r)
        a.append(dict(arm=k,ret=r,score=sub.score.mean(),pooled=v))
    save('historical',pd.DataFrame(a))
if __name__=='__main__':
    shutil.copyfile(__file__,R/'source/series3_paired.py')
    oldscore()
    forecasts()
