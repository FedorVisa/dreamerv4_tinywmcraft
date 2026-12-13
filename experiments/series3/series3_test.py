from experiments.series3.series3_train import *
import unittest, itertools

class Contracts(unittest.TestCase):
    def test_loo(self):
        for seed in range(8):
            x=np.random.default_rng(seed).normal(size=(16,16)).astype('f')
            x[:4,0]=.97
            x[4:8,0]=[1,2,2,3]
            y=relative(jnp.array(x),jnp.array(x-2))
            ref=x-2
            ref[:,0]=[u[i]-np.delete(u.astype(float),i).mean() for u in x[:,0].reshape(-1,4) for i in range(4)]
            np.testing.assert_allclose(y,ref,atol=5e-7)
            np.testing.assert_array_equal(y[:4,0],0)
            np.testing.assert_array_equal(jax.grad(lambda q:relative(q,q).sum())(jnp.array(x)),0.)
    def test_discount(self):
        for g in [.997,.99,.97]:
            v=jnp.array([[2.,3.,5.],[1.,2.,3.]])
            y=m.lambda_returns(jnp.array([[1.,4.],[1.,0.]]),jnp.array([[1,1],[0,0]]),v,g,.95)
            np.testing.assert_allclose(y,[[1+g*(.05*3+.95*(4+g*5)),4+g*5],[1,0]],atol=2e-6)
    def test_keys(self):
        keys=jax.random.split(jax.random.key(42),4096)
        k=jax.vmap(lambda x:jax.random.split(x,4))(keys)
        assert len(np.unique(np.asarray(jax.random.key_data(k)).reshape(-1,2),axis=0))==4096*4
        a=np.array(jax.vmap(lambda x:jax.random.categorical(x,jnp.log(jnp.tile(jnp.array([.3,.7]),(16,1)))))(k[:,0]))
        assert abs(a.mean()-.7)<.01 and abs((a[:,0]==a[:,1]).mean()-.58)<.03
        for f,mu,sd in [(lambda x:noise(x,jnp.zeros(16)),0,1),(lambda x:uniform(x,16),.5,1/np.sqrt(12))]:
            x=np.asarray(jax.vmap(f)(k[:,1])).reshape(-1,4,4)
            assert not np.ptp(x,axis=2).any() and abs(np.corrcoef(x[:,0,0],x[:,1,0])[0,1])<.05
            assert abs(x.mean()-mu)<.03 and abs(x.std()-sd)<.03
def check(env):
    s=SEEDS[0]
    sch=schedule(env,s,1000,False)
    state=env.state(sch['ids'][0])
    key=jax.random.key(s)
    key=jax.random.fold_in(key,0)
    a,v,ao,vo=init(s)
    other=init(s)
    def diff(x,y):return float(np.max(np.abs(flat(x)-flat(y))))
    r=m.imagine(env.model,a,state,key,horizon=16)
    q=imagine(env,other[0],state,key,'A997',(1.,0.))
    out=dict(initial=diff((a,v),other[:2]),forward=diff(r,q))
    # Fixed rollout eliminates any resampling confound when comparing objectives.
    g1=grads(a,v,env.prior,r,jnp.float32(.997))
    g2=grads(other[0],other[1],env.prior,r,jnp.float32(.997))
    out.update(actor_grad=diff(g1[0][1],g2[0][1]),value_grad=diff(g1[2][1],g2[2][1]))
    x=m.update_heads(a,v,env.prior,ao,vo,r,jnp.float32(.997),jnp.float32(.95))
    y=update(env,other,r,'A997')
    out.update(targets=diff(x[1],y[1]),audit=diff(x[3],y[3]),loss=diff(x[0],y[0]),kl=diff(x[0]['kl'],y[0]['kl']),
        adam=diff((a,v,ao,vo),other),independent_target=diff(g1[-2],y[1]))
    assert max(out.values())<2e-5
    with np.load(OLD/'train'/str(s)/'A/500/advantages.npz') as z:
        out['archive_adv_max_abs']=diff(x[2],z['adv'][0])
    with (OLD/'train'/str(s)/'A/500/updates.csv').open() as f:
        row=next(csv.DictReader(f))
        out['archive_delta']={k:float(x[0][k])-float(row[k]) for k in x[0]}
    alt=rollout(env.model,other[0],state,key,jnp.array([1.,0.]),group=False,crn=False)
    ref=m.imagine(env.model,other[0],state,key,horizon=16)
    out['identity_cal_vs_native']=diff(alt,ref)
    for seed in SEEDS:schedule(env,seed,1000,True)
    return out
if __name__=='__main__':
    env=Setup()
    out=check(env)
    print(out)
    speeds={}
    for name in ['A997',*ARMS,'CAL997']:
        fit(env,name,6121299,True)
        d=R/'smoke/6121299'/name/'12'
        with (d/'updates.csv').open() as f:speeds[name]=float(np.median([float(x['seconds']) for x in csv.DictReader(f)]))
    for prefix in ['','-CRN']:
        for name in ['K4-Control','K4-LOO']:
            with np.load(R/'smoke/6121299'/(name+prefix)/'6/advantages.npz') as z:
                first=z['first'][0,[0,1,3]]
                if 'Control' in name:ref=first
                else:np.testing.assert_array_equal(first,ref)
    dump(R/'smoke.json',dict(passed=True,differences=out,seconds_per_update=speeds))
    print(speeds)
