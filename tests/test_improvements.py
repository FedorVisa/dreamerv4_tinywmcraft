import unittest
from experiments.sampling import improvements_train as t
m,np,jnp,jax=t.m,t.np,t.jnp,t.jax

class Contracts(unittest.TestCase):
    def test_paired_marginals(self):
        boundary=np.zeros((100,5),bool)
        boundary[[17,31,42],:]=True
        idx=m.context_index(boundary)
        inv=np.zeros((500,8),int)
        inv[::2,6]=1
        inv[1::4,7]=1
        sampler=t.Sampler(idx,inv)
        for balanced in (False,True):
            x=sampler.schedule(110,balanced,2000)
            y=sampler.schedule(110,balanced,1000)
            for k in ['ids','keys','lengths']: np.testing.assert_array_equal(x[k][:1000],y[k])
            self.assertAlmostEqual(sampler.early[x['ids']].mean(),.625 if balanced else .25,delta=.035)
            np.testing.assert_array_equal(x['keys'][5],jax.random.key_data(jax.random.fold_in(jax.random.key(110),5)))
        self.assertFalse(np.array_equal(x['keys'][0],sampler.schedule(100000110,True,1)['keys'][0]))
        for p,g in zip(sampler.pool,sampler.groups):
            for ids in g.values():
                if len(ids): self.assertAlmostEqual(len(ids)/len(p)/len(ids),1/len(p))

    def test_no_future(self):
        raw=jnp.ones((60,1,4,4,32))
        a=jnp.full((59,1),2,jnp.int32)
        for n in (1,2,31,32):
            def gather(x,y):
                return m.gather_context(x,y,jnp.zeros(32),jnp.ones(32),jnp.array([[3,0,n,1]]))
            s=gather(raw,a)
            r=gather(raw.at[3+n:].set(7),a.at[2+n:].set(4))
            for v,w in zip(s,r): np.testing.assert_array_equal(v,w)
            self.assertEqual(int(s[1][0,0]),0)
            np.testing.assert_array_equal(s[1][0,1:n],2)

    def test_warmup(self):
        a,b,v=m.bc.PolicyHead(11),m.bc.PolicyHead(11),m.ValueHead(11)
        vo=m.optimizer(v,3e-4)
        ao=m.optimizer(a,3e-5)
        h=jax.random.normal(jax.random.key(4),(2,4,256))
        c=jnp.array([[1,0,0],[1,1,1]],bool)
        active=jnp.array([[1,1,0],[1,1,1]],bool)
        roll=(h,jnp.zeros((2,3),jnp.int32),active.astype(float),c,active,jnp.zeros((2,3)))
        old=[m.bc.state_hash(x) for x in [a,b,v]]
        metrics,target,*_=t.warm_step(a,v,b,vo,roll,jnp.float32(.997),jnp.float32(.95))
        self.assertAlmostEqual(float(target[0,1]),1.)
        self.assertAlmostEqual(float(metrics['kl']),0.)
        self.assertEqual([m.bc.state_hash(x) for x in [a,b]],old[:2])
        self.assertNotEqual(m.bc.state_hash(v),old[-1])
        self.assertEqual((int(ao.step[...]),int(vo.step[...])),(0,1))
