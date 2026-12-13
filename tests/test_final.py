"""Small diagnostic-only checks. No fitting and no final reset."""
import numpy as np
from evaluation.final_evaluate import append, jnp, SMOKE, NAMES
from evaluation.final_forecast import mask
from evaluation.final_statistics import score

def test_contracts():
    ctx=(jnp.zeros((2,32,1)),jnp.zeros((2,32),jnp.int32),jnp.int32(0))
    for t in range(40):
        ctx=append(ctx,jnp.full((2,1),float(t)),jnp.full(2,t%17,jnp.int32))
        n=min(32,t+1)
        assert int(ctx[2])==n
        np.testing.assert_array_equal(ctx[0][0,:n,0],np.arange(t+1-n,t+1))
        np.testing.assert_array_equal(ctx[1][1,:n],np.arange(t+1-n,t+1)%17)
    hit=np.array([0,1,0,1],bool)
    np.testing.assert_array_equal(mask(hit,True),[1,1,0,0])
    assert np.dot(mask(hit,True),[1.,2.,3.,5.])==3
    assert np.isclose(score(np.arange(22)/22),np.prod(1+100*np.arange(22)/22)**(1/22)-1)
    with np.load(SMOKE/'native'/NAMES[0]/'0000.npz') as z:
        freq=np.bincount(z['action'][z['active']])/z['active'].sum()
        assert len(freq)==17 and np.max(np.abs(freq-1/17))<.025
    for name in NAMES:
        with np.load(SMOKE/'closed'/name/'0000.npz') as z:
            assert np.isfinite(z['reward']).all()
            assert np.all(z['active'][0])
    print('Context, mask, score, Random and forecast checks passed.')

if __name__=='__main__':
    test_contracts()
