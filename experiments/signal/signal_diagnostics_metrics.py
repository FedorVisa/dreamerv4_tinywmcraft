import numpy as np
G=.997
def returns(r,d,h,g=G,boot=None):
    cont=np.cumprod(~d[...,:h],axis=-1)
    live=np.concatenate([np.ones_like(cont[...,:1]),cont[...,:-1]],-1)
    y=(live*r[...,:h]*g**np.arange(h)).sum(-1)
    if boot is not None:y+=g**h*cont[...,-1]*boot[...,h]
    return y
def advantage(r,d,v,h):
    u=v[...,h].astype(float)
    for i in reversed(range(h)):
        u=r[...,i]+G*(~d[...,i])*(.05*v[...,i+1]+.95*u)
    return u-v[...,0]
def centered(q,p):
    return q-(p*q).sum(-1,keepdims=True)/p.sum(-1,keepdims=True)
def agree(x,y,tol=1e-6):
    return np.where((np.abs(x)<=tol)|(np.abs(y)<=tol),.5,np.asarray(x*y>0,float))
def pairs(q):
    i,j=np.triu_indices(4,1)
    return q[...,i]-q[...,j]
def weights_max(q,tol=1e-6):
    m=q>=q.max(-1,keepdims=True)-tol
    return m/m.sum(-1,keepdims=True)
def tests():
    r=np.array([[2.,5.,9.]]*3);d=np.array([[1,0,0],[0,0,1],[0,0,0]],bool)
    v=np.full((3,4),8.)
    np.testing.assert_allclose(returns(r,d,3,.5),[2,6.75,6.75])
    np.testing.assert_allclose(returns(r,d,3,.5,v),[2,6.75,7.75])
    np.testing.assert_allclose(advantage(r,d,v,1),[-6,2+.997*8-8,2+.997*8-8])
    q=np.arange(4.)
    np.testing.assert_allclose(centered(q,np.ones(4)),q-1.5)
    np.testing.assert_equal(agree(pairs(q),pairs(-q)),np.zeros(6))
    np.testing.assert_equal(agree(pairs(q),pairs(q)),np.ones(6))
    assert agree(0.,2.)==.5 and weights_max(np.ones(4)).sum()==1
    assert (weights_max(q)*q).sum()==3
