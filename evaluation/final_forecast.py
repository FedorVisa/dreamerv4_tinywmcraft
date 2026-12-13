"""Matched reset forecasts. No real frames beyond reset enter either rollout."""
import sys
import time
import numpy as np
from evaluation.final_protocol import (B,C,D,F,H,NAMES,ROOT,SMOKE,WORLDS,locked,sha,read)
from evaluation.final_evaluate import (jax,jnp,nnx,train,im,hazard,choose,load,frozen,finish,check,identity)

@nnx.jit
def generate(model,head,random,initial,forced,key):
    # Negative sentinel means closed loop. Never feed an observed action in that mode.
    z=model.tok.encode(initial)
    state=(jnp.zeros((len(z),32,4,4,32)).at[:,0].set(z),
           jnp.zeros((len(z),32),jnp.int32),jnp.int32(1),jnp.int32(1))
    k0,kr=jax.random.split(key)
    h=im.current_features(model,state,k0)
    def one(carry,inp):
        state,h=carry
        observed,k=inp
        ka,kd,kz,kh=jax.random.split(k,4)
        sampled=jax.random.categorical(ka,choose(head,h,random)).astype(jnp.int32)
        a=jnp.where(observed<0,sampled,observed)
        p=hazard(model,h,a)
        done=jax.random.bernoulli(kd,p)
        state,latent=im.long.imagine(model,state,a,kz)
        nxt=im.current_features(model,state,kh)
        reward=im.reward.decode(model.wm.reward(nxt).astype(jnp.float32))
        return (state,nxt),dict(action=a.astype(jnp.uint8),raw_reward=reward,hit=done,prob=p,latent=latent[0])
    _,out=jax.lax.scan(one,(state,h),(forced,jax.random.split(kr,H)))
    return out

@nnx.jit
def decode(model,latents):
    return jnp.rint(model.tok.decode(latents)*255).astype(jnp.uint8)

def mask(hit,valid):
    active=np.ones_like(hit)
    active[1:]=~np.maximum.accumulate(hit[:-1],axis=0)
    return active & valid

def native(root,name,j):
    offset=j%B
    path=root/'native'/name/f'{j-offset:04d}.npz'
    with np.load(path) as z:
        def prefix(k):
            a=z[k][:H,offset:offset+F]
            return np.pad(a,((0,H-len(a)),(0,0)))
        return z['reset_rgb'][offset:offset+F],prefix('action'),prefix('active')

def run(smoke=False):
    started=time.perf_counter()
    root,worlds,digest=(SMOKE,list(range(958000,958000+F)),'smoke') if smoke else (ROOT,WORLDS[:C['forecast_worlds']],locked())
    model,heads=load()
    before=frozen(model,heads)
    files={}
    count=0
    assert all(sha(root/p)==v for p,v in read(root/'native.json')['files'].items())
    for i,name in enumerate(NAMES):
        for j in range(0,len(worlds),F):
            rgb,a,valid=native(root,name,j)
            np.testing.assert_array_equal(rgb,native(root,NAMES[0],j)[0])
            key=jax.random.fold_in(jax.random.key(C['forecast_key']),worlds[j])
            for mode in ('closed','open'):
                path=root/mode/name/f'{j:04d}.npz'
                meta=dict(identity(i,worlds[j:j+F],digest),mode=mode)
                if not path.exists():
                    t=time.perf_counter()
                    forced=np.repeat(a.astype(np.int32),D,1) if mode=='open' else np.full((H,F*D),-1,np.int32)
                    data=jax.device_get(generate(model,heads[max(1,i)],jnp.asarray(i==0),
                        np.repeat(rgb,D,0),forced,key))
                    latent=data.pop('latent')
                    assert np.isfinite(latent).all()
                    x={k:v.reshape(H,F,D) for k,v in data.items()}
                    live=mask(x['hit'],valid[:,:,None] if mode=='open' else True)
                    extra={}
                    if i<3 and not j:
                        extra['video_rgb']=np.asarray(decode(model,latent))
                    train.atomic_save_npz(path,**meta,**x,**extra,active=live,
                        reward=np.where(live,x['raw_reward'],0.),seconds=time.perf_counter()-t)
                count+=check(path,meta)
                files[str(path.relative_to(root))]=sha(path)
            print(name,j,count,flush=True)
    finish(root,'forecast',started,model,heads,before,files,count)

if __name__=='__main__':
    run('--smoke' in sys.argv)
