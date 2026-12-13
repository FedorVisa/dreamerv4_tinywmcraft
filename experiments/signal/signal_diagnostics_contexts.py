"""Replay exactly from reset. Only local histories survive the second pass."""
from experiments.signal.signal_diagnostics_common import *
from experiments.signal.signal_diagnostics_roll import init_features
def signature(rgb):
    x=pixels(rgb).reshape(len(rgb),-1).astype(jnp.uint32)
    return (x*(jnp.arange(x.shape[1],dtype=jnp.uint32)+1)).sum(1)
@jax.jit
def scan_bc(s,k,t,actions):
    def one(s,x):
        j,a=x
        obs,post,r,d,_=envstep(s,a,perstep(k,j))
        return post,(r,d,post.achievements,inventory(post),post.is_sleeping,post.player_energy,signature(obs))
    return jax.lax.scan(one,s,(t+jnp.arange(len(actions)),actions))
def inventory_stage(inv,names):
    slot=lambda v:inv[...,names.index(v)]>0
    return np.select([slot('stone_pickaxe')|slot('iron_pickaxe'),slot('wood_pickaxe'),slot('wood')],[3,2,1],0)
def survey(b):
    z=oldwave('BC',0,b)
    k=keys(z['seeds']); obs,s=reset(k)
    sig0=np.asarray(signature(obs))
    energy=np.asarray(s.player_energy)
    out=[]
    for t in range(0,len(z['action']),20):
        s,res=scan_bc(s,k,jnp.int32(t),jnp.asarray(z['action'][t:t+20],jnp.int32))
        out.append(asnp(res))
    r,d,ach,inv,sl,en,sig=[np.concatenate(x) for x in zip(*out)]
    live=z['active']
    np.testing.assert_array_equal(r[live],z['reward'][live])
    np.testing.assert_array_equal(d[live],z['done'][live])
    np.testing.assert_array_equal(inv[live],z['inventory_post'][live])
    first=z['first']
    bits=(first[None]>0)&(first[None]<=np.arange(1,len(r)+1)[:,None,None])
    np.testing.assert_array_equal(ach[live],bits[live])
    stage=inventory_stage(inv,z['items'].tolist())
    return dict(stage=np.vstack([np.zeros((1,30),int),stage]),en=np.vstack([energy,en]),
                sl=np.vstack([np.zeros((1,30),bool),sl]),sig=np.vstack([sig0,sig]),length=z['length'])
def select(surveys):
    rng=np.random.default_rng(92173)
    natural=[]; late=[]; sleep=[]
    for w in rng.permutation(300):
        b,j=divmod(int(w),30)
        z=surveys[b]
        ts=np.arange(z['length'][j])
        def row(t):
            return [int(w),int(t),int(z['stage'][t,j]),int(z['en'][t,j]),int(z['sl'][t,j])]
        natural.append(row(rng.choice(ts)))
        if len(natural)<=256:ts=ts[ts!=natural[-1][1]]
        if not len(ts):continue
        hi=z['stage'][ts,j].max()
        if hi>=2:
            t=rng.choice(ts[z['stage'][ts,j]==hi])
            late.append(row(t));ts=ts[ts!=t]
        pool=ts[(z['en'][ts,j]<9)&~z['sl'][ts,j]]
        if len(pool):sleep.append(row(rng.choice(pool)))
    late.sort(key=lambda x:-x[2])
    rows=natural[:256]+late[:64]+sleep[:64]
    assert len(rows)==len(set(tuple(r[:2]) for r in rows))
    return np.array(rows),[256,min(64,len(late)),min(64,len(sleep))]
@jax.jit
def collect(c,k,targets,t,actions):
    def one(c,x):
        s,buf,inc=c
        j,a=x
        obs,nxt,_,_,_=envstep(s,a,perstep(k,j))
        def add(b,u):
            b=jnp.where(j>=31,jnp.roll(b,-1,1),b)
            return b.at[:,jnp.minimum(j+1,31)].set(u)
        return keep(j<targets,(nxt,add(buf,pixels(obs)),add(inc,a)),c),None
    return jax.lax.scan(one,c,(t+jnp.arange(len(actions)),actions))[0]
@nnx.jit
def encode(model,buf):return model.tok.encode(buf)

def capture(rows,surveys,model):
    ids=rows[:,0]; target=rows[:,1]
    k=keys(958000+ids); obs,s=reset(k)
    c=(s,jnp.zeros((len(ids),32,63,63,3),jnp.uint8).at[:,0].set(pixels(obs)),jnp.zeros((len(ids),32),jnp.int32))
    actions=np.zeros(((target.max()+19)//20*20,len(ids)),np.int32)
    waves={b:oldwave('BC',0,b) for b in set(ids//30)}
    for i,(w,t,*_) in enumerate(rows):
        b,j=divmod(w,30)
        actions[:t,i]=waves[b]['action'][:t,j]
    for t in range(0,len(actions),20):
        c=collect(c,k,jnp.asarray(target,jnp.int32),jnp.int32(t),jnp.asarray(actions[t:t+20]))
    state,buf,inc=c
    n=np.minimum(32,target+1).astype(np.int32)
    lat=np.array(encode(model,buf),copy=True)
    lat[np.arange(32)[None]>=n[:,None]]=0
    inc=np.asarray(inc)
    check_sig=(np.asarray(buf).reshape(len(ids),32,-1).astype(np.uint32)*np.arange(1,63*63*3+1,dtype=np.uint32)).sum(2,dtype=np.uint32)
    np.testing.assert_array_equal(state.timestep,target)
    np.testing.assert_array_equal(state.player_energy,rows[:,3])
    np.testing.assert_array_equal(state.is_sleeping,rows[:,4])
    for i,(w,t,*_) in enumerate(rows):
        b,j=divmod(w,30)
        np.testing.assert_array_equal(check_sig[i,:n[i]],surveys[b]['sig'][t+1-n[i]:t+1,j])
        np.testing.assert_array_equal(inc[i,:n[i]],np.r_[0,actions[:t,i]][-32:])
        if t:np.testing.assert_array_equal(inventory(state)[i],waves[b]['inventory_post'][t-1,j])
    return dict(z=lat,inc=inc,n=n,rows=rows,sig=check_sig,
        **{f's{i}':np.asarray(x) for i,x in enumerate(jax.tree.leaves(state))})
def cache():
    paths=sorted((R/'contexts').glob('batch*.npz'))
    data=[]
    for f in paths:
        with np.load(f) as z:data.append(dict(z))
    z={k:np.concatenate([x[k] for x in data]) for k in data[0]}
    _,s=reset(keys(WORLDS[:16]))
    state=jax.tree.unflatten(jax.tree.structure(s),[z[f's{i}'] for i in range(len(jax.tree.leaves(s)))])
    return (z['z'],z['inc'],z['n'],z['n']),state,z['rows']
def main():
    check()
    start=time.perf_counter()
    surv=[]
    for b in range(10):
        p=R/'contexts'/f'survey-{b}.npz'
        if not p.exists():save(p,**survey(b))
        with np.load(p) as z:surv.append(dict(z))
        flush(('verified',b),start)
    rows,counts=select(surv)
    model=train.load_model(MODEL)
    for i in range(0,len(rows),16):
        p=R/'contexts'/f'batch-{i:03}.npz'
        if not p.exists():save(p,**capture(rows[i:i+16],surv,model))
        flush(('cached',i),start)
    ctx,s,r=cache()
    np.testing.assert_array_equal(r,rows)
    dump(R/'contexts.json',dict(counts=counts,stages=[np.bincount(x[:,2],minlength=4).tolist() for x in np.split(rows,np.cumsum(counts)[:-1])],
        replayed=sum(int(z['length'].sum()) for z in surv),rows=rows.tolist(),seconds=time.perf_counter()-start))
if __name__=='__main__':main()
