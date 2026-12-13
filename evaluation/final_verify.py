"""Cross-check every trace and independently replay predetermined cases without a policy."""
import sys
import numpy as np
from evaluation.final_protocol import (NAMES,ROOT,SMOKE,WORLDS,C,B,F,H,D,locked,sha,read,dump,weights,OUT)
from evaluation.final_evaluate import (jax,jnp,ENV,PARAMS,ACH,inventory,pixels,identity,check,train)
from evaluation.final_forecast import native

eq=np.testing.assert_array_equal

@jax.jit
def replay(state,keys,t,actions):
    def one(s,pair):
        step,a=pair
        k=jax.vmap(lambda u:jax.random.fold_in(u,step))(keys)
        rgb,new,r,d,_=jax.vmap(lambda u,v,w:ENV.step_env(u,v,w,PARAMS))(k,s,a)
        return new,(pixels(rgb),r,d,new.achievements,inventory(new),new.player_health,new.player_energy,new.is_sleeping)
    return jax.lax.scan(one,state,(t+1+jnp.arange(len(actions)),actions))

def play(root,cases):
    for start in range(0,len(cases),10):
        group=cases[start:start+10]
        worlds=[v[1] for v in group]
        keys=jax.vmap(jax.random.PRNGKey)(jnp.array(worlds+[worlds[0]]*(10-len(worlds))))
        obs,state=jax.jit(jax.vmap(lambda k:ENV.reset(k,PARAMS)))(keys)
        first=np.asarray(pixels(obs))
        length=max(len(row['action']) for _,_,row in group)
        actions=np.zeros(((length+19)//20*20,10),np.int32)
        for j,(_,_,row) in enumerate(group):
            actions[:len(row['action']),j]=row['action']
        blocks=[]
        for t in range(0,len(actions),20):
            state,data=replay(state,keys,jnp.int32(t),actions[t:t+20])
            blocks.append(jax.device_get(data))
        rgb,*traces=map(np.concatenate,zip(*blocks))
        for j,(i,w,row) in enumerate(group):
            n=len(row['action'])
            eq(first[j],row['initial'])
            for k,x in zip(['reward','done','bits','inventory','post_health','post_energy','post_sleep'],traces,strict=True):
                eq(row[k],x[:n,j])
            if i<3 and w==cases[0][1]:
                train.atomic_save_npz(root/'replay'/f'{NAMES[i]}.npz',world=w,
                    rgb=np.concatenate([first[None,j],rgb[:n,j]]),action=actions[:n,j],
                    reward=traces[0][:n,j],done=traces[1][:n,j])
        print('replayed',worlds,flush=True)

def run(smoke=False):
    root,worlds,digest=(SMOKE,list(range(958000,958000+B)),'smoke') if smoke else (ROOT,WORLDS,locked())
    n=F if smoke else C['forecast_worlds']
    expected={'native':len(worlds)//B,'closed':n//F,'open':n//F}
    for mode,num in expected.items():
        assert len(list((root/mode).rglob('*.npz')))==num*len(NAMES)
    for stage in ['native','forecast']:
        for p,v in read(root/(stage+'.json'))['files'].items():
            assert sha(root/p)==v,p
    assert read(root/'native.json')['states']==read(root/'forecast.json')['states']
    cases=[]
    scores=[]
    totals=[]
    for i,name in enumerate(NAMES):
        results=[]
        seen=[]
        returns=[]
        for j in range(0,len(worlds),B):
            path=root/'native'/name/f'{j:04d}.npz'
            check(path,identity(i,worlds[j:j+B],digest))
            with np.load(path) as src:
                z=dict(src)
            eq(z['achievement_names'],ACH)
            with np.load(root/'native'/NAMES[0]/path.name) as ref:
                eq(z['reset_rgb'],ref['reset_rgb'])
            bits=np.unpackbits(z['packed'],axis=-1,count=22).astype(bool)
            valid=z['active']
            assert ((z['prob']>=0)&(z['prob']<=1)).all()
            eq(z['entered'],valid & ~z['asleep'] & z['post_sleep'])
            eq(z['woke'],valid & z['asleep'] & ~z['post_sleep'])
            eq(z['entered'],valid & ~z['asleep'] & (z['action']==6) & (z['energy']<9))
            for k in ['health','energy','asleep']:
                eq(z[k][1:][valid[1:]],z['post_'+('sleep' if k=='asleep' else k)][:-1][valid[1:]])
            new=np.diff(bits.astype(int),axis=0,prepend=0)
            assert (new[valid]>=0).all()
            eq((new*valid[:,:,None]*np.arange(1,len(bits)+1)[:,None,None]).sum(0),np.maximum(0,z['first']))
            eq(np.where(bits.any(0),bits.argmax(0)+1,-1),z['first'])
            eq(bits[z['length']-1,np.arange(B)],z['achievements'])
            reward=new.sum(2)+.1*(z['post_health'].astype(float)-z['health'])
            np.testing.assert_allclose(z['reward'][valid],reward[valid],atol=2e-7)
            for b,w in enumerate(z['worlds']):
                l=int(z['done'][:,b].argmax())+1
                seen.append(int(w))
                ret=sum(map(float,z['reward'][:l,b]))
                assert ret==z['episode_return'][b]
                returns.append(ret)
                won=bits[l-1,b]
                results.append(won)
                if w in worlds[:10] or won[[ACH.index(k) for k in ('collect_diamond','make_iron_pickaxe')]].any():
                    row={k:z[k][:l,b] for k in ('action','reward','done','inventory','post_health','post_energy','post_sleep')}
                    cases.append((i,int(w),dict(row,bits=bits[:l,b],initial=z['reset_rgb'][b])))
        assert seen==worlds and len(set(seen))==len(worlds)
        scores.append(float(np.prod(1+100*np.mean(results,0))**(1/22)-1))
        totals.append(float(np.mean(returns)))
        for j in range(0,n,F):
            _,a,valid=native(root,name,j)
            for mode in ('closed','open'):
                path=root/mode/name/f'{j:04d}.npz'
                check(path,dict(identity(i,worlds[j:j+F],digest),mode=mode))
                with np.load(path) as z:
                    assert z['prob'].shape==(H,F,D) and (z['action']<17).all()
                    assert ((z['prob']>=0)&(z['prob']<=1)).all()
                    live=np.cumsum(z['hit'],axis=0)-z['hit']==0
                    if mode=='open':
                        eq(z['action'],np.repeat(a[:,:,None],D,2))
                        live &=valid[:,:,None]
                    eq(live,z['active'])
                    eq(z['reward'],z['raw_reward']*live)
    play(root,cases)
    weights()
    record=dict(episodes=len(NAMES)*len(worlds),matched_worlds=len(worlds),score=scores,returns=totals,
                replays=[[NAMES[i],w] for i,w,_ in cases],protocol=digest,forecast_paths=2*len(NAMES)*n*D)
    dump((root if smoke else OUT)/'verification.json',record)
    print(record['episodes'],scores,totals)

if __name__=='__main__':
    run('--smoke' in sys.argv)
