from experiments.signal.signal_diagnostics_stats import *
def forced():
    chunks=[];idx=[]
    for p in sorted((R/'extra').glob('*.npz')):
        with np.load(p) as f:chunks.append(dict(f))
        idx.extend(np.arange(4)+4*int(p.stem))
    use=np.isin(idx,np.r_[0:256,len(rows)-64:len(rows)])
    r=rows[np.array(idx)[use]]
    z={k:np.concatenate([a[k] for a in chunks])[use] for k in chunks[0]}
    assert len(r)==320
    for h in [4,8,16,32,64]:
        def q(tag,wm):
            p=f'{tag}_{wm}_'
            return returns(z[p+'reward'],z[p+'done'],h).mean(1)
        w=q('sleep',1)-q('alt',1);e=q('sleep',0)-q('alt',0)
        g=stages(r)
        main=np.arange(len(r))<256
        for group,mask in dict(eligible=main&g['eligible'],low=main&g['low'],mid=main&g['mid'],
                        asleep=main&g['asleep'],full=main&(r[:,3]==9)&~g['asleep'],extra=~main).items():
            data={k:avg(a[mask]) for k,a in dict(w=w,e=e,bias=w-e,accuracy=agree(w,e),tie=np.abs(e)<=1e-6,
              p=z['probs'][:,6],win=e>1e-6,positive=w>1e-6).items()}
            put('SLEEP',h,group,mask.sum(),data)
    write('forced')
def split_gap():
    base={}
    for tag in ['BC']+ARMS:
        policy=[]
        for s in SEEDS if tag!='BC' else [0]:
            z=collect('policies',f'{tag}-{s}',24)
            policy.append(z)
        def arr(k):return np.stack([z[k][...,:64] for z in policy])
        w=arr('w_reward')*G**np.arange(64);e=arr('e_reward')*G**np.arange(64)
        m=arr('w_active')&arr('e_active')
        a=arr('w_action')
        repeat=np.zeros_like(m)
        for act in [7,8,9,10]:
            f=(a==act)&arr('w_active')
            repeat|=f&(f.cumsum(-1)>1)
        data=dict(common=(w-e)*m,after=(w-e)*~m,w_tail=w*~m,e_tail=e*~m,repeat=w*repeat,other=w*~repeat)
        data={k:x.sum(-1).mean(-1) for k,x in data.items()}
        if tag=='BC':base=data.copy()
        data.update({'d_'+k:data[k]-base[k] for k in base})
        put(tag,64,'partition',192,{k:avg(a) for k,a in data.items()})
    write('partition')
def diagnostic():
    z=collect('actions','C',64)
    p=z['subset']
    d=z['w_done'];r=z['w_reward'];v=z['w_v']
    for h in [4,8,16,32,64]:
        env=centered(returns(z['e_reward'],z['e_done'],h).mean(-1),p)
        mc=returns(r,d,h)
        a=advantage(r,d,v,h)
        boot=returns(r,d,h,boot=v)
        out={}
        for name,x in [('MC',mc),('lambda',a),('boot',boot)]:
            rel=centered(x.mean(-1),p)
            out[name]=agree(rel,env).mean(1)
            out[name+'_pair']=agree(pairs(rel),pairs(env)).mean(1)
        out['raw']=agree(a.mean(-1),env).mean(1)
        out['center_gain']=out['lambda']-out['raw']
        out['tail_effect']=out['lambda']-out['MC']
        out['same_sign']=((a.mean(-1)>=0).all(1)|(a.mean(-1)<0).all(1))
        out['all_pos']=(a.mean(-1)>=0).all(1)
        out['all_neg']=(a.mean(-1)<0).all(1)
        put('C',h,'sign',256,{k:avg(x) for k,x in out.items()})
    write('signal')
if __name__=='__main__':forced();diagnostic();split_gap()
