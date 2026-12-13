"""Exploratory follow-up fixed after observing very few top-4 SLEEP actions."""
from experiments.signal.signal_diagnostics_experiment import *
def main():
    check()
    spec=dict(reason='SLEEP in BC top four once among 256; high model survival; investigate both separately',
        branch='force SLEEP vs argmax non-SLEEP on 256 + 64, BC thereafter, 8 draws, same keys as 2.1, H4:64, no native filtering before rollout',
        statistics='eligible vs ineligible; also partition H64 optimism before and after the first terminal and repeated placement contributions using saved data',
        protocol=sha(R/'protocol.json'))
    plan=R/'exploratory.json'
    if plan.exists():assert read(plan)==spec
    else:dump(plan,spec)
    t=time.perf_counter()
    model=train.load_model(MODEL);prior=bc.load_policy(BC,MH)[0];v=load('C',SEEDS[0])[1]
    ctx,state,rows=cache()
    for i in list(range(64))+list(range((len(rows)-64)//4,(len(rows)+3)//4)):
        p=R/'extra'/f'{i:03}.npz'
        if p.exists():continue
        c,s,h,prob=inputs(model,prior,ctx,state,i,8,631000)
        choices=np.where(np.arange(17)==6,-1,prob).argmax(1)
        z={}
        for tag,act in [('sleep',np.full(4,6)),('alt',choices)]:
            f=np.repeat(act,8)[None].astype(np.int32)
            for wm in [False,True]:
                out=rollout(model,prior,v,prior,c,s,h,701000+i+500*wm,64,wm,f)
                np.testing.assert_array_equal(out['action'][:,0],f[0])
                for k in ('action','reward','active','done'):z[f'{tag}_{int(wm)}_{k}']=pack(out,8)[k]
        save(p,**z,probs=prob,choices=choices)
        flush(i,t)
    dump(R/'extra.json',dict(seconds=time.perf_counter()-t))
if __name__=='__main__':main()
