"""Post hoc decomposition of observed returns. No modified rewards or fitting."""
import numpy as np
from experiments.sampling.improvements_stats import RUN,ORDER,SEEDS,read,table,dump,interval,contrasts

def main():
    dest=RUN/'analysis'
    data=read(dest/'results.json')
    names=data['names']
    rows=np.genfromtxt(dest/'episodes.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    arrays={}
    details=[]
    for arm in ORDER:
        sub=rows[rows['arm']==arm]
        sleep=[]
        wake=[]
        for seed in ([0] if arm=='BC' else SEEDS):
            for b in range(10):
                with np.load(RUN/'real'/f'{arm}-{seed}'/f'wave-{b}.npz') as z:
                    sleep.extend(((z['action']==6)&z['active']).sum(0))
                    wake.extend(z['first'][:,names.index('wake_up')])
        count=sum(sub[k] for k in names)
        residual=sub['ret']-count
        assert np.allclose(residual,np.round(residual,1),atol=1e-5)
        metrics=dict(ret=sub['ret'],first64=sub['r64'],tail=sub['tail'],wake_up=sub['wake_up'],
                     wake_by64=(np.array(wake)>0)&(np.array(wake)<=64),sleep_command=np.asarray(sleep)>0,
                     other_achievements=count-sub['wake_up'],health=residual,
                     wood_pickaxe=sub['make_wood_pickaxe'],stone_pickaxe=sub['make_stone_pickaxe'],
                     repeated_table=sub['table']>=2,repeated_furnace=sub['furnace']>=2)
        arrays[arm]=np.broadcast_to(np.stack(list(metrics.values()),-1).reshape(-1,300,len(metrics)),(5,300,len(metrics)))
        details.append(dict(arm=arm,**{k:float(v.mean()) for k,v in metrics.items()}))
    table(dest/'decomposition.csv',details)
    effects=contrasts(arrays)
    rng=np.random.default_rng(411)
    saved={}
    for _ in range(40):
        weights=rng.multinomial(300,np.full(300,1/300),size=500)/300
        seeds=rng.multinomial(5,np.full(5,.2),size=500)/5
        sims={}
        for arm,a in arrays.items():
            batch=(weights@a.transpose(1,0,2).reshape(300,-1)).reshape(500,5,-1)
            sims[arm]=(batch*seeds[:,:,None]).sum(1)
        for k,v in contrasts(sims).items(): saved.setdefault(k,[]).append(v)
    out={}
    for key,v in effects.items():
        ci=interval(np.concatenate(saved[key]))
        out[key]={k:dict(delta=float(v[:,:,j].mean()),ci=ci[j],seed=v[:,:,j].mean(1).tolist()) for j,k in enumerate(metrics)}
        np.testing.assert_allclose(out[key]['ret']['delta'],data['effects'][key]['delta'],atol=1e-8)
        if key in ['C-BC','A-BC','balanced','warmup','C-A','D-B']:
            print(key,[(k,round(x['delta'],3),np.round(x['ci'],3).tolist()) for k,x in out[key].items() if k in ['first64','tail','wake_up','other_achievements','health','wood_pickaxe']])
    dump(dest/'exploratory.json',out)

if __name__=='__main__': main()
