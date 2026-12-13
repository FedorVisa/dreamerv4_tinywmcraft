"""Independent, draw-by-draw readback of forecasts and matched native prefixes."""
import csv
from pathlib import Path
import numpy as np
from evaluation.final_protocol import ROOT, OUT, H, NAMES, C, locked, dump, sha, read

def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def main():
    digest=locked()
    table={(r['policy'],r['mode'],int(r['h'])):r for r in rows(OUT/'forecast.csv')}
    results={}
    for mode in ('closed','open'):
        for name in NAMES:
            draws=[]
            for path in sorted((ROOT/mode/name).glob('*.npz')):
                start=int(path.stem)
                base=start-start%C['batch']
                with np.load(path) as a,np.load(ROOT/'native'/name/f'{base:04d}.npz') as z:
                    assert str(a['protocol'])==str(z['protocol'])==digest
                    actions=a['action']
                    real=z['action']
                    length=z['length']
                    raw=a['raw_reward'].astype(float)
                    hit=a['hit']
                    prob=a['prob'].astype(float)
                    reward=z['reward'].astype(float)
                    for j,w in enumerate(a['worlds']):
                        k=start-base+j
                        assert z['worlds'][k]==w
                        per_world=[]
                        for d in range(C['draws']):
                            events=np.flatnonzero(hit[:,j,d])
                            terminal=events[0]+1 if len(events) else H+1
                            cut=terminal
                            if mode=='open':
                                cut=min(cut,length[k])
                                np.testing.assert_array_equal(actions[:length[k],j,d],real[:H,k][:length[k]])
                            per_world.append([[raw[:min(cut,h),j,d].sum(),reward[:min(length[k],h),k].sum(),
                                terminal<=h,length[k]<=h,1-np.prod(1-prob[:h,j,d])] for h in C['horizons']])
                        draws.append(np.mean(per_world,axis=0))
            results[name,mode]=np.array(draws)
        results['A997',mode]=np.concatenate([results[name,mode] for name in NAMES[2:]])
    from scipy.stats import spearmanr,pearsonr
    errors=[]
    for (name,mode),x in results.items():
        for j,h in enumerate(C['horizons']):
            row=table[name,mode,h]
            y=x[:,j]
            diff=y[:,0]-y[:,1]
            metrics=dict(zip(['predicted','actual','terminal','observed','soft'],y.mean(0)))
            metrics.update(mae=np.mean(abs(diff)),bias=np.mean(diff),rmse=np.sqrt(np.mean(diff**2)))
            if np.std(y[:,0]) and np.std(y[:,1]):
                metrics.update(pearson=pearsonr(y[:,0],y[:,1]).statistic,
                               spearman=spearmanr(y[:,0],y[:,1]).statistic)
            errors.extend(abs(v-float(row[k])) for k,v in metrics.items())
    assert max(errors)<1e-10
    records=read(OUT/'verification.json')
    assert len(records['replays'])>=70
    for name in NAMES[:3]:
        with np.load(ROOT/'replay'/f'{name}.npz') as r,np.load(ROOT/'native'/name/'0000.npz') as z:
            np.testing.assert_array_equal(r['action'],z['action'][:z['length'][0],0])
            assert len(r['rgb'])==len(r['action'])+1
    out=dict(protocol=digest,forecast_rows=len(table),checks=len(errors),max_error=float(max(errors)),
             reference=sha(OUT/'forecast.csv'),replay_cases=len(records['replays']))
    dump(OUT/'forecast_check.json',out)
    print(out)

if __name__=='__main__':
    main()
