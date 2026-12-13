"""Build compact, separate exports from packaged measurements only."""
from pathlib import Path
import pandas as pd
from evaluation.final_protocol import read,OUT,SEEDS,ROOT,sha
from evaluation.final_statistics import table,GROUPS

def ablations():
    rows=[]
    def add(series,arm,ref,change,budget,ret,score,delta,ci,adjusted=False):
        rows.append(dict(series=series,method=arm,control=ref,change=change,
            seeds=1 if series=='Pilot' else 5,worlds=20 if series=='Pilot' else 300,
            planned_per_seed=budget,ret=ret,score=score,delta=delta,lo=ci[0],hi=ci[1],
            interval='Bonferroni 4' if adjusted else 'nominal 95%'))
    pilot=read('results/ablations/horizon/result.json')
    e=pilot['paired_comparisons']['H8-1000 minus H16-1000']
    m=pilot['summary']['H8-1000']
    add('Pilot','H8-1000','H16-1000','Shorter horizon at equal updates',128000,
        m['mean_return'],m['achievement_score'],e['mean'],e['world_bootstrap95'])
    first=read('results/sampling/results.json')
    for arm,change in [('B','Balanced starts'),('C','500 critic warmup steps')]:
        m=first['arms'][arm]
        e=first['effects'][arm+'-A']
        add('S1',arm,'A',change,256000 if arm=='B' else 384000,m['ret'],m['score'],e['delta'],e['ci'])
    third=pd.read_csv('results/series3/summary.csv').set_index('method')
    effects=pd.read_csv('results/series3/effects.csv').set_index(['method','reference'])
    for arm,ref,change in [('A1500','A997','500 extra updates'),('G990','A997','Discount 0.990'),
            ('G970','A997','Discount 0.970'),('K4-Control','A997','Four starts x four draws'),
            ('K4-LOO','K4-Control','First-step leave-one-out'),('K4-LOO-CRN','K4-LOO','Common random numbers')]:
        e=effects.loc[arm,ref]
        m=third.loc[arm]
        ci=(e.adj_lo,e.adj_hi) if e.primary else (e.lo,e.hi)
        add('S3',arm,ref,change,384000 if arm=='A1500' else 256000,m.ret,m.score,e.ret,ci,e.primary)
    table(OUT/'ablations.csv',rows)

def compute():
    times=read('results/compute_sources.json')
    def elapsed(key):
        return sum(v['seconds'] for k,v in times.items() if key in k and 'seconds' in v)
    rows=[]
    def add(group,stage,kind,seconds,batch,updates='',count='',peak='',source='compute_sources.json'):
        rows.append(dict(group=group,stage=stage,gpu='RTX 5070',timing_scope=kind,
            seconds=round(seconds,6),batch=batch,updates=updates,work=count,peak_jax_bytes=peak,source=source))
    add('Selected','Tokenizer + HUD head','training trace elapsed',elapsed('joint_aux'),256,9000,'2304000 frame draws')
    add('Selected','HUD decoder','training trace elapsed',elapsed('decoder-probe'),256,9000,'2304000 frame draws')
    wm=read('results/world_model/training.json')
    add('Selected','World model','fit only',wm['fit_s'],64,19000,'500000 offline transitions reused',
        max(v['jax']['peak_bytes_in_use'] for v in read('results/world_model/memory-report.json').values() if 'jax' in v),
        'world_model/training.json + memory-report.json')
    bc=read('results/behavior_cloning/bc10000/result.json')
    add('Selected','BC10000','fit only',bc['fit_s'],64,10000,'19531239 supervised targets',bc['memory']['jax']['peak_bytes_in_use'],'behavior_cloning/bc10000/result.json')
    df=pd.read_csv('results/sampling/training.csv')
    chosen=(df.arm=='A') & df.point.isin(['500','1000'])
    assert chosen.sum()==10
    for group,tag,x in [('Selected','Original PMPO x 5',df[chosen]),('Research','S1 other blocks',df[~chosen])]:
        add(group,tag,'training blocks with checks',x.seconds.sum(),16,
            f"{(x.point!='warmup').sum()*500} actor / {len(x)*500} value",f'{x.active.sum()} active imagined',
            '' if group=='Selected' else max(v.get('peak',0) for v in times.values()),'sampling/training.csv + compute_sources.json (whole S1 peak)')
    add('Research','S1 native','evaluation with replay',elapsed('/real/'),30,0,'1525632 active native',source='sampling/verification.json + compute_sources.json')
    add('Research','S1 probe','evaluation',elapsed('/probe/'),16,0)
    counts=read('results/signal/verification.json')['counts']
    for name,key,b in [('actions','experiment-1797083164',32),('policies','experiment-1797085879',32),
                       ('terminal','experiment-1797089350',32),('extra','extra-',32),('sleep','sleep-179708476',30)]:
        v=counts[name]
        add('Research','S2 '+name,'successful evaluation process wall',elapsed(key),b,0,
            f'{v[0]} native / {v[1]} WM active' if isinstance(v,list) else f'{v} native',
            source='signal/verification.json + compute_sources.json')
    v=read('results/series3/verification.json')
    t=v['train']
    add('Research','S3 new fits','training blocks with checks',t['seconds'],16,35000,t['active'],t['peak'],'series3/verification.json')
    add('Research','S3 native','evaluation with replay',v['seconds'],30,0,v['steps'],source='series3/verification.json')
    for stage in ['calibration','probe','diagnostics']:
        add('Research','S3 '+stage,'process wall including serialization retry' if stage=='calibration' else 'evaluation process wall',
            elapsed('/logs/'+stage+'-'),'varies',0)
    for k,b in [('native',40),('forecast',40)]:
        a=read((ROOT if (ROOT/'forecast.json').exists() else OUT)/(k+'.json'))
        add('Final',k,'evaluation wall including loading and JIT',a['seconds'],b,0,
            str(a['active'])+(' active' if k=='native' else ' active / 1433600 generated'),
            a['peak_jax_bytes'],'final/'+k+'.json')
    table(Path('results/compute_summary.csv'),rows)
    print(pd.DataFrame(rows).groupby('group').seconds.sum())

def compact():
    it=pd.read_csv(OUT/'intervals.csv').set_index(['policy','metric'])
    def subset(which,metrics):
        return [dict(policy=name,**{k+'_'+col:it.loc[(name,k),col] for k in metrics for col in ['mean','lo','hi']})
                for name in which]
    table(OUT/'main.csv',subset(GROUPS+['A997-BC10000'],['ret','score','length']))
    table(OUT/'achievements.csv',[dict(achievement=k,**{name+'_'+col:it.loc[(name,k),col]
        for name in GROUPS+['A997-BC10000'] for col in ['mean','lo','hi']}) for k in read(OUT/'summary.json')['achievements']])
    table(OUT/'seeds.csv',subset([f'A997-{s}'+suffix for s in SEEDS for suffix in ('','-BC10000')],['ret','score','length']))

if __name__=='__main__':
    if (ROOT/'forecast.json').exists():
        from shutil import copyfile
        assert sha(ROOT/'protocol.json')==read(OUT/'verification.json')['protocol']
        for name in ['protocol.json','protocol.sha256','native.json','forecast.json']:
            if not (OUT/name).exists() or sha(ROOT/name)!=sha(OUT/name):
                copyfile(ROOT/name,OUT/name)
    ablations()
    compute()
    compact()
