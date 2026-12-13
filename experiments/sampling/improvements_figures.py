"""Summary charts from immutable payloads. Does not load models."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from experiments.sampling.improvements_stats import RUN,ORDER,SEEDS,NAMES,read,dump,table,sha

FIG=RUN/'figures'
COL=dict(zip(ORDER,['#474e5e','#2563ae','#c65d12','#008277','#923d94','#7eace1','#eea146']))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titlelocation':'left','axes.titleweight':'bold','axes.grid':True,
                     'grid.alpha':.22,'axes.axisbelow':True,'figure.dpi':115})

def save(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=165,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def training():
    summaries=[]
    traces={}
    samples=[]
    advantages={}
    for arm in 'ABCD':
        for seed in SEEDS:
            run=RUN/'train'/str(seed)/arm
            data=read(run/'complete.json')
            assert data['protocol']==sha(RUN/'protocol.json')
            for phase,d in data['sampling'].items():
                samples.append(dict(arm=arm,seed=seed,phase=phase,early=d['early'],early_batch=d['early_batch'],
                    unique=d['unique'],short=sum(d['length_counts'][:32])/sum(d['length_counts']),**d['present']))
            curves=[]
            for point in (['500','1000','1500'] if arm in 'AB' else ['warmup','500','1000']):
                p=run/point
                verify=read(p/'verified.json')
                assert verify['frozen']==read(RUN/'trained.json')['frozen']
                x=np.genfromtxt(p/'updates.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
                assert len(x)==500
                assert all(np.isfinite(x[k]).all() for k in x.dtype.names if k!='phase')
                assert int(x['active_transitions'].sum())==verify['active']
                if point=='500' or point=='warmup': assert abs(x['kl'][0])<1e-6
                if point=='warmup': assert np.max(np.abs(x['kl']))<1e-6 and np.all(x['actor_grad_norm']==0)
                with np.load(p/'advantages.npz') as z:
                    adv=z['adv'][z['valid']]
                    assert len(adv)==verify['active']
                    if point in ['500','1000']: advantages.setdefault(arm,[]).append(adv)
                summaries.append(dict(arm=arm,seed=seed,point=point,seconds=verify['seconds'],active=verify['active'],
                        **{k:float(x[k][-100:].mean()) for k in x.dtype.names if k not in ('phase','step')}))
                curves.append(x)
            traces.setdefault(arm,[]).append(np.concatenate(curves))
    table(RUN/'analysis'/'training.csv',summaries)
    table(RUN/'analysis'/'sampling.csv',samples)
    fig,axs=plt.subplots(4,3,figsize=(14,12),layout='constrained')
    metrics=dict(predicted_return='Модельный return H16',pmpo='PMPO без KL',kl='KL к BC, нат',
        entropy='Энтропия, нат',actor_grad_norm='Норма градиента actor',positive_fraction='Доля A ≥ 0',
        value_loss='Two-hot loss',mae='MAE к λ-цели',ev='Объяснённая дисперсия λ-целей',
        mean_value='V до обновления',mean_lambda_return='λ-возврат',done_fraction='Доля завершений H16')
    for ax,(k,label) in zip(axs.ravel(),metrics.items()):
        for arm,runs in traces.items():
            w=np.array([v[k] for v in runs]).reshape(5,-1,50).mean(2)
            steps=np.arange(25,1500,50)-(500 if arm in 'CD' else 0)
            valid=steps>0 if k in ['actor_grad_norm','kl','pmpo'] else steps>-501
            ax.plot(steps[valid],w.mean(0)[valid],c=COL[arm],label=arm,lw=1.5)
            ax.fill_between(steps[valid],w.min(0)[valid],w.max(0)[valid],color=COL[arm],alpha=.1)
        ax.axvline(0,color='#848484',lw=.8)
        ax.set_title(label,fontsize=11)
    axs[0,0].legend(ncol=4,fontsize=8)
    fig.suptitle('Обучение  ·  среднее по 5 seed и диапазон  ·  окна 50 шагов',weight='bold')
    fig.supxlabel('Шаг actor. Отрицательные шаги соответствуют warmup C и D')
    save(fig,'training')
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for arm,v in advantages.items():
        data=np.concatenate(v)
        q=np.linspace(.001,.999,501)
        ax.plot(np.quantile(data,q),q,c=COL[arm],label=arm)
    ax.set_xscale('symlog',linthresh=.01)
    ax.set(title='Преимущество на активных шагах',xlabel='A, симметричная логарифмическая шкала',ylabel='Накопленная доля')
    ax.legend()
    for i,arm in enumerate('ABCD'):
        d=[r for r in samples if r['arm']==arm and r['phase']=='main1000']
        for j,k in enumerate(['early','wood_pickaxe','stone_pickaxe','iron_pickaxe','short']):
            y=100*np.array([r[k] for r in d])
            x=j+.19*(i-1.5)
            bx.bar(x,y.mean(),width=.17,color=COL[arm],label=arm if j==0 else '')
            bx.scatter(np.full(5,x),y,s=9,color='#222b38')
    bx.set_xticks(range(5),['Без кирок','Дерев.\nкирка','Каменная\nкирка','Железная\nкирка','<32 кадров'])
    bx.set(title='Стартовые состояния, первые 1000 шагов',ylabel='% выборок')
    bx.legend(ncol=4,fontsize=8)
    save(fig,'contexts-advantages')

def probe():
    p=read(RUN/'probe'/'results.json')['records']
    rows=[]
    for tag,v in p.items():
        if tag=='BC': continue
        arm,seed,point=tag.split('-')
        rows.append(dict(arm=arm,seed=int(seed),point=point,**v['all'],early_mae=v['early']['mae'],
                         late_mae=v['late']['mae'],predicted_return=v.get('predicted_return'),delta=v.get('paired'),
                         early_delta=v.get('early_delta'),late_delta=v.get('late_delta')))
    table(RUN/'analysis'/'probe.csv',rows)
    fig,axs=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    for ax,k,title in zip(axs,['mae','ev','bias'],['MAE','Объяснённая дисперсия','Смещение V − MC']):
        ax.axhline(p['BC']['initial'][k],linestyle=':',color=COL['BC'],label='V = 0')
        for arm in 'ABCD':
            points=['warmup','500','1000'] if arm in 'CD' else ['500','1000','1500']
            vals=np.array([[r[k] for r in rows if r['arm']==arm and r['point']==a] for a in points])
            x=[0 if a=='warmup' else int(a) for a in points]
            ax.plot(x,vals.mean(1),marker='o',label=arm,c=COL[arm])
            ax.fill_between(x,vals.min(1),vals.max(1),alpha=.12,color=COL[arm])
        ax.set(title=title,xlabel='Шаг actor',xticks=[0,500,1000,1500])
    axs[0].legend(fontsize=8,ncol=2)
    fig.suptitle('Критик на фиксированных продолжениях BC  ·  MC H16 без bootstrap',weight='bold')
    save(fig,'critic-mc')

def real():
    d=read(RUN/'analysis'/'results.json')
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    for i,arm in enumerate(ORDER):
        x=d['arms'][arm]['ret']
        lo,hi=d['intervals'][arm]['ret']
        ax.errorbar(x,i,xerr=[[x-lo],[hi-x]],marker='o',color=COL[arm],capsize=4,lw=2)
        ax.text(hi+.012,i,f'{x:.3f}',va='center',fontsize=9)
        if i:
            vals=d['effects'][arm+'-BC']['per_seed']
            bx.plot(range(5),vals,marker='o',linestyle='--' if i>4 else '-',color=COL[arm],label=arm)
    ax.set_yticks(range(7),ORDER)
    ax.invert_yaxis()
    ax.margins(x=.18)
    ax.axvline(d['arms']['BC']['ret'],ls=':',color=COL['BC'])
    ax.set(title='Средний return и 95% ДИ',xlabel='Полный эпизод')
    bx.axhline(0,color=COL['BC'],lw=1)
    bx.set_xticks(range(5),SEEDS)
    bx.set(title='Разница с BC на тех же мирах',xlabel='Seed обучения')
    bx.legend(ncol=3,fontsize=8)
    save(fig,'returns')
    fig,ax=plt.subplots(figsize=(10,8),layout='constrained')
    a=100*np.array([[d['arms'][arm][k] for arm in ORDER] for k in d['names']])
    ax.grid(False)
    ax.imshow(np.sqrt(a),cmap='Blues',aspect='auto',vmin=0,vmax=10)
    for (i,j),v in np.ndenumerate(a): ax.text(j,i,f'{v:.2f}',ha='center',va='center',color='white' if v>35 else '#162b44',fontsize=9)
    ax.set_xticks(range(7),ORDER)
    ax.xaxis.tick_top()
    ax.set_yticks(range(22),d['names'])
    ax.set_title('Доля эпизодов с достижением, %  ·  цвет по квадратному корню частоты',pad=16)
    save(fig,'achievements')
    with np.load(RUN/'analysis'/'curves.npz') as z:
        fig,(ax,bx)=plt.subplots(1,2,figsize=(12,4),layout='constrained')
        for arm in ORDER:
            t=np.arange(1,len(z[arm])+1)
            for a,x in [(ax,z[arm]),(bx,z[arm]-z['BC'])]:
                a.plot(t,x,c=COL[arm],label=arm,ls='--' if arm.endswith('1500') else '-')
        ax.set(title='Накопленный return',xlabel='Шаг среды')
        bx.set(title='Разница с BC за первые 256 шагов',xlabel='Шаг среды',xlim=(0,256))
        ax.legend(ncol=2,fontsize=8)
        save(fig,'cumulative')

def main():
    FIG.mkdir(exist_ok=True)
    (RUN/'analysis').mkdir(exist_ok=True)
    training()
    probe()
    real()

if __name__=='__main__': main()
