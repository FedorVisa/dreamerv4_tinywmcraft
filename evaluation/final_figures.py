"""Final plates from compact exports. Run final_tables.py first."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from evaluation.final_protocol import OUT,SEEDS,read
from evaluation.final_statistics import GROUPS

FIG=Path('figures/final')
FIG.mkdir(parents=True,exist_ok=True)
ink='#172F47'
palette=['#71869A','#1C66AB','#008474']
orange='#CB562B'
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,'axes.grid':True,
    'grid.color':'#E3E9EF','text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,
    'axes.titlelocation':'left','axes.titleweight':'bold','axes.titlepad':11,'legend.frameon':False,
    'lines.linewidth':2.3,'svg.fonttype':'none','savefig.facecolor':'white','svg.hashsalt':'mini-dreamerv4'})
def panel(title,note,w=9,h=5,n=1,rows=1):
    f,ax=plt.subplots(rows,n,figsize=(w,h),squeeze=False,layout='constrained')
    f.suptitle(title,fontsize=16,x=.015,ha='left',weight='bold')
    f.supxlabel(note,fontsize=9,x=.015,ha='left',color='#47647C')
    return f,ax.ravel()
def save(f,name):
    for ext in ['png','svg']:
        f.savefig(FIG/(name+'.'+ext),dpi=260,bbox_inches='tight',pad_inches=.18)
    plt.close(f)
def data(name):
    return pd.read_csv(OUT/(name+'.csv'))
def band(ax,x,y,lo,hi,color,**kw):
    ax.fill_between(x,lo,hi,color=color,alpha=.12,lw=0)
    ax.plot(x,y,color=color,**kw)
def err(v):
    return np.array([v['mean']-v.lo,v.hi-v['mean']]).clip(min=0)
def label(k):
    return k.replace('_',' ').capitalize()
it=data('intervals').set_index(['policy','metric'])
achs=read(OUT/'summary.json')['achievements']
names=['Random','BC10000','BC + PMPO  (A997)']
for num,metric,title in [('01','ret','Mean episode return'),('02','score','Craftax achievement score')]:
    f,(ax,)=panel(title,'95% paired bootstrap intervals   /   1,000 worlds   /   A997 averages five separately evaluated heads')
    v=it.xs(metric,level=1).loc[GROUPS]
    bars=ax.bar(names,v['mean'],width=.55,yerr=err(v),color=palette,capsize=6,error_kw={'ecolor':ink})
    for bar,mean in zip(bars,v['mean']):
        ax.text(bar.get_x()+bar.get_width()/2,mean*.53,f'{mean:.3f}',ha='center',color='white',weight='bold',size=14)
    ax.set_ylim(0,v.hi.max()*1.12)
    ax.grid(axis='x',visible=False)
    save(f,num+'-'+metric)
chain=[achs[k] for k in [0,1,5,9,13,17,18,20,19]]
for keys,title,stem in [(achs,'All 22 achievements','03-rates'),(chain,'Resource and tool progression','04-progression')]:
    f,(ax,tab)=panel(title,'Success per episode (%)   /   Nominal 95% intervals   /   Zero observed events do not establish impossibility.',
                    11,10 if keys==achs else 6,2)
    y=np.arange(len(keys))
    for j,(g,col) in enumerate(zip(GROUPS,palette)):
        v=it.loc[g].loc[keys]*100
        ax.errorbar(v['mean'],y+(j-1)*.21,xerr=err(v),color=col,fmt='o',ms=4,capsize=2)
        tab.text(j,-1,g,ha='center',color=col,weight='bold')
        for k,r in enumerate(v['mean']):
            tab.text(j,k,f'{r:.2f}',ha='center',va='center',color=col)
    ax.set(yticks=y,yticklabels=[label(k) for k in keys],xlim=(-2,102),ylim=(len(y)-.45,-1.45))
    tab.set(xlim=(-.5,2.5),ylim=ax.get_ylim())
    tab.axis('off')
    for k in y[::2]:
        tab.axhspan(k-.45,k+.45,color='#F2F6F8',zorder=-1)
    save(f,stem)
for delta in [False,True]:
    f,(ax,)=panel('Paired return differences' if delta else 'Native return by training seed',
        'Each point uses 1,000 paired worlds. Intervals resample worlds within the specified training seed.')
    v=it.xs('ret',level=1).loc[[f'A997-{s}'+('-BC10000' if delta else '') for s in SEEDS]]
    ax.errorbar(v['mean'],range(5),xerr=err(v),fmt='o',ms=8,capsize=5,color=palette[2])
    ax.axvline(0 if delta else it.loc[('BC10000','ret'),'mean'],ls='--',color=palette[1],label='Zero' if delta else 'BC10000 mean')
    ax.set(yticks=range(5),yticklabels=SEEDS,ylim=(4.65,-.65),xlabel='A997 minus BC10000' if delta else 'Mean episode return')
    ax.set_xlim((-.04,.7) if delta else (0,4.7))
    ax.legend(loc='lower left')
    save(f,'06-paired' if delta else '05-seeds')
ep=data('episodes')
f,(ax,)=panel('Episode return distributions','Empirical cumulative distributions   /   A997 pools 5,000 episodes with equal weight per head.')
for g,col in zip(GROUPS,palette):
    v=np.sort(ep.loc[ep.policy.str.startswith(g),'ret'])
    ax.step(v,np.arange(1,len(v)+1)/len(v),where='post',color=col,label=g)
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.set(xlabel='Episode return',ylabel='Episodes at or below threshold')
ax.legend()
save(f,'07-distributions')
f,(ax,)=panel('Cumulative return from reset','Every episode stays in the denominator after termination. The dashed line marks step 64.')
curves=data('cumulative')
for g,col in zip(GROUPS,palette):
    ax.plot(curves.step,curves[g],color=col,label=g)
ax.axvline(64,lw=1,ls='--',color=ink)
ax.set(xlabel='Environment step',ylabel='Mean cumulative return',ylim=(0,None))
ax.legend(ncol=3,loc='lower right')
save(f,'08-cumulative')
pred=data('forecast')
for term in [False,True]:
    f,axs=panel('Termination by horizon' if term else 'Matched returns by horizon',
        '200 paired resets   /   Four WM draws per policy and start   /   Shading shows nominal 95% intervals.',12,5,3)
    for ax,g,col in zip(axs,GROUPS,palette):
        for mode,k,name,style,c in [('closed','observed' if term else 'actual','Native','-',col),
                ('closed','terminal' if term else 'predicted','Closed loop','--',orange),
                ('open','terminal' if term else 'predicted','Recorded actions',':',ink)]:
            v=pred[(pred.policy==g)&(pred['mode']==mode)]
            band(ax,np.arange(5),v[k],v[k+'_lo'],v[k+'_hi'],c,marker='o',ms=4,ls=style,label=name)
        ax.set(xticks=np.arange(5),xticklabels=v.h,title=g,xlabel='Horizon (steps)',ylim=(-.015,.58) if term else (0,7))
        if term:ax.yaxis.set_major_formatter(PercentFormatter(1))
    axs[0].set_ylabel('Episodes terminated' if term else 'Mean return')
    axs[0].legend(loc='upper left',fontsize=9)
    save(f,'11-termination' if term else '09-forecast')
f,(ax,)=panel('Error in the predicted benefit of PMPO','WM difference minus native difference at the same horizon   /   200 worlds   /   Nominal 95% intervals')
for mode,name,col in [('closed','Closed loop',orange),('open','Recorded actions',ink)]:
    v=data('gaps').query('mode == @mode')
    band(ax,np.arange(5),v['mean'],v.lo,v.hi,col,marker='o',label=name)
ax.axhline(0,color='#87929D',lw=1)
ax.set(xticks=np.arange(5),xticklabels=v.h,xlabel='Horizon (steps)',ylabel='Prediction gap in return units')
ax.legend()
save(f,'10-gap')
f,(ax,)=panel('Contributions to the return difference','A997 minus BC10000   /   Each achievement adds one point. Health contributes 0.1 per unit. Nominal 95% intervals.',10,10)
v=it.loc['A997-BC10000'].loc[achs+['health']].sort_values('mean')
ax.barh(range(len(v)),v['mean'],color=np.where(v['mean']<0,orange,palette[2]),xerr=err(v),error_kw={'ecolor':ink,'lw':1,'capsize':2})
ax.set(yticks=range(len(v)),yticklabels=[label(k) for k in v.index],xlabel='Mean contribution to return')
ax.axvline(0,color=ink,lw=1)
save(f,'12-components')
v=data('ablations').rename(columns={'delta':'mean'})
f,(ax,)=panel('Earlier ablations on diagnostic worlds','Each row uses its own control. * Bonferroni intervals for four contrasts. Other intervals are nominal 95%.',11,6)
for i,r in v.iterrows():
    ax.plot([r.lo,r.hi],[i,i],color=palette[1])
    ax.scatter(r['mean'],i,s=55,color=palette[2],zorder=3)
ax.axvline(0,color=ink,lw=1)
ax.set(yticks=range(len(v)),yticklabels=[f'{r.series}    {r.method} vs {r.control}'+(' *' if 'Bonf' in r.interval else '') for _,r in v.iterrows()],xlabel='Difference in native episode return')
ax.invert_yaxis()
save(f,'13-ablations')
v=data('training')
f,axs=panel('Original PMPO training from BC10000','Five training seeds   /   Non-overlapping 25-update means   /   Shading spans the observed seed range.',11,7,2,2)
for ax,k,title in zip(axs,['predicted_return','kl','value_loss','entropy'],['Imagined return (H16)','KL to BC (nats)','Value cross-entropy','Policy entropy (nats)']):
    a=v.pivot(index='step',columns='seed',values=k)
    assert a.shape==(1000,5) and np.isfinite(a).all().all()
    z=a.groupby((a.index-1)//25).mean()
    band(ax,np.arange(25,1001,25),z.mean(axis=1),z.min(axis=1),z.max(axis=1),palette[2])
    ax.set(title=title,xlabel='Actor update')
save(f,'14-training')
