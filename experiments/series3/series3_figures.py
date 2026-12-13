"""Report plates from verified arrays only."""
from experiments.series3.series3_stats import *
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
F=R/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.spines.bottom':False,'axes.grid':True,'grid.alpha':.22,'axes.axisbelow':True,
    'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlepad':11,'axes.labelcolor':'#284158',
    'text.color':'#122e44','xtick.color':'#36566a','ytick.color':'#36566a','legend.frameon':False,'svg.fonttype':'none',
    'lines.linewidth':2,'savefig.facecolor':'white','axes.facecolor':'#fafbfd'})
colors=['#737f90','#142f4b','#007c83','#d36329','#9060a9','#bd3d69','#275bbb','#7b8b32','#a66924','#4795ae']
C=dict(zip(M,colors));G=M[4:8];base=M[1:4];S=base+M[5:7]+['A1500']
def get(k):return pd.read_csv(A/(k+'.csv'),low_memory=False)
def fig(title,sub,n=1,rows=1,width=10,height=5.5):
    f,ax=plt.subplots(rows,n,figsize=(width,height),squeeze=False)
    f.subplots_adjust(left=.1,right=.965,top=1-.94/height,bottom=.68/height,wspace=.31,hspace=.46)
    f.text(.045,1-.34/height,title,weight='bold',fontsize=15)
    f.text(.045,1-.63/height,sub,fontsize=9.6,color='#425e73')
    return f,ax.ravel()
def finish(f,key):
    for ext in ['png','svg']:f.savefig(F/(key+'.'+ext),dpi=300,bbox_inches='tight',pad_inches=.22)
    plt.close(f)
def matrix(ax,x,labels,cols,fmt='.2f',scale=False):
    a=x.copy()
    if scale:a=(a-a.min(0))/np.maximum(np.ptp(a,axis=0),1e-10)
    else:a=(a-a.min())/max(np.ptp(a),1e-10)
    ax.grid(False)
    ax.imshow(a,aspect='auto',cmap=LinearSegmentedColormap.from_list('ink',['#eef5f8','#80c6c2','#194c68']),vmin=0,vmax=1)
    ax.set_xticks(range(len(cols)),cols);ax.xaxis.tick_top()
    ax.set_yticks(range(len(labels)),labels)
    for (i,j),v in np.ndenumerate(x):
        ax.text(j,i,format(v,fmt),ha='center',va='center',color='white' if a[i,j]>.69 else '#102d45')
def forest(k,field,title,sub,df,ref=None):
    f,(ax,)=fig(title,sub,height=5.65)
    f.subplots_adjust(left=.21,right=.78)
    if ref is not None:ax.axvline(ref,color='#82909e',ls='--',lw=1.2)
    for i,(tag,r) in enumerate(df.iterrows()):
        val=r[field];lo,hi=(r.score_lo,r.score_hi) if field=='score' else (r.lo,r.hi)
        ax.plot([lo,hi],[i,i],color=C[tag],lw=2.2)
        ax.scatter(val,i,color=C[tag],s=61,edgecolor='white',zorder=4)
        ax.text(1.04,i,f'{val:.3f}   [{lo:.3f}, {hi:.3f}]',transform=ax.get_yaxis_transform(),va='center',fontsize=9)
    ax.set_yticks(range(len(df)),df.index);ax.set_ylim(len(df)-.5,-.5)
    ax.set_xlabel('Разница средних' if k.startswith('02') else 'Средняя награда за эпизод' if field=='ret' else 'Achievement score')
    finish(f,k)
def lines(ax,df,names,keys=None):
    for name in names:ax.plot(df.index,df[name],label=name,color=C[name])
def make():
    d=get('summary').set_index('method').loc[M]
    e=get('effects');se=get('by-seed')
    forest('01-return','ret','Полная награда в Craftax','300 общих миров  ·  5 обучений на метод  ·  одна общая BC  ·  номинальные 95% ДИ',d,d.loc['BC','ret'])
    forest('02-deltas','ret','Разница с исходным PMPO','Номинальные парные 95% ДИ  ·  вертикаль соответствует A997',e[e.reference=='A997'].set_index('method').loc[M[2:]],0)
    f,(ax,)=fig('Разброс между обучениями','Средняя награда на одних и тех же 300 мирах  ·  BC = одна общая политика',height=5.3)
    f.subplots_adjust(left=.21)
    matrix(ax,se[se.method!='BC'].pivot(index='method',columns='seed',values='ret').loc[M[1:]].values,M[1:],SEEDS,'.3f')
    finish(f,'03-seeds')
    forest('04-score','score','Достижения в Craftax','Геометрическая агрегация 22 частот внутри seed, затем среднее по seed  ·  95% ДИ',d,d.loc['BC','score'])
    tr=get('training')
    for num,title,fields in [('05','Обучение двух голов',[('actor_loss','Потери PMPO с KL'),('value_loss','Потери критика')]),
                            ('06','Отклонение от BC и неопределённость действий',[('kl','KL(π ‖ BC), нат'),('entropy','Энтропия, нат')])]:
        f,axes=fig(title,'Средние по пяти seed и блокам из 50 обновлений  ·  общая часть до шага 1000',2,2,width=12,height=8.6)
        for i,names in enumerate([base+['A-sync'],G]):
            for j,(key,label) in enumerate(fields):
                ax=axes[2*i+j]
                block=tr[tr.method.isin(names)].groupby(['method',((tr.step-1)//50+1)*50])[key].mean().unstack(0)
                lines(ax,block,names);ax.set_title(label);ax.set_xlabel('Обновления')
                if j==0:
                    ax.margins(y=.24)
                    ax.legend(ncol=4,fontsize=8,loc='upper center',handlelength=1.1,columnspacing=.8)
        finish(f,num+'-training')
    f,(ax,)=fig('Оценка ценности при разном γ','Среднее V по активным модельным переходам  ·  полоса показывает диапазон пяти seed')
    for a in base:
        t=tr[tr.method==a]
        x=t.groupby([((t.step-1)//25+1)*25,'seed']).mean_value.mean().unstack()
        ax.plot(x.index,x.mean(axis=1),color=C[a],label=a)
        ax.fill_between(x.index,x.min(axis=1),x.max(axis=1),color=C[a],alpha=.14)
    ax.set(xlabel='Обновления',ylabel='V');ax.legend()
    finish(f,'07-value')
    f,axes=fig('Распределение advantage','Все активные переходы  ·  доля на интервал 0,01  ·  крайние интервалы включают хвосты',2,width=12)
    with np.load(A/'hist.npz') as z:
        for ax,names in zip(axes,[base,G]):
            for a in names:
                u=z['hist'][M.index(a)-1]
                ax.plot(z['bins'][:-1]+.005,u/u.sum(),color=C[a],label=a,lw=1.6)
            ax.set(yscale='log',xlabel='Advantage',ylabel='Доля переходов');ax.legend(fontsize=8)
    finish(f,'08-advantage')
    gr=get('group-summary').set_index('method').loc[G]
    gr['cosine']=get('gradients').groupby('method').cosine.mean()
    f,(ax,)=fig('Что меняется при группировке','Доли в процентах, кроме σ и косинуса  ·  цвет нормирован отдельно по столбцам',width=11,height=4.4)
    f.subplots_adjust(left=.19,top=.66)
    vals=gr[['different','same_sign','flip_first','flip_all','sd_g0','cosine']].values.copy();vals[:,:4]*=100
    matrix(ax,vals,G,['Разные\nдействия','Единый\nзнак','Смена знака\nна старте','Смена знака\nв целом','σ внутри\nгруппы','Косинус\nградиентов'],'.3f',True)
    finish(f,'09-group')
    c=read(A/'calibration-curves.json')
    f,axes=fig('Калибровка вероятности смерти','Точки по фиксированным интервалам риска с ≥ 10 примерами  ·  пунктир — идеальная калибровка',2,width=11)
    for ax,key,title in zip(axes,['offline|observed','A997|real'],['50 отложенных потоков','A997 на реальных кадрах']):
        for name,color in [('original',C['A997']),('bias',C['G970'])]:
            b=np.array(c[key+'|all|'+name]['curve']);b=b[(b[:,2]>=10)&(b[:,3]>0)]
            ax.plot(b[:,3],b[:,4],marker='o',ms=4,color=color,label=name)
        ax.plot([1e-6,1],[1e-6,1],ls='--',lw=1,color='gray')
        ax.set(xscale='log',yscale='symlog',ylim=(-.00001,1.3),xlim=(1e-6,1.3),xlabel='Средний прогноз',ylabel='Частота смерти')
        ax.set_yscale('symlog',linthresh=.0001);ax.set_title(title);ax.legend(fontsize=8)
    finish(f,'10-calibration')
    su=get('survival').query("method=='A997' and transform=='original'")
    f,axes=fig('Вероятность завершения от начала игры','A997  ·  1500 эпизодов  ·  слева полный масштаб, справа увеличены модельные прогнозы',2,width=11)
    for j,ax in enumerate(axes):
        for mode,label,col in [('closed','Свободная WM',C['G970']),('real','Реальные кадры',C['A997']),('open','Действия из игры',C['G990'])]:
            v=su[su['mode']==mode]
            ax.plot(v.h,100*v.soft,marker='o',ms=4,label=label,color=col)
        if not j:ax.plot(v.h,100*v.actual,color=C['K4-LOO'],marker='o',label='Craftax')
        ax.set(xlabel='Горизонт, шаги',ylabel='Вероятность, %',xticks=[4,16,32,64,96,128]);ax.legend(fontsize=8)
    finish(f,'11-survival')
    f,(ax,)=fig('Откуда берётся разница с BC','Арифметическое разложение полной награды  ·  без изменения награды среды',height=5.6)
    f.subplots_adjust(left=.21)
    y=np.arange(len(M)-1)
    for k,j,l,col in [('wake_up',-.16,'Пробуждение',C['G970']),('without',.16,'Остальная награда',C['G990'])]:
        ax.barh(y+j,d[k].values[1:]-d[k].iloc[0],height=.29,color=col,label=l)
    ax.scatter(d.ret.values[1:]-d.ret.iloc[0],y,color=C['A997'],marker='D',label='Сумма',s=30)
    ax.set_yticks(y,M[1:]);ax.invert_yaxis();ax.set_xlabel('Разница с BC');ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.12))
    finish(f,'12-sleep')
    f,axes=fig('Накопленная награда','Среднее по всем эпизодам  ·  после завершения сохраняется последняя сумма',2,width=12)
    curves=get('curves');curves.index+=1
    for ax,names in zip(axes,[['BC',*base,'A1500'],['BC','A997',*G]]):
        lines(ax,curves.loc[:320],names);ax.legend(fontsize=8,ncol=2);ax.set(xlabel='Шаг игры',ylabel='Сумма наград',ylim=(-.1,4.6))
    finish(f,'13-time')
    f,(ax,)=fig('Частота достижений','Процент эпизодов  ·  цвет нормирован внутри столбца  ·  железо и алмаз не получены',width=12,height=6)
    f.subplots_adjust(left=.19,top=.76)
    matrix(ax,100*d[['collect_wood','place_table','make_wood_pickaxe','collect_stone','make_stone_pickaxe','collect_coal','wake_up']].values,
        M,['Дерево','Стол','Деревянная\nкирка','Камень','Каменная\nкирка','Уголь','Пробуждение'],'.2f',True)
    finish(f,'14-achievements')
    f,axes=fig('Прирост награды относительно BC','Общий старт из пустого инвентаря  ·  без дисконтирования  ·  до первого terminal или горизонта',2,width=12,height=5.7)
    f.subplots_adjust(left=.17,wspace=.55)
    for ax,h in zip(axes,[64,128]):
        q=get('model').query('h==@h').groupby('method').mean().loc[M]
        for k,col,label in [('env',C['G990'],'Craftax'),('wm',C['G970'],'WM')]:
            x=q[k].values[1:]-q[k].iloc[0];ax.scatter(x,y,color=col,label=label,s=40)
        ax.set_yticks(y,M[1:]);ax.invert_yaxis();ax.set_title('H'+str(h));ax.legend(ncol=2,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.09))
    finish(f,'15-improvement')
    f,(ax,)=fig('Точность и полнота прогноза смерти','Одна и та же голова done  ·  оценка до действия с учётом выбранной команды')
    for key,label,col in [('offline|observed','Отложенные потоки',C['A997']),('BC|real','BC',C['G990']),('A997|real','A997',C['G970'])]:
        v=np.array(c[key+'|all|original']['pr']);ax.step(v[:,0],v[:,1],where='pre',label=label,color=col)
    ax.set(xlabel='Полнота',ylabel='Точность',xlim=(0,1.01),ylim=(0,1.05));ax.legend()
    finish(f,'16-pr')
    sheet=Image.new('RGB',(1400,4*221),'white')
    for i,p in enumerate(sorted(F.glob('[0-9]*.png'))):
        x=Image.open(p).convert('RGB');x.thumbnail((345,216))
        sheet.paste(x,(350*(i%4),221*(i//4)))
    sheet.save(A/'preview.png')
if __name__=='__main__':
    shutil.copyfile(__file__,R/'source/series3_figures.py')
    make()
    print(len(list(F.glob('*.png'))))
