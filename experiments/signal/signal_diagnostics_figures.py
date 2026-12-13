"""Rebuild report graphics from numerical outputs, no CUDA."""
from experiments.signal.signal_diagnostics_stats import D,R,ARMS,TAGS,np,pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from PIL import Image
F=R/'figures';F.mkdir(exist_ok=True)
mpl.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.edgecolor':'#A6B4BF','axes.labelcolor':'#30495D','text.color':'#122F46',
    'axes.titleweight':'bold','axes.titlepad':14,'legend.frameon':False,'svg.fonttype':'none',
    'xtick.color':'#30495D','ytick.color':'#30495D','axes.axisbelow':True})
blue='#1854A1';teal='#008573';orange='#CA5628';purple='#7657A5';grey='#637485'
def df(name):return pd.read_csv(D/(name+'.csv'))
rank=df('ranking').query("mode=='closed'")
main=rank.query("group=='all'")
sl=df('sleep')
pol=df('policies').query("group=='all'")
gap=pol.query("mode=='gap'")
hs=[4,8,16,32,64];order=['BC']+ARMS
def base(title,ylabel,labels=hs,w=8):
    fig,ax=plt.subplots(figsize=(w,4.7))
    ax.set_title(title,loc='left',size=15)
    ax.grid(axis='y',color='#DDE4EB',lw=.8)
    ax.set_ylabel(ylabel,labelpad=9)
    if labels is not None:
        ax.set_xticks(np.arange(len(labels)),labels)
        ax.set_xlim(-.48,len(labels)-.52)
    if labels==hs or labels==[16,32,64,128]:ax.set_xlabel('Горизонт, шаги')
    return ax
def draw(ax,x,metric,label,color,order=None,off=0,scale=1,line=True,field='tag'):
    a=x[x.metric==metric]
    if order is not None:a=a.set_index(field).loc[order]
    else:a=a.sort_values('h')
    b=a[['mean','lo','hi']].to_numpy().T*scale
    y,l,u=b
    ax.errorbar(np.arange(len(y))+off,y,yerr=np.maximum(0,[y-l,u-y]),color=color,marker='o',ms=5,
        lw=1.8,ls='-' if line else 'none',capsize=3,elinewidth=1.2,label=label)
def zero(ax,y=0):ax.axhline(y,ls='--',lw=1,c=grey)
def save(ax,name,note,legend=True):
    if legend:ax.legend(loc='lower left',bbox_to_anchor=(0,1.005),ncol=4,fontsize=9,borderaxespad=0)
    ax.title.set_visible(False) if False else None
    ax.set_title(ax.get_title(loc='left'),loc='left',pad=33 if legend else 13)
    fig=ax.figure
    fig.text(.09,.025,note,fontsize=9,color=grey)
    fig.subplots_adjust(left=.11,right=.965,top=.76 if legend else .84,bottom=.20)
    for ext in ['png','svg']:fig.savefig(F/(name+'.'+ext),dpi=240)
    plt.close(fig)
def mainfig():
    bc=main[main.tag=='BC']; c=main[main.tag=='C']
    ax=base('Как часто модель верно упорядочивает два действия','Согласие, %')
    zero(ax,50)
    for x,label,col,off in [(bc,'BC',blue,-.07),(c,'C',teal,.07)]:
        draw(ax,x,'accuracy',label,col,off=off,scale=100)
    save(ax,'01-ranking','256 миров  ·  8 продолжений  ·  ничья даёт ½ балла  ·  95% ДИ по мирам')
    ax=base('Совпадение знака преимущества с оценкой Craftax','Согласие, %')
    zero(ax,50)
    for i,(x,k,name,col) in enumerate([(bc,'sign','BC · MC',blue),(c,'sign','C · MC',teal),(c,'pmpo','C · λ−V',orange)]):
        draw(ax,x,k,name,col,off=.09*(i-1),scale=100)
    save(ax,'02-sign','256 миров  ·  для C один seed  ·  обучение на H16  ·  95% ДИ')
    ax=base('Цена выбора действия по модели мира','Потеря возврата')
    zero(ax)
    draw(ax,bc,'regret','Максимум по тем же 8 повторам',orange,off=-.05)
    draw(ax,bc,'cross','Выбор и оценка на разных половинах',blue,off=.05)
    save(ax,'03-regret','BC  ·  256 миров  ·  отрицательная оценка допустима для разделённых половин  ·  95% ДИ')
    with np.load(D/'Q-BC.npz') as z:x=z['e16'][:256].ravel();y=z['w16'][:256].ravel()
    ax=base('Ценность действий на H16 · BC','Q модели мира',None)
    ax.scatter(x,y,s=17,color=teal,alpha=.32,linewidths=0)
    lo=min(x.min(),y.min());hi=max(x.max(),y.max())
    ax.plot([lo,hi],[lo,hi],'--',color=grey,lw=1)
    ax.set_xlabel('Q в Craftax')
    a=bc.query("h==16 and metric=='pearson'").iloc[0]
    ax.text(.02,.91,f'Pearson r = {a["mean"]:.2f}  [{a.lo:.2f}, {a.hi:.2f}]',transform=ax.transAxes)
    save(ax,'04-q','1 024 действия в 256 мирах  ·  8 повторов на точку  ·  пунктир означает равенство  ·  95% ДИ',False)
    ax=base('Ранжирование по этапам игры · BC','Согласие, %')
    zero(ax,50)
    for i,(g,label,col) in enumerate([('empty','Без дерева · 93',blue),('wood','Дерево · 146',teal),('pick','Кирка · 17',orange),('late','Доп. кирки · 41',purple)]):
        draw(ax,rank[(rank.group==g)&(rank.tag=='BC')],'accuracy',label,col,off=(i-1.5)*.11,scale=100)
    save(ax,'05-stages','Первые три группы входят в основную выборку  ·  последняя отобрана отдельно  ·  95% ДИ')
    tags=['B','B_sleep_C','C','C_sleep_B']
    ax=base('Перенос вероятности SLEEP между политиками','Эпизоды, %',tags)
    for i,(k,l,col) in enumerate([('wake_up','Достижение wake_up',blue),('natural_bit','Первое за естественный выход',teal),('attack_bit','Первое за атаку',orange)]):
        draw(ax,sl,k,l,col,tags,off=.14*(i-1),scale=100,line=False)
    save(ax,'06-sleep','300 миров × 5 seed  ·  первое получение достижения за эпизод  ·  парный 95% ДИ')
    tags=['B_sleep_C-B','C_sleep_B-C','donor']
    ax=base('Из чего складывается эффект замены SLEEP','Изменение возврата',['B ← C','C ← B','Донор C минус B'])
    zero(ax)
    for i,(k,l,col) in enumerate([('ret','Полный',blue),('wake_up','Пробуждение',teal),('without','Остальные компоненты',orange)]):
        draw(ax,sl,k,l,col,tags,off=.12*(i-1),line=False)
    save(ax,'07-decomposition','Стрелка указывает на получателя  ·  справа средний эффект донора по двум базам  ·  95% ДИ')
    ax=base('Калибровка критика C на H128','Возврат с γ = 0,997',['Q1 · низкий V','Q2','Q3','Q4 · высокий V'])
    a=df('policies').query("mode=='cal' and tag=='C' and h==128 and target=='trunc'")
    for i,(k,l,col) in enumerate([('V','Критик',purple),('W','Модель мира',blue),('E','Craftax',teal)]):
        draw(ax,a,k,l,col,['Q1','Q2','Q3','Q4'],off=.06*(i-1),field='group')
    save(ax,'08-calibration','Квартили внутри seed  ·  по 48 стартов  ·  4 повтора  ·  нулевой хвост  ·  95% ДИ')
    ax=base('Объяснённая дисперсия критика C','EV',[16,32,64,128])
    zero(ax)
    for i,(m,t,l,col) in enumerate([('V-W','trunc','WM',blue),('V-E','trunc','Craftax',teal),('V-W','boot','WM + V',purple),('V-E','boot','Craftax + V',orange)]):
        draw(ax,pol[(pol.tag=='C')&(pol['mode']==m)&(pol.target==t)],'ev',l,col,off=.08*(i-1.5))
    save(ax,'09-ev','192 мира × 5 seed  ·  + V означает bootstrap тем же критиком  ·  95% ДИ')
    ax=base('Прогноз и реальный возврат на H64','Возврат с γ = 0,997',order,9)
    for k,l,col,o in [('w','Модель мира',blue,-.09),('e','Craftax',teal,.09)]:
        draw(ax,gap[gap.h==64],k,l,col,order,off=o,line=False)
    save(ax,'10-return','192 общих старта  ·  4 продолжения  ·  5 seed PMPO  ·  BC общая  ·  95% ДИ')
    ax=base('Насколько модель завышает прирост к BC','Δ модели − Δ Craftax',ARMS,9)
    zero(ax)
    for i,(h,col) in enumerate([(8,grey),(16,teal),(32,blue),(64,orange)]):
        draw(ax,gap[gap.h==h],'derror','H'+str(h),col,ARMS,off=(i-1.5)*.14,line=False)
    save(ax,'11-gap','192 мира × 5 seed  ·  сравнения с общей BC на тех же стартах  ·  95% ДИ')
    ax=base('Что меняет усреднение восьми прогнозов','Изменение согласия, п.п.')
    zero(ax)
    for i,(x,k,l,col) in enumerate([(bc,'extra_pair','BC · пары',blue),(bc,'extra_sign','BC · знак MC',teal),(c,'pmpo_gain','C · знак λ−V',orange)]):
        draw(ax,x,k,l,col,off=.09*(i-1),scale=100)
    save(ax,'12-draws','8 прогнозов минус средняя точность одного  ·  цель Craftax всегда по 8 повторам  ·  95% ДИ')
    files=sorted(F.glob('*.png'));assert len(files)==12
    sheet=Image.new('RGB',(1260,1000),'white')
    for i,p in enumerate(files):
        im=Image.open(p).convert('RGB');im.thumbnail((420,250))
        sheet.paste(im,(i%3*420,i//3*250))
    sheet.save(D/'preview.png')
if __name__=='__main__':mainfig()
