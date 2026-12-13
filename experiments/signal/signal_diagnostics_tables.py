"""Generate compact Markdown tables for the report. All original intervals remain in CSV."""
import pandas as pd
from pathlib import Path
import json
D=Path('runs/imagination-signal-diagnostics-20261212-v1/analysis')
rank,sl,pol,term,forced=[pd.read_csv(D/f'{x}.csv') for x in ['ranking','sleep','policies','terminal','forced']]
def line(a):return '| '+' | '.join(map(str,a))+' |'
def tab(head,body):
    return '\n'.join([line(head.split('|')),line(['---']*len(head.split('|'))),*map(line,body)])
def val(df,metric,ci=False,**filters):
    sub=df[df.metric==metric]
    for k,v in filters.items():sub=sub[sub[k]==v]
    assert len(sub)==1,(metric,filters)
    x,l,u=sub[['mean','lo','hi']].values[0]
    f=lambda y:f'{y:.3f}'.replace('.',',')
    return f(x)+(f' [{f(l)} … {f(u)}]' if ci and pd.notna(l) else '')
def cols(df,metrics,**kw):
    return [val(df,k.strip('*'),k.startswith('*'),**kw) for k in metrics.split()]
tags=['B','C','B_sleep_C','C_sleep_B']
arms=['A500','A','A1500','B','C','D','B1500']
hs=[4,8,16,32,64]
out={}
def ranktab(header,metrics,tag='BC'):
    return tab(header,[[h,*cols(rank,metrics,tag=tag,h=h,mode='closed',group='all')] for h in hs])
out['rank']=ranktab('H|Пары|Знак MC|Top-1|Regret|Ничьи ENV|r по Q','*accuracy *sign top1 regret tie pearson')
out['sensitivity']=ranktab('H|Строгие пары|Пары при ε=0,05|Различимые старты|ρ|r внутри|MAE разностей|Смещение WM','strict acc05 distinct rho within_r pair_mae *bias')
out['regret']=ranktab('H|WM без γ|ENV без γ|Regret по 8|Потеря с разделением|Выигрыш к смеси BC','raw_wm raw_env *regret *cross *gain')
out['one']=ranktab('H|Пары ×1|Прирост ×8|Знак ×1|Прирост ×8|ENV 4 против 4','single_pair *extra_pair single_sign *extra_sign env_half')
out['pmpo']=ranktab('H|Пары C|Знак MC|PMPO ×1|PMPO ×8|Δ ×8 к ×1','accuracy sign *pmpo1 *pmpo *pmpo_gain','C')
out['group']=tab('Срез BC|Миры|Пары H16|Знак H16|Ничьи',[[g,int(rank.query("tag=='BC' and h==16 and group==@g").n.iloc[0]),*cols(rank,'*accuracy *sign tie',tag='BC',group=g,h=16)] for g in ['empty','wood','pick','late','eligible','asleep','sleep_extra','move','interact','place','craft','sleep']])
out['forced']=tab('H|Δ WM|Δ Craftax|Пары|Ничьи',[[h,*cols(forced,'*w *e *accuracy tie',h=h,group='eligible')] for h in hs])
out['sl']=tab('Политика|Return|Score|wake_up|Остаток|Шаги',[[a,*cols(sl,'*ret *score *wake_up without length',tag=a)] for a in tags])
out['contrast']=tab('Сравнение|Δ return|Δ wake_up|Δ остатка',[[a,*cols(sl,'*ret *wake_up *without',tag=a)] for a in ['C-B','B_sleep_C-B','C_sleep_B-C','B_sleep_C-C','C_sleep_B-B','donor','base']])
out['events']=tab('Политика|Команды|Во сне|Входы|Хотя бы один|Первый шаг|Длина сна|Энергия до|После',[[a,*cols(sl,'commands ignored entries has_sleep first duration_entry before after',tag=a)] for a in tags])
out['wake']=tab('Политика|Естеств.|Атака|Смерть|Снова после wake_up|Первый бит естеств.|Первый бит при атаке',[[a,*cols(sl,'natural attack death repeat natural_bit attack_bit',tag=a)] for a in tags])
out['ach']=tab('Достижение|'+'|'.join(tags)+'|Эффект донора C',[[k,*[val(sl,k,a=='donor',tag=a) for a in tags+['donor']]] for k in json.loads(Path('runs/imagination-improvements-20261212-v1/analysis/results.json').read_text())['names']])
def vrow(a,h,m,k,metrics):return cols(pol,metrics,tag=a,h=h,mode=m,group='all',target=k)
out['bias']=tab('H128|V|WM|ENV|V−WM|WM−ENV|V−ENV',[[a,*vrow(a,128,'V-W','trunc','pred target'),*vrow(a,128,'V-E','trunc','target'),*[vrow(a,128,m,'trunc','*bias')[0] for m in ['V-W','W-E','V-E']]] for a in arms])
out['targets']=tab('H|Хвост|WM|ENV|EV к WM|EV к ENV|Смещение к ENV',[[h,k,*vrow('C',h,'V-W',k,'target'),*vrow('C',h,'V-E',k,'target'),*vrow('C',h,'V-W',k,'*ev'),*vrow('C',h,'V-E',k,'*ev *bias')] for h in [16,32,64,128] for k in ['trunc','boot']])
out['error']=tab('C, H128|Цель|MAE|RMSE|r|SD цели|SE разности|MSE с поправкой',[[m,k,*vrow('C',128,m,k,'mae rmse *pearson mc_sd mc_se *adjusted_mse')] for k in ['trunc','boot'] for m in ['V-W','W-E','V-E']])
out['terminal']=tab('Политика|V|WM|ENV|V−ENV|EV к ENV',[[a,*cols(term,'pred target',tag=a,mode='V-W'),*cols(term,'target *bias ev',tag=a,mode='V-E')] for a in arms[1:]])
out['gap']=tab('H64|WM|ENV|Δ WM|Δ ENV|Разрыв',[[a,*vrow(a,64,'gap','trunc','w e *dw *de *derror')] for a in ['BC']+arms])
out['ah']=tab('H|Разрыв A500|A1000|A1500|Изменение разрыва A1500−A1000',[[h,*[vrow(a,h,'gap','trunc','derror')[0] for a in arms[:3]],*vrow('A1500',h,'gap','trunc','*error-A')] for h in hs[1:]])
out['reps']=tab('H64 WM|P сна|Энтропия|KL|Повторы|r>0,5 при повторе|При первом|r(KL, ошибка)|Конец WM|Конец ENV',[[a,*vrow(a,64,'gap','trunc','w_sleep w_entropy w_kl w_repeat w_repeat_rate w_first_rate kl_error_r w_terminal e_terminal')] for a in ['BC']+arms]).replace('nan','—')
(D/'tables.json').write_text(json.dumps(out,ensure_ascii=False))
