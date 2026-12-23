"""Measured feedback aligned with the nominal endpoint and previous issued command."""
import numpy as np
import csv,json
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
d=Path('outputs/p4/main01')
cases=list(csv.DictReader((d/'cases.csv').open()))
table=[]
def trace(row):
    z=np.load(d/(row['case']+'.npz'))
    meta=json.loads(str(z['meta']))
    start=12+20*int(row['side'])
    return z['q'][:,start:start+20],z['issued'][:,6:],meta
for row in cases:
    if not int(row['final_count']):continue
    a,u,m=trace(row)
    f=[i for i,x in enumerate(m) if x.get('final')]
    b=[i for i in f if abs(m[i]['error'])>=.025]
    j=Counter(m[i]['j']for i in (b or f)).most_common(1)[0][0]
    values=[a[i,j]-m[i]['ref'][j]for i in (b or f)]
    table.append(dict(case=row['case'],group=row['cell'],start=f[0],end=f[-1],count=len(f),over=len(b),joint='finger%d_joint%d'%(j//4+1,j%4+1),signed_mrad=np.median(values)*1000,
        max_step_mrad=max(abs(u[i]-u[i-1]).max()for i in f)*1000,still_moving=sum(abs(u[i]-u[i-1]).max()>1e-5 for i in f),
        steady=sum(m[i]['stable']>=4 for i in f),base=sum(m[i]['base']for i in f),only_gate=row['only_gate'],
        original=row['original_at'],alternative=row['alternate_at'],trial=row['trial'],reason=row['reason'],departed=row['departed'],stable=row['stable']))
with (d/'gate_summary.csv').open('w')as out:
    w=csv.DictWriter(out,fieldnames=list(table[0]))
    w.writeheader()
    w.writerows(table)
for group in sorted(set(i['group'] for i in table)):
    z=[x for x in table if x['group']==group and x['over']]
    print(group,len(z),Counter(x['joint']for x in z),np.round(np.median([x['signed_mrad']for x in z]),2) if z else None)
fig,axes=plt.subplots(3,2,layout='constrained',figsize=(12,7))
for col,ex in enumerate(['002_D0','002_D1']):
    row=next(r for r in cases if r['case']==ex)
    a,u,m=trace(row)
    f=[i for i,x in enumerate(m) if x.get('final')]
    j=next(x['j']for x in m if x.get('final') and abs(x['error'])>=.025)
    ax=axes[0,col]
    t=np.arange(210,min(len(m),260))
    ax.set_title('%s finger%d_joint%d'%(ex,j//4+1,j%4+1))
    ax.plot(t,u[t-1,j],label='previous issued')
    ax.plot(t,a[t,j],label='measured')
    y=m[f[0]]['ref'][j]
    ax.axhspan(y-.025,y+.025,color='grey',alpha=.25,label='25 mrad')
    ax.legend()
    for i,key in enumerate(['count','stable']):
        axes[1,col].step(f,[m[v][key]for v in f],label=key)
    axes[1,col].legend()
    for key in ('base','original','alternative'):
        axes[2,col].step(f,[int(m[v][key])for v in f],label=key)
    for ax in axes[:,col]:
        ax.set_xlim(210,260)
        if row['trial']:ax.axvline(int(row['trial']),color='red',ls=':',label='actual trial')
    axes[2,col].legend()
    axes[2,col].set_xlabel('20 Hz policy tick')
fig.savefig(d/'closure.png',dpi=150)
print('exact',[(v['case'],v['joint'],round(v['signed_mrad'],3),v['alternative'],v['trial'],v['reason'])for v in table if v['case'][:3]=='002'])
print('positive',[(v['case'],v['rgb_slip_mm'],v['transfer'],v['side'])for v in cases if v['stable']=='True'])
