"""Bench terminal review from legal measured positions and post-guard commands."""
from old import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter
rows=list(csv.DictReader((out/'ticks210.csv').open()))
fig,axs=plt.subplots(3,2,figsize=(13,8.2),height_ratios=[2,1.5,1],layout='constrained')
examples=[]
for col,k in enumerate([213,261]):
    ev=[x for x in rows if int(x['k'])==k]
    data={a['tick']:a for a in actions(k)}
    final=[x for x in ev if x['final']=='True']
    t0=int(final[0]['t'])
    t1=int(final[-1]['t'])
    last=data[t1]
    hand=[j for j,n in enumerate(last['names']) if n.startswith('right_finger')]
    ref=np.array(last['issued'])[hand]
    ref_err=[]
    for e in ev:
        t=int(e['t'])
        ref_err.append(abs(np.max(abs(np.array(data[t]['q'])[hand]-ref))-float(e['m'])))
    print(k,'nominal residual diff',max(ref_err))
    idx=hand[int(np.argmax(abs(np.array(data[t1]['q'])[hand]-ref)))]
    ts=np.arange(t0-3,t1+1+(4 if k==261 else 0))
    x=[data[t]['q'][idx] for t in ts]
    u=[data[t]['issued'][idx]for t in ts]
    prev=[data[t]['last_command'][idx] for t in ts]
    for t,q,b,a in zip(ts,x,prev,u):
        v=next((e for e in ev if int(e['t'])==t),{})
        examples.append(dict(k=k,t=t,joint=last['names'][idx],q=q,issued=a,previous=b,ref=last['issued'][idx],maxerr=v.get('m'),count=v.get('count'),allowed=v.get('complete'),trial=t==532 and k==261))
    ax=axs[0,col]
    ax.plot(ts,u,'--',label='issued t')
    ax.plot(ts,prev,':',color='black',label='issued t-1')
    ax.plot(ts,x,'-',color='#107563',label='q before t')
    ax.set_title(f"G{k}    "+last['names'][idx])
    ax.axhspan(last['issued'][idx]-.025,last['issued'][idx]+.025,color='teal',alpha=.10)
    ax.set_ylabel('rad')
    ax.legend(loc='best',ncol=3,fontsize=8)
    ax=axs[1,col]
    ax.plot([int(x['t'])for x in final],[float(x['m'])*1000 for x in final],'.-',label='20-joint maximum')
    ax.axhline(25,color='crimson',lw=1,label='strictly below 25')
    ax.set_ylabel('mrad')
    ax.legend(fontsize=8)
    ax=axs[2,col]
    ax.step([int(x['t'])for x in final],[int(x['count'])for x in final],where='post')
    ax.set_ylabel('consecutive')
    ax.set_xlabel('policy tick, 20 Hz')
    for ax in axs[:,col]:
        ax.set_xlim(ts[0]-.2,ts[-1]+.4)
        ax.grid(alpha=.2)
        if k==261:
            ax.axvline(531,color='#944311',ls='--')
            ax.axvline(532,color='#2255aa')
        else:ax.axvline(598,color='#b01630')
    axs[2,col].set_title('timeout at 598' if k==213 else 'permission at 531, trial command at 532',fontsize=10)
fig.savefig(out/'threshold.png',dpi=160)
write_csv('alignment',examples)
def block(k):
    z=[r for r in rows if int(r['k'])==k]
    count=0
    node=0
    prev=None
    for v in z:
        count=count+1 if v['final']=='True' and float(v['m'])<.025 else 0
        if v['node']!=prev:node=0
        node=node+1 if float(v['m_node'])<.025 else 0
        assert count==int(v['count']) and node==int(v['node_count']),(k,v['t'])
        prev=v['node']
    base=[v for v in z if v['final']=='True' and v['command']=='True' and v['arrived']=='True' and int(v['response'])>=3 and int(v['age'])>=10]
    hold=[v for v in base if int(v['count'])<3]
    if not z:return dict(k=k,gate='NA')
    last=z[-1]
    return dict(k=k,gate='pass' if last['complete']=='True' else 'stopped',first_eval=z[0]['t'],last_eval=last['t'],first_base=base[0]['t'] if base else '',delay=len(hold),over=sum(float(v['m'])>=.025 for v in base),maxcounter=max(int(v['count'])for v in base) if base else None,axis=last['axis'],signed=float(last['error']),last_mrad=1000*float(last['m']),command_moving=abs(float(last['issued'])-float(last['prev']))>1e-6)
summary=[block(k)for k in range(210,274)]
write_csv('historical_gate',summary)
print(Counter(r['gate']for r in summary),sum(r.get('delay',0)>0 for r in summary))

