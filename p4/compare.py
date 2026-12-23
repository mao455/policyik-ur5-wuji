"""Terminal review, with protected commands separated from score."""
from old import *
from collections import Counter
from itertools import groupby
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def trace(k):
    ev=list(events(k))
    mesh={x['tick']:x for x in ev if x['skill_event']=='mesh27_control'}
    values=[]
    for d in actions(k):
        t=d['tick']
        e=mesh.get(t,{})
        c=d.get('controller') or {}
        h=e.get('holding') or {}
        u=np.asarray(d['issued'])
        prev=np.full(u.shape,np.nan) if d['last_command'] is None else np.asarray(d['last_command'])
        q=np.asarray(d['q'])
        fingers=[[j for j,n in enumerate(d['names']) if n.startswith('right_finger%d_'%i)]for i in range(1,4)]
        motion=np.max(abs(u-prev))
        diffs=[np.linalg.norm((q-prev)[v])*1000 for v in fingers]
        values.append(dict(k=k,t=t,stage=e.get('stage') or c.get('stage'),owner=c.get('owner'),reason=e.get('reason'),prev_deg=np.max(abs(prev-q)),actual=motion,modified=len(c.get('guard_modified_indices') or []),held=e.get('held_witness'),permission=e.get('release_authorized'),eye=h.get('reason'),slip=h.get('relative_slip_m'),thumb=diffs[0],index=diffs[1],middle=diffs[2],issued=u,q=q,names=d['names']))
    return values
def compare(k,j):
    a,b=trace(k),trace(j)
    n=min(len(a),len(b))
    assert all(a[i]['t']==b[i]['t']for i in range(n))
    delta=np.array([abs(x['issued']-y['issued']) for x,y in zip(a,b)])
    q=np.array([abs(x['q']-y['q']) for x,y in zip(a,b)])
    records=[]
    for eps in [0.,1e-6,.001,.01,.03]:
        t=next(iter(np.where(delta.max(1)>eps)[0]),None)
        if t is None:continue
        ix=np.argmax(delta[t])
        records.append(dict(ref=k,other=j,eps=eps,t=t,joint=a[t]['names'][ix],issued=a[t]['issued'][ix],alternative=b[t]['issued'][ix],delta=delta[t,ix],pre_q=q[t].max(),stage=a[t]['stage'],alt_stage=b[t]['stage']))
    for u in [a,b]:
        write_csv('trajectory'+str(u[0]['k']),[{k:v for k,v in x.items() if k not in ('q','issued','names')}for x in u])
    write_csv('compare%d_%d'%(k,j),records)
    print('pair',k,j,'initial q',q[0].max(),'first',[(int(c['t']),c['joint'],round(float(c['delta']),5))for c in records])
    return a,b
def plot(a,b):
    fig,axs=plt.subplots(3,2,figsize=(13,7.5),layout='constrained')
    for i,u in enumerate([a,b]):
        phase=[x for x in u if x['stage'] in ('trial_lift','transport_raise','transport','release','withdraw')]
        if not phase:continue
        t=[r['t']for r in phase]
        ax=axs[0,i]
        ax.plot(t,[float(r['slip'])*1000 if r['slip']!=None else np.nan for r in phase])
        ax.axhline(10.5,color='orange',ls='--')
        ax.axhline(14,color='red',ls='--')
        ax.set_title('G%d, RGB local displacement mm'%u[0]['k'])
        for key in ('thumb','index','middle'):
            axs[1,i].plot(t,[r[key]for r in phase],label=key)
        axs[1,i].set_ylabel('q - last issued, norm mrad')
        axs[1,i].legend(ncol=3)
        axs[2,i].plot(t,[1000*r['actual']for r in phase],label='max issued change mrad')
        axs[2,i].set_xlabel('20 Hz tick')
        axs[2,i].legend()
        for ax in axs[:,i]:
            ax.grid(alpha=.2)
            for st in ('transport_raise','transport','release'):
                x=next((r['t'] for r in phase if r['stage']==st),None)
                if x is not None:ax.axvline(x,color='gray',ls=':')
    fig.savefig(out/('full%d_%d.png'%(a[0]['k'],b[0]['k'])),dpi=150)
if __name__=='__main__':
    for s in sys.argv[1:]:
        k,j=map(int,s.split(','))
        a,b=compare(k,j)
        if k>=274:plot(a,b)

