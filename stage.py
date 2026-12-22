"""Consecutive segments, fixed validation, then one test. Does not restart prior training."""
import os,sys,time,subprocess,json,hashlib
from pathlib import Path
from audit import check
from policyik_sim.metrics import select,analyze
A=Path('artifacts')
def run(cmd,key):
    print('start',key,time.ctime(),flush=True)
    with open('logs/'+key+'.log','w') as f:
        subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
    print('done',key,time.ctime(),flush=True)
def validate(k):
    if (A/f'val{k}.npz').exists():return
    run(['./py','run.py','val','--n','512','--model',f'artifacts/actor{k}.pt'],f'val{k}')
    analyze(f'val{k}')
def resume(start,end):
    assert not (A/f'ckpt{end}.pth').exists() and check()['epoch']==start
    run(['./train.sh','4096',str(end),'--resume',f'artifacts/ckpt{start}.pth'],f'tr{end}')
    assert check()['epoch']==end
def accept(k):
    r=json.loads((A/f'val{k}.json').read_text())
    return all(r[s]['basic_hold']>=218 and r[s]['basic_mean']>=231 for s in ['left','right'])
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='early':
        for k in [100,200,300,400,500]:
            validate(k)
        select(False)
    elif mode=='middle':
        resume(500,1500)
        for k in [750,1000,1250,1500]:
            if (A/f'actor{k}.pt').exists():validate(k)
        select(False)
        print('accept 1500',accept(1500))
    elif mode=='late':
        assert not accept(1500)
        resume(1500,3500)
        for k in [2000,2500,3000,3300,3400,3500]:validate(k)
        select(False)
    elif mode=='freeze':
        assert check()['epoch']==3500 or accept(1500)
        assert not (A/'test.npz').exists()
        select(True)
        run(['./py','run.py','test','--n','512'],'test')
        analyze('test')

