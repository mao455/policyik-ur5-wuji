"""Read only the historical hand commands and policy-frequency joint samples."""
import json,csv
from pathlib import Path
import numpy as np
import ast
from p3.design import fit
root=Path('outputs/p3')
out=Path('outputs/p4')
for file,names in [('service',['handprogram','schedule']),('trial',['handpose'])]:
    tree=ast.parse(Path('p3/'+file+'.py').read_text())
    tree.body=[a for a in tree.body if isinstance(a,ast.FunctionDef) and a.name in names]
    exec(compile(tree,file,'exec'))
cfg=json.loads((root/'lock.json').read_text())
TICKS=cfg['steps']
tab=handprogram(np.array([0,1]))
assert np.allclose(tab,np.array(cfg['hand']))
sol=[]
for z in [98,105,110,115,120,125]:
    for i,(y,d) in enumerate([(21,-29),(34,25),(6,25)],1):
        q=fit(i,[77,y,z+d])
        sol.append([z,i,*q])
np.savetxt(out/'original_design.csv',sol,delimiter=',',header='z,finger,q1,q2,q3,q4')
for i in [1,2,3]:
    a=np.array([x[2:] for x in sol if x[1]==i])
    b=handpose(np.array([0]),0)[0,4*i-4:4*i]
    print('design',i,'original constants',b,'closest fit by max angular error',np.min(np.max(abs(a-b),axis=1)),a[np.argmin(np.max(abs(a-b),axis=1))])
for mode in ['near','near2','repeat','recheck']:
    rows=list(csv.DictReader((root/(mode+'.csv')).open()))
    cmd=np.load(root/(mode+'.npz'))['control']
    print(mode,len(rows),sum(float(a['height'])>=50 for a in rows),sum(float(a['max_h'])>=50 for a in rows),'pre',cmd[0,0,6:10])
    if mode=='recheck':
        target=handpose(np.array([int(x['side'])for x in rows]),np.array([float(x['level'])for x in rows]))
        print('matched archived closure',sum(np.min(np.abs(cmd[:,:,6:26]-target[:,None,:]).max(2),axis=1)<1e-6))
from zipfile import ZipFile
import struct
def mem(k):
    p=root/'test.npz'
    with ZipFile(p) as z,p.open('rb') as f:
        m=z.getinfo(k+'.npy')
        assert not m.compress_type
        f.seek(m.header_offset+26)
        f.seek(sum(struct.unpack('<HH',f.read(4))),1)
        np.lib.format.read_magic(f)
        shape,_,dtype=np.lib.format.read_array_header_1_0(f)
        return np.memmap(p,dtype=dtype,mode='r',shape=shape,offset=f.tell())
u=mem('control')
q=mem('traj')[:,44:-1:3,12:32]
s=np.arange(len(q))%2
h=tab[s]
errs=np.zeros((2,20))
for t,(st,i,w) in enumerate(schedule()):
    goal=h[:,min((st+1)//2,2)]
    if st in (1,3):
        goal=(1-w)*h[:,st//2]+w*h[:,st//2+1]
    for side in (0,1):
        keep=(s==side)&(u[:,t,66]>0)
        if keep.any():errs[side]=np.maximum(errs[side],abs(u[keep,t,18:38]-goal[keep]).max(0))
print('per axis worst reconstruction',errs.max())
np.savetxt(out/'table_replay.csv',np.c_[tab.reshape(6,20).T,errs.T],delimiter=',',header='R0,R1,R2,L0,L1,L2,max_right,max_left')
for i in range(0,256,64):
    active=u[i:i+64,214,66]>0
    goal=h[i:i+64,2][active]
    delta=q[i:i+64,207:216][active]-goal[:,None,:]
    v=np.abs(delta).max(2)
    print(i,len(v),np.percentile(v[:,-1],[0,50,100]),(np.lib.stride_tricks.sliding_window_view(v,3,axis=1).max(-1)<.025).any(1).sum())
np.savetxt(out/'p3_timing.csv',np.c_[np.arange(186,219),q[6,186:219,8],u[6,185:218,26],u[6,186:219,26],np.max(abs(q[6,186:219]-h[6,2]),axis=1)],delimiter=',',header='tick,q_before,previous_issued,issued_now,final_error')
