from stage import run
from pathlib import Path
import numpy as np, json
cmd=[]
for side,g in zip(['right','left'],np.load('data/train.npz')['pose'][42]):
    req=['./py','run.py','infer','--n','2','--side',side,'--goal',*['%.9f'%a for a in g]]
    run(req,side)
    cmd.append(' '.join(req))
    z=np.load('artifacts/'+side+'.npz')
    row=z['traj'][int(side=='left'),-1]
    print(cmd[-1],row[12:19],row[19:21]*[1000,180/np.pi])
Path('artifacts/examples.sh').write_text('\n'.join(cmd)+'\n')
