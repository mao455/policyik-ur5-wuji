import numpy as np
from policyik_sim.metrics import metrics
from pathlib import Path
import json,hashlib
for f,h in json.loads(Path('data/manifest.json').read_text()).items():
    assert hashlib.sha256((Path('data')/f).read_bytes()).hexdigest()==h
def fixture():
    t=np.zeros((4,107,33))
    t[:,:,15]=1
    t[0,86,12]=.3
    t[1,87,12]=.02
    t[2,::2,15:19]=[0,0,1,0]
    t[2,1::2,12]=.1
    t[3,0,15]=-1
    goal=np.zeros((4,7))
    goal[:,3]=1
    return metrics(dict(traj=t,initial=goal,goal=goal,diag=np.zeros((4,11))))
x=fixture()
assert x['basic_mean'].tolist()==[True,True,False,True]
assert x['basic_hold'].tolist()==[True,False,False,True]
assert x['basic_ever'].tolist()==[True,True,False,True]
print('tail, units, q/-q, simultaneous pass and dataset hashes OK')
