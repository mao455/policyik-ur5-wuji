"""Write the local lock before running any paired layout."""
from pathlib import Path
import json,hashlib,time,subprocess
from .planner import make
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
names=['control','sim','gate','geometry','judge','fixture','planner','paired','freeze']
files=[Path('p4/'+f+'.py')for f in names]+[Path(x) for x in ('p3/scene.py','p3/hand.py','p1/geometry.py','p2/vision.py','p3/metrics.py','outputs/p3/lock.json')]
config=dict(seed=720193,count=32,cells='A0,B0,C0,D0,A1,B1,C1,D1,E0',single_env=True,dev_seed=47061,principal='stable',comparison='original transition, all requests; alternate secondary; E timing only',interval='family paired 20k bootstrap 900731',hz=[20,60],sources={str(f):digest(f)for f in files})
entries=[]
for s,q,center,yaw,d,b in make(config['seed'],config['count']):
    entries.append([s,q.tolist(),center.tolist(),yaw,d.tolist(),b])
config['layout_sha256']=hashlib.sha256(json.dumps(entries).encode()).hexdigest()
assert len(set(json.dumps(r)for r in entries))==64
cfg=Path('outputs/p4/main.lock.json')
if cfg.exists():
    old=json.loads(cfg.read_text())
    assert all(old[k]==v for k,v in config.items())
else:
    config.update(epoch=time.time(),head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    with cfg.open('x')as f:json.dump(config,f,indent=2)
print(digest(cfg))
