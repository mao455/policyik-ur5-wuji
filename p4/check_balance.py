"""Exercise the nominal contact solver using only archived commands and RGB fits."""
from old import *
from types import SimpleNamespace
import xml.etree.ElementTree as et
from b2d.lab.golf27.geometry import Geometry,URDF
from b2d.lab.geometry import Robot
sys.path.insert(0,'research/work/golf27/B/rep1/mesh_cartesian_v2')
from balanced_support import balance
robot=Robot(URDF)
geo=Geometry()
limits={j.get('name'):[float(j.find('limit').get(k)) for k in ('lower','upper')] for j in et.parse(URDF).getroot().findall('joint')if j.find('limit') is not None and j.find('limit').get('lower')}
rows=[]
for k in [210,211,213,219,230,240,245,251,255,256,261,262,263,274,275]:
    ev=[e for e in events(k)if e['skill_event']=='mesh27_control' and e.get('stage')=='close' and e.get('closure')]
    if not ev or not ev[-1]['closure'].get('final_node'):continue
    last=ev[-1]
    cl=last['current_closure']
    if not cl or not cl.get('endpoint_update'):continue
    fit=cl['endpoint_update']['endpoint_fit']
    center=np.array(cl['current_center_m'])
    a=[v for v in actions(k)if v['tick'] in [ev[0]['tick'],last['tick']]]
    names=a[0]['names']
    lower,upper=np.array([limits.get(n,[-3,3]) for n in names]).T
    p=SimpleNamespace(robot=robot,routes=SimpleNamespace(geometry=geo),layout=SimpleNamespace(names=names,lower=lower,upper=upper))
    grasp=dict(radius_m=.021,fingers=[1,2,3],support_preload_m=.0002-fit['target_gap_m'],grasp_quality=dict(depth_m=fit['target_depth_m']))
    t=time.monotonic()
    prior=np.array(a[-1]['issued'])
    final,r=balance(p,prior,grasp,center,np.array(a[0]['last_command']),center[2]-.021,t+8)
    rows.append(dict(k=k,elapsed=time.monotonic()-t,change=np.max(abs(final-prior)),**r))
write_csv('legal_balance',rows)
print(len(rows),[(r['k'],r['status'],round(r['elapsed'],2),round(min(r.get('proposed_mm',[0])),2))for r in rows])
