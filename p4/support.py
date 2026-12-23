"""Recompute nominal support around the same current RGB fit, never physical truth."""
from old import *
from b2d.lab.golf27.geometry import Geometry,URDF
from b2d.lab.geometry import Robot
import trimesh
robot=Robot(URDF)
g=Geometry()
meshes={i:trimesh.Trimesh(*g.meshes[g.names.index('right_finger%d_tip_link'%i)],process=False) for i in [1,2,3]}
def evaluate(q,center):
    contacts=[]
    for i in (1,2,3):
        T=robot.pose(q,'right_finger%d_tip_link'%i)
        v,dist,_=trimesh.proximity.closest_point(meshes[i],((center-T[:3,3])@T[:3,:3])[None])
        contacts.append((T[:3,:3]@v[0]+T[:3,3]-center)*1e3)
    a=np.array(contacts)
    w=np.linalg.solve(np.vstack([a[:,:2].T,np.ones(3)]),[0,0,1])
    b=a[:,:2]
    edges=np.roll(b,-1,0)-b
    depth=abs(b[:,0]*edges[:,1]-b[:,1]*edges[:,0])/np.linalg.norm(edges,axis=1)
    return dict(weights=w.round(4).tolist(),minimum=float(w.min()),margin_mm=float((depth*np.sign(np.roll(w,1))).min()),z_mm=a[:,2].round(3).tolist(),gaps_mm=(np.linalg.norm(a,axis=1)-21.27).round(3).tolist())
data=[]
for k in range(210,276):
    ev=[e for e in events(k)if e['skill_event']=='mesh27_control' and e.get('stage')=='close' and (e.get('closure') or {}).get('final_node')]
    if not ev:continue
    last=ev[-1]
    cl=last.get('current_closure')or{}
    center=cl.get('current_center_m')
    if center is None:continue
    act=next(a for a in actions(k)if a['tick']==last['tick'])
    for key in ['q','issued']:
        q=dict(zip(act['names'],act[key]))
        row=evaluate(q,np.array(center))
        data.append(dict(k=k,t=last['tick'],kind=key,**row))
write_csv('support_nominal',data)
for key in ('q','issued'):
    a=[v for v in data if v['kind']==key]
    print(key,len(a),sum(r['minimum']<=0 for r in a),np.round(np.percentile([r['margin_mm']for r in a],[0,25,50,75,100]),3))
print(data[-2:])
