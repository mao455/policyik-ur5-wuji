"""Offline CAD replay of recorded PhysX motion. Fingers shown at neutral."""
from prepare import urdf,ET,R,vec,orders,base,home,tcp
from pathlib import Path
import cv2, numpy as np, trimesh, imageio_ffmpeg as ff,time,json,sys,csv
from scipy.spatial import ConvexHull
A=Path('artifacts')
def transform(element):
    T=np.eye(4)
    origin=element.find('origin')
    if origin is not None:
        T[:3,:3]=R.from_euler('xyz',vec(origin.get('rpy','0 0 0'))).as_matrix()
        T[:3,3]=vec(origin.get('xyz','0 0 0'))
    return T

def geometry():
    joints=[]
    meshes={}
    doc=ET.parse(urdf)
    for j in doc.findall('joint'):
        link=j.find('child').get('link')
        name=j.get('name')
        axis=j.find('axis')
        vec3=np.zeros(3) if j.get('type')=='fixed' else vec(axis.get('xyz'))
        joints.append((j.find('parent').get('link'),link,name,transform(j),vec3))
    for l in doc.findall('link'):
        c=l.find('collision')
        if c is None or c.find('geometry/mesh') is None:continue
        path=urdf.parent/c.find('geometry/mesh').get('filename')
        v=trimesh.load(path).vertices
        v=v[ConvexHull(v).vertices]
        if len(v)>300:v=v[::len(v)//300+1]
        meshes[l.get('name')]=(v@transform(c)[:3,:3].T+transform(c)[:3,3])
    return joints,meshes
def projection(x):
    return np.rint((x-[.18,.5,.35])@np.array([[.58,.39],[.82,-.27],[0,-.87]])*395+[450,400]).astype(np.int32)
def text(im,s,x,y,c=(38,48,58),size=.6):
    cv2.putText(im,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,c,1,cv2.LINE_AA)
def render(z,j,label,geo,path):
    side=j%2
    goal=z['goal'][j].astype(float)
    seq=z['traj'][j]
    joints,meshes=geo
    writer=ff.write_frames(str(path),(1280,720),fps=20,codec='libx264',quality=8,macro_block_size=1)
    writer.send(None)
    for k,row in enumerate(seq):
        im=np.full((720,1280,3),[245,247,250],np.uint8)
        q={**dict(zip(orders[side],row[:6])),**dict(zip(orders[1-side],home*(2*side-1)))}
        T={'base_link':np.eye(4)}
        for parent,link,key,A,axis in joints:
            theta=q.get(key,.1 if key.endswith('finger1_joint1') else 0)
            H=T[parent]@A
            H[:3,:3]=H[:3,:3]@R.from_rotvec(axis*theta).as_matrix()
            T[link]=H
        def world(p):
            return T[base[side]][:3,:3]@p+T[base[side]][:3,3]
        shapes=[]
        for key,v in meshes.items():
            V=v@T[key][:3,:3].T+T[key][:3,3]
            hull=cv2.convexHull(projection(V))
            left=key.startswith(('L_arm_','left_','l_'))
            depth=V.mean(0)@np.array([.71,-.50,.5])
            if left==side:
                fill=(34,139,148) if 'finger' in key or 'wrist' in key else (66,90,116)
            else:fill=(203,212,222)
            shapes.append((depth,fill,hull))
        for d,fill,hull in sorted(shapes,key=lambda x:x[0]):
            cv2.fillConvexPoly(im,hull,fill,cv2.LINE_AA)
            cv2.polylines(im,[hull],True,(235,242,247),1,cv2.LINE_AA)
        trail=projection(seq[:k+1,12:15]+[0,side,0])
        if k:cv2.polylines(im,[trail],False,(22,165,183),2,cv2.LINE_AA)
        for pose,w in [(goal,4),(row[12:19],2)]:
            origin=world(pose[:3])
            pt=projection(origin)
            cv2.circle(im,pt,10 if w==4 else 4,(231,126,31) if w==4 else (16,53,78),2,cv2.LINE_AA)
            for axis,col in zip(R.from_quat(np.roll(pose[3:],-1)).as_matrix().T,[(213,66,56),(25,158,98),(64,103,247)]):
                cv2.arrowedLine(im,pt,projection(origin+axis*(.15 if w==4 else .1)),col,w,cv2.LINE_AA,tipLength=.18)
        im[:72]=[22,42,65]
        text(im,'UR5 + WUJI    /    '+('LEFT' if side else 'RIGHT')+'    /    '+label.upper()+'    /    PAIR '+str(j//2),28,46,(253,253,253),.8)
        im[72:,894:]=[255,255,255]
        text(im,'POST-STEP    %03d / 107    %.2f s'%(k+1,(k+1)/20),920,125)
        for i,(name,unit,scale,tol) in enumerate([('Position','mm',1000,10),('Orientation','deg',180/np.pi,2)]):
            y=190+i*193
            values=seq[:,19+i]*scale
            text(im,name,920,y)
            text(im,'%.2f %s'%(values[k],unit),1070,y,(15,122,121) if values[k]<=tol else (202,83,33),.73)
            curve=np.c_[np.linspace(921,1244,107),y+135-110*np.log1p(values)/np.log1p(max(values.max(),tol))].astype('int32')
            line=int(y+135-110*np.log1p(tol)/np.log1p(max(values.max(),tol)))
            cv2.line(im,(921,line),(1244,line),(218,137,86),1,cv2.LINE_AA)
            cv2.polylines(im,[curve[:k+1]],False,(15,122,121),2,cv2.LINE_AA)
            cv2.circle(im,curve[k],4,(15,122,121),-1,cv2.LINE_AA)
        text(im,'Goal ring  /  measured TCP dot',920,570,size=.55)
        text(im,'X red     Y green     Z blue',920,610,size=.55)
        text(im,'10 mm + 2 deg     /     20 Hz',920,650,size=.55)
        text(im,'PhysX replay   /   CAD hulls, neutral fingers',25,691,size=.54)
        writer.send(np.ascontiguousarray(im))
        if k==55:cv2.imwrite(str(path.with_suffix('.png')),im[:,:,::-1])
    writer.close()

if __name__=='__main__':
    tic=time.monotonic()
    key=sys.argv[1] if len(sys.argv)>1 else 'test'
    z=np.load('artifacts/'+key+'.npz')
    data=list(csv.DictReader((A/(key+'.csv')).open()))
    geo=geometry()
    for side in [0,1]:
        ids=list(range(side,len(data),2))
        success=[i for i in ids if data[i]['basic_hold']=='True']
        miss=[i for i in ids if data[i]['basic_hold']=='False']
        pick=lambda ids:sorted(ids,key=lambda i:float(data[i]['mean_mm']))[len(ids)//2]
        for name,group in [('typical',success or ids),('large rotation',[i for i in ids if float(data[i]['start_deg'])>=150]),('failed hold',miss)]:
            if group:
                i=pick(group)
                path=A/(key+str(side)+'_'+name.replace(' ','_')+'.mp4')
                render(z,i,name,geo,path)
                print(path,i,data[i]['mean_mm'],data[i]['mean_deg'])
                if key!='test':sys.exit()
    print('seconds',time.monotonic()-tic)
