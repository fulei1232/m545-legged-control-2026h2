"""Compare a rolling route with continuous bends around the same terrain."""
import numpy as np

def rounded(poses):
    # Round within each gear; keep the exact stopping pose wherever the vehicle reverses.
    dv=np.diff(poses[:,:2],axis=0)
    gear=np.sign(np.sum(dv*np.stack([np.cos(poses[:-1,2]),np.sin(poses[:-1,2])],axis=1),axis=1))
    chunks=[poses[0:1]]
    for i in range(1,len(poses)-1):
        p=poses[i]
        if gear[i]!=gear[i-1]:
            chunks.append(p[None,:]);continue
        left=(poses[i-1]-p)*.4;right=(poses[i+1]-p)*.4
        t=np.linspace(0.,1.,5)[:,None]
        chunks.append(p+(1-t)**2*left+t*t*right)
    return np.vstack([*chunks,poses[-1:]])

def best_rolling_path(planner,poses,articulated,score):
    g,pix=planner.snapshot
    def value(path):
        return score(pix,g.z.shape[1],g.z.shape[0],g.res,*g.origin,path,len(path),int(articulated))
    best=poses;cost=value(poses)
    if len(poses)>2:
        curve=rounded(poses)
        v=value(curve)
        if v<cost:best,cost=curve,v
    a,b=poses[[0,-1],:2];length=np.linalg.norm(b-a)
    if length<4:return best
    unit=(b-a)/length;side=np.array([-unit[1],unit[0]])
    t=np.linspace(0.,1.,int(np.ceil(length/.55))+1)
    line=a+(length*t[:,None])*unit;az=np.arctan2(unit[1],unit[0])
    # All candidates land on the clicked coordinates. Terrain validation includes the wheel steering offsets.
    for metres in (0.,2.,-2.,4.,-4.,6.,-6.,8.,-8.,11.,-11.):
        if abs(metres)*2*np.pi**2/length**2>.185:continue
        offset=metres*np.sin(np.pi*t)**2
        course=az+np.arctan((metres*np.pi/length)*np.sin(2*np.pi*t))
        candidate=np.column_stack([line+offset[:,None]*side,course])
        v=value(candidate)
        if v<cost:best,cost=candidate,v
    return best
