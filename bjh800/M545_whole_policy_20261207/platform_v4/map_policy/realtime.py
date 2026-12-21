"""Persistent online planner. Importing and calling this module never loads MuJoCo."""
import ctypes as ct
import os
from types import SimpleNamespace
from map_graph import ROOT,Raster,NoRoute,geometry,DELTA,BAND,np
from trajectory import decode
F=np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS')
D=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
I=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
class OnlinePlanner:
    def __init__(self,z,origin,res):
        lib=ct.CDLL(str(ROOT/('m545route.dll' if os.name=='nt' else 'libm545route.so')))
        self.solve=lib.route;self.solve.argtypes=[F,ct.c_int,ct.c_int]+[ct.c_double]*8+[ct.c_int,ct.c_double,ct.c_int,ct.c_int,I,ct.c_int,D,D,D,D]
        self.solve.restype=ct.c_int
        self.weights=tuple(np.ascontiguousarray(np.load(ROOT/name),dtype=np.float64) for name in ('work.npy','pace.npy','global_actor.npy'))
        self.set_map(z,origin,res)
    def set_map(self,z,origin,res):
        # Atomically replace the snapshot so a running query can finish on its own map.
        grid=Raster(np.array(z,copy=True),np.array(origin,copy=True),res)
        pixels=np.ascontiguousarray(np.stack([grid.z,grid.deck,grid.void,grid.grade,grid.rim,grid.roll_void,grid.rock_grade],axis=-1),dtype='f')
        self.snapshot=(grid,pixels)
    def plan(self,start,goal,*,joints=False):
        grid,pix=self.snapshot
        a=np.asarray(start,dtype=float);b=np.asarray(goal,dtype=float)
        if a.shape!=(2,) or b.shape!=(2,) or not np.isfinite([a,b]).all():raise ValueError('Expected two finite metric coordinates')
        if not np.isfinite(grid.at(grid.z,np.stack([a,b]))).all():raise NoRoute('Unmapped endpoint')
        distance=np.linalg.norm(b-a)
        if distance<1e-5:
            return dict(xy=a[None,:].copy(),maneuvers=[],arrived=True)
        fw=(b-a)/distance;rot=np.array([fw,[-fw[1],fw[0]]]);nr,nc=grid.z.shape
        corners=grid.origin+np.array([[0,0],[nc-1,0],[0,nr-1],[nc-1,nr-1]])*grid.res
        lat=(corners-a)@rot[1];r0=max(1,round(distance/10));last=None
        for band,change in [(BAND,0),(BAND,1),(.25,0),(.25,-1),(.25,1)]:
            n=max(1,r0+change)
            if last==(band,n):continue
            last=(band,n)
            lane0=int(np.floor(lat.min()/band));count=int(np.ceil(lat.max()/band))-lane0+1
            jumps=np.ascontiguousarray(DELTA if band==BAND else np.arange(-18,19),dtype='i')
            out=np.empty((n,14),dtype='d')
            if self.solve(pix,nc,nr,grid.res,*grid.origin,*a,*fw,distance,n,band,lane0,count,jumps,len(jumps),*self.weights,out):break
        else:raise NoRoute('No feasible forward/crab route; discard the previous plan')
        length=distance/n;r=SimpleNamespace(a=a,rot=rot,length=length)
        route=[];paces=[];spec=[];events=[];pieces=[]
        for i,row in enumerate(out):
            y0,y1,m,begin,end,pace,duration=row[:7];m=int(m)
            route.append((y0,y1,m,begin,end));paces.append(int(pace));spec.append((row[7:],duration))
            s=np.linspace(0.,length,max(2,int(np.ceil(length/.2))+1));y,_=geometry(s,length,y0,y1)
            path=np.c_[s+i*length,y]@rot+a;pieces.append(path if i==0 else path[1:])
            if m:
                # Report chassis locations at lift-command onset and completion as well as at the obstacle edges.
                stations=np.clip([begin-1.,begin,end,end+1.],0,length)
                pts=np.c_[i*length+stations,np.full(4,y0)]@rot+a
                events.append(dict(leg=('LF','RF')[m-1],lift_start_xy=pts[0].tolist(),cross_enter_xy=pts[1].tolist(),cross_exit_xy=pts[2].tolist(),landing_end_xy=pts[3].tolist()))
        result=dict(xy=np.vstack(pieces),maneuvers=events,arrived=False)
        if joints:
            xy,u,_,_,segments,_=decode(grid,r,route,paces,spec);result.update(xy=xy,t=np.arange(len(u))*.05,joints=u,segments=segments)
        return result
