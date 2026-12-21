import ctypes as ct
import time
import numpy as np
from rolling_path import best_rolling_path
from wheel_step import straight_crossing
from realtime import OnlinePlanner, ROOT, NoRoute, F, D

lib=ct.CDLL(str(ROOT/'libm545drive.so'))
solve=lib.free_route
solve.argtypes = [F,ct.c_int,ct.c_int]+[ct.c_double]*7+[D,D,ct.c_int,ct.c_int]
solve.restype = ct.c_int

lib.rolling_cost.argtypes=[F,ct.c_int,ct.c_int]+[ct.c_double]*3+[D,ct.c_int,ct.c_int]
lib.rolling_cost.restype=ct.c_double

lib.parking_map.argtypes=[F,ct.c_int,ct.c_int]+[ct.c_double]*3+[ct.c_int,np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')]
lib.parking_map.restype=None

def parking_mask(planner):
    grid,pix=planner.snapshot
    stride=max(1,round(.25/grid.res))
    mask=np.empty(grid.z[::stride,::stride].shape,dtype=np.uint8)
    lib.parking_map(pix,grid.z.shape[1],grid.z.shape[0],grid.res,*grid.origin,stride,mask)
    return mask,stride

def route(planner, a, b):
    tic = time.perf_counter()
    g, pix = planner.snapshot
    a,b = np.asarray(a,float),np.asarray(b,float)
    if a.shape!=(2,) or b.shape!=(2,) or not np.isfinite([a,b]).all():
        raise ValueError('请选择地图内的两个点')
    if not np.isfinite(g.at(g.z,[a,b])).all():
        raise NoRoute('选点超出了高程图')
    if np.linalg.norm(b-a)<.20:
        raise NoRoute('A、B 距离不足 0.20 m，车辆已在到达范围内')
    poses=np.empty((2048,3))
    nr,nc=g.z.shape
    n=solve(pix,nc,nr,g.res,*g.origin,*a,*b,planner.weights[0],poses,len(poses),0)
    articulated=False
    timeout=n==-4
    crossing=None
    if n in (-4,0):
        crossing=straight_crossing(g,a,b,1) or straight_crossing(g,a,b,-1)
    if n<=0 and crossing is None:
        articulated=True
        n=solve(pix,nc,nr,g.res,*g.origin,*a,*b,planner.weights[0],poses,len(poses),1)
        timeout|=n==-4
    if n in (-4,0) and crossing is None:
        # Rolling motions are reversible. An approach from the other end can escape a search dead end.
        backwards=solve(pix,nc,nr,g.res,*g.origin,*b,*a,planner.weights[0],poses,len(poses),1)
        if backwards>0:
            n=backwards;poses[:n]=poses[:n][::-1].copy()
        timeout|=backwards==-4
    if n in (-2,-3):
        raise NoRoute(('终点 B' if n==-2 else '起点 A')+' 在 32 个候选车头方向上均无法满足四轮停稳约束，请移动选点')
    if crossing is not None:
        result=crossing
    elif n>0:
        xyz=poses[:n].copy()
        xyz[:,2]=np.unwrap(xyz[:,2])
        xyz=best_rolling_path(planner,xyz,articulated,lib.rolling_cost)
        result=dict(xy=xyz[:,:2],yaw=xyz[:,2],joints=None,maneuvers=[])
    else:
        try:
            r=planner.plan(a,b,joints=True)
        except NoRoute as exc:
            raise NoRoute('A、B 均有候选停车姿态；'+('实时搜索到达时限，未连通两点' if timeout else '当前动作集合未能连通两点')) from exc
        result=dict(xy=r['xy'],yaw=np.full(len(r['xy']),np.arctan2(*(b-a)[::-1])),joints=r['joints'],maneuvers=r['maneuvers'],segments=r['segments'])
    result['articulated']=articulated and result['joints'] is None
    dif=np.diff(result['xy'],axis=0)
    a_mid=(result['yaw'][:-1]+result['yaw'][1:])*.5
    result['gear']=np.where(dif[:,0]*np.cos(a_mid)+dif[:,1]*np.sin(a_mid)<-1e-7,-1,1)
    result['ms']=(time.perf_counter()-tic)*1000
    return result
