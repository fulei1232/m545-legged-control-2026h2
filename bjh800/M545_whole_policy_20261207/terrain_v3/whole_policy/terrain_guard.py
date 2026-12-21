"""Check the selected route against the original metric raster and export its contact schedule."""
import numpy as np
from scipy.ndimage import map_coordinates


def contact_plan(ref, z, origin, res, feet):
    z=np.asarray(z,dtype=float)
    xy, yaw, t = ref['xy'], ref['yaw'], ref['t']
    n = len(t)
    c, s = np.cos(yaw), np.sin(yaw)
    def footprint(offset):
        fx, fy = np.asarray(offset).T
        x = xy[:,0,None]+c[:,None]*fx-s[:,None]*fy
        y = xy[:,1,None]+s[:,None]*fx+c[:,None]*fy
        return np.stack([x,y],-1)
    def sample(points):
        coord = (points-origin)/res
        h = map_coordinates(z,coord.reshape(-1,2).T[::-1],order=1,cval=np.nan,prefilter=False)
        return h.reshape(coord.shape[:-1])
    pt = footprint(feet)
    h = sample(pt)
    mid = sample(footprint([[0,0],[-2.8,1],[-2.8,-1]]))
    if not (np.isfinite(h).all() and np.isfinite(mid).all()):
        raise ValueError('候选轮迹或车底超出有效高程图')
    reach = np.ptp(h,axis=1)
    if np.any(reach>2.05) or np.any(mid.max(axis=1)-h.mean(axis=1)>1.1):
        raise ValueError('候选的地形高差或车底障碍超过规划包络')
    # These thresholds describe the simulated chassis and are screening proxies.
    if np.any(np.abs(np.diff(h,axis=0))>1.1):
        raise ValueError('候选轮迹遇到超出模型范围的突变')
    contact = np.ones((n,4),dtype=bool)
    if not ref['stabilized_roll']:
        active = ref['lift']>.45
        if np.any(active.sum(1)>1):
            raise ValueError('候选出现两个摆动轮同时抬起')
        contact &= ~active
    mode = np.where(contact.all(1),0,1+np.argmin(contact,axis=1))
    boundaries = np.r_[0,1+np.flatnonzero(np.diff(mode)),n]
    segments = [dict(start=int(i),end=int(j),mode=int(mode[i])) for i,j in zip(boundaries[:-1],boundaries[1:])]
    position=ref['joints'].copy()
    omega=position[:,1:8:2].copy()
    position[0,1:8:2]=0.
    position[1:,1:8:2]=np.cumsum(omega[:-1]*np.diff(t)[:,None],axis=0)
    ref['joint_position_ref']=position
    ref['contact']=contact
    ref['segments']=segments
    ref['maneuvers']=[seg for seg in segments if seg['mode']]
