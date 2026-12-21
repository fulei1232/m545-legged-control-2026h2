"""Commit a trajectory using surveyed trench descriptors and initial chassis/wheel positions."""
from types import SimpleNamespace
from train import predict, features, unpack
from skill import *

def plan(g,base_xy,wheel_xyz,weights):
    action=predict(features(g),weights)
    w=SimpleNamespace(g=g,wx=np.asarray(wheel_xyz))
    mode,z=unpack(action)
    t,u,ds,vel=command(w,mode,z)
    vy=vel*np.sin(u[:,8])
    xy=np.c_[ds,np.r_[0.,np.cumsum(vy[:-1])*DT]]+base_xy
    return action,t,xy,u

def save_plan(path,t,xy,u):
    columns=[f'{leg}_{suffix}' for leg in LEG for suffix in ('HFE_rad','wheel_rad_s')]
    columns += [leg+'_steer_rad' for leg in LEG]+[leg+'_HAA_rad' for leg in LEG]+['turn_rad','boom_rad','dipper_rad','extension_m']
    np.savetxt(path,np.c_[t,xy,u],delimiter=',',header=','.join(['time_s','chassis_x_m','chassis_y_m']+columns),comments='',fmt='%.8f')

if __name__=='__main__':
    import sys
    from mixed import site_case
    w=World(site_case(int(sys.argv[1])))
    with np.load(ROOT/'policy.npz') as weights:a,t,xy,u=plan(w.g,w.xy,w.wx,weights)
    save_plan(sys.argv[2],t,xy,u);print('action',a,'frames',len(t))
