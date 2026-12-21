"""Single-pass inference and reference CSV. This CLI has no MuJoCo dependency."""
import argparse
from planner import *
def load_policy():
    torch.set_num_threads(1);net=Actor();net.load_state_dict(torch.load(HERE/'actor.pt',map_location='cpu',weights_only=True));net.eval();net.physics_theta=np.load(HERE/'physics.npy',allow_pickle=False);return net
def plan_grid(net,grid):
    grid=np.asarray(grid,dtype=np.float32)
    if grid.shape!=(len(Y),len(X)) or not np.isfinite(grid).all():raise ValueError(f'Expected a finite elevation grid of shape {(len(Y),len(X))} in metres')
    return predict(net,np.ascontiguousarray(grid))
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);source=cli.add_mutually_exclusive_group(required=True)
    source.add_argument('--seed',type=int);source.add_argument('--map',type=Path,help='height grid in planner coordinates, 57 by 105, metres');cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args();g=getmap(args.seed) if args.map is None else np.load(args.map,allow_pickle=False)
    p=plan_grid(load_policy(),g)
    np.savetxt(args.out,np.c_[p['t'],p['x'],p['y'],p['yaw'],p['v'],p['curvature'],p['leg'],p['steer'],p['wheel']],delimiter=',',fmt='%.12g',header=','.join(['t_s','x_ref_m','y_ref_m','yaw_ref_rad','speed_ref_m_s','curvature_ref_rad_m']+[f'{a}_{k}' for k in ('HFE_rad','STEER_rad','WHEEL_rad_s') for a in ('LF','RF','LH','RH')]),comments='')
