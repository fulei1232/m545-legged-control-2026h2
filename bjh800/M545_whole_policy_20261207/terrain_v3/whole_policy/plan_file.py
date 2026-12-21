"""Export an entire plan for an existing metric elevation map."""
import argparse
from inference import WholePlanner,ROOT,torch,np
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('map',help='NPZ containing z[y,x], origin [x,y], and scalar res (m)')
    ap.add_argument('output',help='new NPZ file for the whole trajectory')
    ap.add_argument('--a',type=float,nargs=2,required=True);ap.add_argument('--b',type=float,nargs=2,required=True)
    ap.add_argument('--weights',default=ROOT/'results'/'whole.pt')
    args=ap.parse_args();torch.set_num_threads(1)
    planner=WholePlanner(args.weights)
    with np.load(args.map,allow_pickle=False) as g:p=planner.plan(g['z'],g['origin'],float(g['res']),args.a,args.b)
    np.savez_compressed(args.output,**{k:p[k] for k in ('xy','yaw','t','joints','lift','gear','contact','joint_position_ref') if k in p})
    print(f"{len(p['t'])} samples, {p['ms']:.2f} ms")
