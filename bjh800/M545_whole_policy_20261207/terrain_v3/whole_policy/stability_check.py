"""Matched held-out measurements of route shape and actual body tilt."""
import json,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from stability_train import WholePlanner,np,torch,make_case,replay,examples,Candidate,Raster
from grounds import ridge_map
def layout(seed,group):
    if group=='ridge' or group=='mirror':
        g=ridge_map()
        if group=='mirror':g=Raster(g.z[::-1],g.origin,g.res)
        return g,np.array([0.,0.]),np.array([38.,0.])
    if group=='flat':
        g=ridge_map();return Raster(g.z*0,g.origin,g.res),np.array([0.,0.]),np.array([38.,0.])
    return make_case(seed,group)
policy=None
def run(arg):
    global policy
    weights,seed,group=arg
    torch.set_num_threads(1)
    if policy is None:policy=WholePlanner(weights)
    g,a,b=layout(seed,group)
    ref=policy.plan(g.z,g.origin,g.res,a,b)
    perp=(b-a)[::-1]*[-1,1]/np.linalg.norm(b-a)
    y=(ref['xy']-a)@perp
    r=replay(g,a,b,Candidate(ref))
    return dict(seed=seed,group=group,lateral=float(y[np.argmax(abs(y))]),mode=ref.get('route_mode'),**r)

def check(weights,out):
    cases=examples(1893000,100)+[(0,'ridge'),(0,'mirror'),(0,'flat'),(872105,'cross')]
    with ProcessPoolExecutor(9) as pool:rows=list(pool.map(run,[(weights,s,g) for s,g in cases]))
    Path(out).write_text(json.dumps(rows,indent=1))
if __name__=='__main__':check(*sys.argv[1:])
