"""One request at a time, including raster conversion and transfer of the full result to CPU."""
import argparse,json,time
from physics import WholePlanner,torch,case,np
from experiment import testset
from oblique import oblique
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('weights');ap.add_argument('--device',default='cuda:0')
    a=ap.parse_args();torch.set_num_threads(1);tic=time.perf_counter();p=WholePlanner(a.weights,a.device)
    load=(time.perf_counter()-tic)*1000;values=[];first=None
    cases=[(s,g) for s,g in testset()]+[(i,'oblique') for i in range(912300,912332)]
    for s,g in cases:
        grid,start,end=oblique(s) if g=='oblique' else case(s,g)
        for i in range(4):
            r=p.plan(grid.z,grid.origin,grid.res,start,end)
            assert np.allclose(r['xy'][[0,-1]],[start,end],atol=1e-5) and np.isfinite(r['joints']).all() and r['joints'].shape==(len(r['t']),20)
            if first is None:first=r['ms']
            if i:values.append(r['ms'])
    print(json.dumps(dict(device=a.device,model_load_ms=load,first_plan_ms=first,n=len(values),p50=float(np.median(values)),p95=float(np.percentile(values,95)),max=max(values))))
