from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
from grounds import make
from run_map import *
from planner import _edges
def collect(seed):
    g,a,b=make(seed)
    try:_edges(g,a,b,0)
    except NoRoute:return []
    with TemporaryDirectory() as td:
        out=[run(g,a,b,Path(td),objective=obj) for obj in ('baseline','fast','slow')]
    return [(seed,s['work_features'],[d['sections'][i]['positive_work_kJ'] for d in out]) for i,s in enumerate(out[0]['sections']) if all(d['sections'][i]['ok'] for d in out)]
if __name__=='__main__':
    with ProcessPoolExecutor(20) as pool:data=[d for run in pool.map(collect,range(3350,3398)) for d in run]
    w=np.array([d[2] for d in data]);x=np.array([[1,d[1][4],d[1][5]] for d in data]);sel=np.array([d[0]%5!=0 for d in data])
    y=np.clip(w/w[:,:1]-1,-.6,.6);coef=np.linalg.solve(x[sel].T@x[sel]+np.eye(3)*1.5,x[sel].T@y[sel]).T
    np.save(ROOT/'pace.npy',coef)
    (ROOT/'pace_fit.json').write_text(json.dumps(dict(nfit=int(sel.sum()),test=int((~sel).sum()),samples=data,relative_mae=np.abs(x[~sel]@coef.T-y[~sel]).mean(0).tolist())))
    print(coef,flush=True)
