from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
from grounds import make
from run_map import *
from planner import _edges
def collect(seed):
    g,a,b=make(seed)
    try:_edges(g,a,b,0)
    except NoRoute:return []
    with TemporaryDirectory() as td:r=run(g,a,b,Path(td))
    return [dict(seed=seed,x=s['work_features'],kj=s['positive_work_kJ']) for s in r['sections'] if s['ok']]
def main():
    from scipy.optimize import nnls
    with ProcessPoolExecutor(18) as p:data=[v for group in p.map(collect,range(2200,2256)) for v in group]
    x=np.array([s['x'] for s in data]);y=np.array([s['kj'] for s in data]);test=np.array([s['seed']%5==0 for s in data])
    assert sum(test)>8 and sum(~test)>40
    coef=nnls(x[~test],y[~test])[0];np.save(ROOT/'work.npy',coef)
    (ROOT/'work_fit.json').write_text(json.dumps(dict(samples=data,nfit=int(sum(~test)),ncheck=int(sum(test)),mae_kJ=float(np.abs(x[test]@coef-y[test]).mean()),mean_kJ=float(y[test].mean()),step_train=int(x[~test,5].sum())),indent=2));print(len(data),coef,flush=True)
if __name__=='__main__':main()
