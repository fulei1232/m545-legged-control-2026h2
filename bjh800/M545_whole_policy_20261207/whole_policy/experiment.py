"""MuJoCo policy search and a predeclared paired benchmark; no test-based selection."""
import argparse,json,time,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from physics import WholePlanner,ROOT,np,torch,case,replay
from pathlib import Path
CACHE={}
def worker(args):
    weights,delta,seed,group=args
    torch.set_num_threads(1)
    if weights and delta is None:
        if weights not in CACHE:CACHE[weights]=WholePlanner(weights)
        p=CACHE[weights]
    elif weights:
        if weights not in CACHE:
            p=WholePlanner(weights); params=[p.net.adapter,p.net.selector.bias,p.net.route.bias,p.net.joints[-1].bias]
            CACHE[weights]=(p,params,[v.detach().clone() for v in params])
        p,params,base=CACHE[weights];j=0
        with torch.no_grad():
            for v,original in zip(params,base):
                n=v.numel();v.copy_(original+torch.as_tensor(delta[j:j+n],dtype=v.dtype));j+=n
    else:p=None
    return replay(*case(seed,group),p)
SCALE=np.r_[[.20,.35,.55,.08,.08,.08,.08,.13,.30],np.full(3,.30),np.full(51,.065),np.full(17,.085)]
def mapjobs(pool,runs):
    return list(pool.map(worker,runs,chunksize=1))
def valset():
    return [(521000+i,('random','rough','cross')[i%3]) for i in range(12)]
def testset():
    return [(872100+i,('random','rough','cross')[i%3]) for i in range(96)]
def save_json(file,data):file.write_text(json.dumps(data,ensure_ascii=False,indent=1,allow_nan=False))
def fit(root,workers):
    tic=time.monotonic();out=root/'physics_train';out.mkdir(exist_ok=True)
    rng=np.random.default_rng(55121);delta=np.zeros((4,len(SCALE)));best=None;log=[]
    files=[str(root/f'seed{i}.pt') for i in range(4)]
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('fork')) as pool:
        for gen in range(9):
            if gen in (0,4,8):
                vals=mapjobs(pool,[(f,v,s,g) for f,v in zip(files,delta) for s,g in valset()])
                for rank,row in enumerate(np.array(vals,dtype=object).reshape(4,-1)):
                    key=(sum(r['ok'] for r in row),np.mean([r['score'] for r in row]))
                    if best is None or key>best[0]:best=(key,rank,delta[rank].copy(),gen)
                save_json(out/f'validation{gen}.json',vals);print('validation',gen,best[0],best[1],flush=True)
            if gen==8:break
            noise=rng.normal(size=(4,6,len(SCALE)))
            samples=[[(653000+gen*36+j*3+i,('random','cross','rough')[(gen+j+i)%3]) for i in range(3)] for j in range(6)]
            jobs=[(f,v+sign*SCALE*pert,s,g) for f,v,directions in zip(files,delta,noise)
                  for j,pert in enumerate(directions) for sign in (1,-1) for s,g in samples[j]]
            vals=mapjobs(pool,jobs);scores=np.array([r['score'] for r in vals]).reshape(4,6,2,3).mean(-1)
            for rank in range(4):
                a=scores[rank,:,0]-scores[rank,:,1]
                delta[rank]+=.35*SCALE*(noise[rank]*np.clip(a/max(.12,a.std()),-2,2)[:,None]).mean(0)
                delta[rank]=np.clip(delta[rank],-3*SCALE,3*SCALE)
            save_json(out/f'rollouts{gen}.json',dict(cases=samples,score=scores.tolist(),results=vals))
            log.append([gen,len(jobs),time.monotonic()-tic]);print('physics generation',log[-1],flush=True)
    key,rank,offset,gen=best;p=WholePlanner(files[rank])
    with torch.no_grad():
        j=0
        for v in [p.net.adapter,p.net.selector.bias,p.net.route.bias,p.net.joints[-1].bias]:
            n=v.numel();v.add_(torch.as_tensor(offset[j:j+n],dtype=v.dtype));j+=n
    torch.save(p.net.state_dict(),root/'whole.pt')
    save_json(out/'selection.json',dict(rank=rank,generation=gen,validation_success=int(key[0]),score=key[1],generations=log,rollouts=sum(x[1] for x in log),seconds=time.monotonic()-tic))
def evaluate(root,which,workers):
    weights=str(root/'whole.pt') if which=='learned' else None
    jobs=[(weights,None,s,g) for s,g in testset()]
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('fork')) as pool:results=mapjobs(pool,jobs)
    result=[dict(seed=s,group=g,**r) for (s,g),r in zip(testset(),results)]
    save_json(root/(which+'.json'),result);print(which,len(result),sum(r['ok'] for r in result),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('task',choices=['fit','baseline','learned']);ap.add_argument('root',type=Path);ap.add_argument('--workers',type=int,default=24)
    a=ap.parse_args();torch.set_num_threads(1);a.root.mkdir(exist_ok=True,parents=True)
    if a.task=='fit':fit(a.root.resolve(),a.workers)
    else:evaluate(a.root.resolve(),a.task,a.workers)
