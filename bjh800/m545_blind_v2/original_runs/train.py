"""Paired augmented random search on actual MuJoCo episodes, initialized at zero."""
import argparse,json,os,time
from pathlib import Path
from multiprocessing import get_context
import numpy as np
from trial import trial,SHAPE

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=20)
    p.add_argument('--rounds',type=int,default=72)
    p.add_argument('--out',type=Path,required=True)
    cfg=p.parse_args();cfg.out.mkdir(exist_ok=False,parents=True)
    rng=np.random.default_rng(81731);w=np.zeros(SHAPE);best=-np.inf
    nd=12;keep=7;steps=0;episodes=0;seen=set()
    start=time.monotonic()
    with get_context('fork').Pool(cfg.workers) as pool,(cfg.out/'log.jsonl').open('w',buffering=1) as log:
        for k in range(cfg.rounds+1):
            row=dict(iteration=k)
            if k:
                sigma=.19*(.47**(k/cfg.rounds));lr=.12*(.5**(k/cfg.rounds))
                delta=rng.normal(size=(nd,*SHAPE))
                # A positive and negative perturbation meet the identical road and driver.
                seeds=rng.integers(1,1_000_000,size=nd)
                seen.update(seeds.tolist())
                styles=rng.integers(0,6,size=nd)
                jobs=[(seeds[j],styles[j],w+sgn*sigma*delta[j],'blind',False) for j in range(nd) for sgn in (1,-1)]
                scores=pool.map(trial,jobs,1);rew=np.array([x[0] for x in scores]).reshape(nd,2)
                steps+=sum(x[1] for x in scores);episodes+=len(scores)
                ids=np.argsort(rew.max(axis=1))[-keep:]
                gap=(rew[ids,0]-rew[ids,1])
                change=np.mean(gap[:,None,None]*delta[ids],axis=0)/max(rew[ids].std(),.025)
                w+=lr*change/ max(1,np.linalg.norm(change)/2.5)
                row.update(avg=float(rew.mean()),sigma=sigma)
            if k%6==0 or k==cfg.rounds:
                val=pool.map(trial,[(1_300_000+i,i%6,w,'blind',False) for i in range(12)],1)
                metric=float(np.mean([s[0] for s in val]))
                row['validation_reward']=metric
                np.save(cfg.out/f'iter_{k:03d}.npy',w)
                if metric>best:
                    best=metric;np.save(cfg.out/'best.npy',w);row['selected']=True
            row.update(training_steps=int(steps),training_episodes=episodes,training_maps=len(seen),elapsed_s=round(time.monotonic()-start,2))
            print(json.dumps(row),file=log)
            print(json.dumps(row),flush=True)
