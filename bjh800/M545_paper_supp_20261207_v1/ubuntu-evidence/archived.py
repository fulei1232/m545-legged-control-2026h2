from pathlib import Path
from multiprocessing import get_context
import numpy as np, sys, json,os
R=Path(__file__).resolve().parent;B=R/'base';sys.path.insert(0,str(B))
from trial import trial
from manual_test import manual
from actor import load_policy
from itertools import product
def pd(kp,kd):
 w=np.zeros((3,7));w[:2,0]=-kp;w[:2,1]=-kd;return w
def roll(job):
 name,s,style=job;w=W[name]
 if style==-2:return name,trial((s,s%6,w,'blind',False))[0]
 return name,manual((s,w,'blind')) if style==-1 else trial((s,style,w,'blind',True))
def bench(pool,names):
 jobs=[(n,s,t) for n in names for s in range(1600000,1600096) for t in (0,2)]+[(n,s,-1) for n in names for s in range(12600000,12600036)]
 with (O/'archived.jsonl').open('a',buffering=1) as out:
  for n,r in pool.imap_unordered(roll,jobs,chunksize=1):
   r['controller']=n;out.write(json.dumps(r)+'\n')
if __name__=='__main__':
 O=R/'results';assert not (O/'archived.jsonl').exists()
 W={n:pd(kp,kd) for kp,kd in product([.5,1.5,3.],[.15,.6,1.4]) for n in [f'PD_{kp}_{kd}']}
 W.update(phase1=np.load(B/'phase1.npy'),phase2=load_policy(B/'phase2.npz'),site_ppo=load_policy(B/'candidate_ppo.npz'),site_ars=load_policy(B/'candidate_ars.npz'))
 with get_context('fork').Pool(14) as p:
  jobs=[(n,s,-2) for n in W if n.startswith('PD_') for s in range(11300000,11300024)]
  scores={n:[] for n in W if n.startswith('PD_')}
  for n,v in p.imap_unordered(roll,jobs):scores[n].append(v)
  mean={k:float(np.mean(v)) for k,v in scores.items()};best=max(mean,key=mean.get)
  (O/'pd_selection.json').write_text(json.dumps(dict(grid=mean,selected=best),indent=2))
  bench(p,['phase1','phase2','site_ppo','site_ars',best])
