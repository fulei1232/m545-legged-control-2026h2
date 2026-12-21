from pathlib import Path
import sys,os,json,argparse
from multiprocessing import get_context
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'engine'))
import numpy as np
from trial import trial
from manual_test import manual
from actor import load_policy
def runner(k):
 s,style=k;r=manual((s,W,args.mode)) if style<0 else trial((s,style,W,args.mode,True))
 r.update(controller=args.label,condition=os.getenv('CONDITION','nominal'),split=args.split);return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('weights',type=Path);p.add_argument('out',type=Path);p.add_argument('label');p.add_argument('--mode',choices=['blind','legacy','hold'],default='blind');p.add_argument('--workers',type=int,default=12);p.add_argument('--split',choices=['original','fresh'],default='original');args=p.parse_args()
 W=np.load(args.weights,allow_pickle=False) if args.weights.suffix=='.npy' else load_policy(args.weights)
 r0,m0=(1600000,12600000) if args.split=='original' else (19100000,19200000)
 jobs=[(s,t) for s in range(r0,r0+96) for t in (0,2)]+[(s,-1) for s in range(m0,m0+36)]
 args.out.parent.mkdir(exist_ok=True,parents=True)
 done=set()
 if args.out.is_file():
  for line in args.out.read_text().splitlines():
   r=json.loads(line);assert r['controller']==args.label and r['condition']==os.getenv('CONDITION','nominal') and r['split']==args.split
   key=(r['seed'],r.get('style',-1));assert key not in done;done.add(key)
 assert done.issubset(jobs);jobs=[j for j in jobs if j not in done]
 if jobs:
  with args.out.open('a',buffering=1) as f,get_context('fork').Pool(args.workers) as pool:
   for v in pool.imap_unordered(runner,jobs):f.write(json.dumps(v)+'\n')
