"""Compare candidate checkpoints on 24 validation maps before opening the test set."""
import argparse,hashlib,json,shutil
from pathlib import Path
from multiprocessing import get_context
import numpy as np
from actor import load_policy
from trial import trial

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('candidates',type=Path,nargs=2);p.add_argument('--out',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    args=p.parse_args();scores={}
    assert not args.out.exists() and not args.report.exists()
    with get_context('fork').Pool(22) as pool:
        for path in args.candidates:
            w=load_policy(path)
            rs=pool.map(trial,[(11_300_000+i,style,w,'blind',False) for i in range(24) for style in (0,2)],1)
            scores[path.name]=float(np.mean([v[0] for v in rs]))
    winner=max(args.candidates,key=lambda p:scores[p.name])
    shutil.copyfile(winner,args.out)
    info={'selection':'Maximum mean reward, 24 validation seeds, two driving styles per seed.',
          'candidate_validation_rewards':scores,'selected':winner.name,'sha256':hashlib.sha256(args.out.read_bytes()).hexdigest()}
    args.report.write_text(json.dumps(info,indent=2));print(json.dumps(info),flush=True)
