"""Run once on a disjoint seed range after model selection; keep every result."""
import json,argparse,time
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from trial import trial
from actor import load_policy
from manual_test import manual
from ground import HERE

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--weights',type=Path,default=HERE/'blind.npz')
    p.add_argument('--workers',type=int,default=12)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();w=load_policy(a.weights)
    modes=('blind','legacy','hold')
    seeds=range(1_600_000,1_600_096)
    # One continuous forward drive and one stop / reverse drive per seed.
    jobs=[(seed,style,w,mode,True) for seed in seeds for style in (0,2) for mode in modes]
    start=time.monotonic()
    with get_context('fork').Pool(a.workers) as pool:
        rows=pool.map(trial,jobs,1)
        free=pool.map(manual,[(s,w,mode) for s in range(12_600_000,12_600_036) for mode in modes],1)
    summary={}
    for m in modes:
        group=[r for r in rows if r['mode']==m]
        summary[m]=dict(runs=len(group),finished=sum(r['finish'] for r in group),body_contacts=sum(r['body_contact'] for r in group),
                        mean_run_rms_deg=float(np.mean([r['rms_deg'] for r in group])),worst_peak_deg=max(r['peak_deg'] for r in group),
                        worst_seed=max(group,key=lambda r:r['peak_deg'])['seed'],unloaded_runs=sum(r['unloaded_s']>0 for r in group),
                        unloaded_s=sum(r['unloaded_s'] for r in group),min_wheel_N=min(r['min_wheel_N'] for r in group))
    tiers={}
    for level in range(3):
        tiers[level]={}
        for m in modes:
            g=[r for r in rows if r['seed']%3==level and r['mode']==m]
            tiers[level][m]=dict(runs=len(g),finished=sum(r['finish'] for r in g),worst_peak_deg=max(r['peak_deg'] for r in g),
                                  mean_rms_deg=float(np.mean([r['rms_deg'] for r in g])),unloaded_runs=sum(r['unloaded_s']>0 for r in g),
                                  unloaded_s=sum(r['unloaded_s'] for r in g),body_contacts=sum(r['body_contact'] for r in g))
    a.out.write_text(json.dumps(dict(summary=summary,by_difficulty=tiers,rows=rows,manual_drives=free,elapsed_s=time.monotonic()-start),indent=2))
    print(json.dumps(summary,indent=2))
