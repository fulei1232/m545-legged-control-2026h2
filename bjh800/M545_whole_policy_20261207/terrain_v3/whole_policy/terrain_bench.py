"""Paired physical replay, including planning failures and genuinely different map generators."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from terrain_data import terrain_case, GROUPS, Raster
from inference import WholePlanner
from physics import replay
from stability_train import Candidate

models={}


def layout(seed,group):
    if group in GROUPS:
        return terrain_case(seed,group)
    rng=np.random.default_rng(seed);res=.18;d=rng.uniform(30,43)
    x,y=np.meshgrid(np.arange(-7,d+7,res),np.arange(-16,16.01,res))
    env=np.clip((x-2)/4,0,1)*np.clip((d-x-2)/4,0,1)
    z=.12*np.sin(.31*x+.35*y)+.07*np.cos(.22*x-.51*y)
    if group=='terraces':
        for i in range(3):
            skew=rng.uniform(-.42,.42)
            z+=rng.uniform(.25,.66)*np.tanh((x-(i+1)*d/4+skew*y)/rng.uniform(.6,1.5))
    else:
        for i in range(2):
            gate=(-1)**i*rng.choice([-1,1])*rng.uniform(2.3,4.8)
            ridge=np.clip((1.35-abs(x-(i+1)*d/3-.19*y))/.65,0,1)
            z+=ridge*rng.uniform(.7,1.3)*np.clip((abs(y-gate)-2.4)/1.0,0,1)
    return Raster(z*env,[-7,-16],res),np.array([0.,0.]),np.array([d,0.])


def run(arg):
    weights,seed,group=arg
    torch.set_num_threads(1)
    if weights not in models:
        models[weights]=WholePlanner(weights)
    g,a,b=layout(seed,group)
    try:
        ref=models[weights].plan(g.z,g.origin,g.res,a,b)
        assert np.allclose(ref['xy'][[0,-1]],[a,b]) and np.isfinite(ref['joints']).all()
        if 'contact' in ref:
            assert ref['contact'].shape==(len(ref['t']),4) and ref['contact'].sum(1).min()>=3
        r=replay(g,a,b,Candidate(ref),contact_audit=seed>=4100000)
        r.update(ms=ref['ms'],steps=len(ref['maneuvers']),rolling=bool(ref['stabilized_roll']))
    except (ValueError,AssertionError) as e:
        r=dict(ok=False,reason=str(e))
    return dict(seed=seed,group=group,**r)


def summary(rows):
    peak=[r['peak_deg'] for r in rows if 'peak_deg' in r]
    def metric(key, op=np.mean):
        values=[r[key] for r in rows if key in r]
        return float(op(values)) if values else None
    return dict(n=len(rows),passed=sum(r['ok'] for r in rows),measured=len(peak),stable5=sum(r['ok'] and r['peak_deg']<=5 for r in rows),
                mean=metric('peak_deg'),p95=metric('peak_deg',lambda x:np.percentile(x,95)),worst=metric('peak_deg',np.max),
                roll_p95=metric('peak_roll_deg',lambda x:np.percentile(x,95)),pitch_p95=metric('peak_pitch_deg',lambda x:np.percentile(x,95)),
                over10=sum(v>10 for v in peak),all_rolling_loaded=sum(r.get('rolling',False) and r.get('ok',False) and r.get('max_unloaded',4)==0 for r in rows))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);ap.add_argument('weights',nargs='+')
    ap.add_argument('--test',action='store_true');ap.add_argument('--n',type=int,required=True);ap.add_argument('--workers',type=int,default=34)
    a=ap.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    groups=GROUPS+(('terraces','gates') if a.test else ())
    begin=4100000 if a.test else 3800000
    scores={}
    for weight in a.weights:
        name=Path(weight).stem;dest=a.out/(name+'.json')
        if dest.exists():
            rows=json.loads(dest.read_text())
            assert len(rows)==a.n and rows[0]['seed']==begin
        else:
            with ProcessPoolExecutor(a.workers) as pool:
                rows=list(pool.map(run,[(weight,begin+i,groups[i%len(groups)]) for i in range(a.n)],chunksize=2))
            dest.write_text(json.dumps(rows))
        scores[name]=summary(rows)
        print(name,scores[name],flush=True)
    (a.out/'summary.json').write_text(json.dumps(scores,indent=2))
