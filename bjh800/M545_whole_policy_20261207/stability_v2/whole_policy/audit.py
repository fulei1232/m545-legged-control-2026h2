from experiment import worker,testset,case,SCALE,save_json,WholePlanner,torch,np,replay,Path
from oblique import oblique
from concurrent.futures import ProcessPoolExecutor
import argparse,time,json
from drive_plan import OnlinePlanner,route,NoRoute

def paired_change(rows,key):
    if not rows:return None
    old,new=np.array([[r[a][key] for r in rows] for a in ['baseline','learned']])
    rng=np.random.default_rng(87367);ii=rng.integers(len(old),size=(4000,len(old)))
    ratio=100*(new[ii].mean(1)/old[ii].mean(1)-1)
    return dict(percent=100*(new.mean()/old.mean()-1),bootstrap95=np.percentile(ratio,[2.5,97.5]).tolist(),
                lower=int((new<old).sum()))

def run_oblique(arg):
    seed,w=arg;g,a,b=oblique(seed);p=WholePlanner(w)
    return dict(seed=seed,group='oblique',baseline=replay(g,a,b),learned=replay(g,a,b,p))
def all_cases():
    for s,group in testset():yield s,group,case(s,group)
    for s in range(912300,912332):yield s,'oblique',oblique(s)
def main(root):
    torch.set_num_threads(1)
    weights=root/'whole.pt'
    with ProcessPoolExecutor(9) as pool:extra=list(pool.map(run_oblique,[(s,weights) for s in range(912300,912332)]))
    save_json(root/'oblique.json',extra)
    old=json.loads((root/'baseline.json').read_text())
    new=json.loads((root/'learned.json').read_text())
    assert [x['seed'] for x in old]==[x['seed'] for x in new]
    rows=[dict(seed=a['seed'],group=a['group'],baseline=a,learned=b) for a,b in zip(old,new)]+extra
    p=WholePlanner(weights);lat=[];base=[];cold=None;example=None
    for seed,group,(g,a,b) in all_cases():
        # The clock includes native heightfield resampling, NN, dense interpolation, and host output.
        for j in range(4):
            plan=p.plan(g.z,g.origin,g.res,a,b)
            if cold is None:cold=plan['ms']
            if j:lat.append(plan['ms'])
        if example is None and group=='oblique':
            example=seed
            np.savez_compressed(root/'example.npz',z=g.z,origin=g.origin,res=g.res,a=a,b=b,**{k:plan[k] for k in ('xy','yaw','joints','t','lift','gear')})
        planner=OnlinePlanner(g.z,g.origin,g.res);t=time.perf_counter()
        try:route(planner,a,b)
        except NoRoute:pass
        base.append((time.perf_counter()-t)*1000)
    groups={}
    for group in ['all','random','rough','cross','oblique']:
        subset=rows if group=='all' else [r for r in rows if r['group']==group]
        pair=[r for r in subset if r['baseline']['ok'] and r['learned']['ok']]
        entry=dict(n=len(subset),paired=len(pair),work_change=paired_change(pair,'work_kj'),time_change=paired_change(pair,'time_s'))
        for alg in ['baseline','learned']:
            rr=[r[alg] for r in subset];passed=[q for q in rr if q['ok']]
            entry[alg]=dict(ok=len(passed),arrived=sum(x.get('arrived',False) for x in rr),
                contact=sum(x.get('contact_ticks',0)>0 for x in rr),no_plan=sum(x.get('reason','').startswith('plan:') for x in rr),
                two_unloaded=sum(x.get('max_unloaded',0)>=2 for x in rr),
                physically_clear_by_leg=np.sum([x.get('clear_cross_ticks',[0]*4) for x in rr],0).tolist() if rr else [],
                crossing_cases_by_leg=np.sum([np.array(x.get('clear_cross_ticks',[0]*4))>0 for x in rr],0).tolist(),
                commanded_cross_cases_by_leg=np.sum([np.array(x.get('commanded_supported_cross_ticks',[0]*4))>=2 for x in rr],0).tolist(),
                work_kj=np.mean([r[alg]['work_kj'] for r in pair]) if pair else None,
                time_s=np.mean([r[alg]['time_s'] for r in pair]) if pair else None,
                rms_tilt_deg=np.mean([r[alg]['rms_tilt_deg'] for r in pair]) if pair else None,
                bad_gap_cases=sum(x.get('bad_gap_checks',0)>=2 for x in rr),
                peak_deg=np.mean([r[alg]['peak_deg'] for r in pair]) if pair else None)
        groups[group]=entry
    pct=lambda seq:dict(zip(['p50','p95','max'],np.percentile(seq,[50,95,100]).tolist()))
    save_json(root/'report.json',dict(groups=groups,cold_first_plan_ms=cold,warm_plan_ms=pct(lat),baseline_ms=pct(base),planned_points_dt=.05,example_seed=example))
    print(json.dumps(groups['all']),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);main(ap.parse_args().root)
