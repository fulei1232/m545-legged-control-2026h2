"""Build the paired held-out metrics and verify the exported planner on its normal CPU entry point."""
import argparse
import json
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

from terrain_bench import layout, summary, GROUPS
from inference import WholePlanner


def package(work, out, weight):
    torch.set_num_threads(1)
    out.mkdir(parents=True,exist_ok=True)
    folder=Path(__file__).resolve().parent
    new=json.loads((work/'test'/(weight.stem+'.json')).read_text())
    old=json.loads((work/'test'/'whole.json').read_text())
    assert [(r['group'],r['seed']) for r in new]==[(r['group'],r['seed']) for r in old]
    stats=dict(n=len(new),selected=weight.name,before=summary(old),after=summary(new))
    together=[(a,b) for a,b in zip(old,new) if a['ok'] and b['ok']]
    dataset=work/'stability_ablation'/(weight.stem+'_no_world.json') if out.name=='stable_release' else work/'ablation'/'no_world_update.json'
    ablated=json.loads(dataset.read_text())
    assert [r['seed'] for r in ablated]==[r['seed'] for r in new[:len(ablated)]]
    stats['world_update_ablation']={'off':summary(ablated),'on':summary(new[:len(ablated)])}
    stats['paired_successes']=len(together)
    for key in ['work_kj','time_s','peak_deg']:
        stats[key]=np.array([[a[key],b[key]] for a,b in together]).mean(0).tolist()
    stats['groups']={k:{ver:summary([r for r in rows if r['group']==k]) for ver,rows in [('old',old),('new',new)]} for k in GROUPS+('terraces','gates')}
    for name,rows in [('before',old),('after',new)]:
        stats[name]['zero_switch_rolling'] = sum(r['ok'] and r.get('rolling') and r.get('actual_switches')==0 for r in rows)
        stats[name]['executed_rolling'] = sum(r.get('rolling',False) and 'peak_deg' in r for r in rows)
        stats[name]['planned_rejections'] = sum('ms' not in r for r in rows)
    shutil.copy2(weight,out/'whole.pt')
    model=WholePlanner(out/'whole.pt')
    ms=[]; cold=None
    for i in range(200):
        row=new[i]
        grid,a,b=layout(row['seed'],row['group'])
        start=time.perf_counter()
        try:
            ref=model.plan(grid.z,grid.origin,grid.res,a,b)
        except ValueError:
            continue
        elapsed=(time.perf_counter()-start)*1000
        if cold is None:
            cold=elapsed
        else:
            ms.append(elapsed)
        assert ref['contact'].sum(1).min()>=3 and np.isfinite(ref['joint_position_ref']).all()
    stats['latency_cpu_ms']=dict(first=cold,p50=float(np.median(ms)),p95=float(np.percentile(ms,95)),n=len(ms))
    demo=next(b for a,b in zip(old,new) if b['group']=='gates' and b['ok'] and b['peak_deg']<4 and (not a['ok'] or a.get('peak_deg',0)>6))
    grid,a,b=layout(demo['seed'],demo['group'])
    ref=model.plan(grid.z,grid.origin,grid.res,a,b)
    np.savez_compressed(out/'bend_demo.npz',seed=demo['seed'],z=grid.z,origin=grid.origin,res=grid.res,a=a,b=b)
    np.savez_compressed(out/'example_trajectory.npz',**{k:ref[k] for k in ('xy','yaw','t','lift','gear','contact','joints','joint_position_ref')})
    stats['demo']={'seed':demo['seed'],'family':demo['group'],'peak_deg':demo['peak_deg']}
    # Full-width vertical excavation, bounded map, depth beyond the machine's working envelope.
    barrier=grid.z.copy()
    xx,yy=np.meshgrid(grid.origin[0]+np.arange(barrier.shape[1])*grid.res,grid.origin[1]+np.arange(barrier.shape[0])*grid.res)
    axis=(b-a)/np.linalg.norm(b-a)
    barrier[:]=np.where(abs((xx-a[0])*axis[0]+(yy-a[1])*axis[1]-np.linalg.norm(b-a)/2)<3.,-4.,0.)
    try:
        model.plan(barrier,grid.origin,grid.res,a,b)
    except ValueError as e:
        stats['blocked_map']=str(e)
    else:
        raise AssertionError('Unreachable full-width trench accepted')
    (out/'report.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2))
    train={split:json.loads((work/'data'/split/'summary.json').read_text()) for split in ('train','valid')}
    train['seeds']=[json.loads((work/'trained'/f'seed{i}.json').read_text()) for i in range(4)]
    train['return_fit_maps']=1536;train['return_validation_maps']=128
    train['return_selection']=json.loads((work/'fit_returns'/'selection.json').read_text())
    (out/'training.json').write_text(json.dumps(train,indent=2))
    shutil.copy2(work/'test'/'whole.json',out/'previous_cases.json')
    shutil.copy2(work/'test'/(weight.stem+'.json'),out/'new_cases.json')
    with zipfile.ZipFile(out/'M545-whole-policy.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ('network.py','inference.py','terrain_policy.py','terrain_guard.py','plan_file.py'):
            z.write(folder/name,'M545-whole-policy/'+name)
        for name in ('whole.pt','bend_demo.npz','example_trajectory.npz','report.json','training.json','previous_cases.json','new_cases.json'):
            z.write(out/name,'M545-whole-policy/results/'+name)
        z.write(folder/'TERRAIN.md','M545-whole-policy/README.md')
    with zipfile.ZipFile(out/'M545-whole-policy.zip') as z:
        assert z.testzip() is None
    print(json.dumps({k:v for k,v in stats.items() if k!='groups'},ensure_ascii=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('work',type=Path);ap.add_argument('out',type=Path);ap.add_argument('weight',type=Path)
    a=ap.parse_args();package(a.work,a.out,a.weight)
