from pathlib import Path
import json
import numpy as np
from stability_check import layout
from inference import WholePlanner,torch
root=Path(__file__).resolve().parent/'stability'
def summary():
    torch.set_num_threads(1);files=['before','after']
    records=[json.loads((root/(k+'.json')).read_text()) for k in files]
    assert [(r['seed'],r['group']) for r in records[0]]==[(r['seed'],r['group']) for r in records[1]]
    report={}
    for key,rows in zip(files,records):
        aggregate={}
        for grp in ['all','random','rough','oblique','hill','cross']:
            sub=[v for v in rows[:100] if grp=='all' or v['group']==grp]
            peak=[v['peak_deg'] for v in sub if 'peak_deg' in v]
            aggregate[grp]=dict(n=len(sub),passed=sum(v['ok'] for v in sub),peaks_observed=len(peak),peak_mean=float(np.mean(peak)),peak_p90=float(np.percentile(peak,90)),peak_max=float(max(peak)),near_line=sum(abs(v['lateral'])<.25 for v in sub),tilt_above_10=sum(p>10 for p in peak))
        report[key]=aggregate
    p=WholePlanner(root/'whole.pt');ms=[]
    for row in records[1][:100]:
        g,a,b=layout(row['seed'],row['group'])
        for j in range(3):
            r=p.plan(g.z,g.origin,g.res,a,b)
            if j:ms.append(r['ms'])
    report['warm_cpu_ms']=dict(p50=float(np.median(ms)),p95=float(np.percentile(ms,95)))
    report['examples']={k:[{name:r.get(name) for name in ['group','ok','lateral','peak_deg','mode']} for r in rows[-4:]] for k,rows in zip(files,records)}
    (root/'report.json').write_text(json.dumps(report,indent=1));print(json.dumps(report),flush=True)
if __name__=='__main__':summary()
