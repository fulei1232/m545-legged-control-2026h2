"""Audit the GPU physics implementation separately from all primary training/ablation outcomes."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from jobspec import R
G=R/'gpu_physics';T=R/'tables';src=G/'cross-backend'
expected={(k,s) for k,r in [('road',range(1600000,1600096)),('keys',range(12600000,12600036))] for s in r}
rr=[];seen=set()
for p in src.glob('*.json'):
 j=json.loads(p.read_text());proto=j['protocol'];case=j['case'];assert j['capacity']==128 and len(case)==(2 if proto=='road' else 1)
 key=(proto,case[0]['seed']);assert key not in seen;seen.add(key)
 for r in case:
  cpu,gpu=r['cpu'],r['gpu']
  rr.append(dict(protocol=proto,seed=r['seed'],style=r['style'],gpu_index=j['device'],gpu_finished=gpu['finish'],cpu_finished=cpu.get('finish',cpu.get('finished_commands')),gpu_rms=gpu['rms_deg'],cpu_rms=cpu['rms_deg'],gpu_loss=gpu['unloaded_s'],cpu_loss=cpu['unloaded_s'],gpu_exposure=gpu['exposure_s'],cpu_exposure=cpu['exposure_s'],gpu_overflow=gpu['overflow'],delta_rms=r['rms_difference_deg'],delta_loss_pp=r['unloaded_difference_pp'],within_limits=r['eligible']))
assert seen==expected and len(rr)==228,(len(seen),len(rr));v=pd.DataFrame(rr);v.to_csv(T/'gpu_paired_cases.csv',index=False)
out=[]
for p,t in v.groupby('protocol'):
 d=dict(protocol=p,n=len(t),same_finish=int((t.cpu_finished==t.gpu_finished).sum()),within_limits=int(t.within_limits.sum()),overflow_runs=int(np.count_nonzero(t.gpu_overflow)),max_abs_delta_rms=t.delta_rms.abs().max(),max_abs_delta_loss_pp=t.delta_loss_pp.abs().max())
 for n in ['cpu','gpu']:
  d[n+'_fin']=int(t[n+'_finished'].sum());d[n+'_rms']=t[n+'_rms'].mean();d[n+'_loss']=t[n+'_loss'].sum();d[n+'_losspct']=100*t[n+'_loss'].sum()/t[n+'_exposure'].sum()
 out.append(d)
pd.DataFrame(out).to_csv(T/'gpu_backend.csv',index=False)
print(pd.DataFrame(out).to_string(index=False))
