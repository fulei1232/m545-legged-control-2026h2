"""Conditional paired inference on maps and transparent aggregation over three training replicates."""
from jobspec import R,jobs
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
T=R/'tables';df=pd.read_csv(T/'episodes.csv.gz')
seedlist=[101,202,303];out=[]
for pr in ['road','keys']:
 t=df[df.protocol==pr]
 for metric in ['rms','loss']:
  hold=t[t.group=='control/hold'].groupby('seed')[metric].mean()
  def stacked(k):
   return np.array([t[t.group==('model/'+k.format(seed=i))].groupby('seed')[metric].mean().reindex(hold.index).to_numpy() for i in seedlist])
  b=stacked('full-{seed}-ars');o=stacked('oracle-{seed}-ars');h=hold.to_numpy();assert np.isfinite([b,o]).all()
  rng=np.random.default_rng(6137);est=[];unstable=0
  for _ in range(10000):
   m=rng.integers(len(h),size=len(h));se=rng.integers(3,size=3)
   H=h[m].mean();B=b[se][:,m].mean();O=o[se][:,m].mean()
   if H-O<=1e-6:unstable+=1;continue
   est.append((H-B)/(H-O))
  den=h.mean()-o.mean()
  out.append(dict(protocol=pr,metric=metric,ratio=(h.mean()-b.mean())/den if den>1e-6 else None,lo=np.quantile(est,.025) if unstable<250 else None,hi=np.quantile(est,.975) if unstable<250 else None,invalid_boot_samples=unstable))
pd.DataFrame(out).to_csv(T/'oracle_bootstrap.csv',index=False)
def summ(d):return pd.Series(dict(episodes=len(d),completed=d.finished.sum(),rms=d.rms.mean(),loss=d.loss.sum(),losspct=100*d.loss.sum()/d.exposure.sum(),contact=d.contact.sum()))
rd=df[df.protocol=='road'].copy();rd['terrain_tier']=rd.seed%3;rd.groupby(['group','terrain_tier']).apply(summ,include_groups=False).to_csv(T/'terrain_tiers.csv')
resources=[]
for root in [R/'trained',R/'remote-trained']:
 for f in sorted(root.glob('*/*/log.jsonl')):
  if not (f.parent/'DONE').exists():continue
  v=[json.loads(s) for s in f.read_text().splitlines()];e=v[-1]
  best=max((x for x in v if 'validation_reward' in x),key=lambda x:x['validation_reward']);w=f.parent/'best.npz'
  if not w.exists():w=f.parent/'best.npy'
  placement=(json.loads((f.parent/'placement.json').read_text()) if (f.parent/'placement.json').exists() else {})
  resources.append(dict(sampling_host=placement.get('rollouts','same as host'),optimizer_host=placement.get('learner','same as host'),family_seed=f.parent.parent.name,stage=f.parent.name,host=('bj4A100' if f.parent.name=='s1' and f.parent.parent.name in ('nores-101','gainonly-101','randinit-101') else 'ubuntu-ps' if root.name=='trained' or (f.parent.parent/'delegated-local').exists() else 'bj4A100'),shared_upstream=('full-101/s1' if f.parent.name=='s1' and f.parent.parent.name in ('nores-101','gainonly-101','randinit-101') else ''),device=e.get('device','CPU'),train_steps=e['training_steps'],episodes=e['training_episodes'],stage_distinct_maps=e['training_maps'],elapsed_s=e['elapsed_s'],best_iter=best['iteration'],best_val=best['validation_reward'],sha256=hashlib.sha256(w.read_bytes()).hexdigest()))
for shared in ('gainonly-101','nores-101','randinit-101'):
 if not any(r['family_seed']==shared and r['stage']=='s1' for r in resources):
  source=next(r for r in resources if r['family_seed']=='full-101' and r['stage']=='s1')
  resources.append(dict(source,family_seed=shared,shared_upstream='full-101/s1'))
pd.DataFrame(resources).drop_duplicates(subset=['family_seed','stage']).to_csv(T/'training_resources.csv',index=False)
