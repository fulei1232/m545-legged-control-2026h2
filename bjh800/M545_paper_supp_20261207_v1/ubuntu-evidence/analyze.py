from pathlib import Path
from itertools import product
from collections import defaultdict
import csv,json,hashlib,sys
import numpy as np,pandas as pd
from jobspec import jobs,R
O=R/'results';T=R/'tables';T.mkdir(exist_ok=True)
def rows(path):return [json.loads(l) for l in path.open() if l.strip()]
sys.path.insert(0,str(R/'engine'))
from manual_test import keyboard_segments,DT
def manual_time(seed):
 return DT*sum(round(sec/DT) for _,_,sec in keyboard_segments(seed))
def normalize(r,tag):
 road='style' in r
 return dict(group=tag,protocol='road' if road else 'keys',seed=r['seed'],style=r.get('style',-1),finished=bool(r['finish'] if road else r['finished_commands']),rms=r['rms_deg'],peak=r['peak_deg'],loss=r['unloaded_s'],contact=int(r['body_contact']),rear=r.get('rear_contact',np.nan),other=r.get('other_contact',np.nan),exposure=r.get('exposure_s',r.get('steps',0)*.05 if road else manual_time(r['seed']) if r['finished_commands'] else np.nan))
def check(v,split):
 r0,m0=(1600000,12600000) if split=='original' else (19100000,19200000)
 keys={(s,i) for s in range(r0,r0+96) for i in (0,2)}|{(s,-1) for s in range(m0,m0+36)}
 assert len(v)==228 and {(r['seed'],r.get('style',-1)) for r in v}==keys
def metrics(d):
 return dict(n=len(d),maps=d.seed.nunique(),fin=int(d.finished.sum()),rms=d.rms.mean(),rms_sd=d.rms.std(),worst=d.peak.max(),loss=d.loss.sum(),mean_loss=d.loss.mean(),exposure=d.exposure.sum(),losspct=100*d.loss.sum()/d.exposure.sum(),contact=int(d.contact.sum()),rear=d.rear.sum(min_count=1),other=d.other.sum(min_count=1))
def emit(name,data):
 pd.DataFrame(data).to_csv(T/(name+'.csv'),index=False,float_format='%.9g')
def paired(df,a,b,proto,metric):
 z=df[(df.protocol==proto)&(df.group.isin([a,b]))].pivot(index=['seed','style'],columns='group',values=metric).dropna()
 assert len(z)==(192 if proto=='road' else 36),(a,b,len(z))
 # Both road drives on one map are drawn as a unit. Difference is per-episode unless stated otherwise.
 x=(z[a]-z[b]).groupby(level='seed').mean().values
 rng=np.random.default_rng(8923)
 boot=np.mean(x[rng.integers(len(x),size=(10000,len(x)))],axis=1)
 return dict(a=a,b=b,protocol=proto,metric=metric,maps=len(x),mean_delta=x.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975))
def main(strict=True):
 rec=[]
 def add(path,tag,split='original'):
  if not path.is_file() or len(path.read_text().splitlines())!=228:
   if strict:raise ValueError(f'incomplete: {path}')
   return
  v=rows(path);check(v,split);rec.extend(normalize(r,tag) for r in v)
 v=rows(O/'archived.jsonl');assert len(v)==1140
 for tag in sorted({r['controller'] for r in v}):
  group=[r for r in v if r['controller']==tag];check(group,'original');rec.extend(normalize(r,'archive/'+tag) for r in group)
 for f in ['hold','legacy']:add(O/'controls'/(f+'.jsonl'),'control/'+f)
 for c in ['nominal','combo_mid','combo_severe']+[f'{p}_{m}' for m in [0,500,1000,1500] for p in ['folded','extended'] if p!='folded' or m]+[a+v for a,vals in [('bias',['1','2','3']),('imu',['0.1','0.3','0.5']),('enc',['0.1','0.3','0.5']),('delay',['1','2','3']),('lag',['0.20','0.25','0.30']),('mu',['0.55','0.425','0.30'])] for v in vals]:
  add(O/'ood'/(c+'.jsonl'),'stress/'+c)
 for fam,rep,alg in jobs:
  key=f'{fam}-{rep}-{alg}';add(O/'models'/(key+'.jsonl'),'model/'+key)
 for v in ['clear-original','clear-fresh','refit-original','refit-fresh','blind-fresh']:add(O/'refit'/(v+'.jsonl'),'foot/'+v,v.split('-')[1])
 data=pd.DataFrame(rec)
 summaries=[dict(group=g,protocol=p,**metrics(v)) for (g,p),v in data.groupby(['group','protocol'])]
 emit('summary',summaries);ds=pd.DataFrame(summaries).set_index(['group','protocol']);effects=[]
 pairs=[('archive/site_ars',b) for b in ['archive/phase1','archive/phase2','archive/site_ppo',next('archive/'+r['controller'] for r in vpd if r['controller'].startswith('PD_'))]] if (vpd:=rows(O/'archived.jsonl')) else []
 pairs += [('stress/nominal','control/'+k) for k in ('hold','legacy')]
 pairs += [('stress/'+k.split('/')[1],'stress/nominal') for k in set(data.group) if k.startswith('stress/') and k!='stress/nominal']
 pairs += [('foot/clear-'+k,'foot/'+other) for k,b in [('original','stress/nominal'),('fresh','foot/blind-fresh')] for other in ['refit-'+k]]
 pairs += [('foot/clear-original','stress/nominal'),('foot/clear-fresh','foot/blind-fresh')]
 pairs += [('model/full-101-ars','model/'+f+'-101-'+a) for f,rep,a in jobs if rep==101 and (f,a)!=('full','ars')]
 for a,b in sorted(set(pairs)):
  if {a,b}.issubset(set(data.group)):
   for p in ['road','keys']:
    for m in ['rms','loss','contact']:effects.append(paired(data,a,b,p,m))
 emit('paired_map_effects',effects)
 seed_stats=[];mult=[];ms=ds.reset_index();ms=ms[ms.group.str.startswith('model/')].copy()
 if len(ms):
  ms[['fam','rep','alg']]=ms.group.str[6:].str.split('-',expand=True);ms['label']=ms.fam+'-'+ms.alg
  for (label,pr),g in ms.groupby(['label','protocol']):
   z=dict(label=label,protocol=pr,nseed=len(g))
   for k in ['fin','rms','loss','losspct','worst','contact']:z[k+'_mean']=g[k].mean();z[k+'_sd']=g[k].std()
   seed_stats.append(z)
  for oth in ['full-ppo','nodiag-ars','oracle-ars','direct_ppo-ppo']:
   for pr in ['road','keys']:
    values=ms[(ms.protocol==pr)&ms.label.isin(['full-ars',oth])]
    for m in ['rms','loss']:
     w=values.pivot(index='rep',columns='label',values=m).dropna()
     if set(w.columns)!={'full-ars',oth} or len(w)!=3:continue
     delta=(w['full-ars']-w[oth]).to_numpy();perm=np.array(list(product([-1,1],repeat=len(delta))))@delta/len(delta)
     mult.append(dict(a='full-ars',b=oth,protocol=pr,metric=m,seed_differences=json.dumps(delta.tolist()),mean=delta.mean(),sd=delta.std(ddof=1),p_exact=np.mean(abs(perm)>=abs(delta.mean())-1e-12)))
 emit('multiseed_summary',seed_stats)
 if mult:
  ix=np.argsort([r['p_exact'] for r in mult]);last=0.
  for j,i in enumerate(ix):last=max(last,min(1.,(len(ix)-j)*mult[i]['p_exact']));mult[i]['p_holm']=last
 emit('multiseed_paired',mult)
 oracle=[]
 for pr in ['road','keys']:
  for m in ['rms','mean_loss']:
   for seed in [101,202,303]:
    kk=[(k,pr) for k in ['control/hold',f'model/full-{seed}-ars',f'model/oracle-{seed}-ars']]
    if not all(k in ds.index for k in kk):continue
    h,f,o=[ds.loc[k,m] for k in kk];oracle.append(dict(protocol=pr,metric=m,seed=seed,hold=h,blind=f,oracle=o,retained=(h-f)/(h-o) if h-o>1e-6 else None))
 emit('oracle_relative_gain',oracle)
 data.to_csv(T/'episodes.csv.gz',index=False,compression='gzip')
 print(len(data),'episodes;',len(ds),'group-protocol combinations;',len(mult),'multi-seed tests')
if __name__=='__main__':main('--partial' not in sys.argv)
