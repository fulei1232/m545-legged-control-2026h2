from pathlib import Path
import os, sys,json
os.environ.setdefault('MPLBACKEND','Agg')
import numpy as np,pandas as pd,matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from jobspec import R
S=Path.home()/'.codex/skills/nature-figure/scripts'
sys.path.insert(0,str(S))
try:
 from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
 require_matplotlib_panel_alignment=None
F=R/'figures';T=R/'tables';colors=['#245D86','#AE5F22','#327C60','#7A538A']
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'axes.titlesize':8.4,'axes.labelsize':7.2,'xtick.labelsize':6.5,'ytick.labelsize':6.5,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.65,'legend.frameon':False})
def finish(fig,name):
 fig.canvas.draw()
 if require_matplotlib_panel_alignment:require_matplotlib_panel_alignment(fig,json_out=str(F/(name+'.alignment.json')),tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
 for ext in ['png','svg','pdf']:fig.savefig(F/(name+'.'+ext),dpi=450,facecolor='white')
 plt.close(fig)
def stress():
 ds=pd.read_csv(T/'episodes.csv.gz');df=ds[(ds.protocol=='road')&ds.group.str.startswith('stress/')].copy()
 def arrays(key):
  g=df[df.group=='stress/'+key].groupby('seed').agg({'rms':'mean','loss':'sum','exposure':'sum'});assert len(g)==96,key
  return g[['rms','loss','exposure']].to_numpy()
 ids=np.random.default_rng(818).integers(96,size=(3000,96))
 nominal=arrays('nominal')
 def est(z):return np.stack([z[...,0].mean(-1),z[...,1].sum(-1)/z[...,2].sum(-1)],axis=-1)
 panels=[
 ('Folded implement','Bucket payload (kg)',['nominal','folded_500','folded_1000','folded_1500'],['0','500','1,000','1,500']),
 ('Extended implement','Bucket payload (kg)',['extended_0','extended_500','extended_1000','extended_1500'],['0','500','1,000','1,500']),
 ('Low adhesion','Friction coefficient',['nominal','mu0.55','mu0.425','mu0.30'],['Base','0.55','0.425','0.30']),
 ('Hydraulic lag','Time constant (s)',['nominal','lag0.20','lag0.25','lag0.30'],['Base','0.20','0.25','0.30']),
 ('IMU bias','Absolute offset per axis (°)',['nominal','bias1','bias2','bias3'],['0','1','2','3']),
 ('IMU noise','Angle noise SD (°)',['nominal','imu0.1','imu0.3','imu0.5'],['0','0.1','0.3','0.5']),
 ('Encoder noise','Joint-angle noise SD (°)',['nominal','enc0.1','enc0.3','enc0.5'],['0','0.1','0.3','0.5']),
 ('Command delay','Leg command delay (ms)',['nominal','delay1','delay2','delay3'],['0','50','100','150'])]
 source=[]
 for plate in range(2):
  fig,axes=plt.subplots(2,2,figsize=(6.50,3.95));fig.subplots_adjust(left=.115,right=.965,top=.87,bottom=.12,wspace=.34,hspace=.70)
  for k,(title,xlabel,keys,labels) in enumerate(panels[plate*4:plate*4+4]):
   ax=axes.flat[k];V=[];B=[]
   for key in keys:
    z=arrays(key);val=est(z)/est(nominal);ci=np.quantile(est(z[ids])/est(nominal[ids]),[.025,.975],axis=0);V.append(val);B.append(ci)
    for j,metric in enumerate(['tilt_rms','unloaded_fraction']):source.append(dict(condition=key,metric=metric,ratio=val[j],low=ci[0,j],high=ci[1,j]))
   V=np.array(V);B=np.array(B);x=np.arange(4)
   ax.axhline(1,color='#8b959c',ls=':',lw=.8)
   for j,marker in enumerate(['o','s']):
    ax.fill_between(x,B[:,0,j],B[:,1,j],color=colors[j],alpha=.14,linewidth=0)
    ax.plot(x,V[:,j],color=colors[j],marker=marker,lw=1.45,ms=3.7,markeredgewidth=.5,markeredgecolor='white')
   ax.set_xticks(x,labels);ax.set_xlabel(xlabel);ax.set_ylabel('Ratio to nominal')
   ax.set_title(chr(97+k)+'   '+title,loc='left',weight='bold',pad=5)
   ax.grid(axis='y',lw=.3,alpha=.4)
  fig.legend([Line2D([],[],marker=m,color=c,ms=4,lw=1.5) for m,c in zip(['o','s'],colors)],['Mean chassis tilt RMS','Fraction of time with an unloaded wheel'],loc='upper center',ncol=2,fontsize=7)
  finish(fig,['fig12_mechanics','fig13_sensing'][plate])
 pd.DataFrame(source).drop_duplicates().to_csv(F/'data/stress_ratios.csv',index=False)
def learning():
 panels=[('s1','ARS on mild terrain',['full','nodiag','oracle']),('s2','PPO on mild terrain',['full','nodiag','oracle']),('ars','Two final-stage optimizers',['full-ars','full-ppo']),('ppo','Direct four-leg PPO',['direct_ppo'])]
 dat=[];fig,axes=plt.subplots(2,2,figsize=(6.5,5.1));fig.subplots_adjust(left=.115,right=.97,top=.94,bottom=.17,wspace=.30,hspace=1.02)
 for k,(phase,title,variants) in enumerate(panels):
  ax=axes.flat[k]
  for j,v in enumerate(variants):
   fam,alg=v.rsplit('-',1) if v.startswith('full-') else (v,phase)
   logs=[]
   for seed in [101,202,303]:
    path=R/'remote-trained'/f'{fam}-{seed}'/alg/'log.jsonl'
    rr=[json.loads(s) for s in path.read_text().splitlines() if 'validation_reward' in s]
    logs.append(np.array([(a['iteration'],a['validation_reward']) for a in rr]));dat.extend(dict(family=fam,phase=alg,seed=seed,iteration=a['iteration'],steps=a['training_steps'],reward=a['validation_reward']) for a in rr)
   arr=np.stack(logs);assert np.all(arr[:,:,0]==arr[0,:,0]);x=arr[0,:,0];m=arr[:,:,1].mean(0);sd=arr[:,:,1].std(0,ddof=1)
   label={'full':'Blind','nodiag':'No diagonal proxy','oracle':'Wheel-load input','full-ars':'21-gain ARS','full-ppo':'Full-parameter PPO','direct_ppo':'MLP-PPO'}.get(v,v)
   ax.fill_between(x,m-sd,m+sd,color=colors[j],alpha=.14,lw=0);ax.plot(x,m,color=colors[j],label=label,lw=1.4)
  ax.set_title(chr(97+k)+'   '+title,loc='left',weight='bold');ax.set_xlabel('Training iteration');ax.set_ylabel('Validation return');ax.legend(fontsize=6.4,loc='upper center',bbox_to_anchor=(.50,-.39),ncol=2,handlelength=1.1,columnspacing=.7,borderaxespad=.2);ax.grid(axis='y',lw=.3,alpha=.4)
 finish(fig,'fig11_learning');pd.DataFrame(dat).to_csv(F/'data/learning.csv',index=False)
if __name__=='__main__':
 if 'learning' not in sys.argv:stress()
 if 'stress' not in sys.argv:learning()
