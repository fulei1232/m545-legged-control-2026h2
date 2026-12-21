"""One complete trial per training seed and architecture. Outputs never overwrite the deployed model."""
from pathlib import Path
import sys,subprocess,os,json,time
persistent=Path(__file__).resolve().parent/'envs/m545-mj312/bin/python'
if sys.executable.startswith('/tmp/m545_blind_v2_126/') and persistent.is_file():
 os.execv(str(persistent),[str(persistent),'-u',__file__,*sys.argv[1:]])
import numpy as np
HERE=Path(__file__).resolve().parent; result=Path(os.environ.get('RUNROOT',HERE/'trained'))
family=sys.argv[1];rep=int(sys.argv[2]);target=result/f'{family}-{rep}';target.mkdir(exist_ok=True,parents=True)
# PFS shares this lock across GPU lanes taking work from a completed lane.
if family=='oracle' and rep==202:
 import fcntl
 lock=(target/'.run.lock').open('a')
 fcntl.flock(lock,fcntl.LOCK_EX)
 if (target/'DONE').exists():sys.exit(0)
if (target/'delegated-local').exists() and os.getenv('M545_EXEC_HOST')!='ps':
 while not (target/'DONE').exists():time.sleep(20)
 sys.exit(0)
workers=os.getenv('WORKERS','9'); eng=HERE/'engine'
def run(label,script,args,phase,terrain):
 folder=target/label
 if (folder/'DONE').exists():return
 if folder.exists():folder.rename(target/(label+'.interrupted-'+str(time.time_ns())))
 env=dict(os.environ,FAMILY=family,REP=str(rep),PHASE=str(phase),M545_TRAIN_CURRICULUM=terrain,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 with (target/(label+'.stdout')).open('a',buffering=1) as out:
  subprocess.run([sys.executable,str(eng/script),'--out',str(folder),*args],env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
 (folder/'DONE').touch()
if family in ('direct_ppo','nocurr_ppo','nocurr_ars'):
 z=target/'zero.npy';np.save(z,np.zeros((3,7)))
 if family=='nocurr_ars':run('ars','train.py',['--workers',workers,'--rounds','320'],3,'site')
 else:run('ppo','ppo.py',['--init',str(z),'--updates','320','--construction'],3,'site')
else:
 upstream=result/f'full-{rep}'/'s1'
 if not (upstream/'DONE').is_file() and (HERE/'remote-trained'/f'full-{rep}'/'s1/DONE').is_file():upstream=HERE/'remote-trained'/f'full-{rep}'/'s1'
 if family in ('nores','gainonly','randinit') and (upstream/'DONE').is_file() and not (target/'s1').exists():
  (target/'s1').symlink_to(upstream.resolve(),target_is_directory=True)
 run('s1','train.py',['--workers',workers,'--rounds','120'],1,'site' if family=='noschedule' else 'initial')
 w=target/'s1/best.npy'
 if family=='gainonly':
  run('s2','train.py',['--workers',workers,'--rounds','112','--site-init',str(w)],2,'initial');w=target/'s2/best.npy'
 else:
  run('s2','ppo.py',['--init',str(w),'--updates','112'],2,'site' if family=='noschedule' else 'initial');w=target/'s2/best.npz'
 run('ars','train.py',['--workers',workers,'--rounds','88','--site-init',str(w)],3,'site')
 if family=='full':
  run('ppo','ppo.py',['--init',str(w),'--updates','88','--construction'],3,'site')
(target/'DONE').touch()
