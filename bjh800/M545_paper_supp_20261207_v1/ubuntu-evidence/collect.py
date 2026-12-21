from jobspec import *
import subprocess,sys,os,time
remote='bja100-4:/media/fulei/M545_paper_supp_20261207_v1/trained/'
store=R/'remote-trained';store.mkdir(exist_ok=True)
def sync():
 return subprocess.run(['rsync','-az','--exclude','*.interrupted-*',remote,str(store)+'/'],timeout=120).returncode==0
while True:
 try:sync()
 except (subprocess.TimeoutExpired,OSError) as e:print(repr(e),flush=True)
 todo=0
 for fam,rep,alg in jobs:
  store_here=(R/'trained') if fam in local else store
  p=store_here/f'{fam}-{rep}'/alg
  key=f'{fam}-{rep}-{alg}';dest=R/'results/models'/(key+'.jsonl')
  if dest.is_file() and len(dest.read_text().splitlines())==228:continue
  todo+=1
  if not (p/'DONE').is_file():continue
  w=p/'best.npz'
  if not w.is_file():w=p/'best.npy'
  print('evaluate',key,w,flush=True)
  subprocess.run([sys.executable,str(R/'bench.py'),str(w),str(dest),key,'--workers','9'],env=dict(os.environ,FAMILY=fam,CONDITION='nominal',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),check=True)
 if not todo:break
 time.sleep(45)
print('Complete',flush=True)
