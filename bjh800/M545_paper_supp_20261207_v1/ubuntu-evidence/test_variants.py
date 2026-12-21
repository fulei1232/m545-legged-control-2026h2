from pathlib import Path
import sys,os,subprocess,tempfile
import numpy as np
R=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as d:
 from itertools import product
 for f in ['full','direct_ppo','direct_struct','linear','nodiag','oracle','nores']:
  init=Path(d)/(f+'.npy');np.save(init,np.zeros((4,21) if f=='direct_struct' else (3,4 if f=='linear' else 7)))
  env=dict(os.environ,FAMILY=f,REP='9',PHASE='3',WORKERS='2',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
  # Use one genuine PPO update to test sampling and gradient shapes; evaluation below uses only validation maps.
  cmd=[sys.executable,str(R/'engine/ppo.py'),'--out',str(Path(d)/f),'--init',str(init),'--updates','1','--construction']
  subprocess.run(cmd,env=env,check=True)
  assert (Path(d)/f/'best.npz').is_file()
