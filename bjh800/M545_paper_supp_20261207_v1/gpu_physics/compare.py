"""Compare identical states before integration and capture GPU overflow flags alongside wheel loads."""
import os,sys,time,json
from pathlib import Path
import numpy as np,mujoco as mj,mujoco_warp as mw,warp as wp
G=Path(__file__).resolve().parent;sys.path.insert(0,str(G.parent/'engine'))
from drive import Drive
def go():
 dev=int(os.environ.get('CUDA_VISIBLE_DEVICES','0'));seed=int(os.environ.get('PILOT_SEED',11300102));from capacity import configure
 cap=configure();wp.init();wp.set_device('cuda:0')
 e=Drive(seed);m,d=e.m,e.d; gm=mw.put_model(m)
 # Warnings are represented by the machine-readable overflow bitmask.
 gm.opt.warn_overflow=False
 gd=mw.put_data(m,d,nworld=1,nconmax=256,njmax=512)
 q=np.array(d.qpos);assert np.max(np.abs(gd.qpos.numpy()[0]-q))<1e-5
 report=dict(map=seed,device=dev,hfield_shape=list(gm.hfield_data.shape),hfield_delta=float(np.max(np.abs(gm.hfield_data.numpy().ravel()-m.hfield_data.ravel()))),geom=m.ngeom,frames=[])
 for i in range(102):
  if i in [0,1,10,50,100]:
   mw.forward(gm,gd);mj.mj_forward(m,d);wp.synchronize()
   x=gd.geom_xpos.numpy()[0];q=gd.qpos.numpy()[0]
   f=dict(step=i,cpu_wheels=d.sensordata.tolist(),gpu_wheels=gd.sensordata.numpy()[0].tolist(),cpu_z=float(d.qpos[2]),gpu_z=float(q[2]),wheel_pos_max_abs_error_m=float(np.max(abs(x[e.wheels]-d.geom_xpos[e.wheels]))),cpu_ncon=int(d.ncon),gpu_ncon=int(gd.nacon.numpy()[0]),overflow=int(gd.overflow.numpy()[0]))
   report['frames'].append(f);print(f,flush=True)
  mj.mj_step(m,d);mw.step(gm,gd)
 (G/'logs'/f'states-{dev}-cap{cap}.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':go()
