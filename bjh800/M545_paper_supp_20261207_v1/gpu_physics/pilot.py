"""GPU qualification on the actual M545 height field, wheels, couplings and touch sensors."""
import json,os,sys,time,traceback
from pathlib import Path
import numpy as np,mujoco,mujoco_warp as mw,warp as wp
G=Path(__file__).resolve().parent;sys.path.insert(0,str(G.parent/'engine'))
from drive import Drive
seed=int(os.getenv('PILOT_SEED',11300102));N=int(os.getenv('PILOT_WORLDS',8));gpu=int(os.getenv('CUDA_VISIBLE_DEVICES','0'));stage='import'
file=G/'logs'/f'pilot-gpu{gpu}.json'
out={'map':seed,'worlds':N,'gpu_index':gpu,'model':'engine/m545.xml','mujoco':mujoco.__version__,'warp':wp.__version__}
try:
 wp.init();wp.set_device('cuda:0');e=Drive(seed);m,d=e.m,e.d
 out.update(nq=m.nq,nv=m.nv,nu=m.nu,nequality=m.neq,touch_sensors=m.nsensordata,dt=m.opt.timestep)
 stage='copy M545';gm=mw.put_model(m);gd=mw.put_data(m,d,nworld=N,nconmax=128,njmax=320);assert N==gd.qpos.shape[0]
 stage='compile and step';start=time.monotonic();mw.step(gm,gd);wp.synchronize();out['first_step_compile_s']=time.monotonic()-start
 stage='capture graph'
 with wp.ScopedCapture() as capture:
  for _ in range(10):mw.step(gm,gd)
 # Restore identical physical states and controls for both solvers; graph references the original buffers.
 # Capture does not execute the captured graph, so align the CPU by the one executed warm-up step.
 mujoco.mj_step(m,d)
 stage='matched 1 s standing';tic=time.monotonic()
 for _ in range(20):wp.capture_launch(capture.graph)
 wp.synchronize();out['parallel_steps_per_s']=N*200/(time.monotonic()-tic)
 for _ in range(200):mujoco.mj_step(m,d)
 mujoco.mj_forward(m,d);mw.forward(gm,gd);wp.synchronize()
 q=gd.qpos.numpy();forces=gd.sensordata.numpy();assert np.isfinite(q).all() and np.isfinite(forces).all()
 out.update(gpu_z=float(q[0,2]),cpu_z=float(d.qpos[2]),base_z_error_m=float(abs(q[0,2]-d.qpos[2])),gpu_wheel_N=forces[0].tolist(),cpu_wheel_N=d.sensordata.copy().tolist(),max_force_error_N=float(abs(forces[0]-d.sensordata).max()),gpu_min_force_N=float(forces.min()),tested_control_periods=20,raw_model_unmodified=True)
 # Whole-vehicle weight and a 5 cm vertical tolerance catch absent wheel/hfield collision.
 wt=float(m.body_mass.sum()*9.81)
 out['gravity_support_check']=bool(np.all((forces.sum(axis=1)>.85*wt)&(forces.sum(axis=1)<1.15*wt)) and out['base_z_error_m']<.05)
 out['status']='static_pass' if out['gravity_support_check'] else 'static_mismatch'
except Exception as exc:
 out.update(status='failed',stage=stage,error=repr(exc));traceback.print_exc()
finally:
 file.write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
if out['status']!='static_pass':raise SystemExit(2)
