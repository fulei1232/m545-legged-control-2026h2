"""Independent closed loops on matched roads, using GPU contact physics. Qualification only."""
import os,sys,json,time,math
from pathlib import Path
import numpy as np,mujoco as mj,mujoco_warp as mw,warp as wp
G=Path(__file__).resolve().parent;sys.path.insert(0,str(G.parent/'engine'))
from drive import Drive,Q0,ARM,MODES,DT
from actor import action
from trial import trial
from manual_test import manual,keyboard_segments
from ground import X,Y
from capacity import configure
@wp.kernel
def record(xmat:wp.array2d(dtype=wp.mat33), force:wp.array2d(dtype=float),overflow:wp.array(dtype=int),active:wp.array(dtype=int),base:int,stats:wp.array2d(dtype=float),flags:wp.array(dtype=int)):
 w=wp.tid()
 if active[w]==0:return
 a=wp.acos(wp.clamp(xmat[w,base][2,2],-1.,1.))*57.29577951
 mn=wp.min(wp.min(force[w,0],force[w,1]),wp.min(force[w,2],force[w,3]))
 stats[w,0]=stats[w,0]+a*a
 stats[w,1]=wp.max(stats[w,1],a)
 stats[w,2]=stats[w,2]+float(mn<100.)
 stats[w,3]=stats[w,3]+1.
 flags[w]=flags[w]|overflow[w]
def main():
 cap=configure();seed=int(os.environ['PILOT_SEED']);dev=int(os.environ['CUDA_VISIBLE_DEVICES']);wp.init();wp.set_device('cuda:0');keys=os.environ.get('GPU_PROTOCOL')=='keys';styles=[-1] if keys else [0,2]
 e=Drive(seed);m,d=e.m,e.d;gm=mw.put_model(m);gm.opt.warn_overflow=False;N=len(styles)
 gd=mw.put_data(m,d,nworld=N,nconmax=256,njmax=512)
 stats=wp.zeros((N,4),dtype=wp.float32);flags=wp.zeros(N,dtype=wp.int32);active=wp.ones(N,dtype=wp.int32)
 def tick():
  mw.step(gm,gd);wp.launch(record,dim=N,inputs=[gd.xmat,gd.sensordata,gd.overflow,active,e.base,stats,flags])
 # Preload the modules on scratch state. Capture does not advance the new state.
 tick();mw.forward(gm,gd);wp.synchronize()
 gd=mw.put_data(m,d,nworld=N,nconmax=256,njmax=512);stats.zero_();flags.zero_()
 with wp.ScopedCapture() as c:
  for _ in range(10):tick()
  mw.forward(gm,gd)
 r=e.road;P=[];M=np.arange(N);w=e.weights
 if keys:
  seg=keyboard_segments(seed)
  cmd=[((.85 if th>0 else .55)*th,.16*tr) for th,tr,sec in seg for _ in range(round(sec/DT))]
 for st in styles:
  if keys:continue
  rng=np.random.default_rng([seed,st,71]);P.append((rng.uniform(.25,1.1)*(-1 if st%2 else 1),rng.uniform(.145,.25),rng.uniform(-math.pi,math.pi),rng.uniform(.62,.84),rng.uniform(12,23)))
 ob=np.tile(e.obs,(N,1,1));speed=np.zeros(N);cv=np.zeros(N);fil=np.zeros((N,3));target=np.tile(e.target,(N,1));prev=np.full(N,e.prev_diag);ctrl=np.tile(d.ctrl,(N,1));ok=np.zeros(N,bool);alive=np.ones(N,bool)
 start=time.monotonic();R0=np.tile(d.xmat[e.base].reshape(3,3),(N,1,1));bp=np.tile(d.xpos[e.base],(N,1));gp=np.tile(d.geom_xpos[e.wheels],(N,1,1))
 budget=len(cmd) if keys else (2150 if r.level else 1750)
 for i in range(budget):
  want=np.zeros(N);curv=np.zeros(N);offsets=np.zeros(N)
  for k,st in enumerate(styles):
   if not alive[k]:continue
   if keys:
    want[k],curv[k]=cmd[i];continue
   x,y=bp[k,:2];s,off=r.station(x,y);offsets[k]=off;a,f,ph,pace,pause=P[k]
   if s>=r.finish and abs(off)<2.5:
    ok[k]=True;alive[k]=False;continue
   j=min(len(r.ss)-1,math.ceil((s+3.25-r.ss[0])/.1))
   dx=r.xy[j,0]-x-a*math.sin(f*s+ph)*math.sin(r.yaw[j]);dy=r.xy[j,1]-y+a*math.sin(f*s+ph)*math.cos(r.yaw[j])
   lat=(-dx*R0[k,1,0]+dy*R0[k,0,0])/max(math.hypot(R0[k,0,0],R0[k,1,0]),.1)
   curv[k]=2*lat/max(dx*dx+dy*dy,.1);want[k]=pace+.09*math.cos(.28*s+ph)
   if st%3 and pause<i*DT<pause+1.4:want[k]=0
   elif st%3==2 and pause+1.4<=i*DT<pause+3.3:want[k]=-.43
  if not alive.any():break
  active.assign(alive.astype('i'));u=np.stack([action(w,z) for z in ob]);u/=np.maximum(1,np.abs(u).sum(1))[:,None]
  fil+=(1-np.exp(-DT/e.actual_lag))*(u-fil);target=np.clip(target+DT*.32*(fil@MODES.T),-.32,.41)
  ctrl[:,:8:2]=Q0+target/ARM
  speed+=np.clip(np.clip(want,-.55,.85)-speed,-DT*.85,DT*.85);cv+=np.clip(np.clip(curv,-.16,.16)-cv,-DT*.22,DT*.22)
  loc=(gp-bp[:,None,:])@R0;vx=1-cv[:,None]*loc[:,:,1];vy=cv[:,None]*loc[:,:,0]
  ctrl[:,8:]=np.arctan2(vy,vx);ctrl[:,1:8:2]=speed[:,None]*np.hypot(vx,vy)/.6296
  gd.ctrl.assign(ctrl.astype('f'));wp.capture_launch(c.graph)
  R0=gd.xmat.numpy()[:,e.base];bp=gd.xpos.numpy()[:,e.base];gp=gd.geom_xpos.numpy()[:,e.wheels];q=gd.qpos.numpy()[:,e.legs];qd=gd.qvel.numpy();rr=np.arctan2(R0[:,2,1],R0[:,2,2]);pp=np.arcsin(np.clip(R0[:,2,0],-1,1))
  diag=((ctrl[:,:8:2]-q)*ARM)@MODES[:,2]/.10
  ob[:,0,:]=np.c_[rr/.06,pp/.06,diag];ob[:,1,:]=np.c_[qd[:,3]/.16,-qd[:,4]/.16,(diag-prev)/.25];ob[:,2,:]=fil;ob[:,3,:]=((q-Q0)*ARM)@MODES/.8;prev=diag
  if keys:
   alive&=(bp[:,0]>X[0]+4)&(bp[:,0]<X[-1]-4)&(bp[:,1]>Y[0]+4)&(bp[:,1]<Y[-1]-4)&(stats.numpy()[:,1]<=45.)
   if i==len(cmd)-1:ok=alive.copy()
  else:alive&=(rr**2+pp**2<=.65**2)&(abs(offsets)<=5)
 wp.synchronize();elapsed=time.monotonic()-start;ss=stats.numpy();flags=flags.numpy();out=[]
 for k,st in enumerate(styles):
  cpu=manual((seed,w,'blind')) if keys else trial((seed,st,w,'blind',True));s2,peak,loss,n=ss[k]
  gpu=dict(finish=bool(ok[k]),rms_deg=float(np.sqrt(s2/max(n,1))),peak_deg=float(peak),unloaded_s=float(loss*.005),exposure_s=float(n*.005),overflow=int(flags[k]))
  dr=gpu['rms_deg']-cpu['rms_deg'];dp=100*(gpu['unloaded_s']/gpu['exposure_s']-cpu['unloaded_s']/cpu['exposure_s'])
  if keys and cpu['finished_commands'] and gpu['finish']:assert abs(cpu['exposure_s']-gpu['exposure_s'])<.001
  out.append(dict(seed=seed,style=st,cpu=cpu,gpu=gpu,rms_difference_deg=dr,unloaded_difference_pp=dp,eligible=bool(cpu.get('finish',cpu.get('finished_commands'))==gpu['finish'] and abs(dr)<=.25 and abs(dp)<=1 and not flags[k])))
 obj=dict(protocol='keys' if keys else 'road',device=dev,capacity=cap,model='unmodified XML',compute='MuJoCo Warp for all physics steps; NumPy policy on host',gpu_closed_loop_elapsed_s=elapsed,case=out)
 dest=Path(os.environ['GPU_RESULT']) if os.getenv('GPU_RESULT') else G/'logs'/f'paired-gpu{dev}-cap{cap}.json'
 dest.write_text(json.dumps(obj,indent=2));print(json.dumps(obj),flush=True)
if __name__=='__main__':main()
