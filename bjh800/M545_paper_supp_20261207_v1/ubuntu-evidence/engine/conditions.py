import os,math
from xml.etree import ElementTree as ET
from itertools import product
import numpy as np, mujoco as mj
from actor import F,A
from ground import X,Y
C=os.getenv('CONDITION','nominal')
MIX={'combo_mid':('extended_1000',2.,.3,.3,2,.25,.425),'combo_severe':('extended_1500',3.,.5,.5,3,.30,.30)}
DIR=np.array([1,-1,-1,1]);SGN=np.array(list(product((-1,1),repeat=3)))
def model_for(path):
 geometry=MIX[C][0] if C in MIX else C
 if not geometry.startswith(('folded','extended')):return mj.MjModel.from_xml_path(str(path))
 pose,mass=geometry.split('_');mass=float(mass);root=ET.parse(path)
 if pose=='extended':
  for name,deg in [('BOOM',-35),('DIPPER',50)]:
   n=root.find(f".//body[@name='{name}']");z=math.radians(deg)/2;n.set('quat',f'{math.cos(z)} 0 {math.sin(z)} 0')
 if mass:
  sh=root.find(".//body[@name='SHOVEL']")
  payload=ET.SubElement(sh,'body',name='TEST_PAYLOAD',pos='.4 0 .21')
  inertia=mass*np.array([.75**2+.5**2,.7**2+.5**2,.7**2+.75**2])/12
  ET.SubElement(payload,'inertial',pos='0 0 0',mass=str(mass),diaginertia=' '.join(map(str,inertia)))
 return mj.MjModel.from_xml_string(ET.tostring(root.getroot(),encoding='unicode'))
def initialize(e,seed):
 rng=e.noise=np.random.default_rng([int(seed),184]);e.prev_measure=0.
 e.actual_lag=float(C[3:]) if C.startswith('lag') else e.road.lag
 mu=float(C[2:]) if C.startswith('mu') else e.road.friction
 e.m.geom_friction[[e.track,*e.wheels],0]=mu
 e.bias=np.deg2rad(float(C[4:]) if C.startswith('bias') else 0)*np.array([1 if seed%2==0 else -1,1 if (seed//2)%2==0 else -1])
 e.nimu=np.deg2rad(float(C[3:]) if C.startswith('imu') else 0.)
 e.nenc=np.deg2rad(float(C[3:]) if C.startswith('enc') else 0.)
 e.delay_buf=[np.zeros(A) for _ in range(int(C[5:]) if C.startswith('delay') else 0)]
 if C in MIX:
  _,bias,noise,encoder,n,lag,mu=MIX[C];e.actual_lag=lag;e.m.geom_friction[[e.track,*e.wheels],0]=mu
  e.delay_buf=[np.zeros(A) for _ in range(n)];e.bias=np.deg2rad(bias)*np.array([1 if seed%2==0 else -1,1 if (seed//2)%2==0 else -1]);e.nimu=np.deg2rad(noise);e.nenc=np.deg2rad(encoder)
 if F=='clear' and not hasattr(e,'foot_geoms'):
  e.foot_geoms=np.array([i for i in range(e.m.ngeom) if e.m.body(e.m.geom_bodyid[i]).name in ('LH_OUTRIGGER','RH_OUTRIGGER')])
  assert len(e.foot_geoms)==4;e.offsets=e.m.geom_size[e.foot_geoms,None,:]*SGN
def delay(e,u):
 if not e.delay_buf:return u
 e.delay_buf.append(u.copy());return e.delay_buf.pop(0)
def raw_obs(e,err):
 from drive import Q0,ARM
 return np.r_[e.roll/.06,e.pitch/.06,e.d.qvel[3]/.16,-e.d.qvel[4]/.16,err/.10,(e.d.qpos[e.legs]-Q0)*ARM/.8,e.filtered]
def observe(e,diag):
 if F=='nodiag':e.obs[:2,2]=0.
 if F=='oracle':
  load=e.d.sensordata.clip(0);proxy=(load@DIR/max(load.sum(),1.))/.18
  e.obs[0,2]=proxy;e.obs[1,2]=(proxy-e.prev_measure)/.25;e.prev_measure=proxy
 if not (C in MIX or C.startswith(('bias','imu','enc'))):return
 if C in MIX or C.startswith('bias'):e.obs[0,:2]+=e.bias/.06
 if e.nimu:
  e.obs[0,:2]+=e.noise.normal(0,e.nimu,2)/.06
  e.obs[1,:2]+=e.noise.normal(0,2*e.nimu,2)/.16
 if e.nenc:
  from drive import ARM,MODES
  z=e.noise.normal(0,e.nenc,4)*ARM
  v=diag-z@DIR/.10
  e.obs[0,2]=v;e.obs[1,2]=(v-e.prev_measure)/.25;e.prev_measure=v
  e.obs[3]+=z@MODES/.8
def clearance(e):
 g=e.foot_geoms;rot=e.d.geom_xmat[g].reshape(-1,3,3)
 pts=(e.d.geom_xpos[g,None,:]+np.einsum('gij,gkj->gki',rot,e.offsets)).reshape(-1,3)
 # FK of all corners of the four rear-foot boxes. Bilinear interpolation of the training height field.
 ix=np.clip((pts[:,0]-X[0])/(X[1]-X[0]),0,len(X)-1.000001);iy=np.clip((pts[:,1]-Y[0])/(Y[1]-Y[0]),0,len(Y)-1.000001)
 j=ix.astype(int);i=iy.astype(int);fx=ix-j;fy=iy-i;z=e.height
 ground=(1-fy)*((1-fx)*z[i,j]+fx*z[i,j+1])+fy*((1-fx)*z[i+1,j]+fx*z[i+1,j+1])
 return float(np.min(pts[:,2]-ground))
