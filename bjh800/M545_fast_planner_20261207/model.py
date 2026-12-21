"""One known test terrain and the original M545 MuJoCo mechanism. SI units."""
from pathlib import Path
import mujoco as mj
import numpy as np

ROOT=Path(__file__).resolve().parent
LEG=('LF','RF','LH','RH')
Q0=np.array([.35,.35,-.316,-.316]);ARM=np.array([1.13,1.13,-1.63,-1.63])
DT=.05
PHYS=.005
MODES=np.array([[1,1,1],[-1,1,-1],[1,-1,-1],[-1,-1,1]])
X=np.linspace(-26,56,329);Y=np.linspace(-27,37,257)
def rise(x):
    return .5-.5*np.cos(np.pi*np.clip(x,0,1))
def terrain(x,y):
    gate=rise((x-3.)/2.5)*rise((10.-x)/2.5)
    return gate*(np.tan(np.deg2rad(5.))*2*np.tanh(y/2)-.11*np.exp(-((x-6.4)/1.1)**2-((y-1.55)/.78)**2)+.045*np.exp(-((x-7.9)/1.4)**2-((y+.9)/.9)**2))
class Case:
    def __init__(self, height_fn=terrain, goal_delta=(12.,.85)):
        self.m=m=mj.MjModel.from_xml_path(str(ROOT/'m545.xml'));self.d=d=mj.MjData(m)
        self.base=m.body('BASE').id;self.wheels=[m.geom(l).id for l in LEG];self.track=m.geom('track').id
        self.qindex=np.array([m.joint('J_'+l+'_HFE').qposadr[0] for l in LEG])
        self.sindex=np.array([m.joint('J_'+l+'_STEER').qposadr[0] for l in LEG])
        self.windex=np.array([m.joint('J_'+l+'_WHEEL').dofadr[0] for l in LEG])
        self.qrange=np.array([m.joint('J_'+l+'_HFE').range.copy() for l in LEG])
        self.srange=np.array([m.joint('J_'+l+'_STEER').range.copy() for l in LEG])
        self.qrest=Q0+.045/ARM
        assert m.nu==12 and abs(m.opt.timestep-PHYS)<1e-12
        assert [m.joint(i[0]).name for i in m.actuator_trnid]==[f'J_{l}_{k}' for l in LEG for k in ('HFE','WHEEL')]+[f'J_{l}_STEER' for l in LEG]
        elevation=height_fn(*np.meshgrid(X,Y))
        assert elevation.shape==(len(Y),len(X)) and np.isfinite(elevation).all() and elevation.min()>-2 and elevation.max()<7
        m.hfield_data[:]=((elevation+2)/9).ravel()
        d.qpos[2]=1.02;d.qpos[self.qindex]=Q0
        for l in LEG[:2]:
            d.joint(f'J_{l}_PARALLEL').qpos[0]=-Q0[0]
            d.joint(f'J_{l}_PARALLEL2').qpos[0]=Q0[0]
        d.ctrl[:8:2]=self.qrest
        mj.mj_forward(m,d);mj.mj_step(m,d,nstep=1600);mj.mj_forward(m,d)
        self.spec=mj.mjtState.mjSTATE_FULLPHYSICS
        self.initial=np.zeros(mj.mj_stateSize(m,self.spec));mj.mj_getState(m,d,self.initial,self.spec)
        self.warm=d.qacc_warmstart.copy()
        self.xy=d.qpos[:2].copy();self.goal=self.xy+goal_delta
        self.wloc=((d.geom_xpos[self.wheels]-d.xpos[self.base])@d.xmat[self.base].reshape(3,3))[:,:2]
        assert all(d.sensordata>1000)
def angles(q):
    w,x,y,z=q.T
    return np.c_[np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)),np.arcsin(np.clip(2*(w*y-z*x),-1,1)),np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))]
