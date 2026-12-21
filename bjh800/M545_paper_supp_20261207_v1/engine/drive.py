"""User commands drive the wheels. The selected policy drives the legs."""
import mujoco as mj
import numpy as np
from ground import HERE, X, Y, road
import os
if os.getenv("M545_TRAIN_CURRICULUM")=="initial":
    from ground_stage1 import road
from actor import SHAPE, A, DIRECT, F, action, load_policy
from conditions import model_for, initialize, observe, raw_obs, delay, clearance

DT=.05
LEGS=('LF','RF','LH','RH')
ARM=np.array([1.13,1.13,-1.63,-1.63])
Q0=np.array([.35,.35,-.316,-.316])
MODES=np.array([[1,1,1],[-1,1,-1],[1,-1,-1],[-1,-1,1]])
BASE=np.zeros((3,8))
BASE[0,0]=BASE[1,1]=-.45
BASE[2,2]=-.25
BASE[0,3]=BASE[1,4]=-.13

class Drive:
    def __init__(self,seed,weights=None):
        self.m=model_for(HERE/'m545.xml')
        self.actor=np.load(HERE/'policy.npy',allow_pickle=False)
        self.weights=load_policy(HERE/'blind.npz') if weights is None else weights
        assert isinstance(self.weights,dict) or self.weights.shape==SHAPE
        assert self.actor.shape==(3,40) and self.m.nu==12
        self.legs=[self.m.joint(f'J_{k}_HFE').qposadr[0] for k in LEGS]
        self.wheels=[self.m.geom(k).id for k in LEGS]
        self.base=self.m.body('BASE').id
        self.track=self.m.geom('track').id
        self.reset(seed)

    def reset(self,seed):
        self.seed=seed
        self.road=road(seed)
        self.height=self.road.height
        initialize(self,seed)
        self.m.hfield_data[:]=((self.height+2)/9).ravel()
        self.d=d=mj.MjData(self.m)
        d.qpos[self.legs]=Q0
        d.qpos[2]=1.02
        for k in LEGS[:2]:
            d.joint(f'J_{k}_PARALLEL').qpos[0]=-Q0[0]
            d.joint(f'J_{k}_PARALLEL2').qpos[0]=Q0[0]
        mj.mj_forward(self.m,d)
        self.filtered=np.zeros(A);self.target=np.full(4,.045)
        self.obs=np.zeros(16 if F=="direct_ppo" else (4,3)); self.prev_diag=0.
        self.history=np.zeros((5,8));self.speed=0.;self.curvature=0.
        for _ in range(140):
            self.step(0.,0.,mode="hold")
        self.z0=self.relative_z()
        self.start=d.time
        self.trip_peak=0.;self.low_ticks=0
        self.initial_height=d.xpos[self.base,2]

    def relative_z(self):
        r=self.d.xmat[self.base].reshape(3,3)
        return ((self.d.geom_xpos[self.wheels]-self.d.xpos[self.base])@r)[:,2]

    def step(self,speed,curvature,mode="blind",log=None,override=None):
        d,m=self.d,self.m
        if override is not None:
            u=override
        elif mode=="blind":
            u=action(self.weights,self.obs)
        elif mode=="hold":
            u=np.zeros(A)
        elif mode=="legacy":
            u=BASE@self.history[-1]+.6*np.tanh(self.actor@self.history.ravel())
        else:
            raise ValueError(mode)
        u=delay(self,u)
        if DIRECT:u=np.clip(u,-1,1)
        else:u=u/max(1.,abs(u).sum())
        self.filtered+=(1-np.exp(-DT/self.actual_lag))*(u-self.filtered)
        self.target=np.clip(self.target+DT*.32*(self.filtered if DIRECT else MODES@self.filtered),-.32,.41)
        d.ctrl[:8:2]=Q0+self.target/ARM
        self.speed+=np.clip(np.clip(speed,-.55,.85)-self.speed,-DT*.85,DT*.85)
        self.curvature+=np.clip(np.clip(curvature,-.16,.16)-self.curvature,-DT*.22,DT*.22)
        local=(d.geom_xpos[self.wheels]-d.xpos[self.base])@d.xmat[self.base].reshape(3,3)
        vx=1-self.curvature*local[:,1];vy=self.curvature*local[:,0]
        d.ctrl[8:]=np.arctan2(vy,vx)
        d.ctrl[1:8:2]=self.speed*np.hypot(vx,vy)/.6296
        if log is None:
            mj.mj_step(m,d,nstep=10)
        else:
            for _ in range(10):
                mj.mj_step(m,d);log(d)
        mj.mj_forward(m,d)
        r=d.xmat[self.base]
        self.roll=np.arctan2(r[7],r[8]);self.pitch=np.arcsin(np.clip(r[6],-1,1))
        err=(d.ctrl[:8:2]-d.qpos[self.legs])*ARM
        diag=err@MODES[:,2]/.10
        if F=='direct_ppo':
            self.obs=raw_obs(self,err)
        else:
            self.obs[0]=[self.roll/.06,self.pitch/.06,diag]
            self.obs[1]=[d.qvel[3]/.16,-d.qvel[4]/.16,(diag-self.prev_diag)/.25]
            self.obs[2]=self.filtered@MODES/4 if DIRECT else self.filtered
            self.obs[3]=((d.qpos[self.legs]-Q0)*ARM)@MODES/.8
            observe(self,diag)
        self.prev_diag=diag
        self.history[:-1]=self.history[1:]
        self.history[-1]=[self.roll*1.45/.06,self.pitch*2.3/.06,err@MODES[:,2]/.10,
                          d.qvel[3]*1.45/.16,-d.qvel[4]*2.3/.16,*(self.filtered@MODES/4 if DIRECT else self.filtered)]

    def monitor(self,d):
        angle=np.rad2deg(np.arccos(np.clip(d.xmat[self.base,8],-1,1)))
        self.trip_peak=max(self.trip_peak,angle)
        self.low_ticks+=int(d.sensordata.min()<100)

    def inside(self):
        x,y=self.d.xpos[self.base,:2]
        return X[0]+4<x<X[-1]-4 and Y[0]+4<y<Y[-1]-4

    def telemetry(self):
        p=self.d.xpos[self.base];r=self.d.xmat[self.base].reshape(3,3)
        dist=mj.mj_rayHfield(self.m,self.d,self.track,np.array([*p[:2],12.]),np.array([0.,0.,-1.]))
        return dict(peak=round(self.trip_peak,2),low=round(self.low_ticks*.005,3),seed=self.seed,t=round(self.d.time-self.start,2),x=round(p[0],2),y=round(p[1],2),
                    yaw=round(np.rad2deg(np.arctan2(r[1,0],r[0,0])),1),
                    speed=round(float(self.d.qvel[:3]@r[:,0]),2),tilt=round(np.rad2deg(np.arccos(np.clip(r[2,2],-1,1))),2),
                    z=round(p[2],3),ground=round(12-dist,3) if dist>=0 else None,
                    leg=np.round(100*(self.z0-self.relative_z()),1).tolist(),
                    load=np.round(self.d.sensordata/1000,1).tolist())
