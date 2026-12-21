from pathlib import Path
from dataclasses import dataclass
import numpy as np
import mujoco as mj
from mujoco import rollout
ROOT=Path(__file__).resolve().parent
LEG=('LF','RF','LH','RH');DT=.05;PHYS=.005
Q0=np.array([.35,.35,-.316,-.316]);QREST=Q0+.045/np.array([1.13,1.13,-1.63,-1.63]);ARM0=np.array([0.,-1.18,1.86,0.02])
X=np.linspace(-5,15,161);Y=np.linspace(-6,6,97)
def rise(x):return .5-.5*np.cos(np.pi*np.clip(x,0,1))
@dataclass
class Ground:
    side:int
    x:float
    width:float
    depth:float
    inner:float
    bank:float
    space:float
    def deck(self,x,y):
        return self.bank*3*np.tanh(y/3)*rise((x+.4)/2.4)
    def height(self,x,y):
        cut=rise((self.width/2+.09-np.abs(x-self.x))/.13)*rise((self.side*y-self.inner)/.15)*rise((4.8-self.side*y)/.4)
        # Work zone boundary on the opposite side of the approach.
        berm=1.0*rise((-self.side*y-self.space)/.45)
        return -self.depth*cut+self.deck(x,y)+berm
def sample(seed):
    rng=np.random.default_rng(seed);return Ground(int(rng.choice([-1,1])),rng.uniform(5.45,6.1),rng.uniform(.45,1.65),rng.uniform(.45,.95),rng.uniform(1.38,1.52),rng.uniform(-.022,.022),rng.uniform(1.95,4.5))
def brake_wheels(d,addresses,reference):
    # The position request goes through the four existing torque-limited wheel velocity servos.
    d.ctrl[1:8:2]=np.clip(12*(reference-d.qpos[addresses]),-1.29,1.29)

class World:
    def __init__(self,g,model=None,height=None,spawn=None,rest=None):
        self.g=g;self.m=m=model if model is not None else mj.MjModel.from_xml_path(str(ROOT/'step.xml'))
        self.d=d=mj.MjData(m)
        if height is None:height=g.height(*np.meshgrid(X,Y))
        m.hfield_data[:]=((height+2)/4).ravel()
        self.lq=np.array([m.joint('J_'+l+'_HFE').qposadr[0] for l in LEG]);self.armq=np.array([m.joint(k).qposadr[0] for k in ('J_TURN','J_BOOM','J_DIPPER','J_TELE')])
        d.qpos[2]=1.02;d.qpos[self.lq]=Q0;d.qpos[self.armq]=ARM0
        if spawn is not None:
            x,y,z,yaw=spawn;d.qpos[:3]=[x,y,z+1.02];d.qpos[3:7]=[np.cos(yaw/2),0,0,np.sin(yaw/2)]
        for l in LEG[:2]:
            d.joint('J_'+l+'_PARALLEL').qpos[0]=-Q0[0];d.joint('J_'+l+'_PARALLEL2').qpos[0]=Q0[0]
        d.ctrl[:8:2]=QREST if rest is None else rest;d.ctrl[16:]=ARM0;mj.mj_forward(m,d)
        if rest is None:mj.mj_step(m,d,nstep=1100)
        else:
            addresses=m.jnt_qposadr[m.actuator_trnid[1:8:2,0]]
            reference=d.qpos[addresses].copy()
            for _ in range(110):
                brake_wheels(d,addresses,reference)
                mj.mj_step(m,d,nstep=10)
        mj.mj_forward(m,d)
        spec=mj.mjtState.mjSTATE_FULLPHYSICS;self.initial=np.zeros(mj.mj_stateSize(m,spec));mj.mj_getState(m,d,self.initial,spec);self.warm=d.qacc_warmstart.copy()
        self.spec=spec;self.xy=d.qpos[:2].copy();self.goal=self.xy+[10.,0.]
        self.wx=d.sensordata[4:16].reshape(4,3).copy();assert min(d.sensordata[:4])>2500
def command(w,action,z):
    g=w.g;step=action<2;idx=action%2;sg=1 if idx==0 else -1;z=np.tanh(z)
    end=36.;stop=end-2.4;t=np.arange(round(end/DT))*DT
    # Drive reference has a smooth launch, a settled stop and enough lead time for counterweight rotation.
    env=rise((t-4.5)/3.6)*rise((stop-t)/3.4);vel=env*10.0/(env.sum()*DT);dist=np.r_[0,np.cumsum(vel[:-1])*DT]
    u=np.zeros((len(t),20));u[:,:8:2]=QREST;u[:,16:]=ARM0
    wheel_x=w.wx[idx,0]+dist
    if step:
        start=g.x-g.width/2-.86-.13*z[0];endx=g.x+g.width/2+.96+.15*z[0]
        lift=rise((wheel_x-start)/.70)*rise((endx-wheel_x)/.74)
        arm=rise((t-.1)/6.5)*rise((endx+2.6-wheel_x)/2.2)
        u[:,16]=-sg*(2.30+.45*z[1])*arm
        u[:,17]=ARM0[1]+(.02+.07*z[2])*arm
        u[:,18]=ARM0[2]-(.36+.16*z[2])*arm
        u[:,19]=ARM0[3]+(.24+.14*z[2])*arm
        u[:,idx*2]-=(.46+.13*z[3])*lift
        u[:,12+idx]=sg*(.105+.075*z[4])*lift
    else:
        # Positive sg denotes a detour to the left; the footprint returns to the original heading.
        dx=dist-(g.x-w.wx[0,0]);amplitude=sg*(.54+.22*z[4])
        a=(dx+3.6)/2.65;b=(2.65+g.width-dx)/2.7
        slope=amplitude*(np.where((a>0)&(a<1),np.pi/2*np.sin(np.pi*a)/2.65,0)*rise(b)-np.where((b>0)&(b<1),np.pi/2*np.sin(np.pi*b)/2.7,0)*rise(a))
        steer=np.clip(np.arctan(slope),-.79,.79);u[:,8:12]=steer[:,None]
        vel=vel/np.cos(steer)
    if hasattr(g,'survey'):
        from mixed import reference
        dy=np.r_[0.,np.cumsum(vel[:-1]*np.sin(u[:-1,8]))*DT]
        wx=w.wx[:,0]+dist[:,None];wy=w.wx[:,1]+dy[:,None]
        # Steering swings each front wheel around its offset kingpin.
        arm_x=np.array([.27,.27,-.50,-.50]);arm_y=np.array([.471,-.471,.398,-.398])
        steer=u[:,8:12];wx+=arm_x*(np.cos(steer)-1)-arm_y*np.sin(steer)
        wy+=arm_x*np.sin(steer)+arm_y*(np.cos(steer)-1)
        h=reference(g,wx,wy);h-=h[0].copy()
        diff=h-h.mean(axis=1,keepdims=True)
        diag=np.array([1.,-1.,-1.,1.]);warp=((diff@diag)/4)[:,None]*diag
        displacement=-((.64+.15*z[4])*(diff-warp)+warp)
        u[:,:8:2]+=displacement/np.array([1.13,1.13,-1.63,-1.63])
        u[:,:8:2]=np.clip(u[:,:8:2],[-.30,-.30,-.81,-.81],[.80,.80,.24,.24])
    u[:,1:8:2]=vel[:,None]/.6296
    return t,u,dist,vel
def check_score(w,act,state,ld):
    g=w.g;f=ld[:,:4];xyz=ld[:,4:16].reshape(-1,4,3);co=ld[:,16:19];z=ld[:,19:22];idx=act%2;step=act<2
    target=xyz[:,idx];enderr=np.linalg.norm(state[-1,1:3]-w.goal)
    # Require each wheel in the excavation footprint to clear the original bank elevation.
    inside=(abs(xyz[:,:,0]-g.x)<g.width/2)&(xyz[:,:,1]*g.side>g.inner+.06)&(xyz[:,:,1]*g.side<4.6)
    deck=g.deck(xyz[:,:,0],xyz[:,:,1])
    unsafe=inside & ((xyz[:,:,2]-.6296-deck<.035)|(f>300))
    others=np.delete(f,idx,axis=1) if step else f
    low=others.min(axis=1);tilt=np.rad2deg(np.arccos(np.clip(1-2*(state[:,5]**2+state[:,6]**2),-1,1)))
    no_load=f[:,idx]<80;cross=(target[:,0]>g.x-g.width/2)&(target[:,0]<g.x+g.width/2)
    air=bool(cross.any() and no_load[cross].all() and f[-1,idx]>2500) if step else False
    # Signed distance to all three support edges using the projected whole-machine COM.
    tri=np.delete(xyz[:,:,:2],idx,axis=1);edge=np.roll(tri,-1,axis=1)-tri;rel=co[:,None,:2]-tri;crossprod=edge[:,:,0]*rel[:,:,1]-edge[:,:,1]*rel[:,:,0]
    orient=np.sign(np.mean(np.sum(tri[:,:,0]*np.roll(tri[:,:,1],-1,axis=1)-tri[:,:,1]*np.roll(tri[:,:,0],-1,axis=1),axis=1)))
    margins=(orient*crossprod/np.maximum(1e-4,np.linalg.norm(edge,axis=2))).min(1)
    margin=float(margins[no_load].min()) if step and no_load.any() else 0.
    berm_clear=g.space+np.min(xyz[:,:,1]*g.side)
    clearance=float((target[:,2]-.6296-deck[:,idx])[cross].min()) if cross.any() else -1.
    bucket=ld[:,w.m.sensor('SHOVEL_body_load').adr[0]]
    other_contact=(ld[:,22:]>1).any(axis=1)
    ok=(not other_contact.any() and enderr<.45 and not unsafe.any() and low.min()>2500 and (not step or (air and act==(0 if g.side==1 else 1) and margin>.015 and clearance>.035)) and berm_clear>.06 and min(f[-1])>2500)
    loss=4*other_contact.any()+1.5*enderr+3*(unsafe.any())+5*unsafe.any(1).mean()+.4*max(0,6-low.min()/1000)+4*(low<2500).mean()+1.3*max(0,.12-berm_clear)+.05*tilt.max()
    if step:loss+=2*(not air)+3*max(0,.10-margin)+1.0*(act!=(0 if g.side==1 else 1))
    weight=.40 if step else .15
    reward=float(5*ok-loss-weight)
    return reward,dict(ok=bool(ok),enderr=float(enderr),minimum_support_kN=float(low.min()/1000),min_margin=margin,air=air,clearance=clearance,unsafe_steps=int(unsafe.any(1).sum()),berm_clear=float(berm_clear),max_tilt=float(tilt.max()),startloads=list(np.round(f[0]/1000,1)),finalxy=state[-1,1:3].tolist(),bucket_contact_steps=int((bucket>1).sum()),body_contact_steps=int(other_contact.sum()),bucket_low=float(z[:,2].min()))
def simulated(w,action,z,freeze_arm=False,prepared=None,tracking=None):
    t,u,ds,vel=command(w,action,z) if prepared is None else prepared;m=w.m;d=mj.MjData(m);mj.mj_setState(m,d,w.initial,w.spec);mj.mj_forward(m,d);d.qacc_warmstart[:]=w.warm
    if freeze_arm:u[:,16:]=ARM0
    nominal=u.copy();direction=u[:,8].copy();vx=vel*np.cos(direction);vy=vel*np.sin(direction)
    yref=np.r_[0.,np.cumsum(vy[:-1])*DT]+w.xy[1];xref=w.xy[0]+ds
    prev=np.zeros(4);fore=w.wx[:,0]-w.xy[0];lat=w.wx[:,1]-w.xy[1]
    speed_forward=vx.copy();heading=0.
    if tracking is not None:
        xy,heading=tracking;xref,yref=xy.T
        c,s=np.cos(heading),np.sin(heading);vx,vy=c*vx-s*vy,s*vx+c*vy
        fore,lat=c*fore+s*lat,-s*fore+c*lat
    for i in range(len(t)):
        qw,qx,qy,qz=d.qpos[3:7];a=np.arctan2(2*(qw*qz+qx*qy),1-2*(qy*qy+qz*qz))
        co=np.cos(a);si=np.sin(a);ex=xref[i]-d.qpos[0];ey=yref[i]-d.qpos[1]
        xx=vx[i]+1.05*ex;yy=vy[i]+1.05*ey;wr=np.clip(1.15*np.arctan2(np.sin(heading-a),np.cos(heading-a)),-.36,.36)
        ux=co*xx+si*yy-wr*lat;uy=-si*xx+co*yy+wr*fore
        turn=(np.arctan2(uy,ux)+np.pi/2)%np.pi-np.pi/2
        blend=rise((speed_forward[i]-.025)/.18);turn=direction[i]+blend*(turn-direction[i])
        turn=np.clip(np.clip(turn,-.79,.79),prev-.40*DT,prev+.40*DT);prev=turn
        u[i,8:12]=turn;u[i,1:8:2]=(ux*np.cos(turn)+uy*np.sin(turn))/.6296
        d.ctrl[:]=u[i];mj.mj_step(m,d,nstep=10)
    st,ld=rollout.rollout(m,mj.MjData(m),w.initial,control=np.repeat(u,10,axis=0),initial_warmstart=w.warm)
    assert np.max(abs(st[0,-1,1:1+m.nq]-d.qpos))<1e-6
    return t,nominal,u,st[0],ld[0]
def trial(w,action,z):
    *_,st,ld=simulated(w,action,z)
    return check_score(w,action,st,ld)
if __name__=='__main__':
    for seed in (3,5):
        w=World(sample(seed));print(w.g,w.wx)
        for a in range(4):print(a,trial(w,a,np.zeros(5)))
