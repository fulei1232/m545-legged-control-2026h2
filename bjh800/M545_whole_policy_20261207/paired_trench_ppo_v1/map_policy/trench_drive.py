"""Browser adapter for the closed-loop, bucket-supported oblique trench experiment."""
import numpy as np

from trench_support import survey, simulation, crossing, PHASES

ENDPOINTS=[[0.,0.],[13.,0.]]


def plan(grid,a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.shape!=(2,) or b.shape!=(2,) or not np.isfinite([a,b]).all():raise ValueError('请选择地图内的两个点')
    length=np.linalg.norm(b-a)
    if length<1.:raise ValueError('起终点距离不足')
    axis=(b-a)/length;rot=np.array([axis,[-axis[1],axis[0]]])
    width,depth,skew,_=grid.trench
    normal=np.array([1.,-skew]);project=float(normal@axis)
    if getattr(grid,'bank_rise',0.) and project<=0:raise ValueError('此工况从低岸向高岸过沟，请在低岸选起点')
    if abs(project)<.2:raise ValueError('此方向沿沟延伸，请在对岸选终点')
    station=(grid.station-normal@a)/project;skew=-normal@rot[1]/project;width/=abs(project)
    feet=grid.wheel_offsets[:,:2]
    endpoints=(np.stack([a,b])[:,None]+feet@rot)
    if not np.isfinite(grid.at(grid.z,endpoints)).all():raise ValueError('轮迹超出地图')
    centers=station-feet[:,0]+skew*feet[:,1]
    stations=np.sort(centers)
    if width>1.30 or stations[0]<width/2+1. or stations[-1]+width/2+1.>length or max(abs(centers[0]-centers[1]),abs(centers[2]-centers[3]))+width+.2>1.5:
        raise ValueError('双轮同时过沟需要接近正对沟岸，起终点要给前后轮留出换撑距离')
    scene=dict(width=width,depth=depth,skew=skew,station=station,length=length,bank_rise=getattr(grid,'bank_rise',0.))
    xy=np.linspace(a,b,max(2,int(length/.12)+1))
    return dict(xy=xy,yaw=np.full(len(xy),np.arctan2(axis[1],axis[0])),gear=np.ones(len(xy)-1),
                maneuvers=[[0,1],[2,3]],trench=True,scene=scene,rot=rot,origin=a)



class ContactDriver:
    def __init__(self):
        self.keys=set();self.done=False;self.issue='';self.work=0.

    def heading(self):
        q,x,y,z=self.w.d.qpos[3:7]
        return np.arctan2(2*(q*z+x*y),1-2*(y*y+z*z))

    def take_over(self):
        raise ValueError('此试验由接触反馈控制，可用暂停按钮检查换撑过程')

    def tick(self):
        if self.done or ' ' in self.keys:return
        try:
            self.state=next(self.stream)
            d=self.w.d;self.work+=float(np.maximum(0,d.actuator_force*d.actuator_velocity).sum())*.05/1000
        except ValueError as exc:
            self.done=True;self.issue=str(exc)
        except StopIteration as end:
            report,_=end.value;self.done=True
            self.finish(report)

    def telemetry(self):
        t,_,_,_,forces,speed=self.state
        w=self.w;d=w.d;rot=d.xmat[w.m.body('BASE').id].reshape(3,3)
        steer=w.m.jnt_qposadr[w.m.actuator_trnid[8:12,0]]
        status=self.status()
        return dict(whole_arm=np.r_[np.degrees(d.qpos[w.armq[:3]]),d.qpos[w.armq[3]]].tolist(),
                    braking=bool(speed<1e-4),step=status,xy=(d.qpos[:2]@self.rot+self.origin).tolist(),z=float(d.qpos[2]),yaw=np.degrees(self.heading()+np.arctan2(self.rot[0,1],self.rot[0,0])),
                    roll=np.degrees(np.arctan2(rot[2,1],rot[2,2])),pitch=np.degrees(np.arcsin(np.clip(-rot[2,0],-1,1))),
                    legs=np.degrees(d.qpos[w.lq]).tolist(),steer=np.degrees(d.qpos[steer]).tolist(),loads=(forces/1000).tolist(),
                    t=t,remaining=float(np.linalg.norm(d.qpos[:2]-self.xy[-1])),speed=float(d.qvel[:2]@rot[:2,0]),
                    direction=1,done=self.done,issue=self.issue,mode='auto',work=self.work)


class TrenchDriver(ContactDriver):
    def __init__(self,grid,ref):
        super().__init__()
        self.grid=survey(**ref['scene']);self.rot=ref['rot'];self.origin=ref['origin']
        self.grid.source=grid,self.rot,self.origin
        self.xy=(ref['xy']-self.origin)@self.rot.T;self.s=self.xy[:,0]
        self.w=simulation(self.grid);self.stream=crossing(self.grid,w=self.w,paired=True,lift=.22,force_target=23000.,speed=.14)
        self.state=(0.,0,-1,0.,self.w.d.sensordata[:4].copy(),0.)

    def status(self):
        _,phase,leg,bucket,_,_=self.state
        if 1<=phase<=6:
            label=('前双轮' if leg==0 else '后双轮')+('','选支撑点','铲斗预载','同步抬起','跨沟','落轮承载','铲斗卸载')[phase]
            target=self.w.targets[leg]
            bottom=(self.w.d.sensordata[4:16].reshape(4,3)[leg:leg+2,2]-.6296)*100
            label+=f' · 轮底目标 {target[0]*100:.1f}/{target[1]*100:.1f} cm · 实测 {bottom[0]:.1f}/{bottom[1]:.1f} cm'
        else:label=PHASES[phase]
        return label+f' · 铲斗 {bucket/1000:.1f} kN'

    def finish(self,report):
        if not report['ok']:self.issue=report['reason']
