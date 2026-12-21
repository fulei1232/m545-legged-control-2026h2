"""Apply route tracking and terrain compensation through the MuJoCo actuators."""
from run_map import world, mj, DT, QREST, ARM, ARM0, np

from wheel_step import plan_step
from skill import brake_wheels

def wrap(a):
    return np.arctan2(np.sin(a),np.cos(a))

class Driver:
    def __init__(self,grid,plan,planner=None):
        self.grid=grid
        self.planner=planner
        self.segments=plan.get('segments',[])
        self.step=None
        self.lift_intent=plan.get('lift')
        self.stabilized_roll=plan.get('stabilized_roll',False)
        self.support_trim=plan.get('support_trim',False)
        self.course=None
        self.probe=None
        self.step_index=0
        self.landed_ticks=0
        self.step_status=''
        self.xy,self.yaw,self.ref=plan['xy'],plan['yaw'],plan['joints']
        self.w=world(grid,self.xy[0],self.yaw[0],terrain_rest=True)
        self.drive_noslip=self.w.m.opt.noslip_iterations
        self.wheel_q=self.w.m.jnt_qposadr[self.w.m.actuator_trnid[1:8:2,0]]
        self.steer_q=self.w.m.jnt_qposadr[self.w.m.actuator_trnid[8:12,0]]
        self.brake_ref=None
        d=self.w.d
        for _ in range(3):
            shift=self.xy[0]-d.qpos[:2]
            if np.linalg.norm(shift)<.04:break
            d.qpos[2]+=grid.at(grid.z,self.xy[0])-grid.at(grid.z,d.qpos[:2])
            d.qpos[:2]+=shift;d.qvel[:]=0.
            mj.mj_forward(self.w.m,d)
            for _ in range(18):self.brake(park=False)
        if np.linalg.norm(d.qpos[:2]-self.xy[0])>.20 or d.sensordata[:4].min()<2500:
            raise ValueError('起点静置后无法停稳，请移动 A')
        self.s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(self.xy,axis=0),axis=1))]
        self.gear=plan['gear']
        self.articulated=plan.get('articulated',False)
        self.forward_speed=.40 if self.articulated else (.57 if np.any(self.gear<0) else .72)
        self.switches=list(self.s[1:-1][np.diff(self.gear)!=0]) if self.ref is None else []
        self.leg_start=0.
        self.hold=0.
        self.direction=1
        self.progress=self.elapsed=0.
        self.i=0
        self.mode='auto'
        self.stopped=False
        self.keys=set()
        self.last_steer=np.zeros(4)
        self.diag=np.array([1.,-1.,-1.,1.])
        self.trim=0.
        self.power_kj=0.
        self.stall=0.
        self.best=0.
        self.end_clock=0.
        self.parking_integral=np.zeros(2)
        self.park_ticks=0
        self.issue=''
    def heading(self):
        q,x,y,z=self.w.d.qpos[3:7]
        return np.arctan2(2*(q*z+x*y),1-2*(y*y+z*z))
    def take_over(self):
        if self.mode=='auto' and self.ref is not None:
            for seg in self.segments:
                if seg['mode'] and seg['start']<=self.i<seg['end']:
                    span=slice(self.i,seg['end'])
                    self.step=dict(xy=self.xy[span],u=self.ref[span],leg=seg['mode']-1,yaw=self.yaw[self.i],gear=seg.get('gear',1))
                    break
        self.mode='manual';self.keys.clear();self.stopped=False;self.issue=''

    def manual_step(self,pos,yaw,wheels):
        gear=int('w' in self.keys)-int('s' in self.keys)
        straight=gear!=0 and not self.keys.intersection('ad')
        if self.step is None and straight and self.planner is not None:
            if self.probe is None or np.linalg.norm(pos-self.probe[:2])>.22 or abs(wrap(yaw-self.probe[2]))>.06 or gear!=self.probe[3]:
                self.probe=np.r_[pos,yaw,gear]
                heading=self.course[2] if self.course is not None else yaw
                self.step=plan_step(self.grid,pos,heading,wheels,gear)
                self.step_index=0
        if self.step is None:
            self.step_status=''
            if gear:
                axis=gear*np.array([np.cos(yaw),np.sin(yaw)])
                points=wheels[:,None,:]+np.linspace(.05,.85,6)[None,:,None]*axis
                risk=self.grid.at(self.grid.roll_void,points)
                if np.any(risk>=.15):
                    self.step_status='前方沟缘缺少可执行的抬轮轨迹，请停车或倒车换线'
                    return (0.,0.,0.,None)
            return None
        seq=self.step;i=self.step_index;ref=seq['u'][i]
        xy=seq['xy'];leg=seq['leg'];name=('左前轮','右前轮','左后轮','右后轮')[leg]
        straight=straight and gear==seq.get('gear',1)
        key='W' if seq.get('gear',1)==1 else 'S'
        loads=self.w.d.sensordata[:4]
        center=self.w.d.sensordata[4:16].reshape(4,3)[leg]
        clearance=center[2]-.6296-self.grid.at(self.grid.deck,center[:2])
        phase='配重 / 抬轮准备' if i<len(xy)/2 else '落轮 / 配重复位'
        if loads[leg]<80 and clearance>.035:
            phase=f'空中跨沟 · 高于沟沿 {clearance*100:.0f} cm'
        self.step_status=name+' · '+phase+('' if straight else f' · 保持姿态，按 {key} 继续')
        if not straight:return (0.,0.,0.,ref)
        k=min(i+1,len(xy)-1)
        vel=(xy[k]-xy[i])/DT+1.05*np.clip(xy[i]-pos,-.32,.32)
        c,s=np.cos(yaw),np.sin(yaw)
        omega=np.clip(1.15*wrap(seq['yaw']-yaw),-.25,.25)
        if i==len(xy)-1:
            self.landed_ticks=self.landed_ticks+1 if loads.min()>2500 else 0
            if self.landed_ticks>=5:
                self.landed_ticks=0;self.step=None;self.probe=None;self.trim=0.
            else:self.step_status=name+' · 等待四轮恢复承载'
            return (0.,0.,0.,None)
        else:self.step_index=k
        return (c*vel[0]+s*vel[1],-s*vel[0]+c*vel[1],omega,ref)

    def brake(self,park=True):
        d=self.w.d
        if self.brake_ref is None:self.brake_ref=d.qpos[self.wheel_q].copy()
        # Use the existing torque-limited wheel servos as position-holding brakes.
        self.w.m.opt.noslip_iterations=max(self.drive_noslip,3) if park else self.drive_noslip
        brake_wheels(d,self.wheel_q,self.brake_ref)
        mj.mj_step(self.w.m,d,nstep=10)

    def tick(self):
        if self.stopped:
            if not self.issue:self.brake()
            return
        if ' ' in self.keys:
            self.elapsed+=DT;self.brake();return
        w=self.w;d=w.d;pos=d.qpos[:2];yaw=self.heading()
        c,s=np.cos(yaw),np.sin(yaw)
        wheels=d.sensordata[4:16].reshape(4,3)[:,:2]
        rel=wheels-pos
        fore=c*rel[:,0]+s*rel[:,1];lat=-s*rel[:,0]+c*rel[:,1]
        self.elapsed+=DT
        manual_ref=None
        if self.mode=='manual':
            vx=.68*(('w' in self.keys)-('s' in self.keys));vy=0.
            self.direction=int(np.sign(vx))
            omega=vx*.17*(('a' in self.keys)-('d' in self.keys))
            if self.step is None and self.keys.intersection('ad'):
                self.course=None
            elif self.direction:
                if self.course is None:self.course=np.r_[pos,yaw]
                target=self.course[2];lateral=np.array([-np.sin(target),np.cos(target)])
                vy=np.clip((self.course[:2]-pos)@lateral,-.21,.21)+vx*np.sin(wrap(target-yaw))
                omega=np.clip(1.15*wrap(target-yaw),-.13,.13)
            step_control=self.manual_step(pos,yaw,wheels)
            if step_control is not None:vx,vy,omega,manual_ref=step_control
        else:
            if self.ref is None:
                j0=np.clip(np.searchsorted(self.s,self.progress,side='right')-1,0,len(self.gear)-1)
                self.direction=int(self.gear[j0])
                limit=self.switches[0] if self.switches else self.s[-1]
                speed=min(.40 if self.direction<0 else self.forward_speed,self.elapsed*.32,
                          np.sqrt(max(0,2*.45*(limit-self.progress))))
                if self.switches and self.progress>=limit-1e-7:
                    self.hold+=DT
                    if self.hold>=.65 and np.linalg.norm(d.qvel[:2])<.12:
                        self.leg_start=self.switches.pop(0);self.hold=0.
                # Keep a short reference lead even when an axle slips.
                here=self.xy[min(np.searchsorted(self.s,self.progress),len(self.s)-1)]
                delta=speed*DT if np.linalg.norm(here-pos)<2.8 else 0.
                self.progress=min(limit,self.progress+delta)
                target=np.array([np.interp(self.progress,self.s,col) for col in self.xy.T])
                # Average the tangent across a short preview within the current gear.
                lo=max(self.leg_start,self.progress-.40)
                hi=min(limit,self.progress+.65)
                vel=np.zeros(2);rate=0.
                if hi>lo+1e-6 and delta>0 and self.progress<limit:
                    ahead=np.array([np.interp(hi,self.s,col)-np.interp(lo,self.s,col) for col in self.xy.T])
                    vel=(delta/DT)*ahead/(hi-lo)
                    rate=(delta/DT)*(np.interp(hi,self.s,self.yaw)-np.interp(lo,self.s,self.yaw))/(hi-lo)
                ang=np.interp(self.progress,self.s,self.yaw)
            else:
                j=self.i;target=self.xy[j];ang=self.yaw[j];rate=0.
                k=min(j+1,len(self.xy)-1);vel=(self.xy[k]-target)/DT
                if self.stabilized_roll:rate=wrap(self.yaw[k]-ang)/DT
                self.progress=self.s[j];self.i=k
            finish=self.progress>=self.s[-1]-.001 and (self.ref is None or self.i==len(self.ref)-1)
            if finish:
                self.parking_integral=np.clip(self.parking_integral+.60*DT*(target-pos),-.42,.42)
            corr=np.clip(.95*(target-pos)+self.parking_integral,-.65,.65);xx,yy=vel+corr
            vx=c*xx+s*yy;vy=-s*xx+c*yy
            omega=np.clip(rate+1.15*wrap(ang-yaw),-.24,.24)
            if finish:
                if np.linalg.norm(target-pos)<.5:omega=0.
                self.end_clock+=DT
                parked=np.linalg.norm(pos-self.xy[-1])<.23 and np.linalg.norm(d.qvel[:2])<.12 and d.sensordata[:4].min()>2500 and not np.any(d.sensordata[22:-40]>1)
                if (parked or self.park_ticks) and np.linalg.norm(pos-self.xy[-1])<.24 and d.sensordata[:4].min()>2500 and d.sensordata[22:-40].max()<=1:
                    self.brake()
                    self.park_ticks=self.park_ticks+1 if np.linalg.norm(d.qvel[:2])<.04 else 1
                    if self.park_ticks>=21:self.stopped=True
                    return
                self.park_ticks=0
                if self.end_clock>10:self.issue='终点跟踪超时';self.stopped=True;return
            if self.progress-self.best>.10:self.best=self.progress;self.stall=0.
            elif self.ref is None or np.linalg.norm(vel)>.01:self.stall+=DT
            else:self.stall=0.
            if self.stall>12:self.issue='车辆未能继续跟踪路线';self.stopped=True;return
        if manual_ref is not None:
            d.ctrl[:]=manual_ref
        elif self.mode=='auto' and self.ref is not None:
            d.ctrl[:]=self.ref[j]
            if self.stabilized_roll:
                vertical=d.xmat[w.m.body('BASE').id].reshape(3,3)[2]
                height_error=fore*vertical[0]+lat*vertical[1]
                correction=np.clip(-.7*height_error/ARM,-.19,.19)
                if self.support_trim:
                    load=np.maximum(0.,d.sensordata[:4])
                    fraction=load/max(float(load.sum()),1.)
                    reserve=np.maximum(0.,.12-fraction)
                    diagonal=reserve[[0,3]].max()-reserve[[1,2]].max()
                    self.trim=float(np.clip(self.trim+DT*3.*diagonal,-.19,.19))
                    correction+=self.trim*self.diag/ARM
                d.ctrl[:8:2]=np.clip(d.ctrl[:8:2]+correction,[-.30,-.30,-.81,-.81],[.8,.8,.24,.24])
        else:
            h=self.grid.at(self.grid.z,wheels)
            if self.articulated:h+=self.grid.at(self.grid.rim,wheels)
            if not np.isfinite(h).all():self.issue='车轮超出地图';self.stopped=True;return
            dif=h-h.mean();warp=(dif@self.diag)*self.diag/4
            # Diagonal tracking error estimates unequal support as the kingpins turn.
            err=(d.ctrl[:8:2]-d.qpos[w.lq])/ARM
            self.trim=float(np.clip(self.trim-5.*DT*(err@self.diag)/4,-.16,.16))
            q=QREST+(-.68*(dif-warp)-warp+self.trim*self.diag)/ARM
            d.ctrl[:8:2]=np.clip(q,[-.30,-.30,-.81,-.81],[.8,.8,.24,.24])
            d.ctrl[12:16]=0.;d.ctrl[16:]=ARM0
        xx=vx-omega*lat;yy=vy+omega*fore
        steer=(np.arctan2(yy,xx)+np.pi/2)%np.pi-np.pi/2
        steer=np.clip(steer,-.79,.79)
        executing_lift=manual_ref is not None or self.step is not None
        if self.mode=='auto' and self.ref is not None:
            executing_lift=any(seg['mode'] and seg['start']<=j<seg['end'] for seg in self.segments)
        if not executing_lift:
            # Near sideways motion either steering stop can be used with opposite wheel rotation.
            opposite=-np.sign(steer)*.79
            gain=np.abs(xx*np.cos(steer)+yy*np.sin(steer))-np.abs(xx*np.cos(opposite)+yy*np.sin(opposite))
            stay=(abs(steer)>=.79)&(gain<.035)&(abs(opposite-self.last_steer)<abs(steer-self.last_steer))
            steer=np.where(stay,opposite,steer)
            change=steer-self.last_steer
            steer=self.last_steer+np.where((np.hypot(xx,yy)>.035)&(abs(change)>.012),.32*change,0.)
        steer=np.clip(steer,self.last_steer-.55*DT,self.last_steer+.55*DT)
        self.last_steer=steer;d.ctrl[8:12]=steer;d.ctrl[1:8:2]=(xx*np.cos(steer)+yy*np.sin(steer))/.6296
        if self.mode=='manual' and abs(vx)+abs(vy)+abs(omega)<1e-8:self.brake(park=not self.keys.intersection('ws'))
        else:
            self.brake_ref=None
            w.m.opt.noslip_iterations=self.drive_noslip
            mj.mj_step(w.m,d,nstep=10)
        self.power_kj+=np.maximum(0,d.sensordata[-40:-20]*d.sensordata[-20:]).sum()*DT/1000
        if d.xmat[w.m.body('BASE').id,8]<.70:
            self.issue='车身倾角过大，已暂停';self.stopped=True
    def telemetry(self):
        d=self.w.d;R=d.xmat[self.w.m.body('BASE').id].reshape(3,3)
        status=self.step_status
        if self.mode=='auto' and self.ref is not None:
            for seg in self.segments:
                if seg['mode'] and seg['start']<=self.i<seg['end']:
                    leg=seg['mode']-1
                    phase='抬轮' if d.sensordata[leg]<80 else '配重 / 轮腿支撑'
                    status=('左前轮','右前轮','左后轮','右后轮')[leg]+' · '+phase
                    break
        whole=None
        if self.lift_intent is not None and self.mode=='auto':
            intent=self.lift_intent[max(0,self.i-1)]
            chosen=[name for name,v in zip(('左前','右前','左后','右后'),intent) if v>.45]
            status='策略抬轮意图 · '+'、'.join(chosen) if chosen else '策略滚动 / 调平'
            whole=np.degrees(d.qpos[self.w.armq[:3]]).tolist()+[float(d.qpos[self.w.armq[3]])]
        return dict(whole_arm=whole,braking=self.brake_ref is not None,step=status,xy=d.qpos[:2].tolist(),z=float(d.qpos[2]),yaw=float(np.degrees(self.heading())),
                    roll=float(np.degrees(np.arctan2(R[2,1],R[2,2]))),pitch=float(np.degrees(np.arcsin(np.clip(-R[2,0],-1,1)))),
                    legs=np.degrees(d.qpos[self.w.lq]).tolist(),steer=np.degrees(d.qpos[self.steer_q]).tolist(),loads=(d.sensordata[:4]/1000).tolist(),
                    t=self.elapsed,remaining=float(np.linalg.norm(d.qpos[:2]-self.xy[-1])),
                    speed=float(d.qvel[:2]@R[:2,0]),direction=self.direction,done=self.stopped,issue=self.issue,mode=self.mode,work=self.power_kj)
