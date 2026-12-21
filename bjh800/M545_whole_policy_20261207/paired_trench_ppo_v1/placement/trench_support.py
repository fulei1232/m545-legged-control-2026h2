"""Contact-gated crossing of an oblique trench. All lift permits depend on measured physics."""
from copy import copy
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from bucket_platform import MODEL,ARM0,QREST,ARM,FOOT,DT,World,mj,brake_wheels,bucket_ik
from map_graph import Raster
from bucket_contact import configure,sole

PHASES=('四轮驶向沟缘','选择实地并放斗','铲斗预载','单轮抬起','三轮与铲斗支撑通行','落轮并恢复承载','铲斗卸载','四轮停车')
NAMES=('左前','右前','左后','右后')


def survey(width=.48,depth=.72,skew=.77,side=0,station=7.,length=13.,bank_rise=0.):
    step=.10;xs=np.arange(-8.,max(24.,length+10)+.01,step);ys=np.arange(-11.,11.01,step)
    x,y=np.meshgrid(xs,ys)
    cut=np.clip((width/2+.10-abs(x-station-skew*y))/.10,0,1)
    if side:cut*=np.clip((side*y-.65)/.18,0,1)
    grid=Raster(-depth*cut+bank_rise*((x-station-skew*y)>width/2)*(1-cut),[xs[0],ys[0]],step)
    grid.trench=(width,depth,skew,side)
    grid.station=station;grid.length=length;grid.bank_rise=bank_rise
    return grid


def simulation(grid):
    root=ET.parse(MODEL).getroot();nr,nc=grid.z.shape;size=(np.array([nc,nr])-1)*grid.res
    center=grid.origin+size/2
    root.find('asset/hfield').attrib.update(nrow=str(nr),ncol=str(nc),size=f'{size[0]/2} {size[1]/2} 2 .15')
    root.find('worldbody/geom').set('pos',f'{center[0]} {center[1]} -1')
    width,depth,skew,side=grid.trench
    bank=root.find('worldbody')
    root.find('worldbody/geom').set('pos',f'{center[0]} {center[1]} {-depth-1}')
    yaw=-np.arctan(skew);normal=np.array([np.cos(yaw),np.sin(yaw)])
    for sign in (-1,1):
        bx,by=np.array([grid.station,0])+sign*(25.+width/2/np.sqrt(1+skew**2))*normal
        h=grid.bank_rise if sign==1 else 0.
        ET.SubElement(bank,'geom',name=f'bank{sign}',type='box',pos=f'{bx} {by} {(h-depth)/2}',
                      quat=f'{np.cos(yaw/2)} 0 0 {np.sin(yaw/2)}',size=f'25 35 {(depth+h)/2}',conaffinity='2')
    if side:
        ET.SubElement(bank,'geom',name='uncut',type='box',pos=f'5 {-side*(20.-.70)} {-depth/2}',
                      size=f'24 20 {depth/2}',conaffinity='2')
    m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    return World(grid,m,np.zeros_like(grid.z),spawn=(0,0,0,0),rest=QREST)


def events(grid,w,paired=False):
    station=np.arange(0.,grid.length+.51,.05)
    xy=w.wx[None,:,:2]+np.stack([station,station*0],-1)[:,None]
    risk=grid.at(grid.z,xy)<-.09
    seq=[]
    for leg in range(4):
        switches=np.diff(np.r_[False,risk[:,leg],False].astype(int))
        for first,end in zip(np.flatnonzero(switches==1),np.flatnonzero(switches==-1)):
            seq.append((float(station[first]),float(station[end-1]),leg))
    seq.sort()
    if paired:
        if len(seq)!=4 or [i//2 for _,_,i in seq]!=[0,0,1,1]:
            raise ValueError('前后轴需要完整的双轮过沟工位')
        spans=[(min(a for a,b,i in seq if i//2==axle),max(b for a,b,i in seq if i//2==axle),2*axle) for axle in range(2)]
        if any(b-a>1.5 for a,b,_ in spans):
            raise ValueError('双轮同时悬空距离过长，请正对沟岸')
        return spans
    if any(b-a>1.5 for a,b,_ in seq) or any(s[1]+.8>n[0] for s,n in zip(seq,seq[1:])):
        raise ValueError('当前进沟方向无法安排逐轮承载，需换入沟角度或绕行')
    return seq


def patch(grid,xy,longitudinal=.85):
    a=np.linspace(-.85,.85,7);x,y=np.meshgrid(a,a)
    points=xy+np.stack([x*(longitudinal/.85),y],-1)
    if hasattr(grid,'source'):
        source,rot,origin=grid.source
        h=source.at(source.z,points@rot+origin)
    else:h=grid.at(grid.z,points)
    return np.isfinite(h).all() and np.ptp(h)<.04 and h.min()>-.04


def swing_targets(grid, offsets, enter, leave):
    # Sample a wheel-width strip on each track, including both banks.
    travel=np.linspace(enter-.65,leave+.65,int(np.ceil((leave-enter+1.3)/(grid.res/2)))+1)
    across=np.linspace(-.2,.2,max(3,int(np.ceil(.4/grid.res))+1))
    xy=np.empty((len(offsets),len(travel),len(across),2))
    xy[...,0]=offsets[:,0,None,None]+travel[None,:,None]
    xy[...,1]=offsets[:,1,None,None]+across
    source=grid
    if hasattr(grid,'source'):
        source,rot,origin=grid.source
        xy=xy@rot+origin
    z=source.at(source.z,xy)
    if not np.isfinite(z).all():raise ValueError('轮迹高程缺失，无法计算抬轮净空')
    return z.max(axis=(1,2))+.065


def plant_point(grid,w,leg,cross_length,angles,paired=False,front_shift=0.):
    pos=w.d.qpos[:2];front=leg<2;side=1 if leg%2==0 else -1
    if paired:
        xy=np.array([grid.station+grid.trench[0]/2+.58+front_shift if front else pos[0]-2.85,0.])
        if patch(grid,xy,.32):return xy,0. if front else np.pi
    for angle in angles:
        yaw=side*(angle if front else np.pi-angle)
        for radius in ((4.15,4.5,5.1,5.6) if paired and front else (5.1,4.5,5.6,4.) if front else (3.4,3.9,3.,4.4)):
            xy=pos+radius*np.array([np.cos(yaw),np.sin(yaw)])
            if np.linalg.norm(xy-pos-[cross_length,0])<5.9 and patch(grid,xy):return xy,yaw
    raise ValueError('铲斗可达范围内无足够大的实地')


def arm_target(w,fk,arm,gid,dofs,point,local=None):
    fk.qpos[:]=w.d.qpos;fk.qpos[w.armq]=arm
    jac=np.zeros((3,w.m.nv))
    for _ in range(4):
        mj.mj_kinematics(w.m,fk);mj.mj_comPos(w.m,fk)
        rot=fk.xmat[w.bucket_body].reshape(3,3)
        corner=sole(w,fk) if local is None else fk.xpos[w.bucket_body]+rot@local
        mj.mj_jac(w.m,fk,jac,None,corner,w.m.geom_bodyid[gid])
        j=jac[:,dofs];delta=j.T@np.linalg.solve(j@j.T+np.eye(3)*.025,point-corner)
        fk.qpos[w.armq[:3]]=np.clip(fk.qpos[w.armq[:3]]+np.clip(delta,-.15,.15),[-3.3,-1.33,.59],[3.3,.43,2.77])
    return fk.qpos[w.armq].copy()


def support(w,gid,wheels,f):
    d=w.d;load=0.;xy=np.zeros(2);other=0.
    forces=np.zeros(4);points=np.zeros((4,2))
    for j in range(d.ncon):
        c=d.contact[j];a,b=c.geom1,c.geom2
        if w.m.geom_bodyid[a]==0:part=b
        elif w.m.geom_bodyid[b]==0:part=a
        else:continue
        if part not in w.bucket_support and part not in wheels:continue
        mj.mj_contactForce(w.m,d,j,f)
        vertical=(c.frame.reshape(3,3).T@f[:3])[2]*(1 if b==part else -1)
        firm=vertical>0 and abs(c.frame[2])>.85 and (a if part==b else b)!=0
        if part in w.bucket_support:
            if firm:xy+=vertical*c.pos[:2];load+=vertical
            else:other+=max(vertical,0.)
        elif firm:
            i=wheels[part];forces[i]+=vertical;points[i]+=vertical*c.pos[:2]
    return load,xy/max(1.,load),other,forces,points/np.maximum(forces[:,None],1.)


def margin(points,com):
    # Order the measured wheel and bucket contacts around their support polygon.
    center=points.mean(0);p=points[np.argsort(np.arctan2(points[:,1]-center[1],points[:,0]-center[0]))]
    e=np.roll(p,-1,axis=0)-p;rel=com-p
    return float(np.min((e[:,0]*rel[:,1]-e[:,1]*rel[:,0])/np.maximum(1e-8,np.linalg.norm(e,axis=1))))


def crossing(grid, *, w=None,record=False, disabled_bucket=False, speed=.16,force_target=28000.,angles=(.43,.71,.18,1.05,-.25),lift=.32,pull=1.,paired=False,policy=None,placement=(0.,0.,0.)):
    if w is None:w=simulation(grid)
    # Advance a candidate command on a private MuJoCo state before publishing it to the live scene.
    scene=w;w=copy(scene);m=w.m;w.d=d=mj.MjData(m);mj.mj_copyData(d,m,scene.d)
    configure(w)
    seq=events(grid,w,paired)
    if paired:
        w.targets={leg:swing_targets(grid,w.wx[leg:leg+2],a,b) for a,b,leg in seq}
        scene.targets=w.targets
    base=m.body('BASE').id;fk=mj.MjData(m)
    gid=m.body('SHOVEL').geomadr[0];dofs=[m.joint(n).dofadr[0] for n in ('J_TURN','J_BOOM','J_DIPPER')]
    wheelq=m.jnt_qposadr[m.actuator_trnid[1:8:2,0]];f=np.zeros(6)
    wheels={m.geom(n).id:i for i,n in enumerate(("LF","RF","LH","RH"))}
    load,contact_xy,_,forces,points=support(w,gid,wheels,f)
    lift_bias=0.;last_clear_error=0.
    arm=ARM0.copy();legs=QREST.copy();phase=0;idx=0;clock=0.;dwell=0.;cmdspeed=0.;brake=None
    preload_ticks=land_ticks=0;failure=None
    press=.03;load=0.;permit=False;released=set();confirmed=set()
    crossed=set();previous_centers=w.wx.copy()
    peak=peak_vz=peak_az=peak_other=0.;last_v=float(d.qvel[2])
    executed_bad=committed=0
    bad=0;three=0;lowest=np.inf;lowest_margin=np.inf;max_drift=0.;hist=[];done=False;why='timeout'
    stop=grid.length;leg=-1;xy=np.zeros(2);contact_at_permit=None;local=None;air_dwell=0.
    highest=np.full(4,-np.inf);spanning=[0,0]
    residual=np.zeros(3);last_decision=-100;last_phase=None
    for tick in range(5200):
        clock+=DT;t=(tick+1)*DT
        actual=forces;centers=d.sensordata[4:16].reshape(4,3);com=d.sensordata[16:18]
        tilt=np.degrees(np.arccos(np.clip(d.xmat[base,8],-1,1)));angular=np.linalg.norm(d.qvel[3:6])
        desired=0.;target=ARM0.copy();stance=QREST.copy();next_phase=phase
        if idx<len(seq):enter,leave,leg=seq[idx]
        swing=np.arange(leg,leg+2) if paired else np.array([leg])
        support_ids=np.setdiff1d(np.arange(4),swing)
        if paired:
            bottoms=centers[swing,2]-m.geom_size[list(wheels)[leg],0]
            final_target=w.targets[leg]
            final_error=max(final_target-bottoms)
            vz_wheel=(last_clear_error-final_error)/DT
            last_clear_error=final_error
            reference=final_target
            if phase in (3,4):
                # Use the same gradual rise for leg position and bucket load, including at drive-off.
                reference=np.minimum(final_target,lift_start_z+.03*(t-lift_start_time))
            errors=reference-bottoms
            clearance_error=max(errors)
        cross_speed=min(speed,.10) if leg>=2 else speed
        if policy is not None and paired and phase in (3,4):
            if phase!=last_phase or tick-last_decision>=20:
                up=d.xmat[base].reshape(3,3)[2]
                obs=np.array([
                    leg/2,phase-3,grid.trench[0],grid.trench[2],*final_target,
                    *bottoms,vz_wheel,load/80000.,*forces[support_ids]/50000.,
                    10*up[0],10*up[1],d.qvel[0],centers[swing,0].mean()-grid.station,
                ],dtype=np.float32)
                residual=policy(obs)
                last_decision=tick
            cross_speed+=.020*residual[2]
        active_residual=residual if policy is not None and phase in (3,4) else None
        last_phase=phase
        if phase==0:
            desired=.24
            if idx==len(seq):
                if d.qpos[0]>=stop:next_phase=7
            elif d.qpos[0]>=enter-(.32-placement[leg//2] if paired else .60):
                desired=0.
                xy,yaw=plant_point(grid,w,leg,leave-enter+1.2,(0.,) if paired else angles,paired,placement[2])
                next_phase=1;press=.05;local=None
        elif phase==1:
            target[0]=yaw
            if abs(d.qpos[w.armq[0]]-yaw)<.05 and angular<.05:next_phase=2
        elif phase in (2,3,4,5):
            if disabled_bucket:target[0]=yaw
            else:
                # Admittance at the stationary soil patch regulates actual bucket load.
                press=np.clip(press+np.clip((force_target-load)*.000003,-.07,.10)*DT,-.09,.52)
                if local is None:point=np.r_[xy,(grid.at(grid.z,xy) if paired else 0.)-press]
                else:
                    lead=np.clip(cross_speed*clock-(d.qpos[0]-drive_start),0,.45) if phase==4 else 0.
                    point=np.r_[contact_at_permit-[pull*lead,0],-press]
                if paired:
                    if phase==2:
                        target=bucket_ik(w,fk,arm,gid,dofs[1:],point[[0,2]])
                    else:
                        # Balance weight about the grounded axle, then correct using measured wheel clearance.
                        contact=sole(w,d)
                        jac=np.zeros((3,m.nv))
                        mj.mj_jac(m,d,jac,None,contact,w.bucket_body)
                        axle_x=centers[support_ids,0].mean()
                        weight=m.body_mass.sum()*9.81
                        gravity_share=weight*(com[0]-axle_x)/(contact[0]-axle_x)
                        if phase in (3,4):
                            lift_bias=np.clip(lift_bias+clearance_error*30000*DT,-15000,32000)
                        fz=gravity_share+lift_bias+np.clip(clearance_error*130000-vz_wheel*80000,-18000,18000)
                        if policy is not None and phase in (3,4):fz+=4500.*residual[1]
                        if phase==5:fz=max(force_target,gravity_share-clock*10000.)
                        vx_ref=cross_speed if phase==4 else 0.
                        ref_x=drive_start+clock*cross_speed if phase==4 else anchor_x if phase==3 else d.qpos[0]
                        fx=np.clip((vx_ref-d.qvel[0])*25000+(ref_x-d.qpos[0])*35000,-26000,26000)
                        torque=d.qfrc_bias[dofs[1:]]-jac[[0,2]][:,dofs[1:]].T@np.array([fx,fz])
                        target[1:3]=d.qpos[w.armq[1:3]]+torque/m.actuator_gainprm[17:19,0]
                    target[0]=yaw
                    target[3]=arm[3]
                else:target=arm_target(w,fk,arm,gid,dofs,point,local)
            if phase==2:
                valid=(load>9000 and min(actual)>3500 and tilt<4. and angular<.10 and
                       margin(np.vstack([points[support_ids],contact_xy]),com)>.04)
                dwell=dwell+DT if valid else 0.
                if dwell>=.35 and preload_ticks>=round(.35/m.opt.timestep):
                    if paired:
                        lift_start_z=bottoms.copy();lift_start_time=t
                    anchor_x=d.qpos[0];next_phase=3;lift_bias=0.;permit=True;dwell=0.;contact_at_permit=contact_xy.copy()
                    local=d.xmat[w.bucket_body].reshape(3,3).T@(np.r_[contact_xy,0]-d.xpos[w.bucket_body])
                    press=np.clip(press,.02,.25)
            elif phase in (3,4):
                rise=lift+np.clip(1.2*errors,-.13,.16) if paired else lift
                if paired and policy is not None:rise+=.032*residual[0]
                stance[swing]-=rise/ARM[swing]
                if phase==3 and max(actual[swing])<100 and (final_error<.025 if paired else min(centers[swing,2]-w.wx[swing,2])>.025):
                    air_dwell+=DT
                    if air_dwell>=.15:next_phase=4;drive_start=d.qpos[0]
                else:
                    air_dwell=0.
                if phase==4:
                    desired=cross_speed
                    wheel_ahead=min(centers[swing,0]-w.wx[swing,0])
                    if wheel_ahead>leave+.14:next_phase=5
            else:
                valid=all(i in crossed for i in swing) and min(actual)>3500 and tilt<4. and angular<.10 and abs(cmdspeed)<.02
                dwell=dwell+DT if valid else 0.
                if dwell>=.45 and land_ticks>=round(.45/m.opt.timestep):
                    confirmed.update(map(int,swing));permit=False;next_phase=6;entry_arm=arm.copy();dwell=0.
        elif phase==6:
            target=entry_arm.copy()
            target[1]=max(-1.33,entry_arm[1]-.09*clock)
            if clock>1.2 and load<1000 and min(actual)>3000:
                target=ARM0.copy();target[0]=entry_arm[0]
                if max(abs(d.qpos[w.armq[1:]]-ARM0[1:]))<.15:
                    idx+=1;next_phase=0
        elif phase==7:
            if min(actual)>3500 and load<1000 and np.linalg.norm(d.qvel[:6])<.04:dwell+=DT
            else:dwell=0.
            if dwell>1.:done=True;why='parked';break
        if permit and (load<4500 or min(actual[support_ids])<3000 or tilt>5. or angular>.35):
            why='支撑裕度或姿态不足，停止该次跨越';break
        if clock>30 and phase not in (0,4) or tilt>6. or (phase==4 and clock>25.):
            why=f'phase {phase} 未达到稳定切换条件';break
        if phase!=next_phase:
            phase=next_phase;clock=0.;dwell=0.;air_dwell=0.
        arm+=np.clip(target-arm,-np.array([.40,.19,.25,.2])*DT,np.array([.40,.19,.25,.2])*DT)
        up=d.xmat[base].reshape(3,3)[2]
        stance-=.75*np.clip((FOOT@up[:2])/ARM,-.14,.14)
        legs+=np.clip(stance-legs,-.10*DT,.10*DT)
        cmdspeed+=np.clip(desired-cmdspeed,-.25*DT,.18*DT)
        d.ctrl[:8:2]=np.clip(legs,[-.3,-.3,-.81,-.81],[.8,.8,.24,.24])
        d.ctrl[16:]=arm
        # Recover lateral and heading drift without driving an imbalanced support change.
        heading=np.arctan2(d.xmat[base,3],d.xmat[base,0])
        vy=np.clip(-.5*d.qpos[1]-.45*heading,-.12,.12) if cmdspeed>.04 else 0.
        omega=np.clip(-.75*heading,-.10,.10) if cmdspeed>.04 else 0.
        vx=cmdspeed-omega*FOOT[:,1];lat=vy+omega*FOOT[:,0]
        steer=np.clip(np.arctan2(lat,np.maximum(vx,.04)),-.65,.65)
        d.ctrl[8:12]+=np.clip(steer-d.ctrl[8:12],-.4*DT,.4*DT)
        d.ctrl[1:8:2]=(vx*np.cos(d.ctrl[8:12])+lat*np.sin(d.ctrl[8:12]))/.6296
        if cmdspeed<1e-5:
            if brake is None:brake=d.qpos[wheelq].copy()
            brake_wheels(d,wheelq,brake)
        else:brake=None
        height_failure=None
        before=(three,lowest,lowest_margin,max_drift,peak,peak_vz,peak_az,peak_other)
        for k in range(10):
            mj.mj_step(m,d);load,contact_xy,nonflat,forces,points=support(w,gid,wheels,f)
            tilt=float(np.rad2deg(np.arccos(np.clip(d.xmat[base,8],-1,1))))
            peak=max(peak,tilt);vz=float(d.qvel[2]);peak_vz=max(peak_vz,abs(vz))
            peak_az=max(peak_az,abs(vz-last_v)/m.opt.timestep);last_v=vz
            peak_other=max(peak_other,float(np.max(d.sensordata[22:-2])) if len(d.sensordata)>24 else 0.)
            curr=d.sensordata[4:16].reshape(4,3)
            skew=grid.trench[2]
            if paired and permit:
                bottoms=curr[swing,2]-m.geom_size[list(wheels)[leg],0]
                highest[swing]=np.maximum(highest[swing],bottoms)
                over=np.abs(curr[swing,0]-skew*curr[swing,1]-grid.station)<grid.trench[0]/2
                if over.any():
                    spanning[leg//2]+=1
                    if max(d.sensordata[swing])>=100 or min(bottoms)<0:
                        bad+=1
                if np.any(bottoms>w.targets[leg]+.15):
                    i=int(np.argmax(bottoms-w.targets[leg]))
                    height_failure=f'{NAMES[leg+i]}轮底 {100*bottoms[i]:.2f} cm 超过保护上限 {100*(w.targets[leg][i]+.15):.2f} cm'
                    bad+=1
            if permit:
                for i in swing:
                    if previous_centers[i,0]-skew*previous_centers[i,1]<grid.station<=curr[i,0]-skew*curr[i,1] and d.sensordata[i]<100 and load>=4500:
                        crossed.add(int(i))
            previous_centers[:]=curr
            steady=tilt<4. and np.linalg.norm(d.qvel[3:6])<.10 and min(forces)>3500
            preload_ticks=preload_ticks+1 if phase==2 and steady and load>9000 else 0
            land_ticks=land_ticks+1 if phase==5 and steady and abs(cmdspeed)<.02 and all(i in crossed for i in swing) else 0
            weak=np.flatnonzero(forces<2500)
            if len(weak):
                three+=1
                ok=all(i in swing for i in weak) and permit and load>=4500 and tilt<=5. and nonflat<100. and min(forces[support_ids])>=3000 and np.linalg.norm(d.qvel[3:6])<=.35
                if ok:
                    pts=np.vstack([points[support_ids],contact_xy])
                    sm=margin(pts,d.sensordata[16:18]);lowest_margin=min(lowest_margin,sm);ok=sm>.04
                    max_drift=max(max_drift,float(np.linalg.norm(contact_xy-contact_at_permit)))
                bad+=not ok;lowest=min(lowest,load)
                released.update(int(i) for i in swing if d.sensordata[i]<100)
            if bad or peak>5. or peak_vz>.35 or peak_az>3.5 or peak_other>=1000 or (permit and (load<4500 or nonflat>=100 or min(forces[support_ids])<3000 or
                                   tilt>5. or np.linalg.norm(d.qvel[3:6])>.35)):
                failure=dict(t=float(t-DT+(k+1)*m.opt.timestep),phase=phase,leg=leg,
                             loads_kN=(forces/1000).tolist(),bucket_kN=float(load/1000),tilt_deg=tilt)
                if height_failure:failure['trigger']=height_failure
                break
        if failure:
            three,lowest,lowest_margin,max_drift,peak,peak_vz,peak_az,peak_other=before
            why='下一控制周期超出轮底高度、支撑或姿态限制，仿真已停在上一有效状态' if paired else '下一控制周期超过支撑或姿态限制'
            if height_failure:
                why=f"{failure['t']:.3f} s · {height_failure}，停在上一有效状态"
            break
        mj.mj_copyData(scene.d,m,d)
        scene.applied_residual=active_residual
        committed+=10;executed_bad+=int(bad)
        if record:hist.append((t,phase,d.qpos.copy(),d.ctrl.copy(),forces.copy()/1000,tilt,load/1000,leg,permit))
        yield t,phase,leg,load,forces,cmdspeed
    valid=bool(done and bad==0 and peak<=5. and three>0 and released==confirmed and len(confirmed)==len(seq)*(2 if paired else 1) and peak_other<1000 and peak_vz<=.35 and peak_az<=3.5)
    r=dict(ok=valid,parked=done,reason=why,seconds=committed*m.opt.timestep,x=float(scene.d.qpos[0]),events=[v[2] for v in seq],lifted=sorted(released),
           landed=sorted(confirmed),crossed_unloaded=sorted(crossed),unsupported_ticks=executed_bad,rejected_unsafe_ticks=int(bad),committed_substeps=committed,three_wheel_ticks=int(three),min_bucket_kN=None if three==0 else lowest/1000,
           min_margin_m=None if not np.isfinite(lowest_margin) else lowest_margin,peak_tilt=peak,peak_vz=peak_vz,peak_az=peak_az,
           failure=failure,max_contact_migration_m=max_drift,other_contact_N=peak_other)
    if paired:
        r.update(peak_sole_m=highest.tolist(),swing_targets_m=[w.targets[i].tolist() for i in (0,2)],over_trench_substeps=spanning)
        r['ok']=valid and all(spanning)
    keys=('t','phase','qpos','control','wheel_kN','tilt_deg','bucket_kN','leg','permit')
    return r,({k:np.asarray(v) for k,v in zip(keys,zip(*hist))} if record else None)


def run(grid, **kwargs):
    stream=crossing(grid,**kwargs)
    while True:
        try:next(stream)
        except StopIteration as end:return end.value


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--width',type=float,default=.48);ap.add_argument('--depth',type=float,default=.72)
    ap.add_argument('--skew',type=float,default=.77);ap.add_argument('--side',type=int,default=0);ap.add_argument('--out',type=Path)
    args=ap.parse_args();g=survey(args.width,args.depth,args.skew,args.side);r,t=run(g,record=bool(args.out))
    print(json.dumps(r,ensure_ascii=False))
    if args.out:
        args.out.mkdir(parents=True,exist_ok=True);(args.out/'case.json').write_text(json.dumps(dict(width=args.width,depth=args.depth,skew=args.skew,side=args.side)));(args.out/'report.json').write_text(json.dumps(r,ensure_ascii=False,indent=2))
        np.savez_compressed(args.out/'replay.npz',z=g.z,origin=g.origin,res=g.res,**t)
