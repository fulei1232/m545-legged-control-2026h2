"""Contact-gated crossing of an oblique trench. All lift permits depend on measured physics."""
from copy import copy
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from bucket_platform import MODEL,ARM0,QREST,ARM,FOOT,DT,World,mj,brake_wheels
from map_graph import Raster

PHASES=('四轮驶向沟缘','选择实地并放斗','铲斗预载','单轮抬起','三轮与铲斗支撑通行','落轮并恢复承载','铲斗卸载','四轮停车')
NAMES=('左前','右前','左后','右后')


def survey(width=.48,depth=.72,skew=.77,side=0,station=7.,length=13.):
    step=.10;xs=np.arange(-8.,max(24.,length+10)+.01,step);ys=np.arange(-11.,11.01,step)
    x,y=np.meshgrid(xs,ys)
    cut=np.clip((width/2+.10-abs(x-station-skew*y))/.10,0,1)
    if side:cut*=np.clip((side*y-.65)/.18,0,1)
    grid=Raster(-depth*cut,[xs[0],ys[0]],step)
    grid.trench=(width,depth,skew,side)
    grid.station=station;grid.length=length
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
        ET.SubElement(bank,'geom',name=f'bank{sign}',type='box',pos=f'{bx} {by} {-depth/2}',
                      quat=f'{np.cos(yaw/2)} 0 0 {np.sin(yaw/2)}',size=f'25 35 {depth/2}',conaffinity='2')
    if side:
        ET.SubElement(bank,'geom',name='uncut',type='box',pos=f'5 {-side*(20.-.70)} {-depth/2}',
                      size=f'24 20 {depth/2}',conaffinity='2')
    m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    return World(grid,m,np.zeros_like(grid.z),spawn=(0,0,0,0),rest=QREST)


def events(grid,w):
    station=np.arange(0.,grid.length+.51,.05)
    xy=w.wx[None,:,:2]+np.stack([station,station*0],-1)[:,None]
    risk=grid.at(grid.z,xy)<-.09
    seq=[]
    for leg in range(4):
        switches=np.diff(np.r_[False,risk[:,leg],False].astype(int))
        for first,end in zip(np.flatnonzero(switches==1),np.flatnonzero(switches==-1)):
            seq.append((float(station[first]),float(station[end-1]),leg))
    seq.sort()
    if any(b-a>1.5 for a,b,_ in seq) or any(s[1]+.8>n[0] for s,n in zip(seq,seq[1:])):
        raise ValueError('当前进沟方向无法安排逐轮承载，需换入沟角度或绕行')
    return seq


def patch(grid,xy):
    a=np.linspace(-.85,.85,7);x,y=np.meshgrid(a,a)
    points=xy+np.stack([x,y],-1)
    if hasattr(grid,'source'):
        source,rot,origin=grid.source
        h=source.at(source.z,points@rot+origin)
    else:h=grid.at(grid.z,points)
    return np.isfinite(h).all() and np.ptp(h)<.04 and h.min()>-.04


def plant_point(grid,w,leg,cross_length,angles):
    pos=w.d.qpos[:2];front=leg<2;side=1 if leg%2==0 else -1
    for angle in angles:
        yaw=side*(angle if front else np.pi-angle)
        for radius in ((5.1,4.5,5.6,4.) if front else (3.4,3.9,3.,4.4)):
            xy=pos+radius*np.array([np.cos(yaw),np.sin(yaw)])
            if np.linalg.norm(xy-pos-[cross_length,0])<5.9 and patch(grid,xy):return xy,yaw
    raise ValueError('铲斗可达范围内无足够大的实地')


def arm_target(w,fk,arm,gid,dofs,point,local=None):
    fk.qpos[:]=w.d.qpos;fk.qpos[w.armq]=arm
    jac=np.zeros((3,w.m.nv))
    for _ in range(4):
        mj.mj_kinematics(w.m,fk);mj.mj_comPos(w.m,fk)
        rot=fk.geom_xmat[gid].reshape(3,3)
        corner=fk.geom_xpos[gid]+rot@(-np.sign(rot[2])*w.m.geom_size[gid]*[1,0,1] if local is None else local)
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
        if part!=gid and part not in wheels:continue
        mj.mj_contactForce(w.m,d,j,f)
        vertical=(c.frame.reshape(3,3).T@f[:3])[2]*(1 if b==part else -1)
        firm=vertical>0 and abs(c.frame[2])>.85 and (a if part==b else b)!=0
        if part==gid:
            if firm:xy+=vertical*c.pos[:2];load+=vertical
            else:other+=max(vertical,0.)
        elif firm:
            i=wheels[part];forces[i]+=vertical;points[i]+=vertical*c.pos[:2]
    return load,xy/max(1.,load),other,forces,points/np.maximum(forces[:,None],1.)


def margin(points,com):
    # Contact points in angular order form the support polygon for these four supports.
    center=points.mean(0);p=points[np.argsort(np.arctan2(points[:,1]-center[1],points[:,0]-center[0]))]
    e=np.roll(p,-1,axis=0)-p;rel=com-p
    return float(np.min((e[:,0]*rel[:,1]-e[:,1]*rel[:,0])/np.maximum(1e-8,np.linalg.norm(e,axis=1))))


def crossing(grid, *, w=None,record=False, disabled_bucket=False, speed=.16,force_target=28000.,angles=(.43,.71,.18,1.05,-.25),lift=.32,pull=1.):
    if w is None:w=simulation(grid)
    # Advance a candidate command on a private MuJoCo state before publishing it to the live scene.
    scene=w;w=copy(scene);m=w.m;w.d=d=mj.MjData(m);mj.mj_copyData(d,m,scene.d)
    seq=events(grid,w);base=m.body('BASE').id;fk=mj.MjData(m)
    gid=m.body('SHOVEL').geomadr[0];dofs=[m.joint(n).dofadr[0] for n in ('J_TURN','J_BOOM','J_DIPPER')]
    wheelq=m.jnt_qposadr[m.actuator_trnid[1:8:2,0]];f=np.zeros(6)
    wheels={m.geom(n).id:i for i,n in enumerate(("LF","RF","LH","RH"))}
    load,contact_xy,_,forces,points=support(w,gid,wheels,f)
    arm=ARM0.copy();legs=QREST.copy();phase=0;idx=0;clock=0.;dwell=0.;cmdspeed=0.;brake=None
    preload_ticks=land_ticks=0;failure=None
    press=.03;load=0.;permit=False;released=set();confirmed=set()
    crossed=set();previous_centers=w.wx.copy()
    peak=peak_vz=peak_az=peak_other=0.;last_v=float(d.qvel[2])
    executed_bad=committed=0
    bad=0;three=0;lowest=np.inf;lowest_margin=np.inf;max_drift=0.;hist=[];done=False;why='timeout'
    stop=grid.length;leg=-1;xy=np.zeros(2);contact_at_permit=None;local=None;air_dwell=0.
    for tick in range(5200):
        clock+=DT;t=(tick+1)*DT
        actual=forces;centers=d.sensordata[4:16].reshape(4,3);com=d.sensordata[16:18]
        tilt=np.degrees(np.arccos(np.clip(d.xmat[base,8],-1,1)));angular=np.linalg.norm(d.qvel[3:6])
        desired=0.;target=ARM0.copy();stance=QREST.copy();next_phase=phase
        if idx<len(seq):enter,leave,leg=seq[idx]
        cross_speed=min(speed,.10) if leg>=2 else speed
        if phase==0:
            desired=.24
            if idx==len(seq):
                if d.qpos[0]>=stop:next_phase=7
            elif d.qpos[0]>=enter-.60:
                desired=0.
                xy,yaw=plant_point(grid,w,leg,leave-enter+1.2,angles)
                next_phase=1;press=.05;local=None
        elif phase==1:
            target[0]=yaw
            if abs(d.qpos[w.armq[0]]-yaw)<.05 and angular<.05:next_phase=2
        elif phase in (2,3,4,5):
            if disabled_bucket:target[0]=yaw
            else:
                # Admittance at the stationary soil patch regulates actual bucket load.
                press=np.clip(press+np.clip((force_target-load)*.000003,-.07,.10)*DT,-.09,.52)
                if local is None:point=np.r_[xy,-press]
                else:
                    lead=np.clip(cross_speed*clock-(d.qpos[0]-drive_start),0,.45) if phase==4 else 0.
                    point=np.r_[contact_at_permit-[pull*lead,0],-press]
                target=arm_target(w,fk,arm,gid,dofs,point,local)
            if phase==2:
                valid=(load>9000 and min(actual)>3500 and tilt<4. and angular<.10 and
                       margin(np.vstack([np.delete(points,leg,0),contact_xy]),com)>.04)
                dwell=dwell+DT if valid else 0.
                if dwell>=.35 and preload_ticks>=round(.35/m.opt.timestep):
                    next_phase=3;permit=True;dwell=0.;contact_at_permit=contact_xy.copy()
                    local=d.geom_xmat[gid].reshape(3,3).T@(np.r_[contact_xy,0]-d.geom_xpos[gid])
                    press=np.clip(press,.02,.25)
            elif phase in (3,4):
                stance[leg]-=lift/ARM[leg]
                if phase==3 and actual[leg]<100 and centers[leg,2]>w.wx[leg,2]+.025:
                    air_dwell+=DT
                    if air_dwell>=.15:next_phase=4;drive_start=d.qpos[0]
                elif phase==4:
                    desired=cross_speed
                    wheel_ahead=centers[leg,0]-w.wx[leg,0]
                    if wheel_ahead>leave+.14:next_phase=5
            else:
                valid=leg in crossed and min(actual)>3500 and tilt<4. and angular<.10 and abs(cmdspeed)<.02
                dwell=dwell+DT if valid else 0.
                if dwell>=.45 and land_ticks>=round(.45/m.opt.timestep):
                    confirmed.add(leg);permit=False;next_phase=6;entry_arm=arm.copy();dwell=0.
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
        if permit and (load<4500 or min(np.delete(actual,leg))<3000 or tilt>5. or angular>.35):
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
        before=(three,lowest,lowest_margin,max_drift,peak,peak_vz,peak_az,peak_other)
        for k in range(10):
            mj.mj_step(m,d);load,contact_xy,nonflat,forces,points=support(w,gid,wheels,f)
            tilt=float(np.rad2deg(np.arccos(np.clip(d.xmat[base,8],-1,1))))
            peak=max(peak,tilt);vz=float(d.qvel[2]);peak_vz=max(peak_vz,abs(vz))
            peak_az=max(peak_az,abs(vz-last_v)/m.opt.timestep);last_v=vz
            peak_other=max(peak_other,float(np.max(d.sensordata[22:-2])) if len(d.sensordata)>24 else 0.)
            curr=d.sensordata[4:16].reshape(4,3)
            skew=grid.trench[2]
            if permit and previous_centers[leg,0]-skew*previous_centers[leg,1]<grid.station<=curr[leg,0]-skew*curr[leg,1]:
                if d.sensordata[leg]<100 and load>=4500:crossed.add(leg)
            previous_centers[:]=curr
            steady=tilt<4. and np.linalg.norm(d.qvel[3:6])<.10 and min(forces)>3500
            preload_ticks=preload_ticks+1 if phase==2 and steady and load>9000 else 0
            land_ticks=land_ticks+1 if phase==5 and steady and abs(cmdspeed)<.02 and leg in crossed else 0
            weak=np.flatnonzero(forces<2500)
            if len(weak):
                three+=1
                ok=len(weak)==1 and weak[0]==leg and permit and load>=4500 and tilt<=5. and nonflat<100. and min(np.delete(forces,leg))>=3000 and np.linalg.norm(d.qvel[3:6])<=.35
                if ok:
                    pts=np.vstack([np.delete(points,leg,0),contact_xy])
                    sm=margin(pts,d.sensordata[16:18]);lowest_margin=min(lowest_margin,sm);ok=sm>.04
                    max_drift=max(max_drift,float(np.linalg.norm(contact_xy-contact_at_permit)))
                bad+=not ok;lowest=min(lowest,load)
                if d.sensordata[leg]<100:released.add(leg)
            if bad or peak>5. or peak_vz>.35 or peak_az>3.5 or peak_other>=1000 or (permit and (load<4500 or nonflat>=100 or min(np.delete(forces,leg))<3000 or
                                   tilt>5. or np.linalg.norm(d.qvel[3:6])>.35)):
                failure=dict(t=float(t-DT+(k+1)*m.opt.timestep),phase=phase,leg=leg,
                             loads_kN=(forces/1000).tolist(),bucket_kN=float(load/1000),tilt_deg=tilt)
                break
        if failure:
            three,lowest,lowest_margin,max_drift,peak,peak_vz,peak_az,peak_other=before
            why='下一控制周期预测失去有效支撑，仿真停在上一有效状态' if bad else '下一控制周期超过支撑或姿态限制'
            break
        mj.mj_copyData(scene.d,m,d)
        committed+=10;executed_bad+=int(bad)
        if record:hist.append((t,phase,d.qpos.copy(),d.ctrl.copy(),forces.copy()/1000,tilt,load/1000,leg,permit))
        yield t,phase,leg,load,forces,cmdspeed
    valid=bool(done and bad==0 and peak<=5. and three>0 and released==confirmed and len(confirmed)==len(seq) and peak_other<1000 and peak_vz<=.35 and peak_az<=3.5)
    r=dict(ok=valid,parked=done,reason=why,seconds=committed*m.opt.timestep,x=float(scene.d.qpos[0]),events=[v[2] for v in seq],lifted=sorted(released),
           landed=sorted(confirmed),crossed_unloaded=sorted(crossed),unsupported_ticks=executed_bad,rejected_unsafe_ticks=int(bad),committed_substeps=committed,three_wheel_ticks=int(three),min_bucket_kN=None if three==0 else lowest/1000,
           min_margin_m=None if not np.isfinite(lowest_margin) else lowest_margin,peak_tilt=peak,peak_vz=peak_vz,peak_az=peak_az,
           failure=failure,max_contact_migration_m=max_drift,other_contact_N=peak_other)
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
