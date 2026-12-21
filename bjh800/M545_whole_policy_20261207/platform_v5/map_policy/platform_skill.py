"""Sensor-triggered, load-transfer climbing primitives. The trained selector sees the elevation raster."""
import numpy as np
from bucket_platform import ARM, ARM0, FOOT, QREST, DT, mj, bucket_ik, brake_wheels, platform_world
from platform_shape import world, elevation, observe

# Drive and joint rate scales, two preloads, transfer dwell, entry rate, preload dwell and approach speed.
OPTIONS = (
    (0.,1.,0.,0.,0.,1.,0.,.3),
    (.323,.326,.600,.801,2.986,.533,4.465,.675),
    (.299,.389,.605,.853,3.442,.573,5.895,.623),
    (.406,.370,.715,.897,3.960,.421,5.101,.522),
    (.401,.354,.613,.967,2.816,.558,4.603,.610),
    (.314,.400,.686,.953,3.578,.408,5.754,.640),
    (.430,.46,.48,.64,2.8,.42,4.8,.59),
    (.42,.45,.83,.92,3.8,.49,6.1,.63),
)
# Three additional profiles lower the rear wheels toward the deck as its edge passes the axle.
SOFT_LANDING = {8:(1,1.20,.38,.15),9:(3,1.20,.38,.15),10:(2,.55,.20,.18)}
OPTIONS += tuple(OPTIONS[base] for base,*_ in SOFT_LANDING.values())



def execute(case, action, *, baseline_box=False, record=False):
    obs=observe(*elevation(case))
    height,edge,crest=obs[:3]
    w=platform_world(height) if baseline_box else world(case)
    m,d=w.m,w.d;fk=mj.MjData(m)
    wheels=[m.geom(n).id for n in ('LF','RF','LH','RH')]
    deck={i for i in range(m.ngeom) if (m.geom(i).name or '').startswith('platform')}
    floor=m.geom('track').id
    shovel=m.body('SHOVEL').geomadr[0];shovel_sensor=m.sensor('SHOVEL_body_load').adr[0]
    base=m.body('BASE').id
    dofs=[m.joint(n).dofadr[0] for n in ('J_BOOM','J_DIPPER')]
    wheelq=m.jnt_qposadr[m.actuator_trnid[1:8:2,0]]
    drive_scale,slew,front_press,back_press,transfer,entry_slew,preload_time,advance=OPTIONS[action]
    front_press*=np.clip(.40+.60*height,.45,1.12)
    back_press*=np.clip(.52+.48*height,.50,1.10)
    arm=ARM0.copy();legs=QREST.copy();speed=0.;stage=0;clock=0.;time=0.
    landed=np.zeros(4,dtype=bool);anchor=0.;start_tip=np.zeros(2);brake=None;hold=0
    last_zspeed=float(d.qvel[2]);peak_vz=peak_az=peak_tilt=other=0.;unsupported=0
    peak_force=0.;work=0.;ticks=0
    done=False;reason='timeout';hist=[];wheel_air=0
    last_x=float(d.qpos[0]);stalled=0.
    wrench=np.zeros(6)
    for tick in range(3200):
        time=(tick+1)*DT;clock+=DT
        wheel_x=d.sensordata[4:16].reshape(4,3)[:,0]
        front,rear=wheel_x.reshape(2,2).min(1)
        target=ARM0.copy();stance=QREST.copy();desired=0.
        if not action:
            desired=.30 if rear<crest+.90 else 0.
            stage=0 if desired else 9
            slew=1.
        else:
            if 2<=stage<=8:
                stance[:2]-=.48*height/ARM[:2];stance[2:]+=.52*height/ARM[2:]
            if stage==0:
                desired=.38
                if front>=edge-.83:
                    stage=1;clock=0.;anchor=crest+.58
            elif stage in (1,2):
                desired=(advance if front<crest-.15 else .17) if stage==2 else 0.
                stance[2:]=QREST[2:]+.21*height/ARM[2:]
                stance[:2]=QREST[:2]-.93*(height+.06)/ARM[:2]
                pull=1.4*np.clip((clock-.5)*.24,0,1) if stage==2 else 0.
                target=bucket_ik(w,fk,arm,shovel,dofs,np.array([anchor-pull,height-front_press]))
                if stage==2 and front>crest-.15:
                    fraction=np.clip((front-crest+.15)/.65,0,1)
                    stance[:2]+=fraction*.43*height/ARM[:2]
                if stage==1 and clock>preload_time and d.sensordata[shovel_sensor]>6500:
                    stage=2;clock=0.
                elif stage==2 and front>crest+.38:
                    stage=3;clock=0.;entry_arm=arm.copy()
            elif stage in (3,8):
                back=stage==8
                if back:
                    stance[:2]+=.65*height/ARM[:2]
                blend=np.clip(clock/transfer,0,1)
                blend=blend*blend*(3-2*blend)
                if back:
                    stance=(1-blend)*stance+blend*QREST
                # Relieve the commanded penetration in world space before folding the arm.
                target=entry_arm.copy()
                target[1]=max(-1.33,entry_arm[1]-.11*clock)
                desired=.25*drive_scale
                axle=landed[2:] if back else landed[:2]
                if blend>=1 and axle.all() and d.sensordata[shovel_sensor]<2500 and abs(d.qvel[2])<.11:
                    hold+=1
                else:
                    hold=0
                if hold>=4:
                    stage=9 if back else 4;clock=0.;hold=0
            elif stage==4:
                desired=.44*drive_scale
                if rear>=edge-.82:
                    stage=5;clock=0.
            elif stage==5:
                target[0]=3.14
                if abs(d.qpos[w.armq[0]]-3.14)<.08:
                    stage=6;clock=0.;anchor=d.qpos[0]-3.10
            elif stage in (6,7):
                back_time=clock if stage==6 else 12.
                stance[:2]+=.80*height/ARM[:2]*np.clip((back_time-.8)/2,0,1)
                push=1.64*np.clip(clock*.30*drive_scale,0,1.3) if stage==7 else 0.
                target=bucket_ik(w,fk,arm,shovel,dofs,np.array([anchor-push,-back_press]))
                target[0]=3.14
                if stage==7 or (clock>3.12/slew and d.sensordata[shovel_sensor]>7000):
                    stance[2:]=QREST[2:]-(.70*height+.04)/ARM[2:]
                if stage==6 and clock>4.2/slew and d.sensordata[shovel_sensor]>6500:
                    stage=7;clock=0.
                elif stage==7:
                    desired=.78*drive_scale
                    if action in SOFT_LANDING:
                        _,gain,lead,approach_speed=SOFT_LANDING[action]
                        fraction=np.clip((rear-crest+lead)/.65,0,1)
                        stance[2:]+=gain*min(height,.8)*fraction/ARM[2:]
                        if fraction>.01:desired=approach_speed
                    if rear>crest+.65:
                        stage=8;clock=0.;entry_arm=arm.copy()
            elif stage==9:
                # Fold under a fixed slew angle before bringing the turret back across the vehicle.
                if abs(d.qpos[w.armq[1]]-ARM0[1])>.22 or abs(d.qpos[w.armq[2]]-ARM0[2])>.15:
                    target[0]=arm[0]
                desired=.30*drive_scale if rear<crest+.9 else 0.
        up=d.xmat[base].reshape(3,3)[2]
        stance-=1.51*np.clip((FOOT@up[:2])/ARM,-.30,.30)
        arm_slew = entry_slew if stage<=2 else slew
        arm+=np.clip(target-arm,-np.array([.47,.29,.45,.28])*arm_slew*DT,np.array([.47,.29,.45,.28])*arm_slew*DT)
        legs+=np.clip(stance-legs,-.26*arm_slew*DT,.26*arm_slew*DT)
        speed=desired if stage<=2 else speed+np.clip(desired-speed,-.22*DT,.22*DT)
        d.ctrl[:8:2]=np.clip(legs,[-.30,-.30,-.81,-.81],[.8,.8,.24,.24]);d.ctrl[16:20]=arm
        d.ctrl[1:8:2]=speed/.6296
        if abs(speed)<1e-5:
            if brake is None:brake=d.qpos[wheelq].copy()
            brake_wheels(d,wheelq,brake)
        else:brake=None
        frame_az=0.
        for _ in range(10):
            mj.mj_step(m,d)
            vz=float(d.qvel[2])
            acceleration=(vz-last_zspeed)/m.opt.timestep
            last_zspeed=vz
            peak_vz=max(peak_vz,abs(vz));peak_az=max(peak_az,abs(acceleration))
            if abs(acceleration)>abs(frame_az):frame_az=acceleration
            if max(d.sensordata[:4])<100:
                wheel_air+=1
                support=0.
                for k in range(d.ncon):
                    ct=d.contact[k]
                    if shovel in (ct.geom1,ct.geom2):
                        mj.mj_contactForce(m,d,k,wrench)
                        support+=(ct.frame.reshape(3,3).T@wrench[:3])[2]*(1 if ct.geom2==shovel else -1)
                unsupported+=int(support<100.)
        landed[:]=False; deck_f=ground_f=other_f=0.
        for j in range(d.ncon):
            con=d.contact[j];a,b=con.geom1,con.geom2
            if a!=floor and a not in deck and b!=floor and b not in deck:continue
            surface,part=(a,b) if a==floor or a in deck else (b,a)
            mj.mj_contactForce(m,d,j,wrench)
            vertical=(con.frame.reshape(3,3).T@wrench[:3])[2]*(1 if b==part else -1)
            if part==shovel:
                if surface in deck:deck_f+=vertical/1000
                else:ground_f+=vertical/1000
            elif part in wheels:
                if surface in deck and vertical>100 and abs(con.pos[2]-height)<.05:landed[wheels.index(part)]=True
            else:other_f+=wrench[0]/1000
        tilt=float(np.rad2deg(np.arccos(np.clip(d.xmat[base,8],-1,1))))
        vz=float(d.qvel[2]);az=frame_az
        peak_vz=max(peak_vz,abs(vz));peak_az=max(peak_az,abs(az));peak_tilt=max(peak_tilt,tilt)
        peak_force=max(peak_force,deck_f,ground_f);other=max(other,other_f)
        work+=float(np.maximum(0,d.actuator_force*d.actuator_velocity).sum())*DT/1000
        if record:hist.append((time,stage,d.qpos.copy(),d.ctrl.copy(),d.sensordata[:4].copy()/1000,landed.copy(),tilt,deck_f,ground_f,other_f,np.linalg.norm(d.qvel[:3]),vz,az))
        if stage==9 and desired==0 and landed.all() and min(d.sensordata[:4])>2500 and max(deck_f,ground_f)<.1 and np.linalg.norm(d.qvel[:3])<.03 and np.linalg.norm(d.qvel[3:6])<.025 and np.max(np.abs(d.qpos[w.armq]-ARM0))<.18:
            ticks+=1
            if ticks>=20:done=True;reason='parked';break
        else:ticks=0
        if abs(d.qpos[0]-last_x)>.12:last_x=float(d.qpos[0]);stalled=0.
        else:stalled+=DT
        if tilt>24 or (stalled>15 and desired>.12) or clock>48:
            reason='tilt' if tilt>24 else 'stalled';break
    stable=done and peak_vz<=.35 and peak_az<=3.5 and unsupported==0 and wheel_air==0 and other<1 and peak_tilt<8
    result=dict(parked=bool(done),stable=bool(stable),why=reason,stage=stage,peak_vz=peak_vz,peak_az=peak_az,
                peak_tilt=peak_tilt,wheel_air_ticks=wheel_air,air_ticks=unsupported,other_kN=other,peak_bucket_kN=peak_force,
                seconds=time,work_kJ=work,progress=float(d.qpos[0]),action=action)
    keys=('t','phase','qpos','control','wheel_kN','on_deck','tilt_deg','bucket_deck_kN','bucket_floor_kN','other_contact_kN','speed_m_s','vz','az')
    trace={k:np.asarray(v) for k,v in zip(keys,zip(*hist))} if record else None
    return result,trace
