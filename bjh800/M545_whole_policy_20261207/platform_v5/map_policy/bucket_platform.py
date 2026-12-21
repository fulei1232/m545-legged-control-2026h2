"""Closed-loop M545 bucket-assisted climb over a vertical ledge in MuJoCo."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from run_map import ARM, ARM0, DT, FOOT, MODEL, QREST, World, mj, np
from skill import brake_wheels

EDGE = 4.
PHASES = ('接近台缘', '铲斗支撑台面', '前轮登台', '前轮承载，向前行驶',
          '回转工作装置', '铲斗支撑下方地面，后轮登台', '收回工作装置', '台上停车')


def platform_world(height):
    if not 0 < height <= 1.5:
        raise ValueError('台高需在 (0, 1.5] 米的仿真范围内')
    xml = ET.parse(MODEL).getroot()
    ET.SubElement(xml.find('worldbody'), 'geom', name='platform', type='box',
                  pos=f'{EDGE+6} 0 {height/2}', size=f'6 5 {height/2}', conaffinity='2')
    model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'))
    return World(None, model, np.zeros((97, 161)), spawn=(0,0,0,0), rest=QREST)


def bucket_ik(w, fk, arm, geom, dofs, target):
    fk.qpos[:] = w.d.qpos
    fk.qpos[w.armq] = arm
    jac = np.zeros((3,w.m.nv))
    for _ in range(5):
        mj.mj_kinematics(w.m, fk)
        mj.mj_comPos(w.m, fk)
        rotation = fk.geom_xmat[geom].reshape(3,3)
        bottom = fk.geom_xpos[geom] + rotation @ (-np.sign(rotation[2])*w.m.geom_size[geom]*[1,0,1])
        mj.mj_jac(w.m, fk, jac, None, bottom, w.m.geom_bodyid[geom])
        j = jac[[0,2]][:,dofs]
        change = j.T @ np.linalg.solve(j@j.T + np.eye(2)*.025, target-bottom[[0,2]])
        fk.qpos[w.armq[1:3]] = np.clip(fk.qpos[w.armq[1:3]]+np.clip(change,-.20,.20),
                                        [-1.33,.59],[.43,2.77])
    return fk.qpos[w.armq].copy()


def run(height, assist=True):
    high_ledge = height > .55
    w = platform_world(height)
    m,d = w.m,w.d
    fk = mj.MjData(m)
    arm, legs = ARM0.copy(), QREST.copy()
    wheels = [m.geom(name).id for name in ('LF','RF','LH','RH')]
    shovel = m.body('SHOVEL').geomadr[0]
    deck, floor = m.geom('platform').id, m.geom('track').id
    dofs = [m.joint(name).dofadr[0] for name in ('J_BOOM','J_DIPPER')]
    wheelq = m.jnt_qposadr[m.actuator_trnid[1:8:2,0]]
    arm_rate = np.array([.47,.29,.45,.28])
    stage, clock, anchor = 0, 0., 0.
    brake_ref = None
    trace = {key:[] for key in ('t','phase','qpos','control','wheel_kN','on_deck','tilt_deg',
                                'bucket_deck_kN','bucket_floor_kN','other_contact_kN','speed_m_s')}
    wrench = np.zeros(6)
    for tick in range(1600):
        clock += DT
        front, rear = d.sensordata[4:16].reshape(2,2,3)[:,:,0].min(axis=1)
        target, stance, speed = ARM0.copy(), QREST.copy(), 0.
        if stage in (2,3,4,5):
            stance[:2] -= .48*height/ARM[:2]
            stance[2:] += .52*height/ARM[2:]
        if stage == 0:
            speed = .38
            if front >= EDGE-.83:
                stage, clock = 1, 0.
                anchor = EDGE+.58 if high_ledge else d.qpos[0]+4.2
        elif stage in (1,2):
            if high_ledge:
                stance[2:] = QREST[2:]+.21*height/ARM[2:]
                lift, press = .93, .63
                pull = 1.4*min(max(clock-.5,0)*.24,1.)
            else:
                lift, press = .8, .5
                pull = .8*min(max(clock-1,0)*.20,1.)
            if assist:
                foot_x = anchor-pull if stage==2 else anchor
                target = bucket_ik(w,fk,arm,shovel,dofs,np.array([foot_x,height-press]))
            stance[:2] = QREST[:2]-lift*(height+.06)/ARM[:2]
            if stage==1 and clock>4:
                stage,clock=2,0.
            if stage==2:
                speed=.65 if high_ledge else .52
                if front>EDGE+(.65 if high_ledge else .22):
                    stage,clock=3,0.
        elif stage == 3:
            pause, drive = (.1,.44) if high_ledge else (2.,.37)
            speed = drive if clock>pause else 0.
            if rear >= EDGE-.82:
                stage,clock=4,0.
        elif stage == 4:
            target[0] = 3.14 if assist else 0.
            if clock>7:
                stage,clock,anchor=5,0.,d.qpos[0]-(3.1 if high_ledge else 3.65)
        elif stage == 5:
            if high_ledge:
                # Raise the chassis from the front deck before retracting the rear wheel legs.
                stance[:2] += .65*height/ARM[:2]*np.clip((clock-.8)/2,0,1)
                push_scale, press, wait, lift = 1.64, .84, 3.12, .7
            else:
                push_scale, press, wait, lift = 1.1, .55, 1.8, .52
            if assist:
                push = push_scale*min(max(clock-4,0)*.30,1.3)
                target = bucket_ik(w,fk,arm,shovel,dofs,np.array([anchor-push,-press]))
                target[0] = 3.14
            if clock>wait:
                stance[2:] = QREST[2:]-(lift*height+.04)/ARM[2:]
            if clock>4:
                speed=.78 if high_ledge else .58
            if rear>EDGE+(.77 if high_ledge else .22):
                stage,clock=6,0.
        elif stage == 6:
            pause, drive = (.1,.42) if high_ledge else (3.,.35)
            if clock>pause:
                speed=drive
            if rear>EDGE+.86:
                stage,clock=7,0.
        elif clock>2 and max(trace['speed_m_s'][-20:])<.04 and abs(d.qvel[m.joint('J_TURN').dofadr[0]])<.025:
            break
        arm += np.clip(target-arm,-arm_rate*DT,arm_rate*DT)
        up = d.xmat[m.body('BASE').id].reshape(3,3)[2]
        stance -= (1.51 if high_ledge else 1.)*np.clip((FOOT@up[:2])/ARM,-.3,.3)
        legs += np.clip(stance-legs,-.26*DT,.26*DT)
        d.ctrl[:8:2] = np.clip(legs,[-.30,-.30,-.81,-.81],[.8,.8,.24,.24])
        d.ctrl[1:8:2] = speed/.6296
        d.ctrl[16:20] = arm
        if speed==0:
            if brake_ref is None:
                brake_ref=d.qpos[wheelq].copy()
            brake_wheels(d,wheelq,brake_ref)
        else:
            brake_ref=None
        mj.mj_step(m,d,nstep=10)
        forces={deck:0.,floor:0.}
        on_deck=np.zeros(4,dtype=bool)
        other=0.
        for index in range(d.ncon):
            contact=d.contact[index]
            first,second=contact.geom1,contact.geom2
            if first not in forces and second not in forces:
                continue
            surface,part=(first,second) if first in forces else (second,first)
            mj.mj_contactForce(m,d,index,wrench)
            vertical=(contact.frame.reshape(3,3).T@wrench[:3])[2]*(1 if second==part else -1)
            if part==shovel:
                forces[surface]+=vertical
            elif part in wheels:
                if surface==deck and vertical>100 and abs(contact.pos[2]-height)<.05:
                    on_deck[wheels.index(part)]=True
            else:
                other+=max(0.,wrench[0])
        tilt=float(np.degrees(np.arccos(np.clip(d.xmat[m.body('BASE').id,8],-1,1))))
        row=((tick+1)*DT,stage,d.qpos.copy(),d.ctrl.copy(),d.sensordata[:4].copy()/1000,
             on_deck,tilt,forces[deck]/1000,forces[floor]/1000,other/1000,np.linalg.norm(d.qvel[:3]))
        for key,value in zip(trace,row):
            trace[key].append(value)
    trace={key:np.asarray(values) for key,values in trace.items()}
    tail=slice(-20,None)
    parked=bool(stage==7 and np.all(trace['on_deck'][tail]) and trace['wheel_kN'][tail].min()>2.5
                and max(trace['speed_m_s'][tail])<.05
                and np.abs(trace['bucket_deck_kN'][tail]).max()<.1
                and np.abs(trace['bucket_floor_kN'][tail]).max()<.1)
    summary=dict(height_m=height,bucket_enabled=assist,parked_on_deck=parked,
                 phase=PHASES[stage],time_s=float(trace['t'][-1]),peak_tilt_deg=float(max(trace['tilt_deg'])),
                 max_other_contact_kN=float(max(trace['other_contact_kN'])),
                 peak_bucket_deck_kN=float(max(trace['bucket_deck_kN'])),
                 peak_bucket_floor_kN=float(max(trace['bucket_floor_kN'])),
                 deck_support_s=float((trace['bucket_deck_kN']>2.5).sum()*DT),
                 floor_support_s=float((trace['bucket_floor_kN']>2.5).sum()*DT),
                 final_wheel_kN=trace['wheel_kN'][-1].tolist())
    return summary,trace


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--height',type=float,default=.55)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    result,trace=run(args.height)
    control,_=run(args.height,assist=False)
    (args.out/'report.json').write_text(json.dumps([result,control],ensure_ascii=False,indent=2))
    np.savez_compressed(args.out/'replay.npz',height=args.height,**trace)
    if args.height in (.55,1.):
        assert result['parked_on_deck'] and not control['parked_on_deck']
        assert min(result['deck_support_s'],result['floor_support_s'])>1.
    print(json.dumps([result,control],ensure_ascii=False))
