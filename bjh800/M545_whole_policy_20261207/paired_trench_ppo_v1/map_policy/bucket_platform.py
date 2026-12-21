"""Closed-loop M545 bucket-assisted climb over a vertical ledge in MuJoCo."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from run_map import ARM, ARM0, DT, FOOT, MODEL, QREST, World, mj, np
from skill import brake_wheels
from bucket_contact import configure,sole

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
        bottom = sole(w,fk)
        mj.mj_jac(w.m, fk, jac, None, bottom, w.m.geom_bodyid[geom])
        j = jac[[0,2]][:,dofs]
        change = j.T @ np.linalg.solve(j@j.T + np.eye(2)*.025, target-bottom[[0,2]])
        fk.qpos[w.armq[1:3]] = np.clip(fk.qpos[w.armq[1:3]]+np.clip(change,-.20,.20),
                                        [-1.33,.59],[.43,2.77])
    return fk.qpos[w.armq].copy()


def run(height, assist=True):
    from platform_skill import execute
    if not 0 < height <= 1.5:
        raise ValueError('台高需在 (0, 1.5] 米的仿真范围内')
    case=dict(family='vertical',height=height,edge=EDGE,width=10.,skew=0.,lip=.5,offset=0.)
    result,trace=execute(case,5 if assist else 0,record=True)
    # Preserve the historical eight-phase replay format for this entry point.
    phase_map=np.array([0,1,2,3,3,4,5,5,6,7])
    trace['phase']=phase_map[trace['phase']]
    stage=int(trace['phase'][-1])
    parked=result['parked']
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
    print(json.dumps([result,control],ensure_ascii=False))
