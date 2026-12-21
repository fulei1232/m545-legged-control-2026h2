"""Read only the frozen control sequence; replay and check every wheel/ground contact."""
import csv,json,hashlib,sys
from pathlib import Path
import numpy as np
from model import *
from mujoco import rollout

def savecsv(path,labels,rows):
    with path.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(labels)
        for row in rows:w.writerow([f'{x:.10g}' for x in row])
def replay(folder, case=None, xy_tol=.025, yaw_tol_deg=.5):
    frozen=folder/'frozen.npz';digest=hashlib.sha256(frozen.read_bytes()).hexdigest()
    with np.load(frozen,allow_pickle=False) as a:ctrl=a['ctrl'];initial=a['initial'];warm=a['warm'];goal=a['goal'];clock=a['t']
    c=Case() if case is None else case;m=c.m;d=c.d
    assert np.allclose(c.initial,initial,atol=2e-9,rtol=0) and np.allclose(c.goal,goal,atol=1e-9)
    mj.mj_setState(m,d,initial,c.spec);d.qacc_warmstart[:]=warm
    sub=round(DT/PHYS);nt=len(ctrl)*sub
    assert np.isfinite(ctrl).all() and ctrl.shape==(len(clock),12) and np.allclose(clock,np.arange(len(ctrl))*DT)
    hfe=[f'J_{l}_HFE_rad' for l in LEG];steer=[f'J_{l}_STEER_rad' for l in LEG];wheel=[f'J_{l}_WHEEL_rad_s' for l in LEG]
    # Round-trip doubles exactly: small rounding of commands can change nonsmooth contact paths.
    for file,cols,v in [('four_leg_angles.csv',['time_s',*hfe],np.c_[clock,ctrl[:,:8:2]]),('chassis_commands.csv',['time_s',*hfe,*steer,*wheel],np.c_[clock,ctrl[:,:8:2],ctrl[:,8:],ctrl[:,1:8:2]])]:
        np.savetxt(folder/file,v,delimiter=',',fmt=['%.2f']+['%.17g']*(v.shape[1]-1),header=','.join(cols),comments='')
    filecmd=np.loadtxt(folder/'chassis_commands.csv',delimiter=',',skiprows=1)
    u=np.empty_like(ctrl);u[:,:8:2]=filecmd[:,1:5];u[:,8:]=filecmd[:,5:9];u[:,1:8:2]=filecmd[:,9:13]
    assert np.array_equal(u,ctrl) and np.array_equal(np.loadtxt(folder/'four_leg_angles.csv',delimiter=',',skiprows=1)[:,1:],ctrl[:,:8:2])
    observations=[];body=[];wmap={g:i for i,g in enumerate(c.wheels)}
    def record(k):
        flags=np.zeros(4,int);force=np.zeros(4);nonwheel=0;bucket=0
        for ix,contact in enumerate(d.contact):
            g1,g2=contact.geom
            if c.track not in (g1,g2):continue
            g=int(g2 if g1==c.track else g1)
            wrench=np.zeros(6);mj.mj_contactForce(m,d,ix,wrench)
            if g in wmap:
                flags[wmap[g]]+=1;force[wmap[g]]+=max(0,wrench[0])
            else:
                nonwheel+=1
                if m.body(m.geom_bodyid[g]).name=='SHOVEL':bucket+=1
        tilt=np.rad2deg(np.arccos(np.clip(d.xmat[c.base,8],-1,1)))
        observations.append([k*PHYS,*force,*flags,nonwheel,bucket,tilt,*d.sensordata])
    def pose(k):
        body.append([k*PHYS,*d.qpos[:3],*angles(d.qpos[3:7][None,:])[0],*d.qpos[c.qindex],*d.qpos[c.sindex],*d.qvel[c.windex]])
    pose(0)
    for k in range(nt):
        d.ctrl[:]=u[k//sub];mj.mj_step(m,d)
        # With implicitfast, mj_step's contact solution and kinematics refer to the interval start.
        record(k)
        if (k+1)%sub==0:pose(k+1)
    mj.mj_forward(m,d);record(nt)
    o=np.array(observations);b=np.array(body)
    savecsv(folder/'contact_200Hz.csv',['time_s',*[f'{l}_ground_normal_N' for l in LEG],*[f'{l}_ground_contacts' for l in LEG],'nonwheel_ground_contacts','bucket_ground_contacts','tilt_deg',*[f'{l}_touch_N' for l in LEG]],o)
    savecsv(folder/'body_and_joints.csv',['time_s','base_x_m','base_y_m','base_z_m','roll_rad','pitch_rad','yaw_rad',*hfe,*steer,*wheel],b)
    totals=m.body_mass.sum();delta=b[-1,1:3]-goal;dyaw=b[-1,6]-b[0,6]
    # Independent native C++ batch runner versus step-by-step replay (no controller called in replay).
    pred,_=rollout.rollout(m,mj.MjData(m),initial,control=np.repeat(ctrl,sub,axis=0),initial_warmstart=warm)
    disagreement=float(np.max(abs(pred[0,-1,1:1+m.nq]-d.qpos)))
    assert disagreement<1e-6,disagreement
    dq=(ctrl[:,:8:2]-Q0)*ARM
    assert np.min(dq)>=-.32 and np.max(dq)<=.41 and np.max(abs(np.diff(dq,axis=0)))/DT<=.32
    assert np.all((ctrl[:,:8:2]>=c.qrange[:,0]) & (ctrl[:,:8:2]<=c.qrange[:,1]))
    assert np.all((ctrl[:,8:]>=c.srange[:,0]) & (ctrl[:,8:]<=c.srange[:,1]))
    assert np.all(abs(delta)<=xy_tol) and abs(dyaw)<=np.deg2rad(yaw_tol_deg)
    assert min(o[:,1:5].min(),o[:,12:16].min())>=2500 and o[:,5:9].min()>=1 and o[:,9:11].max()==0
    assert np.linalg.norm(d.qvel[:3])<=.025 and abs(d.qvel[5])<=.015
    assert hashlib.sha256(frozen.read_bytes()).hexdigest()==digest
    res=dict(duration_s=nt*PHYS,command_dt_s=DT,command_rows=len(u),physics_dt_s=PHYS,physics_steps=nt,contact_samples=nt+1,
        start_xy_m=b[0,1:3].tolist(),goal_xy_m=goal.tolist(),end_xy_m=b[-1,1:3].tolist(),terminal_error_xy_m=float(np.linalg.norm(delta)),terminal_yaw_error_deg=float(np.rad2deg(dyaw)),
        end_linear_speed_m_s=float(np.linalg.norm(d.qvel[:3])),end_yaw_rate_rad_s=float(d.qvel[5]),
        min_normal_per_wheel_N=o[:,1:5].min(axis=0).tolist(),missing_wheel_samples=int(np.any(o[:,5:9]==0,axis=1).sum()),below_2500N_samples=int(np.any(o[:,1:5]<2500,axis=1).sum()),nonwheel_contact_samples=int(np.count_nonzero(o[:,9])),shovel_contact_samples=int(np.count_nonzero(o[:,10])),
        max_tilt_deg=float(max(o[:,11])),rms_tilt_deg=float(np.sqrt(np.mean(o[:-1,11]**2))),
        max_rigid_state_disagreement=disagreement,cmd_sha256=hashlib.sha256((folder/'chassis_commands.csv').read_bytes()).hexdigest(),frozen_sha256=digest,model_sha256=hashlib.sha256((ROOT/'m545.xml').read_bytes()).hexdigest(),mujoco_version=mj.__version__,mass_kg=totals)
    (folder/'replay.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
if __name__=='__main__':replay(Path(sys.argv[1]))
