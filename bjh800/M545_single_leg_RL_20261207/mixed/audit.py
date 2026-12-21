import json,time,sys
from plan import *
from skill import simulated,check_score
from mixed import site_case
from dataclasses import astuple as astuple_ground

def audit(seed,folder=ROOT):
    folder.mkdir(exist_ok=True,parents=True)
    w=World(site_case(seed));m=w.m
    with np.load(ROOT/'policy.npz') as f:weights=dict(f)
    times=[]
    for _ in range(205):
        start=time.perf_counter_ns();a,t,xy,nom=plan(w.g,w.xy,w.wx,weights);times.append((time.perf_counter_ns()-start)/1e6)
    mode,z=unpack(a);_,nominal,u,st,ld=simulated(w,mode,z);assert np.array_equal(nom,nominal)
    score,info=check_score(w,mode,st,ld)
    d=mj.MjData(m);mj.mj_setState(m,d,w.initial,w.spec);mj.mj_forward(m,d);d.qacc_warmstart[:]=w.warm
    wheel_ids={m.geom(leg).id:i for i,leg in enumerate(LEG)}
    ground=m.geom('track').id;forces=np.zeros((len(st),4));collision=set()
    out=np.zeros(6)
    for i,ctrl in enumerate(np.repeat(u,10,axis=0)):
        d.ctrl[:]=ctrl;mj.mj_step(m,d)
        for j,c in enumerate(d.contact):
            geom1,geom2=c.geom
            if ground not in (geom1,geom2):continue
            other=geom1 if geom2==ground else geom2
            mj.mj_contactForce(m,d,j,out)
            if other in wheel_ids:forces[i,wheel_ids[other]]+=out[0]
            elif out[0]>1:collision.add(m.body(m.geom_bodyid[other]).name)
    # Sum point-contact normal forces independently of the policy's touch sensors.
    assert np.allclose(forces,ld[:,:4],atol=1),np.max(abs(forces-ld[:,:4]))
    assert bool(collision)==bool(info['body_contact_steps'])
    assert np.max(abs(st[-1,1:1+m.nq]-d.qpos))<1e-6
    idx=mode%2
    xyz=ld[:,4:16].reshape(-1,4,3);wheel=xyz[:,idx]
    cross=np.flatnonzero(abs(wheel[:,0]-w.g.x)<w.g.width/2)
    unloaded=forces[:,idx]<80
    facts=dict(seed=seed,action=a,mode=mode,terrain={**dict(zip(Ground.__dataclass_fields__,astuple_ground(w.g))), 'kind':w.g.kind,'variation':w.g.v.tolist()},solver_ms_median=float(np.median(times[5:])),solver_ms_p95=float(np.percentile(times[5:],95)),contacts=sorted(collision),**info)
    if mode<2 and info["air"]:
        mid=cross[len(cross)//2];left=np.flatnonzero(~unloaded[:mid])[-1]+1;right=mid+np.flatnonzero(~unloaded[mid:])[0]
        assert left<=cross[0] and right>cross[-1]
        facts.update(liftoff_s=float(left*PHYS),touchdown_s=float(right*PHYS),airtime_s=float((right-left)*PHYS),lift_x=float(wheel[left,0]),land_x=float(wheel[right,0]))
    save_plan(folder/'example_plan.csv',t,xy,nom)
    q=np.vstack((w.initial[None,1:1+m.nq],st[9::10,1:1+m.nq]))
    np.savez_compressed(folder/'example_replay.npz',q=q,forces=forces[::10],xy=xy,planned=nom,actual_controls=u,angles=q[:,w.lq],arm=q[:,w.armq],t=t,seed=seed,mode=mode)
    np.savetxt(folder/'example_actual.csv',np.c_[t,q[:-1,:3],np.rad2deg(q[:-1,w.lq]),forces[::10]/1000,np.rad2deg(q[:-1,w.armq[:3]]),q[:-1,w.armq[3]],np.rad2deg(q[:-1,[m.joint('J_'+k+'_HAA').qposadr[0] for k in LEG]]),np.rad2deg(q[:-1,[m.joint('J_'+k+'_STEER').qposadr[0] for k in LEG]])],delimiter=',',header='time_s,x_m,y_m,z_m,LF_deg,RF_deg,LH_deg,RH_deg,LF_kN,RF_kN,LH_kN,RH_kN,turn_deg,boom_deg,dipper_deg,extension_m,LF_HAA_deg,RF_HAA_deg,LH_HAA_deg,RH_HAA_deg,LF_steer_deg,RF_steer_deg,LH_steer_deg,RH_steer_deg',comments='',fmt='%.6f')
    (folder/'example.json').write_text(json.dumps(facts,indent=2));print(facts)
if __name__=='__main__':audit(int(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else ROOT)
