"""Commit one action per map, then physically execute it with a chassis tracking servo."""
import json,hashlib,time,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from planner import *
sys.path.insert(0,str(HERE.parent))
from model import Case,angles,mj,PHYS
from verify import savecsv
def evaluate(spec):
    seed,save=spec;torch.set_num_threads(1);net=Actor();net.load_state_dict(torch.load(HERE/'actor.pt',weights_only=True));net.eval();net.physics_theta=np.load(HERE/'physics.npy') if (HERE/'physics.npy').exists() else None;grid=getmap(seed)
    p=predict(net,grid);return execute(seed,p,save)
def execute(seed,p,save=False):
    from mujoco import rollout
    ground=site(seed);c=Case(ground,(D,0));m,d=c.m,c.d
    ts=p['t'];q=p['leg'];n=len(ts);ctrl=np.zeros((n,12))
    pos=np.array([c.xy[0],c.xy[1]]);assert np.linalg.norm(pos-[X0,Y0])<1e-6
    prev=np.zeros(4)
    # Only the steering/drive servo sees odometry. The four leg references are immutable.
    for i,t in enumerate(ts):
        yaw=angles(d.qpos[3:7][None,:])[0,2];co=np.cos(yaw);sn=np.sin(yaw)
        er=np.array([p['x'][i],p['y'][i]])-d.qpos[:2]
        speed=p['v'][i];vx=np.clip(speed+1.15*(co*er[0]+sn*er[1]),-.30,1.2)
        vy=np.clip(1.0*(-sn*er[0]+co*er[1]),-.4,.4)
        da=p['yaw'][i]-yaw;omega=np.clip(p['curvature'][i]*speed+1.15*np.arctan2(np.sin(da),np.cos(da)),-.28,.28)
        ux=vx-omega*c.wloc[:,1];uy=vy+omega*c.wloc[:,0]
        turn=(np.arctan2(uy,ux)+np.pi/2)%np.pi-np.pi/2
        if speed<.02 and np.max(np.hypot(ux,uy))<.032:turn=prev
        brake=1-rise((t-p['drive_end']-1.5)/1.)
        blend=rise((speed-.12)/.22)
        turn=blend*turn+(1-blend)*p['steer'][i]
        turn=np.clip(turn*brake,c.srange[:,0]+.001,c.srange[:,1]-.001)
        turn=np.clip(turn,prev-.44*DT,prev+.44*DT);prev=turn
        ctrl[i,:8:2]=q[i];ctrl[i,8:]=turn;ctrl[i,1:8:2]=(ux*np.cos(turn)+uy*np.sin(turn))/.6296*brake
        d.ctrl[:]=ctrl[i];mj.mj_step(m,d,nstep=10)
    # Independent full replay of the recorded actuator commands for all 200 Hz sensor samples.
    st,ld=rollout.rollout(m,mj.MjData(m),c.initial,control=np.repeat(ctrl,10,axis=0),initial_warmstart=c.warm)
    states=np.vstack([c.initial,st[0,9::10]]);pose=states[:,1:1+m.nq];a=angles(pose[:,3:7]);loads=ld[0]
    assert np.max(abs(pose[-1]-d.qpos))<1e-7
    tilt=np.rad2deg(np.arccos(np.clip(1-2*(pose[:,4]**2+pose[:,5]**2),-1,1)))
    terr=np.linalg.norm(pose[-1,:2]-c.goal);xy=np.c_[p['x'],p['y']];tracking=np.linalg.norm(xy-pose[:-1,:2],axis=1)
    info=dict(seed=seed,action=int(p['action']),gains=p['gain'].tolist(),travel_m=float(np.linalg.norm(np.diff(pose[:,:2],axis=0),axis=1).sum()),duration_s=n*DT,terminal_error_m=float(terr),max_tracking_error_m=float(max(tracking)),min_wheel_touch_N=float(loads.min()),min_per_wheel_touch_N=loads.min(0).tolist(),unloaded_steps=int((loads.min(1)<1).sum()),lowload_steps=int((loads.min(1)<2500).sum()),max_tilt_deg=float(tilt.max()),rms_tilt_deg=float(np.mean(tilt**2)**.5),physics_steps=len(loads))
    if save=='training':return info,ctrl
    if save:
        folder=HERE/'delivered'
        if save is True:folder.mkdir(exist_ok=True)
        # Include wheel-by-wheel contact normals and non-wheel contacts, independent of touch sensors.
        mj.mj_setState(m,d,c.initial,c.spec);d.qacc_warmstart[:]=c.warm;wm={g:i for i,g in enumerate(c.wheels)};mon=[]
        wxyz=[];f6=np.zeros(6)
        for k in range(len(loads)+1):
            if k==len(loads):mj.mj_forward(m,d)
            else:d.ctrl[:]=ctrl[k//10];mj.mj_step(m,d)
            flags=np.zeros(4,int);fs=np.zeros(4);other=bucket=0
            for j,con in enumerate(d.contact):
                g1,g2=map(int,con.geom)
                if c.track not in (g1,g2):continue
                g=g2 if g1==c.track else g1
                if g in wm:
                    jj=wm[g];flags[jj]+=1;mj.mj_contactForce(m,d,j,f6);fs[jj]+=max(0,f6[0])
                else:other+=1;bucket+=int(m.body(m.geom_bodyid[g]).name=='SHOVEL')
            if k%10==0:wxyz.append(d.geom_xpos[c.wheels].copy())
            mon.append([k*PHYS,*fs,*flags,other,bucket])
        mon=np.array(mon);wxyz=np.array(wxyz)
        info.update(min_contact_normal_N=mon[:,1:5].min(0).tolist(),missing_contact_samples=int((mon[:,5:9].min(1)==0).sum()),nonwheel_contact_samples=int((mon[:,9]>0).sum()),bucket_contact_samples=int((mon[:,10]>0).sum()),contact_samples=len(mon))
        if save=='check':return info
        grid=getmap(seed);co=np.cos(p['yaw'])[:,None];si=np.sin(p['yaw'])[:,None];wx=p['x'][:,None]+co*WLOC[:,0]-si*WLOC[:,1];wy=p['y'][:,None]+si*WLOC[:,0]+co*WLOC[:,1]
        target_z=c.initial[3]+(heights(grid,wx,wy)+(p['leg']-c.qrest)*ARM).mean(1)
        np.savez_compressed(folder/'film.npz',qpos=pose,angle=a,ctrl=ctrl,ref_z=target_z,wheels=wxyz,mon=mon,**p)
        labels=['LF','RF','LH','RH'];savecsv(folder/'route_legs.csv',['t_s','ref_x_m','ref_y_m','ref_base_z_est_m','ref_yaw_rad','ref_v_m_s','ref_curvature_rad_m',*[f'{l}_ref_rad' for l in labels],'sim_x_m','sim_y_m','sim_z_m',*[f'{l}_sim_rad' for l in labels]],np.c_[ts,p['x'],p['y'],target_z,p['yaw'],p['v'],p['curvature'],q,pose[:-1,:3],pose[:-1,c.qindex]])
        savecsv(folder/'contact_200Hz.csv',['t_s',*[f'{l}_normal_N' for l in labels],*[f'{l}_contacts' for l in labels],'nonwheel','bucket'],mon)
        (folder/'replay.json').write_text(json.dumps(info,indent=2))
    return info
def main():
    torch.set_num_threads(1)
    if sys.argv[1]=='demo':
        seed=json.loads((HERE/'training.json').read_text())['reserved_demo_seed'];print(evaluate((seed,True)))
    elif sys.argv[1]=='bench':
        net=Actor();net.load_state_dict(torch.load(HERE/'actor.pt',weights_only=True));net.eval();net.physics_theta=np.load(HERE/'physics.npy');grids=[getmap(i+40000) for i in range(120)]
        for g in grids[:8]:predict(net,g)
        latency=[];only=[]
        with torch.inference_mode():
            for g in grids:
                t=time.perf_counter_ns();l,mu,_=net(torch.from_numpy(g[None]));a=int(l.argmax());raw=mu[0].numpy();t1=time.perf_counter_ns();p=decode(g,a,raw);t2=time.perf_counter_ns();latency.append((t2-t)*1e-6);only.append((t1-t)*1e-6)
        info=dict(runs=len(grids),num_threads=1,total_p50_ms=float(np.median(latency)),total_p95_ms=float(np.percentile(latency,95)),network_p50_ms=float(np.median(only)),device='local CPU',includes='ready height map to full reference arrays, excludes map building and dynamics');print(info);(HERE/'latency.json').write_text(json.dumps(info,indent=2))
    else:
        seeds=list(range(int(sys.argv[2]),int(sys.argv[2])+int(sys.argv[3])))
        with ProcessPoolExecutor(max_workers=6) as ex:res=list(ex.map(evaluate,[(s,'check') for s in seeds]))
        print([(r['seed'],r['min_wheel_touch_N'],r['unloaded_steps'],r['max_tilt_deg'],r['terminal_error_m']) for r in res])
        (HERE/(sys.argv[1]+'.json')).write_text(json.dumps(res,indent=2))
if __name__=='__main__':main()
