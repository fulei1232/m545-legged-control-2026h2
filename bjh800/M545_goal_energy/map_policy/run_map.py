import argparse,json,sys,time
from xml.etree import ElementTree as ET
from map_graph import ROOT,Raster,edges,choose,efficient,forecast,geometry,wheel_paths,FOOT,ARM,np,NoRoute
sys.path.append(str(ROOT.parent/'one_leg_mixed'))
from skill import World,mj,simulated,DT,PHYS,ARM0,QREST,rise
from plan import save_plan
from pathlib import Path
MODEL=ROOT.parent/'one_leg_mixed'/'step.xml'
def plan(grid,start,goal,objective="balanced",timing=None):
    if objective not in ("balanced","baseline","fast","slow","rolling_only"):raise ValueError("Unknown objective")
    r=edges(grid,start,goal)
    if objective in ('balanced','rolling_only'):route,paces=efficient(r,rolling_only=(objective=='rolling_only'))
    else:route=choose(r,np.load(ROOT/'global_actor.npy'));paces=[{'baseline':0,'fast':1,'slow':2}[objective]]*r.n
    segments=[];xyall=[];velall=[];sections=[];labels=[]
    for i,(y0,y1,mode,begin,end) in enumerate(route):
        lane=np.argmin(abs(r.lanes-y0));jj=np.flatnonzero((r.lanes[r.dest[lane]]==y1)&r.mask[i,lane,:,mode])[0]
        wf=r.work[i,lane,jj,mode];duration,_=forecast(wf,paces[i]);samples=round(float(duration)/DT)
        t=np.arange(samples)*DT
        moving_roll=(not mode and paces[i]==1)
        lead,settle=(.35,.65) if moving_roll else (4.5,2.4)
        profile=rise((t-lead)/3.6)*rise((samples*DT-settle-t)/3.4)
        vx=profile*r.length/(DT*profile.sum());s=np.r_[0.,np.cumsum(vx[:-1])*DT]
        y,angle=geometry(s,r.length,y0,y1);xy=np.c_[i*r.length+s,y]@r.rot+r.a
        v=vx/np.cos(angle);wh=wheel_paths(i*r.length+s,y,angle)@r.rot+r.a
        h=grid.at(grid.z,wh);u=np.zeros((len(t),20));u[:,16:]=ARM0
        if mode:
            leg=mode-1;sg=1 if leg==0 else -1
            lift=rise((s-begin+1.0)/.70)*rise((end+1.-s)/.74)
            arm=rise((t-.1)/6.5)*rise((end+3.2-s)/2.2)
            depth=grid.at(grid.depth,wh[:,leg]).max();h[:,leg]+=lift*grid.at(grid.depth,wh[:,leg])
            u[:,16]=-sg*2.48*arm;u[:,17]+=.02*arm;u[:,18]-=.40*arm;u[:,19]+=.24*arm
            u[:,2*leg]-=np.clip(.47+.10*depth,.47,.55)*lift
            u[:,12+leg]=sg*.1*lift
        dif=h-h.mean(axis=1,keepdims=True);diag=np.array([1.,-1.,-1.,1.]);warp=(dif@diag)[:,None]*diag/4
        u[:,:8:2]+=QREST-(.68*(dif-warp)+warp)/ARM
        u[:,:8:2]=np.clip(u[:,:8:2],[-.30,-.30,-.81,-.81],[.8,.8,.24,.24])
        u[:,8:12]=angle[:,None];u[:,1:8:2]=v[:,None]/.6296
        assert np.isfinite(u).all()
        segments.append(u);xyall.append(xy);velall.append(v);labels.extend([i]*len(t))
        lane=np.argmin(abs(r.lanes-y0));jj=np.flatnonzero((r.lanes[r.dest[lane]]==y1)&r.mask[i,lane,:,mode])[0]
        sections.append(dict(pace=paces[i],duration_s=samples*DT,work_features=r.work[i,lane,jj,mode].tolist(),mode=mode,y0=float(y0),y1=float(y1),start=len(labels)-len(t),end=len(labels),edge_enter=float(i*r.length+begin) if mode else None,edge_exit=float(i*r.length+end) if mode else None))
    if objective in ('balanced','rolling_only'):
        # Keep rolling across interior grid boundaries; only a contact change needs its own preparation phase.
        i=0
        while i<len(sections):
            if sections[i]['mode']:
                i+=1;continue
            j=i+1
            while j<len(sections) and sections[j]['mode']==0:j+=1
            if j-i>=2:
                xy=np.vstack(xyall[i:j]);ref=np.vstack(segments[i:j]);s=(xy-xy[0])@r.rot[0]
                keep=np.r_[True,np.diff(s)>1e-7];s=s[keep];xy=xy[keep];ref=ref[keep]
                samples=len(np.vstack(segments[i:j]));tm=np.arange(samples)*DT
                speed=rise((tm-.25)/3.6)*rise((samples*DT-.75-tm)/3.6)
                speed*=s[-1]/(speed.sum()*DT);station=np.r_[0.,np.cumsum(speed[:-1])*DT]
                targets=np.stack([np.interp(station,s,col) for col in ref.T],axis=1)
                pos=np.stack([np.interp(station,s,col) for col in xy.T],axis=1)
                local_y=(pos-pos[0])@r.rot[1];vy=np.diff(local_y,append=local_y[-1])/DT
                steer=np.arctan2(vy,np.maximum(speed,1e-9));velocity=np.hypot(vy,speed)
                targets[:,8:12]=steer[:,None];targets[:,1:8:2]=velocity[:,None]/.6296
                parts=np.searchsorted(station,np.arange(1,j-i)*r.length)
                up=np.split(targets,parts);paths=np.split(pos,parts);vs=np.split(velocity,parts)
                segments[i:j]=up;xyall[i:j]=paths;velall[i:j]=vs
            i=j
        labels=[];offset=0
        for i,s in enumerate(sections):
            n=len(segments[i]);s.update(start=offset,end=offset+n,duration_s=n*DT);labels.extend([i]*n);offset+=n
    xy,u,v,labels,rot=np.vstack(xyall),np.vstack(segments),np.concatenate(velall),np.array(labels),r.rot
    if timing is None and objective in ('balanced','rolling_only'):timing=(.89,.95)
    if timing is not None:
        # Optimize the time law of the same path and leg targets; both factors are fixed before execution.
        path,u0=xy,u;parts=[];commands=[];tags=[];speeds=[]
        for i,sec in enumerate(sections):
            lo,hi=sec['start'],sec['end'];factor=timing[int(sec['mode']>0)]
            cnt=round((hi-lo)*factor);old=np.arange(lo,hi);new=np.linspace(lo,hi,cnt,endpoint=False)
            arg=np.minimum(new,hi-1)
            pos=np.stack([np.interp(arg,old,col) for col in path[lo:hi].T],axis=1)
            act=np.stack([np.interp(arg,old,col) for col in u0[lo:hi].T],axis=1)
            parts.append(pos);commands.append(act);tags.extend([i]*cnt)
            sec.update(start=len(tags)-cnt,end=len(tags),duration_s=cnt*DT)
        xy=np.vstack(parts);u=np.vstack(commands);labels=np.array(tags)
        vel=np.diff(xy,axis=0,append=xy[-1:])@rot.T/DT;v=np.linalg.norm(vel,axis=1)
        steer=np.arctan2(vel[:,1],np.maximum(1e-8,vel[:,0]));u[:,8:12]=steer[:,None];u[:,1:8:2]=v[:,None]/.6296
    return xy,u,v,labels,sections,rot

def world(grid,start,yaw):
    root=ET.parse(MODEL).getroot();nr,nc=grid.z.shape;size=(np.array([nc,nr])-1)*grid.res
    center=grid.origin+size/2;zmin=grid.z.min()-.2;span=grid.z.max()-zmin+.2
    if not np.isfinite(span):raise ValueError('Physics replay requires finite terrain everywhere')
    root.find('asset/hfield').attrib.update(nrow=str(nr),ncol=str(nc),size=f'{size[0]/2} {size[1]/2} {span} .15')
    root.find('worldbody/geom').set('pos',f'{center[0]} {center[1]} {zmin}')

    actuators=list(root.find('actuator'))
    for i,item in enumerate(actuators):item.set('name',f'drive_{i}')
    for tag in ('actuatorfrc','actuatorvel'):
        for i in range(len(actuators)):ET.SubElement(root.find('sensor'),tag,actuator=f'drive_{i}')
    return World(grid,mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode')),(grid.z-zmin)/span*4-2,spawn=(*start,grid.at(grid.z,start),yaw))
def run(grid,start,goal,folder,verify=True,objective="balanced",timing=None):
    start=np.asarray(start,float);goal=np.asarray(goal,float);stamp=time.perf_counter()
    xy,u,v,labels,sections,rot=plan(grid,start,goal,objective,timing)
    elapsed=time.perf_counter()-stamp
    assert np.allclose(xy[0],start) and np.allclose(xy[-1],goal)
    folder.mkdir(exist_ok=True,parents=True);t=np.arange(len(xy))*DT
    save_plan(folder/'reference.csv',t,xy,u);r=dict(start=start.tolist(),goal=goal.tolist(),seconds=elapsed,sections=sections,length_m=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()))
    r['duration_s']=len(t)*DT;r['lifts']=sum(s['mode']>0 for s in sections);r['objective']=objective
    if verify:
        yaw=np.arctan2(*rot[0,::-1]);w=world(grid,start,yaw)
        *_,st,ld=simulated(w,0,None,prepared=(t,u,(xy-start)@rot[0],v),tracking=(xy,yaw))
        q=np.vstack([w.initial[None,1:1+w.m.nq],st[9::10,1:1+w.m.nq]])
        wheels=ld[:,4:16].reshape(-1,4,3);f=ld[:,:4];ground=grid.at(grid.z,wheels[:,:,:2]);gap=wheels[:,:,2]-.6296-ground
        bank=grid.at(grid.deck,wheels[:,:,:2]);depth=grid.at(grid.void,wheels[:,:,:2])
        enderr=float(np.linalg.norm(q[-1,:2]-goal));safe=bool(np.all(np.isfinite(ground)))
        count=w.m.nu
        power=ld[:,-2*count:-count]*ld[:,-count:]
        r['positive_work_kJ']=float(np.maximum(power,0).sum()*PHYS/1000)
        r['negative_work_kJ']=float(-np.minimum(power,0).sum()*PHYS/1000)
        for s in sections:
            sl=slice(s['start']*10,s['end']*10);mode=s['mode'];fi=f[sl];wh=wheels[sl]
            s['positive_work_kJ']=float(np.maximum(power[sl],0).sum()*PHYS/1000)
            supports=fi if mode==0 else np.delete(fi,mode-1,axis=1)
            valid=bool(supports.min()>2500 and fi[-1].min()>2500)
            if mode:
                j=mode-1;cross=depth[sl,j]>.12;clear=wh[:,j,2]-.6296-bank[sl,j]
                tri=np.delete(wh[:,:,:2],j,axis=1);edge=np.roll(tri,-1,axis=1)-tri;rel=ld[sl,16:18][:,None,:]-tri
                signed=edge[:,:,0]*rel[:,:,1]-edge[:,:,1]*rel[:,:,0]
                winding=np.sign((tri[:,:,0]*np.roll(tri[:,:,1],-1,axis=1)-tri[:,:,1]*np.roll(tri[:,:,0],-1,axis=1)).sum(1))
                margins=(signed*winding[:,None]/np.linalg.norm(edge,axis=2)).min(1);air=fi[:,j]<80
                valid=bool(valid and cross.any() and air[cross].all() and clear[cross].min()>.035 and margins[air].min()>.015)
                s.update(cross_gap=float(clear[cross].min()) if cross.any() else None,air_s=float(air.sum()*PHYS),liftoff=wh[np.flatnonzero(air)[0],j,:2].tolist() if air.any() else None)
            else:valid=bool(valid and (depth[sl]<.16).all())
            s.update(support_kN=float(supports.min()/1000),ok=valid);safe&=valid
        bad=int((ld[:,22:-2*count]>1).any(1).sum())
        r.update(enderr_m=enderr,body_contact_steps=bad,bucket_contact_steps=int((ld[:,w.m.sensor('SHOVEL_body_load').adr[0]]>1).sum()),ok=bool(safe and enderr<.45 and bad==0))
        np.savez_compressed(folder/'run.npz',xy=xy,q=q,force=f[::10]/1000,gap=gap[::10],angle=np.degrees(q[:-1,w.lq]),label=labels,t=t)
    (folder/'report.json').write_text(json.dumps(r,indent=2));return r
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('grid');p.add_argument('--start',nargs=2,type=float,required=True);p.add_argument('--goal',nargs=2,type=float,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--verify',action='store_true');p.add_argument('--objective',choices=['balanced','baseline'],default='balanced')
    a=p.parse_args()
    try:r=run(Raster.load(a.grid),a.start,a.goal,a.out,a.verify,a.objective)
    except NoRoute as e:p.exit(2,f'No route: {e}\n')
    print(json.dumps(r));sys.exit(1 if r.get('ok') is False else 0)
