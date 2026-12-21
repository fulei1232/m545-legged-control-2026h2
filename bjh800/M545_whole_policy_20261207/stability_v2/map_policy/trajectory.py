from map_graph import np,geometry,wheel_paths,ARM
DT=.05
QREST=np.array([.35,.35,-.316,-.316])+.045/ARM
ARM0=np.array([0.,-1.18,1.86,.02])
def rise(x):return .5-.5*np.cos(np.pi*np.clip(x,0,1))
def decode(grid,r,route,paces,spec,objective='balanced',timing=None):
    segments=[];xyall=[];velall=[];sections=[];labels=[]
    for i,(y0,y1,mode,begin,end) in enumerate(route):
        wf,duration=spec[i];samples=round(float(duration)/DT)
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
        sections.append(dict(pace=paces[i],duration_s=samples*DT,work_features=wf.tolist(),mode=mode,y0=float(y0),y1=float(y1),start=len(labels)-len(t),end=len(labels),edge_enter=float(i*r.length+begin) if mode else None,edge_exit=float(i*r.length+end) if mode else None))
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
