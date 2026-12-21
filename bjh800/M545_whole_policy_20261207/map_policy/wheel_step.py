"""Choose the nearest single-wheel ditch in the commanded travel direction."""
import numpy as np
from map_graph import ARM
from trajectory import ARM0,QREST,DT,rise

def plan_step(grid,start,yaw,wheels,gear):
    axis=gear*np.array([np.cos(yaw),np.sin(yaw)])
    station=np.arange(0,8.05,.10)
    probes=wheels[None]+station[:,None,None]*axis
    risk=grid.at(grid.void,probes)>.10
    found=np.argwhere(risk)
    if not len(found):return None
    first,leg=found[0]
    if station[first]>5.6 or station[first]<.50:return None
    clear=np.flatnonzero(~risk[first:,leg])
    if not len(clear):return None
    end=first+clear[0];enter,leave=station[[first,end]]
    if leave-enter>1.95:return None
    length=leave+1.20
    if length>station[-1]:return None
    path=probes[station<=length+.10]
    others=np.delete(path,leg,axis=1)
    if (not np.isfinite(grid.at(grid.z,path)).all() or
        np.max(grid.at(grid.roll_void,others))>=.15 or
        np.max(grid.at(grid.rim,others))>=.105 or
        np.max(grid.at(grid.grade,path))>=.38 or
        np.max(np.ptp(grid.at(grid.deck,path),axis=1))>=.72):return None
    # Slew the counterweight before moving; restore it after landing, at rest.
    t=np.arange(int(np.ceil((length/.32+13.)/DT))+1)*DT
    s=np.clip((t-6.)*.32,0,length)
    xy=start+s[:,None]*axis
    wh=wheels[None]+s[:,None,None]*axis
    lift=rise((s-enter+1.05)/.66)*rise((leave+1.08-s)/.66)
    weight=rise(t/5.8)*rise((t[-1]-t)/5.8)
    side=1 if leg%2==0 else -1
    h=grid.at(grid.z,wh)
    h[:,leg]+=lift*grid.at(grid.depth,wh[:,leg])
    diff=h-h.mean(axis=1,keepdims=True);diag=np.array([1,-1,-1,1])
    warp=(diff@diag)[:,None]*diag/4
    u=np.zeros((len(t),20));u[:,:8:2]=QREST-(.68*(diff-warp)+warp)/ARM
    depth=grid.at(grid.void,path[:,leg]).max()
    u[:,2*leg]+=(-np.clip(.47+.10*depth,.47,.55) if leg<2 else np.clip(.33+.055*depth,.33,.42))*lift
    u[:,:8:2]=np.clip(u[:,:8:2],[-.30,-.30,-.81,-.81],[.8,.8,.24,.24])
    u[:,12+leg]=side*(.09 if leg<2 else 0.)*lift
    u[:,16:]=ARM0+weight[:,None]*np.array([-side*(2.48 if leg<2 else .85),.02,-.40,.24])
    return dict(xy=xy,u=u,leg=int(leg),yaw=yaw,gear=gear,lift=lift)

def straight_crossing(grid,a,b,gear):
    """Assemble an exact straight A–B corridor with separated three-wheel support phases."""
    from map_graph import FOOT
    length=np.linalg.norm(b-a);axis=(b-a)/length
    body=axis*gear;yaw=np.arctan2(body[1],body[0]);rotation=np.array([body,[-body[1],body[0]]])
    offsets=FOOT@rotation;station=np.linspace(0,length,max(2,int(np.ceil(length/.10))+1))
    centers=a+station[:,None]*axis
    wheels=centers[:,None]+offsets
    risk=grid.at(grid.void,wheels)>.10
    if not risk.any() or risk[[0,-1]].any() or (risk.sum(1)>1).any():return None
    bank=grid.at(grid.deck,wheels)
    under=centers[:,None]+np.array([[-2.9,1.05],[-2.9,-1.05],[0,0],[1.3,.7],[1.3,-.7]])@rotation
    limits=np.column_stack([bank[:,2:]+.23,bank.mean(axis=1)+.60,bank[:,:2]+.30])
    ground=grid.at(grid.z,under)
    if not np.isfinite(ground).all() or (ground>limits).any() or not np.isfinite(bank).all() or np.ptp(bank,axis=1).max()>=.72:return None
    unsafe=(grid.at(grid.rim,wheels)>=.105)|(grid.at(grid.roll_void,wheels)>=.15)|(grid.at(grid.rock_grade,wheels)>=.60)|(grid.at(grid.grade,wheels)>=.38)
    portions=[];sections=[];events=[];offset=0;at=0.
    def append(xy,u,mode):
        nonlocal offset
        portions.append((xy,u));sections.append(dict(start=offset,end=offset+len(xy),mode=mode,gear=gear));offset+=len(xy)
    def roll(begin,end):
        if end<=begin+1e-7:return True
        if unsafe[(station>=begin-.05)&(station<=end+.05)].any():return False
        count=max(2,int(np.ceil((end-begin)/(.48*DT)))+1)
        xy=a+np.linspace(begin,end,count)[:,None]*axis
        h=grid.at(grid.z,xy[:,None]+offsets);dif=h-h.mean(axis=1,keepdims=True)
        diag=np.array([1,-1,-1,1]);warp=(dif@diag)[:,None]*diag/4
        u=np.zeros((count,20));u[:,:8:2]=np.clip(QREST-(.68*(dif-warp)+warp)/ARM,[-.30,-.30,-.81,-.81],[.8,.8,.24,.24]);u[:,16:]=ARM0
        append(xy,u,0);return True
    starts=np.argwhere(risk & ~np.vstack([risk[:1],risk[:-1]]))
    for index,leg in starts:
        begin=max(at,station[index]-3.)
        if station[index]<=at or not roll(at,begin):return None
        start=a+begin*axis
        step=plan_step(grid,start,yaw,start+offsets,gear)
        if step is None or step['leg']!=leg:return None
        at=float((step['xy'][-1]-a)@axis)
        if at>length:return None
        append(step['xy'],step['u'],int(leg)+1);events.append(dict(leg=('LF','RF','LH','RH')[leg]))
    if not roll(at,length):return None
    xy,u=(np.vstack(parts) for parts in zip(*portions))
    return dict(xy=xy,joints=u,yaw=np.full(len(xy),yaw),segments=sections,maneuvers=events)
