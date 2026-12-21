"""Physics rollouts shared by training, validation and the locked test suite."""
import math
import numpy as np
from drive import Drive, DT
from actor import SHAPE,A,DIRECT,F,latent
from conditions import clearance

env=None
def trial(task,collect=False):
    global env
    seed,style,weights,mode,full=task
    if env is None:env=Drive(seed,weights)
    else:env.weights=weights;env.reset(seed)
    e=env;d=e.d;r=e.road
    rng=np.random.default_rng([int(seed),int(style),71])
    amp=rng.uniform(.25,1.1)*(-1 if style%2 else 1)
    freq=rng.uniform(.145,.25);phase=rng.uniform(-math.pi,math.pi)
    pace=rng.uniform(.62,.84);pause_at=rng.uniform(12,23)
    budget=2150 if getattr(r,"level",0) else 1750
    loss=0.;peak=0.;sum2=0.;ticks=0;unloaded=0;body=False;rear=False;other=False;maxdev=0.;mn=1e9;complete=False
    allowed={e.track,*e.wheels}
    last=e.filtered.copy()
    n=0
    if collect:
        xs=[];zs=[];rewards=[]
        noise=np.random.default_rng([int(seed),int(style),11])
    def measure(data):
        nonlocal peak,sum2,ticks,unloaded,body,mn,rear,other
        tilt=math.degrees(math.acos(min(1.,max(-1.,data.xmat[e.base,8]))))
        load=data.sensordata.min()
        peak=max(peak,tilt);sum2+=tilt*tilt;ticks+=1;mn=min(mn,load)
        unloaded+=int(load<100)
        for pair in data.contact.geom:
            for geom in pair:
                g=int(geom)
                if g not in allowed:
                    body=True
                    name=e.m.body(e.m.geom_bodyid[g]).name
                    if name in ('LH_OUTRIGGER','RH_OUTRIGGER'):rear=True
                    else:other=True
    for i in range(budget):
        x,y=d.xpos[e.base,:2]
        s,off=r.station(x,y)
        maxdev=max(maxdev,abs(off))
        if s>=r.finish and abs(off)<2.5:complete=True;break
        j=min(len(r.ss)-1,math.ceil((s+3.25-r.ss[0])/.1))
        dx=r.xy[j,0]-x-amp*math.sin(freq*s+phase)*math.sin(r.yaw[j])
        dy=r.xy[j,1]-y+amp*math.sin(freq*s+phase)*math.cos(r.yaw[j])
        R=d.xmat[e.base];lat=(-dx*R[3]+dy*R[0])/max(math.hypot(R[0],R[3]),.1)
        curv=2*lat/max(dx*dx+dy*dy,.1)
        speed=pace+.09*math.cos(.28*s+phase)
        if style%3!=0:
            if pause_at<i*DT<pause_at+1.4:speed=0
            elif style%3==2 and pause_at+1.4<=i*DT<pause_at+3.3:speed=-.43
        override=None
        if collect:
            xs.append(e.obs.astype('f'))
            z=latent(weights,e.obs)+noise.normal(size=A)*weights['std']
            zs.append(z);override=np.tanh(z)
        e.step(speed,curv,mode=mode,log=measure if full else None,override=override)
        tilt2=e.roll**2+e.pitch**2
        loads=d.sensordata;ell=np.maximum(loads,0)
        diag=(ell[0]-ell[1]-ell[2]+ell[3])/max(ell.sum(),1)
        cost=math.log1p(tilt2/.0087**2)+.35*math.log1p((diag/.18)**2)+4.*(loads.min()<100)+.035*np.square((e.filtered-last)/.1).sum()/(4 if DIRECT else 1)
        if F=='clear':cost+=5.*max(0.,(.10-clearance(e))/.10)**2
        loss+=cost
        if collect: rewards.append(-cost)
        last[:]=e.filtered;n+=1
        if tilt2>.65**2 or abs(off)>5 or not math.isfinite(loss):break
    reward=-loss/max(1,n)-10*(not complete)
    if collect:
        if not complete:rewards[-1]-=10
        return tuple(np.asarray(a,dtype=np.float32) for a in (xs,zs,rewards))
    if not full:return reward,n
    return dict(seed=int(seed),style=int(style),mode=mode,finish=complete,peak_deg=round(peak,4),
                rms_deg=round(math.sqrt(sum2/max(1,ticks)),4),unloaded_s=round(unloaded*.005,3),
                body_contact=bool(body),min_wheel_N=round(mn,1),max_offset_m=round(maxdev,3),
                reward=round(reward,7),steps=n,exposure_s=round(ticks*.005,3),rear_contact=rear,other_contact=other)

def sample_episode(task):
    return trial(task,collect=True)
