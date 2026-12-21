"""Held-out keyboard-style commands independent of the vehicle and of the route."""
import math
import numpy as np
from drive import Drive,DT

def keyboard_segments(seed):
    rng=np.random.default_rng([seed,435])
    # The same button holds are replayed for every controller on this seed.
    sign=rng.choice((-1,1))
    return [(1,0,5.),(1,sign,rng.uniform(4.8,7.5)),(1,0,3.),(1,-sign,rng.uniform(7,10)),
              (1,0,4.),(0,0,1.4),(-1,sign,3.5),(0,0,.8),(1,sign,rng.uniform(6.,8.)),
              (1,0,5.),(1,-sign,5.),(0,0,2.)]

env=None
def manual(task):
    global env
    seed,weights,mode=task
    if env is None:env=Drive(seed,weights)
    else:env.weights=weights;env.reset(seed)
    e=env;commands=keyboard_segments(seed)
    total2=0.;ticks=0;peak=0.;low=0;body=False;rear=False;other=False;outside=False;maxoff=0.
    allowed={e.track,*e.wheels}
    def record(d):
        nonlocal total2,ticks,peak,low,body,rear,other
        deg=math.degrees(math.acos(np.clip(d.xmat[e.base,8],-1,1)))
        total2+=deg**2;ticks+=1;peak=max(peak,deg);low+=int(np.min(d.sensordata)<100)
        for pair in d.contact.geom:
            for geom in pair:
                g=int(geom)
                if g not in allowed:
                    body=True
                    name=e.m.body(e.m.geom_bodyid[g]).name
                    if name in ('LH_OUTRIGGER','RH_OUTRIGGER'):rear=True
                    else:other=True
    for throttle,turn,secs in commands:
        for i in range(round(secs/DT)):
            e.step((.85 if throttle>0 else .55)*throttle,.16*turn,mode,log=record)
            if i%8==0:maxoff=max(maxoff,abs(e.road.station(*e.d.xpos[e.base,:2])[1]))
            if not e.inside() or peak>45:
                outside=True;break
        if outside:break
    return dict(seed=seed,mode=mode,finished_commands=not outside,rms_deg=round(math.sqrt(total2/ticks),4),
                peak_deg=round(peak,4),unloaded_s=round(low*.005,3),body_contact=body,exposure_s=round(ticks*.005,3),rear_contact=rear,other_contact=other,max_offroad_m=round(maxoff,2))
