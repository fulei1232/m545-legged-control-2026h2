"""Training-only trajectory demonstrations for rare staggered front/rear swing phases."""
from physics import np,torch,Raster,WholePlanner
from wheel_step import straight_crossing
from pathlib import Path
def example(seed):
    rng=np.random.default_rng(seed);d=rng.uniform(18,40);res=.16;side=rng.choice([-1,1]);center=d*rng.uniform(.34,.68)
    x,y=np.meshgrid(np.arange(-7,d+7,res),np.arange(-12,12.1,res))
    smooth=lambda q:np.clip(q,0,1)**2*(3-2*np.clip(q,0,1))
    z=(rng.uniform(-.09,.09)*np.sin(x*.35)+rng.uniform(-.035,.035)*y)*smooth((x-2)/4)
    z-=rng.uniform(.46,.88)*smooth((rng.uniform(.44,.82)-abs(x-center))/.16)*smooth((side*y-rng.uniform(.82,1.12))/.14)*smooth((5.2-side*y)/.35)
    z+=rng.uniform(.85,1.40)*smooth((rng.uniform(1.5,2.8)-abs(x-center))/.4)*smooth((-side*y-2.7)/.5)
    g=Raster(z,[-7,-12],res);a=np.zeros(2);b=np.array([d,0])
    ref=straight_crossing(g,a,b,1)
    if ref is None:return
    local,d,bounds,_=WholePlanner.observation(z,g.origin,res,a,b)
    station=ref['xy'][:,0];s=np.linspace(0,d,97)
    # At a repeated station use the already prepared posture for the next motion.
    keep=np.r_[np.diff(station)>1e-9,True]
    u=np.stack([np.interp(s,station[keep],v[keep]) for v in ref['joints'].T],-1)
    lift=np.zeros((97,4))
    for seg in ref['segments']:
        if seg['mode']:
            k=seg['mode']-1
            # Label this leg by the demonstrated excursion relative to local rolling posture.
            j=np.clip(np.searchsorted(station,s),seg['start'],seg['end']-1)
            q=ref['joints'][j,2*k];shift=ref['joints'][seg['start'],2*k]
            lift[:,k]=np.maximum(lift[:,k],np.clip((q-shift)*(-1 if k<2 else 1)/(.47 if k<2 else .34),0,1)*((s>=station[seg['start']])&(s<=station[seg['end']-1])))
    return [local[None],d,bounds,u[:,::2][:,:4],lift,u[:,12:16],u[:,16:]]
if __name__=='__main__':
    import sys
    rows=[r for r in (example(s) for s in range(932000,932256)) if r is not None]
    np.savez_compressed(sys.argv[1],**{k:np.asarray(v,dtype='f') for k,v in zip(['z','d','bounds','q','lift','hip','arm'],zip(*rows))})
    print('demonstrations',len(rows))
