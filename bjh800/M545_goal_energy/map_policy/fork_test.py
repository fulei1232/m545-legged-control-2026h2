"""Independent fork with a negotiable side trench and an uphill wheel-only bypass."""
from grounds import *
from run_map import *
def fork_map():
    res=.125;xx,yy=np.meshgrid(np.arange(-6,66.01,res),np.arange(-14,14.01,res))
    shoulder=rise((yy-.1)/6.8)*rise((xx-8)/15)*rise((58-xx)/15)
    z=1.04*shoulder+.055*np.sin(xx*.24)*rise((xx-2)/4)
    z-=.66*slab(xx,35.8,1.05)*rise((yy-1.42)/.13)*rise((5.3-yy)/.3)
    z+=.95*slab(xx,35.9,3.)*rise((-yy-2.94)/.48)
    return Raster(z,[-6.,-14.],res),np.array([0.,0.]),np.array([60.,0.])
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    g,a,b=fork_map()
    for objective in ('balanced','rolling_only','baseline'):
        folder=ROOT/'tests'/'fork'/objective;folder.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(folder/'map.npz',z=g.z,origin=g.origin,res=g.res)
        try:
            r=run(g,a,b,folder,objective=objective);print(objective,r['ok'],r['lifts'],r['positive_work_kJ'],r['duration_s'],flush=True)
        except NoRoute as e:print(objective,e,flush=True)
