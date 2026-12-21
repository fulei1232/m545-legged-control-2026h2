from concurrent.futures import ProcessPoolExecutor
from grounds import make
from run_map import *
def one(case):
    name,grid,a,b=case;folder=ROOT/'results'/name;folder.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(folder/'map.npz',z=grid.z,origin=grid.origin,res=grid.res)
    try:
        r=run(grid,a,b,folder);print(name,r['ok'],round(r['enderr_m'],3),[(s['mode'],s['y1'],round(s['support_kN'],1),s['ok']) for s in r['sections']],flush=True);return r
    except NoRoute as e:
        r=dict(start=a.tolist(),goal=b.tolist(),no_route=str(e));(folder/'report.json').write_text(json.dumps(r));print(name,r,flush=True);return r
if __name__=='__main__':
    g,a,b=make(1,display=True);base=plan(g,a,b);side=np.sign(base[4][1]['y1']) or -1
    detour=make(1,True,blocked=side)[0];flat=make(1,True,flat=True)[0]
    healed=Raster(g.z.copy(),g.origin,g.res)
    xs=g.origin[0]+np.arange(g.z.shape[1])*g.res;sel=(xs>32)&(xs<40)
    healed.z[:,sel]=g.deck[:,sel];healed=Raster(healed.z,g.origin,g.res)
    oldfile=ROOT.parent/'one_leg_mixed'/'continuous_run'/'run.npz'
    tests=[('base',g,a,b),('closed',detour,a,b),('reverse',g,b,a),('filled',healed,a,b),('flat',flat,a,b)]
    if oldfile.exists(): tests.append(('previous',Raster(np.load(oldfile)['ground'],[-6.,-9.],.125),a,b))
    with ProcessPoolExecutor(4) as p:rs=list(p.map(one,tests))
