from concurrent.futures import ProcessPoolExecutor
from grounds import make
from run_map import *
def one(args):
    name,g,a,b,obj=args;folder=ROOT/'tests'/name/obj;folder.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(folder/'map.npz',z=g.z,origin=g.origin,res=g.res)
    try:
        r=run(g,a,b,folder,objective=obj)
    except NoRoute as e:
        r=dict(ok=False,no_route=str(e));(folder/'report.json').write_text(json.dumps(r))
    print(name,obj,[r.get(k) for k in ('ok','lifts','positive_work_kJ','duration_s','enderr_m')],flush=True)
    return name,obj,r
if __name__=='__main__':
    import os
    grid,a,b=make(1,True);path=plan(grid,a,b);side=np.sign(path[4][1]['y1']) or -1
    altered=make(1,True,blocked=side)[0]
    healed=grid.z.copy();xs=grid.origin[0]+np.arange(grid.z.shape[1])*grid.res;sel=(xs>32)&(xs<40);healed[:,sel]=grid.deck[:,sel]
    examples=[('base',grid,a,b),('closed',altered,a,b),('reverse',grid,b,a),('filled',Raster(healed,grid.origin,grid.res),a,b),('flat',make(1,True,flat=True)[0],a,b)]
    prev=ROOT/'original.npz'
    if prev.exists():examples.append(('previous',Raster.load(prev),a,b))
    jobs=[(*case,obj) for case in examples for obj in ('baseline','balanced')]
    with ProcessPoolExecutor(int(os.environ.get('WORKERS','3'))) as p:data=list(p.map(one,jobs))
    (ROOT/'comparisons.json').write_text(json.dumps(data,indent=2))
