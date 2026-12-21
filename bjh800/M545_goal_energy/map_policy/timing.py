from concurrent.futures import ProcessPoolExecutor
from run_map import *
PAIRS=[(.89,.95),(.95,1.08),(1.03,.95),(1.07,1.00),(1.10,.95),(1.,1.15),(1.05,1.13),(.93,1.16)]
def one(ab):
    g=Raster.load(ROOT/'original.npz');folder=ROOT/'timing'/('_'.join(str(x) for x in ab));d=run(g,[0,0],[70,0],folder,timing=ab)
    print(ab,d['ok'],d['positive_work_kJ'],d['duration_s'],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as p:list(p.map(one,PAIRS))
