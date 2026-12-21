import numpy as np
from map_graph import Raster
def rise(x):return .5-.5*np.cos(np.pi*np.clip(x,0,1))
def slab(x,c,w):return rise((w/2+.10-np.abs(x-c))/.20)
def make(seed,display=False,blocked=False,flat=False):
    rng=np.random.default_rng(seed);res=.125 if display else .25;length=70
    xs=np.arange(-6,length+6.01,res);ys=np.arange(-13,13.01,res);x,y=np.meshgrid(xs,ys)
    z=(.19*np.sin(x*.22)+.11*np.sin(.34*y+.16*x)+.06*np.cos(.51*x-.2*y))*rise((x-2)/4)
    if flat:z*=0.
    else:
        for cell in range(1,length//10-1):
            if not display and rng.random()<.42:continue
            xc=cell*10+rng.uniform(4.8,7.3)
            if display and cell==3 or not display and rng.random()<.48:
                side=1 if display else rng.choice([-1,1]);cy=0 if display else rng.choice([-3.,-1.5,0.,1.5,3.])
                lateral=(y-cy)*side
                z-=rng.uniform(.5,.85)*slab(x,xc,rng.uniform(.8,1.35))*rise((lateral-1.40)/.13)*rise(((4.6 if display else 10)-lateral)/.35)
                z+=.95*slab(x,xc+.1,3.1)*rise((-lateral-(3.05 if display else 2.05))/.45)
            else:
                if display and cell not in (1,5):continue
                cy=(0. if cell==1 else -1.5) if display else rng.uniform(-3.8,3.8)
                ry=(1.0 if cell==1 else 2.5) if display else rng.uniform(1.3,3.4)
                if blocked and cell==1:
                    z+=1.35*slab(x,xc,4.5)*rise((float(blocked)*y-.2)/.7)
                z+=1.15*slab(x,xc,4.5)*slab(y,cy,2*ry)
    a=np.array([0.,0.]);b=np.array([float(length),0.]);return Raster(z,[xs[0],ys[0]],res),a,b

def ridge_map():
    x,y=np.meshgrid(np.arange(-6,46.01,.125),np.arange(-13,13.01,.125))
    height=1.4*np.exp(-.5*((x-19)/4.6)**2-.5*((y-1.7)/3.5)**2)
    return Raster(height,[-6,-13],.125)
