"""One seed fixes the road geometry, ground, friction and actuator lag."""
from pathlib import Path
from functools import lru_cache
import numpy as np

HERE=Path(__file__).resolve().parent
X=np.linspace(-26,56,329)
Y=np.linspace(-27,37,257)
xx,yy=np.meshgrid(X,Y)

def rise(x):
    return .5-.5*np.cos(np.pi*np.clip(x,0,1))

def bump(s,c,w):
    return .5+.5*np.cos(np.pi*np.clip(abs(s-c)/w,0,1))

class Road:
    def __init__(self,seed):
        rng=np.random.default_rng(seed)
        # Two or three independently sized bends, with a short tangent between them.
        self.finish=rng.uniform(32,38)
        ds=.1
        self.ss=s=np.arange(-32,80,ds)
        yaw=np.zeros_like(s)
        pos=rng.uniform(2.5,5)
        sign=rng.choice([-1.,1.])
        for j in range(rng.integers(2,4)):
            radius=rng.uniform(7.7,13)
            angle=np.clip(rng.uniform(.35,.88),.23,1.04-sign*yaw[-1])
            yaw+=sign*np.clip((s-pos)/radius,0,angle)
            pos+=angle*radius+rng.uniform(1,4)
            sign*=-1
        self.yaw=yaw
        mid=(yaw[:-1]+yaw[1:])*.5
        self.xy=np.vstack(([0.,0.],np.cumsum(ds*np.c_[np.cos(mid),np.sin(mid)],axis=0)))
        self.xy-=self.xy[np.argmin(abs(s))].copy()
        # Map each terrain column to road coordinates with its local tangent.
        cx=self.xy[:,0]
        c=np.interp(X,cx,s)
        a=np.interp(X,cx,yaw)
        dy=yy-np.interp(X,cx,self.xy[:,1])
        along=c+dy*np.sin(a)
        across=dy*np.cos(a)
        self.uv=np.column_stack((along.ravel(),across.ravel())).astype('f')
        n=across;s=along
        z=rng.uniform(.25,.65)*(rise((s-3)/8)-rise((s-24)/9))
        self.banks=[];self.pits=[]
        for k,center in enumerate((10.,22.,31.)):
            bank=sign*(-1)**k*rng.uniform(4,10)
            self.banks.append(float(bank))
            z+=np.tan(np.deg2rad(bank))*bump(s,center+rng.uniform(-2,2),rng.uniform(5,8))*2.6*np.tanh(n/2.6)
        for center in np.linspace(7,32,rng.integers(3,7)):
            depth=rng.uniform(.08,.23)
            self.pits.append(float(depth))
            lateral=rng.uniform(-2.15,2.15)
            z-=depth*bump(s,center+rng.uniform(-1.4,1.4),rng.uniform(1.35,3))*np.exp(-((n-lateral)/rng.uniform(.85,1.65))**2)
        z+=rng.uniform(.07,.19)*bump(s-rng.uniform(-.55,.55)*n,rng.uniform(12,28),rng.uniform(1.55,2.8))*np.exp(-(n/4)**4)
        z-=.027*np.exp(-((abs(n)-1.45)/.6)**2)*rise((s-3)/5)
        for _ in range(4):
            theta,scale,phase=rng.uniform(-np.pi,np.pi),rng.uniform(.45,1.1),rng.uniform(0,2*np.pi)
            z+=rng.uniform(.015,.047)*np.sin(scale*(np.cos(theta)*xx+np.sin(theta)*yy)+phase)
        z*=rise((np.hypot(xx,yy)-3.0)/2.0)*rise((xx-X[0])/4)*rise((X[-1]-xx)/4)*rise((yy-Y[0])/4)*rise((Y[-1]-yy)/4)
        self.height=z
        self.friction=rng.uniform(.68,1.)
        self.lag=rng.uniform(.08,.15)
        assert z.min()>-2 and z.max()<7

    def route(self):
        return self.xy[(self.ss>=0)&(self.ss<=self.finish)][::5].round(2).tolist()

    def station(self,x,y):
        j=int(np.searchsorted(self.xy[:,0],x).clip(0,len(self.xy)-1))
        dx,dy=x-self.xy[j,0],y-self.xy[j,1]
        a=self.yaw[j]
        return self.ss[j]+dx*np.cos(a)+dy*np.sin(a), -dx*np.sin(a)+dy*np.cos(a)

road=lru_cache(maxsize=3)(Road)
