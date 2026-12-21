"""A one-decision map-conditioned actor. No route rollouts, search, or feedback during planning."""
from pathlib import Path
from itertools import product
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import map_coordinates, gaussian_filter1d
import torch
from torch import nn
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
D=44.;DT=.05
X=np.arange(-4,48.01,.5);Y=np.arange(-14,14.01,.5)
X0=-.09568014230401782;Y0=.0005148924436042557
WLOC=np.array([[2.46538,1.62014],[2.46718,-1.62011],[-2.26186,1.26120],[-2.26241,-1.26175]])
Q0=np.array([.35,.35,-.316,-.316]);ARM=np.array([1.13,1.13,-1.63,-1.63])
def rise(x):return .5-.5*np.cos(np.pi*np.clip(x,0,1))
def site(seed):
    rng=np.random.default_rng(seed)
    sign=rng.choice([-1,1]);p=rng.uniform(-1,1,18)
    def ground(x,y):
        y=sign*y
        z=(.145+.024*p[4])*np.tanh(y/5)*5*rise((x-3)/5)*rise((21-x)/6)
        z+=(.48+.08*p[5])*rise((x-6)/9)*rise((38-x)/9)
        for cx,cy,rx,ry,dep in [(15+.9*p[0],.85+.8*p[1],3.28+.24*p[6],2.8,1.58),(28+p[2],-4.0+.85*p[3],3.2,2.65,1.58),(24,9+.6*p[7],3.3,2.1,1.35),(7,-10.8,3.1,2.5,1.1),(38,9.2,3.4,2.6,1.45),(36,-10.6,3.6,2.7,1.3)]:
            rr=np.sqrt(((x-cx)/rx)**2+((y-cy)/ry)**2);z-=dep*rise((1.19-rr)/.52)
        for cx,cy,rx,ry,h in [(13,11,4.6,2.5,1.65),(22,-12,4,2.8,1.85),(31,13,5,2.6,1.55),(42,-8,3,3,1.3)]:
            z+=h*np.exp(-((x-cx)/rx)**2-((y-cy)/ry)**2)
        z-=(.21+.035*p[9])*np.exp(-((x-31-p[10]-.34*y)/1.5)**2)*(.66+.34*np.cos(1.05*y+p[11]))
        z-=(.23+.035*p[12])*np.exp(-((x-35+.6*p[13]+.32*y)/1.4)**2)*(.73+.27*np.sin(1.14*y+p[14]))
        z+=.14*np.exp(-((x-33-.12*y)/1.2)**2)
        z+=(.052*np.sin(1.14*y+.36*x+p[15])+.035*np.cos(1.3*x-.57*y+p[16]))*rise((x-4)/3)*rise((41-x)/4)
        return z*rise((x-3)/2)
    return ground
def getmap(seed):
    return site(seed)(*np.meshgrid(X,Y)).astype('f')
# Smooth motion primitives span both sides, several bend radii and several exit headings.
ACTIONS=np.array([[sg*(-a*.67),sg*(-a),sg*b,sg*end] for sg,a,b,end in product((-1,1),(4.1,4.85,5.6,6.35,7.1),(0.,1.25,2.5,3.75),(-.4,1.2))],dtype='f')
class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Flatten(),nn.Linear(15*27,128),nn.Tanh(),nn.Linear(128,96),nn.Tanh())
        self.route=nn.Linear(96,len(ACTIONS));self.legs=nn.Linear(96,4);self.critic=nn.Linear(96,1)
        nn.init.zeros_(self.legs.bias);nn.init.normal_(self.legs.weight,std=.006)
    def forward(self,grid):
        h=self.enc(F.avg_pool2d(grid.unsqueeze(1),4,stride=4,ceil_mode=True))
        return self.route(h),self.legs(h),self.critic(h)[:,0]
def spline(a):
    return CubicSpline(np.linspace(0,D,6),np.r_[0,ACTIONS[a],0]+Y0,bc_type=((1,0.),(1,0.)))
def heights(grid,x,y):
    return map_coordinates(grid,[(y-Y[0])/.5,(x-X[0])/.5],order=1,mode='nearest',prefilter=False)
def decode(grid,a,raw,theta=None):
    sp=spline(a);xx=np.linspace(0,D,512);arc=np.r_[0.,np.cumsum(np.hypot(np.diff(xx),np.diff(sp(xx))))]
    dur=np.ceil((arc[-1]/.72+2.8)/DT)*DT;t=np.arange(round((dur+4)/DT))*DT
    env=rise(t/2.8)*rise((dur-t)/2.8);v=env*arc[-1]/(np.sum(env)*DT);x=np.interp(np.r_[0.,np.cumsum(v[:-1])*DT],arc,xx)
    y=sp(x);yaw=np.arctan(sp(x,1));k=sp(x,2)/(1+sp(x,1)**2)**1.5
    co=np.cos(yaw)[:,None];si=np.sin(yaw)[:,None];wx=x[:,None]+X0+co*WLOC[:,0]-si*WLOC[:,1];wy=y[:,None]+si*WLOC[:,0]+co*WLOC[:,1]
    # The wheel centre moves around the steering axis; at large steer this matters at pit edges.
    steer=np.arctan2(k[:,None]*WLOC[:,0],1-k[:,None]*WLOC[:,1])
    lever_x=np.array([.27,.27,-.50,-.50]);lever_y=np.array([.471,-.471,.398,-.398])
    dx=(np.cos(steer)-1)*lever_x-np.sin(steer)*lever_y-.08*v[:,None]
    dy=np.sin(steer)*lever_x+(np.cos(steer)-1)*lever_y
    wx+=co*dx-si*dy;wy+=si*dx+co*dy
    h=gaussian_filter1d(heights(grid,wx,wy),1.5,axis=0,mode='nearest')
    gain=.67+.47*np.tanh(raw);dz=.045+.045*rise(x[:,None]/4)*rise((D-x[:,None])/4)+gain*(h.mean(1,keepdims=True)-h)
    # A feed-forward residual uses only the planned route and mapped wheel heights.
    sign=np.array([1.,-1.,-1.,1.]);lat=np.array([1.,-1.,1.,-1.]);fore=np.array([1.,1.,-1.,-1.])
    ds=np.gradient(h,DT,axis=0);active=rise(x/3)*rise((D-x)/3)
    features=np.column_stack((np.ones(len(t)),k/.15,(k/.15)**3,np.gradient(k,DT)*35,
        h@sign/.65,h@lat/1.1,h@fore/.9,ds@sign/.35,ds@lat/.45,ds@fore/.45,
        k/.15*(h@lat/.8),k/.15*(h@fore/.8),np.abs(k)/.16))
    features=active[:,None]*np.clip(features,-2.5,2.5)
    if theta is not None:dz+=.080*np.tanh(features@theta)[:,None]*sign
    dz=np.clip(dz,-.307,.399)
    # Enforce leg slew directly in trajectory space at 20 Hz.
    for i in range(1,len(t)):dz[i]=np.minimum(np.maximum(dz[i],dz[i-1]-.30*DT),dz[i-1]+.30*DT)
    q=Q0+dz/ARM
    rot=k[:,None]*WLOC[:,0];fwd=1-k[:,None]*WLOC[:,1]
    return dict(t=t,x=x+X0,y=y,yaw=yaw,curvature=k,v=v,leg=q,features=features,steer=np.arctan2(rot,fwd),wheel=v[:,None]*np.hypot(rot,fwd)/.6296,gain=gain,action=np.array(a),drive_end=np.array(dur))
@torch.inference_mode()
def predict(net,grid):
    out,mu,_=net(torch.from_numpy(grid[None]));return decode(grid,int(out.argmax()),mu[0].numpy(),getattr(net,"physics_theta",None))
