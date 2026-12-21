"""Goal-conditioned whole-map rollout. Coordinates in metres, raster rows increase along +y."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.ndimage import grey_closing, minimum_filter, maximum_filter, map_coordinates

ROOT=Path(__file__).resolve().parent
DELTA=np.array([-6,-5,-4,-2,-1,0,1,2,4,5,6]);BAND=.75
FOOT=np.array([[2.42,1.62],[2.42,-1.62],[-2.31,1.26],[-2.31,-1.26]])
ARM=np.array([1.13,1.13,-1.63,-1.63])
class NoRoute(ValueError):pass

class Raster:
    def __init__(self,z,origin,res):
        self.z=np.asarray(z,float);self.origin=np.array(origin,float);self.res=float(res)
        if self.z.ndim!=2 or min(self.z.shape)<8 or self.origin.shape!=(2,) or not np.isfinite(self.origin).all() or not np.isfinite(self.res) or self.res<=0:raise ValueError('Invalid metric elevation grid')
        n=max(1,int(np.ceil(1.3/self.res)));filled=np.where(np.isfinite(self.z),self.z,0.)
        self.deck=grey_closing(filled,size=(2*n+1,2*n+1))
        self.depth=np.maximum(0,self.deck-filled)
        self.grade=np.hypot(*np.gradient(self.deck,self.res))
        # A rounded tire can approach a sloped bank closer than a square footprint.
        from scipy.ndimage import grey_dilation
        rad=.63;u=np.arange(-int(rad/self.res),int(rad/self.res)+1)*self.res
        rr=u[:,None]**2+u[None,:]**2;kernel=np.sqrt(np.maximum(0.,rad*rad-rr))-rad
        self.rim=grey_dilation(filled,footprint=rr<=rad*rad,structure=kernel)-filled
        self.void=self.depth*(maximum_filter(self.rim,size=2*int(np.ceil(.65/self.res))+1)>.10)
        self.roll_void=maximum_filter(self.void,size=2*max(1,round(.18/self.res))+1)
        self.rock_grade=maximum_filter(self.grade,size=2*int(np.ceil(.65/self.res))+1)
    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as a:return cls(a['z'],a['origin'],a['res'])
    def at(self,field,xy):
        pt=np.asarray(xy);coord=((pt-self.origin)/self.res).reshape(-1,2).T[::-1]
        return map_coordinates(field,coord,order=1,cval=np.nan,prefilter=False).reshape(pt.shape[:-1])
def frame(start,goal):
    a=np.array(start,float);b=np.array(goal,float)
    if a.shape!=(2,) or b.shape!=(2,) or not np.isfinite([a,b]).all():raise ValueError('Invalid endpoints')
    d=np.linalg.norm(b-a)
    if d<4:raise NoRoute('Endpoints too close for the maneuver lattice')
    fw=(b-a)/d;return a,np.array([fw,[-fw[1],fw[0]]]),d
def geometry(s,length,y0,y1):
    k=np.clip(s/length,0,1);diff=y1-y0
    y=y0+diff*k*k*(3.-2*k);angle=np.arctan(diff*6*k*(1-k)/length)
    return y,angle
def wheel_paths(s,y,angle):
    ax=np.array([.27,.27,-.50,-.50]);ay=np.array([.471,-.471,.398,-.398])
    c=np.cos(angle)[...,None];sn=np.sin(angle)[...,None]
    return np.stack([s[...,None]+FOOT[:,0]+ax*(c-1)-ay*sn,y[...,None]+FOOT[:,1]+ax*sn+ay*(c-1)],axis=-1)
def _edges(grid,start,goal,change,band=BAND):
    a,rot,d=frame(start,goal);n=max(1,round(d/10)+change);length=d/n
    # A vehicle maintaining its initial body heading can crab sideways as it moves forward.
    corners=grid.origin+np.array([[0,0],[grid.z.shape[1]-1,0],[0,grid.z.shape[0]-1],[grid.z.shape[1]-1,grid.z.shape[0]-1]])*grid.res
    lat=(corners-a)@rot[1];lanes=band*np.arange(np.floor(lat.min()/band),np.ceil(lat.max()/band)+1)
    center=int(np.argmin(abs(lanes)));L=len(lanes);jumps=DELTA if band==BAND else np.arange(-round(4.5/band),round(4.5/band)+1);idx=np.arange(L)[:,None]+jumps
    dest=np.clip(idx,0,L-1);valid=(dest==idx);s=np.linspace(0,length,int(np.ceil(length/.15))+1)
    y0=lanes[:,None,None];y1=lanes[dest][:,:,None];yy,ang=geometry(s,length,y0,y1)
    ss=np.broadcast_to(s,yy.shape);wh=wheel_paths(ss,yy,ang)
    # Cover the body and both rear outriggers as well as wheel centers.
    probes=np.stack([ss,yy],axis=-1)[...,None,:]+np.array([[-2.9,1.05],[-2.9,-1.05],[0,0],[1.3,.7],[1.3,-.7]])
    feat=[];mask=[];events=[];workobs=[]
    for row in range(n):
        offset=a+rot[0]*row*length;p=wh@rot+offset;body=probes@rot+offset
        h=grid.at(grid.z,p);bank=grid.at(grid.deck,p);dip=grid.at(grid.void,p)
        depthmax=np.nan_to_num(dip,nan=10.).max(2)
        grd=np.nan_to_num(grid.at(grid.grade,p),nan=10.).max((2,3))
        centerz=grid.at(grid.z,body);bodygrade=np.nan_to_num(grid.at(grid.grade,body),nan=10.).max((2,3))
        validmap=np.isfinite(h).all((2,3))&np.isfinite(centerz).all((2,3))&valid
        grade=np.maximum(grd,bodygrade);spread=np.nan_to_num(np.ptp(bank,axis=3),nan=10.).max(2)
        rim=np.nan_to_num(grid.at(grid.rim,p),nan=10.).max(2)
        roll_void=np.nan_to_num(grid.at(grid.roll_void,p),nan=10.).max((2,3))
        rock=np.nan_to_num(grid.at(grid.rock_grade,p),nan=10.).max((2,3))
        base=validmap&(grade<.38)&(spread<.72)&(np.abs(ang).max(2)<.62)
        masks=[];feats=[];ev=[];wf=[]
        for mode in range(3): # roll / lift LF / lift RF
            idxleg=max(0,mode-1);gaps=np.nan_to_num(dip[:,:,:,idxleg],nan=0.)>.085
            begin=s[np.argmax(gaps,axis=2)];end=s[-1-np.argmax(gaps[:,:,::-1],axis=2)]
            nongap=np.delete(depthmax,idxleg,axis=-1).max(2) if mode else depthmax.max(2)
            tire_risk=np.delete(rim,idxleg,axis=-1).max(2) if mode else rim.max(2)
            possible=base&(nongap<.155)&(tire_risk<.105)
            if not mode:possible &= (rock<.60)&(roll_void<.15)
            if mode:
                possible&=(depthmax[:,:,idxleg]>.115)&(end-begin<2.0)&(begin>1.15)&(end<length-1.5)&(abs(y1[:,:,0]-y0[:,:,0])<.01)
            step=float(mode!=0);lateral=np.broadcast_to((y1-y0)[:,:,0]/BAND,possible.shape)
            f=np.stack(np.broadcast_arrays((lateral*BAND/3)**2,grade*3,spread,nongap*3,step,abs(lanes[dest])/max(d,10),step*np.maximum(0,end-begin)/2,np.abs(lateral)*BAND/3),axis=-1)
            height=np.nan_to_num(h).copy()
            if mode:height[:,:,:,idxleg]=np.nan_to_num(bank[:,:,:,idxleg])
            mean=height.mean(3);travel=np.sqrt(np.diff(yy,axis=2)**2+np.diff(s)[None,None,:]**2).sum(2)
            uphill=np.maximum(np.diff(mean,axis=2),0).sum(2)
            relative=height-mean[:,:,:,None]
            articulation=np.abs(np.diff(relative,axis=2)).sum((2,3))
            wf.append(np.stack(np.broadcast_arrays(length/10,travel-length,uphill,articulation,np.abs(ang).max(2),step,step*(end-begin).clip(0,2)),axis=-1))
            masks.append(possible);feats.append(f);ev.append(np.stack([begin,end],axis=-1))
        workobs.append(np.stack(wf,axis=2));feat.append(np.stack(feats,axis=2));mask.append(np.stack(masks,axis=2));events.append(np.stack(ev,axis=2))
    feat=np.nan_to_num(np.array(feat),nan=5,posinf=5,neginf=5)
    mask=np.array(mask);future=np.full((n+1,L),np.inf);future[-1,center]=0.
    for i in reversed(range(n)):
        feasible=np.isfinite(future[i+1,dest]);mask[i]&=feasible[:,:,None]
        # The lookahead counts only feasible lateral moves; the learned policy chooses the maneuver.
        move=np.abs(jumps)[None,:,None]*band*.27+np.array([0,.7,.7])
        total=future[i+1,dest][:,:,None]+move
        future[i]=np.where(mask[i],total,np.inf).min((1,2))
    if not np.isfinite(future[0,center]):raise NoRoute('No feasible forward/crab sequence on this map')
    look=np.minimum(20.,future[1:,dest])[:,:,:,None,None]
    X=np.concatenate([feat,np.broadcast_to(look,(*feat.shape[:-1],1))],axis=-1)
    return SimpleNamespace(features=X,work=np.array(workobs),mask=mask,events=np.array(events),rot=rot,a=a,d=d,length=length,lanes=lanes,dest=dest,center=center,n=n)
def edges(grid,start,goal):
    for band,change in [(BAND,0),(BAND,1),(.25,0),(.25,-1),(.25,1)]:
        try:return _edges(grid,start,goal,change,band)
        except NoRoute:pass
    raise NoRoute('No feasible route in the forward/crab lattice')
def choose(graph,weights):
    lane=graph.center;route=[]
    for i in range(graph.n):
        feat=graph.features[i,lane];score=(feat@weights)
        j,mode=np.unravel_index(np.argmax(np.where(graph.mask[i,lane],score,-np.inf)),score.shape)
        assert graph.mask[i,lane,j,mode]
        nxt=graph.dest[lane,j];route.append((graph.lanes[lane],graph.lanes[nxt],int(mode),*graph.events[i,lane,j,mode]));lane=nxt
    assert lane==graph.center
    return route

def forecast(work,pace):
    turn=work[...,4];step=work[...,5]
    baseline=np.where(turn>np.arctan(4.5/10),45.,36.)
    # Limit fast cornering. The arm needs lead time to slew before the wheel leaves the bank.
    fast=np.where(step>0,32.,np.where(turn>.50,39.,np.where(turn>.29,33.,26.)))
    slow=np.where(step>0,40.,np.where(turn>.50,46.,38.))
    seconds=(baseline,fast,slow)[pace]
    base=np.maximum(1.,work@np.load(ROOT/'work.npy'))
    adjust=np.array([0.,0.,0.])
    if (ROOT/'pace.npy').exists():adjust=np.load(ROOT/'pace.npy')[pace]
    energy=base*(1.+adjust[0]+adjust[1]*turn+adjust[2]*step)
    return seconds,energy
def efficient(graph,rolling_only=False):
    work=graph.work;valid=graph.mask.copy();choice=[];n,l=valid.shape[:2]
    if rolling_only:valid[:,:,:,1:]=False
    # Equal normalized weights. Reference scales are one typical 10 m rolling primitive.
    vs=np.full(l,np.inf);vs[graph.center]=0.
    actor=np.load(ROOT/'global_actor.npy')
    predictions=[forecast(work,p) for p in range(3)]
    local=np.stack([.5*energy/90.+.5*duration/36. for duration,energy in predictions],axis=-1)
    for i in reversed(range(n)):
        total=local[i]+vs[graph.dest][:,:,None,None]
        # Learned navigation preference breaks numerical ties only.
        total=total-1e-7*np.clip(graph.features[i]@actor,-100,100)[...,None]
        total=np.where(valid[i,...,None],total,np.inf)
        vs=total.reshape(l,-1).min(1);choice.append(total.reshape(l,-1).argmin(1))
    if not np.isfinite(vs[graph.center]):raise NoRoute("No all-rolling route in the selected lattice")
    lane=graph.center;route=[];paces=[]
    for i,policy in enumerate(reversed(choice)):
        j,m,p=np.unravel_index(policy[lane],(*valid.shape[2:],3));nxt=graph.dest[lane,j]
        route.append((graph.lanes[lane],graph.lanes[nxt],int(m),*graph.events[i,lane,j,m]))
        paces.append(int(p));lane=nxt
    return route,paces
