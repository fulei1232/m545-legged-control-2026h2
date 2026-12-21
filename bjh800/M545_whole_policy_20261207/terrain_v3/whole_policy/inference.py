from pathlib import Path
import sys,time
import numpy as np
import torch
from scipy.ndimage import map_coordinates
from network import Planner, WholePolicy, StablePolicy
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'map_policy'))

class WholePlanner:
    def __init__(self,weights,device='cpu'):
        self.device=device
        state=torch.load(weights,map_location=device,weights_only=True)
        self.terrain_policy='lanes.value.0.weight' in state
        if self.terrain_policy:
            from terrain_policy import TerrainPolicy
            self.net=TerrainPolicy(ranked='route_mean' in state).to(device)
            if 'support_trim' in state:
                self.net.register_buffer('support_trim',torch.zeros_like(state['support_trim']))
        else:
            self.net=(StablePolicy() if 'feature_mean' in state else WholePolicy() if 'gate.mean' in state else Planner()).to(device)
        self.net.load_state_dict(state);self.net.eval()
    @staticmethod
    def observation(z,origin,res,a,b):
        z=np.asarray(z);a=np.asarray(a,float);b=np.asarray(b,float);origin=np.asarray(origin)
        if z.ndim!=2 or min(z.shape)<2 or res<=0 or not np.isfinite(z).all() or not np.isfinite([a,b,origin]).all():raise ValueError('invalid elevation grid or points')
        d=np.linalg.norm(b-a)
        if d<.20 or np.any(np.minimum(a,b)<origin) or np.any(np.maximum(a,b)>origin+(np.array(z.shape[::-1])-1)*res):raise ValueError('invalid endpoints')
        axis=(b-a)/d;rot=np.array([axis,[-axis[1],axis[0]]])
        upper=origin+(np.array(z.shape[::-1])-1)*res
        corners=(np.array([origin,upper,[origin[0],upper[1]],[upper[0],origin[1]]])-a)@rot.T
        lo,hi=corners.min(0),corners.max(0)
        x,y=np.meshgrid(np.linspace(lo[0],hi[0],161),np.linspace(lo[1],hi[1],89))
        pixels=((np.stack([x,y],-1)@rot+a-origin)/res)
        local=map_coordinates(z,[pixels[...,1],pixels[...,0]],order=1,mode='nearest',prefilter=False)
        return local,d,np.r_[lo,hi],rot
    @torch.inference_mode()
    def plan(self,z,origin,res,a,b):
        start=time.perf_counter()
        local,d,bounds,rot=self.observation(z,origin,res,a,b)
        a=np.asarray(a);b=np.asarray(b);axis=rot[0]
        def tensor(x):return torch.as_tensor(x,dtype=torch.float32,device=self.device)
        pred=self.net(tensor(local)[None,None],tensor([d]),tensor(bounds)[None])
        ref=self.decode(pred,rot,a,b,start)
        if self.terrain_policy:
            from terrain_guard import contact_plan
            ref['support_trim']=bool(getattr(self.net,'support_trim',False))
            contact_plan(ref,np.asarray(z),np.asarray(origin),res,self.net.foot.cpu().numpy())
            ref['ms']=(time.perf_counter()-start)*1000
        return ref

    def decode(self,pred,rot,a,b,start):
        axis=rot[0]
        rolling='mode' in pred and int(pred['mode'][0])<5
        def arr(k):return pred[k][0].cpu().numpy().astype(float)
        xy=arr('xy')@rot+a;xy[[0,-1]]=[a,b];yaw=np.unwrap(arr('yaw')+np.arctan2(axis[1],axis[0]))
        v=arr('speed');length=np.linalg.norm(np.diff(xy,axis=0),axis=1)
        station=np.r_[0,np.cumsum(length)]
        v=np.minimum(v,np.sqrt(np.maximum(0,.75*np.minimum(station,station[-1]-station))))
        interval=2*length/np.maximum(.02,v[1:]+v[:-1])
        leg_time=np.max(np.abs(np.diff(arr('q'),axis=0)),axis=1)/.24
        arm_time=np.max(np.abs(np.diff(arr('arm'),axis=0))/[.42,.22,.32,.24],axis=1)
        if rolling:
            interval=np.maximum(interval,np.abs(np.diff(yaw))/.18)
        times=np.r_[0,np.cumsum(np.maximum.reduce([interval,leg_time,arm_time]))]
        dt=.05;t=np.arange(int(np.ceil(times[-1]/dt))+1)*dt
        def interp(vals):return np.stack([np.interp(t,times,col) for col in vals.T],1)
        path=interp(xy);angles=np.interp(t,times,yaw);u=np.zeros((len(t),20))
        u[:,:8:2]=interp(arr('q'));u[:,12:16]=interp(arr('hip'));u[:,16:]=interp(arr('arm'))
        bodyvel=np.diff(path,axis=0,append=path[-1:])/dt
        c,s=np.cos(angles),np.sin(angles);omega=np.diff(angles,append=angles[-1])/dt
        feet=self.net.foot.cpu().numpy()
        vx=(bodyvel[:,0]*c+bodyvel[:,1]*s)[:,None]-omega[:,None]*feet[:,1]
        vy=(-bodyvel[:,0]*s+bodyvel[:,1]*c)[:,None]+omega[:,None]*feet[:,0]
        steer=np.clip((np.arctan2(vy,vx)+np.pi/2)%np.pi-np.pi/2,-.79,.79)
        u[:,8:12]=steer;u[:,1:8:2]=(vx*np.cos(steer)+vy*np.sin(steer))/.6296
        return dict(stabilized_roll=rolling,route_mode=int(pred['mode'][0]) if 'mode' in pred else None,xy=path,yaw=angles,t=t,joints=u,lift=interp(arr('lift')),gear=np.where(np.sum(bodyvel[:-1]*np.c_[c[:-1],s[:-1]],axis=1)<0,-1,1),
                    maneuvers=[],segments=[],ms=(time.perf_counter()-start)*1000)
