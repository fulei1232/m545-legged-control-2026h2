"""Amortized whole-horizon policy. Coordinates in the A-to-B frame, metres/radians."""
import torch
from torch import nn
from torch.nn import functional as F

def heights(z, points, bounds):
    lo, hi = bounds[:, :2], bounds[:, 2:]
    uv = 2*(points-lo[:, None, None])/(hi-lo)[:, None, None]-1
    return F.grid_sample(z, uv, align_corners=True, padding_mode='border')[:,0]

def smooth(x):
    return x.square()*(3-2*x)

class Planner(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(3,16,5,2,2),nn.SiLU(),nn.Conv2d(16,32,5,2,2),nn.SiLU(),
            nn.Conv2d(32,48,3,2,1),nn.SiLU(),nn.AdaptiveAvgPool2d((4,6)),nn.Flatten(),nn.Linear(1152,96),nn.SiLU())
        self.route=nn.Linear(96,3*17)
        self.selector=nn.Linear(96,3)
        self.joints=nn.Sequential(nn.Conv1d(20,48,5,padding=2),nn.SiLU(),nn.Conv1d(48,48,5,padding=2),
                                  nn.SiLU(),nn.Conv1d(48,17,3,padding=1))
        nn.init.normal_(self.route.weight,std=.005);nn.init.zeros_(self.route.bias)
        nn.init.zeros_(self.joints[-1].bias);self.joints[-1].bias.data[4:8]=-3
        self.register_buffer('foot',torch.tensor([[2.42,1.62],[2.42,-1.62],[-2.31,1.26],[-2.31,-1.26]]))
        self.register_buffer('arm',torch.tensor([1.13,1.13,-1.63,-1.63]))
        self.register_buffer('q0',torch.tensor([.35,.35,-.316,-.316])+.045/self.arm)
        self.register_buffer('arm0',torch.tensor([0.,-1.18,1.86,.02]))
        self.register_buffer('adapter',torch.zeros(9))
    def forward(self,z,d,bounds,all_modes=False,wide=False,path=None):
        if path is not None:
            xy,yaw=path
            delta=torch.gradient(xy,dim=1)[0]
            course=torch.atan2(delta[...,1],delta[...,0])
            return self.joint_reference(z,d,bounds,xy,yaw,course,None)
        b=len(z); dev=z.device
        # Positional channels tell the network where A and B are in the raster.
        xx=torch.linspace(0,1,z.shape[-1],device=dev)[None,None,None,:]
        yy=torch.linspace(0,1,z.shape[-2],device=dev)[None,None,:,None]
        x=(bounds[:,0,None,None,None]+xx*(bounds[:,2]-bounds[:,0])[:,None,None,None])/d[:,None,None,None]
        y=(bounds[:,1,None,None,None]+yy*(bounds[:,3]-bounds[:,1])[:,None,None,None])/10
        feat=self.encoder(torch.cat([z-z.mean((2,3),keepdim=True),x.expand_as(z),y.expand_as(z)],1))
        logits=self.selector(feat); raw=self.route(feat).reshape(b,3,17)
        ids=torch.arange(3,device=dev)[None,:].expand(b,-1) if all_modes else logits.argmax(-1)[:,None]
        if wide:
            ids=torch.tensor([0,1,2,1,2],device=dev)[None].expand(b,-1)
        raw=raw.gather(1,ids[...,None].expand(-1,-1,17)).flatten(0,1)
        count=ids.shape[1];d=d.repeat_interleave(count);z=z.repeat_interleave(count,0);bounds=bounds.repeat_interleave(count,0)
        t=torch.linspace(0,1,97,device=dev);phase=t[None,:]
        knot=torch.linspace(0,1,7,device=dev)
        # Three learned modes start straight or biased left/right; every interior knot can move.
        amp=torch.tensor([0.,3.,-3.],device=dev)[ids.flatten()]
        offset=6*torch.tanh(raw[:,:5])+amp[:,None]*torch.sin(torch.pi*knot[1:-1])**2+self.adapter[0]
        if wide:
            offset=offset*torch.tensor([1.,1.,1.,1.95,1.95],device=dev).repeat(b)[:,None]
        offset=F.pad(offset,(1,1));long=F.pad(torch.tanh(raw[:,5:10])*3,(1,1))
        ix=(t*6).long().clamp(max=5);frac=smooth(t*6-ix)
        def interp(v):
            val=v[:,ix]*(1-frac)+v[:,ix+1]*frac
            if wide:
                # Interior slope continuity avoids six stop-and-turn commands along a single bend.
                m=F.pad((v[:,2:]-v[:,:-2])*.5,(1,1));u=t*6-ix
                val=val+m[:,ix]*u*(1-u).square()-m[:,ix+1]*u.square()*(1-u)
            return val
        xy=torch.stack([d[:,None]*phase+interp(long),interp(offset)],-1)
        diff=torch.gradient(xy,dim=1)[0];course=torch.atan2(diff[...,1],diff[...,0])
        yaw=course+.5*interp(torch.tanh(raw[:,10:17]))
        return self.joint_reference(z,d,bounds,xy,yaw,course,logits)

    def joint_reference(self,z,d,bounds,xy,yaw,course,logits):
        t=torch.linspace(0,1,xy.shape[1],device=z.device)
        phase=t[None,:]
        c,s=yaw.cos(),yaw.sin();fx,fy=self.foot.T
        feet=xy[:,:,None]+torch.stack([c[:,:,None]*fx-s[:,:,None]*fy,s[:,:,None]*fx+c[:,:,None]*fy],-1)
        h=heights(z,feet,bounds)
        ahead=torch.stack([c,s],-1)[:,:,None,:]
        h1=heights(z,feet+ahead*.85,bounds);h0=heights(z,feet-ahead*.85,bounds)
        # The decoder can use prospective wheel tracks but has no contact or simulator observations.
        avg=h.mean(-1,keepdim=True)
        inp=torch.cat([h-avg,h1-avg,h0-avg,h1-h0,course.sin()[...,None],yaw.sin()[...,None],
                       phase.expand_as(yaw)[...,None],d[:,None,None].expand(-1,len(t),1)/40],-1)
        j=self.joints(inp.transpose(1,2)).transpose(1,2)
        lift=(j[:,:,4:8]+self.adapter[2]).sigmoid()
        q=self.q0+.48*(j[:,:,:4]+self.adapter[3:7]).tanh()-lift*.54/self.arm
        q=torch.maximum(torch.minimum(q,q.new_tensor([.8,.8,.24,.24])),q.new_tensor([-.30,-.30,-.81,-.81]))
        hip=.16*j[:,:,8:12].tanh()
        arm=self.arm0+torch.stack([2.55*(j[:,:,12]+self.adapter[7]).tanh(),.14*j[:,:,13].tanh(),
                                   .42*j[:,:,14].tanh(),.40*(j[:,:,15]+self.adapter[8]).sigmoid()],-1)
        speed=.32+.54*(j[:,:,16]+self.adapter[1]).sigmoid()
        return dict(xy=xy,yaw=yaw,h=h,h0=h0,h1=h1,feet=feet,q=q,lift=lift,hip=hip,arm=arm,speed=speed,logits=logits)

def expert_features(p):
    """Map-only descriptors of a proposed whole trajectory for the learned return gate."""
    h=p['h'];dip=(torch.maximum(p['h0'],p['h1'])-h).relu()
    bank=(h[:,:,[0,2]].mean(-1)-h[:,:,[1,3]].mean(-1)).abs()
    width=p['xy'][:,:,1].abs();angle=p['yaw'].diff(dim=1).abs()
    return torch.cat([dip.amax(1),dip.mean(1),dip.amax(-1).mean(1,keepdim=True),
        (dip>.18).float().mean(1),bank.amax(1,keepdim=True),bank.mean(1,keepdim=True),
        width.amax(1,keepdim=True),angle.sum(1,keepdim=True),angle.amax(1,keepdim=True),
        p['lift'].amax(1),p['arm'][:,:,0].abs().amax(1,keepdim=True)],-1)

class ReturnGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(46));self.register_buffer('scale',torch.ones(46))
        self.score=nn.Sequential(nn.Linear(46,24),nn.Tanh(),nn.Linear(24,2))
    def forward(self,x):return self.score(((x-self.mean)/self.scale).clamp(-6,6))

class WholePolicy(nn.Module):
    def __init__(self):
        super().__init__();self.experts=nn.ModuleList([Planner(),Planner()]);self.gate=ReturnGate()
    @property
    def foot(self):return self.experts[0].foot
    def forward(self,z,d,bounds):
        candidates=[p(z,d,bounds) for p in self.experts]
        scores=self.gate(torch.cat([expert_features(p) for p in candidates],-1))
        chosen=scores.argmax(-1);batch=torch.arange(len(z),device=z.device)
        result={k:torch.stack([p[k] for p in candidates],1)[batch,chosen] for k in candidates[0]}
        result['expert']=chosen
        return result

def stability_features(p):
    h=p['h'];bank=(h[:,:,[0,2]].mean(-1)-h[:,:,[1,3]].mean(-1)).abs()
    fore=(h[:,:,:2].mean(-1)-h[:,:,2:].mean(-1)).abs()
    route=p['xy'];s=route.diff(dim=1).norm(dim=-1).clamp(min=.01)
    yaw=p['yaw'].diff(dim=1).abs();leg=p['q'].diff(dim=1).abs()
    core=expert_features(p)
    # Include grade and curvature peaks and the elevation left uncompensated by the planned leg angles.
    arm=h.new_tensor([1.13,1.13,-1.63,-1.63]);rest=h.new_tensor([.35,.35,-.316,-.316])+.045/arm
    base=h+(p['q']-rest)*arm
    rt=(base[:,:,[0,2]].mean(-1)-base[:,:,[1,3]].mean(-1)).abs()
    pt=(base[:,:,:2].mean(-1)-base[:,:,2:].mean(-1)).abs()
    extra=[bank.amax(1),fore.mean(1),fore.amax(1),rt.mean(1),rt.amax(1),pt.mean(1),pt.amax(1),
        (yaw/s).amax(1),s.sum(1),leg.mean((1,2)),leg.amax((1,2)),h.diff(dim=1).abs().mean((1,2))]
    return torch.cat([core,torch.stack(extra,dim=1)],dim=1)

class StablePolicy(WholePolicy):
    def __init__(self):
        super().__init__()
        self.register_buffer('grade_weight',torch.zeros(()));self.register_buffer('feature_mean',torch.zeros(36));self.register_buffer('feature_std',torch.ones(36))
        self.ranking=nn.Sequential(nn.Linear(36,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))

    def proposals(self,z,d,bounds):
        roll=self.experts[0](z,d,bounds,wide=True);cross=self.experts[1](z,d,bounds)
        proposals={k:torch.cat([roll[k].unflatten(0,(len(z),5)),cross[k][:,None]],dim=1) for k in roll if k!='logits'}
        flat={k:v.flatten(0,1) for k,v in proposals.items()}
        flags=torch.zeros(len(z),6,1,device=z.device);flags[:,-1]=1
        feats=torch.cat([stability_features(flat).unflatten(0,(len(z),6)),flags],-1)
        return proposals,feats

    def grade_cost(self,proposals):
        h=proposals['h']
        bank=h+(torch.maximum(proposals['h0'],proposals['h1'])-h).relu()*proposals['lift']
        height=bank.mean(-1)
        extra_ascent=(height.diff(dim=-1).relu().sum(-1)-(height[:,:,-1]-height[:,:,0]).relu()).clamp(min=0)
        spread=(bank.amax(-1)-bank.amin(-1)).amax(-1)
        return 6*extra_ascent+4*spread

    def forward(self,z,d,bounds):
        proposals,features=self.proposals(z,d,bounds)
        scores=self.ranking(((features-self.feature_mean)/self.feature_std).clamp(-8,8)).squeeze(-1)
        choice=(scores-self.grade_weight*self.grade_cost(proposals)).argmax(1)
        result={k:v[torch.arange(len(choice),device=z.device),choice] for k,v in proposals.items()}
        result['mode']=choice
        return result
