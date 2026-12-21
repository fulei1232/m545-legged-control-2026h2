"""Learned whole-map routing and feedforward attitude regulation."""
import torch
from torch import nn
from torch.nn import functional as F

from network import StablePolicy, heights, stability_features


def terrain_lanes(z, d, bounds):
    """Evaluate the four rolling tracks and underbody at each longitudinal/lateral station."""
    device = z.device
    lanes = torch.linspace(-10.5, 10.5, 29, device=device)
    stations = torch.linspace(0, 1, 25, device=device)
    xy = torch.stack(torch.broadcast_tensors(d[:,None,None]*stations[None,:,None], lanes[None,None,:]), -1)
    probes = z.new_tensor([[2.42,1.62],[2.42,-1.62],[-2.31,1.26],[-2.31,-1.26],[0,0],[-2.9,1],[-2.9,-1]])
    points = xy[:,:,:,None,:]+probes
    def sample(delta):
        target = points + z.new_tensor([delta, 0.])
        return heights(z, target.flatten(1,2), bounds).reshape(*points.shape[:-1])
    h = sample(0)
    lo, hi = bounds[:,:2], bounds[:,2:]
    outside = ((points<lo[:,None,None,None]) | (points>hi[:,None,None,None])).any(-1).any(-1)
    ahead, behind = sample(.7), sample(-.7)
    rise = (ahead-behind).abs().amax(-1)/1.4
    step = ((ahead+behind)*.5-h).abs().amax(-1)
    wheel = h[...,:4]
    spread = wheel.amax(-1)-wheel.amin(-1)
    twist = (wheel[...,0]+wheel[...,3]-wheel[...,1]-wheel[...,2]).abs()
    return torch.stack([spread,rise,step,twist,(h[...,4:]-wheel.mean(-1,keepdim=True)).amax(-1),outside.float()],1)


def terrain_cost(features):
    spread, slope, edge, twist, floor, outside = features.unbind(1)
    return 1.5*spread+3*slope+10*edge+1.5*twist+12*(floor-.45).relu()+35*(edge-.15).relu()+80*outside


class LanePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.value = nn.Sequential(nn.Conv2d(8,24,3,padding=1), nn.SiLU(),
            nn.Conv2d(24,24,5,padding=4,dilation=2), nn.SiLU(),
            nn.Conv2d(24,24,5,padding=8,dilation=4), nn.SiLU(), nn.Conv2d(24,1,1))

    def values(self, features):
        b, _, s, l = features.shape
        x = torch.linspace(0,1,s,device=features.device)[None,None,:,None].expand(b,1,s,l)
        y = torch.linspace(-1,1,l,device=features.device)[None,None,None,:].expand(b,1,s,l)
        return self.value(torch.cat([features,x,y],1)).squeeze(1)

    def route(self, features, d):
        cost = terrain_cost(features)
        values = self.values(features)
        b, n, lanes = cost.shape
        current = torch.full((b,), lanes//2, dtype=torch.long, device=cost.device)
        batch = torch.arange(b, device=cost.device)
        moves = torch.arange(-1,2,device=cost.device)
        nodes = [current]
        for i in range(1,n):
            choices = current[:,None]+moves
            unavailable = (choices<0)|(choices>=lanes)|((choices-lanes//2).abs()>n-1-i)
            choices = choices.clamp(0,lanes-1)
            score = cost[batch[:,None],i,choices]+values[batch[:,None],i,choices]+.8*moves.abs()
            current = choices[batch,score.masked_fill(unavailable,1e6).argmin(-1)]
            nodes.append(current)
        lane = (torch.stack(nodes,1).float()-lanes//2)*.75
        # Smooth lattice corners before computing wheel steering.
        lane = F.avg_pool1d(F.pad(lane[:,None],(2,2),mode='replicate'),5,stride=1)
        lane = F.interpolate(lane,97,mode='linear',align_corners=True)[:,0]
        t = torch.linspace(0,1,97,device=d.device)
        lane = lane-(1-t)*lane[:,:1]-t*lane[:,-1:]
        xy = torch.stack([d[:,None]*t,lane],-1)
        diff = torch.gradient(xy,dim=1)[0]
        return xy, .55*torch.atan2(diff[...,1],diff[...,0])


class AttitudeWorld(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(20,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,6))

    def forward(self, x):
        out = self.net(x)
        return torch.cat([x[...,:2] + .12*out[...,:2],out[...,2:]],-1)


class LegCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(18,48),nn.SiLU(),nn.Linear(48,4))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, static):
        return .15*self.net(static).tanh()


class TerrainPolicy(StablePolicy):
    def __init__(self, ranked=False):
        super().__init__()
        if ranked:
            self.regulator = nn.Sequential(nn.Linear(39,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
            self.register_buffer('route_mean',torch.zeros(39))
            self.register_buffer('route_std',torch.ones(39))
        self.lanes = LanePolicy()
        self.legs = LegCorrection()
        self.register_buffer('correction_gain',torch.tensor(1.))
        self.register_buffer('route_gain',torch.tensor(1.))

    def forward(self, z, d, bounds, forced=None, descriptors=False):
        old = super().forward(z,d,bounds)
        features = terrain_lanes(z,d,bounds)
        route = self.lanes.route(features,d)
        straight = torch.stack([route[0][...,0],torch.zeros_like(route[1])],-1)
        roll = self.experts[0]
        new = roll(z,d,bounds,path=route)
        direct = roll(z,d,bounds,path=(straight,torch.zeros_like(route[1])))
        candidates = (old,new,direct)
        scores = []
        for p in candidates:
            h = p['h']
            gap = ((p['h1']+p['h0'])*.5-h).relu()
            # Wheel contact geometry is assessed before attitude compensation.
            grade = (p['h1']-p['h0']).abs()/1.7
            wheel_span = h.amax(-1)-h.amin(-1)
            excess = ((h+p['h1']-2*p['h0']).abs()).mean((1,2))
            reach = (wheel_span-.78).relu().amax(-1)
            turn = p['yaw'].diff(dim=1).abs()
            bounds_error = ((p['feet'] < bounds[:,None,None,:2]) | (p['feet'] > bounds[:,None,None,2:])).any(-1).any(-1).any(-1)
            score = 10*wheel_span.amax(-1)+5*wheel_span.mean(-1)+9*grade.amax((1,2))+14*gap.amax((1,2))+22*reach+5*excess+3*turn.sum(-1)+40*turn.amax(-1)+100*bounds_error.float()
            scores.append(score)
        # Preserve a learned single-wheel crossing when its direct geometry fits the limb envelope.
        lift = old['lift'].amax((1,2))
        gap = ((old['h1']+old['h0'])*.5-old['h']).relu()
        cross = (old['mode']==5)&(lift>.45)&(gap.amax((1,2))>.15)&(gap.amax((1,2))<1.0)
        scores[0] = scores[0]-torch.where(cross,32.,0.)
        scores[1] = scores[1]+1.
        flat = (direct['h'].amax(-1)-direct['h'].amin(-1)).amax(-1)<.48
        continuous = ((direct['h1']+direct['h0'])*.5-direct['h']).abs().amax((1,2))<.11
        scores[2] = scores[2]-6*(flat&continuous).float()
        scores = torch.stack(scores,1)
        if descriptors or hasattr(self,'regulator'):
            identity=torch.eye(3,device=z.device)[None].expand(len(d),-1,-1)
            f=torch.cat([torch.stack([stability_features(c) for c in candidates],1),scores[:,:,None],identity],-1)
            if descriptors:
                return f
            reward=self.regulator(((f-self.route_mean)/self.route_std).clamp(-8,8)).squeeze(-1)
            scores=.08*scores-reward
        chosen = scores.argmin(1) if forced is None else torch.full_like(d,forced,dtype=torch.long)
        chosen = torch.where(self.route_gain>0,chosen,0)
        batch = torch.arange(len(d),device=d.device)
        p = {k:torch.stack([c[k] for c in candidates],1)[batch,chosen] for k in old if k not in ('mode','logits')}
        p['mode'] = torch.where(chosen==0,old['mode'],chosen-1)
        rolling = (p['mode']<5)[:,None,None]
        rel = p['h']-p['h'].mean(-1,keepdim=True)
        change = (p['h1']-p['h0'])*p['speed'][...,None]*(.25/1.7)
        static = torch.cat([rel,change,p['q'],p['arm'],p['speed'][...,None],rolling.expand_as(p['speed'][...,None]).float()],-1)
        correction = self.legs(static)*self.correction_gain*rolling
        p['q'] = (p['q']+correction).clamp(z.new_tensor([-.3,-.3,-.81,-.81]),z.new_tensor([.8,.8,.24,.24]))
        p['lift'] = torch.where(rolling,torch.zeros_like(p['lift']),p['lift'])
        return p
