"""Distil constrained lane costs, fit M545 dynamics, then improve the leg policy through it."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from learn import terrain
from terrain_policy import TerrainPolicy, AttitudeWorld, terrain_lanes, terrain_cost


def scene_batch(n, device):
    z, d, bounds = terrain(n,device,hard=True)
    x = torch.linspace(0,1,161,device=device)[None,None,:]
    y = torch.linspace(0,1,89,device=device)[None,:,None]
    x = bounds[:,0,None,None]+x*(bounds[:,2]-bounds[:,0])[:,None,None]
    y = bounds[:,1,None,None]+y*(bounds[:,3]-bounds[:,1])[:,None,None]
    rand = lambda: torch.rand(n,1,1,device=device)
    env = ((x-2)/4).clamp(0,1)*((d[:,None,None]-x-2)/4).clamp(0,1)
    style = rand()
    bank = (.55*rand()-.275)*y
    gap = ((.6+rand()-(x-(.3+.4*rand())*d[:,None,None]-.12*y).abs())/.22).clamp(0,1)
    gap *= (((y-(rand()-.5)*13).abs()-1.7-1.35*rand())/.35).clamp(0,1)
    crossed = torch.zeros_like(z[:,0])
    for j in range(1,5):
        crossed += (rand()*2.8-1.4)*torch.exp(-.5*((x-d[:,None,None]*j/5)/(1.1+1.9*rand()))**2-.5*((y-(rand()-.5)*8)/(1+2*rand()))**2)
    z = torch.where((style<.22)[:,None], (.20*z[:,0]+env*bank)[:,None], z)
    z = torch.where(((style>=.22)&(style<.5))[:,None], (.18*z[:,0]-env*gap*(.6+.8*rand()))[:,None], z)
    return z+(env*crossed*(style>.67))[:,None], d, bounds


def teacher(cost):
    b,n,l = cost.shape
    lane = torch.arange(l,device=cost.device)-l//2
    future = 4*lane.abs().expand(b,-1).float()
    values = [future]
    for i in reversed(range(1,n)):
        local = cost[:,i]+future
        pad = F.pad(local,(1,1),value=1e4)
        future = torch.minimum(local, .8+torch.minimum(pad[:,:-2],pad[:,2:]))
        values.append(future)
    values = torch.stack(values[::-1],1)
    return (values-values.amin(-1,keepdim=True)).clamp(max=45.)


def read_data(folder, dev):
    rows, starts, offset = [], [], 0
    for file in sorted(folder.glob('*.npz')):
        with np.load(file) as data:
            arr = data['rows']; lengths=data['lengths']
        assert np.isfinite(arr).all() and lengths.sum()==len(arr)
        rows.append(arr)
        for length in lengths:
            if length>=4:
                starts.append(np.arange(offset,offset+length-3))
            offset+=length
    return torch.as_tensor(np.concatenate(rows),device=dev), torch.as_tensor(np.concatenate(starts),device=dev)


def train(rank, folder, base, data, updates):
    torch.set_num_threads(1)
    dev=f'cuda:{rank}';torch.cuda.set_device(rank)
    torch.manual_seed(65990+rank)
    tic=time.monotonic()
    net=TerrainPolicy().to(dev)
    net.load_state_dict(torch.load(base,map_location=dev,weights_only=True),strict=False)
    opt=torch.optim.AdamW(net.lanes.parameters(),lr=.0014)
    stats={}
    for step in range(updates):
        z,d,bounds=scene_batch(64,dev)
        inputs=terrain_lanes(z,d,bounds)
        y=teacher(terrain_cost(inputs))
        pred=net.lanes.values(inputs)
        loss=F.smooth_l1_loss(pred,y)+.5*F.smooth_l1_loss(pred.diff(dim=-1),y.diff(dim=-1))
        opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        v=terrain_lanes(*scene_batch(128,dev));truth=teacher(terrain_cost(v))
        stats.update(lane_mae=float((net.lanes.values(v)-truth).abs().mean()), map_draws=64*updates)
    print(rank,'route',stats,flush=True)
    while not (data/'valid'/'summary.json').exists():
        time.sleep(3)
    rows,starts=read_data(data/'train',dev)
    valid,vstarts=read_data(data/'valid',dev)
    world=AttitudeWorld().to(dev)
    opt=torch.optim.AdamW(world.parameters(),lr=.0015)
    horizon=torch.arange(4,device=dev)
    def rollout(batch):
        angle=batch[:,0,:2]; ys=[]
        for x in batch.unbind(1):
            out=world(torch.cat([angle,x[:,2:20]],1))
            angle=out[:,:2]
            ys.append(out)
        return torch.stack(ys,1)
    for step in range(2200):
        idx=starts[torch.randint(len(starts),(512,),device=dev)]
        batch=rows[idx[:,None]+horizon]
        pred=rollout(batch)
        loss=F.smooth_l1_loss(pred[:,:,:2]*25,batch[:,:,20:22]*25)+.14*F.binary_cross_entropy_with_logits(pred[:,:,2:],batch[:,:,22:])
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(world.parameters(),4);opt.step()
    with torch.no_grad():
        idx=vstarts[torch.linspace(0,len(vstarts)-1,8192,device=dev).long()]
        batch=valid[idx[:,None]+horizon];out=rollout(batch)
        stats['heldout_1s_axis_mae_deg']=torch.rad2deg((out[:,-1,:2]-batch[:,-1,20:22]).abs().mean(0)).tolist()
        stats['heldout_persistence_1s_axis_mae_deg']=torch.rad2deg((batch[:,0,:2]-batch[:,-1,20:22]).abs().mean(0)).tolist()
    world.requires_grad_(False)
    opt=torch.optim.AdamW(net.legs.parameters(),lr=.0008)
    for step in range(1200):
        idx=starts[torch.randint(len(starts),(512,),device=dev)]
        batch=rows[idx[:,None]+horizon]
        angle=batch[:,0,:2];cost=angle.new_zeros(())
        for x in batch.unbind(1):
            static=x[:,2:20]
            change=net.legs(static)*static[:,-1:]
            q=(static[:,8:12]+change).clamp(x.new_tensor([-.3,-.3,-.81,-.81]),x.new_tensor([.8,.8,.24,.24]))
            u=torch.cat([static[:,:8],q,static[:,12:]],1)
            out=world(torch.cat([angle,u],1));angle=out[:,:2]
            cost=cost+angle.square().mean()*400+change.square().mean()*1.2+.045*(1-out[:,2:].sigmoid()).mean()
        opt.zero_grad();cost.backward();torch.nn.utils.clip_grad_norm_(net.legs.parameters(),3);opt.step()
    stats.update(seed=65990+rank,world_updates=2200,policy_updates=1200,world_horizon_s=1.,seconds=time.monotonic()-tic)
    torch.save(net.cpu().state_dict(),folder/f'seed{rank}.pt')
    torch.save(world.cpu().state_dict(),folder/f'world{rank}.pt')
    (folder/f'seed{rank}.json').write_text(json.dumps(stats))
    print(rank,'done',stats,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('rank',type=int);ap.add_argument('folder',type=Path);ap.add_argument('base');ap.add_argument('data',type=Path)
    ap.add_argument('--updates',type=int,default=2048)
    a=ap.parse_args();a.folder.mkdir(parents=True,exist_ok=True)
    train(a.rank,a.folder,a.base,a.data,a.updates)
