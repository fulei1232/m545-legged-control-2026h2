"""Learn expected episodic return from matched executions of the three planning alternatives."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from torch.nn import functional as F

from terrain_bench import layout, GROUPS, replay, Candidate, summary, np
from inference import WholePlanner
from terrain_guard import contact_plan
from terrain_policy import TerrainPolicy

base=None


def physical(arg):
    global base
    file,seed=arg
    torch.set_num_threads(1)
    if base is None:
        base=WholePlanner(file)
    grid,a,b=layout(seed,GROUPS[seed%len(GROUPS)])
    local,d,bounds,rot=base.observation(grid.z,grid.origin,grid.res,a,b)
    to_tensor=lambda v:torch.as_tensor(v,dtype=torch.float32)
    inputs=to_tensor(local)[None,None],to_tensor([d]),to_tensor(bounds)[None]
    with torch.inference_mode():
        features=base.net(*inputs,descriptors=True)[0].tolist()
        outcomes=[]
        for i in range(3):
            try:
                pred=base.net(*inputs,forced=i)
                ref=base.decode(pred,rot,a,b,time.perf_counter())
                contact_plan(ref,grid.z,grid.origin,grid.res,base.net.foot.numpy())
                r=replay(grid,a,b,Candidate(ref))
            except (ValueError,AssertionError) as e:
                r=dict(ok=False,reason=str(e))
            outcomes.append(r)
    return dict(seed=seed,x=features,outcomes=outcomes)


def utility(r):
    if 'peak_deg' not in r:
        return -48.
    peak=r['peak_deg']
    return (18*r['ok']+10*(r['ok'] and peak<=5)+4*r['arrived']-
            1.5*r['rms_tilt_deg']-.7*peak-.8*max(0,peak-7)-.026*r['work_kj']-.048*r['time_s']-3*min(6,r['contact_ticks']))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('folder',type=Path);ap.add_argument('base')
    a=ap.parse_args();a.folder.mkdir(parents=True,exist_ok=True)
    tic=time.monotonic()
    for split,start,n in [('fit',3620000,1536),('valid',3720000,128)]:
        file=a.folder/(split+'.json')
        if not file.exists():
            with ProcessPoolExecutor(34) as pool:
                rows=list(pool.map(physical,[(a.base,s) for s in range(start,start+n)],chunksize=2))
            file.write_text(json.dumps(rows))
        print(split,n,time.monotonic()-tic,flush=True)
    train=json.loads((a.folder/'fit.json').read_text());valid=json.loads((a.folder/'valid.json').read_text())
    best=None
    for rank in range(4):
        dev=f'cuda:{rank}';torch.manual_seed(38100+rank)
        net=TerrainPolicy(ranked=True).to(dev)
        net.load_state_dict(torch.load(a.base,map_location=dev,weights_only=True),strict=False)
        tensor=lambda v:torch.tensor(v,dtype=torch.float32,device=dev)
        x=tensor([t['x'] for t in train]);v=tensor([t['x'] for t in valid])
        y=tensor([[utility(r) for r in t['outcomes']] for t in train])
        net.route_mean.copy_(x.mean((0,1)));net.route_std.copy_(x.flatten(0,1).std(0).clamp(min=.02))
        x=((x-net.route_mean)/net.route_std).clamp(-8,8);v=((v-net.route_mean)/net.route_std).clamp(-8,8)
        raw=tensor([t['x'] for t in valid])[:,:,35]
        opt=torch.optim.AdamW(net.regulator.parameters(),lr=.0018,weight_decay=.02)
        adv=(y-y.mean(1,keepdim=True)).clamp(-45,45)
        for j in range(950):
            scores=net.regulator(x).squeeze(-1)
            logp=scores.log_softmax(1)
            loss=-(logp.exp()*adv).sum(1).mean()+.18*(logp.exp()*logp).sum(1).mean()+.20*F.smooth_l1_loss(scores-scores.mean(1,keepdim=True),adv/2)
            opt.zero_grad();loss.backward();opt.step()
            if j in (199,399,699,949):
                idx=(net.regulator(v).squeeze(-1)-.08*raw).argmax(1).tolist()
                chosen=[t['outcomes'][i] for t,i in zip(valid,idx)]
                key=np.mean([utility(r) for r in chosen])
                if best is None or key>best[0]:
                    best=(float(key),rank,j+1,summary(chosen));torch.save(net.cpu().state_dict(),a.folder/'ranked.pt');net.to(dev)
    (a.folder/'selection.json').write_text(json.dumps(dict(best=best,seconds=time.monotonic()-tic)))
    print(best,flush=True)
