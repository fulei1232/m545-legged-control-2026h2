"""Train the route selector from matched MuJoCo rollouts. No physical rollouts at inference."""
import sys,time,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from inference import WholePlanner
from network import StablePolicy
from physics import case,replay,Raster
from oblique import oblique

def hillside(seed):
    rng=np.random.default_rng(seed);d=rng.uniform(28,42);res=.18
    x,y=np.meshgrid(np.arange(-7,d+7,res),np.arange(-15,15.01,res))
    side=(-1)**seed
    center=rng.uniform(.41,.61)*d
    z=rng.uniform(1.45,2.0)*np.exp(-.5*((x-center)/rng.uniform(3.1,4.5))**2-.5*((y-side*rng.uniform(.7,2.2))/rng.uniform(2.6,3.7))**2)
    z+=.14*np.sin(.37*x+.21*y)*np.clip((x-2)/4,0,1)
    return Raster(z,[-7,-15],res),np.array([0.,0.]),np.array([d,0.])

def make_case(seed,group):
    if group=='hill':return hillside(seed)
    if group=='oblique':return oblique(seed)
    return case(seed,group)

class Candidate:
    def __init__(self,ref):self.ref=ref
    def plan(self,*args):return self.ref

def examples(seed0,n):
    return [(seed0+i,('random','rough','oblique','cross','hill')[i%5]) for i in range(n)]

model=None
def collect(args):
    global model
    file,seed,group=args
    torch.set_num_threads(1)
    if model is None:
        model=WholePlanner(file);net=StablePolicy();net.load_state_dict(model.net.state_dict(),strict=False);model.net=net.eval()
    g,a,b=make_case(seed,group);z,d,bb,rot=model.observation(g.z,g.origin,g.res,a,b)
    with torch.no_grad():
        f=lambda x:torch.as_tensor(x,dtype=torch.float32)
        proposals,feats=model.net.proposals(f(z)[None,None],f([d]),f(bb)[None])
        rows=[]
        for i in range(6):
            pred={k:v[:,i] for k,v in proposals.items()};pred['mode']=torch.tensor([i])
            ref=model.decode(pred,rot,a,b,time.perf_counter())
            r=replay(g,a,b,Candidate(ref));r['offset']=float(np.abs((ref['xy']-a)@rot[1]).max());rows.append(r)
    return dict(seed=seed,group=group,x=feats[0].tolist(),trials=rows)

def reward(r):
    peak=r.get('peak_deg',50);rms=r.get('rms_tilt_deg',20)
    return r['score']+9*r['ok']-.55*peak-1.1*rms-.7*max(0,peak-10)

def run(file,out):
    out.mkdir(exist_ok=True,parents=True);tic=time.monotonic()
    with ProcessPoolExecutor(30) as pool:
        for name,begin,n in [('training',1762000,320),('validation',1785000,75)]:
            data=list(pool.map(collect,[(file,s,g) for s,g in examples(begin,n)],chunksize=1))
            (out/(name+'.json')).write_text(json.dumps(data))
            print(name,n,'wall',round(time.monotonic()-tic,1),flush=True)
    train=json.loads((out/'training.json').read_text());valid=data
    best=None
    for rank in range(4):
        dev=f'cuda:{rank}';torch.manual_seed(8900+rank)
        net=StablePolicy().to(dev);net.load_state_dict(torch.load(file,weights_only=True,map_location=dev),strict=False)
        f=lambda a:torch.tensor(a,device=dev,dtype=torch.float32)
        x=f([r['x'] for r in train]);rv=f([[reward(t) for t in r['trials']] for r in train]);v=f([r['x'] for r in valid])
        net.feature_mean.copy_(x.mean((0,1)));net.feature_std.copy_(x.flatten(0,1).std(0).clamp(min=.02))
        x=((x-net.feature_mean)/net.feature_std).clamp(-8,8);v=((v-net.feature_mean)/net.feature_std).clamp(-8,8)
        adv=(rv-rv.mean(1,keepdim=True)).clamp(-45,45)
        opt=torch.optim.AdamW(net.ranking.parameters(),lr=.0018,weight_decay=.03)
        for j in range(850):
            scores=net.ranking(x).squeeze(2);logp=scores.log_softmax(1);pi=logp.exp()
            loss=-(pi*adv).sum(1).mean()+.12*(pi*logp).sum(1).mean()+.12*torch.nn.functional.smooth_l1_loss(scores-scores.mean(1,keepdim=True),adv/2)
            opt.zero_grad();loss.backward();opt.step()
            if j in (99,249,499,849):
                acts=net.ranking(v).squeeze(2).argmax(1).tolist()
                selected=[r['trials'][a] for r,a in zip(valid,acts)]
                key=np.mean([reward(r) for r in selected]);ok=sum(r['ok'] for r in selected)
                if best is None or key>best[0]:
                    best=(key,rank,j+1,ok);torch.save(net.cpu().state_dict(),out/'whole.pt');net.to(dev)
    (out/'training_summary.json').write_text(json.dumps(dict(train_maps=len(train),physical_rollouts=6*len(train),validation_maps=len(valid),validation_rollouts=len(valid)*6,best=best,seconds=time.monotonic()-tic)))
    print(best,flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
