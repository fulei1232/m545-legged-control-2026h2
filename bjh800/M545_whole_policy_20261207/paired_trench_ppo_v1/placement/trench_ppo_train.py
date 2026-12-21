"""On-policy PPO for wheel lift, bucket support force and axle speed in MuJoCo."""
import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from trench_rl import forward
from trench_support import survey, simulation, crossing

KEYS=('w1','b1','w2','b2','w3','b3')
STD=np.array([.28,.26,.32],dtype=np.float32)
ROOT=Path(__file__).resolve().parent/'results'/'trench_ppo'


def terrain(seed):
    if seed<0:
        return dict(width=.48,depth=.72,bank_rise=(0.,.05,.10)[-seed-1],skew=0.)
    rng=np.random.default_rng(seed)
    return dict(width=rng.uniform(.38,.58),depth=rng.uniform(.45,1.0),
                bank_rise=rng.uniform(0.,.12),skew=rng.uniform(-.018,.018),
                station=rng.uniform(6.8,7.2))


def rollout(task):
    seed,weights,sample_seed,*placements=task
    rng=np.random.default_rng(sample_seed)
    obs=[];raw=[];rewards=[]
    def act(x):
        mu=forward(x,weights)
        a=mu if sample_seed is None else mu+STD*rng.standard_normal(3).astype(np.float32)
        obs.append(x);raw.append(a);rewards.append(0.)
        return np.tanh(a)
    g=survey(**terrain(seed));w=simulation(g)
    st=crossing(g,w=w,paired=True,lift=.22,force_target=23000.,speed=.14,policy=act if weights is not None else None,placement=placements[0] if placements else (0.,0.,0.))
    base=w.m.body('BASE').id
    work=0.;last_x=w.d.qpos[0];last_phase=0
    while True:
        try:t,p,i,load,forces,v=next(st)
        except StopIteration as end:
            r=end.value[0];break
        d=w.d
        kj=np.maximum(0,d.actuator_force*d.actuator_velocity).sum()*.00005
        work+=kj
        if rewards:
            rewards[-1]+=.5*(d.qpos[0]-last_x)-.0009-.001*kj
            if p in (3,4):
                tilt=np.degrees(np.arccos(np.clip(d.xmat[base,8],-1,1)))
                bottoms=d.sensordata[4:16].reshape(4,3)[i:i+2,2]-.6296
                rewards[-1]-=.002*tilt+.035*np.abs(bottoms-w.targets[i]).mean()
            if p==6 and last_phase==5:rewards[-1]+=2.
        last_x=d.qpos[0];last_phase=p
    if rewards:rewards[-1]+=6. if r['ok'] else -7.
    summary=dict(seed=int(seed),ok=bool(r['ok']),seconds=r['seconds'],tilt=r['peak_tilt'],
                 az=r['peak_az'],work_kJ=work,steps=r['committed_substeps'],unsafe=r['unsupported_ticks'],
                 failure=r['reason'],margin=r['min_margin_m'],peak_sole=[v if np.isfinite(v) else None for v in r['peak_sole_m']],
                 crossed=r['crossed_unloaded'],decisions=len(obs))
    return summary,np.asarray(obs,dtype='f').reshape(-1,16),np.asarray(raw,dtype='f').reshape(-1,3),np.asarray(rewards,dtype='f')


def evaluate(pool,weights,seeds):
    return [row[0] for row in pool.map(rollout,[(int(seed),weights,None) for seed in seeds])]


def score(rows):
    anchors=sum(r['ok'] for r in rows if r['seed']<0)
    wins=[r for r in rows if r['ok'] and r['seed']>=0]
    cost=np.mean([r['seconds']+.04*r['work_kJ']+4*r['tilt'] for r in wins]) if wins else 1e6
    return anchors,len(wins),-float(cost)


def save_npz(path,**data):
    temp=path.with_suffix('.tmp.npz');np.savez_compressed(temp,**data);temp.replace(path)


def load_weights(path):
    with np.load(path,allow_pickle=False) as data:return tuple(data[k] for k in KEYS)


def dump(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False))


def fit(rank,epochs,batch,workers):
    import torch
    from torch import nn
    torch.set_num_threads(1);torch.manual_seed(34201+rank)
    dev=torch.device('cuda',rank);torch.cuda.set_device(dev)
    def network(outputs):
        return nn.Sequential(nn.Linear(16,48),nn.Tanh(),nn.Linear(48,48),nn.Tanh(),nn.Linear(48,outputs)).to(dev)
    actor=network(3);value=network(1)
    nn.init.zeros_(actor[-1].weight);nn.init.zeros_(actor[-1].bias)
    opt=torch.optim.Adam([{'params':actor.parameters(),'lr':.00035},{'params':value.parameters(),'lr':.0015}])
    noise=torch.tensor(STD,device=dev)
    def frozen():
        return tuple(x for layer in actor if isinstance(layer,nn.Linear) for x in (
            layer.weight.detach().cpu().numpy().T.copy(),layer.bias.detach().cpu().numpy().copy()))
    folder=ROOT/f'seed_{rank}';folder.mkdir(parents=True,exist_ok=True)
    best=None;history=[];start=time.monotonic()
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn')) as pool:
        for epoch in range(epochs):
            weights=frozen()
            ids=1000000+rank*100000+epoch*batch+np.arange(batch)
            results=list(pool.map(rollout,[(int(i),weights,int(i+5000000)) for i in ids]))
            rows=[r[0] for r in results]
            x,a,r=[np.concatenate([ep[i] for ep in results]) for i in (1,2,3)]
            lens=np.array([len(ep[1]) for ep in results])
            save_npz(folder/f'rollout_{epoch:03}.npz',seed=ids,length=lens,obs=x,action_raw=a,reward=r)
            X,A,R=[torch.as_tensor(arr,device=dev) for arr in (x,a,r)]
            with torch.no_grad():
                old_logp=torch.distributions.Normal(actor(X),noise).log_prob(A).sum(1)
                V=value(X).flatten();adv=np.empty(len(x),dtype='f');v=V.cpu().numpy()
                offset=0
                for n in lens:
                    next_v=acc=0.
                    for j in range(offset+n-1,offset-1,-1):
                        acc=r[j]+.985*next_v-v[j]+.985*.94*acc
                        adv[j]=acc;next_v=v[j]
                    offset+=n
                adv=torch.as_tensor(adv,device=dev);returns=adv+V
                advantage=(adv-adv.mean())/(adv.std()+1e-6)
            for _ in range(5):
                for idx in torch.randperm(len(X),device=dev).split(128):
                    logp=torch.distributions.Normal(actor(X[idx]),noise).log_prob(A[idx]).sum(1)
                    ratio=(logp-old_logp[idx]).exp()
                    ga=advantage[idx]
                    policy_loss=-torch.minimum(ratio*ga,ratio.clamp(.8,1.2)*ga).mean()
                    loss=policy_loss+.5*nn.functional.smooth_l1_loss(value(X[idx]).flatten(),returns[idx])
                    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(list(actor.parameters())+list(value.parameters()),.8);opt.step()
            entry=dict(epoch=epoch+1,rollouts=len(rows),decisions=len(x),substeps=sum(b['steps'] for b in rows),
                       successes=sum(b['ok'] for b in rows),device=torch.cuda.get_device_name(dev),
                       duration_s=time.monotonic()-start)
            if epoch in {0,epochs//4-1,epochs//2-1,3*epochs//4-1,epochs-1}:
                w=frozen();val=evaluate(pool,w,[-1,-2,-3,*range(6100000,6100012)])
                quality=score(val);entry['validation']=quality
                save_npz(folder/f'actor_{epoch+1:03}.npz',**dict(zip(KEYS,w)))
                if best is None or quality>best:
                    best=quality;save_npz(folder/'best.npz',**dict(zip(KEYS,w)))
                    dump(folder/'validation_best.json',dict(epoch=epoch+1,rows=val))
            history.append(entry);dump(folder/'history.json',history)
            print(json.dumps(entry),flush=True)


def finish(workers):
    paths=[ROOT/f'seed_{i}'/'best.npz' for i in range(4)]
    val_seeds=[-1,-2,-3,*range(6200000,6200032)]
    with ProcessPoolExecutor(workers) as pool:
        choices=[evaluate(pool,load_weights(path),val_seeds) for path in paths]
        best=max(range(4),key=lambda i:score(choices[i]))
        weights=load_weights(paths[best]);dump(ROOT/'selection.json',dict(rank=best,candidates=choices))
        seeds=[-1,-2,-3,*range(7300000,7300096)]
        baseline=evaluate(pool,None,seeds);trained=evaluate(pool,weights,seeds)
    save_npz(ROOT/'actor.npz',**dict(zip(KEYS,weights)))
    dump(ROOT/'test.json',dict(rank=best,baseline=baseline,trained=trained))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rank',type=int);p.add_argument('--epochs',type=int,default=16)
    p.add_argument('--batch',type=int,default=24);p.add_argument('--workers',type=int,default=9)
    args=p.parse_args()
    if args.rank is None:finish(args.workers)
    else:fit(args.rank,args.epochs,args.batch,args.workers)
