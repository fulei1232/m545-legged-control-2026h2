"""Fit an offline contextual bandit to measured returns from randomized ledge climbs."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from platform_shape import sample,elevation,observe
from platform_skill import execute,OPTIONS,SOFT_LANDING

START={'train':5300000,'validation':6300000,'test':7300000}


def reward(r):
    return (48*r['stable']+22*r['parked']+min(r['progress'],8)*.45-
            18*max(0,r['peak_vz']-.25)-3*max(0,r['peak_az']-2.5)-
            .7*max(0,r['peak_tilt']-5)-min(30,r['other_kN'])-
            min(20,r['wheel_air_ticks'])*2-.035*r['seconds']-.002*r['work_kJ'])


def shard(task):
    split,folder,start,stop,extend=task
    file=folder/f'{start}.json'
    if file.exists() and file.with_suffix('.npz').exists():return
    rows=[];states=[];offset=0
    for seed in range(start,stop):
        c=sample(seed,split);z,x,y=elevation(c);obs=observe(z,x,y)
        actions=np.arange(len(OPTIONS))
        if extend:actions=np.array(list(SOFT_LANDING))
        if split=='train':
            actions=np.random.default_rng(seed+353).choice(actions,2 if extend else 3,replace=False)
        for a in actions:
            r,t=execute(c,int(a),record=True)
            # Store synchronized 5 Hz training trajectories. The native contact audit runs at 200 Hz.
            data=np.column_stack([t[k] for k in ('t','phase','qpos','control','on_deck','wheel_kN','tilt_deg','vz','az','bucket_deck_kN','bucket_floor_kN')])[::4].astype('f')
            states.append(data);rows.append(dict(case=c,seed=seed,obs=obs.tolist(),action=int(a),start=offset,n=len(data),result=r))
            offset+=len(data)
    tmp=file.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,trajectory=np.concatenate(states));tmp.replace(file.with_suffix('.npz'))
    tmp=file.with_suffix('.tmp');tmp.write_text(json.dumps(rows,ensure_ascii=False,default=np.generic.item));tmp.replace(file)


def read(folder):
    return [r for f in sorted(folder.glob('*.json')) for r in json.loads(f.read_text())]


def choose(z,x,y,weights):
    with np.load(weights,allow_pickle=False) as w:
        obs=(observe(z,x,y)-w['mean'])/w['std']
        a=np.maximum(0,obs@w['w0'].T+w['b0'])
        a=np.maximum(0,a@w['w1'].T+w['b1'])
        score=a@w['w2'].T+w['b2']
    return int(np.argmax(score))


def fit_seed(task):
    folder,previous,rank=task
    import torch
    from torch import nn
    from torch.nn import functional as F
    data=read(folder/'train');val=read(folder/'validation')
    if previous:
        data+=read(previous/'train');val+=read(previous/'validation')
    val.sort(key=lambda r:(r['seed'],r['action']))
    if len(val)!=len({r['seed'] for r in val})*len(OPTIONS):raise ValueError('Incomplete validation action grid')
    def tensors(rows,dev):
        x=torch.tensor([r['obs'] for r in rows],dtype=torch.float32,device=dev)
        y=torch.tensor([np.clip(reward(r['result']),-80,85) for r in rows],dtype=torch.float32,device=dev)
        a=torch.tensor([r['action'] for r in rows],device=dev)
        return x,y,a
    best=None
    dev=f'cuda:{rank}';torch.manual_seed(39700+rank)
    tr,ret,actions=tensors(data,dev);v,vr,va=tensors(val,dev)
    mean=tr.mean(0);std=tr.std(0).clamp(min=.04);tr=(tr-mean)/std;v=(v-mean)/std
    net=nn.Sequential(nn.Linear(8,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,len(OPTIONS))).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=.0015)
    for it in range(3200):
        idx=torch.randint(len(tr),(512,),device=dev)
        prediction=net(tr[idx]).gather(1,actions[idx,None]).squeeze(1)
        loss=F.smooth_l1_loss(prediction,ret[idx]/15,beta=1.)
        opt.zero_grad();loss.backward();opt.step()
        if it in (399,799,1399,2199,3199):
            with torch.no_grad():
                k=len(OPTIONS);choice=net(v[::k]).argmax(1)
                assert torch.equal(va.reshape(-1,k)[0],torch.arange(k,device=dev))
                utility=vr.reshape(-1,k).gather(1,choice[:,None]).mean().item()
            if best is None or utility>best[0]:
                best=(utility,rank,it+1)
                params={'mean':mean.cpu().numpy(),'std':std.cpu().numpy()}
                for j,layer in enumerate(net[::2]):
                    params[f'w{j}']=layer.weight.detach().cpu().numpy()
                    params[f'b{j}']=layer.bias.detach().cpu().numpy()

    return best,params,len(data),len(val),len({r['seed'] for r in data}),sum(r['n'] for r in data)


def train(folder,previous=None):
    import multiprocessing
    tasks=[(folder,previous,i) for i in range(4)]
    with ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('spawn')) as pool:
        models=list(pool.map(fit_seed,tasks))
    best,params,ntrain,nval,nmaps,frames=max(models,key=lambda m:m[0][0])
    np.savez(folder/'platform_policy.npz',**params)
    (folder/'fit.json').write_text(json.dumps(dict(best=best,seeds=[m[0] for m in models],train_episodes=ntrain,
        validation_episodes=nval,train_maps=nmaps,saved_train_frames=frames)))
    print(best,flush=True)


def check_one(task):
    folder,seed=task
    c=sample(seed,'test');z,x,y=elevation(c)
    a=choose(z,x,y,folder/'platform_policy.npz')
    pred,_=execute(c,a);roll,_=execute(c,0)
    return dict(seed=seed,case=c,chosen=a,new=pred,rolling=roll)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path);ap.add_argument('stage',choices=['collect','fit','test'])
    ap.add_argument('--train',type=int,default=2048);ap.add_argument('--validation',type=int,default=128)
    ap.add_argument('--test',type=int,default=320);ap.add_argument('--workers',type=int,default=36)
    ap.add_argument('--extend',type=Path,help='Reuse the eight original profiles and collect soft landings')
    args=ap.parse_args();folder=args.folder;folder.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    if args.stage=='collect':
        for split,n in [('train',args.train),('validation',args.validation)]:
            sub=folder/split;sub.mkdir(exist_ok=True)
            tasks=[(split,sub,i,min(i+4,START[split]+n),bool(args.extend)) for i in range(START[split],START[split]+n,4)]
            with ProcessPoolExecutor(args.workers) as pool:
                for i,_ in enumerate(pool.map(shard,tasks)):
                    if (i+1)%64==0:print(split,4*(i+1),round(time.monotonic()-start),flush=True)
    elif args.stage=='fit':train(folder,args.extend)
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            rows=list(pool.map(check_one,[(folder,START['test']+i) for i in range(args.test)],chunksize=2))
        (folder/'test.json').write_text(json.dumps(rows,default=np.generic.item))
        print('test',len(rows),round(time.monotonic()-start),flush=True)
