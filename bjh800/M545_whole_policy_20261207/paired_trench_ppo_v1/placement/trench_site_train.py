"""Offline contextual bandit for the approach and bucket placement of the PPO controller."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from trench_rl import PLACEMENTS,site_features,forward
from trench_ppo_train import rollout,terrain,load_weights,save_npz,dump,KEYS,score
from trench_support import survey

OUT=Path(__file__).resolve().parent/'results'/'trench_ppo'
PPO=Path(__file__).resolve().parents[1]/'map_policy'/'results'/'trench_ppo'


def feature(seed):
    return site_features(survey(**terrain(seed)))


def utility(r):
    return (12. if r['ok'] else -8.+.5*len(r['crossed']))-.035*r['tilt']-.0007*r['work_kJ']-.001*r['seconds']


def fit_rank(args):
    import torch
    from torch import nn
    rank,features,labels,ntrain=args
    torch.set_num_threads(1);torch.cuda.set_device(rank);torch.manual_seed(17011+rank)
    device=torch.device('cuda',rank)
    net=nn.Sequential(nn.Linear(5,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,len(PLACEMENTS))).to(device)
    x=torch.tensor(features,device=device);y=torch.tensor(labels,device=device)
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    best=None
    for update in range(1300):
        idx=torch.randint(ntrain,(64,),device=device)
        loss=nn.functional.smooth_l1_loss(net(x[idx]),y[idx]);opt.zero_grad();loss.backward();opt.step()
        if update in (99,299,599,899,1299):
            with torch.no_grad():
                q=net(x[ntrain:]);selected=q.argmax(1)
                gain=y[ntrain:].gather(1,selected[:,None]).mean().item()
                weights=tuple(v for layer in net if isinstance(layer,nn.Linear) for v in
                              (layer.weight.detach().cpu().numpy().T.copy(),layer.bias.detach().cpu().numpy().copy()))
                if best is None or gain>best[0]:best=(gain,update+1,weights)
    return best


def main(workers):
    stamp=time.monotonic();OUT.mkdir(exist_ok=True,parents=True)
    selected=json.loads((PPO/'selection.json').read_text())['rank']
    weights=load_weights(PPO/f'seed_{selected}'/'best.npz')
    train=list(range(8100000,8100160));validation=[-1,-2,-3,*range(8200000,8200032)];ids=train+validation
    jobs=[(s,weights,None,p) for s in ids for p in PLACEMENTS]
    with ProcessPoolExecutor(workers) as pool:
        rows=[]
        for r,*_ in pool.map(rollout,jobs):
            rows.append(r)
            if len(rows)%120==0:print('placement rollouts',len(rows),'/',len(jobs),flush=True)
        dump(OUT/'site_rollouts.json',rows)
        x=np.stack(list(pool.map(feature,ids)));y=np.array([utility(r) for r in rows],dtype='f').reshape(len(ids),-1)
        fits=list(pool.map(fit_rank,[(k,x,y,len(train)) for k in range(4)]))
        def validation_score(model):
            indices=forward(x[len(train):],model).argmax(1)
            return score([rows[(len(train)+i)*len(PLACEMENTS)+k] for i,k in enumerate(indices)])
        winner=max(range(4),key=lambda k:validation_score(fits[k][2]));site=fits[winner][2]
        save_npz(OUT/'site.npz',**dict(zip(KEYS,site)));save_npz(OUT/'actor.npz',**dict(zip(KEYS,weights)))
        dump(OUT/'site_selection.json',dict(rank=winner,ppo_rank=selected,updates=fits[winner][1],score=validation_score(site),train_seeds=train,validation_seeds=validation,placements=PLACEMENTS.tolist()))
        seeds=[-1,-2,-3,*range(8400000,8400096)]
        chosen=forward(np.stack(list(pool.map(feature,seeds))),site).argmax(1).tolist()
        plans=[(s,weights,None,PLACEMENTS[k]) for s,k in zip(seeds,chosen)]
        learned=[r[0] for r in pool.map(rollout,plans)]
        original=[r[0] for r in pool.map(rollout,[(s,None,None) for s in seeds])]
    dump(OUT/'release_test.json',dict(selected=chosen,baseline=original,trained=learned,elapsed_s=time.monotonic()-stamp))
    print('final',sum(r['ok'] for r in learned),sum(r['ok'] for r in original),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=36);main(p.parse_args().workers)
