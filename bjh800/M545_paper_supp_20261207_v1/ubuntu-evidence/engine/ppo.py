"""On-policy PPO. Collect complete, newly randomized MuJoCo drives every update."""
import argparse,json,time,os
from actor import F,A,SHAPE
from pathlib import Path
from multiprocessing import get_context
import numpy as np
from trial import trial,sample_episode

if __name__=='__main__':
    if os.getenv('M545_PPO_LINK')!='learner' and (Path(__file__).resolve().parent.parent/('split-'+F+'.enabled')).exists():
        import sys
        os.execv(sys.executable,[sys.executable,'-u',str(Path(__file__).resolve().parent.parent/'split_ppo.py'),*sys.argv[1:]])
    from rollout_link import rollout_pool
    p=argparse.ArgumentParser()
    p.add_argument('--init',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--updates',type=int,default=112)
    p.add_argument("--construction",action="store_true")
    args=p.parse_args();args.out.mkdir(exist_ok=False,parents=True)
    rep=int(os.environ['REP']);rng=np.random.default_rng([rep,251208 if args.construction else 251207])
    start=time.monotonic()
    with rollout_pool(int(os.getenv('WORKERS',8))) as pool,(args.out/'log.jsonl').open('w',buffering=1) as log:
        import torch as t
        from torch import nn
        from torch.distributions import Normal
        t.set_num_threads(1);t.manual_seed(251207+rep);device='cuda' if t.cuda.is_available() else 'cpu'
        init=np.load(args.init)
        direct=F=='direct_ppo';D=16 if direct else 12
        if direct:
            mlp=nn.Sequential(nn.Linear(D,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,4)).to(device)
            nn.init.orthogonal_(mlp[-1].weight,gain=.01);nn.init.zeros_(mlp[-1].bias)
        else:
            from_npz=hasattr(init,'files')
            gain=nn.Parameter(t.tensor(init['gain'] if from_npz else init,dtype=t.float,device=device))
            hidden=nn.Linear(12,32).to(device);out=nn.Linear(32,A).to(device)
            if F!='randinit':nn.init.zeros_(out.weight);nn.init.zeros_(out.bias)
            if from_npz:
                with t.no_grad():
                    for param,key in [(hidden.weight,'hidden'),(hidden.bias,'hb'),(out.weight,'out'),(out.bias,'ob')]:param.copy_(t.tensor(init[key],device=device))
        value=nn.Sequential(nn.Linear(D,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1)).to(device)
        logstd=nn.Parameter(t.full((A,),np.log(.09),dtype=t.float,device=device))
        actor=[logstd,*mlp.parameters()] if direct else [gain,logstd,*hidden.parameters(),*out.parameters()]
        if F=='nores':actor=[gain,logstd]
        opt=t.optim.Adam([{'params':actor,'lr':.00013},{'params':value.parameters(),'lr':.0008}])
        def actor_mean(xs):
            if direct:return mlp(xs.clamp(-5,5))
            e,r,p,d=xs.unbind(1)
            f=t.stack((e,r,p,d,t.tanh(3*e),t.tanh(r),e*e.abs().clamp(max=1)),dim=-1)
            if F=='linear':f=f[:,:,:4]
            z=f.flatten(1)@gain.T if F=='direct_struct' else (f*gain).sum(-1)
            return z+out(t.tanh(hidden(xs.flatten(1).clamp(-5,5))))
        def val(xs):return value(xs.flatten(1).clamp(-5,5)).flatten()
        def params():
            if direct:return {k:v.detach().cpu().numpy().copy() for k,v in dict(w1=mlp[0].weight,b1=mlp[0].bias,w2=mlp[2].weight,b2=mlp[2].bias,out=mlp[4].weight,ob=mlp[4].bias,std=logstd.exp()).items()}
            return {k:v.detach().cpu().numpy().copy() for k,v in dict(gain=gain,hidden=hidden.weight,hb=hidden.bias,out=out.weight,ob=out.bias,std=logstd.exp()).items()}
        def tensor(a):return t.as_tensor(a,dtype=t.float,device=device)
        from actor import latent
        test_x=rng.normal(size=((27,16) if direct else (27,4,3))).astype('f')
        np.testing.assert_allclose(actor_mean(tensor(test_x)).detach().cpu().numpy(),np.array([latent(params(),x) for x in test_x]),atol=3e-5)
        seen=set();steps=episodes=0;best=-1e9
        for k in range(args.updates+1):
            row=dict(iteration=k,device=t.cuda.get_device_name() if device=='cuda' else 'cpu')
            if k:
                w=params()
                # Non-overlapping road seeds across the two training stages and all evaluation sets.
                seeds=rng.choice(2600000,size=24,replace=False)+(7_100_000 if args.construction else 3_100_000)
                styles=rng.integers(0,6,size=24)
                seen.update(seeds.tolist())
                eps=pool.map(sample_episode,[(s,style,w,'blind',False) for s,style in zip(seeds,styles)],1)
                xs=tensor(np.concatenate([e[0] for e in eps]));zs=tensor(np.concatenate([e[1] for e in eps]))
                with t.no_grad():
                    oldlog=Normal(actor_mean(xs),logstd.exp()).log_prob(zs).sum(1)
                    oldv=val(xs);v=oldv.cpu().numpy()
                n=len(xs);steps+=n;episodes+=len(eps)
                adv=np.zeros(n,np.float32);end=0
                for _,_,rewards in eps:
                    st=end;end+=len(rewards);g=nv=0.
                    for j in range(end-1,st-1,-1):
                        g=rewards[j-st]+.985*nv-v[j]+.985*.95*g;adv[j]=g;nv=v[j]
                adv=tensor(adv);ret=oldv+adv;adv=(adv-adv.mean())/(adv.std()+1e-6)
                for epoch in range(4):
                    for ids in t.randperm(n,device=device).split(1024):
                        dist=Normal(actor_mean(xs[ids]),logstd.exp())
                        logr=dist.log_prob(zs[ids]).sum(1)-oldlog[ids];ratio=logr.exp()
                        a=adv[ids]
                        policy=-t.minimum(ratio*a,ratio.clamp(.84,1.16)*a).mean()
                        vloss=nn.functional.smooth_l1_loss(val(xs[ids]),ret[ids])
                        loss=policy+.5*vloss
                        opt.zero_grad();loss.backward()
                        nn.utils.clip_grad_norm_(actor,.6);nn.utils.clip_grad_norm_(value.parameters(),1.)
                        opt.step()
                        with t.no_grad():logstd.clamp_(np.log(.025),np.log(.16))
                row.update(mean_step_reward=float(np.mean(np.concatenate([e[2] for e in eps]))),std=params()['std'].tolist())
            if k%8==0 or k==args.updates:
                w=params()
                scores=pool.map(trial,[((11_300_000 if args.construction else 1_300_000)+i,i%6,w,'blind',False) for i in range(24 if args.construction else 12)],1)
                metric=float(np.mean([s[0] for s in scores]));row['validation_reward']=metric
                np.savez(args.out/f'iter_{k:03d}.npz',**w)
                if metric>best:
                    best=metric;np.savez(args.out/'best.npz',**w);row['selected']=True
            row.update(training_steps=steps,training_episodes=episodes,training_maps=len(seen),elapsed_s=round(time.monotonic()-start,2))
            print(json.dumps(row),file=log);print(json.dumps(row),flush=True)
