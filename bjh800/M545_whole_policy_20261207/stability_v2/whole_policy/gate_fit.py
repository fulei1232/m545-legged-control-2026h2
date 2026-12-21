import json,sys,time,multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from physics import torch,np,case,replay,WholePlanner
from oblique import oblique
from network import expert_features,ReturnGate,WholePolicy
models={}
def trial(job):
    file,seed,group=job
    torch.set_num_threads(1)
    if file not in models:models[file]=WholePlanner(file)
    model=models[file]
    g,a,b=oblique(seed) if group=='oblique' else case(seed,group)
    field,d,bounds,_=model.observation(g.z,g.origin,g.res,a,b)
    with torch.inference_mode():
        f=lambda x:torch.as_tensor(x,dtype=torch.float32)
        pred=model.net(f(field)[None,None],f([d]),f(bounds)[None])
        feat=expert_features(pred)[0].tolist()
    rr=replay(g,a,b,model)
    return dict(seed=seed,group=group,features=feat,**rr)
def run(remote,out):
    torch.set_num_threads(1);tic=time.monotonic()
    types=['random','rough','cross','oblique']
    def cases(start,n):return [(start+i,types[i%4]) for i in range(n)]
    def score(r):return r['score']+8.*r['ok']
    def collect(pool,files,entries):
        return [list(pool.map(trial,[(f,s,g) for s,g in entries],chunksize=1)) for f in files]
    rolling=[out/f'roll{i}.pt' for i in range(4)]
    with ProcessPoolExecutor(28,mp_context=mp.get_context('fork')) as pool:
        val=collect(pool,rolling,cases(570000,24))
        winner=max(range(4),key=lambda i:(sum(r['ok'] for r in val[i]),sum(map(score,val[i]))))
        files=[rolling[winner],remote/'whole.pt']
        print('roll validation',winner,[sum(r['ok'] for r in row) for row in val],flush=True)
        train=collect(pool,files,cases(385000,256));valid=collect(pool,files,cases(593000,48))
    for name,data in [('gate_train',train),('gate_valid',valid),('roll_valid',val)]:
        (out/(name+'.json')).write_text(json.dumps(data))
    def pack(data,rank):
        x=torch.tensor([l['features']+r['features'] for l,r in zip(*data)],device=rank)
        reward=torch.tensor([[score(l),score(r)] for l,r in zip(*data)],device=rank)
        return x,reward
    best=None
    for rank in range(4):
        dev=f'cuda:{rank}';torch.manual_seed(1123+rank)
        x,reward=pack(train,dev);xv,_=pack(valid,dev)
        p=ReturnGate().to(dev);p.mean.copy_(x.mean(0));p.scale.copy_(x.std(0).clamp(min=.02))
        adv=(reward-reward.mean(1,keepdim=True)).clamp(-18,18);opt=torch.optim.AdamW(p.parameters(),lr=.0018,weight_decay=.02)
        for i in range(701):
            logits=p(x);pi=logits.softmax(-1);loss=-(pi*adv).sum(-1).mean()+.08*(pi*logits.log_softmax(-1)).sum(-1).mean()
            opt.zero_grad();loss.backward();opt.step()
            if i in (49,149,349,699):
                acts=p(xv).argmax(-1).tolist();rows=[valid[j][k] for k,j in enumerate(acts)]
                key=(sum(r['ok'] for r in rows),sum(map(score,rows)))
                if best is None or key>best[0]:best=(key,rank,i+1,{k:v.detach().cpu().clone() for k,v in p.state_dict().items()})
    policy=WholePolicy();policy.gate.load_state_dict(best[3])
    for expert,file in zip(policy.experts,files):expert.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
    torch.save(policy.state_dict(),out/'whole.pt')
    (out/'gate_selection.json').write_text(json.dumps(dict(rolling_seed=winner,gate_seed=1123+best[1],gate_updates=best[2],
        validation_success=best[0][0],validation_n=48,train_maps=256,train_rollouts=512,seconds=time.monotonic()-tic)))
    print('frozen',best[:3],flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
