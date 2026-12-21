"""Multi-task refinement on crossing demonstrations and fresh random-map policy returns."""
import sys,json,time
from pathlib import Path
import numpy as np
from learn import Planner,torch,F,terrain,costs
def main(rank,initial,out):
    torch.cuda.set_device(rank);dev=f'cuda:{rank}';torch.manual_seed(48000+rank);torch.set_num_threads(1)
    net=Planner().to(dev);net.load_state_dict(torch.load(initial/f'seed{rank}.pt',weights_only=True,map_location=dev))
    data=np.load(initial/'demos.npz');D={k:torch.tensor(data[k],device=dev) for k in data}
    opt=torch.optim.AdamW(net.parameters(),lr=.00045);tic=time.monotonic();log=[]
    for i in range(2000):
        z,d,bb=terrain(16,dev);p=net(z,d,bb,True);cost=costs(p,net,d).reshape(-1,3);prob=p['logits'].softmax(-1)
        loss=(prob*(cost.detach()-cost.detach().mean(-1,keepdim=True))).sum(1).mean()+((.75*prob.detach()+1/12)*cost).sum(1).mean()
        ids=torch.randint(0,len(D['d']),(16,),device=dev)
        q=net(D['z'][ids],D['d'][ids],D['bounds'][ids],True)
        straight=q['xy'][:,:,1].abs().mean(1).reshape(-1,3).argmin(1)
        take=torch.arange(len(ids),device=dev)*3+straight
        # Learn economical crossings as an available mode; the route gate still trades them against bypasses.
        swing=D['lift'][ids];phase=1+4*swing.amax(-1,keepdim=True)
        demonstration=(q['xy'][take,:,1].abs().mean()+10*((q['q'][take]-D['q'][ids]).abs()*phase).mean()
             +3*F.binary_cross_entropy(q['lift'][take].clamp(1e-5,1-1e-5),swing)
             +2*((q['arm'][take]-D['arm'][ids]).abs()*phase).mean()
             +2*(q['hip'][take]-D['hip'][ids]).abs().mean()
             +.50*F.cross_entropy(q['logits'],straight))
        loss=loss+2*demonstration
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),4);opt.step()
        if i%200==0 or i==1999:log.append([i,float(demonstration.detach()),float(cost.mean().detach())]);print(rank,log[-1],flush=True)
    out.mkdir(exist_ok=True);torch.save(net.state_dict(),out/f'seed{rank}.pt')
    (out/f'refine{rank}.json').write_text(json.dumps(dict(seconds=time.monotonic()-tic,updates=2000,fresh_maps=32000,demonstrations=len(D['d']),curve=log)))
if __name__=='__main__':main(int(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]))
