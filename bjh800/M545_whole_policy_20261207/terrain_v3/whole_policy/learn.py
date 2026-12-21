import argparse,json,time
from pathlib import Path
import torch
from torch.nn import functional as F
from network import Planner,smooth

def terrain(b,device,hard=False):
    def rand(*shape):return torch.rand((b,*shape),device=device)
    d=16+rand()*26
    bounds=torch.stack([-6-rand()*2,-9-rand()*5,d+6+rand()*2,9+rand()*5],1)
    x=bounds[:,0,None,None]+torch.linspace(0,1,161,device=device)[None,None,:]*(bounds[:,2]-bounds[:,0])[:,None,None]
    y=bounds[:,1,None,None]+torch.linspace(0,1,89,device=device)[None,:,None]*(bounds[:,3]-bounds[:,1])[:,None,None]
    R=lambda:rand(1,1)
    envelope=smooth(((x-2)/4).clamp(0,1))*smooth(((d[:,None,None]-2-x)/4).clamp(0,1))
    z=.16*torch.sin(x*(.18+.12*R())+6*R())+.12*torch.sin(y*.43+x*.22+6*R())+(.08*R()-.04)*y
    for _ in range(3):
        cx=(.2+.60*R())*d[:,None,None]; cy=8*R()-4
        z=z+(2.4*R()-.85)*torch.exp(-.5*((x-cx)/(1.4+3*R()))**2-.5*((y-cy)/(1.1+2*R()))**2)
    cx=d[:,None,None]*(.32+.36*R());side=torch.sign(R()-.5);inner=.65+1.3*R()
    trench=torch.sigmoid((.42+.48*R()-(x-cx).abs())/.075)*torch.sigmoid((side*y-inner)/.10)
    berm=torch.sigmoid((1.8-(x-cx).abs())/.20)*torch.sigmoid((-side*y-2.8)/.25)
    style=R(); z=z-(style<.70)*(.4+.48*R())*trench+(style<.42)*1.15*berm
    if hard:z=z*1.32-.42*torch.exp(-((x-d[:,None,None]*.75)/1.1)**2-((y+2)/2)**2)
    return (z*envelope)[:,None],d,bounds

def costs(p,net,d):
    xy,h=p['xy'],p['h']; arch=p['lift'];ds=xy.diff(dim=1).norm(dim=-1);speed=p['speed']
    dip=(torch.maximum(p['h0'],p['h1'])-h).clamp(min=0)
    deck=h+dip
    # Quasi-static training model: loaded wheel heights constrain a common level chassis.
    clearance=(net.q0-p['q'])*net.arm
    support=1-arch
    level=h-clearance
    mean=(level*support).sum(-1,keepdim=True)/support.sum(-1,keepdim=True).clamp(min=1)
    tilt=((level-mean).abs()*support).mean((1,2))
    unsupported=(dip-.17).clamp(min=0)*support
    # Encourage physical clearance and counterweight travel when a wheel is airborne.
    raised=(.20+deck-clearance-mean).relu()*arch
    mult=(arch.sum(-1)-1).relu()
    side=(arch[:,:,0]-arch[:,:,1])+.48*(arch[:,:,2]-arch[:,:,3])
    armerr=(p['arm'][:,:,0]+2.4*side).abs()
    height_var=deck.diff(dim=1).abs().mean((1,2))
    lateral=(deck[:,:,[0,2]].mean(-1)-deck[:,:,[1,3]].mean(-1)).abs()
    duration=(ds/speed[:,:-1]).sum(-1)
    path=ds.sum(-1);curve=p['yaw'].diff(dim=1)
    work=.8*path+9*deck.mean(-1).diff(dim=1).relu().sum(-1)+2*p['q'].diff(dim=1).abs().sum((1,2))+1.5*p['arm'].diff(dim=1).abs().sum((1,2))
    return (duration*.06+work*.14+22*tilt+5*lateral.mean(1)+4*lateral.amax(1)+10*height_var+
        38*unsupported.mean((1,2))+12*unsupported.amax((1,2))+12*raised.mean((1,2))+2*arch.mean((1,2))+
        9*mult.mean(1)+.85*armerr.mean(1)+1.8*curve.abs().sum(1)+12*curve.abs().amax(1)+
        1.5*p['hip'].abs().mean((1,2))+.3*(p['arm']-net.arm0).abs().mean((1,2))+
        3*(p['speed']-.72).relu().mean(1))

def train(rank,out,steps):
    device=f'cuda:{rank}';torch.cuda.set_device(rank);torch.manual_seed(83001+rank)
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    net=Planner().to(device);opt=torch.optim.AdamW(net.parameters(),lr=.0008)
    t=time.monotonic();log=[]
    for i in range(steps):
        z,d,bounds=terrain(24,device);p=net(z,d,bounds,True);cost=costs(p,net,d).reshape(-1,3)
        # Enumerate categorical actions and differentiate their expected whole-route return.
        prob=p['logits'].softmax(-1)
        loss=(prob*(cost.detach()-cost.detach().mean(-1,keepdim=True))).sum(-1).mean()
        loss+=(prob.detach()*.75+1/12).mul(cost).sum(-1).mean()+.05*(prob*(prob+1e-8).log()).sum(-1).mean()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),4);opt.step()
        if i%100==0 or i==steps-1:
            log.append([i,float((prob*cost).sum(-1).mean().detach()),time.monotonic()-t]);print(rank,log[-1],flush=True)
        if (i+1)%250==0 or i==steps-1:
            torch.save(net.state_dict(),out/f'seed{rank}.pt')
            (out/f'train{rank}.json').write_text(json.dumps(dict(rank=rank,gpu=torch.cuda.get_device_name(rank),seed=83001+rank,updates=i+1,maps=(i+1)*24,seconds=time.monotonic()-t,curve=log)))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('rank',type=int);ap.add_argument('out',type=Path);ap.add_argument('--steps',type=int,default=1500)
    args=ap.parse_args();args.out.mkdir(exist_ok=True,parents=True);train(args.rank,args.out,args.steps)
