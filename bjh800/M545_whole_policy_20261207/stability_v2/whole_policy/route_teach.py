"""A rolling expert trained across variable map extent, slopes and oblique approaches."""
import sys,json,time
from pathlib import Path
from learn import Planner,torch,terrain,costs
from network import heights
@torch.no_grad()
def demonstrations(z,d,bb,p):
    dev=z.device; am=torch.tensor([0.,1.8,3.,4.4,6.,8.,-1.8,-3.,-4.4,-6.,-8.],device=dev)
    n=len(am);t=torch.linspace(0,1,97,device=dev)[None,None,:];v=am[None,:,None]
    y=v*torch.sin(torch.pi*t).square();slope=v*torch.pi*torch.sin(2*torch.pi*t)/d[:,None,None]
    yaw=slope.atan();cx=(d[:,None,None]*t).expand(-1,n,-1)
    xy=torch.stack([cx,y.expand_as(cx)],-1);c=yaw.cos()[:,:,:,None];sn=yaw.sin()[:,:,:,None];fx,fy=p.foot.T
    feet=xy[:,:,:,None,:]+torch.stack([c*fx-sn*fy,sn*fx+c*fy],-1)
    zz=z.repeat_interleave(n,0);bounds=bb.repeat_interleave(n,0)
    def at(points):return heights(zz,points.flatten(0,1),bounds).reshape(len(z),n,97,-1)
    h=at(feet);front=at(feet+torch.cat([c,sn],-1).unsqueeze(-2)*.80)
    back=at(feet-torch.cat([c,sn],-1).unsqueeze(-2)*.80)
    risk=(torch.maximum(front,back)-h).amax((2,3))
    uneven=(h.amax(-1)-h.amin(-1));variation=h.diff(dim=2).abs().mean((2,3))
    corner=(yaw.diff(dim=2).abs().amax(2)*96/d[:,None])
    cost=14*uneven.mean(2)+20*uneven.amax(2)+22*risk+45*(risk-.19).relu()+30*variation+2.5*yaw.abs().mean(2)+12*(corner-.17).relu()
    targets=[]
    for mask in [am==0,am>0,am<0]:
        targets.append(cost.masked_fill(~mask,1e5).argmin(1))
    chosen=torch.stack(targets,1);scores=cost.gather(1,chosen)
    return (y[0][chosen],scores)

def main(rank,first,out):
    torch.cuda.set_device(rank);dev=f'cuda:{rank}';torch.manual_seed(172300+rank);torch.set_num_threads(1)
    p=Planner().to(dev);p.load_state_dict(torch.load(first/f'seed{rank}.pt',weights_only=True,map_location=dev))
    opt=torch.optim.AdamW(p.parameters(),lr=.00038);tic=time.monotonic();history=[]
    for i in range(2200):
        z,d,bb=terrain(24,dev,hard=i%4==0)
        # Extend terrain bounds anisotropically; rotate map patterns against the A-B axis.
        b=len(d);rr=lambda:torch.rand(b,1,1,device=dev)
        left,right=2+rr()*26,2+rr()*26;lower,upper=9+rr()*32,9+rr()*32
        wide=torch.stack([-left[:,0,0],-lower[:,0,0],d+right[:,0,0],upper[:,0,0]],1)
        x=wide[:,0,None,None]+torch.linspace(0,1,161,device=dev)[None,None,:]*(wide[:,2]-wide[:,0])[:,None,None]
        y=wide[:,1,None,None]+torch.linspace(0,1,89,device=dev)[None,:,None]*(wide[:,3]-wide[:,1])[:,None,None]
        hill=.22*torch.sin(x*.34+y*.17)+.14*torch.sin(y*.44-x*.11)
        for k in range(4):
            cx=(.12+rr()*.76)*d[:,None,None];cy=(rr()-.5)*11;slant=rr()*.9-.45
            hill=hill+(2.7*rr()-1.1)*torch.exp(-.5*((x-cx+slant*(y-cy))/(1+2*rr()))**2-.5*((y-cy)/(1.0+2.3*rr()))**2)
        hill=hill*torch.clamp((x-2)/3,0,1)*torch.clamp((d[:,None,None]-2-x)/3,0,1)
        use=rr()<.58;z=torch.where(use[:,None],hill[:,None],z);bb=torch.where(use[:,0],wide,bb)
        target,teachers=demonstrations(z,d,bb,p);result=p(z,d,bb,True);v=costs(result,p,d).reshape(-1,3);prob=result['logits'].softmax(-1)
        h=result['h'];dif=h-h.mean(-1,keepdim=True);diag=h.new_tensor([1.,-1.,-1.,1.])
        warp=(dif*diag).mean(-1,keepdim=True)*diag
        rest=p.q0-(.68*(dif-warp)+warp)/p.arm
        terrain_loss=35*(result['q']-rest.clamp(-.81,.8)).abs().mean()+2.0*result['lift'].mean()+1.3*(result['arm']-p.arm0).abs().mean()
        shape=(result['xy'][:,:,1].reshape(len(z),3,97)-target).abs().mean()
        direction=torch.nn.functional.cross_entropy(result['logits'],teachers.argmin(1))
        heading=(result['yaw']-torch.atan2(torch.gradient(result['xy'][:,:,1],dim=1)[0],torch.gradient(result['xy'][:,:,0],dim=1)[0])).abs().mean()
        loss=6*shape+4*direction+8*heading+terrain_loss+((.80*prob.detach()+1/15)*v).sum(1).mean()+(prob*(v.detach()-v.detach().mean(1,keepdim=True))).sum(1).mean()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(p.parameters(),4);opt.step()
        if i%200==0:history.append([i,float(v.mean().detach()),float(terrain_loss.detach())])
    out.mkdir(exist_ok=True);torch.save(p.state_dict(),out/f'roll{rank}.pt')
    (out/f'roll{rank}.json').write_text(json.dumps(dict(seconds=time.monotonic()-tic,maps=2200*24,updates=2200,history=history)))
if __name__=='__main__':main(int(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]))
