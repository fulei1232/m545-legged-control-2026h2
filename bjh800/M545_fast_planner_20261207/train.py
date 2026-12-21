"""One-step PPO. A whole terrain traversal gets one scalar reward. No teacher or path labels."""
import json,time,sys
from planner import *
from torch.distributions import Categorical,Normal
def main():
    torch.manual_seed(1763);rng=np.random.default_rng(1763);dev='cuda';torch.set_num_threads(1)
    start=time.perf_counter();nmap=2048
    maps=torch.as_tensor(np.stack([getmap(i) for i in range(nmap)]),device=dev)
    evalmaps=torch.as_tensor(np.stack([getmap(i) for i in range(30001,30129)]),device=dev)
    x=np.linspace(0,D,117);qs=[]
    for a in range(len(ACTIONS)):
        sp=spline(a);y=sp(x);yaw=np.arctan(sp(x,1));co=np.cos(yaw)[:,None];si=np.sin(yaw)[:,None]
        wx=x[:,None]+X0+co*WLOC[:,0]-si*WLOC[:,1];wy=y[:,None]+si*WLOC[:,0]+co*WLOC[:,1]
        coords=[np.stack((wx+dx,wy+dy),axis=-1) for dx,dy in ((0,0),(.38,0),(-.38,0),(0,.38),(0,-.38))]
        qs.append(np.stack(coords,2))
    xy=torch.tensor(np.stack(qs),dtype=torch.float32,device=dev)
    xy=(xy-xy.new_tensor([X[0],Y[0]]))/xy.new_tensor([X[-1]-X[0],Y[-1]-Y[0]])*2-1
    routecost=torch.tensor([np.trapezoid(np.hypot(1,spline(i)(x,1)),x)/D-1+np.mean(spline(i)(x,2)**2) for i in range(len(ACTIONS))],dtype=torch.float32,device=dev)
    def reward(grid,act,raw):
        q=xy[act].reshape(len(act),len(x),20,2);h=F.grid_sample(grid[:,None],q,align_corners=True)[:,0].reshape(-1,len(x),4,5)
        h0=h[:,:,:,0];slope=torch.sqrt(((h[:,:,:,1]-h[:,:,:,2])/.76)**2+((h[:,:,:,3]-h[:,:,:,4])/.76)**2)
        span=h0.amax(2)-h0.amin(2);mx=slope.amax((1,2));spread=span.amax(1)
        g=.67+.47*torch.tanh(raw);ideal=h0.mean(2,keepdim=True)-h0
        ext=torch.clamp(.08+g[:,None]*ideal,-.307,.399);supported=h0+ext
        lr=(supported[:,:,0]+supported[:,:,2]-supported[:,:,1]-supported[:,:,3])/2
        fb=(supported[:,:,0]+supported[:,:,1]-supported[:,:,2]-supported[:,:,3])/2
        diag=(supported[:,:,0]+supported[:,:,3]-supported[:,:,1]-supported[:,:,2])/2
        rough=(lr.square()+.55*fb.square()+1.5*diag.square()).mean(1).sqrt()
        value=-(3*(mx-.35).clamp_min(0)+3*(spread-.66).clamp_min(0)+6*slope.flatten(1).topk(12)[0].mean(1)+3*routecost[act]+19*rough+2*diag.abs().amax(1)+.28*(g-1).square().mean(1))
        return value,((mx<.48)&(spread<.83)),rough
    net=Actor().to(dev);opt=torch.optim.Adam(net.parameters(),lr=.0009);epochs=520;batch=384
    report=[];fixed=evalmaps;history=[]
    with torch.no_grad():
        def ev():
            l,mu,_=net(fixed);r,ok,rough=reward(fixed,l.argmax(1),mu)
            return [round(float(i),5) for i in (r.mean(),ok.float().mean(),rough.mean())]
        initial=ev()
    for step in range(epochs):
        obs=maps[torch.randint(nmap,(batch,),device=dev)];std=max(.19,.55*(1-step/epochs))
        with torch.no_grad():
            logits,mu,value=net(obs);cat=Categorical(logits=logits);normal=Normal(mu,std)
            a=cat.sample();raw=normal.sample();old=cat.log_prob(a)+normal.log_prob(raw).sum(1)
            ret,ok,_=reward(obs,a,raw);adv=ret-value;adv=(adv-adv.mean())/(adv.std()+1e-6)
        for ep in range(3):
            l,m,v=net(obs);cat2=Categorical(logits=l);norm=Normal(m,std);ratio=(cat2.log_prob(a)+norm.log_prob(raw).sum(1)-old).exp()
            loss=-torch.minimum(adv*ratio,adv*ratio.clamp(.8,1.2)).mean()+.28*F.smooth_l1_loss(v,ret)-.012*cat2.entropy().mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if step%25==24 or step==epochs-1:
            with torch.no_grad():rec=[step+1,*ev()]
            print(rec,flush=True);history.append(rec)
    torch.save(net.cpu().state_dict(),HERE/'actor.pt')
    (HERE/'training.json').write_text(json.dumps(dict(algorithm='one-step PPO, sampled full-route actions and scalar reward from elevation and quasi-static support geometry',train_seed=1763,map_seeds=[0,nmap-1],validation_seeds=[30001,30128],reserved_demo_seed=70541,episodes=epochs*batch,updates=epochs,history=history,untrained=initial,seconds=time.perf_counter()-start,gpu=torch.cuda.get_device_name()),indent=2))
if __name__=='__main__':main()
