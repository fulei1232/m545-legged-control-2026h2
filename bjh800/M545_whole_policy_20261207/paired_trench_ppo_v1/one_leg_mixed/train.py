"""Full-information contextual bandit. One decision commits the entire crossing plan."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from dataclasses import astuple
import json, time
from skill import *

PROFILES=np.array([[0,0,0,0,0],[.65,.72,.40,.7,-.58]])
ACTION_COUNT=4*len(PROFILES)
def unpack(a):return a//len(PROFILES),PROFILES[a%len(PROFILES)]
def features(g):
    v=np.array(astuple(g));basic= (v-[0,5.775,1.05,.7,1.45,0,3.225])/[1,.325,.6,.25,.07,.022,1.275]
    # Summarize the surveyed lane in addition to the main excavation geometry.
    from mixed import grid_height
    xs=np.linspace(2.5,11,35);center=grid_height(g,xs,np.zeros_like(xs))
    transverse=(grid_height(g,xs,np.ones_like(xs)*.95)-grid_height(g,xs,np.ones_like(xs)*-.95))/1.9
    grade=np.gradient(center,xs)
    return np.r_[basic,grade.max()*4,grade.min()*4,transverse.mean()*7,transverse.std()*7]
def collect(seed):
    from mixed import site_case
    w=World(site_case(seed));return [trial(w,*unpack(a)) for a in range(ACTION_COUNT)]
def predict(x,weights):return int(np.argmax(np.tanh(x@weights['w1']+weights['b1'])@weights['w2']+weights['b2']))
def test(seed):
    from mixed import site_case
    w=World(site_case(seed));a=predict(features(w.g),np.load(ROOT/'policy.npz'));r,info=trial(w,*unpack(a))
    random_a=int(np.random.default_rng(seed+870000).integers(ACTION_COUNT))
    _,baseline=trial(w,*unpack(random_a)) if a!=random_a else (r,info)
    mode,z=unpack(a)
    fixed_arm_ok=None
    if mode<2:
        *_,st,ld=simulated(w,mode,z,freeze_arm=True)
        _,fixed=check_score(w,mode,st,ld);fixed_arm_ok=fixed['ok']
    return dict(seed=seed,action=a,reward=r,random_action=random_a,random_ok=baseline['ok'],fixed_arm_ok=fixed_arm_ok,**info)
def main():
    from mixed import site_case
    start=time.monotonic();seeds=list(range(76002,76194));held=list(range(66000,66144))
    data=[]
    with ProcessPoolExecutor(28) as pool:
        for i,vals in enumerate(pool.map(collect,seeds)):
            data.append(vals)
            if (i+1)%8==0:print('train maps',i+1,'seconds',round(time.monotonic()-start),flush=True)
    collected=time.monotonic()
    import torch
    torch.manual_seed(702);device='cuda';model=torch.nn.Sequential(torch.nn.Linear(11,32),torch.nn.Tanh(),torch.nn.Linear(32,ACTION_COUNT)).to(device)
    x=torch.tensor(np.stack([features(site_case(s)) for s in seeds]),device=device,dtype=torch.float32)
    r=torch.tensor([[v[0] for v in row] for row in data],device=device,dtype=torch.float32)
    adv=r-r.mean(1,keepdim=True);opt=torch.optim.Adam(model.parameters(),lr=.006)
    curve=[]
    for i in range(700):
        logits=model(x);lp=logits.log_softmax(1);p=lp.exp()
        loss=-(p*(adv-.08*lp)).sum(1).mean();opt.zero_grad();loss.backward();opt.step()
        if i%50==0:curve.append([i,float((p*r).sum(1).mean().item())])
    a,b=model[0],model[2]
    pars=[t.detach().cpu().numpy() for t in (a.weight.T,a.bias,b.weight.T,b.bias)]
    np.savez(ROOT/'policy.npz',**dict(zip(['w1','b1','w2','b2'],pars)))
    assert np.array_equal([predict(q,np.load(ROOT/'policy.npz')) for q in x.cpu().numpy()],model(x).argmax(1).cpu().numpy())
    trained=time.monotonic()
    (ROOT/'training.json').write_text(json.dumps(dict(seeds=seeds,heldout_seeds=held,results=data,curve=curve,physics_seconds=collected-start,policy_seconds=trained-collected,device=torch.cuda.get_device_name(),train_seconds=trained-start)))
    print('weights frozen',curve[-1],flush=True)
    import multiprocessing as mp
    with ProcessPoolExecutor(20,mp_context=mp.get_context('spawn')) as pool:results=list(pool.map(test,held))
    (ROOT/'heldout.json').write_text(json.dumps(results,indent=2))
    print('heldout',sum(v['ok'] for v in results),'/',len(results),Counter(v['action'] for v in results),'elapsed',time.monotonic()-start,flush=True)
if __name__=='__main__':main()
