"""Expected-return policy gradient over complete stochastic A-to-B rollouts on raster maps."""
from concurrent.futures import ProcessPoolExecutor
import json,time
from planner import *
from planner import _edges
from grounds import make
def collect(seed):
    g,a,b=make(seed)
    try:r=_edges(g,a,b,0)
    except NoRoute:return None
    return r.features.astype('f'),r.mask
def fit():
    import torch
    torch.set_num_threads(2);tic=time.perf_counter()
    with ProcessPoolExecutor(8) as p:data=list(p.map(collect,range(1200,1360)))
    valid=[v for v in data if v is not None];X=torch.tensor(np.stack([v[0] for v in valid]));mask=torch.tensor(np.stack([v[1] for v in valid]))
    b,n,l,_,_,_=X.shape;dest=torch.tensor(np.clip(np.arange(l)[:,None]+DELTA,0,l-1))
    # Penalize travel, steering effort, wheel-height spread, and unstable terrain; pay once for reaching B.
    rewards=-.2-X[...,:8]@torch.tensor([1.4,.8,1.4,1.2,.70,0.,.15,.25])
    theta=torch.zeros(9,requires_grad=True);opt=torch.optim.Adam([theta],lr=.09);curve=[]
    for epoch in range(400):
        logits=torch.where(mask,X@theta,-1e4).reshape(b,n,l,-1)
        lp=logits.log_softmax(-1);pi=lp.exp().reshape(mask.shape)
        v=torch.zeros(b,l);v[:,l//2]=12
        for i in reversed(range(n)):
            value=rewards[:,i]+v[:,dest][:,:,:,None]
            v=(pi[:,i]*value).sum((-1,-2))
        ret=v[:,l//2].mean();loss=-ret-.002*(-pi.reshape_as(lp)*lp).sum(-1).mean()
        opt.zero_grad();loss.backward();opt.step()
        if epoch%50==0 or epoch==399:curve.append([epoch,ret.item()])
    np.save(ROOT/'global_actor.npy',theta.detach().numpy());(ROOT/'fit.json').write_text(json.dumps(dict(generated=len(data),reachable=len(valid),epochs=400,curve=curve,seconds=time.perf_counter()-tic),indent=2));print(curve,flush=True)
if __name__=='__main__':fit()
