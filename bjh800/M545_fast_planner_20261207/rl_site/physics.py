"""ARS on full MuJoCo rollouts, training only. Optimize a feed-forward contact-load correction."""
from run import *
from mujoco import rollout
from functools import lru_cache
import os
SEEDS=list(range(41000,41036))
def prime(seed):
    torch.set_num_threads(1);net=Actor();net.load_state_dict(torch.load(HERE/'actor.pt',weights_only=True));grid=getmap(seed);p=predict(net,grid);info,u=execute(seed,p,'training')
    np.savez(HERE/'cache'/f'{seed}.npz',u=u,feat=p['features'],leg=p['leg'])
    return info['min_wheel_touch_N']
@lru_cache(maxsize=12)
def env(seed):
    z=np.load(HERE/'cache'/f'{seed}.npz');return Case(site(seed),(D,0)),dict(z)
def assess(args):
    seed,theta=args;c,data=env(seed);u=data['u'].copy();leg=data['leg'];f=data['feat']
    sign=np.array([1.,-1.,-1.,1.]);dz=np.clip((leg-Q0)*ARM+.080*np.tanh(f@theta)[:,None]*sign,-.307,.399)
    for i in range(1,len(dz)):dz[i]=np.minimum(np.maximum(dz[i],dz[i-1]-.30*DT),dz[i-1]+.30*DT)
    u[:,:8:2]=Q0+dz/ARM
    st,ld=rollout.rollout(c.m,c.d,c.initial,control=np.repeat(u,10,axis=0),initial_warmstart=c.warm)
    ld=ld[0]/1000;tilt=np.rad2deg(np.arccos(np.clip(1-2*(st[0,::10,5]**2+st[0,::10,6]**2),-1,1)))
    # Smooth tail risk maintains a training signal even if a few samples reach zero.
    under=ld.min(1);loss=np.mean(np.maximum(19-under,0)**2)**.5+.9*np.mean(np.maximum(11-under,0)**4)**.25+.20*tilt.max()+.18*np.sqrt(np.mean(tilt**2))+.012*np.mean(theta**2)
    return -loss
def main():
    torch.set_num_threads(1);(HERE/'cache').mkdir(exist_ok=True);rng=np.random.default_rng(671);w=np.zeros(13);hist=[];nroll=0;tic=time.perf_counter()
    with ProcessPoolExecutor(max_workers=int(os.environ.get('M545_PROCS','20'))) as ex:
        print('initializing',flush=True);list(ex.map(prime,SEEDS))
        for i in range(15):
            eps=.24*(.52**(i/14));ds=rng.normal(size=(8,13));batch=rng.choice(SEEDS,3,replace=False)
            z=np.vstack([w+eps*ds,w-eps*ds]);args=[(int(seed),row) for row in z for seed in batch]
            vals=np.array(list(ex.map(assess,args))).reshape(len(z),-1).mean(1);nroll+=len(args)
            plus,minus=vals[:8],vals[8:];top=np.argsort(np.maximum(plus,minus))[-4:]
            gradient=((plus[top]-minus[top])[:,None]*ds[top]).mean(0)/max(.25,np.std(vals))
            w+=.17*gradient/(max(1,np.linalg.norm(gradient)/2));hist.append([i+1,float(plus.max()),float(minus.max()),w.tolist()])
            print('ARS',hist[-1][:3],flush=True)
            if i in (4,9,14):np.save(HERE/f'physics_{i+1}.npy',w)
        # Selection uses training-disjoint validation maps with the live chassis tracker.
        test_seeds=list(range(42000,42012));candidates=[np.zeros_like(w)]+[np.load(HERE/f'physics_{i}.npy') for i in (5,10,15)]
        rows=list(ex.map(full,[(s,z) for z in candidates for s in test_seeds]));values=np.array(rows).reshape(len(candidates),len(test_seeds),3)
        best=int(max(range(len(candidates)),key=lambda j:((values[j,:,0]>=2500).sum(),(values[j,:,0]>1).sum(),np.mean(values[j,:,0]),-np.mean(values[j,:,2]))))
        np.save(HERE/'physics.npy',candidates[best]);(HERE/'physics.json').write_text(json.dumps(dict(method='augmented random search; 13-parameter feed-forward residual for diagonal wheel load',train_seeds=SEEDS,validation_seeds=test_seeds,optimization_rollouts=nroll,initial_tracker_rollouts=len(SEEDS),validation_rollouts=len(rows),history=hist,validation=values.tolist(),best_checkpoint=[0,5,10,15][best],seconds=time.perf_counter()-tic),indent=2))
        print('selected',best,(values[:,:,0]>=2500).sum(1),flush=True)
def full(args):
    seed,z=args;torch.set_num_threads(1);net=Actor();net.load_state_dict(torch.load(HERE/'actor.pt',weights_only=True));net.physics_theta=z;p=predict(net,getmap(seed));r=execute(seed,p);return [r['min_wheel_touch_N'],r['unloaded_steps'],r['max_tilt_deg']]
if __name__=='__main__':main()
