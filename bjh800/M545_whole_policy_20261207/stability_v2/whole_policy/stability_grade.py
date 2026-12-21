"""Calibrate map costs against physical returns and avoidable elevation on validation only."""
from pathlib import Path
from stability_train import WholePlanner,StablePolicy,torch,np,make_case,reward
import json,sys
def fit(root):
    torch.set_num_threads(1);dev='cuda'
    net=StablePolicy().to(dev);net.load_state_dict(torch.load(root/'whole.pt',weights_only=True,map_location=dev),strict=False)
    valid=json.loads((root/'validation.json').read_text())
    choices=np.arange(0.,3.05,.125);totals=np.zeros_like(choices)
    with torch.inference_mode():
        for row in valid:
            g,a,b=make_case(row['seed'],row['group']);z,d,bb,_=WholePlanner.observation(g.z,g.origin,g.res,a,b)
            f=lambda x:torch.as_tensor(x,dtype=torch.float32,device=dev)
            p,x=net.proposals(f(z)[None,None],f([d]),f(bb)[None])
            raw=net.ranking(((x-net.feature_mean)/net.feature_std).clamp(-8,8))[0,:,0].cpu().numpy()
            cost=net.grade_cost(p)[0].cpu().numpy()
            # Training return charges actual instability and the amount of avoidable climbing.
            target=np.array([reward(t) for t in row['trials']])-2*cost
            totals+=target[np.argmax(raw[None]-choices[:,None]*cost[None],1)]
        best=int(np.argmax(totals));net.grade_weight.fill_(choices[best])
        torch.save(net.cpu().state_dict(),root/'graded.pt')
        (root/'grade.json').write_text(json.dumps(dict(coefficient=choices[best],validation=totals.tolist())))
        print(choices[best])
if __name__=='__main__':fit(Path(sys.argv[1]))
