"""Sanity-check the shipped trajectory output, including frame invariance."""
from inference import WholePlanner,torch,np,ROOT
if __name__=='__main__':
    torch.set_num_threads(1);g=np.load(ROOT/'results'/'example.npz');p=WholePlanner(ROOT/'results'/'whole.pt')
    a,b=g['a'],g['b'];origin=g['origin'];res=float(g['res'])
    plan=p.plan(g['z'],origin,res,a,b);shift=np.array([17.,-11.])
    shifted=p.plan(g['z'],origin+shift,res,a+shift,b+shift)
    assert np.allclose(plan['xy'][[0,-1]],[a,b]) and np.allclose(shifted['xy']-shift,plan['xy'])
    assert np.allclose(plan['joints'],g['joints']) and np.allclose(shifted['joints'],plan['joints'])
    assert np.isfinite(plan['joints']).all() and np.allclose(np.diff(plan['t']),.05)
    assert plan['joints'].shape==(len(plan['xy']),20) and plan['lift'].shape==(len(plan['xy']),4)
    print('OK',plan['joints'].shape)
