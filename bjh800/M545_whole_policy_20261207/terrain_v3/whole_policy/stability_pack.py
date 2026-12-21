from pathlib import Path
import zipfile
from inference import WholePlanner,torch,np
from stability_check import layout
root=Path(__file__).resolve().parent;out=root/'stability'
if __name__=='__main__':
    torch.set_num_threads(1);p=WholePlanner(out/'whole.pt');g,a,b=layout(0,'ridge')
    plan=p.plan(g.z,g.origin,g.res,a,b)
    np.savez_compressed(out/'example.npz',z=g.z,origin=g.origin,res=g.res,a=a,b=b,**{k:plan[k] for k in ('t','xy','yaw','joints','lift','gear')})
    assert np.allclose(plan['xy'][[0,-1]],[a,b]) and np.isfinite(plan['joints']).all()
    g,a,b=layout(1893066,'rough')
    np.savez_compressed(out/'bend_demo.npz',z=g.z,origin=g.origin,res=g.res,a=a,b=b,seed=1893066)
    zipname=out/'M545-whole-policy.zip'
    with zipfile.ZipFile(zipname.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED) as z:
        for name in ['network.py','inference.py','plan_file.py','inspect_release.py']:z.write(root/name,'M545-whole-policy/'+name)
        z.write(out/'README.md','M545-whole-policy/README.md')
        for name in ['whole.pt','example.npz','bend_demo.npz','training_summary.json','grade.json','report.json','before.json','after.json','ridge_comparison.png']:
            z.write(out/name,'M545-whole-policy/results/'+name)
    zipname.with_suffix('.tmp').replace(zipname)
