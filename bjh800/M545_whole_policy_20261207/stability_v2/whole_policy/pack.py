"""Archive the frozen inference code and paired evidence without the training environment."""
from pathlib import Path
import zipfile
root=Path(__file__).resolve().parent
if __name__=='__main__':
    names=['README.md','network.py','inference.py','plan_file.py','inspect_release.py']
    names+=['results/'+f for f in ['whole.pt','example.npz','demo.npz','report.json','baseline.json','learned.json','oblique.json','gpu_latency.json','training_summary.json']]
    out=root/'results'/'M545-whole-policy.zip'
    with zipfile.ZipFile(out.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED) as z:
        for name in names:z.write(root/name,'M545-whole-policy/'+name)
    out.with_suffix('.tmp').replace(out)
    with zipfile.ZipFile(out) as z:assert z.testzip() is None
