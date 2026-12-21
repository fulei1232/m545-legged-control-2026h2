"""Choose the release on the validation cases before starting the independent test."""
import argparse,json
from pathlib import Path
from shutil import copyfile
def read(p):return json.loads(p.read_text())
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);args=ap.parse_args()
    root=args.root;dirs=['joint','guided']
    def key(k):
        sel=read(root/k/'gate_selection.json')
        import ast
        score=ast.literal_eval((root/k/'gate.log').read_text().split('frozen ')[-1].strip())[0]
        return sel['validation_success'],score[1]
    best=max(dirs,key=key);out=root/'release';out.mkdir(exist_ok=True)
    copyfile(root/best/'whole.pt',out/'whole.pt')
    summary=dict(chosen=best,gate=read(root/best/'gate_selection.json'),validation={k:key(k) for k in dirs},
        pretrain=[read(root/'trained'/f'train{i}.json') for i in range(4)],
        swing=[read(root/'refined'/f'refine{i}.json') for i in range(4)],
        rolling=[read(root/best/f'roll{i}.json') for i in range(4)],
        swing_selection=read(root/'refined'/'physics_train'/'selection.json'),
        earlier_search=read(root/'trained'/'physics_train'/'selection.json'),
        heldout={'regular_rough_cross':[872100,872195],'oblique':[912300,912331]})
    (out/'training_summary.json').write_text(json.dumps(summary,indent=1));print(best,summary['validation'])
