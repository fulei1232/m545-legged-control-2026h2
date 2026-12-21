"""Freeze the release by validation results before running the distinct test families."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
from terrain_bench import summary


def main(root):
    py=sys.executable
    src=Path(__file__).resolve().parent
    valid=root/'compare'; valid.mkdir(exist_ok=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    ranked=root/'fit_returns'/'ranked.pt'
    state=torch.load(ranked,weights_only=True)
    state['support_trim']=torch.tensor(True)
    ranked_trim=root/'fit_returns'/'ranked_trim.pt'
    torch.save(state,ranked_trim)
    masked=[root/'trained'/'trimmed.pt',root/'trained'/'seed3.pt',ranked,ranked_trim]
    # Reuse the identical, previously completed validation episodes.
    for name,old in [('trimmed',root/'valtrim'/'trimmed.json'),('seed3',root/'val'/'seed3.json')]:
        if not (valid/(name+'.json')).exists():
            (valid/(name+'.json')).write_bytes(old.read_bytes())
    subprocess.run([py,'-u',str(src/'terrain_bench.py'),str(valid),*map(str,masked),'--n','160'],check=True,env=env)
    metrics={p:summary(json.loads((valid/(p.stem+'.json')).read_text())) for p in masked}
    best_count=max(m['stable5'] for m in metrics.values())
    eligible=[p for p in masked if metrics[p]['stable5']>=best_count-.02*metrics[p]['n']]
    winner=min(eligible,key=lambda p:(metrics[p]['over10'],metrics[p]['worst'],-metrics[p]['passed']))
    coverage=max(masked,key=lambda p:(metrics[p]['stable5'],metrics[p]['passed']))
    frozen=dict(weight=str(winner),coverage_weight=str(coverage),validation=metrics[winner],
                criterion='Within 2 percentage points of best stable arrival rate, minimize peaks >10 degrees, then worst peak')
    (root/'stable_frozen.json').write_text(json.dumps(frozen))
    print('Stability selection',winner,flush=True)
    subprocess.run([py,'-u',str(src/'terrain_bench.py'),str(root/'test'),str(winner),'--n','1000','--test'],check=True,env=env)
    # Evaluate removal of the world-model leg update on the same first 250 tests.
    nolegs=torch.load(winner,weights_only=True)
    nolegs['correction_gain'].zero_()
    ablation=root/'trained'/(winner.stem+'_no_world.pt')
    torch.save(nolegs,ablation)
    subprocess.run([py,'-u',str(src/'terrain_bench.py'),str(root/'stability_ablation'),str(ablation),'--n','250','--test'],check=True,env=env)
    subprocess.run([py,'-u',str(src/'terrain_report.py'),str(root),str(root/'stable_release'),str(winner)],check=True,env=env)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path)
    main(ap.parse_args().root.resolve())
