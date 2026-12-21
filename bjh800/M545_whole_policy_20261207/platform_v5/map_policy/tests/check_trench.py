"""Run the frozen contact gate on unseen trenches and on two cases it must refuse."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from trench_support import run,survey


def trial(seed):
    rng=np.random.default_rng(seed)
    case=dict(width=float(rng.uniform(.28,.70)),depth=float(rng.uniform(.45,1.05)),
              skew=float(rng.choice([-1,1])*rng.uniform(.65,.91)),side=0)
    try:
        r,_=run(survey(**case))
    except ValueError as exc:
        r=dict(ok=False,reason=str(exc))
    return dict(seed=seed,case=case,result=r)


if __name__=='__main__':
    with ProcessPoolExecutor(12) as pool:
        rows=list(pool.map(trial,range(952100,952228)))
    disabled,_=run(survey(),disabled_bucket=True)
    assert not disabled['ok'] and not disabled['lifted'] and disabled['unsupported_ticks']==0
    try:
        run(survey(width=2.))
    except ValueError as exc:
        wide=str(exc)
    else:
        raise AssertionError('Wide trench was not rejected')
    for row in rows:
        r=row['result']
        assert r.get('unsupported_ticks',0)==0
        if r['ok']:
            assert r['unsupported_ticks']==0 and r['crossed_unloaded']==[0,1,2,3] and r['peak_tilt']<=5.
    out=dict(heldout=rows,disabled=disabled,wide_rejection=wide)
    (ROOT/'results/bucket_platform/trench/checks.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
    print(sum(row['result']['ok'] for row in rows),'/',len(rows))
