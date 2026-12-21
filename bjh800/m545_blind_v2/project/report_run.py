import json,hashlib
from pathlib import Path
from ground import HERE

d=HERE/'run'
if __name__=='__main__':
    pick=json.loads((d/'selection.json').read_text());test=json.loads((d/'test.json').read_text())
    assert hashlib.sha256((HERE/'blind.npz').read_bytes()).hexdigest()==pick['sha256']
    modes=('blind','legacy','hold')
    assert {(r['seed'],r['style'],r['mode']) for r in test['rows']}=={(s,i,m) for s in range(1_600_000,1_600_096) for i in (0,2) for m in modes}
    assert len(test['rows'])==576
    assert {(r['seed'],r['mode']) for r in test['manual_drives']}=={(s,m) for s in range(12_600_000,12_600_036) for m in modes}
    assert len(test['manual_drives'])==108
    assert all(0<=r['rms_deg']<=r['peak_deg']+.0001 and r['unloaded_s']>=0 for r in test['rows']+test['manual_drives'])
    info={}
    for name in ('phase1','phase2','site_ars','site_ppo'):
        rows=[json.loads(l) for l in (d/(name+'.jsonl')).read_text().splitlines()]
        best=[r for r in rows if r.get('selected')][-1]
        info[name]={'last':rows[-1],'best':best}
    stage='site_ars' if 'ars' in pick['selected'] else 'site_ppo'
    chain=[info[n]['best'] for n in ('phase1','phase2',stage)]
    sums={k:sum(r[k] for r in chain) for k in ('training_steps','training_maps','training_episodes','elapsed_s')}
    sums['sim_hours']=sums['training_steps']*.05/3600
    man={};worst={}
    for m in ('blind','legacy','hold'):
        g=[r for r in test['manual_drives'] if r['mode']==m]
        man[m]=dict(runs=len(g),completed=sum(r['finished_commands'] for r in g),
                    avg_rms_deg=sum(r['rms_deg'] for r in g)/len(g),peak_deg=max(r['peak_deg'] for r in g),
                    low_runs=sum(r['unloaded_s']>0 for r in g),unloaded_s=sum(r['unloaded_s'] for r in g),
                    body_contacts=sum(r['body_contact'] for r in g))
        if m=='blind':
            worst['reference']=max((r for r in test['rows'] if r['mode']==m),key=lambda r:r['unloaded_s'])
            worst['free_drive']=max(g,key=lambda r:r['unloaded_s'])
    out=dict(selection=pick,stages=info,selected_lineage=sums,on_route=test['summary'],by_tier=test['by_difficulty'],manual=man,examples=worst)
    (d/'summary.json').write_text(json.dumps(out,indent=2))
    for k in ('selected_lineage','on_route','by_tier','manual','examples'):print(k,json.dumps(out[k]))
