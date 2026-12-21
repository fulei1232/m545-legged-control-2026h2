from trench_ppo_train import *
from trench_rl import load_placement
def main():
 out=Path('results/trench_ppo')
 weights=load_weights(out/'actor.npz')
 selected=json.loads((out/'release_test.json').read_text())['selected']
 with ProcessPoolExecutor(36) as pool:
  ids=range(8400000,8400096)
  low=evaluate(pool,weights,ids)
  site=[row[0] for row in pool.map(rollout,[(s,None,None,PLACEMENTS[c]) for s,c in zip(ids,selected[3:])])]
 dump(out/'ablation.json',dict(ppo_only=low,site_only=site))
 print('PPO',sum(r['ok'] for r in low),'site',sum(r['ok'] for r in site))
if __name__=='__main__':
 from trench_rl import PLACEMENTS
 main()
