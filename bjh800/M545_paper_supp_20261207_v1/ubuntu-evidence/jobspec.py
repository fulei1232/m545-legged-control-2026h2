from pathlib import Path
R=Path(__file__).resolve().parent
jobs=[(f,k,a) for f in ['full','nodiag','oracle','direct_ppo'] for k in (101,202,303) for a in (('ars','ppo') if f=='full' else ('ppo',) if f=='direct_ppo' else ('ars',))]+[(f,101,a) for f,a in [('linear','ars'),('gainonly','ars'),('direct_struct','ars'),('nocurr_ars','ars'),('nocurr_ppo','ppo'),('nores','ars'),('noschedule','ars'),('randinit','ars')]]
local={'nores','noschedule'}
