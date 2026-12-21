import sys,os,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'engine'))
from drive import *
from conditions import clearance
e=Drive(11300009)
assert np.isfinite(e.obs).all()
print(os.getenv('CONDITION'),os.getenv('FAMILY'),e.m.body_mass.sum(),e.d.subtree_com[e.base].round(3),e.d.xpos[e.m.body('SHOVEL').id].round(3),round(clearance(e),5) if F=='clear' else '')
if F=='oracle':
 l=e.d.sensordata.clip(0);assert abs(e.obs[0,2]-(l@MODES[:,2]/max(1,l.sum()))/.18)<1e-9
if F=='nodiag':assert max(abs(e.obs[:2,2]))==0
