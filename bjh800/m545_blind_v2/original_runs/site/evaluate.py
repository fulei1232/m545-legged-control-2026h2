# The two candidates are ranked strictly on validation maps before opening the test set.
from pathlib import Path
import time,subprocess,sys
for _ in range(1080):
    if Path('selection.json').exists() and Path('release.npz').exists():break
    time.sleep(5)
else:raise RuntimeError('release selection not received')
subprocess.run([sys.executable,'-B','-u','eval_frozen.py','--weights','release.npz','--workers','26','--out','test.json'],check=True)
