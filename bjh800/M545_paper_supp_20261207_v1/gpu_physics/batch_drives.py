"""One independent queue per physical GPU. Jobs never overwrite the eight prespecified pilot comparisons."""
from pathlib import Path
import os,sys,json
from paired_drive import main
G=Path(__file__).resolve().parent;i=int(os.environ['CUDA_VISIBLE_DEVICES']);D=G/'cross-backend';D.mkdir(exist_ok=True)
for protocol,seeds in [('road',range(1600000,1600096)),('keys',range(12600000,12600036))]:
 for seed in seeds[i::4]:
  out=D/f'{protocol}-{seed}.json'
  if out.is_file() and len(json.loads(out.read_text())['case'])==(2 if protocol=='road' else 1):continue
  os.environ.update(GPU_PROTOCOL=protocol,PILOT_SEED=str(seed),PILOT_CAP='128',GPU_RESULT=str(out))
  main()
