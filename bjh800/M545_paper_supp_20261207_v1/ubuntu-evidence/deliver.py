from jobspec import R
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import sha256
import os,sys,json
O=R.parents[2]/'outputs';name='M545_盲走底盘调平控制_补实验修订稿.docx'
dst=O/name;pack=O/'M545_补实验_数据代码和权重.zip'
assert dst.is_file() and (R/'tables/oracle_bootstrap.csv').is_file()
with ZipFile(dst) as z:
 assert z.testzip() is None
 orig=O/'M545_步履式挖掘机盲走底盘调平控制_图1和图2b修订版.docx'
 with ZipFile(orig) as a:
  for n in a.namelist():
   if n.startswith('word/media/'):assert z.read(n)==a.read(n),n
 xml=z.read('word/document.xml').decode()
 for x in ['5.11 研究局限','表 10','图 13','间隙惩罚','组合重档','三次独立训练']:assert x in xml,x
 assert '未对 7 维奇对称特征中的单项特征、残差网络宽度或对角跟踪误差代理项开展逐项消融试验' not in xml
skip={'__pycache__','qa','rendered','renders'}
selected={}
def add(p):
 rel=p.relative_to(R).as_posix();selected[rel]=p
for p in R.glob('*'):
 if p.is_file() and p.suffix in ['.py','.md','.sh','.enabled']:add(p)
for part in ['gpu_physics','engine','base','figures','tables','plan','results','trained','remote-trained']:
 for p in (R/part).rglob('*'):
  if not p.is_file() or skip.intersection(p.relative_to(R).parts) or p.name.endswith(('.pid','.pyc','.stdout','.log','.alignment.svg')):continue
  if 'interrupted-' in str(p):continue
  if part in ['trained','remote-trained'] and p.name.startswith('iter_') and not (p.name=='iter_000.npz' and p.parent.name=='s2' and p.parent.parent.name in ['full-101','randinit-101']):continue
  if p.suffix in ('.jsonl','.json','.pdf','.svg','.png','.csv','.gz','.md','.npz','.npy','.xml','.py','.sh','.txt') or p.name=='DONE':add(p)
for paper in [orig,dst,dst.with_suffix('.pdf')]:
 assert paper.is_file()
 selected['manuscripts/'+paper.name]=paper
manifest=''.join(sha256(p.read_bytes()).hexdigest()+'  '+n+'\n' for n,p in sorted(selected.items()))
with ZipFile(pack,'w',compression=ZIP_DEFLATED,compresslevel=6) as z:
 for n,p in sorted(selected.items()):z.write(p,'M545-supplement/'+n)
 z.writestr('M545-supplement/SHA256SUMS',manifest)
with ZipFile(pack) as z:
 assert z.testzip() is None and 'M545-supplement/tables/episodes.csv.gz' in z.namelist()
for target,alias in [(dst,'M545-Paper-Experiments.docx'),(pack,'M545-Experiment-Evidence.zip')]:
 a=Path.home()/alias
 if not a.exists():os.link(target,a)
 assert a.samefile(target)
 print(a,target,sha256(target.read_bytes()).hexdigest(),target.stat().st_size)
