"""Numerical PPO rollout batches over an authenticated SSH pipe. Never unpickle network data."""
import io,struct,sys,os
import numpy as np
KINDS={'trial':0,'sample_episode':1}
def send(f,arrays):
 b=io.BytesIO();np.savez(b,**arrays);data=b.getvalue();assert len(data)<64*1024**2
 f.write(struct.pack('>I',len(data)));f.write(data);f.flush()
def receive(f):
 h=f.read(4)
 if not h:return None
 if len(h)!=4:raise EOFError('partial batch header')
 n,=struct.unpack('>I',h)
 if not 0<n<64*1024**2:raise ValueError('invalid batch length')
 b=f.read(n)
 if len(b)!=n:raise EOFError('partial rollout batch')
 with np.load(io.BytesIO(b),allow_pickle=False) as a:return {k:a[k] for k in a.files}
class LinkedPool:
 def __enter__(self):self.write=sys.stdout.buffer;sys.stdout=sys.stderr;return self
 def __exit__(self,*detail):return False
 def map(self,fn,jobs,chunksize=1):
  jobs=list(jobs);w=jobs[0][2];assert isinstance(w,dict) and all(j[2] is w and j[3:] == ('blind',False) for j in jobs)
  k=KINDS[fn.__name__]
  send(self.write,dict(kind=np.array(k),seeds=np.array([j[0] for j in jobs]),styles=np.array([j[1] for j in jobs]),**{'w_'+a:b for a,b in w.items()}))
  d=receive(sys.stdin.buffer)
  if d is None:raise EOFError('rollout workers disconnected')
  if not k:
   assert d['score'].shape==(len(jobs),2);return d['score'].tolist()
  lengths=d['lengths'];assert len(lengths)==len(jobs) and all(lengths>0) and all(len(d[n])==lengths.sum() for n in ['xs','zs','rewards'])
  cuts=lengths.cumsum()[:-1];return list(zip(*(np.split(d[n],cuts) for n in ['xs','zs','rewards'])))
def rollout_pool(workers):
 if os.getenv('M545_PPO_LINK')=='learner':return LinkedPool()
 from multiprocessing import get_context
 return get_context('fork').Pool(workers)
