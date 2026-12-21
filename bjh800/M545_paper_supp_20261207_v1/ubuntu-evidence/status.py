from jobspec import *
import json
def last(l):
 try:
  a=json.loads(l.read_text().splitlines()[-1]);return (a['iteration'],round(a.get('elapsed_s',0)))
 except (ValueError,IndexError,FileNotFoundError):return None
for host in ['remote-trained','trained']:
 print(host)
 for p in sorted((R/host).glob('*')):
  print(' ',p.name,' '.join(k.parent.name+'='+str(last(k)) for k in sorted(p.glob('*/log.jsonl'))))
for part in ['controls','ood','models','refit']:
 paths=list((R/'results'/part).glob('*.jsonl'));print(part,sum(1 for p in paths if len(p.read_text().splitlines())==228),'complete,',len(paths),'started')
