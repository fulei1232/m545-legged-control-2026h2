"""Serve the live M545 route planner to a browser, with immutable, bounded map snapshots."""
import argparse,io,json,secrets,threading,time,zipfile
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from PIL import Image
from realtime import OnlinePlanner,NoRoute,ROOT,np
MAPS=OrderedDict();LOCK=threading.Lock()
def create(z,origin,res,alias=None):
    if z.ndim!=2 or min(z.shape)<8 or max(z.shape)>2048 or z.size>1100000 or not .05<=float(res)<=1 or np.isinf(z).any():raise ValueError('地图需要为 0.05–1 m 分辨率、最多 110 万格的二维高程数组')
    p=OnlinePlanner(z,origin,res);palette=np.array([[48,60,171],[43,155,217],[112,193,162],[247,201,81],[220,79,51]])
    color=np.stack([np.interp(z,[-1.5,-.55,0,.65,2.],c) for c in palette.T],axis=-1)
    color[~np.isfinite(z)]=[58,62,65]
    png=io.BytesIO();Image.fromarray(color[::-1].astype('uint8')).save(png,format='PNG')
    key=alias or secrets.token_urlsafe(12);item=(p,png.getvalue())
    with LOCK:
        MAPS[key]=item
        while len(MAPS)>10:del MAPS[next(k for k in MAPS if k not in ('previous','fork','paired','ridge','whole_demo','whole_bend'))]
    return key
def lookup(key):
    with LOCK:
        if key not in MAPS:raise ValueError('地图快照已过期，请重新载入')
        return MAPS[key]
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def respond(self,data,mime='application/json',status=200):
        if mime=='application/json':data=json.dumps(data,allow_nan=False,separators=(',',':')).encode()
        self.send_response(status);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.end_headers()
        try:self.wfile.write(data)
        except (ConnectionResetError,BrokenPipeError):pass
    def do_GET(self):
        if self.path=='/':return self.respond((ROOT/'live.html').read_bytes(),'text/html; charset=utf-8')
        try:
            kind,key=self.path.strip('/').split('/');p,png=lookup(key);g=p.snapshot[0]
            if kind=='image':return self.respond(png,'image/png')
            if kind=='meta':return self.respond(dict(id=key,origin=g.origin.tolist(),res=g.res,shape=g.z.shape))
        except ValueError:pass
        self.respond({'error':'找不到资源'},status=404)
    def do_POST(self):
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=12_000_000:raise ValueError('请求大小不符')
            raw=self.rfile.read(size)
            if self.path=='/upload':
                with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                    if len(zf.infolist())>12 or sum(i.file_size for i in zf.infolist())>20_000_000:raise ValueError('地图文件过大')
                with np.load(io.BytesIO(raw),allow_pickle=False) as z:key=create(z['z'],z['origin'],float(z['res']))
                return self.respond({'id':key})
            q=json.loads(raw);p,_=lookup(q['id']);g=p.snapshot[0]
            if self.path=='/edit':
                pt=np.asarray(q['xy'],float)
                if pt.shape!=(2,) or not np.isfinite(pt).all():raise ValueError('无效位置')
                x=(np.arange(g.z.shape[1])*g.res+g.origin[0]-pt[0])[None,:]
                y=(np.arange(g.z.shape[0])*g.res+g.origin[1]-pt[1])[:,None]
                z=g.z.copy();z+=1.2*np.clip((2.1-np.maximum(abs(x),abs(y)))/.35,0,1)
                return self.respond({'id':create(z,g.origin,g.res)})
            if self.path!='/plan':raise ValueError('无效操作')
            tic=time.perf_counter();r=p.plan(q['a'],q['b'])
            return self.respond(dict(xy=r['xy'].round(4).tolist(),maneuvers=r['maneuvers'],arrived=r['arrived'],ms=(time.perf_counter()-tic)*1000))
        except NoRoute as exc:self.respond({'error':'在当前轮腿运动范围内没有可行路线','detail':str(exc)},status=422)
        except (ValueError,KeyError,TypeError,IndexError,zipfile.BadZipFile,OverflowError) as exc:self.respond({'error':str(exc)},status=400)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--bind',default='127.0.0.1');ap.add_argument('--port',type=int,default=8893);args=ap.parse_args()
    for key,path in [('previous',ROOT/'original.npz'),('fork',ROOT/'tests/fork/balanced/map.npz')]:
        with np.load(path,allow_pickle=False) as z:create(z['z'],z['origin'],float(z['res']),key)
    print(f'http://{args.bind}:{args.port}',flush=True);ThreadingHTTPServer((args.bind,args.port),Handler).serve_forever()
if __name__=='__main__':main()
