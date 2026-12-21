from pathlib import Path
"""Local interactive map selection, planning and live MuJoCo driving."""
import asyncio, io, json, os, time, zipfile
from urllib.parse import urlsplit
from aiohttp import web, WSMsgType
from serve import create, lookup, ROOT, np
from drive_plan import route, NoRoute, parking_mask
from PIL import Image
from driver import Driver
from drive_view import FollowView

WHOLE=None
EXAMPLES={}

async def page(req):return web.FileResponse(ROOT/'drive.html')
async def map_data(req):
    try:p,img=lookup(req.match_info['key'])
    except ValueError:raise web.HTTPNotFound()
    if req.match_info['kind']=='image':return web.Response(body=img,content_type='image/png')
    if req.match_info['kind']=='parking':
        if not hasattr(p,'parking_png'):
            mask,stride=parking_mask(p);g=p.snapshot[0]
            # Align the nearest sampled terrain node with its actual map coordinate.
            rows=np.minimum((np.arange(g.z.shape[0])+stride//2)//stride,mask.shape[0]-1)
            cols=np.minimum((np.arange(g.z.shape[1])+stride//2)//stride,mask.shape[1]-1)
            alpha=168*(1-mask[rows[::-1,None],cols])
            overlay=Image.new('RGBA',(len(cols),len(rows)),(22,21,31))
            overlay.putalpha(Image.fromarray(alpha));out=io.BytesIO();overlay.save(out,format='PNG')
            p.parking_png=out.getvalue()
        return web.Response(body=p.parking_png,content_type='image/png')
    g=p.snapshot[0];return web.json_response(dict(origin=g.origin.tolist(),shape=g.z.shape,res=g.res,manual_step=True,four_step=True,whole_policy=WHOLE is not None,bend_demo='whole_bend' in EXAMPLES,example_ab=EXAMPLES.get(req.match_info['key'])))
def same_origin(req):
    origin=req.headers.get('Origin')
    if origin and urlsplit(origin).netloc!=req.host:raise web.HTTPForbidden()
async def upload(req):
    same_origin(req)
    try:
        blob=io.BytesIO(await req.read())
        with zipfile.ZipFile(blob) as f:
            if len(f.infolist())>12 or sum(x.file_size for x in f.infolist())>20_000_000:raise ValueError('文件过大')
        with np.load(blob,allow_pickle=False) as d:
            z=d['z']
            if z.ndim!=2 or z.size*float(d['res'])**2>30000 or not np.isfinite(z).all() or z.size>320000:raise ValueError('驾驶地图需要有限高程，最多 32 万格、3 万平方米')
            key=create(z,d['origin'],float(d['res']))
        return web.json_response(dict(key=key))
    except (ValueError,KeyError,TypeError,zipfile.BadZipFile) as e:raise web.HTTPBadRequest(text=str(e))
async def session(req):
    same_origin(req)
    ws=web.WebSocketResponse(max_msg_size=16384);await ws.prepare(req)
    driver=view=plan=grid=None
    paused=False;rate=1
    def clear():
        nonlocal driver,view
        if view:view.close()
        driver=view=None
    async def frame():
        await ws.send_json(dict(type='state',**driver.telemetry()))
        await ws.send_bytes(view.frame(driver))
    try:
        async for msg in ws:
            if msg.type!=WSMsgType.TEXT:break
            try:
                q=json.loads(msg.data);cmd=q['cmd']
                if cmd=='plan':
                    clear();plan=None
                    planner,_=lookup(q['map']);grid=planner.snapshot[0]
                    stamp=time.perf_counter()
                    try:
                        if q.get('policy')=='whole' and WHOLE is not None:
                            plan=WHOLE.plan(grid.z,grid.origin,grid.res,q['a'],q['b'])
                        else:
                            plan=route(planner,q['a'],q['b'])
                    except NoRoute as e:
                        await ws.send_json(dict(type='failed',message=str(e),ms=(time.perf_counter()-stamp)*1000,seq=q['seq']));continue
                    xy=plan['xy'];ids=np.unique(np.r_[0,np.arange(1,len(xy),max(1,len(xy)//800)) ,len(xy)-1])
                    reverse=np.flatnonzero(plan['gear']<0)
                    runs=np.split(reverse,np.flatnonzero(np.diff(reverse)>1)+1) if len(reverse) else []
                    reverse_lines=[xy[block[0]:block[-1]+2].tolist() for block in runs]
                    reverse_m=float(np.linalg.norm(xy[reverse+1]-xy[reverse],axis=1).sum())
                    await ws.send_json(dict(type='plan',reverse=reverse_lines,reverse_m=reverse_m,seq=q['seq'],xy=xy[ids].tolist(),yaw=np.degrees(plan['yaw'][[0,-1]]).tolist(),
                                            length=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()),ms=plan['ms'],steps=len(plan['maneuvers'])))
                elif cmd=='start' and plan is not None:
                    clear();paused=False
                    try:
                        driver=Driver(grid,plan,planner)
                        if q.get('manual') is True:driver.take_over()
                        view=FollowView(driver)
                    except AssertionError:
                        clear();raise ValueError('起点静置后轮载不足，无法发车，请重选 A')
                    await ws.send_json(dict(type='started'));await frame()
                elif cmd=='frame' and driver and not paused:
                    start=time.monotonic()
                    for _ in range(2*rate):driver.tick()
                    await frame()
                    await asyncio.sleep(max(0,.1-(time.monotonic()-start)))
                elif cmd=='manual' and driver:
                    driver.take_over()
                    await ws.send_json(dict(type='state',**driver.telemetry()))
                elif cmd=='keys' and driver:
                    driver.keys=set(q['keys']) & set('wasd ')
                elif cmd=='rate':rate=2 if q['value']==2 else 1
                elif cmd=='pause':
                    paused=bool(q['value'])
                    if driver:driver.keys.clear()
                elif cmd=='reset':
                    clear();plan=None
            except (ValueError,KeyError,TypeError,RuntimeError) as e:
                await ws.send_json(dict(type='error',message=str(e)))
    except ConnectionResetError:
        pass
    finally:clear()
    return ws

if __name__=='__main__':
    for key,path in [('previous',ROOT/'original.npz'),('fork',ROOT/'tests/fork/balanced/map.npz')]:
        with np.load(path,allow_pickle=False) as z:create(z['z'],z['origin'],float(z['res']),key)
    from grounds import ridge_map
    ridge=ridge_map();create(ridge.z,ridge.origin,ridge.res,'ridge')
    from fork_test import fork_map
    paired,*_=fork_map(inner=.88);create(paired.z,paired.origin,paired.res,'paired')
    if os.environ.get('M545_WHOLE_WEIGHTS'):
        import sys
        sys.path.insert(0,str(ROOT.parent/'whole_policy'))
        from inference import WholePlanner,torch
        torch.set_num_threads(1)
        WHOLE=WholePlanner(os.environ['M545_WHOLE_WEIGHTS'])
        with np.load(ROOT.parent/'whole_policy'/'results'/'demo.npz') as demo:
            create(demo['z'],demo['origin'],float(demo['res']),'whole_demo')
            EXAMPLES['whole_demo']=[demo['a'].tolist(),demo['b'].tolist()]
        bend=Path(os.environ['M545_WHOLE_WEIGHTS']).with_name('bend_demo.npz')
        if bend.exists():
            with np.load(bend,allow_pickle=False) as demo:
                create(demo['z'],demo['origin'],float(demo['res']),'whole_bend')
                EXAMPLES['whole_bend']=[demo['a'].tolist(),demo['b'].tolist()]
    app=web.Application(client_max_size=8_000_000)
    app.add_routes([web.get('/',page),web.get('/ws',session),web.post('/upload',upload),
                    web.get('/{kind:meta|image|parking}/{key}',map_data)])
    hosts=['127.0.0.1']
    lan_ip=os.environ.get('M545_DRIVE_LAN_IP')
    if lan_ip and lan_ip not in hosts:
        hosts.append(lan_ip)
    if WHOLE is not None:
        async def download(req):
            return web.FileResponse(Path(os.environ['M545_WHOLE_WEIGHTS']).resolve().with_name('M545-whole-policy.zip'),
                                    headers={'Content-Disposition':'attachment; filename="M545-whole-policy.zip"'})
        app.router.add_get('/M545-whole-policy.zip',download)
    web.run_app(app,host=hosts,port=int(os.environ.get("M545_DRIVE_PORT","8894")),access_log=None)
