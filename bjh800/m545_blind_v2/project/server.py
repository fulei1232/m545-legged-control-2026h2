"""Serve the manual M545 simulator on the loopback interface."""
import asyncio
import io
import json
import argparse
import secrets
import struct
import time
from urllib.parse import urlsplit
from aiohttp import web, WSMsgType
import numpy as np
from drive import Drive, DT
from ground import HERE
from render import Renderer, SW, SH, norm

def fresh(level):
    first=2_000_000_000+(level-2_000_000_000)%3
    return first+3*secrets.randbelow((2_999_999_999-first)//3+1)

class Session:
    def __init__(self):
        self.world=Drive(fresh(1))
        self.mode="blind"
        self.view=Renderer(self.world)
        self.busy=False

    def map_info(self):
        r=self.world.road
        return dict(route=r.route(),mode=self.mode,level=r.level,banks=round(max(map(abs,r.banks)),1),
                    pit=round(100*max(r.pits)),bends=r.bends)

    def frame(self,camera,contours):
        s=self.world
        p=s.d.xpos[s.base]
        rot=s.d.xmat[s.base].reshape(3,3)
        forward=rot[:,0].copy();forward[2]=0;forward=norm(forward)
        left=np.cross([0.,0.,1.],forward)
        target=p+.45*forward+np.array([0.,0.,1.15])
        look_from=-8.5*forward-5.6*left+np.array([0.,0.,4.7])
        if camera=='side':
            look_from=1.7*forward-10*left+np.array([0.,0.,3.7])
        if camera=='site':
            target=np.r_[np.mean(s.road.route(),axis=0),.6]
            look_from=np.array([-5.,-44.,32.])
        pic,P=self.view.render(s.d,target+look_from,target,contours)
        def project(point):
            v=P@np.r_[point,1.]
            return [round((1+v[0]/v[3])*SW/2,1),round((1-v[1]/v[3])*SH/2,1)]
        data=s.telemetry()
        right=norm(np.cross(-look_from,[0,0,1]))
        data['lines']=[project(v) for v in (p,p+[0,0,2.55],p+rot[:,2]*2.3,p-1.5*right,p+1.5*right)]
        buf=io.BytesIO();pic.save(buf,format='JPEG',quality=80)
        return data,buf.getvalue()

    async def connect(self,request):
        origin=urlsplit(request.headers.get('Origin',''))
        if origin.scheme!='http' or origin.netloc!=request.host:
            raise web.HTTPForbidden()
        if self.busy:raise web.HTTPConflict(text='驾驶台已在另一个窗口打开。')
        self.busy=True
        ws=web.WebSocketResponse(max_msg_size=512,heartbeat=20)
        try:
            await ws.prepare(request)
            await ws.send_json(self.map_info())
            state=dict(throttle=0,turn=0,camera='follow',action='drive',last_input=0.,
                       contours=False,paused=False,sent=0,acked=0,notice='')
            async def stream():
                previous=time.monotonic()
                remaining=0.
                last_frame=0.
                while not ws.closed:
                    now=time.monotonic()
                    delta=min(now-previous,.15)
                    previous=now
                    world=self.world
                    if state['action'] in ('reset','new','map'):
                        changed=state['action']!='reset'
                        seed=state.get("map",world.seed) if state["action"]=="map" else world.seed
                        world.reset(fresh(state.get('level',world.road.level)) if state['action']=='new' else seed)
                        state.pop('level',None)
                        if changed:self.view.update_terrain(world)
                        await ws.send_json(dict(route=world.road.route(),mode=self.mode,level=self.world.road.level,banks=round(max(abs(i) for i in self.world.road.banks),1),pit=round(100*max(self.world.road.pits)),bends=self.world.road.bends))
                        state.update(action='drive',turn=0,throttle=0,notice='已换地形' if changed else '已回到起点')
                        remaining=0.;previous=time.monotonic()
                    elif not state['paused']:
                        alive=now-state['last_input']<.8
                        throttle=state['throttle'] if alive else 0
                        turn=state['turn'] if alive else 0
                        remaining+=delta
                        while remaining>=DT:
                            world.step((.85 if throttle>=0 else .55)*throttle,.16*turn,mode=self.mode,log=world.monitor)
                            remaining-=DT
                        if not world.inside():
                            world.reset(world.seed);remaining=0.
                            state.update(notice='已到场地边界，回到起点',turn=0,throttle=0)
                    if now-last_frame>=.077 and state['sent']-state['acked']<3:
                        data,jpeg=self.frame(state['camera'],state['contours'])
                        state['sent']+=1
                        data.update(seq=state['sent'],notice=state['notice'],mode=self.mode)
                        state['notice']=''
                        header=json.dumps(data,separators=(',',':'),allow_nan=False).encode()
                        await ws.send_bytes(struct.pack('!I',len(header))+header+jpeg)
                        last_frame=now
                    await asyncio.sleep(.012)
            pump=asyncio.create_task(stream())
            def stream_ended(task):
                if not task.cancelled() and task.exception() is not None:
                    asyncio.create_task(ws.close(code=1011,message=b'frame error'))
            pump.add_done_callback(stream_ended)
            try:
                async for msg in ws:
                    if msg.type!=WSMsgType.TEXT:break
                    try:
                        cmd=json.loads(msg.data)
                        if not isinstance(cmd,dict):raise ValueError()
                        if set(cmd)=={'map'}:
                            seed=cmd['map']
                            if type(seed) is not int or not (2_000_000_000<=seed<3_000_000_000 or 1_600_000<=seed<1_600_096 or 12_600_000<=seed<12_600_036):raise ValueError()
                            state.update(action='map',map=seed,turn=0,throttle=0);continue
                        if set(cmd)=={'level'}:
                            level=cmd['level']
                            if type(level) is not int or level not in (0,1,2):raise ValueError()
                            state.update(action='new',level=level,turn=0,throttle=0);continue
                        if set(cmd)=={'mode'}:
                            if cmd['mode'] not in ('blind','legacy','hold'):raise ValueError()
                            self.mode=cmd['mode'];state.update(action='reset',turn=0,throttle=0)
                            continue
                        if set(cmd)=={'ack'}:
                            ack=cmd['ack']
                            if type(ack) is not int or not 0<=ack<=state['sent']:raise ValueError()
                            state['acked']=max(ack,state['acked'])
                            continue
                        throttle=cmd.get('throttle');turn=cmd.get('turn')
                        if any(type(v) is not int or v not in (-1,0,1) for v in (throttle,turn)):raise ValueError()
                        camera=cmd.get('camera','follow');action=cmd.get('action','drive')
                        contours=cmd.get('contours',False)
                        if type(contours) is not bool:raise ValueError()
                        if camera not in ('follow','side','site') or action not in ('drive','reset','new','pause'):raise ValueError()
                    except (ValueError,TypeError):
                        await ws.close(code=1008,message=b'invalid controls');break
                    state.update(throttle=throttle,turn=turn,camera=camera,contours=contours,paused=action=='pause',last_input=time.monotonic())
                    if action in ('reset','new'):state['action']=action
            finally:
                pump.cancel()
                await asyncio.gather(pump,return_exceptions=True)
        except (ConnectionResetError,BrokenPipeError):
            pass
        finally:
            self.busy=False
        return ws

async def index(request):
    return web.FileResponse(HERE/'index.html',headers={'Cache-Control':'no-store'})

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--tail-ip')
    parser.add_argument('--windows-peer')
    parser.add_argument('--port',type=int,default=8770)
    parser.add_argument('--open-browser',action='store_true')
    args=parser.parse_args()
    if bool(args.tail_ip)!=bool(args.windows_peer): parser.error('Supply both tailnet addresses.')
    allowed={'127.0.0.1'}
    hosts=['127.0.0.1']
    if args.tail_ip:
        allowed.update([args.windows_peer,args.tail_ip])
        hosts.append(args.tail_ip)
    @web.middleware
    async def restrict_peer(request,handler):
        if request.remote not in allowed:raise web.HTTPForbidden()
        return await handler(request)
    session=Session()
    app=web.Application(client_max_size=1024,middlewares=[restrict_peer])
    app.router.add_get('/',index);app.router.add_get('/drive',session.connect)
    if args.open_browser:
        import webbrowser
        async def show_local_dashboard(app):
            asyncio.get_running_loop().call_later(1,webbrowser.open,f'http://127.0.0.1:{args.port}/')
        app.on_startup.append(show_local_dashboard)
    try:
        web.run_app(app,host=hosts,port=args.port,access_log=None)
    finally:
        session.view.context.free()
