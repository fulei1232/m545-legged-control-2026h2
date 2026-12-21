"""Film a frozen policy on a reproducible, private driving map (2x playback)."""
from pathlib import Path
from functools import lru_cache
import argparse,io,math,subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from server import Session
from drive import DT
from render import SW,SH

@lru_cache()
def font(n):
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',n,index=2)

def main(seed,out):
    session=Session();e=session.world;e.reset(seed);session.view.update_terrain(e)
    r=e.road; route=np.array(r.route());trail=[];hist=[];peak=0.
    W,H=1280,766;teal='#78ecce';tan='#d4aa7c';fg='#edf2ed';muted='#b2c1c8';blue='#8ecbff';pink='#ffa4c0'
    proc=subprocess.Popen(['ffmpeg','-n','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','20','-i','-','-c:v','libx264','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-threads','4','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
    def drive():
        p=e.d.xpos[e.base];s,_=r.station(*p[:2]);j=np.searchsorted(r.ss,s+3.4).clip(0,len(r.ss)-1)
        delta=r.xy[j]-p[:2];R=e.d.xmat[e.base];lat=(-delta[0]*R[3]+delta[1]*R[0])/math.hypot(R[0],R[3])
        return s,2*lat/max(delta@delta,.1)
    try:
        for i in range(1660):
            s,curv=drive()
            e.step(.78,curv,log=e.monitor)
            if i%2:continue
            camera='site' if i<65 else ('side' if 15<s<32 else 'follow')
            d,jpg=session.frame(camera,i<65)
            im=Image.new('RGB',(W,H),'#142129');panel=Image.open(io.BytesIO(jpg))
            pd=ImageDraw.Draw(panel);p,v,b,left,right=map(tuple,d['lines'])
            def clip(a,z,col,width):
                pd.line([a,z],fill=col,width=width)
            clip(left,right,teal,2);clip(p,v,blue,3);clip(p,b,'#24323a',4);clip(p,b,pink,2)
            im.paste(panel,(12,60));G=ImageDraw.Draw(im)
            def txt(x,y,text,n=18,col=fg):G.text((x,y),text,font=font(n),fill=col,anchor='lm')
            txt(15,28,'M545 进阶工地',30);txt(260,29,'冻结策略仿真 · 2 倍速',19,muted)
            txt(905,31,f'未见地图  {seed}',20,teal)
            G.rectangle((921,60,W-12,600),fill='#1c2e38')
            txt(938,84,'参考路线与实走轨迹',21)
            lo=route.min(axis=0);hi=route.max(axis=0);scale=min(294/max(1,hi[0]-lo[0]),90/max(1,hi[1]-lo[1]))
            def coord(v):return tuple((v-(hi+lo)*.5)*[scale,-scale]+[1090,160])
            G.line([coord(v) for v in route],fill='#ac926f',width=6)
            trail.append(np.array([d['x'],d['y']]))
            if len(trail)>1:G.line([coord(v) for v in trail],fill=teal,width=2)
            tx,ty=coord(trail[-1]);G.ellipse((tx-3,ty-3,tx+3,ty+3),fill=fg)
            txt(938,224,f"车身倾角   {d['tilt']:.2f}°",28);txt(938,262,f"本次最大   {d['peak']:.2f}°",19,muted)
            txt(938,295,'竖直方向',17,blue);txt(1063,295,'车身轴',17,pink)
            txt(938,346,'支腿',19);txt(1040,346,'升降 / cm',17,muted);txt(1150,346,'轮载 / kN',17,muted)
            for j,name in enumerate(('左前','右前','左后','右后')):
                yy=394+38*j;txt(938,yy,name);txt(1043,yy,f"{d['leg'][j]:+.1f}");txt(1160,yy,f"{d['load'][j]:.1f}")
            txt(938,570,f"轮载低于 100 N 累计 {d['low']:.3f} s",17,muted)
            txt(15,626,'车身高度',23);txt(136,626,'底盘基准点',17,teal);txt(257,626,'正下方路面',17,tan)
            hist.append((d['t'],d['z'],d['ground']));a=np.array(hist[-201:]);lower=np.floor(a[:,1:].min()*2)/2;upper=max(lower+.5,np.ceil(a[:,1:].max()*2)/2)
            for j,color in [(1,teal),(2,tan)]:
                ys=738-(a[:,j]-lower)/(upper-lower)*82;xs=54+1170*(a[:,0]-max(0,d['t']-20))/20
                if len(xs)>1:G.line(list(zip(xs,ys)),fill=color,width=2)
            txt(13,659,f'{upper:g} m',13,muted);txt(13,735,f'{lower:g} m',13,muted)
            txt(920,625,f"仿真 {d['t']:.1f} s  ·  {d['speed']:.2f} m/s",18,muted)
            proc.stdin.write(im.tobytes())
            if s>=r.finish:break
    finally:
        proc.stdin.close();code=proc.wait()
        session.view.context.free()
        assert code==0
    print('recorded',i,'samples, station',s,'peak',d['peak'],'low',d['low'])
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);ap.add_argument('--seed',type=int,default=2000000000);args=ap.parse_args()
    main(args.seed,args.out)
