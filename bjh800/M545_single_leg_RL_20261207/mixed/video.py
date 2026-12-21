import sys,json,subprocess
from types import SimpleNamespace
from PIL import Image,ImageDraw
from skill import World,sample,ROOT,LEG,mj,np,Path
sys.path.insert(1,str(ROOT.parent/'rl_site'))
from film_rl import Renderer,render,tube,txt,COL,NAM,BG,INK,MUT
# The physical heightfield nodes are 12.5 cm apart. These 25 cm cell centers coincide with nodes.
PALETTE=np.array([[48,60,171],[43,155,217],[112,193,162],[247,201,81],[220,79,51]])
LEVELS=np.linspace(-1.1,1.1,len(PALETTE))
def colors(height):
    return np.stack([np.interp(height,LEVELS,ch) for ch in PALETTE.T],axis=-1).round().astype('uint8')
def elevation_shader():
    render.FRAG=render.FRAG.replace('if(kind==3)', """if(kind==4){color=vec4(tint,1.);return;}
    if(kind==5){
        bool mapped=all(greaterThanEqual(uv0,vec2(0.))) && all(lessThan(uv0,vec2(1.)));
        if(mapped){
            vec2 cell=uv0*vec2(80.,48.);
            vec2 dist=abs(fract(cell+.5)-.5)/max(fwidth(cell),vec2(.001));
            float grid=1.-smoothstep(.12,.92,min(dist.x,dist.y));
            base=texture(albedo,uv0).rgb*(1.-.29*grid);
        }else{base=vec3(.41,.43,.40);}
    }
    if(kind==3)""")
def install_grid(view,w):
    G=render.G
    h=w.m.hfield_data.reshape(97,161)[1::2,1::2]*4-2
    rgb=np.ascontiguousarray(colors(h));tid=G.glGenTextures(1);G.glPixelStorei(G.GL_UNPACK_ALIGNMENT,1)
    render.texarr(tid,G.GL_RGB,G.GL_RGB8,80,48,G.GL_UNSIGNED_BYTE,rgb)
    for key in [G.GL_TEXTURE_MIN_FILTER,G.GL_TEXTURE_MAG_FILTER]:G.glTexParameteri(G.GL_TEXTURE_2D,key,G.GL_NEAREST)
    k=next(i for i,part in enumerate(view.parts) if part[1] is view.terrain);view.parts[k]=(0,view.terrain,tid,5,[1]*3)
def film(out,folder=ROOT):
    r=json.loads((folder/'example.json').read_text());d=np.load(folder/'example_replay.npz');g=sample(r['seed']);w=World(g)
    xy=d['xy'];q=d['q'];ang=np.rad2deg(d['angles']);arm=np.rad2deg(d['arm'][:,:3]);f=d['forces']/1000
    render.SW,render.SH=810,510
    render.X,render.Y=np.arange(-20,36.01,.125),np.arange(-19,19.01,.125)
    render.xx,render.yy=np.meshgrid(render.X,render.Y);xx,yy=render.xx,render.yy
    w.height=g.height(np.clip(xx,-5,15),np.clip(yy,-6,6));w.road=SimpleNamespace(uv=np.c_[(xx.ravel()+5)/20,(yy.ravel()+6)/12].astype('f'))
    marks=np.array([[g.x-g.width/2,g.side*4.55],[g.x+g.width/2,g.side*4.55],[11,-g.side*(g.space+.6)]])
    render.stakes=lambda _:np.c_[marks,g.height(*marks.T)]
    elevation_shader();v=Renderer(w);install_grid(v,w);tube(v,np.c_[xy,w.initial[3]+g.height(xy[:,0],xy[:,1])][::3],(.12,1.,.28),.035)
    W,H=1184,648;template=Image.new('RGB',(W,H),BG);dr=ImageDraw.Draw(template)
    txt(dr,18,26,'M545  /  '+('轮腿跨沟与机械臂配重' if r['mode']<2 else '四轮转向绕行'),26,INK);txt(dr,1166,27,f'留出工况 {r["seed"]}    ·    MuJoCo',17,MUT,'rm')
    dr.rounded_rectangle((835,51,1167,625),10,fill='#203035')
    txt(dr,852,82,'支腿升降与轮载',22,INK)
    for x,name in [(854,'支腿'),(1034,'实际角度'),(1149,'法向载荷')]:txt(dr,x,126,name,15,MUT,'lm' if x==854 else 'rm')
    for i in range(4):txt(dr,854,169+51*i,NAM[i]+' '+LEG[i],19,COL[i])
    dr.line((852,348,1152,348),fill='#496062')
    for y,name in [(381,'上车回转'),(427,'动臂关节'),(473,'斗杆关节'),(519,'车身倾角'),(565,'接地轮数')]:txt(dr,854,y,name,17,MUT)
    txt(dr,19,592,f'绿色为规划底盘轨迹     沟宽 {g.width:.2f} m     沟深 {g.depth:.2f} m',18,INK)
    txt(dr,19,623,'高程栅格   0.25 m / 格',16,MUT)
    for k,col in enumerate(colors(np.linspace(-1.1,1.1,344))):dr.line((293+k,611,293+k,619),fill=tuple(col))
    for k,val in enumerate(LEVELS):txt(dr,293+k*86,634,f'{val:+.2f}',12,MUT,'mm')
    txt(dr,651,619,'m',15,MUT)
    mode=r['mode'];p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','20','-i','-','-c:v','libx264','-threads','4','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',out],stdin=subprocess.PIPE)
    try:
        for i in range(0,len(f),1 if mode<2 else 2):
            t=i*.05;w.d.qpos[:]=q[i];mj.mj_kinematics(w.m,w.d)
            b=q[i,:3];side=g.side;look=b+[.65,side*.35,1.28]
            phase=0.5-.5*np.cos(np.pi*np.clip((t-4)/3,0,1));eye=look+np.array([6.2-3.1*phase,side*(13.3-2.3*phase),6.2-3.5*phase])
            blend=.5-.5*np.cos(np.pi*np.clip((t-1.1)/2.5,0,1));top=np.array([5.,0.,.2])
            eye=(1-blend)*(top+np.array([.6,side*3.5,17.]))+blend*eye;look=(1-blend)*top+blend*look
            pic,_=v.render(w.d,eye,look);im=template.copy();im.paste(pic,(15,54));dr=ImageDraw.Draw(im)
            stage='机械臂转向配重侧' if mode<2 and t<5 else ('三轮支撑 · '+NAM[mode]+'轮跨沟' if mode<2 and f[i,mode]<.08 else ('四轮滚动' if mode<2 else '四轮绕沟    2× 回放'))
            dr.rounded_rectangle((24,64,325,105),7,fill=BG);txt(dr,34,84,f'{t:04.1f} s    {stage}',17,INK)
            for j in range(4):
                txt(dr,1034,169+51*j,f'{ang[i,j]:.1f}°',22,COL[j],'rm');txt(dr,1149,169+51*j,f'{f[i,j]:.1f} kN',20,INK,'rm')
            tilt=np.degrees(np.arccos(np.clip(1-2*np.sum(q[i,4:6]**2),-1,1)))
            for y,val in zip([381,427,473,519,565],[*(f'{v:.1f}°' for v in arm[i]),f'{tilt:.2f}°',f'{sum(f[i]>.08)} / 4']):txt(dr,1149,y,val,22,INK,'rm')
            if i==round((r.get('liftoff_s',14)+r.get('touchdown_s',16))*10):im.save(folder/'preview.jpg',quality=90)
            p.stdin.write(im.tobytes())
        p.stdin.close();assert p.wait()==0
    finally:v.context.free()
if __name__=='__main__':film(sys.argv[1],Path(sys.argv[2]) if len(sys.argv)>2 else ROOT)
