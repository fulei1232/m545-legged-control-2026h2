"""Render measured robot poses with the M545 visual meshes and the collision box used in physics."""
import argparse
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import trimesh
from PIL import Image, ImageDraw
from bucket_platform import EDGE, PHASES, platform_world, mj, np
from movie import Renderer, render, txt, tube


def film(folder):
    with np.load(folder/'replay.npz') as data:
        traj=dict(data)
    case=json.loads((folder/'case.json').read_text()) if (folder/'case.json').is_file() else None
    trench=case is not None and 'depth' in case
    if trench:
        from trench_support import survey,simulation,PHASES as phases,NAMES
        grid=survey(**case);w=simulation(grid);height=case['depth']
    elif case:
        from platform_shape import world,surfaces
        w=world(case);height=case['height']
        phases=('接近台缘','铲斗预载','前轮登台','前轮承载后卸斗','驶向后轮工位','回转工作装置','后方铲斗预载','后轮登台','后轮承载后卸斗','台上停车')
    else:
        height=float(traj['height']);w=platform_world(height);phases=PHASES
    render.SW,render.SH=1000,558
    if trench:
        nr,nc=grid.z.shape
        render.X=grid.origin[0]+grid.res*np.arange(nc)
        render.Y=grid.origin[1]+grid.res*np.arange(nr)
    else:
        render.X,render.Y=np.linspace(-12,23,141),np.linspace(-14,14,113)
    x,y=np.meshgrid(render.X,render.Y)
    render.xx,render.yy=x,y
    w.height=grid.z if trench else np.zeros_like(x)
    w.road=SimpleNamespace(uv=np.c_[x.ravel()/5,y.ravel()/5].astype('f'))
    render.stakes=lambda _:np.array([[4,-5.3,0],[4,5.3,0],[15,5.3,0]])
    view=Renderer(w)
    if not trench:
        if case:meshes=[trimesh.Trimesh(vertices=v,faces=f,process=False) for v,f in surfaces(case)]
        else:
            box=trimesh.creation.box([12.,10.,height]);box.apply_translation([EDGE+6,0,height/2]);meshes=[box]
        for box in meshes:
            verts=box.vertices[box.faces].reshape(-1,3)
            normals=np.repeat(box.face_normals,3,axis=0)
            platform=render.Mesh(verts,normals,np.zeros((len(verts),2)),np.arange(len(verts)).reshape(-1,3))
            view.parts.append((0,platform,view.white,0,[.60,.55,.43]))
    if trench:
        for sign in (-1,1):
            yy=np.linspace(-8.,8.,65)
            if case.get('side'):yy=yy[yy*case['side']>.8]
            tube(view,np.c_[7.+case['skew']*yy+sign*(case['width']/2+.12),yy,np.full_like(yy,.012)],(.78,.65,.35),.018)
    name=folder/('M545-bucket-trench.mp4' if trench else 'M545-bucket-platform.mp4')
    proc=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1000x660','-r','20','-i','-','-c:v','libx264','-threads','4','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(name)],stdin=subprocess.PIPE)
    try:
        for i in range(0,len(traj['qpos']),2 if case else 1):
            q=traj['qpos'][i]
            w.d.qpos[:]=q
            mj.mj_kinematics(w.m,w.d)
            # Fixed side of the ledge keeps both bucket placements and the vertical face in view.
            aim=np.array([.64*q[0]+1.7,0,1.55])
            image,_=view.render(w.d,aim+[-3.7,-13.0,4.2],aim)
            frame=Image.new('RGB',(1000,660),'#17252a')
            frame.paste(image)
            draw=ImageDraw.Draw(frame)
            draw.rounded_rectangle((16,16,412,58),7,fill='#17252a')
            label=f"壕沟深 {height:.2f} m" if trench else f'台高 {height:.2f} m'
            txt(draw,28,37,f'M545   /   {label}   ·   {2 if case else 1}× 回放',21,'#edf4ed')
            txt(draw,20,580,f"{traj['t'][i]:05.1f} s    {phases[int(traj['phase'][i])]}",22,'#edf4ed')
            txt(draw,980,580,f"车身倾角   {traj['tilt_deg'][i]:.1f}°",22,'#f8d77b','rm')
            if trench:
                loads=traj['wheel_kN'][i]
                txt(draw,20,623,'轮载 kN   '+'    '.join(f'{n} {v:.1f}' for n,v in zip(NAMES,loads)),18,'#c3ddd6')
                txt(draw,980,623,f"铲斗实测支撑力   {traj['bucket_kN'][i]:.1f} kN",19,'#f8d77b','rm')
            else:
                txt(draw,20,623,f"铲斗竖向支撑力   台面 {traj['bucket_deck_kN'][i]:.1f} kN    下方地面 {traj['bucket_floor_kN'][i]:.1f} kN",18,'#c3ddd6')
                txt(draw,980,623,f"台面承载轮数   {traj['on_deck'][i].sum()} / 4",19,'#c3ddd6','rm')
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait()!=0:
            raise RuntimeError('视频编码失败')
    finally:
        view.context.free()
        if proc.poll() is None:
            proc.terminate()
            proc.wait()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    film(parser.parse_args().folder)
