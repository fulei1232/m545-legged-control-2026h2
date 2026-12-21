"""Plan lines and body attitude from a closed-loop replay of one A/B request."""
from pathlib import Path
import numpy as np
from stability_check import layout,WholePlanner,torch
from driver import Driver
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
def plot(root):
    torch.set_num_threads(1);g,a,b=layout(0,'ridge')
    font=font_manager.FontProperties(family=['Noto Sans CJK SC'])
    plt.rcParams['font.family']=font.get_name();plt.rcParams['axes.unicode_minus']=False
    fig,(ax,tilt)=plt.subplots(2,1,figsize=(8.5,6),height_ratios=[1.85,1],layout='constrained')
    hi=g.origin+g.res*(np.array(g.z.shape[::-1])-1)
    bg=ax.imshow(g.z,extent=[g.origin[0],hi[0],g.origin[1],hi[1]],origin='lower',cmap='cividis',aspect='equal')
    fig.colorbar(bg,ax=ax,label='地面高程 (m)',shrink=.86)
    ax.plot([a[0],b[0]],[a[1],b[1]],':',color='white',lw=1.5,label='A–B 直线')
    for k,name,color in [('previous','修改前','#ffb267'),('whole','修改后','#89ffaf')]:
        p=WholePlanner(root/(k+'.pt'));ref=p.plan(g.z,g.origin,g.res,a,b);sim=Driver(g,ref);track=[];angles=[]
        for tick in range(4200):
            sim.tick();track.append(sim.w.d.qpos[:2].copy())
            angles.append(np.degrees(np.arccos(np.clip(sim.w.d.xmat[sim.w.m.body('BASE').id,8],-1,1))))
            if sim.stopped:break
        track=np.array(track);ax.plot(*track.T,color=color,label=name+'实驶路线',lw=2.5)
        tilt.plot(track[:,0],angles,color='#b25c1c' if k=='previous' else '#19854a',lw=1.5,label=name)
    ax.scatter([a[0],b[0]],[a[1],b[1]],s=30,color='white');ax.text(a[0]-.8,a[1]+.8,'A',color='white');ax.text(b[0],b[1]+.8,'B',color='white')
    ax.set(ylabel='y (m)',title='同一座土丘、同一对起终点');ax.legend(loc='upper right',fontsize=9)
    tilt.set(xlabel='沿 A–B 方向的位置 (m)',ylabel='实测车身倾角 (°)',ylim=(0,None));tilt.grid(alpha=.18);tilt.legend()
    fig.savefig(root/'ridge_comparison.png',dpi=150);plt.close(fig)
if __name__=='__main__':plot(Path(__file__).resolve().parent/'stability')
