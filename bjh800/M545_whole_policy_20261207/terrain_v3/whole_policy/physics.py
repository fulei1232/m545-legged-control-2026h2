"""Paired closed-loop MuJoCo evaluation. Each planner sees identical terrain and endpoints."""
from inference import WholePlanner,ROOT,np,torch
from learn import terrain,smooth
from map_graph import Raster
from drive_plan import route,OnlinePlanner,NoRoute
from driver import Driver
import json,time
from pathlib import Path

def case(seed,group='random'):
    torch.manual_seed(int(seed))
    h,d,bb=terrain(1,'cpu',hard=group=='rough')
    lo=bb[0,:2].numpy();d=float(d.item())
    # Use a square-pixel native heightfield in metres, with genuinely different A/B world positions.
    from scipy.ndimage import map_coordinates
    rng=np.random.default_rng(seed);res=.20
    xx,yy=np.meshgrid(np.arange(lo[0],bb[0,2].item(),res),np.arange(lo[1],bb[0,3].item(),res))
    sample=(np.stack([xx,yy],0)-lo[:,None,None])/(bb[0,2:].numpy()-lo)[:,None,None]
    z=map_coordinates(h[0,0].numpy(),[sample[1]*88,sample[0]*160],order=1,mode='nearest')
    if group=='cross':
        # A paired side trench with berm and narrowing, independently constructed from the training generator.
        side=(-1)**(seed%2);cross=d*.55;inner=rng.uniform(.84,1.16)
        wall=lambda q:np.clip(q,0,1)**2*(3-2*np.clip(q,0,1))
        z=.08*np.sin(xx*.4)*wall((xx-2)/4)
        z-=rng.uniform(.52,.80)*wall((.65-abs(xx-cross))/.2)*wall((side*yy-inner)/.14)*wall((5.5-side*yy)/.3)
        z+=1.28*wall((2.2-abs(xx-cross))/.4)*wall((-side*yy-2.4)/.3)
    a=-lo;b=np.array([d,0])-lo
    if seed%2:z=z[::-1].copy();a[1]=(z.shape[0]-1)*res-a[1];b[1]=a[1]
    if seed%3==0:z=z[:,::-1].copy();a[0]=(z.shape[1]-1)*res-a[0];b[0]=(z.shape[1]-1)*res-b[0]
    if seed%5<2:z=z.T.copy();a=a[::-1];b=b[::-1]
    shift=rng.uniform(-12,12,2)
    return Raster(z,shift,res),a+shift,b+shift

def replay(grid,a,b,planner=None,contact_audit=False):
    try:
        if planner is None:
            p=OnlinePlanner(grid.z,grid.origin,grid.res);ref=route(p,a,b)
        else:ref=planner.plan(grid.z,grid.origin,grid.res,a,b)
    except (NoRoute,ValueError) as e:return dict(ok=False,reason='plan: '+str(e),score=-15.)
    ms=ref['ms']
    try:driver=Driver(grid,ref)
    except (AssertionError,ValueError) as e:return dict(ok=False,ms=ms,reason='spawn: '+str(e),score=-15.)
    work=0.;sum_tilt2=0.;peak=0.;contact=0;air=np.zeros(4,dtype=int);in_gap=np.zeros(4,dtype=int);worst=bad_gap=dual_run=dual_max=0
    commanded_cross=np.zeros(4,dtype=int);arm_slew=0.;planned_lifts=ref.get('lift')
    peak_roll=peak_pitch=0.
    mismatch_ticks=actual_switches=0
    supported=np.ones(4,dtype=bool)
    min_static_margin=None
    for tick in range(4200):
        driver.tick();data=driver.w.d;read=data.sensordata
        work+=np.maximum(0,read[-40:-20]*read[-20:]).sum()*.05/1000
        contact+=int(np.max(read[22:-40])>1);worst=max(worst,int((read[:4]<100).sum()))
        if contact_audit:
            prev=supported.copy()
            supported=np.where(supported,read[:4]>=80,read[:4]>=150)
            actual_switches+=int(np.count_nonzero(prev!=supported))
            i=max(0,driver.i-1)
            intent=ref.get('contact')
            expected=(intent[i] if intent is not None else
                      np.ones(4,dtype=bool) if ref.get('stabilized_roll') or planned_lifts is None else planned_lifts[i]<=.45)
            mismatch_ticks+=int(np.any(supported!=expected))
            if supported.sum()==3:
                tri=read[4:16].reshape(4,3)[supported,:2]
                a0,b0,c0=tri
                winding=np.sign((b0[0]-a0[0])*(c0[1]-a0[1])-(b0[1]-a0[1])*(c0[0]-a0[0]))
                edges=np.roll(tri,-1,axis=0)-tri
                rel=read[16:18]-tri
                signed=winding*(edges[:,0]*rel[:,1]-edges[:,1]*rel[:,0])/np.maximum(1e-6,np.linalg.norm(edges,axis=1))
                margin=float(signed.min())
                min_static_margin=margin if min_static_margin is None else min(margin,min_static_margin)
        tilt=float(np.rad2deg(np.arccos(np.clip(data.xmat[driver.w.m.body('BASE').id,8],-1,1))))
        up=data.xmat[driver.w.m.body('BASE').id,6:9]
        peak_roll=max(peak_roll,float(abs(np.degrees(np.arctan2(up[1],up[2])))))
        peak_pitch=max(peak_pitch,float(abs(np.degrees(np.arcsin(np.clip(up[0],-1,1))))))
        peak=max(peak,tilt);sum_tilt2+=tilt*tilt
        dual_run=dual_run+1 if (read[:4]<100).sum()>=2 else 0
        dual_max=max(dual_max,dual_run)
        if tick%2==0:
            wheel=data.sensordata[4:16].reshape(4,3)
            depth=grid.at(grid.void,wheel[:,:2])
            if np.any(depth>.25):
                rim=grid.at(grid.rim,wheel[:,:2]);clear=wheel[:,2]-.6296-grid.at(grid.deck,wheel[:,:2])
                bad_gap+=int(np.any((depth>.25)&(rim>.12)&((clear<.025)|(read[:4]>300))))
        arm_slew=max(arm_slew,abs(float(data.qpos[driver.w.armq[0]])))
        if np.min(read[:4])<80:
            wheels=read[4:16].reshape(4,3);gap=grid.at(grid.deck,wheels[:,:2])-grid.at(grid.z,wheels[:,:2])
            clear=wheels[:,2]-.6296-grid.at(grid.deck,wheels[:,:2])
            flying=(read[:4]<80)&(gap>.12)&(clear>.035)
            air+=(read[:4]<80);in_gap+=flying
            if planned_lifts is not None and (read[:4]>2500).sum()==3:
                commanded_cross+=flying&(planned_lifts[max(0,driver.i-1)]>.45)
        if driver.stopped:break
    error=float(np.linalg.norm(driver.w.d.qpos[:2]-b))
    arrived=driver.stopped and not driver.issue and error<.24
    ok=bool(arrived and contact==0 and peak<25 and bad_gap<2 and dual_max<6)
    dist=np.linalg.norm(b-a)
    score=-.5*min(bad_gap,10)-.15*min(dual_max,20)+5.*ok+2.*arrived-3*min(error/dist,1)-4*min(contact*.05,1)-peak*.10-work/dist*.21-driver.elapsed/dist*.65
    audit=dict(contact_mismatch_s=mismatch_ticks*.05,actual_switches=actual_switches,min_static_margin_m=min_static_margin) if contact_audit else {}
    return dict(**audit,ok=ok,arrived=bool(arrived),ms=ms,work_kj=float(work),time_s=driver.elapsed,error_m=error,peak_deg=peak,peak_roll_deg=peak_roll,peak_pitch_deg=peak_pitch,rms_tilt_deg=float(np.sqrt(sum_tilt2/(tick+1))),
                contact_ticks=contact,bad_gap_checks=bad_gap,dual_max_s=.05*dual_max,max_unloaded=worst,air_ticks=air.tolist(),clear_cross_ticks=in_gap.tolist(),commanded_supported_cross_ticks=commanded_cross.tolist(),arm_slew_deg=float(np.rad2deg(arm_slew)),reason=driver.issue,score=float(score))
