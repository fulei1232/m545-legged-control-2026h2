import argparse,json,sys,time
from xml.etree import ElementTree as ET
from map_graph import ROOT,Raster,edges,choose,efficient,forecast,geometry,wheel_paths,FOOT,ARM,np,NoRoute
sys.path.append(str(ROOT.parent/'one_leg_mixed'))
from skill import World,mj,simulated,DT,PHYS,ARM0,QREST,rise
from plan import save_plan
from pathlib import Path
MODEL=ROOT.parent/'one_leg_mixed'/'step.xml'
def plan(grid,start,goal,objective="balanced",timing=None):
    if objective not in ("balanced","baseline","fast","slow","rolling_only"):raise ValueError("Unknown objective")
    r=edges(grid,start,goal)
    if objective in ('balanced','rolling_only'):route,paces=efficient(r,rolling_only=(objective=='rolling_only'))
    else:route=choose(r,np.load(ROOT/'global_actor.npy'));paces=[{'baseline':0,'fast':1,'slow':2}[objective]]*r.n
    from trajectory import decode
    spec=[]
    for i,(y0,y1,mode,_,_) in enumerate(route):
        lane=np.argmin(abs(r.lanes-y0));j=np.flatnonzero((r.lanes[r.dest[lane]]==y1)&r.mask[i,lane,:,mode])[0]
        wf=r.work[i,lane,j,mode];duration,_=forecast(wf,paces[i]);spec.append((wf,duration))
    return decode(grid,r,route,paces,spec,objective,timing)

def world(grid,start,yaw,terrain_rest=False):
    root=ET.parse(MODEL).getroot();nr,nc=grid.z.shape;size=(np.array([nc,nr])-1)*grid.res
    center=grid.origin+size/2;zmin=grid.z.min()-.2;span=grid.z.max()-zmin+.2
    if not np.isfinite(span):raise ValueError('Physics replay requires finite terrain everywhere')
    root.find('asset/hfield').attrib.update(nrow=str(nr),ncol=str(nc),size=f'{size[0]/2} {size[1]/2} {span} .15')
    root.find('worldbody/geom').set('pos',f'{center[0]} {center[1]} {zmin}')

    actuators=list(root.find('actuator'))
    for i,item in enumerate(actuators):item.set('name',f'drive_{i}')
    for tag in ('actuatorfrc','actuatorvel'):
        for i in range(len(actuators)):ET.SubElement(root.find('sensor'),tag,actuator=f'drive_{i}')
    rest=None
    if terrain_rest:
        c,s=np.cos(yaw),np.sin(yaw)
        h=grid.at(grid.z,FOOT@np.array([[c,s],[-s,c]])+start)
        dif=h-h.mean();diag=np.array([1.,-1.,-1.,1.]);warp=((dif@diag)/4)*diag
        rest=np.clip(QREST-(.68*(dif-warp)+warp)/ARM,[-.30,-.30,-.81,-.81],[.8,.8,.24,.24])
    return World(grid,mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode')),(grid.z-zmin)/span*4-2,spawn=(*start,grid.at(grid.z,start),yaw),rest=rest)
def run(grid,start,goal,folder,verify=True,objective="balanced",timing=None):
    start=np.asarray(start,float);goal=np.asarray(goal,float);stamp=time.perf_counter()
    xy,u,v,labels,sections,rot=plan(grid,start,goal,objective,timing)
    elapsed=time.perf_counter()-stamp
    assert np.allclose(xy[0],start) and np.allclose(xy[-1],goal)
    folder.mkdir(exist_ok=True,parents=True);t=np.arange(len(xy))*DT
    save_plan(folder/'reference.csv',t,xy,u);r=dict(start=start.tolist(),goal=goal.tolist(),seconds=elapsed,sections=sections,length_m=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()))
    r['duration_s']=len(t)*DT;r['lifts']=sum(s['mode']>0 for s in sections);r['objective']=objective
    if verify:
        yaw=np.arctan2(*rot[0,::-1]);w=world(grid,start,yaw)
        *_,st,ld=simulated(w,0,None,prepared=(t,u,(xy-start)@rot[0],v),tracking=(xy,yaw))
        q=np.vstack([w.initial[None,1:1+w.m.nq],st[9::10,1:1+w.m.nq]])
        wheels=ld[:,4:16].reshape(-1,4,3);f=ld[:,:4];ground=grid.at(grid.z,wheels[:,:,:2]);gap=wheels[:,:,2]-.6296-ground
        bank=grid.at(grid.deck,wheels[:,:,:2]);depth=grid.at(grid.void,wheels[:,:,:2])
        enderr=float(np.linalg.norm(q[-1,:2]-goal));safe=bool(np.all(np.isfinite(ground)))
        count=w.m.nu
        power=ld[:,-2*count:-count]*ld[:,-count:]
        r['positive_work_kJ']=float(np.maximum(power,0).sum()*PHYS/1000)
        r['negative_work_kJ']=float(-np.minimum(power,0).sum()*PHYS/1000)
        for s in sections:
            sl=slice(s['start']*10,s['end']*10);mode=s['mode'];fi=f[sl];wh=wheels[sl]
            s['positive_work_kJ']=float(np.maximum(power[sl],0).sum()*PHYS/1000)
            supports=fi if mode==0 else np.delete(fi,mode-1,axis=1)
            valid=bool(supports.min()>2500 and fi[-1].min()>2500)
            if mode:
                j=mode-1;cross=depth[sl,j]>.12;clear=wh[:,j,2]-.6296-bank[sl,j]
                tri=np.delete(wh[:,:,:2],j,axis=1);edge=np.roll(tri,-1,axis=1)-tri;rel=ld[sl,16:18][:,None,:]-tri
                signed=edge[:,:,0]*rel[:,:,1]-edge[:,:,1]*rel[:,:,0]
                winding=np.sign((tri[:,:,0]*np.roll(tri[:,:,1],-1,axis=1)-tri[:,:,1]*np.roll(tri[:,:,0],-1,axis=1)).sum(1))
                margins=(signed*winding[:,None]/np.linalg.norm(edge,axis=2)).min(1);air=fi[:,j]<80
                valid=bool(valid and cross.any() and air[cross].all() and clear[cross].min()>.035 and margins[air].min()>.015)
                s.update(cross_gap=float(clear[cross].min()) if cross.any() else None,air_s=float(air.sum()*PHYS),liftoff=wh[np.flatnonzero(air)[0],j,:2].tolist() if air.any() else None)
            else:valid=bool(valid and (depth[sl]<.16).all())
            s.update(support_kN=float(supports.min()/1000),ok=valid);safe&=valid
        bad=int((ld[:,22:-2*count]>1).any(1).sum())
        r.update(enderr_m=enderr,body_contact_steps=bad,bucket_contact_steps=int((ld[:,w.m.sensor('SHOVEL_body_load').adr[0]]>1).sum()),ok=bool(safe and enderr<.45 and bad==0))
        np.savez_compressed(folder/'run.npz',xy=xy,q=q,force=f[::10]/1000,gap=gap[::10],angle=np.degrees(q[:-1,w.lq]),label=labels,t=t)
    (folder/'report.json').write_text(json.dumps(r,indent=2));return r
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('grid');p.add_argument('--start',nargs=2,type=float,required=True);p.add_argument('--goal',nargs=2,type=float,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--verify',action='store_true');p.add_argument('--objective',choices=['balanced','baseline'],default='balanced')
    a=p.parse_args()
    try:r=run(Raster.load(a.grid),a.start,a.goal,a.out,a.verify,a.objective)
    except NoRoute as e:p.exit(2,f'No route: {e}\n')
    print(json.dumps(r));sys.exit(1 if r.get('ok') is False else 0)
