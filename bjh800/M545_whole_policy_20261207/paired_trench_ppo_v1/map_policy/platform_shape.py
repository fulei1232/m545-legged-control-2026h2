"""Metric elevation maps and matching rigid MuJoCo collision shapes for ledge climbing."""
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull

from run_map import MODEL, QREST, World, mj

FAMILIES = ('vertical', 'oblique', 'bevel', 'round', 'terrace', 'curved')
OOD = ('oblique_terrace', 'oblique_round')


def sample(seed, split):
    rng = np.random.default_rng(seed)
    families = FAMILIES if split != 'test' else FAMILIES+OOD
    family = families[seed % len(families)]
    return dict(family=family,height=float(rng.uniform(.10,1.12)),edge=float(rng.uniform(3.65,4.85)),
                width=float(rng.uniform(8.5,12.)),skew=float(rng.choice([-1,1])*rng.uniform(.04,.22)),
                lip=float(rng.uniform(.20,.90)),offset=float(rng.uniform(-.45,.45)))


def surfaces(case):
    h,edge,width,lip=(case[k] for k in ('height','edge','width','lip'))
    family=case['family']
    slope=case['skew'] if 'oblique' in family else 0.
    if 'terrace' in family:
        sections=[[(0,0),(0,.44*h),(12,.44*h),(12,0)],[(lip,.44*h),(lip,h),(12,h),(12,.44*h)]]
    elif 'round' in family:
        a=np.linspace(0,np.pi/2,7)
        sections=[[(0,0),*zip(lip*(1-np.cos(a)),h*(.15+.85*np.sin(a))),(12,h),(12,0)]]
    elif family=='bevel':
        sections=[[(0.,0.),(0.,.18*h),(lip,h),(12,h),(12.,0.)]]
    else:
        sections=[[(0,0),(0,h),(12,h),(12.,0)]]
    result=[]
    for section in sections:
        ys=np.linspace(-width/2,width/2,11 if family=='curved' else 2)
        pts=np.asarray([[edge+x+y*slope+(lip*(y/2.6)**2 if family=='curved' and x<2 else 0),
                         y+case['offset'],z] for y in ys for x,z in section])
        hull=ConvexHull(pts)
        faces=hull.simplices.copy()
        tri=pts[faces];normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        flip=np.einsum('ij,ij->i',normal,hull.equations[:,:3])<0
        faces[flip]=faces[flip][:,[0,2,1]]
        result.append((pts,faces))
    return result


def world(case):
    root=ET.parse(MODEL).getroot()
    floor=root.find('worldbody/geom[@name="track"]')
    del floor.attrib['hfield']
    floor.attrib.update(type='plane',pos='0 0 0',size='0 0 .1')
    if case['family']=='vertical':
        h=case['height']
        ET.SubElement(root.find('worldbody'),'geom',name='platform',type='box',
                      pos=f"{case['edge']+6} {case['offset']} {h/2}",size=f"6 {case['width']/2} {h/2}",conaffinity='2')
    for i,(points,faces) in enumerate(surfaces(case) if case['family']!='vertical' else []):
        name='platform' if i==0 else f'platform{i}'
        ET.SubElement(root.find('asset'),'mesh',name=name,vertex=' '.join(map(str,points.ravel())),
                      face=' '.join(map(str,faces.ravel())))
        ET.SubElement(root.find('worldbody'),'geom',name=name,type='mesh',mesh=name,conaffinity='2')
    m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    return World(None,m,np.zeros((97,161)),spawn=(0,0,0,0),rest=QREST)


def elevation(case):
    xs=np.linspace(1.,10.,181);ys=np.linspace(-2.5,2.5,41)
    x,y=np.meshgrid(xs,ys)
    z=np.zeros_like(x)
    for points, faces in surfaces(case):
        for tri in points[faces]:
            a,b,c=tri
            matrix=np.column_stack([b[:2]-a[:2],c[:2]-a[:2]])
            det=np.linalg.det(matrix)
            if det<=1e-9:
                continue
            inverse=np.linalg.inv(matrix)
            u=inverse[0,0]*(x-a[0])+inverse[0,1]*(y-a[1])
            v=inverse[1,0]*(x-a[0])+inverse[1,1]*(y-a[1])
            mask=(u>=-1e-7)&(v>=-1e-7)&(u+v<=1.0000001)
            z=np.maximum(z,np.where(mask,a[2]+u*(b[2]-a[2])+v*(c[2]-a[2]),0.))
    return z,xs,ys


def observe(z,xs,ys):
    lanes=z[[np.abs(ys-y).argmin() for y in (-1.6,-.8,0.,.8,1.6)]]
    h=float(lanes.max())
    if h<.04 or not (lanes[:,-1]>.9*h).all():
        raise ValueError('高程图缺少连续可辨认的上台面')
    foot=xs[(lanes>.035).argmax(1)]
    crest=xs[(lanes>.97*h).argmax(1)]
    half=xs[(lanes>.50*h).argmax(1)]
    return np.r_[h,foot.min(),crest.max(),np.ptp(foot),np.mean(crest-foot),np.mean(half-foot),
                 foot[0]-foot[-1],foot[0]+foot[-1]-2*foot[2]]
