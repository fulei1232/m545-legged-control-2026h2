"""Mesh contact geometry shared by trench and platform controllers."""
import numpy as np
from scipy.spatial.transform import Rotation


def configure(w):
    m=w.m
    body=m.body('SHOVEL').id
    w.bucket_body=body
    w.bucket_parts=set(np.flatnonzero(m.geom_bodyid==body))
    w.bucket_support={g for g in w.bucket_parts if m.geom(g).name.startswith(('bucket_edge','bucket_sole'))}
    points=[]
    for geom in w.bucket_support:
        mesh=m.geom_dataid[geom]
        vertices=m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh]+m.mesh_vertnum[mesh]]
        rot=Rotation.from_quat(m.geom_quat[geom][[1,2,3,0]])
        points.extend(rot.apply(vertices)+m.geom_pos[geom])
    w.bucket_vertices=np.asarray(points)
    assert len(points)>8


def sole(w,data):
    rot=data.xmat[w.bucket_body].reshape(3,3)
    height=w.bucket_vertices[:,0]*rot[2,0]+w.bucket_vertices[:,2]*rot[2,2]
    # Track the middle of the lowest transverse cutting edge for a level bucket.
    pt=w.bucket_vertices[height<height.min()+.012].mean(0)
    pt[1]=0.
    return data.xpos[w.bucket_body]+rot@pt
