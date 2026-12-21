import os
if os.name!='nt':
 os.environ.setdefault('PYOPENGL_PLATFORM','egl')
import numpy as np
import mujoco as mj
from pathlib import Path
from ground import HERE, X, Y, xx, yy
from PIL import Image
if os.name=='nt':
 from mujoco.glfw import GLContext
else:
 from mujoco.egl import GLContext
from OpenGL import GL as G
from OpenGL.GL.shaders import compileProgram,compileShader
import ctypes,collada,xml.etree.ElementTree as ET,trimesh
from collections import defaultdict
VA=Path(os.environ.get('M545_VISUAL', HERE.parent/'m545_visual'))
SOIL=HERE/'dirt.png'
SW,SH=896,540
def norm(v):return v/max(np.linalg.norm(v),1e-9)
def look(eye,tgt):
 f=norm(tgt-eye);u=norm(np.cross(f,[0,0,1]));v=np.cross(u,f)
 a=np.eye(4);a[:3,:3]=[u,v,-f];a[:3,3]=-a[:3,:3]@eye
 return a
def perspective(aspect,fov):
 f=1/np.tan(np.deg2rad(fov)/2);n=.12;z=200.
 return np.array([[f/aspect,0,0,0],[0,f,0,0],[0,0,(z+n)/(n-z),2*n*z/(n-z)],[0,0,-1,0]])
def matrix(pr,name,val):
 loc=G.glGetUniformLocation(pr,name)
 if loc>=0:G.glUniformMatrix4fv(loc,1,True,np.asarray(val,'f'))
def pg(v,f):return compileProgram(compileShader('#version 330\n'+v,G.GL_VERTEX_SHADER),compileShader('#version 330\n'+f,G.GL_FRAGMENT_SHADER))
VERT='''layout(location=0) in vec3 position;layout(location=1) in vec3 normal; layout(location=2) in vec2 uv;
uniform mat4 MVP,M,lightVP; out vec2 uv0;out vec3 n,w;out vec4 shadow;
void main(){vec4 p=M*vec4(position,1);w=p.xyz;n=mat3(M)*normal;uv0=uv;shadow=lightVP*p;gl_Position=MVP*p;}'''
FRAG='''in vec2 uv0;in vec3 n,w;in vec4 shadow;out vec4 color;
uniform sampler2D albedo,depth;uniform int kind,contours; uniform vec3 tint,eye,sun;
void main(){vec3 base=tint;
 if(kind==1){base*=texture(albedo,uv0).rgb;}
 if(kind==2){
   float a=dot(texture(albedo,w.xy*.68).rgb,vec3(.32,.51,.17));float b=dot(texture(albedo,w.xy*.155+vec2(.44,.71)).rgb,vec3(.23,.62,.15));
   float noise=clamp(a*1.9+b*.85,.3,1.5);float t=1.-smoothstep(2.55,4.,abs(uv0.y));
   base=mix(vec3(.62,.46,.29),vec3(.72,.54,.345),t)*(.55+.57*noise);
   float a0=(abs(uv0.y)-1.48)/.40;float rut=exp(-a0*a0);float tr=.5+.5*cos(uv0.x*31.+abs(uv0.y)*9.);
   base*=1.-rut*(.18+.11*tr);
   float steep=1.-abs(normalize(n).z);
   base=mix(base,base*vec3(.82,.78,.71),smoothstep(.04,.24,steep));
   if(contours==1 && abs(uv0.y)<10.){
     float h=w.z*4.;float width=clamp(fwidth(h)*1.1,.012,.12);
     float ink=1.-smoothstep(.0,width,abs(fract(h+.5)-.5));
     base=mix(base,vec3(.89,.75,.49),ink*.74*smoothstep(.0002,.004,steep));
   }
 }
 if(kind==3)base=mix(vec3(.14,.24,.29),texture(albedo,uv0).rgb,.25);
 vec3 N=normalize(n); if(!gl_FrontFacing)N=-N;float nl=max(0.,dot(N,sun));vec3 sp=shadow.xyz/shadow.w*.5+.5;
 float vis=1.;if(all(greaterThan(sp,vec3(0)))&&all(lessThan(sp,vec3(1)))){float occ=0.;float bias=.00065+.0009*(1.-nl); for(int u=-1;u<=1;u++)for(int v=-1;v<=1;v++) occ+=float(sp.z-bias>texture(depth,sp.xy+vec2(u,v)/2048.).r);vis=1.-.65*occ/9.;}
 float light=.52+.15*max(N.z,0.)+.57*nl*vis;
 vec3 c=base*light;float fog=smoothstep(28.,105.,length(eye-w));color=vec4(mix(c,vec3(.72,.77,.76),fog*.64),1);}
'''
class Mesh:
 def __init__(self,v,n,uv,faces):
  self.va=G.glGenVertexArrays(1);G.glBindVertexArray(self.va); buf=G.glGenBuffers(2);self.vbo=buf[0]
  attrib=np.ascontiguousarray(np.column_stack((v,n,uv)),dtype='f'); ix=np.ascontiguousarray(faces,dtype='uint32')
  G.glBindBuffer(G.GL_ARRAY_BUFFER,buf[0]);G.glBufferData(G.GL_ARRAY_BUFFER,attrib.nbytes,attrib,G.GL_STATIC_DRAW)
  G.glBindBuffer(G.GL_ELEMENT_ARRAY_BUFFER,buf[1]);G.glBufferData(G.GL_ELEMENT_ARRAY_BUFFER,ix.nbytes,ix,G.GL_STATIC_DRAW)
  for j,size,off in [(0,3,0),(1,3,12),(2,2,24)]:
   G.glEnableVertexAttribArray(j);G.glVertexAttribPointer(j,size,G.GL_FLOAT,False,32,ctypes.c_void_p(off))
  self.num=ix.size
 def replace_vertices(self,v,n,uv):
  data=np.ascontiguousarray(np.column_stack((v,n,uv)),dtype='f')
  G.glBindBuffer(G.GL_ARRAY_BUFFER,self.vbo)
  G.glBufferSubData(G.GL_ARRAY_BUFFER,0,data.nbytes,data)
 def draw(self):G.glBindVertexArray(self.va);G.glDrawElements(G.GL_TRIANGLES,self.num,G.GL_UNSIGNED_INT,None)
def texarr(id,fmt,internal,w,h,typ,arr,filter=G.GL_LINEAR):
 G.glBindTexture(G.GL_TEXTURE_2D,id);G.glTexImage2D(G.GL_TEXTURE_2D,0,internal,w,h,0,fmt,typ,arr)
 G.glTexParameteri(G.GL_TEXTURE_2D,G.GL_TEXTURE_MIN_FILTER,filter);G.glTexParameteri(G.GL_TEXTURE_2D,G.GL_TEXTURE_MAG_FILTER,filter)
def fbo(w,h,shadow=False):
 fb=G.glGenFramebuffers(1);G.glBindFramebuffer(G.GL_FRAMEBUFFER,fb);tex=G.glGenTextures(1)
 if shadow:
  texarr(tex,G.GL_DEPTH_COMPONENT,G.GL_DEPTH_COMPONENT24,w,h,G.GL_FLOAT,None,G.GL_NEAREST)
  G.glFramebufferTexture2D(G.GL_FRAMEBUFFER,G.GL_DEPTH_ATTACHMENT,G.GL_TEXTURE_2D,tex,0);G.glDrawBuffer(G.GL_NONE);G.glReadBuffer(G.GL_NONE)
 else:
  texarr(tex,G.GL_RGBA,G.GL_RGBA8,w,h,G.GL_UNSIGNED_BYTE,None)
  G.glFramebufferTexture2D(G.GL_FRAMEBUFFER,G.GL_COLOR_ATTACHMENT0,G.GL_TEXTURE_2D,tex,0)
  rb=G.glGenRenderbuffers(1);G.glBindRenderbuffer(G.GL_RENDERBUFFER,rb);G.glRenderbufferStorage(G.GL_RENDERBUFFER,G.GL_DEPTH_COMPONENT24,w,h);G.glFramebufferRenderbuffer(G.GL_FRAMEBUFFER,G.GL_DEPTH_ATTACHMENT,G.GL_RENDERBUFFER,rb)
 assert G.glCheckFramebufferStatus(G.GL_FRAMEBUFFER)==G.GL_FRAMEBUFFER_COMPLETE
 return fb,tex
def props():
 groups=defaultdict(list)
 def mesh(shape,pt,rgb,rz=0):
  if rz:shape.apply_transform(trimesh.transformations.rotation_matrix(rz,[0,0,1]))
  shape.apply_translation(pt);groups[rgb].append(shape)
 def box(pt,size,rgb,rz=0):mesh(trimesh.creation.box(extents=size),pt,rgb,rz)
 def cone(pt,r,h,rgb):mesh(trimesh.creation.cone(radius=r,height=h,sections=24),pt,rgb)
 # Site containers on compacted ground.
 for x,y,c in [(1,40,(.22,.40,.43)),(8,41,(.62,.36,.19)),(1,43,(.62,.56,.43))]:
  z=0.;box((x,y,z+1.23),(5.9,2.4,2.5),c)
  for dx in np.arange(-2.8,2.81,.24):
   box((x+dx,y-1.22,z+1.24),(.045,.06,2.38),c)
  for dx in (-2.94,2.94):box((x+dx,y,z+2.46),(.12,2.48,.11),(.74,.71,.62))
 # Boundary posts and pipe storage sit outside the driving area.
 for x in range(-25,57,5):
  for y in (-24,34):
   box((x,y,.48),(.085,.085,.98),(.91,.86,.70));box((x,y,.77),(.09,.09,.19),(.86,.27,.08))
 for i in range(5):
  shape=trimesh.creation.annulus(r_min=.28,r_max=.385,height=3.4,sections=40)
  shape.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0]))
  mesh(shape,(20+i*.82,40,.35),(.63,.62,.57))
 return [(trimesh.util.concatenate(shapes),rgb) for rgb,shapes in groups.items()]
def stakes(road):
 # Orange and white survey stakes mark the outside of the drivable track.
 coords=[]
 for st in np.linspace(4,road.finish-1,10):
  j=int(np.searchsorted(road.ss,st))
  for side in (-1,1):
   x,y=road.xy[j]+side*3.7*np.array([-np.sin(road.yaw[j]),np.cos(road.yaw[j])])
   i=np.searchsorted(X,x).clip(0,len(X)-1);k=np.searchsorted(Y,y).clip(0,len(Y)-1)
   coords.append((x,y,road.height[k,i]))
 return np.asarray(coords)

class Renderer:
 def __init__(self,world):
  self.context=GLContext(SW,SH);self.context.make_current()
  self.pr=pg(VERT,FRAG); self.sp=pg('layout(location=0) in vec3 p;uniform mat4 MVP,M;void main(){gl_Position=MVP*M*vec4(p,1);}','void main(){}')
  self.sky=pg('out float h;void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2)*2.-1.;gl_Position=vec4(p,0,1);h=p.y;}','in float h;out vec4 c;void main(){c=vec4(mix(vec3(.82,.83,.78),vec3(.43,.62,.74),smoothstep(-.25,1.4,h)),1.);}')
  self.skyva=G.glGenVertexArrays(1)
  self.fb,_=fbo(SW,SH);self.sfb,self.shadow=fbo(2048,2048,True)
  self.textures={}; self.parts=[]; self.m=world.m
  self.sun=norm(np.array([-0.48,-.62,.68]))
  def texture(path):
   if path in self.textures:return self.textures[path]
   im=Image.open(path).convert('RGB').transpose(Image.Transpose.FLIP_TOP_BOTTOM)
   arr=np.asarray(im);id=G.glGenTextures(1); G.glPixelStorei(G.GL_UNPACK_ALIGNMENT,1);texarr(id,G.GL_RGB,G.GL_RGB8,im.width,im.height,G.GL_UNSIGNED_BYTE,arr)
   G.glGenerateMipmap(G.GL_TEXTURE_2D);G.glTexParameteri(G.GL_TEXTURE_2D,G.GL_TEXTURE_MIN_FILTER,G.GL_LINEAR_MIPMAP_LINEAR)
   self.textures[path]=id;return id
  self.white=G.glGenTextures(1);texarr(self.white,G.GL_RGB,G.GL_RGB8,1,1,G.GL_UNSIGNED_BYTE,np.full(3,255,np.uint8))
  robot=ET.parse(VA/'m545.urdf')
  for link in robot.findall('link'):
   v=link.find('visual/geometry/mesh')
   if v is None:continue
   body=self.m.body(link.get('name')).id
   meshpath=VA/v.get('filename')
   override=HERE/'wheel_visual'/meshpath.name
   for g in collada.Collada(str(override if override.is_file() else meshpath)).scene.objects('geometry'):
    for m in g.primitives():
     d=m.material.effect.diffuse;ix=m.vertex_index
     if hasattr(d,'sampler'):
      path=VA/'meshes'/d.sampler.surface.image.path; tid=texture(path); kind=3 if path.name=='Vitre2.png' else 1; tint=[1]*3
     else:tid=self.white;kind=0;tint=list(d[:3])
     if m.texcoordset:uv=m.texcoordset[0]
     else:uv=np.zeros((len(m.vertex),2),'f')
     if np.array_equal(ix,m.normal_index) and (not m.texcoordset or np.array_equal(ix,m.texcoord_indexset[0])):
      vv,nn,uu,ff=m.vertex,m.normal,uv,ix
     else:
      vv=m.vertex[ix].reshape(-1,3);nn=m.normal[m.normal_index].reshape(-1,3);uu=uv[m.texcoord_indexset[0]].reshape(-1,2) if m.texcoordset else np.zeros((len(vv),2));ff=np.arange(len(vv)).reshape(-1,3)
     self.parts.append((body,Mesh(vv,nn,uu,ff),tid,kind,tint))
  z=world.height;dy,dx=np.gradient(z,Y,X);nn=np.dstack((-dx,-dy,np.ones_like(z)));nn/=np.linalg.norm(nn,axis=2)[:,:,None]

  index=np.arange(xx.size).reshape(xx.shape);aa=index[:-1,:-1].ravel();bb=aa+1;cc=aa+xx.shape[1];dd=cc+1
  ff=np.vstack((np.c_[aa,bb,dd],np.c_[aa,dd,cc]))
  self.terrain=Mesh(np.c_[xx.ravel(),yy.ravel(),z.ravel()],nn.reshape(-1,3),world.road.uv,ff)
  self.parts.append((0,self.terrain,texture(SOIL),2,[1]*3))
  self.poles=[]
  centers=stakes(world.road)
  for low,high,col in [(0.,.86,(.88,.34,.12)),(.61,.78,(.94,.91,.77))]:
   shape=trimesh.creation.cylinder(radius=.074 if low else .071,height=high-low,sections=8)
   base=shape.vertices+np.array([0.,0.,(low+high)/2])
   faces=np.vstack([shape.faces+i*len(base) for i in range(len(centers))])
   normals=np.tile(shape.vertex_normals,(len(centers),1))
   verts=(base[None]+centers[:,None]).reshape(-1,3);uv=np.zeros((len(verts),2))
   g=Mesh(verts,normals,uv,faces)
   self.poles.append((g,base,normals,uv));self.parts.append((0,g,self.white,0,col))
  # Continue the ground beyond the simulated patch to avoid a visible rectangular board.
  border=np.r_[index[0,:-1],index[:-1,-1],index[-1,:0:-1],index[:0:-1,0]]
  edge=np.c_[xx.ravel()[border],yy.ravel()[border],z.ravel()[border]]
  mid=np.array([15.,5.]);rings=[edge]
  for mult,h in [(1.75,1.3),(3.5,5.0),(7.,7.)]:
   v=edge.copy();v[:,:2]=mid+(v[:,:2]-mid)*mult
   v[:,2]=h+.65*h*(.5+.5*np.sin(.065*v[:,0]+.09*v[:,1]))+h*.28*np.cos(.13*v[:,1])
   rings.append(v)
  v=np.vstack(rings);idx=np.arange(len(edge));ix2=np.roll(idx,-1);faces=[]
  for j in range(3):
   a=idx+j*len(edge);b=ix2+j*len(edge);c=a+len(edge);d=b+len(edge)
   faces.extend([np.c_[a,c,b],np.c_[b,c,d]])
  self.parts.append((0,Mesh(v,np.tile([0,0,1],(len(v),1)),np.full((len(v),2),40.),np.concatenate(faces)),texture(SOIL),2,[1]*3))
  for obj,rgb in props():self.parts.append((0,Mesh(obj.vertices,obj.vertex_normals,np.zeros((len(obj.vertices),2)),obj.faces),self.white,0,rgb))
  print('render parts',len(self.parts),'textures',len(self.textures),'renderer',G.glGetString(G.GL_RENDERER),flush=True)
 def update_terrain(self,world):
  z=world.height
  centers=stakes(world.road)
  for g,base,nn,uv in self.poles:g.replace_vertices((base[None]+centers[:,None]).reshape(-1,3),nn,uv)
  dy,dx=np.gradient(z,Y,X)
  normals=np.dstack((-dx,-dy,np.ones_like(z)))
  normals/=np.linalg.norm(normals,axis=2)[:,:,None]
  self.terrain.replace_vertices(np.c_[xx.ravel(),yy.ravel(),z.ravel()],normals.reshape(-1,3),world.road.uv)
 def render(self,d,eye,target,contours=False):
  P=perspective(SW/SH,39.)@look(eye,target);sun=self.sun
  L=np.diag([1/17,1/17,-1/42,1.])@look(target+19*sun,target)
  # Orthographic depth range encloses the working site.
  world=[np.eye(4) for _ in range(self.m.nbody)]
  for i in range(1,len(world)):world[i][:3,:3]=d.xmat[i].reshape(3,3);world[i][:3,3]=d.xpos[i]
  G.glEnable(G.GL_DEPTH_TEST);G.glBindFramebuffer(G.GL_FRAMEBUFFER,self.sfb);G.glViewport(0,0,2048,2048);G.glClear(G.GL_DEPTH_BUFFER_BIT);G.glUseProgram(self.sp);matrix(self.sp,'MVP',L)
  prev=-1
  for bid,mesh,tid,kind,tint in self.parts:
   if bid!=prev:matrix(self.sp,'M',world[bid]);prev=bid
   mesh.draw()
  G.glBindFramebuffer(G.GL_FRAMEBUFFER,self.fb);G.glViewport(0,0,SW,SH);G.glClear(G.GL_COLOR_BUFFER_BIT|G.GL_DEPTH_BUFFER_BIT)
  G.glDisable(G.GL_DEPTH_TEST);G.glUseProgram(self.sky);G.glBindVertexArray(self.skyva);G.glDrawArrays(G.GL_TRIANGLES,0,3);G.glEnable(G.GL_DEPTH_TEST)
  p=self.pr;G.glUseProgram(p);matrix(p,'MVP',P);matrix(p,'lightVP',L)
  G.glUniform3fv(G.glGetUniformLocation(p,'eye'),1,eye);G.glUniform3fv(G.glGetUniformLocation(p,'sun'),1,sun)
  G.glUniform1i(G.glGetUniformLocation(p,'albedo'),0);G.glUniform1i(G.glGetUniformLocation(p,'depth'),1)
  G.glActiveTexture(G.GL_TEXTURE1);G.glBindTexture(G.GL_TEXTURE_2D,self.shadow);G.glActiveTexture(G.GL_TEXTURE0)
  G.glUniform1i(G.glGetUniformLocation(p,'contours'),int(contours))
  kt=G.glGetUniformLocation(p,'kind'); ct=G.glGetUniformLocation(p,'tint');prev=-1
  for bid,mesh,tid,kind,tint in self.parts:
   if bid!=prev:matrix(p,'M',world[bid]);prev=bid
   G.glBindTexture(G.GL_TEXTURE_2D,tid);G.glUniform1i(kt,kind);G.glUniform3fv(ct,1,tint);mesh.draw()
  G.glPixelStorei(G.GL_PACK_ALIGNMENT,1)
  pix=G.glReadPixels(0,0,SW,SH,G.GL_RGB,G.GL_UNSIGNED_BYTE)
  return Image.frombytes('RGB',(SW,SH),pix).transpose(Image.Transpose.FLIP_TOP_BOTTOM),P
