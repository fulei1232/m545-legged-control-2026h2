"""
Photorealistic OpenGL/EGL MuJoCo CAD Renderer for Menzi Muck M545 Extreme Locomotion.

Uses the real M545 high-resolution COLLADA (.dae) visual meshes and Menzi Muck
diffuse/decal PNG textures from /media/fulei/sim_assets/m545_visual/ (28/28 links
matched to m545_bucket.xml), real soil texture (dirt.png), 2048x2048 PCF shadow
mapping, sky gradient, site props, and physics-exact obstacle/trench/ledge meshes.

Produces:
  1. Photorealistic split-view MP4 videos (Wide Tracking + Real CAD Bucket Flat-Back Close-Up)
     for all 5 showcase scenarios + the 45 m Continuous Composite Course.
  2. Clean high-resolution borderless PNG stills (Wide + Close-Up) for paper Figure 6
     (photorealistic keyframe montage) and Figure 7 (45 m continuous course strip).
"""
from __future__ import annotations
import os
if os.name != "nt":
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("MUJOCO_GL", "egl")

import ctypes
import json
import subprocess
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import collada
import mujoco as mj
import numpy as np
import trimesh
from OpenGL import GL as G
from OpenGL.GL.shaders import compileProgram, compileShader
from PIL import Image, ImageDraw, ImageFont
from mujoco.egl import GLContext

from scenarios import ScenarioSpec, build_scenario_model
from bucket_kinematics import index_model
from controller import run_episode
from policy_net import load_policy, make_policy_fn
from composite_course import build_composite_model, COURSE_FEATURES

VA = Path(os.environ.get("M545_VISUAL", "/media/fulei/sim_assets/m545_visual"))
SOIL = Path("/media/fulei/m545/m545-legged-control-2026h2/bjh800/m545_blind_v2/project/dirt.png")
OUT_DIR = Path(__file__).resolve().parent / "results" / "real_media"

PHASE_NAMES = {
    -1: "One-Click Auto-Staging (Fold & Reverse)",
    0: "Approach / Transit",
    1: "Hover & Align",
    2: "Flat-Back Preload",
    3: "Axle Lift (Adaptive)",
    4: "Bucket-Supported Traverse",
    5: "Soft Landing",
    6: "Retract & Fold",
    7: "Autonomous Park",
}


def _norm(v):
    v = np.asarray(v, dtype=np.float64)
    return v / max(float(np.linalg.norm(v)), 1e-9)


def _look(eye, tgt):
    eye = np.asarray(eye, dtype=np.float64)
    tgt = np.asarray(tgt, dtype=np.float64)
    f = _norm(tgt - eye)
    u = _norm(np.cross(f, [0.0, 0.0, 1.0]))
    v = np.cross(u, f)
    a = np.eye(4)
    a[:3, :3] = [u, v, -f]
    a[:3, 3] = -a[:3, :3] @ eye
    return a


def _perspective(aspect, fov):
    f = 1.0 / np.tan(np.deg2rad(fov) / 2.0)
    n, z = 0.12, 220.0
    return np.array([
        [f / aspect, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, (z + n) / (n - z), 2.0 * n * z / (n - z)],
        [0.0, 0.0, -1.0, 0.0],
    ])


def _set_mat(pr, name, val):
    loc = G.glGetUniformLocation(pr, name)
    if loc >= 0:
        G.glUniformMatrix4fv(loc, 1, True, np.asarray(val, dtype="f"))


def _compile_pg(v, f):
    return compileProgram(
        compileShader("#version 330\n" + v, G.GL_VERTEX_SHADER),
        compileShader("#version 330\n" + f, G.GL_FRAGMENT_SHADER),
    )


VERT = """layout(location=0) in vec3 position;layout(location=1) in vec3 normal;layout(location=2) in vec2 uv;
uniform mat4 MVP,M,lightVP; out vec2 uv0;out vec3 n,w;out vec4 shadow;
void main(){vec4 p=M*vec4(position,1);w=p.xyz;n=mat3(M)*normal;uv0=uv;shadow=lightVP*p;gl_Position=MVP*p;}"""

FRAG = """in vec2 uv0;in vec3 n,w;in vec4 shadow;out vec4 color;
uniform sampler2D albedo,depth;uniform int kind;uniform vec3 tint,eye,sun;
void main(){vec3 base=tint;
 if(kind==1){base*=texture(albedo,uv0).rgb;}
 if(kind==2){
   float a=dot(texture(albedo,w.xy*.58).rgb,vec3(.32,.51,.17));
   float b=dot(texture(albedo,w.xy*.14+vec2(.44,.71)).rgb,vec3(.23,.62,.15));
   float noise=clamp(a*1.85+b*.82,.32,1.45);
   float t=1.-smoothstep(2.6,4.6,abs(w.y));
   base=mix(vec3(.60,.45,.29),vec3(.70,.53,.35),t)*(.56+.55*noise);
   float a0=(abs(w.y)-1.48)/.42;float rut=exp(-a0*a0);float tr=.5+.5*cos(w.x*28.+abs(w.y)*8.);
   base*=1.-rut*(.14+.08*tr);
   float steep=1.-abs(normalize(n).z);
   base=mix(base,base*vec3(.78,.74,.68),smoothstep(.04,.24,steep));
 }
 if(kind==3){base=mix(vec3(.13,.22,.27),texture(albedo,uv0).rgb,.25);}
 if(kind==4){
   // Textured concrete block / retaining wall / elevated deck
   float a=dot(texture(albedo,w.xy*.9+w.xz*.9).rgb,vec3(.33,.34,.33));
   float b=dot(texture(albedo,w.xy*.22+w.yz*.25).rgb,vec3(.33,.34,.33));
   base=tint*(.82+.28*clamp(a*1.1+b*.5,.2,1.3));
 }
 if(kind==5){
   // Textured timber log / bark
   float g=0.5+0.5*sin(w.y*14.0+w.z*45.0+3.5*texture(albedo,vec2(w.y*.4,w.z*1.2)).r);
   base=tint*(.74+.36*g);
 }
 vec3 N=normalize(n); if(!gl_FrontFacing)N=-N;
 float nl=max(0.,dot(N,sun));
 vec3 sp=shadow.xyz/shadow.w*.5+.5;
 float vis=1.;
 if(all(greaterThan(sp,vec3(0)))&&all(lessThan(sp,vec3(1)))){
   float occ=0.;float bias=.0006+.00085*(1.-nl);
   for(int u=-1;u<=1;u++)for(int v=-1;v<=1;v++)
     occ+=float(sp.z-bias>texture(depth,sp.xy+vec2(u,v)/2048.).r);
   vis=1.-.62*occ/9.;
 }
 float light=.50+.16*max(N.z,0.)+.58*nl*vis;
 vec3 c=base*light;
 float fog=smoothstep(35.,120.,length(eye-w));
 color=vec4(mix(c,vec3(.74,.79,.80),fog*.58),1.);
}"""


class GLMesh:
    def __init__(self, v, n, uv, faces):
        self.va = G.glGenVertexArrays(1)
        G.glBindVertexArray(self.va)
        buf = G.glGenBuffers(2)
        self.bufs = buf
        attrib = np.ascontiguousarray(np.column_stack((v, n, uv)), dtype="f")
        ix = np.ascontiguousarray(faces, dtype="uint32")
        G.glBindBuffer(G.GL_ARRAY_BUFFER, buf[0])
        G.glBufferData(G.GL_ARRAY_BUFFER, attrib.nbytes, attrib, G.GL_STATIC_DRAW)
        G.glBindBuffer(G.GL_ELEMENT_ARRAY_BUFFER, buf[1])
        G.glBufferData(G.GL_ELEMENT_ARRAY_BUFFER, ix.nbytes, ix, G.GL_STATIC_DRAW)
        for j, size, off in [(0, 3, 0), (1, 3, 12), (2, 2, 24)]:
            G.glEnableVertexAttribArray(j)
            G.glVertexAttribPointer(j, size, G.GL_FLOAT, False, 32, ctypes.c_void_p(off))
        self.num = ix.size

    def draw(self):
        G.glBindVertexArray(self.va)
        G.glDrawElements(G.GL_TRIANGLES, self.num, G.GL_UNSIGNED_INT, None)


def _texarr(tid, fmt, internal, w, h, typ, arr, flt=G.GL_LINEAR):
    G.glBindTexture(G.GL_TEXTURE_2D, tid)
    G.glTexImage2D(G.GL_TEXTURE_2D, 0, internal, w, h, 0, fmt, typ, arr)
    G.glTexParameteri(G.GL_TEXTURE_2D, G.GL_TEXTURE_MIN_FILTER, flt)
    G.glTexParameteri(G.GL_TEXTURE_2D, G.GL_TEXTURE_MAG_FILTER, flt)


def _fbo(w, h, shadow=False):
    fb = G.glGenFramebuffers(1)
    G.glBindFramebuffer(G.GL_FRAMEBUFFER, fb)
    tex = G.glGenTextures(1)
    if shadow:
        _texarr(tex, G.GL_DEPTH_COMPONENT, G.GL_DEPTH_COMPONENT24, w, h, G.GL_FLOAT, None, G.GL_NEAREST)
        G.glFramebufferTexture2D(G.GL_FRAMEBUFFER, G.GL_DEPTH_ATTACHMENT, G.GL_TEXTURE_2D, tex, 0)
        G.glDrawBuffer(G.GL_NONE)
        G.glReadBuffer(G.GL_NONE)
    else:
        _texarr(tex, G.GL_RGBA, G.GL_RGBA8, w, h, G.GL_UNSIGNED_BYTE, None)
        G.glFramebufferTexture2D(G.GL_FRAMEBUFFER, G.GL_COLOR_ATTACHMENT0, G.GL_TEXTURE_2D, tex, 0)
        rb = G.glGenRenderbuffers(1)
        G.glBindRenderbuffer(G.GL_RENDERBUFFER, rb)
        G.glRenderbufferStorage(G.GL_RENDERBUFFER, G.GL_DEPTH_COMPONENT24, w, h)
        G.glFramebufferRenderbuffer(G.GL_FRAMEBUFFER, G.GL_DEPTH_ATTACHMENT, G.GL_RENDERBUFFER, rb)
    assert G.glCheckFramebufferStatus(G.GL_FRAMEBUFFER) == G.GL_FRAMEBUFFER_COMPLETE
    return fb, tex


def _site_props(x_max: float = 55.0):
    groups = defaultdict(list)

    def add_mesh(shape, pt, rgb, rz=0.0):
        if rz:
            shape.apply_transform(trimesh.transformations.rotation_matrix(rz, [0, 0, 1]))
        shape.apply_translation(pt)
        groups[rgb].append(shape)

    def add_box(pt, size, rgb, rz=0.0):
        add_mesh(trimesh.creation.box(extents=size), pt, rgb, rz)

    # Background construction site containers & stacked pipes (far behind driving corridor y=+22..28)
    for x, y, c in [(4.0, 26.0, (0.20, 0.39, 0.43)), (13.0, 27.0, (0.62, 0.35, 0.19)), (30.0, 26.5, (0.58, 0.52, 0.40))]:
        add_box((x, y, 1.25), (5.9, 2.4, 2.5), c)
        for dx in (-2.94, 2.94):
            add_box((x + dx, y, 2.48), (0.12, 2.48, 0.11), (0.74, 0.71, 0.62))
    for i in range(4):
        sh = trimesh.creation.annulus(r_min=0.26, r_max=0.36, height=3.2, sections=32)
        sh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        add_mesh(sh, (21.0 + i * 0.80, 25.0, 0.36), (0.64, 0.62, 0.58))
    # Orange-white boundary stakes along far side of track
    for x in np.arange(-4.0, x_max + 4.0, 6.0):
        for y in (-7.2, 7.2):
            add_box((x, y, 0.45), (0.08, 0.08, 0.90), (0.90, 0.34, 0.12))
            add_box((x, y, 0.72), (0.085, 0.085, 0.18), (0.95, 0.93, 0.84))
    return [(trimesh.util.concatenate(shapes), rgb) for rgb, shapes in groups.items()]


def _mesh_from_trimesh(tm: trimesh.Trimesh) -> GLMesh:
    verts = tm.vertices[tm.faces].reshape(-1, 3)
    normals = np.repeat(tm.face_normals, 3, axis=0)
    uv = np.zeros((len(verts), 2), dtype="f")
    return GLMesh(verts, normals, uv, np.arange(len(verts)).reshape(-1, 3))


class RealM545Renderer:
    def __init__(self, m: mj.MjModel, width: int = 1280, height: int = 720, x_range=(-14.0, 26.0), trench_fn=None, extra_geoms=None):
        self.W = width
        self.H = height
        self.m = m
        self.context = GLContext(width, height)
        self.context.make_current()
        self.pr = _compile_pg(VERT, FRAG)
        self.sp = _compile_pg(
            "layout(location=0) in vec3 p;uniform mat4 MVP,M;void main(){gl_Position=MVP*M*vec4(p,1);}",
            "void main(){}",
        )
        self.sky = _compile_pg(
            "out float h;void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2)*2.-1.;gl_Position=vec4(p,0,1);h=p.y;}",
            "in float h;out vec4 c;void main(){c=vec4(mix(vec3(.84,.86,.82),vec3(.38,.59,.76),smoothstep(-.20,1.35,h)),1.);}",
        )
        self.skyva = G.glGenVertexArrays(1)
        self.fb, _ = _fbo(width, height)
        self.sfb, self.shadow = _fbo(2048, 2048, True)
        self.textures = {}
        self.parts = []
        self.sun = _norm([-0.42, -0.58, 0.70])

        self.white = G.glGenTextures(1)
        _texarr(self.white, G.GL_RGB, G.GL_RGB8, 1, 1, G.GL_UNSIGNED_BYTE, np.full(3, 255, np.uint8))
        self.soil_tex = self._load_texture(SOIL)

        # Load ALL 28 real M545 COLLADA (.dae) visual meshes + Menzi Muck decal/sticker PNG textures!
        robot = ET.parse(VA / "m545.urdf")
        n_robot_parts = 0
        for link in robot.findall("link"):
            v = link.find("visual/geometry/mesh")
            if v is None:
                continue
            lname = link.get("name")
            body = self.m.body(lname).id
            meshpath = VA / v.get("filename")
            col = collada.Collada(str(meshpath))
            for g in col.scene.objects("geometry"):
                for prim in g.primitives():
                    diff = prim.material.effect.diffuse
                    ix = prim.vertex_index
                    if hasattr(diff, "sampler"):
                        path = VA / "meshes" / diff.sampler.surface.image.path
                        tid = self._load_texture(path)
                        kind = 3 if path.name == "Vitre2.png" else 1
                        tint = [1.0, 1.0, 1.0]
                    else:
                        tid = self.white
                        kind = 0
                        tint = list(diff[:3])
                    uv = prim.texcoordset[0] if prim.texcoordset else np.zeros((len(prim.vertex), 2), "f")
                    if np.array_equal(ix, prim.normal_index) and (not prim.texcoordset or np.array_equal(ix, prim.texcoord_indexset[0])):
                        vv, nn, uu, ff = prim.vertex.copy(), prim.normal.copy(), uv, ix
                    else:
                        vv = prim.vertex[ix].reshape(-1, 3).copy()
                        nn = prim.normal[prim.normal_index].reshape(-1, 3).copy()
                        uu = uv[prim.texcoord_indexset[0]].reshape(-1, 2) if prim.texcoordset else np.zeros((len(vv), 2), "f")
                        ff = np.arange(len(vv)).reshape(-1, 3)
                    # Align FS22 visual wrist/bucket meshes (exported in URDF J_EE_PITCH=0 frame)
                    # to exact ETH M545 step.xml body frames & physics bucket_back_plate contact surface
                    if lname == "SHOVEL":
                        _ang = np.radians(-115.39)
                        _R = np.array([[np.cos(_ang), 0.0, np.sin(_ang)], [0.0, 1.0, 0.0], [-np.sin(_ang), 0.0, np.cos(_ang)]])
                        _t = np.array([-0.94211, 0.0, 0.04462])
                        vv = vv @ _R.T + _t
                        nn = nn @ _R.T
                    elif lname == "ENDEFFECTOR":
                        _ang = np.radians(-115.39)
                        _R = np.array([[np.cos(_ang), 0.0, np.sin(_ang)], [0.0, 1.0, 0.0], [-np.sin(_ang), 0.0, np.cos(_ang)]])
                        # Align ENDEFFECTOR coupler center (-0.232, 0.01, -0.804) to physics ENDEFFECTOR origin (+0.08, 0.0, -0.02)
                        _c0 = np.array([-0.232, 0.01, -0.804]) @ _R.T
                        _t = np.array([0.08, 0.0, -0.02]) - _c0
                        vv = vv @ _R.T + _t
                        nn = nn @ _R.T
                    elif lname == "ROTO_BASE":
                        _ang = np.radians(-43.0)
                        _R = np.array([[np.cos(_ang), 0.0, np.sin(_ang)], [0.0, 1.0, 0.0], [-np.sin(_ang), 0.0, np.cos(_ang)]])
                        _c0 = np.array([0.113, 0.009, -0.240]) @ _R.T
                        _t = np.array([0.15, 0.0, 0.22]) - _c0
                        vv = vv @ _R.T + _t
                        nn = nn @ _R.T
                    self.parts.append((body, GLMesh(vv, nn, uu, ff), tid, kind, tint))
                    n_robot_parts += 1

        # Build high-res dirt terrain grid (carving trenches directly into heightfield when needed)
        x0, x1 = x_range
        nx = int((x1 - x0) / 0.10) + 1
        ny = 121
        X = np.linspace(x0, x1, nx)
        Y = np.linspace(-18.0, 18.0, ny)
        xx, yy = np.meshgrid(X, Y)
        zz = trench_fn(xx, yy) if trench_fn is not None else np.zeros_like(xx)
        dy, dx = np.gradient(zz, Y, X)
        nn = np.dstack((-dx, -dy, np.ones_like(zz)))
        nn /= np.linalg.norm(nn, axis=2)[:, :, None]
        idx = np.arange(xx.size).reshape(xx.shape)
        aa = idx[:-1, :-1].ravel()
        bb = aa + 1
        cc = aa + xx.shape[1]
        dd = cc + 1
        ff = np.vstack((np.c_[aa, bb, dd], np.c_[aa, dd, cc]))
        terrain_uv = np.c_[xx.ravel() / 5.0, yy.ravel() / 5.0].astype("f")
        self.parts.append((0, GLMesh(np.c_[xx.ravel(), yy.ravel(), zz.ravel()], nn.reshape(-1, 3), terrain_uv, ff), self.soil_tex, 2, [1.0, 1.0, 1.0]))

        # Distant rolling hills skirt around terrain patch
        border = np.r_[idx[0, :-1], idx[:-1, -1], idx[-1, :0:-1], idx[:0:-1, 0]]
        edge = np.c_[xx.ravel()[border], yy.ravel()[border], zz.ravel()[border]]
        mid = np.array([0.5 * (x0 + x1), 0.0])
        rings = [edge]
        for mult, h in [(1.8, 1.2), (3.5, 4.8), (6.5, 6.8)]:
            v = edge.copy()
            v[:, :2] = mid + (v[:, :2] - mid) * mult
            v[:, 2] = h + 0.6 * h * (0.5 + 0.5 * np.sin(0.06 * v[:, 0] + 0.08 * v[:, 1])) + 0.25 * h * np.cos(0.12 * v[:, 1])
            rings.append(v)
        vv = np.vstack(rings)
        ix1 = np.arange(len(edge))
        ix2 = np.roll(ix1, -1)
        f_skirt = []
        for j in range(3):
            a = ix1 + j * len(edge)
            b = ix2 + j * len(edge)
            c = a + len(edge)
            d_i = b + len(edge)
            f_skirt.extend([np.c_[a, c, b], np.c_[b, c, d_i]])
        self.parts.append((0, GLMesh(vv, np.tile([0.0, 0.0, 1.0], (len(vv), 1)), np.full((len(vv), 2), 40.0), np.concatenate(f_skirt)), self.soil_tex, 2, [1.0, 1.0, 1.0]))

        # Add site props
        for obj, rgb in _site_props(x_max=x1 - 4.0):
            self.parts.append((0, _mesh_from_trimesh(obj), self.white, 0, list(rgb)))

        # Add physics-exact obstacle / platform / log meshes
        for eg in (extra_geoms or []):
            if eg["type"] == "box":
                tm = trimesh.creation.box(extents=[2 * s for s in eg["size"]])
                tm.apply_translation(eg["pos"])
                kind = eg.get("shader_kind", 4)
                tex = self.soil_tex if kind in (2, 4, 5) else self.white
                self.parts.append((0, _mesh_from_trimesh(tm), tex, kind, eg.get("rgb", [0.64, 0.61, 0.54])))
            elif eg["type"] == "cylinder":
                tm = trimesh.creation.cylinder(radius=eg["radius"], height=2 * eg["half_len"], sections=48)
                tm.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0]))
                tm.apply_translation(eg["pos"])
                self.parts.append((0, _mesh_from_trimesh(tm), self.soil_tex, 5, eg.get("rgb", [0.54, 0.35, 0.19])))

        print(f"RealM545Renderer ready: {n_robot_parts} CAD submeshes, {len(self.textures)} textures, {G.glGetString(G.GL_RENDERER)}", flush=True)

    def _load_texture(self, path: Path):
        if path in self.textures:
            return self.textures[path]
        im = Image.open(path).convert("RGB").transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        arr = np.asarray(im)
        tid = G.glGenTextures(1)
        G.glPixelStorei(G.GL_UNPACK_ALIGNMENT, 1)
        _texarr(tid, G.GL_RGB, G.GL_RGB8, im.width, im.height, G.GL_UNSIGNED_BYTE, arr)
        G.glGenerateMipmap(G.GL_TEXTURE_2D)
        G.glTexParameteri(G.GL_TEXTURE_2D, G.GL_TEXTURE_MIN_FILTER, G.GL_LINEAR_MIPMAP_LINEAR)
        self.textures[path] = tid
        return tid

    def render(self, d: mj.MjData, eye, target, fov: float = 36.0, shadow_span: float = 16.0) -> Image.Image:
        self.context.make_current()
        eye = np.asarray(eye, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        P = _perspective(self.W / self.H, fov) @ _look(eye, target)
        L = np.diag([1.0 / shadow_span, 1.0 / shadow_span, -1.0 / 42.0, 1.0]) @ _look(target + 19.0 * self.sun, target)

        world = [np.eye(4) for _ in range(self.m.nbody)]
        for i in range(1, len(world)):
            world[i][:3, :3] = d.xmat[i].reshape(3, 3)
            world[i][:3, 3] = d.xpos[i]

        G.glEnable(G.GL_DEPTH_TEST)
        G.glBindFramebuffer(G.GL_FRAMEBUFFER, self.sfb)
        G.glViewport(0, 0, 2048, 2048)
        G.glClear(G.GL_DEPTH_BUFFER_BIT)
        G.glUseProgram(self.sp)
        _set_mat(self.sp, "MVP", L)
        prev = -1
        for bid, mesh, tid, kind, tint in self.parts:
            if bid != prev:
                _set_mat(self.sp, "M", world[bid])
                prev = bid
            mesh.draw()

        G.glBindFramebuffer(G.GL_FRAMEBUFFER, self.fb)
        G.glViewport(0, 0, self.W, self.H)
        G.glClear(G.GL_COLOR_BUFFER_BIT | G.GL_DEPTH_BUFFER_BIT)
        G.glDisable(G.GL_DEPTH_TEST)
        G.glUseProgram(self.sky)
        G.glBindVertexArray(self.skyva)
        G.glDrawArrays(G.GL_TRIANGLES, 0, 3)
        G.glEnable(G.GL_DEPTH_TEST)

        p = self.pr
        G.glUseProgram(p)
        _set_mat(p, "MVP", P)
        _set_mat(p, "lightVP", L)
        G.glUniform3fv(G.glGetUniformLocation(p, "eye"), 1, eye.astype("f"))
        G.glUniform3fv(G.glGetUniformLocation(p, "sun"), 1, self.sun.astype("f"))
        G.glUniform1i(G.glGetUniformLocation(p, "albedo"), 0)
        G.glUniform1i(G.glGetUniformLocation(p, "depth"), 1)
        G.glActiveTexture(G.GL_TEXTURE1)
        G.glBindTexture(G.GL_TEXTURE_2D, self.shadow)
        G.glActiveTexture(G.GL_TEXTURE0)
        kt = G.glGetUniformLocation(p, "kind")
        ct = G.glGetUniformLocation(p, "tint")
        prev = -1
        for bid, mesh, tid, kind, tint in self.parts:
            if bid != prev:
                _set_mat(p, "M", world[bid])
                prev = bid
            G.glBindTexture(G.GL_TEXTURE_2D, tid)
            G.glUniform1i(kt, kind)
            G.glUniform3fv(ct, 1, np.asarray(tint, dtype="f"))
            mesh.draw()

        G.glPixelStorei(G.GL_PACK_ALIGNMENT, 1)
        pix = G.glReadPixels(0, 0, self.W, self.H, G.GL_RGB, G.GL_UNSIGNED_BYTE)
        return Image.frombytes("RGB", (self.W, self.H), pix).transpose(Image.Transpose.FLIP_TOP_BOTTOM)

    def close(self):
        self.context.free()


def _font(size: int):
    for cand in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]:
        if Path(cand).is_file():
            return ImageFont.truetype(cand, size)
    return ImageFont.load_default()


def _make_scene_geometry(spec: ScenarioSpec):
    trench_fn = None
    extras = []
    st = spec.station
    if spec.task == "gap":
        lo, hi = st - 0.5 * spec.width, st + 0.5 * spec.width
        depth = spec.height
        def _tf(xx, yy):
            z = np.zeros_like(xx)
            inside = (xx >= lo) & (xx <= hi)
            z = np.where(inside, -depth, z)
            return z
        trench_fn = _tf
        # Yellow safety edge rails alongside trench lips
        for x_lip in (lo - 0.08, hi + 0.08):
            extras.append(dict(type="box", pos=[x_lip, 0.0, 0.015], size=[0.04, 6.2, 0.015], shader_kind=0, rgb=[0.88, 0.72, 0.22]))
    elif spec.task == "step_up":
        h = spec.height
        extras.append(dict(type="box", pos=[st + 8.0, 0.0, 0.5 * h], size=[8.0, 7.0, 0.5 * h], shader_kind=4, rgb=[0.66, 0.62, 0.54]))
        extras.append(dict(type="box", pos=[st + 0.03, 0.0, h + 0.008], size=[0.03, 7.0, 0.008], shader_kind=0, rgb=[0.88, 0.70, 0.18]))
    elif spec.task == "step_down":
        h = spec.height
        extras.append(dict(type="box", pos=[st - 8.0, 0.0, 0.5 * h], size=[8.0, 7.0, 0.5 * h], shader_kind=4, rgb=[0.66, 0.62, 0.54]))
        extras.append(dict(type="box", pos=[st - 0.03, 0.0, h + 0.008], size=[0.03, 7.0, 0.008], shader_kind=0, rgb=[0.88, 0.70, 0.18]))
    elif spec.task == "obstacle":
        if spec.shape == "cylinder":
            r = 0.5 * spec.height
            extras.append(dict(type="cylinder", pos=[st, 0.0, r], radius=r, half_len=5.5, rgb=[0.54, 0.35, 0.19]))
        else:
            extras.append(dict(type="box", pos=[st, 0.0, 0.5 * spec.height], size=[0.5 * spec.width, 5.5, 0.5 * spec.height], shader_kind=4, rgb=[0.62, 0.59, 0.53]))
            # Subtle warning stripe on top edge
            extras.append(dict(type="box", pos=[st, 0.0, spec.height + 0.006], size=[0.5 * spec.width + 0.01, 5.5, 0.006], shader_kind=4, rgb=[0.70, 0.68, 0.63]))
    return trench_fn, extras


def _compose_video_frame(wide_img: Image.Image, close_img: Image.Image, title: str, row: dict, f_lg, f_md, f_sm) -> bytes:
    W, H = 1280, 720
    canvas = Image.new("RGB", (W, H), (20, 30, 35))
    # Main wide view: 1280 x 632 (resized cleanly)
    w_res = wide_img.resize((W, 632), Image.Resampling.LANCZOS)
    canvas.paste(w_res, (0, 0))
    # Inset close-up on top-right corner with crisp white border
    cw, ch = 368, 224
    c_res = close_img.resize((cw, ch), Image.Resampling.LANCZOS)
    bx, by = W - cw - 16, 16
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((bx - 3, by - 3, bx + cw + 3, by + ch + 3), fill=(235, 240, 242))
    canvas.paste(c_res, (bx, by))
    draw.rectangle((bx, by, bx + cw, by + 26), fill=(18, 28, 34))
    draw.text((bx + 10, by + 5), "FLAT-BACK CONTACT CLOSE-UP", fill=(248, 215, 118), font=f_sm)

    # Top-left title pill
    draw.rounded_rectangle((16, 16, 540, 56), radius=6, fill=(18, 28, 34))
    draw.text((28, 26), title, fill=(242, 247, 245), font=f_md)

    # Clean bottom telemetry bar (y=632..720)
    draw.rectangle((0, 632, W, H), fill=(18, 28, 34))
    p_name = PHASE_NAMES.get(int(row["phase"]), f"Phase {row['phase']}")
    draw.text((22, 646), f"t = {row['t']:5.1f} s   |   {p_name}", fill=(242, 247, 245), font=f_lg)
    draw.text((22, 682), f"Back Support: {row['back_fz']/1000.0:5.1f} kN   |   Tip Load: {row['tip_fz']/1000.0:4.1f} kN   |   Align Err: {row['align_deg']:4.2f} deg   |   Steer: {row['steer_max_deg']:4.2f} deg", fill=(188, 218, 212), font=f_sm)
    draw.text((W - 22, 646), f"Chassis Tilt: {row['tilt_deg']:4.2f} deg   |   |az|: {row['az']:4.2f} m/s^2", fill=(248, 215, 118), font=f_lg, anchor="ra")
    wf = row["wheel_fz"] / 1000.0
    draw.text((W - 22, 682), f"Wheels (kN): LF {wf[0]:4.1f}  RF {wf[1]:4.1f}  LH {wf[2]:4.1f}  RH {wf[3]:4.1f}", fill=(188, 218, 212), font=f_sm, anchor="ra")
    return canvas.tobytes()


def render_showcase(name: str, spec: ScenarioSpec, title: str, policy_path: Path):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    w_pol = load_policy(policy_path)
    pol = make_policy_fn(w_pol, deterministic=True)
    # Record every 10 substeps (20 Hz -> smooth 2x playback at 40 fps or 1.5x at 30 fps)
    res = run_episode(spec, policy=pol, trace_stride=10)
    trace = res.pop("trace")
    print(f"[Render {name}] sim ok={res['ok']} frames={len(trace)} tilt={res['peak_tilt']}deg steer={res['steer_max_deg']}deg", flush=True)

    m, _ = build_scenario_model(spec)
    idx = index_model(m)
    d = mj.MjData(m)
    trench_fn, extras = _make_scene_geometry(spec)

    # Wide renderer (1280x632) & Close-up renderer (640x420)
    ren_wide = RealM545Renderer(m, width=1280, height=632, x_range=(-12.0, 26.0), trench_fn=trench_fn, extra_geoms=extras)
    ren_close = RealM545Renderer(m, width=640, height=420, x_range=(-12.0, 26.0), trench_fn=trench_fn, extra_geoms=extras)

    f_lg, f_md, f_sm = _font(21), _font(19), _font(15)
    mp4_path = OUT_DIR / f"real_{name}.mp4"
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", "30", "-i", "-",
            "-c:v", "libx264", "-threads", "4", "-preset", "veryfast", "-crf", "19",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4_path),
        ],
        stdin=subprocess.PIPE,
    )

    # Pick best keyframe index: phase 4 with peak flat-back support during front-axle crossing (ev_idx==0)
    p4_front = [i for i, r in enumerate(trace) if r["phase"] == 4 and r["ev_idx"] == 0 and r["back_fz"] > 15000.0]
    kf_idx = p4_front[len(p4_front) // 2] if p4_front else len(trace) // 2
    p4_rear = [i for i, r in enumerate(trace) if r["phase"] == 4 and r["ev_idx"] == 1 and r["back_fz"] > 15000.0]
    kf_rear_idx = p4_rear[len(p4_rear) // 2] if p4_rear else int(len(trace) * 0.72)

    try:
        # Subsample every 2nd trace frame (10 Hz sim -> 30 fps video = 3x clean real-time speed)
        for fi in range(0, len(trace), 2):
            row = trace[fi]
            d.qpos[:] = row["qpos"]
            mj.mj_kinematics(m, d)
            bx = float(d.qpos[0])
            bz = float(d.qpos[2])
            aim_w = np.array([0.62 * bx + 0.38 * spec.station, 0.0, bz + 0.35])
            eye_w = aim_w + np.array([-3.4, -12.8, 3.6])
            wide_img = ren_wide.render(d, eye_w, aim_w, fov=36.0, shadow_span=15.0)

            bpos = d.site_xpos[idx["back_site"]].copy()
            aim_c = bpos + np.array([0.0, 0.0, 0.24])
            eye_c = aim_c + np.array([-0.68, -3.55, 0.36])
            close_img = ren_close.render(d, eye_c, aim_c, fov=32.0, shadow_span=6.0)

            proc.stdin.write(_compose_video_frame(wide_img, close_img, title, row, f_lg, f_md, f_sm))

        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {name}")

        # Render dedicated crisp borderless stills at keyframes (Front Lift + Rear Lift + Close-Up)
        for tag, k_i in [("wide_front", kf_idx), ("wide_rear", kf_rear_idx)]:
            row = trace[k_i]
            d.qpos[:] = row["qpos"]
            mj.mj_kinematics(m, d)
            bx, bz = float(d.qpos[0]), float(d.qpos[2])
            aim_w = np.array([0.55 * bx + 0.45 * spec.station, 0.0, bz + 0.30])
            eye_w = aim_w + np.array([-3.0, -11.6, 3.1])
            ren_wide.render(d, eye_w, aim_w, fov=35.0, shadow_span=14.0).save(OUT_DIR / f"still_{name}_{tag}.png")

        row = trace[kf_idx]
        d.qpos[:] = row["qpos"]
        mj.mj_kinematics(m, d)
        bpos = d.site_xpos[idx["back_site"]].copy()
        aim_c = bpos + np.array([0.0, 0.0, 0.24])
        eye_c = aim_c + np.array([-0.68, -3.55, 0.36])
        ren_close.render(d, eye_c, aim_c, fov=31.0, shadow_span=5.5).save(OUT_DIR / f"still_{name}_closeup.png")
    finally:
        ren_wide.close()
        ren_close.close()
        if proc.poll() is None:
            proc.terminate()
            proc.wait()
    print(f"  Saved {mp4_path.name} and borderless stills!", flush=True)


def render_composite_45m():
    comp_dir = Path(__file__).resolve().parent / "results" / "composite"
    tr = dict(np.load(comp_dir / "composite_trace.npz"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    m, _ = build_composite_model()
    idx = index_model(m)
    d = mj.MjData(m)

    def _trench_45m(xx, yy):
        return np.where((xx >= 14.50 - 0.39) & (xx <= 14.50 + 0.39), -0.85, 0.0)

    extras = [
        # Feature 1: Concrete wall at x=6.50
        dict(type="box", pos=[6.50, 0.0, 0.21], size=[0.325, 5.5, 0.21], shader_kind=4, rgb=[0.62, 0.59, 0.53]),
        # Feature 2: Trench safety markers at x=14.50 +- 0.39
        dict(type="box", pos=[14.03, 0.0, 0.015], size=[0.04, 6.2, 0.015], shader_kind=0, rgb=[0.88, 0.72, 0.22]),
        dict(type="box", pos=[14.97, 0.0, 0.015], size=[0.04, 6.2, 0.015], shader_kind=0, rgb=[0.88, 0.72, 0.22]),
        # Feature 3-4: Elevated concrete platform x in [22.50, 32.50], h=0.52
        dict(type="box", pos=[27.50, 0.0, 0.26], size=[5.00, 6.0, 0.26], shader_kind=4, rgb=[0.66, 0.62, 0.54]),
        dict(type="box", pos=[22.53, 0.0, 0.528], size=[0.03, 6.0, 0.008], shader_kind=0, rgb=[0.88, 0.70, 0.18]),
        dict(type="box", pos=[32.47, 0.0, 0.528], size=[0.03, 6.0, 0.008], shader_kind=0, rgb=[0.88, 0.70, 0.18]),
        # Feature 5: Cylinder timber log at x=40.00, r=0.23
        dict(type="cylinder", pos=[40.00, 0.0, 0.23], radius=0.23, half_len=5.5, rgb=[0.54, 0.35, 0.19]),
    ]

    ren_wide = RealM545Renderer(m, width=1280, height=632, x_range=(-10.0, 58.0), trench_fn=_trench_45m, extra_geoms=extras)
    ren_close = RealM545Renderer(m, width=640, height=420, x_range=(-10.0, 58.0), trench_fn=_trench_45m, extra_geoms=extras)
    f_lg, f_md, f_sm = _font(21), _font(19), _font(15)

    mp4_path = OUT_DIR / "real_composite_45m.mp4"
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", "30", "-i", "-",
            "-c:v", "libx264", "-threads", "4", "-preset", "veryfast", "-crf", "19",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4_path),
        ],
        stdin=subprocess.PIPE,
    )

    N = len(tr["t"])
    # Save 6 borderless milestone stills across the 45 m course!
    milestone_ev = [0, 2, 4, 6, 8]  # Front crossing of each of the 5 features (Wall, Gap, Step-Up, Step-Down, Log)
    milestone_idx = {}
    for ev_target in milestone_ev:
        cands = [i for i in range(N) if int(tr["ev_idx"][i]) == ev_target and int(tr["phase"][i]) == 4 and float(tr["back_fz"][i]) > 15000.0]
        if cands:
            milestone_idx[ev_target] = cands[len(cands) // 2]
    milestone_idx["park"] = N - 1

    try:
        # Stride 4 -> 5 Hz sim rendered at 30 fps = 6x smooth timelapse for 45m course (~50s video)
        for fi in range(0, N, 4):
            d.qpos[:] = tr["qpos"][fi]
            mj.mj_kinematics(m, d)
            bx, bz = float(d.qpos[0]), float(d.qpos[2])
            aim_w = np.array([bx + 0.8, 0.0, bz + 0.35])
            eye_w = aim_w + np.array([-3.8, -13.5, 3.9])
            wide_img = ren_wide.render(d, eye_w, aim_w, fov=36.0, shadow_span=16.0)

            bpos = d.site_xpos[idx["back_site"]].copy()
            aim_c = bpos + np.array([0.0, 0.0, 0.24])
            eye_c = aim_c + np.array([-0.68, -3.55, 0.36])
            close_img = ren_close.render(d, eye_c, aim_c, fov=32.0, shadow_span=6.0)

            row = dict(
                t=float(tr["t"][fi]), phase=int(tr["phase"][fi]),
                back_fz=float(tr["back_fz"][fi]), tip_fz=float(tr["tip_fz"][fi]),
                align_deg=float(tr["align_deg"][fi]), steer_max_deg=float(tr["steer_max_deg"][fi]),
                tilt_deg=float(tr["tilt_deg"][fi]), az=float(tr["az"][fi]),
                wheel_fz=tr["wheel_fz"][fi],
            )
            title = f"M545  /  45 m Autonomous Composite Course  (x = {bx:4.1f} m)  [6x]"
            proc.stdin.write(_compose_video_frame(wide_img, close_img, title, row, f_lg, f_md, f_sm))

        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg failed for composite_45m")

        for tag, fi in milestone_idx.items():
            d.qpos[:] = tr["qpos"][fi]
            mj.mj_kinematics(m, d)
            bx, bz = float(d.qpos[0]), float(d.qpos[2])
            aim_w = np.array([bx + 0.6, 0.0, bz + 0.32])
            eye_w = aim_w + np.array([-3.3, -12.2, 3.4])
            ren_wide.render(d, eye_w, aim_w, fov=36.0, shadow_span=15.0).save(OUT_DIR / f"still_comp_{tag}.png")
    finally:
        ren_wide.close()
        ren_close.close()
        if proc.poll() is None:
            proc.terminate()
            proc.wait()
    print(f"  Saved {mp4_path.name} and {len(milestone_idx)} milestone stills!", flush=True)


if __name__ == "__main__":
    pol = Path(__file__).resolve().parent / "results" / "ppo_multitask_s2026" / "best_policy.npz"
    if not pol.is_file():
        pol = Path(__file__).resolve().parent / "results" / "ppo_multitask" / "best_policy.npz"

    showcases = [
        ("gap", ScenarioSpec(task="gap", width=0.80, height=0.85, station=7.0, goal_x=13.5), "M545  /  Deep Trench Crossing (w=0.80 m)  [3x]"),
        ("step_up", ScenarioSpec(task="step_up", height=0.58, station=7.0, goal_x=13.5), "M545  /  Vertical Ledge Climb (h=0.58 m)  [3x]"),
        ("step_down", ScenarioSpec(task="step_down", height=0.58, station=7.0, goal_x=13.5), "M545  /  Vertical Drop-Off Descent (h=0.58 m)  [3x]"),
        ("obs_wall", ScenarioSpec(task="obstacle", width=0.85, height=0.46, shape="wall", station=7.0, goal_x=13.5), "M545  /  Concrete Wall Crossing (0.85x0.46 m)  [3x]"),
        ("obs_log", ScenarioSpec(task="obstacle", width=0.48, height=0.48, shape="cylinder", station=7.0, goal_x=13.5), "M545  /  Cylinder Log Crossing (d=0.48 m)  [3x]"),
    ]
    for name, spec, title in showcases:
        render_showcase(name, spec, title, pol)
    if (Path(__file__).resolve().parent / "results" / "composite" / "composite_trace.npz").is_file():
        render_composite_45m()

