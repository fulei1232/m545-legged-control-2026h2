"""Optional capacity-only patch for the 3.12 MJWarp auxiliary benchmark, local to the worker process."""
import os
def configure():
 cap=int(os.getenv('PILOT_CAP','50'))
 if cap==50:return cap
 assert cap in (128,256)
 import importlib.metadata as md,warp as wp
 import mujoco_warp._src.collision_convex as cv
 assert md.version('mujoco-warp')=='3.12.0'
 if cv.MJ_MAXCONPAIR==cap:return cap
 assert cv.MJ_MAXCONPAIR==50
 cv.MJ_MAXCONPAIR=cap
 cv.vec_maxconpair=wp.types.vector(length=cap,dtype=float)
 cv.mat_maxconpair=wp.types.matrix(shape=(cap,3),dtype=float)
 return cap
