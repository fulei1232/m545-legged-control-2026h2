"""Direct blind policy. Three signed commands drive left/right, front/rear, diagonal leg motion."""
import numpy as np
import os
F=os.environ.get('FAMILY','full')
DIRECT=F in ('direct_ppo','direct_struct')
SHAPE=(4,21) if F=='direct_struct' else (3,4 if F=='linear' else 7)
A=4 if DIRECT else 3
def raw_features(obs):
    e,r,p,d=obs
    v=[e,r,p,d] if F=='linear' else [e,r,p,d,np.tanh(3*e),np.tanh(r),e*np.abs(e).clip(0,1)]
    return np.stack(v,axis=-1)

def latent(w,obs):
    # Odd functions share the response to left/right disturbances with opposite signs.
    if F=='direct_ppo':
        h=np.clip(obs.ravel(),-5,5)
        for k in (1,2):h=np.tanh(w['w'+str(k)]@h+w['b'+str(k)])
        return w['out']@h+w['ob']
    features=raw_features(obs)
    g=w['gain'] if isinstance(w,dict) else w
    z=g@features.ravel() if F=='direct_struct' else (g*features).sum(axis=1)
    if isinstance(w,dict):
        z=z+w['out']@np.tanh(w['hidden']@np.clip(obs.ravel(),-5,5)+w['hb'])+w['ob']
    return z

def action(w,obs):
    return np.tanh(latent(w,obs))

def load_policy(path):
    with np.load(path,allow_pickle=False) as f:
        w={k:f[k] for k in f.files}
    assert all(np.isfinite(v).all() for v in w.values())
    return w
