"""Direct blind policy. Three signed commands drive left/right, front/rear, diagonal leg motion."""
import numpy as np
SHAPE=(3,7)
def latent(w,obs):
    # Odd functions share the response to left/right disturbances with opposite signs.
    err,rate,prev,deflection=obs
    features=np.stack((err,rate,prev,deflection,np.tanh(3*err),np.tanh(rate),err*np.abs(err).clip(0,1)))
    if isinstance(w,dict):
        h=np.tanh(w['hidden']@np.clip(obs.ravel(),-5,5)+w['hb'])
        return np.einsum('ij,ji->i',w['gain'],features)+w['out']@h+w['ob']
    return np.einsum('ij,ji->i',w,features)

def action(w,obs):
    return np.tanh(latent(w,obs))

def load_policy(path):
    with np.load(path,allow_pickle=False) as f:
        w={k:f[k] for k in f.files}
    for k,shape in {'gain':SHAPE,'hidden':(32,12),'hb':(32,),'out':(3,32),'ob':(3,)}.items():
        assert w[k].shape==shape and np.isfinite(w[k]).all()
    return w
