"""Compact NumPy forward pass for the trained paired-trench PPO actor."""
from pathlib import Path
import numpy as np

WEIGHTS=Path(__file__).resolve().parent/'results'/'trench_ppo'/'actor.npz'


def forward(obs,weights):
    w1,b1,w2,b2,w3,b3=weights
    hidden=np.tanh(obs@w1+b1)
    return np.tanh(hidden@w2+b2)@w3+b3


def load_actor(path=WEIGHTS):
    with np.load(path,allow_pickle=False) as data:
        weights=tuple(data[k].copy() for k in ('w1','b1','w2','b2','w3','b3'))
    if forward(np.zeros(16,dtype=np.float32),weights).shape!=(3,):
        raise ValueError('过沟策略权重维度错误')
    return lambda obs:np.tanh(forward(obs,weights))

# Offsets (m) for front approach, rear approach and the front bucket contact patch.
PLACEMENTS=np.array([(0.,0.,0.),(.05,0.,-.03),(.10,0.,-.04),(.12,.04,-.03),(.09,.055,0.),(.04,.04,-.06)])


def site_features(grid):
    width,_,skew,_=grid.trench
    bank=grid.at(grid.z,np.array([[grid.station+1.,0.],[grid.station-1.,0.]]))
    return np.array([(width-.48)/.10,skew/.018,(bank[0]-bank[1]-.06)/.06,
                     np.sin(2*np.pi*grid.station/grid.res),np.cos(2*np.pi*grid.station/grid.res)],dtype='f')


def load_placement(path=WEIGHTS.with_name('site.npz')):
    with np.load(path,allow_pickle=False) as d:
        weights=tuple(d[k].copy() for k in ('w1','b1','w2','b2','w3','b3'))
    def select(grid):
        score=forward(site_features(grid),weights)
        return PLACEMENTS[np.argmax(score)]
    return select
