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
