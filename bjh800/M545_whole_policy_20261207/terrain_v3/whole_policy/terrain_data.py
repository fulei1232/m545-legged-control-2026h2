"""Collect synchronized MuJoCo transitions for the terrain-conditioned attitude model."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from inference import WholePlanner
from stability_train import make_case, Raster
from driver import Driver

GROUPS = ('random', 'rough', 'oblique', 'cross', 'hill', 'bank', 'channel', 'compound')
QLO = np.array([-.30, -.30, -.81, -.81])
QHI = np.array([.80, .80, .24, .24])
planner = None


def terrain_case(seed, group):
    if group in GROUPS[:5]:
        return make_case(seed, group)
    rng = np.random.default_rng(seed)
    d = rng.uniform(26, 48)
    res = .18
    x, y = np.meshgrid(np.arange(-7, d + 7, res), np.arange(-15, 15.01, res))
    env = np.clip((x-2)/5, 0, 1) * np.clip((d-x-2)/5, 0, 1)
    z = .10*np.sin(.35*x+.15*y) + .07*np.cos(.5*y-.25*x)
    side = rng.choice([-1, 1])
    if group == 'bank':
        z += side*rng.uniform(.07, .32)*y + rng.uniform(.2, 1.7)*np.sin(np.pi*x/d)
    elif group == 'channel':
        center = rng.uniform(-6, 6)
        cut = np.clip((rng.uniform(.55, 1.6)-abs(x-.52*d-.12*y))/.23, 0, 1)
        z -= rng.uniform(.65, 1.3)*cut*np.clip((abs(y-center)-rng.uniform(1.9, 2.8))/.45, 0, 1)
    else:
        for j in range(1, 5):
            center = (-1)**j*side*rng.uniform(1.0, 3.5)
            z += rng.choice([-1, 1])*rng.uniform(.55, 1.4)*np.exp(-.5*((x-d*j/5)/rng.uniform(1.1, 2.9))**2-.5*((y-center)/rng.uniform(1.1, 2.7))**2)
    return Raster(z*env, [-7, -15], res), np.array([0., 0.]), np.array([d, 0.])


def attitude(driver):
    up = driver.w.d.xmat[driver.w.m.body('BASE').id].reshape(3, 3)[2]
    return [np.arctan2(up[1], up[2]), np.arcsin(np.clip(-up[0], -1, 1))]


def simulate(seed, group, explore):
    rng = np.random.default_rng(seed+7951)
    grid, a, b = terrain_case(seed, group)
    ref = planner.plan(grid.z, grid.origin, grid.res, a, b)
    if explore:
        q = ref['joints'][:, :8:2]
        knots = rng.uniform(-.13, .13, (8, 4))
        phase = np.linspace(0, 7, len(q))
        delta = np.stack([np.interp(phase, np.arange(8), v) for v in knots.T], axis=1)
        q[:] = np.clip(q + delta, QLO, QHI)
    try:
        driver = Driver(grid, ref)
    except ValueError:
        return np.empty((0, 26), np.float32)
    xy, yaw, q = ref['xy'], ref['yaw'], ref['joints']
    c, s = np.cos(yaw), np.sin(yaw)
    fx, fy = planner.net.foot.cpu().numpy().T
    footprints = xy[:, None] + np.stack([c[:, None]*fx-s[:, None]*fy, s[:, None]*fx+c[:, None]*fy], axis=-1)
    height = grid.at(grid.z, footprints)
    speed = np.linalg.norm(np.diff(xy, axis=0, append=xy[-1:]), axis=1)/.05
    records = []
    for _ in range(840):
        start = driver.i
        end = min(start+5, len(q)-1)
        current = attitude(driver)
        for _ in range(5):
            driver.tick()
            if driver.stopped:
                break
        if end == start or driver.stopped:
            break
        h = height[start]
        row = np.r_[current, h-h.mean(), height[end]-h, q[start, :8:2], q[start, 16:20],
                    speed[start], float(ref['stabilized_roll']), attitude(driver), driver.w.d.sensordata[:4]>100]
        if not np.isfinite(row).all():
            break
        records.append(row)
    return np.asarray(records, np.float32).reshape(-1, 26)


def shard(task):
    global planner
    weights, output, begin, end, valid = task
    file = Path(output)/f'{begin}.npz'
    if file.exists():
        return
    torch.set_num_threads(1)
    if planner is None:
        planner = WholePlanner(weights)
    rows, lengths = [], []
    for seed in range(begin, end):
        row = simulate(seed, GROUPS[seed % len(GROUPS)], not valid and seed % 3 != 0)
        rows.append(row)
        lengths.append(len(row))
    temp = file.with_suffix('.tmp.npz')
    np.savez_compressed(temp, rows=np.concatenate(rows), lengths=lengths)
    temp.replace(file)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('weights'); ap.add_argument('out', type=Path)
    ap.add_argument('--train', type=int, default=4096); ap.add_argument('--valid', type=int, default=256)
    ap.add_argument('--workers', type=int, default=34)
    args = ap.parse_args()
    tic = time.monotonic()
    for split, begin, n in [('train', 2500000, args.train), ('valid', 3500000, args.valid)]:
        out = args.out/split
        out.mkdir(exist_ok=True, parents=True)
        chunks = [(args.weights, out, i, min(i+16, begin+n), split=='valid') for i in range(begin, begin+n, 16)]
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(shard, chunks))
        lengths = np.concatenate([np.load(out/f'{arg[2]}.npz')['lengths'] for arg in chunks])
        stats = dict(requested=n, episodes=int((lengths>0).sum()), transitions=int(lengths.sum()),
                     timestep_s=.25, seconds_since_start=time.monotonic()-tic)
        (out/'summary.json').write_text(json.dumps(stats))
        print(split, stats, flush=True)
