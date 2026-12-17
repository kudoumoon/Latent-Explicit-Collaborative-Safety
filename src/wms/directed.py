"""Directed coverage and lossless provenance for a fixed-height free grid."""
from copy import copy
from dataclasses import replace
from time import perf_counter_ns
import zlib

import numpy as np

from .band import CELLS, MASK_BYTES, anchor, band_rows, bound, decode, encode
from .cover import LIMIT, project_body, select
from .spatial import (Body, Config, EPS, FREE, HEADER, SURF, SpatialMemory,
                      _array, _norm2)
from .witness import directions

# Ranking, encoding, fixed slots (0 means share the budget), fixed sphere.
ARMS = {
    'xy': ('xy', 'band', 0, False),
    'column': ('column', 'band', 0, False),
    'symmetric': ('v3', 'band', 0, False),
    'one': ('one', 'band', 0, False),
    'xy96': ('xy', 'band', 96, False),
    'one96': ('one', 'band', 96, False),
    'pose': ('one', 'pose', 0, False),
    'zip': ('one', 'zip', 0, False),
    'sparse': ('one', 'sparse', 0, False),
    'fixed': ('one', 'pose', 0, True),
}


def choose(points, eye, rays, slots, rank):
    phi = project_body(points)
    ids = np.flatnonzero(phi[:, 2] <= Body.radius+EPS)
    if rank in ('xy', 'v3') or len(ids) <= slots:
        return select(points, eye, rays, slots, rank)
    p = phi[ids]
    pool = np.ones(len(p), bool)
    if rank == 'column':
        key = np.rint(p[:, :2]/.05).astype(np.int64)
        order = np.argsort(p[:, 2], kind='stable')
        _, first = np.unique(key[order], axis=0, return_index=True)
        pool[:] = False
        pool[order[first]] = True
    cost = _norm2(p-[eye[0],eye[1],0.])
    index = np.where(pool, cost, np.inf).argmin()
    best = np.full(len(p), np.inf)
    chosen = np.empty(slots, dtype=int)
    for j in range(slots):
        chosen[j] = index
        gap = p[index]-p
        if rank == 'one':
            gap[:, 2] = np.maximum(0., gap[:, 2])
        else:
            gap[:, 2] = 0.
        np.minimum(best, np.einsum('ij,ij->i', gap, gap), out=best)
        best[index] = -1.
        if rank == 'column':
            pool[index] = False
            if not pool.any():
                pool = best >= 0.
            index = np.where(pool, best, -1.).argmax()
        else:
            index = best.argmax()
    return ids[chosen]


def camera(obs):
    k = obs.K
    return np.r_[k[0, 0], k[1, 1], k[0, 2], k[1, 2],
                 obs.camera_to_world[:3, :].ravel()].astype('<f8')


def pixels(cells, params):
    fx, fy, cx, cy = params[:4]
    t = params[4:].reshape(3, 4)
    q = (cells*.15-t[:, 3]) @ t[:, :3]
    z = np.maximum(-q[:, 2], .05)
    x = np.rint(fx*q[:, 0]/z+cx).astype(int)
    y = np.rint(-fy*q[:, 1]/z+cy).astype(int)
    if np.any((x < 0) | (x >= 80) | (y < 0) | (y >= 60)):
        raise ValueError('invalid reprojection')
    return y*80+x


def pack(free, origin, tick, codec, cameras):
    if codec in ('band', 'sparse'):
        return encode(free, origin, tick, codec)
    local = free['cell']-anchor(origin)
    ids = np.ravel_multi_index(local.T, (41,41,7))
    mask = np.zeros(CELLS, dtype=np.uint8)
    mask[ids] = 1
    if mask.sum() != len(ids):
        raise ValueError('duplicate free cells')
    head = np.packbits(mask).tobytes()
    f = free[np.argsort(ids)]
    age = tick-f['t']
    if np.any((age < 0) | (age > 24) | (f['pixel'] < 0) | (f['pixel'] >= 4800)):
        raise ValueError('invalid age or pixel')
    if codec == 'zip':
        planes = np.array([age, f['pixel'] % 80, f['pixel']//80], dtype=np.uint8)
        return head + zlib.compress(planes.tobytes(), 1)
    if codec != 'pose':
        raise ValueError(codec)
    bits = (age[:, None] >> np.arange(5)) & 1
    return (head + np.packbits(bits).tobytes()
            + b''.join(cameras[tick-a].tobytes() for a in np.unique(age)))


def unpack(data, origin, tick, codec):
    if codec in ('band', 'sparse'):
        return decode(data, origin, tick, codec), {}
    ids = np.flatnonzero(np.unpackbits(np.frombuffer(data, np.uint8, count=MASK_BYTES)))
    f = np.empty(len(ids), FREE)
    f['cell'] = np.stack(np.unravel_index(ids, (41,41,7)), axis=1) + anchor(origin)
    cameras = {}
    if codec == 'zip':
        age, x, y = np.frombuffer(zlib.decompress(data[MASK_BYTES:]), np.uint8).reshape(3,len(f))
        f['t'], f['pixel'] = tick-age.astype(int), y.astype(int)*80+x
    elif codec == 'pose':
        n = 5*len(ids)
        end = MASK_BYTES+(n+7)//8
        bits = np.unpackbits(np.frombuffer(data[MASK_BYTES:end], np.uint8))
        age = bits[:n].reshape(-1, 5) @ (1 << np.arange(5))
        stamps = np.unique(age)
        table = np.frombuffer(data[end:], '<f8').reshape(len(stamps),16)
        if bits[n:].any() or np.any(age > 24):
            raise ValueError('invalid age stream')
        f['t'] = tick-age
        for a, params in zip(stamps, table):
            group = age == a
            f['pixel'][group] = pixels(f['cell'][group], params)
            cameras[tick-a] = params
    else:
        raise ValueError(codec)
    return _array(f), cameras


class DirectedMemory:
    def __init__(self, arm):
        self.rank, self.codec, self.slots, self.fixed = ARMS[arm]
        self._core = SpatialMemory(Config(slots=100000, free_slots=100000, rank='movement'))
        self._data = b''

    def _read(self):
        s = self._core.snapshot()
        if s.reason:
            return s, {}
        free, cameras = unpack(self._data, s.origin, s.tick, self.codec)
        return replace(s, free=free), cameras

    def snapshot(self):
        return self._read()[0]

    def query(self, cid, path, body=Body()):
        if body != Body():
            raise ValueError('default capsule required')
        return self.snapshot().query(cid, path)

    def commit(self, action_id, executed):
        return self._core.commit(action_id, executed)

    def update(self, obs, command):
        return self._step(obs, command)[0]

    def _step(self, obs, command):
        start = perf_counter_ns()
        if (not obs.pose_ok or obs.depth is None or obs.depth.shape != (60,80)
                or obs.camera_to_world is None or not np.isfinite(obs.camera_to_world).all()):
            raise ValueError('requires valid pose and 80x60 measurement')
        eye = obs.camera_to_world[:3, 3]
        anchor(eye)
        rays = directions(command)
        staged = copy(self._core)
        staged._state, cameras = self._read()
        path = None if self.fixed else np.array([eye, eye+.9*rays[0]])
        event = staged.update(obs, {'movement': np.array([eye,eye+3.*rays[0]])}, domain_path=path)
        if 'invalid' in event or event['cap_free'] or event['cap_surface']:
            raise ValueError('invalid observation or workspace overflow')
        full = staged.snapshot()
        band = band_rows(full.free)
        kept = band[:4000] if self.codec == 'sparse' else band
        if self.codec == 'pose':
            cameras[obs.tick] = camera(obs)
        data = pack(kept, eye, obs.tick, self.codec, cameras)
        slots = self.slots or (LIMIT-HEADER-len(data))//SURF.itemsize
        if slots < 1 or len(band) > bound(self.fixed)[0]:
            raise RuntimeError('budget or domain bound exceeded')
        ids = choose(full.surface['p'], eye, rays, slots, self.rank)
        surface = _array(full.surface[ids])
        payload = HEADER+surface.nbytes+len(data)
        if payload > LIMIT:
            raise RuntimeError('payload overflow')
        staged._state = replace(full, surface=surface, free=_array(np.empty(0, FREE)))
        self._core, self._data = staged, data
        event.update(payload=payload, slots=slots, workspace_payload=full.payload,
                     surface=len(surface), cap_surface=len(full.surface)-len(surface),
                     free=len(kept), cap_free=len(band)-len(kept), free_bytes=len(data),
                     update_ns=perf_counter_ns()-start)
        return event, full, kept
