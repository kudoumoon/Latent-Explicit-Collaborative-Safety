"""Fixed-height action memory. A packed state never stores a decoded free pool."""
from copy import copy
from dataclasses import replace
import math
import numpy as np

from .spatial import FREE, HEADER, Body, _array, equal_volume_radius
from .witness import WitnessMemory

CELLS = 41*41*7
MASK_BYTES = (CELLS+7)//8
STEP = .15


def bound(fixed=False):
    length = 0. if fixed else .90
    radius = equal_volume_radius(2.25, length) + STEP/math.sqrt(2.)
    area = math.pi*radius**2 + 2*length*radius
    count = 7*math.floor(area/STEP**2)
    return count, MASK_BYTES + (17*count+7)//8


def band_rows(free):
    return free[(free['cell'][:, 2] >= 4) & (free['cell'][:, 2] <= 10)]


def anchor(origin):
    if not np.isfinite(origin).all() or origin[2] != 1.:
        raise ValueError('requires an eye height of exactly one metre')
    x, y = np.rint(np.asarray(origin[:2])/STEP).astype(np.int64)
    return np.array([x-20, y-20, 4])


def encode(free, origin, tick, codec):
    if codec in ('raw', 'slab'):
        return free.tobytes()
    local = free['cell'] - anchor(origin)
    age = tick - free['t'].astype(np.int64)
    pixel = free['pixel'].astype(np.int64)
    if (np.any(local < 0) or np.any(local >= [41, 41, 7]) or np.any(age < 0)
            or np.any(age > 24) or np.any(pixel < 0) or np.any(pixel >= 4800)):
        raise ValueError('record outside the fixed sensor, age or grid limits')
    ids = (local[:, 0]*41 + local[:, 1])*7 + local[:, 2]
    mask = np.zeros(CELLS, dtype=np.uint8)
    mask[ids] = 1
    if mask.sum() != len(ids):
        raise ValueError('expected distinct free cells')
    if codec == 'sparse':
        return ((ids << 18) | (age << 13) | pixel).astype('<u4').tobytes()
    if codec != 'band':
        raise ValueError(codec)
    values = (age*4800 + pixel)[np.argsort(ids)]
    bits = ((values[:, None] >> np.arange(17)) & 1).astype(np.uint8)
    return np.packbits(mask).tobytes() + np.packbits(bits).tobytes()


def decode(data, origin, tick, codec):
    if codec in ('raw', 'slab'):
        return np.frombuffer(data, FREE)
    if codec == 'sparse':
        code = np.frombuffer(data, '<u4').astype(np.int64)
        ids, age, pixel = code >> 18, (code >> 13) & 31, code & 8191
    elif codec == 'band':
        mask = np.unpackbits(np.frombuffer(data[:MASK_BYTES], np.uint8))
        ids = np.flatnonzero(mask)
        n = 17*len(ids)
        bits = np.unpackbits(np.frombuffer(data[MASK_BYTES:], np.uint8))
        if len(mask) != MASK_BYTES*8 or len(bits) != 8*((n+7)//8) or bits[n:].any():
            raise ValueError('malformed band')
        code = bits[:n].reshape(-1, 17) @ (1 << np.arange(17))
        age, pixel = np.divmod(code, 4800)
    else:
        raise ValueError(codec)
    if np.any(ids >= CELLS) or np.any(age > 24) or np.any(pixel >= 4800):
        raise ValueError('invalid free cell code')
    f = np.empty(len(ids), FREE)
    f['cell'] = np.column_stack((ids//287, (ids//7) % 41, ids % 7)) + anchor(origin)
    f['pixel'], f['t'] = pixel, tick-age
    return _array(f)


class BandMemory:
    """Production defaults are the declared candidate. Other modes are controls."""
    def __init__(self, slots=256, *, codec='band', surface='fan', fixed=False):
        if slots not in (96, 256) or codec not in ('band', 'sparse', 'raw', 'slab'):
            raise ValueError('unsupported memory budget or codec')
        if surface not in ('fan', 'dual', 'ray'):
            raise ValueError('unsupported surface priority')
        self.capacity = 16000 if slots == 96 else 32000
        self.limit = HEADER + slots*36 + self.capacity
        self.codec, self.fixed = codec, fixed
        self._core = WitnessMemory(slots, 100000, arm=surface)
        self._data = b''

    def snapshot(self):
        state = self._core.snapshot()
        if state.reason:
            return state
        return replace(state, free=decode(self._data, state.origin, state.tick, self.codec))

    def commit(self, action_id, executed):
        return self._core.commit(action_id, executed)

    def update(self, obs, command):
        if (not obs.pose_ok or obs.depth is None or obs.depth.shape != (60, 80)
                or obs.camera_to_world is None or not np.isfinite(obs.camera_to_world).all()):
            raise ValueError('requires a valid pose and an 80x60 depth frame')
        anchor(obs.camera_to_world[:3, 3])
        # Stage writes on an isolated core. Invalid input leaves the packed state intact.
        staged = copy(self._core)
        staged._state = self.snapshot()
        event, full = staged._step(obs, command, fixed_domain=self.fixed)
        if 'invalid' in event:
            raise ValueError(event['invalid'])
        state = staged.snapshot()
        pool = state.free if self.codec == 'raw' else band_rows(state.free)
        kept = pool
        if self.codec != 'band':
            kept = pool[:self.capacity//(4 if self.codec == 'sparse' else FREE.itemsize)]
        data = encode(kept, state.origin, state.tick, self.codec)
        if self.codec == 'band' and len(data) > bound(self.fixed)[1]:
            raise RuntimeError('violated geometric size bound')
        if len(data) > self.capacity:
            raise RuntimeError('free pool exceeded budget')
        staged._state = replace(state, free=_array(np.empty(0, FREE)))
        self._core, self._data = staged, data
        payload = HEADER + state.surface.nbytes + len(data)
        event.update(payload=payload, cap_free=len(pool)-len(kept), free=len(kept),
                     free_bytes=len(data), before_slots=len(pool), limit=self.limit)
        return event

    def query(self, cid, path, body=Body()):
        if body != Body():
            raise ValueError('body outside the fixed-height contract')
        return self.snapshot().query(cid, path, body)
