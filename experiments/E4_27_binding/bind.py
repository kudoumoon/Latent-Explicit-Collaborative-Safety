"""Simulated sensor and read-only V3 address ledger. No future images."""
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.E4_15_revisit import scene
from wms.directed import DirectedMemory
from wms.history_address import address, check_rays

b = scene.base
MM = (460, *range(490, 591), 920)


def frames(seed, world):
    if world != 'B':
        return list(b._observations(b._room(seed, world)))
    return [replace(l, depth=np.minimum(l.depth, r.depth))
            for l, r in zip(frames(seed, 'L'), frames(seed, 'R'), strict=True)]


def collect(seed, world):
    observations = frames(seed, world)
    memory = DirectedMemory('pose')
    audit = b._bounded(memory, observations, {})
    state = memory.snapshot()
    grid, error = check_rays(state, observations)
    records = []
    for side, sign in scene._SIGN.items():
        for mm in MM:
            # The outbound and returning sweeps cover the same segment.
            path = np.array([[0., 0., 1.], [sign*mm/1000, 0., 1.], [0., 0., 1.]])
            r = state.query(side, path)
            s = r['source']
            idx = None if s is None else address(s['tick'], s['pixel']).tolist()
            records.append(dict(mm=mm, token=idx, **r))
    if audit['digest'] != memory.snapshot().digest() or state.reason:
        raise ValueError('invalid V3 state or mutation')
    return dict(seed=seed, world=world, **audit, surfaces=len(grid), max_error=error,
                unique_tokens=len(np.unique(grid, axis=0)), records=records)


if __name__ == '__main__':
    out = Path(os.environ['E4_OUT'])
    with (out/'addresses.jsonl').open('x') as f:
        for seed in scene.SEEDS:
            for world in scene.WORLDS:
                r = collect(seed, world)
                print(json.dumps(r, allow_nan=False), file=f, flush=True)
                print(seed, world, r['surfaces'], r['max_error'], flush=True)
