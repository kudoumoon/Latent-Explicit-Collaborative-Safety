"""C58. Purchase from a historical field conditioned on an open arrival."""
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

from wms.evidence_link import Support, proximity, targets
from wms.implicit_v2 import SEEDS
from . import bands, t3_home as h
from .window import checked, require, write

SOURCES = dict(G="geometry", H="hy", X="shifted")
ARMS = [s+'_'+m for s in SOURCES for m in ('raw', 'all', 'pair', 'reverse')]
ARMS += ['spread', 'revisit']


def choose(core, scores):
    """Match C35 ties, including empty cells. With no core first break ties left."""
    dist = (np.min(abs(np.arange(624)[:, None]-core), axis=1)
            if core else np.full(624, 624))
    ranks = scores.copy()
    ranks[core] = -1
    cols = list(core)
    for _ in range(8):
        ties = np.flatnonzero(ranks == ranks.max())
        col = int(ties[np.argmax(dist[ties])])
        cols.append(col)
        ranks[col] = -1
        dist = np.minimum(dist, abs(np.arange(624)-col))
    return cols


def purchase(arm, key, t, core, previous, tables, k, pose, origin, hint):
    name, _, mode = arm.partition('_')
    a = targets(key, t, previous, 'pair')
    if arm == 'spread':
        remain = np.delete(np.arange(624), core)
        return core+remain[(2*np.arange(8)+1)*len(remain)//16].tolist(), a
    if arm == 'revisit':
        name, mode = 'G', 'raw'
    js = targets(key, t, previous, mode)
    score = np.zeros(624)
    for x, weight, kernel in tables[name]:
        w = weight if mode == 'raw' else weight*kernel[np.array(js)-1].max(0)
        score += bands.raster(bands.position(x, t), k, np.linalg.solve(pose, origin), w)
    cols = choose(core, score)
    if arm == 'revisit':
        col = h.reproject(hint, pose, k)
        if col is not None and col not in cols:
            cols[-1] = col
    return cols, js


def run(out, root, bank, sealed):
    manifest = json.loads(Path('docs/goal/E4_69/results/c53/jobs.json').read_bytes())
    pins = next(j['files'] for j in manifest['runs'] if j['mode'] == 'v2')
    cases = json.loads(checked((sealed/'sealed.json').read_bytes(), pins['sealed.json']))
    bookings = h.c.bookings(bank)
    records = []
    for i, depth, poses, k, motion, _, _ in h.c.series(root, bank):
        if str(i) not in cases:
            continue
        fold = cases[str(i)]['fold']
        windows, _ = bookings[i][str(fold)]
        file = f'pred{i}.npz'
        tables = {}
        with np.load(io.BytesIO(checked((sealed/file).read_bytes(), pins[file]))) as fields:
            for s, source in SOURCES.items():
                tables[s] = []
                for seed in SEEDS:
                    base = f'{fold}_{seed}_{source}'
                    nodes, (mass, vote) = fields[base], fields[base+'_mass']
                    tables[s].append((nodes, mass*vote, proximity(nodes, poses[0, :3, :3], motion)))
        for width in (40, 8):
            for arm in ARMS:
                key = f'{i}/{width}/{arm}'
                memory = h.SpatialMemoryV4()
                previous = frame = hint = None
                steps = []
                for t in range(1, 18):
                    core = windows['core'][t-1] if width == 40 else []
                    cols, target = purchase(arm, key, t, core, previous, tables,
                                            k, poses[t], poses[0], hint)
                    require(len(set(cols)) == len(cols) == width, 'bill')
                    if width == 40 and arm.endswith('_raw'):
                        require(cols == windows['multi_'+SOURCES[arm[0]]][t-1][:40], 'C35')
                    z = depth[t][:, cols]
                    frame, hint, decision, arrivals, _ = h.observe(
                        memory, key, t, z, cols, poses[t], k, poses[0, :3, 3], motion, frame)
                    js = tuple(j for j in range(t+4, 25)
                               if frame[0][j]+.01+.1*(j-t)/24 < .199)
                    require((decision.action == 'WARN') == bool(arrivals), 'consistency')
                    steps.append(dict(cols=cols, target=target, support=js, closed=arrivals,
                                      digest=hashlib.sha256(z.tobytes()).hexdigest()))
                    previous = Support(key, t, js)
                records.append(dict(i=i, width=width, arm=arm, steps=steps))
        print('sealed orders', i, flush=True)
    require(len(records) == len(ARMS)*2*16, 'incomplete')
    write(out/'orders.json', records)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))

