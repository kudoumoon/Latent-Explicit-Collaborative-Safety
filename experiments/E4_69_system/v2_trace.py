"""Post-hoc agency check. Issued queries use only fixed scores, intrinsics and pose."""
from pathlib import Path
import io
import json
import sys

import numpy as np

from . import corridor, strips
from .v2_sources import project
from .window import checked, require, write

PAIRS = {'HH': ('hy', 'hy'), 'GG': ('geometry', 'geometry'),
         'HG': ('hy', 'geometry'), 'GH': ('geometry', 'hy')}


def orders(fields, fold, k, camera, windows):
    result, origins = {}, {}
    for name, (motion, vote) in PAIRS.items():
        cols, funded = [], []
        for t, core in enumerate(windows['core'], 1):
            sensor = np.linalg.solve(camera[t], camera[0])
            p = project(fields, fold, t, k, sensor, core, motion=motion, vote=vote)
            cols.append(list(p.core + p.proposed + p.fill))
            funded.append(len(p.proposed))
        if name in ('HH', 'GG'):
            require(cols == windows['multi_' + motion], 'C35 columns')
        result[name], origins[name] = cols, funded
    for name in ('spread', 'multi_hy_static', 'multi_hy_novote', 'multi_shifted'):
        result[name] = windows[name]
    return result, origins


def witness(zs, note, plan, funded):
    first, second, audit = set(), set(), []
    for p in note['witness']:
        t, x, y = (int(p[k]) for k in ('t', 'x', 'y'))
        if t not in strips.TICKS or x not in plan[t-1]:
            continue
        require(abs(zs[t, y, x] - float(p['depth'])) <= 1e-6 and zs[t, y, x] > 0, 'return')
        j = plan[t-1].index(x)
        (first if j < 32 else second).add(t)
        source = ('core' if j < 32 else 'control' if funded is None else
                  'mass' if j-32 < funded[t-1] else 'fill')
        audit.append([t, x, source])
    return dict(hits=audit, timely=strips.outcome(first, second, note['issue'])['timely'])


def run(out, pred, bank, root):
    manifest = json.loads((pred / 'sealed.json').read_bytes())
    bookings = corridor.bookings(bank)
    rows = []
    for i, zs, camera, k, motion, _, note in corridor.series(root, bank):
        if str(i) not in manifest:
            continue
        ref = manifest[str(i)]
        fold = ref['fold']
        windows, _ = bookings[i][str(fold)]
        payload = checked((pred / f'pred{i}.npz').read_bytes(), ref['sha256'])
        with np.load(io.BytesIO(payload)) as data:
            plans, funded = orders(dict(data), fold, k, camera, windows)
        detail = {}
        for row in corridor.routes(zs, camera, k, motion, plans):
            if row['v'] != .1 or row['e'] != .01:
                continue
            name = row['arm']
            corridor.score(row, note)
            first = row['hits'][0] if row['hits'] else None
            detail[name] = dict(physical_tick=first['t'] if first else None,
                                physical_timely=row['timely'], paid=row['paid'],
                                positive_extra=sum(funded[name]) if name in funded else None,
                                **witness(zs, note, plans[name], funded.get(name)))
        require(detail.keys() == plans.keys(), 'complete plans')
        rows.append(dict(i=i, truth=note['label'], detail=detail))
        print('verified', i, flush=True)
    require(len(rows) == len(manifest) == 16, 'panel')
    write(out / 'trace.json', rows)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
