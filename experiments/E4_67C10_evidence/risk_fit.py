"""C10-B trusted dispatch. Only train labels and train triad identities for loss."""
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from experiments.E4_67C9_motion.fit import ledger, load, supervise
from experiments.E4_67C9_motion.physical import verify_input
from experiments.E4_67C9_motion.prepare import save, sha
from wms.safemove import require
from wms.smb import Development
from .risk import SEEDS, METHODS, OBJECTIVES, STEPS, comparisons, design, fit


def inputs(prep, folders):
    registry = {}
    for part in ('A', 'B', 'R'):
        with (Path('docs/goal/E4_67C9')/part/'runs.csv').open() as f:
            registry.update({r['task']: r for r in csv.DictReader(f)})
    names = ('prep1', 'geo0a', 'geo1a', 'geo2a', 'ext1', 'rgb1')
    pins = {}
    for name, p in zip(names, (prep, *folders), strict=True):
        row = registry['c927'+name]
        pins[name] = sha(p/'done.json')
        require(row['exit'] == '0' and row['evidence'] == 'done.json'
                and pins[name] == row['evidence_sha256'], 'C9 upstream '+name)
    info = verify_input(prep)
    geo = load(ledger(folders[:3], info['geo']), exclude=('sites',))
    ext = load(ledger([folders[3]], info['vision']))
    pixel = ledger([folders[4]], info['vision'])
    keys = ('B_raw_local', 'B_motion_local', 'address')
    parts = {k: [] for k in keys}
    for i in sorted(pixel):
        with np.load(pixel[i], allow_pickle=False) as row:
            for k in keys:
                parts[k].append(row[k])
    rgb = {k: np.stack(v) for k, v in parts.items()}
    require(np.array_equal(ext['address'], rgb['address']), 'address mismatch')
    return info, pins, geo, ext, rgb


def supervision(root, prep, a):
    y = supervise(root, prep, a)
    mapping = json.loads((prep/'private.json').read_bytes())
    idx = {mapping[f'{i:03d}']['trial']: i for i in range(len(y))}
    triads = {}
    for item in Development(root, split='train').roster('counterfactual'):
        triads.setdefault(item['group'], []).append(idx[item['trial']])
    rows = np.array(list(triads.values()))
    require(rows.shape == (77, 3) and (y == 1).sum() == 481 and (y == 0).sum() == 7036
            and np.array_equal(a[rows[:, 0]], a[rows[:, 1]])
            and np.array_equal(a[rows[:, 0]], a[rows[:, 2]]), 'training census')
    return y, comparisons(y, rows, np.linalg.norm(a[:len(y)], axis=-1))


def main(root, prep, out, *folders):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t = time.monotonic()
    info, pins, geo, ext, rgb = inputs(prep, folders)
    y, edges = supervision(root, prep, geo['actions'])
    scores, fits, curves = {}, {}, {}
    for method, x, h, swap in design(geo, ext, rgb, len(y)):
        for obj in OBJECTIVES:
            for seed in SEEDS:
                name = f'{method}_{obj}_{seed}'
                forecast, curve, state = fit(x, h, swap, y, edges, seed, obj)
                for tag, pred in forecast.items():
                    require(pred.shape == (90, 34), 'prediction shape')
                    scores[method+tag+f'_{obj}_{seed}'] = pred
                curves[name] = curve
                fits.update({name+'_'+k: w for k, w in state.items()})
                print(name, round(time.monotonic()-t, 3), curve[-1].tolist(), flush=True)
    expected = {f'{m}_{o}_{s}' for m in METHODS for o in OBJECTIVES for s in SEEDS}
    require(set(curves) == expected and len(scores) == len(expected)+len(SEEDS)*len(OBJECTIVES),
            'incomplete fit')
    checks = {}
    for key, values in [('scores', scores), ('curves', curves), ('weights', fits)]:
        p = out/(key+'.npz')
        with p.open('xb') as f:
            np.savez(f, **values)
        checks[key] = sha(p)
    save(out/'done.json', dict(stage='C10B', source=info, inputs=pins, seeds=SEEDS, steps=STEPS,
                               supervised=int((y >= 0).sum()), pairs=len(edges.left),
                               rectangles=len(edges.a), **checks))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
