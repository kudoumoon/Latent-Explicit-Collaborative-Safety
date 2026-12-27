"""E2. Select one eligible V3 source by region without fine-depth lookup."""
import json
from pathlib import Path
import sys
import numpy as np

from wms.safemove import require
from .intake import dump, digest
from .panels import registration, check, SOURCE
from .v3_adapter import GRIDS
from .screen import shifted
from .pair_run import B4, B3, read_blind
from .background_replay import ranks, TRAIN, HEADS
from .ray_extract import _npz, CAL, PINS


def region(tick, pixel):
    require(((tick >= 0) & (tick < 48) & (pixel >= 0) & (pixel < 4800)).all(), 'old point index')
    u, du, v, dv = GRIDS[360, 624]
    y, x = np.divmod(pixel.astype(int), 80)
    row, col = v+dv*y, u+du*x
    require(not (row % 12 == 6).any(), 'grids must be distinct')
    return row, col, tick.astype(int)//4*1560 + (row//12)*52 + col//12


def order(tick, pixel, uv, inside, hit, move, rgb, maps):
    counts = hit[move].sum(0)
    pool = np.flatnonzero(inside & (counts > 0))
    t, p = tick[pool].astype(int), pixel[pool].astype(int)
    row, col, ids = region(t, p)
    xy = uv[pool].astype(int)
    u, v = xy.T
    require(((u >= 1) & (u < 623) & (v >= 1) & (v < 359)).all(), 'fine footprint')
    origin = np.array([35, 3])
    pitch = np.array([7, 6])
    index = np.clip(np.rint((xy-origin)/pitch), 0, [79, 59])
    distance = ((origin+index*pitch-xy)**2).sum(1)
    diff = abs(rgb[t, row, col].astype(np.int16)-rgb[-1, v, u].astype(np.int16)).sum(-1)
    scores = dict(earliest=-t, recent=t, share=counts[pool], sparse=-counts[pool],
                  grid_gap=distance, pixel_change=diff)
    scores.update({k: m[ids] for k, m in maps.items()})
    ranks = {}
    for k, z in scores.items():
        require(np.isfinite(z).all(), 'finite region score')
        j = np.lexsort((p, t, -z))
        ranks[k] = -1 if not len(j) else int(pool[j[0]])
    return ranks, pool, ids, scores


def main(out, prep, base, source, writer, screen, b6, pin):
    views, groups, _ = registration(prep, base, source)
    table = read_blind(writer, B4, screen)
    for k in HEADS:
        for step in (1, 2):
            table[k+f'_peer{step}'] = shifted(table[k], groups, step)
    simple = ranks(b6, pin)
    table.update({k: simple[k][TRAIN:] for k in ('raw', 'median')})
    meta = check(prep, PINS['prep1'])
    path = prep/'vision/index.json'
    require(digest(path) == meta['vision'], 'RGB ledger')
    ledger = json.loads(path.read_bytes())
    receipts = {}
    for i, (_, _, x) in enumerate(views):
        key = str(TRAIN+i)
        rgb = _npz(prep/'vision'/(key+'.npz'), ledger[key], (*CAL, 'rgb'))['rgb']
        inp = {k: x[k] for k in ('tick', 'pixel', 'uv', 'inside', 'hit')}
        maps = {k: v[i] for k, v in table.items()}
        move = x['actions'].any(1)
        choice, pool, ids, scores = order(**inp, move=move, rgb=rgb, maps=maps)
        rev = {k: v[::-1, ::-1] if k == 'hit' else v[::-1] for k, v in inp.items()}
        backward = order(**rev, move=move[::-1], rgb=rgb, maps=maps)[0]
        require(choice == {k: -1 if j == -1 else len(x['tick'])-1-j for k, j in backward.items()},
                'region reversal')
        file = out/(key+'.npz')
        with file.open('xb') as f:
            np.savez_compressed(f, pool=pool, ids=ids, selected=np.array([choice[k] for k in sorted(choice)]),
                                **scores)
        receipts[key] = digest(file)
    dump(out/'done.json', dict(methods=sorted(choice), records=receipts, b4=B4, source=SOURCE, b6=pin))


if __name__ == '__main__':
    *dirs, pin = sys.argv[1:]
    main(*map(Path, dirs), pin)
