"""E2. Check existing V3 sources at a single fixed regional nomination."""
from pathlib import Path
import sys
import numpy as np
from wms.safemove import require
from .region import region, registration, HEADS, SOURCE, digest, dump, check
from .pair_score import data, compare


def properties(tick, pixel, ids, truth):
    mixed = cap = 0
    for k in np.unique(ids):
        j = np.flatnonzero(ids == k)
        mixed += int(truth[j].any() and not truth[j].all())
        cap |= int(truth[j[np.lexsort((pixel[j], tick[j]))[0]]])
    return mixed, cap


def main(out, src, pin, prep, base, source):
    info = check(src, pin)
    views, _, scenes = registration(prep, base, source)
    names = info['methods']
    selected = np.zeros((90, len(names)), bool)
    tied = np.zeros_like(selected)
    upper = np.zeros_like(selected)
    lower = np.zeros_like(selected)
    census = []
    for i, (_, _, v) in enumerate(views):
        record = data(src, info, str(231+i))
        pool = np.flatnonzero(v['inside'] & v['hit'][v['actions'].any(1)].any(0))
        tick, pixel = v['tick'][pool], v['pixel'][pool]
        ids = region(tick, pixel)[2]
        truth = v['deeper'][pool]
        require(np.array_equal(pool, record['pool']) and np.array_equal(ids, record['ids']),
                'E2 source roster')
        mixed, cap = properties(tick, pixel, ids, truth)
        census.append((len(pool), truth.sum(), len(np.unique(ids)), mixed, cap))
        for j, k in enumerate(names):
            idx = record['selected'][j]
            if not len(pool):
                require(idx == -1, 'E2 empty selection')
                continue
            scores = record[k]
            rank = np.lexsort((pixel, tick, -scores))
            require(idx == pool[rank[0]], 'E2 choice')
            top = scores == scores.max()
            tied[i, j] = top.sum() > 1
            selected[i, j] = v['deeper'][idx]
            upper[i, j] = truth[top].any()
            lower[i, j] = truth[top].all()
    counts = np.array(census, dtype=int)
    size, pos, _, _, _ = counts.T
    eligible = size > 0
    require((eligible.sum(), (size > 1).sum(), (pos > 0).sum(), pos.sum()) == (50, 41, 8, 24),
            'E1 population')
    prob = pos[eligible]/size[eligible]
    result = {}
    for j, k in enumerate(names):
        hit = selected[:, j]
        result[k] = dict(selected=int(hit.sum()), multi=int((hit & (size > 1)).sum()),
                         tied=int(tied[:, j].sum()), best_tie=int(upper[:, j].sum()),
                         worst_tie=int(lower[:, j].sum()), scene_count=len(np.unique(scenes[hit])))
    with (out/'private.npz').open('xb') as f:
        np.savez_compressed(f, counts=counts, hit=selected, tied=tied, best=upper, worst=lower, scenes=scenes)
    x = selected[..., None].astype(int)
    s = dict(totals=counts.sum(0).tolist(), random=float(prob.sum()), methods=result,
             panels=compare(x, names, scenes),
             contrasts={k: compare(x[:, [names.index(k)]]-x, names, scenes) for k in HEADS})
    dump(out/'done.json', dict(parent=pin, source=SOURCE, summary=dump(out/'summary.json', s),
                               private=digest(out/'private.npz')))


if __name__ == '__main__':
    out, src, pin, *folders = sys.argv[1:]
    main(Path(out), Path(src), pin, *map(Path, folders))
