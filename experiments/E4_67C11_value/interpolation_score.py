"""B7. Direction, paired time evidence, and action coverage are separate endpoints."""
from pathlib import Path
import sys
import numpy as np
from wms.safemove import require
from .intake import digest, dump
from .background_score import B5, EVAL, HEADS, BRIDGE, check, _npz, compare
from .pair_score import data
from .screen import support
from experiments.E4_67C9_motion.metrics import LENGTH


def direction(locked, available, accepted):
    require(not (accepted & ~available).any() and not (available & ~locked[..., None]).any(),
            'invalid direction')
    valid = available.all(-1)
    n = accepted.sum(-1)
    only = valid & (n == 1)
    d = dict(locked=locked, comparable=valid, missing=locked & ~valid,
             none=valid & (n == 0), multiple=valid & (n >= 2))
    for j, tag in enumerate(('positive', 'reverse', 'stationary')):
        d['available_'+tag] = available[..., j]
        d[tag] = accepted[..., j]
        d['only_'+tag] = only & accepted[..., j]
    return d


def binary_only(y):
    return np.where(y == 2, -1, y)


def contrast(x, j):
    # Slice speed first. A separated integer and list would move method to axis zero.
    return x[..., 0][:, [j]] - x[..., 0]


def collect(run, info, actions):
    rows = []
    for j in range(90):
        d = data(run, info, str(231+j))
        require(np.array_equal(d['actions'], actions[j]) and (d['reads'] <= 144).all()
                and not (d['both'] & ~d['locked'][:, None]).any(), 'B7 alignment')
        keys = ('deeper', 'reads', 'pair_valid', 'zero_speed', 'quant_same', 'height_gap', 'early_same')
        r = {k: d[k] for k in keys}
        fields = direction(d['locked'], d['available'], d['accepted'])
        r.update(fields)
        r['delta'] = fields['only_positive'].astype(int)-fields['only_reverse']
        r['same_locked'] = d['early_same'] & d['locked']
        r['pair'] = d['both'].any(2)
        for name in ('positive', 'only_positive'):
            r['pair_'+name] = (d['both'] & fields[name][:, None]).any(2)
        rows.append(r)
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def main(out, run, pin, d3, evaluation, b5):
    info = check(run, pin)
    methods = info['order']
    ref = check(d3, BRIDGE)
    require(info['d3'] == BRIDGE and digest(d3/'scores.npz') == ref['scores']
            and len(set(methods)) == 26, 'B7 sources')
    roster = _npz(d3/'roster.npz', ref['roster'], ('groups', 'donors', 'scenes', 'actions'))
    scenes, groups, a = (roster[k] for k in ('scenes', 'groups', 'actions'))
    q = collect(run, info, a)
    require(digest(b5/'blind.npz') == check(b5, B5)['blind'], 'B5 observations')
    with np.load(b5/'blind.npz', allow_pickle=False) as f:
        for name in set(methods) & set(f['order'].tolist()):
            require(np.array_equal(q['deeper'][:, methods.index(name)],
                                   f['deeper'][:, f['order'].tolist().index(name)]), 'B5 static test')
    with (out/'blind.npz').open('xb') as f:
        np.savez_compressed(f, **q, order=np.array(methods))
    with np.load(d3/'scores.npz', allow_pickle=False) as f:
        g = f['G']
    r = _npz(evaluation/'evaluation.npz', check(evaluation, EVAL)['private'], ('ix', 'y', 'gate', 'scene'))
    y = np.empty_like(g, dtype=int)
    y.ravel()[r['ix']] = np.where(r['gate'] & (LENGTH > 0), r['y'], -1)
    require(((y == 1) & (g < 0)).sum() == 171 and (y == 2).sum() == 11, 'G census')
    measures = {}
    for index, name in enumerate(methods):
        rows = {k: v[:, index] for k, v in q.items()}
        valid = rows['pair_valid']
        rec = {k: int(x.sum()) for k, x in rows.items() if x.ndim < 3 and k != 'height_gap'}
        rec['gap_sum'] = float(rows['height_gap'][valid].sum())
        for j, speed in enumerate(('continuous', 'grid')):
            arm = {k: x[..., j] for k, x in rows.items() if x.ndim == 3}
            effects = {}
            for k in ('pair', 'pair_positive', 'pair_only_positive'):
                event = arm[k]
                detail = support(event[..., None], binary_only(y), g, groups, scenes,
                                 np.linalg.norm(a, axis=-1))
                detail['contact'] = int(event[y == 2].sum())
                raw = event.ravel()[r['ix']]
                detail['nav'] = int(raw[~r['gate']].sum())
                detail['stop'] = int(raw[..., LENGTH == 0].sum())
                effects[k] = detail
            rec[speed] = dict(counts={k: int(x.sum()) for k, x in arm.items()}, actions=effects,
                              histories=int(arm['only_positive'].any(1).sum()))
        measures[name] = rec
    x = q['delta']
    report = dict(methods=measures, continuous=compare(x[..., 0], methods, scenes),
                  grid=compare(x[..., 1], methods, scenes),
                  difference=compare(x[..., 0]-x[..., 1], methods, scenes),
                  owner={k: compare(contrast(x, methods.index(k)), methods, scenes)
                         for k in HEADS})
    dump(out/'done.json', dict(parent=pin, d3=BRIDGE, eval=EVAL, b5=B5,
                               summary=dump(out/'summary.json', report), blind=digest(out/'blind.npz')))


if __name__ == '__main__':
    out, run, pin, *parents = sys.argv[1:]
    main(Path(out), Path(run), pin, *map(Path, parents))
