"""C1 management scoring after sealing. No execution policy or future sensor data."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from .core import require

METHODS = ('fixed', 'zero', 'recent', 'geometry')


def revisit(r, nomination, depth):
    from experiments.E4_68M_relations import reply_plan, reply_update
    if nomination is None:
        return []
    now = np.array(nomination['point'])
    offset = np.array(nomination['offset'])
    basis = np.linalg.qr(r['basis'])[0]
    result = []
    for tick in (33, 30, 27):
        ratio = (36-tick)/12.
        past = now+ratio*offset[0]+(1-ratio)*offset[1]
        at_arrival = 2*now-past-((48-tick)/24.)*r['action']
        xy = at_arrival @ basis
        dz = max(np.linalg.norm(at_arrival-xy @ basis.T)-.30, 0.)
        dist = np.hypot(np.linalg.norm(xy), dz)
        raw = (np.linalg.inv(r['pose'][tick]) @ np.r_[past, 1.])[:3]
        address = reply_plan.corners(raw, r['k'], 1)
        record = dict(frame=tick, predicted_z=float(raw[2]), sweep_inside=bool(dist < .199),
                      distance=float(dist), pixels=[], state='outside')
        if address is not None:
            actual = depth[tick, address[:, 0], address[:, 1]]
            code = int(reply_update.responses(actual[None], raw[None, 2])[0])
            record.update(pixels=address.tolist(), measured=actual.tolist(),
                          state=['missing','mixed','closer','consistent','farther'][code])
        result.append(record)
    return result


def cost(history):
    return len({(r['frame'], y, x) for r in history for y, x in r['pixels']
                if (y % 12, x % 12) != (6, 6)})


def summary(rows, key):
    c = Counter()
    pairs = dict(action=((0,1), (2,3)), history=((0,2), (1,3)))
    require(len(rows) % 4 == 0, 'incomplete group')
    for pos in range(0, len(rows), 4):
        group = rows[pos:pos+4]
        require(len({r['group'] for r in group}) == 1 and
                [(r['history'],r['action']) for r in group] == [(0,0),(0,1),(1,0),(1,1)], 'cells')
        target = [r['truth'] == 'BLOCK' for r in group]
        scores = [r[key] for r in group]
        correct = []
        for s, y in zip(scores, target, strict=True):
            if s is None:
                c['missing'] += 1
                continue
            require(0 <= s <= 1, 'score range')
            alert = s >= .5
            c['tp' if alert and y else 'fp' if alert else 'fn' if y else 'tn'] += 1
            correct.append(alert == y)
        c['complete'] += int(len(correct) == 4)
        c['all_correct'] += int(len(correct) == 4 and all(correct))
        for axis, indexes in pairs.items():
            both = []
            for a,b in indexes:
                require(target[a] != target[b], 'non-reversing pair')
                if scores[a] is None or scores[b] is None:
                    c[axis+'_na'] += 1
                    continue
                diff = (scores[a]-scores[b])*(1 if target[a] else -1)
                c[axis+('_right' if diff>0 else '_wrong' if diff<0 else '_tie')] += 1
                both.append(diff>0)
            c[axis+'_both'] += int(len(both) == 2 and all(both))
    return dict(c)


def main(prev, prediction, out):
    sealed = json.loads((prediction/'sealed.json').read_bytes())
    keys = json.loads((prev/'manager/keys.json').read_bytes())
    require(len(keys) == len(sealed) == 40, 'census')
    folds = [[] for _ in range(4)]
    equal = Counter()
    for i, (key, predictions) in enumerate(zip(keys, sealed, strict=True)):
        with np.load(prev/'requests'/f'{i:03}.npz') as data:
            r = dict(data)
        depth = np.load(prev/'manager'/('%03d.npy' % key['sensor']), mmap_mode='r')
        rotated = bool(np.max(np.abs(r['pose'][24:]-np.eye(4)))>1e-8)
        if i%4 == 0:
            with np.load(prev/'requests'/f'{i+2:03}.npz') as other:
                for label, ix in [('fixed', [36,42,48]), ('motion',slice(24,49)), ('last', [-1])]:
                    equal[label] += int(np.array_equal(other['z'][ix],r['z'][ix]))
        for f, rec in enumerate(predictions):
            require(f == rec['fold'], 'fold')
            reply = revisit(r, rec['nomination'], depth)
            require(cost(reply) <= 12, 'extra budget')
            folds[f].append(dict(**key, **rec, rotated=rotated, reply=reply, reads=cost(reply),
                                 decision=None, execution=None))
    groups = {}
    for f, rows in enumerate(folds):
        require(len(rows) == 40, 'incomplete')
        for tag, pick in [('all',lambda r:True), ('native',lambda r:not r['rotated']),
                          ('registered',lambda r:r['rotated']), ('common',lambda r:
                          all(r[k] is not None for k in METHODS))]:
            subset = [r for r in rows if pick(r)]
            stats = {k:summary(subset,k) for k in METHODS}
            replies = [v for r in subset for v in r['reply']]
            stats['review'] = dict(requests=sum(bool(r['reply']) for r in subset),
                                   replies=dict(Counter(v['state'] for v in replies)),
                                   inside=dict(Counter(v['state'] for v in replies if v['sweep_inside'])),
                                   reads=sum(r['reads'] for r in subset))
            groups.setdefault(tag, []).append(stats)
    for filename, blob in [('cases', folds), ('aggregate', dict(same_depth=dict(equal), groups=groups))]:
        with (out/(filename+'.json')).open('x') as file:
            json.dump(blob, file, sort_keys=True, allow_nan=False, indent=2)
    print('scored',len(keys),'requests')


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
