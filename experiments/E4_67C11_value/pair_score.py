"""B5. Score the sealed nominations and locked velocity challenges."""
from pathlib import Path
import sys

import numpy as np
from wms.safemove import require
from .intake import digest, dump
from .panels import check, registration, evaluation, b2, SOURCE, AUDIT, VALUE
from .paired_check import STATIC, BUDGET
from .screen import support

END = 'a258c07f1822b78b47d778b3993d324008ae8ee306cc2b99652c3354a524f3c1'


def compare(v, names, scenes):
    rows = np.stack([v[scenes == s].mean((0, 2)) for s in np.unique(scenes)])
    result = {}
    for j, name in enumerate(names):
        col = rows[:, j]
        leave = (col.sum()-col)/(len(rows)-1)
        result[name] = dict(mean=float(col.mean()), leave=[float(leave.min()), float(leave.max())],
                            plus=int((col > 0).sum()), minus=int((col < 0).sum()))
    return result


def direction(m):
    lock, available, pos = (m[k] for k in ('locked', 'available', 'accepted'))
    require(not (pos & ~available).any() and not lock[..., STATIC].any(), 'invalid direction')
    pair = available & available[..., ::-1]
    neg = pos[..., ::-1]
    forward = lock & pair & pos & ~neg
    reverse = lock & pair & ~pos & neg
    fields = dict(locked=lock, symmetric=lock & lock[..., ::-1], missing=lock & ~pair,
                  positive_available=lock & available, negative_available=lock & available[..., ::-1],
                  positive=lock & pos, negative=lock & neg, only_forward=forward, only_reverse=reverse,
                  both=lock & pair & pos & neg, neither=lock & pair & ~pos & ~neg)
    return fields, (forward.astype(int)-reverse).sum(-1)


def data(folder, done, key):
    file = folder/(key+'.npz')
    require(digest(file) == done['records'][key], 'B5 record')
    with np.load(file, allow_pickle=False) as f:
        return dict(f)


def read(ends, mid, pin, views):
    info = check(ends, END)
    test = check(mid, pin)
    names = info['order']
    require(test['endpoint'] == END and names == test['order'] and len(set(names)) == 22,
            'B5 receipt')
    stack = []
    for i, (_, _, v) in enumerate(views):
        key = f'{231+i:03d}'
        a, m = data(ends, info, key), data(mid, test, key)
        require(np.array_equal(a['actions'], v['actions']) and
                (a['reads'] <= BUDGET).all() and (m['reads'] <= 64).all(), 'B5 identity')
        deep = a['deeper']
        expected = deep[..., None] & a['matched']
        require(np.array_equal(m['locked'], expected) and
                not (a['both'] & ~(a['first'] & a['matched'][:, None])).any(), 'B5 order')
        d = {k: a[k] for k in ('valid', 'visible', 'observed', 'deeper', 'anchor_depth', 'reads')}
        d.update(mids=m['reads'], centre=a['available'][..., STATIC] &
                 (a['depth'][..., STATIC] > a['z'][..., STATIC]+.16))
        fields, delta = direction(m)
        d.update(delta=delta, **fields)
        d['static'] = (a['first'][..., STATIC] & deep[:, None]).any(-1)
        moving = a['both'] & m['locked'][:, None]
        d['dynamic'] = moving.any((-1, -2))
        d['through'] = (moving & m['accepted'][:, None]).any((-1, -2))
        stack.append(d)
    return names, {k: np.stack([x[k] for x in stack]) for k in stack[0]}


def main(out, prep, base, source, audit, value, ends, mid, pin):
    views, groups, scenes = registration(prep, base, source)
    keys, d = read(ends, mid, pin, views)
    with (out/'blind.npz').open('xb') as f:
        np.savez_compressed(f, **d, order=np.array(keys))
    signed = digest(out/'blind.npz')
    strata = evaluation(audit, views)[0]
    now = b2(value, ['current'])['current']
    lengths = np.linalg.norm(np.stack([v['actions'] for _, _, v in views]), axis=-1)
    y = np.where(strata == 'BLOCK', 1, np.where(strata == 'FREE', 0, -1))
    summary = {}
    for j, name in enumerate(keys):
        t = {k: v[:, j] for k, v in d.items()}
        z, ok = t['anchor_depth'], t['valid']
        title = ('static', 'dynamic', 'through')
        stats = dict(total={k: int(x.sum()) for k, x in t.items() if k not in ('anchor_depth', *title)},
                     histories=int(t['deeper'].any(1).sum()),
                     eligible_histories=int(t['observed'].any(1).sum()),
                     directions_observed=int(t['locked'].any((1, 2)).sum()),
                     directions_supported=int(t['positive'].any((1, 2)).sum()),
                     distance={}, actions={})
        for label, mask in [('near', ok & (z < 1)), ('middle', (z >= 1) & (z < 2)), ('far', z >= 2)]:
            stats['distance'][label] = {k: int((t[k] & mask).sum())
                                        for k in ('valid', 'observed', 'deeper', 'centre')}
        for k in title:
            event = t[k]
            stats['actions'][k] = dict(by_label={kind: int(event[strata == kind].sum())
                                                   for kind in np.unique(strata)},
                                       coverage=support(event[..., None], y, now, groups, scenes, lengths))
        summary[name] = stats
    primary = d['deeper'].astype(int)
    result = dict(methods=summary, primary=compare(primary, keys, scenes),
                  delta={k: compare(primary[:, [keys.index(k)]]-primary, keys, scenes)
                         for k in ('H_1051', 'H_2027')},
                  direction_per_nomination=compare(d['delta'], keys, scenes))
    dump(out/'done.json', dict(blind=signed, endpoint=END, mid=pin, source=SOURCE, value=VALUE, audit=AUDIT,
                               summary=dump(out/'summary.json', result)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:-1]), sys.argv[-1])
