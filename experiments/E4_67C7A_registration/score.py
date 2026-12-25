"""Read labels only after a successful, hash-bound prediction task."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C7A_registration.predict import ARMS, C4, ROLLS, USE, check, read, sha
from experiments.E4_67C4A_audit.run import MIRRORS, PANEL
from experiments.E4_67C6_readout.metrics import prob

C6 = '14dfeb08efee3b5bc8e88b6675cfeb58ac4813786bbd68a5775491ce4d6c9382'


def own(s, a, b, top):
    x, y = s[a] & ~s[b], s[b] & ~s[a]
    return x[top[:, a]] & y[top[:, b]], x.any() and y.any(), (s[a] & s[b]).any()


def measure(histories, names):
    result = defaultdict(list)
    by_f1 = defaultdict(dict)
    for r in histories:
        def add(key, j, value):
            result[key].append((r['group'], r['unit'], int(j), np.asarray(value, dtype=float)))
        z, pos = r['scores'], r['positions']
        y, support = r['labels'], r['support']
        check(z.shape == pos.shape == (len(names), 34) and (pos[:, 1] == -1).all()
              and np.isnan(z[:, 1]).all() and np.isfinite(z[:, USE]).all()
              and (pos[:, USE] >= 0).all() and (pos[:, USE] < support.shape[1]).all(), 'shape')
        for j in np.flatnonzero(USE):
            block = y[j] == 'BLOCK'
            alarm = z[:, j] >= 0
            subset = 'original_' if j == 0 else 'other_'
            for prefix in ('', subset):
                add(prefix+'brier', j, (prob(z[:, j])-block)**2)
                add(prefix+y[j], j, alarm)
            if block:
                hit = support[j, pos[:, j]]
                add('top', j, hit)
                add('supported' if support[j].any() else 'unsupported', j, hit)
        for a, b in MIRRORS:
            if {y[a], y[b]} == {'BLOCK', 'FREE'}:
                if y[b] == 'BLOCK':
                    a, b = b, a
                gap = z[:, a]-z[:, b]
                add('margin', a, gap)
                add('rank', a, (gap > 0)+.5*(gap == 0))
            if y[a] == y[b] == 'BLOCK':
                correct, eligible, shared = own(support, a, b, pos)
                add('all_dual', a, correct)
                if eligible:
                    add('exclusive', a, correct)
                    add('both_hit', a, support[a, pos[:, a]] & support[b, pos[:, b]])
                    if shared:
                        add('competing', a, correct)
        if r['pair'] >= 0:
            f = by_f1[r['pair']]
            check(y[0] not in f, 'duplicate F1')
            f[y[0]] = r
    for k, f in sorted(by_f1.items()):
        r, t = f['BLOCK'], f['FREE']
        check(r['group'] == t['group'], 'pair group')
        gap = r['scores'][:, 0]-t['scores'][:, 0]
        result['history'].append((r['group'], r['unit'], k, (gap > 0)+.5*(gap == 0)))
    expected = dict(brier=759, rank=55, top=139, supported=105, unsupported=34, BLOCK=139,
                    FREE=617, CONTACT=3, original_brier=23, other_brier=736, history=4,
                    all_dual=37, exclusive=23, competing=5)
    check(all(len(result[k]) == n for k, n in expected.items()), 'scope')
    return result


def summarize(values, groups, names):
    check(len(names) == len(set(names)) == values.shape[1], 'name list')
    columns = dict(zip(names, values.T, strict=True))
    for arm in ARMS:
        for suffix, lo, hi in [('avg', 1, 13), ('near', 1, 3), ('far', 4, 13)]:
            series = [columns[arm+'/'+m] for i, m in enumerate(ROLLS, 1)
                      if lo <= min(i, 26-i) <= hi]
            columns[arm+'/'+suffix] = np.mean(series, axis=0)
    x = np.stack(list(columns.values()), axis=1)
    check(np.isfinite(x).all(), 'finite outcomes')
    ids = np.unique(groups)
    by_group = np.stack([x[groups == g].mean(axis=0) for g in ids])
    table = {}
    for j, m in enumerate(columns):
        u = by_group[:, j]
        entry = dict(total=float(x[:, j].sum()), micro=float(x[:, j].mean()), macro=float(u.mean()))
        for arm in ARMS:
            if m == 'geometry' or m.startswith(arm+'/'):
                delta = by_group[:, names.index(arm+'/full')]-u
                leave = None
                if len(ids) > 1:
                    v = (delta.sum()-delta)/(len(ids)-1)
                    leave = [float(v.min()), float(v.max())]
                entry[arm] = dict(delta=float(delta.mean()), up=int((delta > 0).sum()),
                                  down=int((delta < 0).sum()), leave=leave)
        table[m] = entry
    return dict(n=len(x), groups=len(ids), methods=table)


def main(out, geom, pred, prev, pin):
    check(sha(geom/'index.json') == PANEL and sha(prev/'summary.json') == C6 and
          sha(pred/'index.json') == pin and (pred/'exit').read_text().strip() == '0', 'pins')
    ix = json.loads((pred/'index.json').read_bytes())
    gi = json.loads((geom/'index.json').read_bytes())
    check(ix['c4'] == C4 and set(ix['files']) == {i for i, g in gi.items() if g['split'] == 'dev'},
          'prediction alignment')
    histories, names = [], None
    for i, digest in ix['files'].items():
        path = pred/(i+'.json')
        check(sha(path) == digest, 'seal')
        p = json.loads(path.read_bytes())
        if names is None:
            names = list(p)
        check(names == list(p) and len(names) == 69, 'methods')
        y = read(geom, i+'.eval.npz', gi[i]['evaluation'])
        histories.append(dict(unit=i, group=gi[i]['group'], pair=int(y['f1']),
                              labels=y['labels'], support=y['count'] > 0,
                              scores=np.array([r['logit'] for r in p.values()], dtype=float),
                              positions=np.array([r['top'] for r in p.values()])))
    result = measure(histories, names)
    stats = {}
    for k, rows in result.items():
        groups = np.array([r[0] for r in rows])
        values = np.stack([r[-1] for r in rows])
        stats[k] = summarize(values, groups, names)
        if k in ('rank', 'top', 'exclusive', 'history'):
            for a in ARMS:
                base, scalar = [names.index(a+'/'+v) for v in ('zero', 'scalar')]
                if k != 'history':
                    check(np.array_equal(values[:, base], values[:, scalar]), 'scalar invariance')
    ref = json.loads((prev/'summary.json').read_bytes())['metrics']
    for arm in ARMS:
        for suffix, old in [('full', arm), ('zero', arm+'_mean')]:
            for k in ('rank', 'brier'):
                for key in ('total', 'macro'):
                    v = stats[k]['methods'][arm+'/'+suffix][key]
                    np.testing.assert_allclose(v, ref[old][k][key], rtol=1e-11, atol=1e-11)
    check(stats['exclusive']['methods']['joint/full']['total'] == 12
          and stats['top']['methods']['joint/full']['total'] == 87, 'C4')
    with (out/'private.json').open('x') as f:
        json.dump(dict(names=names, rows={k: [[g, i, j, v.tolist()] for g, i, j, v in rows]
                                         for k, rows in result.items()}), f, allow_nan=False)
    with (out/'summary.json').open('x') as f:
        json.dump(dict(predictions=pin, c6=C6, stats=stats), f, allow_nan=False)
    print('C6 replay and score complete', len(names), len(histories))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:5]), sys.argv[5])
