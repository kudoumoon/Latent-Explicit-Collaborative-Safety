"""Recount native outcomes and provenance availability. No predictor inputs or outputs."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C2_local.run import check, read, sha
from experiments.E4_67C2_local.geometry import bank_check

PANEL = 'd6243e437a68363c1dce1835c0a61fd58dc131aaf6343f12e0f2f54d381eac9e'
PAIRS = 'fdc29916903938a7d3c0986ae9b80d19916eaababbf7de406b9fb49207c430ec'
MIRRORS = [(j, j+14) for j in range(6, 20)]
LABELS = ('FREE', 'BLOCK', 'CONTACT', 'STOP')


def sources(x, y, u, v):
    check((u >= 0).all() and (v >= 0).all() and (u <= x).all() and (v <= y).all()
          and np.array_equal(x-u, y-v), 'mirror intersection')
    return dict(both=bool(x.any() and y.any()), own_pixel=bool(u.any() and v.any()),
                own_block=bool(((x > 0) & (y == 0)).any() and ((y > 0) & (x == 0)).any()),
                common_block=bool(((x > 0) & (y > 0)).any()), common_pixel=bool((x > u).any()))


def quartet(a, b, labels, count, different):
    """History order is free, action order is fixed to affected and control."""
    switch = [i for i in range(2) if labels[i, a] == 'BLOCK' and
              labels[1-i, a] == 'FREE' and (labels[:, b] == 'FREE').all()]
    if not switch:
        return dict(eligible=False, supported=False, localized=False)
    i, = switch
    pts = count[i, a] > 0
    aligned = pts & (count[1-i, a] == 0) & (count[:, b] == 0).all(0) & different
    return dict(eligible=True, supported=bool(pts.any()), localized=bool(aligned.any()))


def tally(rows):
    return dict(n=len(rows), groups=len({r['group'] for r in rows}),
                histories=len({r['unit'] for r in rows}))


def subset(rows, **tests):
    return [r for r in rows if all(r[k] == v for k, v in tests.items())]


def summarize(actions, mirrors, f1):
    result = {}
    for key in LABELS:
        rows = subset(actions, label=key)
        result[key] = dict(tally(rows), supported=tally(subset(rows, supported=True)))
    for a in LABELS[:3]:
        for b in LABELS[:3]:
            if a > b:
                continue
            key = a+'_'+b
            rows = subset(mirrors, labels=key)
            result[key] = dict(tally(rows), **{k: tally(subset(rows, **{k: True}))
                                  for k in ('both', 'own_pixel', 'own_block', 'common_block',
                                            'common_pixel', 'any_support')},
                               competing=tally(subset(rows, own_block=True, common_block=True)))
    for key in ('mirror', 'original'):
        rows = subset(f1, kind=key)
        table = dict(tally(rows), **{k: tally(subset(rows, **{k: True}))
                                     for k in ('eligible', 'supported', 'localized')})
        for cell in (table, table['eligible'], table['supported'], table['localized']):
            cell['history_pairs'] = cell.pop('histories')
        result['F1_'+key] = table
    return result


def main(out, geom, aligned):
    check(sha(geom/'index.json') == PANEL and sha(aligned/'pairs.json') == PAIRS, 'archive')
    gi = json.loads((geom/'index.json').read_bytes())
    pairs = json.loads((aligned/'pairs.json').read_bytes())
    check(len(gi) == len({r['source'] for r in gi.values()}) == 51 and len(pairs) == 8, 'inputs')
    data, result = {}, {}
    groups = set()
    for split, n, size in [('train', 28, 14), ('dev', 23, 11)]:
        actions, mirrors, f1 = [], [], []
        keys = [k for k in gi if gi[k]['split'] == split]
        gs = {gi[k]['group'] for k in keys}
        check(len(keys) == n and len(gs) == size and not groups & gs, 'split')
        groups |= gs
        for i in keys:
            g = gi[i]
            obs = read(geom, i+'.npz', g['sha'])
            raw = read(geom, i+'.eval.npz', g['evaluation'])
            bank_check(obs['moves'])
            labels, count, unique = raw['labels'], raw['count'], raw['unique']
            check(count.shape == (34, 390*len(obs['poses'])) and unique.shape == (28, count.shape[1])
                  and labels.shape == (34,) and labels[1] == 'FREE' and not count[1].any()
                  and set(labels) <= set(LABELS[:3]) and (count >= 0).all(), 'integrity')
            data[i] = obs, raw
            base = dict(group=g['group'], unit=i)
            for j in range(34):
                actions.append(dict(base, action=j, label='STOP' if j == 1 else str(labels[j]),
                                    supported=bool(count[j].any())))
            for a, b in MIRRORS:
                s = sources(count[a], count[b], unique[a-6], unique[b-6])
                mirrors.append(dict(base, a=a, b=b, labels='_'.join(sorted((labels[a], labels[b]))),
                                    any_support=bool(count[a].any() or count[b].any()), **s))
        for k, pair in enumerate(pairs):
            if pair['split'] != split:
                continue
            i, j = [f'{a:03d}' for a in pair['indices']]
            check(i in keys and j in keys and gi[i]['group'] == gi[j]['group'] and
                  pair['suffix'] >= 13 and not pair['diff']['camera_cv'] and not pair['diff']['t_s'],
                  'pair scope')
            (u, x), (v, y) = data[i], data[j]
            check(int(x['f1']) == int(y['f1']) == k and
                  all(np.allclose(u[t], v[t], atol=1e-6, rtol=0) for t in ('poses', 'moves', 'K')),
                  'registered movements')
            labels, count = [np.stack([x[z], y[z]]) for z in ('labels', 'count')]
            check(set(labels[:, 0]) == {'BLOCK', 'FREE'}, 'F1 command')
            frames = np.arange(4, pair['frames']-13, 4)
            different = np.repeat(np.isin(frames, pair['diff']['depth_m']), 390)
            check(len(different) == count.shape[-1], 'ticks')
            for a, b in MIRRORS + [(0, 13), (0, 27)]:
                q = quartet(a, b, labels, count, different)
                if a != 0 and not q['eligible']:
                    q = quartet(b, a, labels, count, different)
                f1.append(dict(group=gi[i]['group'], unit=k, a=a, b=b,
                               kind='mirror' if a else 'original', **q))
        check(len(f1) == 4*16, 'pair accounting')
        result[split] = summarize(actions, mirrors, f1)
        with (out/(split+'.json')).open('x') as f:
            json.dump(dict(actions=actions, mirrors=mirrors, f1=f1), f)
    d = result['dev']
    check(d['BLOCK']['n'] == 139 and d['BLOCK']['supported']['n'] == 105 and
          d['BLOCK_FREE']['n'] == 55, 'C2 replay')
    (out/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    print('C2 archived totals matched. No fitted models.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
