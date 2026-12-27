"""No learned retrieval. Exact set coverage and counterexamples to a common address."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C9_motion.prepare import save, sha
from experiments.E4_67C9_motion.physical import verify_input
from experiments.E4_67C9_motion.score import dispatch
from experiments.E4_67C9_motion.metrics import LENGTH
from wms.safemove import require
from wms.smb import Development


def records(parts):
    rows = {}
    for p in parts:
        receipt = json.loads((p/'done.json').read_bytes())
        require(int((p/'exit').read_text()) == 0 and receipt['prep'] ==
                '22d22eb2f7431ffb2b7668d5cbb225a7991e3e2bbad5da12b17c5589cda4f4ca', 'part')
        for i in range(receipt['start'], receipt['stop']):
            key = f'{i:03d}'
            require(key not in rows, 'duplicate')
            rows[key] = (p, receipt['blind'][key], receipt['targets'][key])
    require(set(rows) == {f'{i:03d}' for i in range(321)}, 'coverage')
    return rows


def read(row, key, view):
    path = row[0]/view/(key+'.npz')
    require(sha(path) == row[{'blind': 1, 'targets': 2}[view]], view+' hash')
    with np.load(path, allow_pickle=False) as x:
        return dict(x)


def compare(a, b):
    require(a.shape == b.shape and a.ndim == 2, 'set pairs')
    x, y = a.any(1), b.any(1)
    share = (a & b).any(1)
    return dict(pairs=len(a), both_empty=int((~x & ~y).sum()), one_empty=int((x ^ y).sum()),
                both_separate=int((x & y & ~share).sum()), intersect=int(share.sum()))


def within(hit, actions):
    norm = np.linalg.norm(actions, axis=1)
    live = norm > 0
    same = np.isclose(norm[:, None], norm, atol=1e-6, rtol=1e-6)
    i, j = np.nonzero(np.triu(same & live[:, None] & live, 1))
    require(len(i) == 123 and live.sum() == 33 and not hit[~live].any(), 'scope')
    return compare(hit[i], hit[j])


def assess(raw, actions):
    y = {k: raw[k].reshape(34, -1) for k in ('count', 'inside', 'one', 'four', 'unknown')}
    hit = y['count'] > 0
    support = hit.any(1)
    best = int(hit.sum(0).max())
    visible = (y['inside'] > y['unknown']).any(1)
    masks = dict(support=support, inside=y['inside'].any(1), one=y['one'].any(1),
                 four=y['four'].any(1), any_unknown=y['unknown'].any(1),
                 no_review=y['inside'].any(1) & ~visible,
                 old_no_change_proof=y['inside'].any(1) & ~support)
    masks.update(beyond_four=support & ~masks['four'], beyond_one=support & ~masks['one'])
    summary = {k: int(v.sum()) for k, v in masks.items()}
    summary.update(histories=1, commands=33, stops=1, best_single=best,
                   need_switch=int(support.sum() > best), blocks=int(hit.sum()),
                   distinct_blocks=int(hit.any(0).sum()))
    match = within(hit, actions)
    summary.update(match)
    summary['contains_separate'] = int(match['both_separate'] > 0)
    return summary, masks, np.packbits(hit, axis=1)


def between(root, prep, profiles, actions, split):
    index = json.loads((prep/'private.json').read_bytes())
    dest = {r['trial']: r['group'] for r in Development(root, split=split).roster('counterfactual')}
    groups = {}
    for k, row in index.items():
        if row['split'] == split:
            groups.setdefault(dest[row['trial']], []).append(k)
    total = Counter()
    for group in groups.values():
        require(len(group) == 3, 'group')
        for i, j in ((0, 1), (0, 2), (1, 2)):
            a, b = group[i], group[j]
            require(np.array_equal(actions[a], actions[b]), 'action registration')
            move = np.linalg.norm(actions[a], axis=1) > 0
            total.update(compare(profiles[a][move], profiles[b][move]))
    return dict(total)


def disagreement(root, prep, m, risk):
    with open('docs/goal/E4_67C10/B/runs.csv') as f:
        row, = [t for t in csv.DictReader(f) if t['task'] == 'cx27riskscore']
    require(sha(risk/'done.json') == row['evidence_sha256'] and
            sha(risk/'cases.npz') == json.loads((risk/'done.json').read_bytes())['cases'], 'risk pin')
    ix, y, gate, _ = dispatch(Development(root, split='dev'), prep)
    with np.load(risk/'cases.npz') as f:
        require(np.array_equal(f['y'], y) and np.array_equal(f['gate'], gate), 'labels')
        h, g = f['H_paired'] >= 0, f['physical_paired'] >= 0
    masks = {k: np.array([m[f'{i:03d}'][k] for i in range(231, 321)]).ravel()[ix] for k in m['231']}
    report = {}
    for name, fires in dict(H_only=h & ~g, physical_only=g & ~h,
                            both=g & h, neither=~h & ~g).items():
        for tag, status in enumerate(('free', 'block')):
            c = (LENGTH > 0) & gate & fires & (y == tag)
            report[name+'_'+status] = dict(n=int(c.sum()),
                                           **{k: int(v[c].sum()) for k, v in masks.items()})
    require([report[s]['n'] for s in ('H_only_block', 'physical_only_block',
                                      'H_only_free', 'physical_only_free')] == [19, 22, 68, 68],
            'C10-B pairing')
    return report


def main(out, root, prep, risk, *parts):
    info = verify_input(prep)
    report, private, masks, profiles, actions = {}, {}, {}, {}, {}
    for key, row in sorted(records(parts).items()):
        actions[key] = read(row, key, 'blind')['actions_m']
        private[key], masks[key], profiles[key] = assess(read(row, key, 'targets'), actions[key])
    for split, a, b in [('train', 0, 231), ('dev', 231, 321)]:
        tab = Counter()
        for j in range(a, b):
            tab.update(private[f'{j:03d}'])
        report[split] = dict(within=dict(tab), between=between(root, prep, profiles, actions, split))
    report['disagreement'] = disagreement(root, prep, masks, risk)
    save(out/'summary.json', report)
    save(out/'private.json', private)
    save(out/'done.json', dict(summary=sha(out/'summary.json'), private=sha(out/'private.json'),
                              parts=[sha(y/'done.json') for y in parts], prep=info,
                              risk=sha(risk/'done.json')))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
