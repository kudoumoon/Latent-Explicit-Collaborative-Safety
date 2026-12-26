"""Read-only cross-check of side identity, raw patch equality and error attribution."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np

from recount import HERE, check, digest, load


def raw(pack, entries, panel, r):
    i = r['i']
    camera, old, new = pack/'numeric'/f'{i:03d}.npz', pack/f'{i:03d}.npz', pack/f'new{i:03d}.npz'
    check(digest(camera) == entries[i]['file'] and digest(old) == panel[i]['obs']
          and digest(new) == panel[i]['audit'], 'source digest')
    with np.load(camera) as a, np.load(old) as b, np.load(new) as c:
        check(b['loc'][r['side']] == r['address'], 'address')
        rgb = a['rgb']
        y, x = divmod(r['address'], 26)
        patch = rgb[:, 32*y:32*(y+1), 32*x:32*(x+1)]
        return dict(rgb4=rgb[4], rgb8=rgb[8], old=b['old'], new=c['fresh']), patch


def main(folder):
    from docs.goal.M2_EVIDENCE_ROLES.verify import archive
    pack, entries = archive('C5', 'value', 's67c5panel1', 'index.json')
    with (HERE/'runs.csv').open() as stream:
        jobs = {r['evidence']: r for r in csv.DictReader(stream) if r['exit'] == '0'}
    job = jobs['response_summary.json']
    pins = json.loads(load(folder, job, job['evidence']).read_bytes())['pins']
    check(pins['C5']['panel'] == digest(pack/'panel.json'), 'panel')
    panel = json.loads((pack/'panel.json').read_bytes())
    rows = json.loads(load(folder, job, 'response.json').read_bytes())['C5']
    dyn = json.loads(load(folder, jobs['dynamic_summary.json'], 'dynamic.json').read_bytes())
    outside = {(r['i'], r['side']) for r in dyn['visible']
               if r['signals']['full'] and not r['signals']['tile']}
    with np.load(load(folder, job, 'response_inputs.npz')) as a:
        local = np.hstack((a['C5_RGB'], a['C5_depth']))
    errors = {k: Counter() for k in rows[0]['scores']}
    pairs = {}
    for j, r in enumerate(rows):
        side = r['side']
        check(j == r['i']*2+side and r['event'] == panel[r['i']]['event'], 'join')
        if r['target']:
            pairs.setdefault((r['group'], side), {})[r['target']] = j
        event = r['event']
        kind = 'static' if event == 'static' else event[:-1]+(
            '_own' if event[-1] == str(side) else '_other')
        for m, scores in r['scores'].items():
            errors[m][kind] += int(np.argmax(scores) != r['target'])
    records = []
    for (g, side), pair in sorted(pairs.items()):
        a, b = pair[1], pair[2]
        check(rows[a]['address'] == rows[b]['address'], 'matching')
        (p, clip_p), (q, clip_q) = (raw(pack, entries, panel, rows[i]) for i in (a, b))
        y, x = divmod(rows[a]['address'], 26)
        roi = np.s_[32*y:32*(y+1), 32*x:32*(x+1)]
        d = {}
        for k in p:
            mask = p[k] != q[k]
            if mask.ndim == 3:
                mask = mask.any(2)
            d[k] = dict(patch=int(mask[roi].sum()), frame=int(mask.sum()))
        counts = (clip_p != clip_q).any(3).sum((1, 2)).tolist()
        ys, xs = np.where((p['rgb8'] != q['rgb8']).any(2))
        chebyshev = np.maximum.reduce([32*x-xs, xs-(32*x+31), 32*y-ys, ys-(32*y+31), xs*0])
        joint = {}
        for name in errors:
            joint[name] = all(int(np.argmax(rows[i]['scores'][name])) == rows[i]['target']
                              for i in (a, b, a ^ 1, b ^ 1))
        records.append(dict(layout=g, family=g//4, side=side, differences=d,
                            frame_counts=counts, both_sides=joint,
                            nearest=int(chebyshev.min()) if len(ys) else None,
                            equal=bool(np.array_equal(local[a], local[b])),
                            outside=(rows[b]['i'], side) in outside))
    check(len(records) == 48, 'pair count')
    print(json.dumps(dict(records=records, errors=errors), sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
