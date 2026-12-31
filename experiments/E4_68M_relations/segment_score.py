"""M20 offline evaluation. OUT MODEL PRIOR SELECT."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import segment_history as sm, support_score as sc, transfer_score as ts
from .curve_fit import pinned

SELECT = 'bcb209857072bcf0b54965099556cfa175da01f42eafc34e5dd624b2fde963ba'


def compare(data, names, mask):
    metrics, edits = {}, {}
    ref = names.index('hy_original')
    for key in sc.KEYS:
        index, valid, state = data[key]
        use = mask[index]
        check(valid[:, use].all(), 'common screen')
        ok = state[:, use]
        metrics[key] = ok.sum(1)
        success = ok if key.endswith(('_exact', '_both')) else ~ok
        edits[key] = [(success & ~success[ref]).sum(1), (~success & success[ref]).sum(1)]
    return {k: dict(values={s: int(v[j]) for s, v in metrics.items()},
                    change={s: [int(a[j]), int(b[j])] for s, (a, b) in edits.items()})
            for j, k in enumerate(names)}


def differences(panel, methods, mask):
    base = methods['hy_original']
    support = methods['hy_joint']
    one = panel['y']
    contact = panel['contact']
    removed = mask[:, None] & (base == 1) & (support == 0)
    return {k: np.argwhere(removed & target).tolist() for k, target in
            [('danger', one), ('free', ~(one | contact)), ('contact', contact)]}


def main(out, model, prior, select):
    deps = {k: pinned(out, d) for k, d in [('model', model), ('prior', prior), ('select', select)]}
    check(deps['prior'] == sc.PRIOR and deps['select'] == SELECT, 'baseline check')
    for d in (model, prior, select):
        header = json.loads((d/'done.json').read_bytes())
        check(digest(d/'cases.npz') == header['files']['cases.npz'], 'cases')
    names = [a+'_'+k for a in sm.sf.ARMS for k in ('original', *sm.VARIANTS)]
    methods = {}
    with np.load(prior/'cases.npz') as p, np.load(model/'cases.npz') as z, \
            np.load(select/'cases.npz') as old:
        panel = {k: p[k] for k in (*ts.ws.partition.COLUMNS, 'eligible',
                                    'linked', 'y', 'contact', 'swap', 'alt')}
        mask = panel['eligible'] & ~panel['linked']
        ids = z['ids']
        check(mask.sum() == 89 and np.array_equal(ids, old['ids'])
              and np.array_equal(ids, np.flatnonzero(panel['eligible'])), 'roster')
        for key in names+['select_hy', 'select_geometry']:
            alarm = np.full(ts.ws.SHAPE, -1, np.int8)
            alarm[ids] = old[key] if key.startswith('select') else z[key]
            methods[key] = alarm
        for a in sm.sf.ARMS:
            check(np.array_equal(p[a+'_pair'], methods[a+'_original']), 'base '+a)
        check(np.array_equal(z['hy_contest'], methods['select_hy'][ids] !=
                             methods['hy_original'][ids]), 'dispute set')
        stats = {a: np.stack([z[f'{a}_{s}_stats'][mask[ids]].sum(0)
                              for s in sm.sf.transfer.st.SEEDS]).tolist() for a in sm.sf.ARMS}
    vals = ts.measurements(panel, methods)
    full = compare(vals, list(methods), mask)
    keys = ('miss', 'false_free', 'false_contact', 'mixed_exact', 'original_miss')
    leave = {}
    for c in np.unique(panel['component'][mask]):
        row = compare(vals, list(methods), mask & (panel['component'] != c))
        leave[int(c)] = {k: row['hy_joint']['change'][k] for k in keys}
    keep = sc.gate(full['hy_joint']['change']) and all(sc.gate(v) for v in leave.values())
    changes = differences(panel, methods, mask)
    seal(out, **deps, script=digest(Path(__file__)), stats=stats, full=full, leave=leave,
         passes=keep, removed=changes, scope='89 development histories, comparisons vs HY pair. '
         'stats per seed are contested site hits, unassigned, sites by period for all actions '
         'of disputed histories, flagged site-periods and altered flags under permutation. '
         'passes is the base safety gate only. Compare alignment separately.')
    print(keep, full['hy_joint'], flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
