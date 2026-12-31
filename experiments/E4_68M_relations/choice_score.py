"""M22. CPU regression on frozen screens. OUT MODEL PRIOR SEGMENT ALT."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import alternative_score as base
from .curve_fit import pinned


ALT = '1a788d14d66a66b13264ddfc639effe44fde0fcfd8d88eecaa77dfe6fafc334b'
METHODS = ('hy', 'geometry', 'shifted', 'rotate', 'mass')
TIES = {**{k+'_ties': k for k in METHODS}, 'union_ties': 'm21'}


def align(panel, old, z):
    ids = z['ids']
    check(ids.dtype.kind in 'iu' and np.array_equal(ids, np.flatnonzero(panel['eligible'])),
          'history order')
    methods = dict(m18=old['m18'], m20=old['m20'], m21=old['joint'], nearest=old['nearest'])
    check((methods['m21'][ids] <= methods['m18'][ids]).all(), 'M21 envelope')

    def add(name, lower, upper):
        lo, hi = methods[lower][ids], methods[upper][ids]
        x = z[name]
        check(x.shape == lo.shape and x.dtype == np.int8 and ((lo <= x) & (x <= hi)).all(),
              'alarm bounds '+name)
        full = np.full_like(methods['m18'], -1)
        full[ids] = x
        methods[name] = full

    for name in METHODS:
        add(name, 'm20', 'm21')
    # At ambiguous grid lines either adjacent cell can preserve a prior warning.
    for name, original in TIES.items():
        add(name, original, 'm18')
    return methods


def inputs(out, model, prior, segment, alt):
    # M21 also checks the M18 alerts, M20 order and the original failure at (13, 0).
    deps, panel, old = base.inputs(out, alt, prior, segment)
    deps['alt'] = deps.pop('model')
    deps['model'] = pinned(out, model)
    meta = json.loads((model/'done.json').read_bytes())
    check(meta['fit'] == base.sc.fit.FROZEN and meta['segment'] == deps['segment']
          and meta['alt'] == deps['alt'] == ALT and sorted(meta['methods']) == sorted(METHODS),
          'M22 dependencies')
    check(digest(model/'cases.npz') == meta['files']['cases.npz'], 'M22 case hash')
    with np.load(model/'cases.npz') as z:
        methods = align(panel, old, z)
    withdrawals = base.ledger(panel, old)
    for row in withdrawals:
        h, a = row['history'], row['action']
        row['restored'] = [k for k in ('m21', 'nearest', *METHODS, *TIES) if methods[k][h, a] == 1]
    return deps, panel, methods, withdrawals


def summarize(values, names, mask):
    result = base.summarize(values, names, mask)
    for ref in ('hy', 'm21'):
        for name in names:
            result['methods'][name]['vs_'+ref] = {}
        for key in base.KEYS:
            history, _, outcome = values[key]
            x = outcome[:, mask[history]]
            success = x if key.endswith(('_exact', '_both')) else ~x
            before = success[names.index(ref)]
            for name, after in zip(names, success, strict=True):
                result['methods'][name]['vs_'+ref][key] = [
                    int((after & ~before).sum()), int((~after & before).sum())]
    return result


def differences(panel, methods, references=None):
    """Enumerate disagreements including opposite changes in the same component."""
    rows = {}
    if references is None:
        references = {k: 'hy' for k in methods}
    for name, ref in references.items():
        x, baseline = methods[name], methods[ref]
        cases = []
        for h, a in np.argwhere(x != baseline):
            truth = 'danger' if panel['y'][h, a] else 'contact' if panel['contact'][h, a] else 'free'
            cases.append([int(h), int(a), int(panel['component'][h]), truth,
                          int(x[h, a]), int(baseline[h, a])])
        rows[name] = dict(cases=cases, components=sorted({r[2] for r in cases}))
    return rows


def main(out, model, prior, segment, alt):
    deps, panel, methods, edits = inputs(out, model, prior, segment, alt)
    ok, linked, family = (panel[k] for k in ('eligible', 'linked', 'family'))
    masks = dict(all=ok, core=ok & (family == 3), related=ok & linked & (family != 3),
                 remote=ok & ~linked)
    check([int(x.sum()) for x in masks.values()] == [162, 39, 34, 89], 'panel counts')
    masks.update({f'remote_F{f}': masks['remote'] & (family == f) for f in (2, 5, 6)})
    values = base.ts.measurements(panel, methods)
    results = {k: summarize(values, list(methods), mask) for k, mask in masks.items()}
    gates = {k: base.gate(results, k) for k in methods}
    sensitivity = differences(panel, methods, TIES)
    for k, ref in TIES.items():
        sensitivity[k].update(reference=ref, gate_changes=[
            panel_name for panel_name in gates[k] if gates[k][panel_name] != gates[ref][panel_name]])
    false = [[r['history'], r['action'], r['component']] for r in edits
             if r['truth'] != 'danger' and 'hy' in r['restored']]
    known = {k: int(v[13, 0]) for k, v in methods.items()}
    seal(out, **deps, script=digest(Path(__file__)), results=results, gates=gates,
         passes=gates['hy']['passes'], quotas=base.QUOTAS, known_13_0=known,
         tie_sensitivity=sensitivity,
         withdrawals=edits, hy_restored_false=false, differences_vs_hy=differences(panel, methods),
         scope='Known development failure only. No permission. Changes [gain, loss] vs reference. '
               'Withdrawals cover M20 removals from M18. HY restored false rows '
               '[history, action, component]. Differences append truth, method and reference '
               'alarms. Grid-line ties are secondary, compared to each named reference. '
               'Only the original HY determines passes.')
    print(gates, known, flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
