"""M21 known-counterexample regression. CPU only. OUT MODEL PRIOR SEGMENT."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import support_score as sc, transfer_score as ts
from .curve_fit import pinned
from .segment_stress import SEGMENT


METHODS = ('joint', 'nearest', 'no_mid', 'wrong', 'unknown', 'positive')
QUOTAS = dict(all=20, remote=13)
KEYS = (*sc.KEYS, 'original_mixed_exact', 'original_swap_both')


def align(panel, model, segment):
    ids = model['ids']
    check(ids.dtype.kind in 'iu' and np.array_equal(ids, segment['ids'])
          and np.array_equal(ids, np.flatnonzero(panel['eligible'])), 'history order')
    old, recent = segment['hy_original'], segment['hy_joint']
    check(np.array_equal(old, panel['hy_pair'][ids]) and recent.shape == old.shape
          and np.isin(recent, [0, 1]).all(), 'baseline alignment')
    methods = dict(m18=old, m20=recent, **{k: model[k] for k in METHODS})
    for name, x in methods.items():
        check(x.shape == old.shape and x.dtype in (bool, np.int8)
              and ((recent <= x) & (x <= old)).all(), 'alarm bounds '+name)
        full = np.full(panel['y'].shape, -1, np.int8)
        full[ids] = x
        methods[name] = full
    return methods


def inputs(out, model, prior, segment):
    paths = dict(model=model, prior=prior, segment=segment)
    deps = {k: pinned(out, d) for k, d in paths.items()}
    m, p, s = [json.loads((d/'done.json').read_bytes()) for d in paths.values()]
    check(deps['prior'] == sc.PRIOR and deps['segment'] == m['segment'] == SEGMENT
          and m['fit'] == p['fit'] == s['fit'] == sc.fit.FROZEN
          and sorted(m['methods']) == sorted(METHODS), 'dependencies')
    check(all(digest(d/'cases.npz') == meta['files']['cases.npz']
              for d, meta in zip(paths.values(), (m, p, s), strict=True)), 'case hashes')
    with np.load(prior/'cases.npz') as ref, np.load(model/'cases.npz') as z, \
            np.load(segment/'cases.npz') as old:
        panel = {k: ref[k] for k in (*ts.ws.partition.COLUMNS, 'eligible', 'linked',
                                     'y', 'contact', 'swap', 'alt', 'hy_pair')}
        methods = align(panel, z, old)
    check(panel['y'][13, 0] and methods['m18'][13, 0] == 1 and methods['m20'][13, 0] == 0,
          'known counterexample')
    return deps, panel, methods


def summarize(values, names, mask):
    rows = {k: dict(values={}, vs_m18={}, vs_m20={}) for k in names}
    counts = {}
    for key in KEYS:
        h, valid, state = values[key]
        use = mask[h]
        check(valid[:, use].all(), 'incomplete panel')
        x = state[:, use]
        counts[key] = int(use.sum())
        success = x if key.endswith(('_exact', '_both')) else ~x
        for j, name in enumerate(names):
            rows[name]['values'][key] = int(x[j].sum())
            for ref in ('m18', 'm20'):
                a, b = success[j], success[names.index(ref)]
                rows[name]['vs_'+ref][key] = [int((a & ~b).sum()), int((b & ~a).sum())]
    return dict(histories=int(mask.sum()), denominators=counts, methods=rows)


def gate(results, method):
    checks = {}
    for key, minimum in QUOTAS.items():
        delta = results[key]['methods'][method]['vs_m18']
        checks[key] = delta['miss'][1] == 0 and delta['false_free'][0] >= minimum
    return dict(**checks, passes=all(checks.values()))


def ledger(panel, methods):
    """All M20 withdrawals, including cases no variant restores."""
    changes = (methods['m18'] == 1) & (methods['m20'] == 0)
    rows = []
    for h, a in np.argwhere(changes):
        label = 'danger' if panel['y'][h, a] else 'contact' if panel['contact'][h, a] else 'free'
        rows.append(dict(history=int(h), action=int(a), truth=label,
                         component=int(panel['component'][h]), family=int(panel['family'][h]),
                         remote=not bool(panel['linked'][h]),
                         restored=[k for k in METHODS if methods[k][h, a] == 1]))
    return rows


def main(out, model, prior, segment):
    deps, panel, methods = inputs(out, model, prior, segment)
    ok, linked, family = (panel[k] for k in ('eligible', 'linked', 'family'))
    masks = dict(all=ok, core=ok & (family == 3), related=ok & linked & (family != 3),
                 remote=ok & ~linked)
    check([int(x.sum()) for x in masks.values()] == [162, 39, 34, 89], 'panel counts')
    masks.update({f'remote_F{f}': masks['remote'] & (family == f) for f in (2, 5, 6)})
    values = ts.measurements(panel, methods)
    results = {k: summarize(values, list(methods), mask) for k, mask in masks.items()}
    gates = {k: gate(results, k) for k in METHODS}
    edits = ledger(panel, methods)
    false = [[r['history'], r['action'], r['component']] for r in edits
             if r['truth'] != 'danger' and 'joint' in r['restored']]
    known = {k: int(v[13, 0]) for k, v in methods.items()}
    seal(out, **deps, script=digest(Path(__file__)), results=results, gates=gates,
         passes=gates['joint']['passes'], quotas=QUOTAS, known_13_0=known,
         withdrawals=edits, joint_restored_false=false,
         scope='Known-case regression only. Counts vs reference [gain, loss]. Withdrawals '
               'list every M20 removal from M18. Joint false rows [history, action, component]. '
               'Unknown and positive are separate controls and may overlap. No permission.')
    print(gates, known, flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
