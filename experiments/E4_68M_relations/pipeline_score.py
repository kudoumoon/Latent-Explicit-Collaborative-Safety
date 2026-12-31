"""M23. Compare three complete frozen pipelines. OUT MODEL PRIOR SEGMENT REF."""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from . import alternative_score as base
from .curve_fit import pinned


REFERENCE = '69518137b8379ffdf5e0f352b0f1f8381faef50903253880d7766e3c31b41285'
ARMS = ('hy', 'geometry', 'shifted')
STAGES = ('_ties', '', '_m20', '_m18')
HEAD = [(a+s, b+s) for s in STAGES for a, b in combinations(ARMS, 2)]
WITHIN = [(a+new, a+old) for a in ARMS for new, old in combinations(STAGES, 2)]


def align(panel, z, old, ref):
    ids = z['ids']
    check(ids.dtype.kind in 'iu' and np.array_equal(ids, np.flatnonzero(panel['eligible']))
          and np.array_equal(ids, old['ids']) and np.array_equal(ids, ref['ids']), 'history order')
    methods = {}
    for arm in ARMS:
        top = panel[arm+'_pair']
        check(np.array_equal(top[ids], old[arm+'_original'])
              and (top[~panel['eligible']] == -1).all(), 'M18 alignment '+arm)
        # At each step more original alarms can be retained. Never transfer the
        # HY dispute set, original alerts, or calibration to another arm.
        lower = 0
        for suffix, x in [('_m20', old[arm+'_joint']), ('', z[arm]),
                          ('_ties', z[arm+'_ties']), ('_m18', top[ids])]:
            name = arm+suffix
            check(x.shape == top[ids].shape and x.dtype == np.int8
                  and ((lower <= x) & (x <= 1)).all(), 'arm bounds '+name)
            if name in ('hy', 'hy_ties'):
                check(np.array_equal(x, ref[name]), 'M22 replay '+name)
            full = np.full_like(top, -1)
            full[ids] = x
            methods[name] = full
            lower = x
    return methods


def inputs(out, model, prior, segment, reference):
    paths = dict(model=model, prior=prior, segment=segment, reference=reference)
    pins = {k: pinned(out, d) for k, d in paths.items()}
    meta = {k: json.loads((d/'done.json').read_bytes()) for k, d in paths.items()}
    check(pins['prior'] == base.sc.PRIOR and pins['segment'] == base.SEGMENT
          and pins['reference'] == meta['model']['reference'] == REFERENCE
          and all(m['fit'] == base.sc.fit.FROZEN for m in meta.values())
          and all(meta[k]['segment'] == pins['segment'] for k in ('model', 'reference'))
          and meta['model']['arms'] == list(ARMS), 'pipeline dependencies')
    check(all(digest(d/'cases.npz') == meta[k]['files']['cases.npz']
              for k, d in paths.items()), 'case hashes')
    with np.load(prior/'cases.npz') as p, np.load(model/'cases.npz') as z, \
            np.load(segment/'cases.npz') as old, np.load(reference/'cases.npz') as ref:
        panel = {k: p[k] for k in (*base.ts.ws.partition.COLUMNS, 'eligible', 'linked',
                                    'y', 'contact', 'swap', 'alt', *(a+'_pair' for a in ARMS))}
        methods = align(panel, z, old, ref)
    return pins, panel, methods


def identifiers(panel):
    """Mirror transfer_score's unit order. Each id starts with the connected component."""
    y, contact, group = (panel[k] for k in ('y', 'contact', 'group'))
    comp = panel['component']
    original = np.arange(y.shape[1]) == 0
    ids = {}
    for name, use in [('miss', y), ('false_free', ~(y | contact)), ('false_contact', contact)]:
        for prefix, mask in [('', use), ('original_', use & original)]:
            h, a = np.where(mask)
            ids[prefix+name] = np.column_stack([comp[h], h, a])
    for name in ('alt', 'swap'):
        pairs = panel[name]
        ids[name+'_both'] = np.column_stack([comp[pairs[:, 0]], pairs])
    ids['original_swap_both'] = ids['swap_both'][panel['swap'][:, 1] == 0]
    events = np.unique(group)
    rows = [np.flatnonzero(group == e) for e in events]
    mixed = np.stack([y[r].any(0) & ~y[r].all(0) for r in rows])
    components = np.array([comp[r[0]] for r in rows])
    for name, mask in [('group_exact', np.ones_like(mixed)), ('mixed_exact', mixed),
                       ('stable_error', ~mixed), ('original_exact', np.broadcast_to(original, mixed.shape)),
                       ('original_mixed_exact', mixed & original)]:
        e, a = np.where(mask)
        ids[name] = np.column_stack([components[e], events[e], a])
    return ids


def paired_units(panel, methods):
    values = base.ts.measurements(panel, methods)
    ids = identifiers(panel)
    names = list(methods)
    changes = {f'{a}_vs_{b}': {} for a, b in HEAD+WITHIN}
    for key in base.KEYS:
        h, valid, state = values[key]
        check(np.array_equal(ids[key][:, 0], panel['component'][h])
              and (valid == panel['eligible'][h]).all(), 'unit alignment '+key)
        success = state if key.endswith(('_exact', '_both')) else ~state
        for a, b in HEAD+WITHIN:
            new, old = success[names.index(a)], success[names.index(b)]
            diff = np.flatnonzero(valid[0] & (new != old))
            changes[a+'_vs_'+b][key] = (h[diff], ids[key][diff], new[diff])
    return values, changes


def summarize(values, changes, names, mask):
    rows = {name: dict(values={}) for name in names}
    counts = {}
    for key in base.KEYS:
        h, valid, outcome = values[key]
        use = mask[h]
        check(valid[:, use].all(), 'missing screen')
        counts[key] = int(use.sum())
        for name, n in zip(names, outcome[:, use].sum(1), strict=True):
            rows[name]['values'][key] = int(n)
    totals, detail = {}, {}
    for pair, table in changes.items():
        totals[pair] = {}
        for key, (h, ids, gain) in table.items():
            keep = mask[h]
            flags, comp = gain[keep], ids[keep, 0]
            totals[pair][key] = [int(flags.sum()), int((~flags).sum())]
            if len(comp):
                detail.setdefault(pair, {})[key] = [
                    [int(c), int((flags & (comp == c)).sum()), int((~flags & (comp == c)).sum())]
                    for c in np.unique(comp)]
    for a in ARMS:
        for name in (a, a+'_ties'):
            for ref in ('m18', 'm20'):
                rows[name]['vs_'+ref] = totals[name+'_vs_'+a+'_'+ref]
    return dict(histories=int(mask.sum()), denominators=counts, methods=rows,
                paired=totals, by_component=detail)


def cases(changes):
    return {pair: {k: dict(gain=ids[gain].tolist(), loss=ids[~gain].tolist())
                   for k, (_, ids, gain) in table.items() if len(ids)}
            for pair, table in changes.items()}


def report(panel, methods):
    ok, linked, family = (panel[k] for k in ('eligible', 'linked', 'family'))
    masks = dict(all=ok, core=ok & (family == 3), related=ok & linked & (family != 3),
                 remote=ok & ~linked)
    check([int(x.sum()) for x in masks.values()] == [162, 39, 34, 89], 'panel counts')
    masks.update({f'remote_F{f}': masks['remote'] & (family == f) for f in (2, 5, 6)})
    values, changes = paired_units(panel, methods)
    results = {k: summarize(values, changes, list(methods), mask) for k, mask in masks.items()}
    gates = {k: base.gate(results, k) for k in ('hy', 'hy_ties')}
    roster = {}
    for event in np.unique(panel['group'][ok]):
        h = np.flatnonzero(panel['group'] == event)
        roster[int(event)] = dict(histories=h.tolist(), component=int(panel['component'][h[0]]),
                                  family=int(family[h[0]]), remote=bool(masks['remote'][h[0]]))
    return dict(results=results, gates=gates, quotas=base.QUOTAS, events=roster,
                hy_both=all(r['passes'] for r in gates.values()), cases=cases(changes),
                known_13_0={k: int(v[13, 0]) for k, v in methods.items()})


def main(out, model, prior, segment, reference):
    pins, panel, methods = inputs(out, model, prior, segment, reference)
    result = report(panel, methods)
    with (out/'done.json').open('x') as fp:
        json.dump(dict(**pins, script=digest(Path(__file__)), **result,
            scope='Training-side development screens. HY gates only concern regression against '
                  'its own M18. No attribution or permission. Each arm uses its own M18 and M20. '
                  'A_vs_B counts [gain,loss] for A. Nonzero component rows [component,gain,loss]. '
                  'All changed cases start with component, followed by history and action for '
                  'errors, event and action for exact or stable, or both history-action endpoints '
                  'for pairs. Original action is 0. Omitted case metrics have no changes.'),
            fp, separators=(',', ':'), allow_nan=False)
    print('HY regression', result['gates'], flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
