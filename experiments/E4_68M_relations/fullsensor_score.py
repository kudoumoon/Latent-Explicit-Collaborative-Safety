"""M24. Score the sealed sensor sweep offline. OUT DENSE MODEL FIT PANEL.

All hits are intersections under the static-point assumption. Unknown surface
coverage, object identity and future motion remain unresolved.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from . import wide
from .curve_fit import pinned


PINS = dict(model='dd01e5d75bc233ec4560b8bb926d195b9e98fc0a4c2985d73cb702e27056c234',
            fit='8226ef753a8de75a442bdc932466c67faa510b2ba6f788d87140085489ce7037',
            panel='658e5a8f764fe755801b4f7d6d9fb16154054acb090fe7a378714a71ac0056ec')
# Canonical JSON of docs/goal/E4_68M/results/M23_{common_support,full_coverage}.json.
REPLAY = dict(common_support='6fd73a8da8235099de94a75952d67129e3b3a4f93571b6f33b264d0fddfa40fb',
              full_coverage='e57e811ab1c337e34846700f6a040eebdeb13e90c33cb63eeab9e7598e479c0d')
ARMS = ('hy', 'geometry')


def receipts(out, paths):
    pins = {k: pinned(out, d) for k, d in paths.items()}
    check(all(pins[k] == val for k, val in PINS.items()), 'frozen pipeline receipts')
    for key, folder in paths.items():
        meta = json.loads((folder/'done.json').read_bytes())
        if key != 'model':
            check(meta['data'] == wide.DATA, 'M3 edition '+key)
        check(digest(folder/'cases.npz') == meta['files']['cases.npz'], 'cases hash '+key)
    return pins


def align(sensor, model, fit, panel):
    ids = sensor['ids']
    check(ids.dtype.kind in 'iu' and np.array_equal(ids, model['ids'])
          and np.array_equal(ids, np.flatnonzero(panel['eligible'])), 'history order')
    dense, sparse = sensor['dense'], sensor['sparse']
    check(dense.shape == sparse.shape == (len(ids), 49, 34)
          and dense.dtype == sparse.dtype == bool, 'sensor shape or dtype')
    check(not (sparse & ~dense).any(), 'centres outside full pixel support')
    y, contact = (panel[k][ids] for k in ('y', 'contact'))
    check(y.shape == contact.shape == (len(ids), 34) and y.dtype == contact.dtype == bool
          and not (y & contact).any(), 'physical labels')
    labels = dict(danger=y, free=~(y | contact), contact=contact)
    alarms = [model[a] for a in ARMS]
    check(all(v.shape == y.shape and np.isin(v, (0, 1)).all() for v in alarms), 'alert states')
    quiet = (alarms[0] == 0) & (alarms[1] == 0)
    paths, surface = {}, np.zeros_like(y)
    for arm in ARMS:
        hits = [fit[f'{arm}_{s}_hit'][ids].any(-1) for s in (6801, 6802, 6803)]
        check(all(np.array_equal(x, hits[0]) for x in hits[1:]), 'seed paths '+arm)
        paths[arm] = hits[0]
        face = fit[arm+'__hit'][ids].any(-1)
        check(not (y & quiet & (face | (fit[arm+'_pair'][ids] == 1))).any(),
              'prior or surface warning withdrawn '+arm)
        surface |= face
    group = panel['group'][ids]
    persistent = np.stack([y[group == g].all(0) for g in group])
    return ids, dense, sparse, labels, quiet, persistent, paths, surface


def replay(masks, sparse, labels, quiet, persistent, paths, surface):
    """Reconstruct both historical summaries independently of dense results."""
    y, free, contact = (labels[k] for k in ('danger', 'free', 'contact'))
    miss = quiet & y
    point = paths['hy'] | paths['geometry']
    original = np.arange(34) == 0
    pieces = dict(miss=miss, persistent=miss & persistent, flip=miss & ~persistent,
                  persistent_no_point=miss & persistent & ~point,
                  flip_no_point=miss & ~persistent & ~point,
                  opportunities=y & ~persistent, constant=y & persistent,
                  reported_without_point_or_face=y & ~quiet & ~point & ~surface,
                  no_point=miss & ~point, any_point=miss & point, hy_point=miss & paths['hy'],
                  geometry_point=miss & paths['geometry'], any_point_free=quiet & free & point,
                  any_point_contact=quiet & contact & point, original_miss=miss & original,
                  original_free=~quiet & free & original, original_contact=~quiet & contact & original,
                  union_false_free=~quiet & free, union_false_contact=~quiet & contact)
    now, recent, full = sparse[:, -1], sparse[:, 24:].any(1), sparse.any(1)
    states = dict(now=now, recent_but_not_now=recent & ~now, early_only=full & ~recent, none=~full)
    support, coverage = {}, {}
    for key, use in masks.items():
        support[key] = {name: int(v[use].sum()) for name, v in pieces.items()}
        coverage[key] = {}
        for name, label in labels.items():
            mask = quiet & label & use[:, None]
            coverage[key][name] = {
                k: dict(count=int((mask & v).sum()), no_motion_hit=int((mask & v & ~point).sum()))
                for k, v in states.items()}
    return dict(common_support=support, full_coverage=coverage)


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def report(sensor, model, fit, panel):
    ids, dense, sparse, labels, quiet, persistent, paths, surface = align(sensor, model, fit, panel)
    linked, family, component = (panel[k][ids] for k in ('linked', 'family', 'component'))
    masks = dict(all=np.ones(len(ids), bool), remote=~linked, core=family == 3,
                 related=linked & (family != 3))
    old = replay(masks, sparse, labels, quiet, persistent, paths, surface)
    hashes = {k: fingerprint(v) for k, v in old.items()}
    check(hashes == REPLAY, 'M23 replay mismatch '+str(hashes))

    point = paths['hy'] | paths['geometry']
    sparse_full, dense_full = sparse.any(1), dense.any(1)
    columns = dict(total=np.ones_like(quiet), sparse_full=sparse_full, dense_last=dense[:, -1],
                   dense_recent=dense[:, 24:].any(1), dense_full=dense_full,
                   added=dense_full & ~sparse_full, none=~dense_full)
    rows = dict(**labels, persistent=persistent, flip=labels['danger'] & ~persistent)

    def counts(use):
        def table(condition):
            return {k: [int((mask & condition & c).sum()) for c in columns.values()]
                    for k, mask in rows.items()}
        return dict(total=table(use), quiet=table(use & quiet),
                    quiet_uncovered=table(use & quiet & ~point & ~sparse_full))

    for f in np.unique(family):
        masks[f'F{f}'] = family == f
        if (masks['remote'] & (family == f)).any():
            masks[f'remote_F{f}'] = masks['remote'] & (family == f)
    panels = {k: counts(use[:, None]) for k, use in masks.items()}
    action = np.arange(34)
    roles = dict(original=action == 0, stop=action == 1, extension=action >= 2)
    by_role = {k: counts(use) for k, use in roles.items()}
    by_component = {str(c): counts((component == c)[:, None]) for c in np.unique(component)}

    # Include every common miss, plus every jointly quiet legal action touched by the sweep.
    h, a = np.where(quiet & (labels['danger'] | dense_full))

    def latest(hits):
        return np.max(np.where(hits[h, :, a], np.arange(49), -1), axis=1)

    cases = np.column_stack([ids[h], a, component[h], family[h], persistent[h, a],
                             labels['danger'][h, a], labels['contact'][h, a], point[h, a],
                             latest(sparse), latest(dense)])
    return dict(replay=hashes, columns=list(columns), panels=panels, by_role=by_role,
                by_component=by_component, cases=cases.tolist(),
                case_columns=['history', 'action', 'component', 'family', 'persistent', 'danger',
                              'contact', 'point', 'last_sparse', 'last_dense'],
                scope='M3 train-side candidate audit. Quiet means both M23 arms silent. '
                      'Persistent requires danger in every history of the event. Quiet_uncovered '
                      'also excludes any point support or sparse hit. Recent covers frames 24-48. '
                      'Added requires dense hit and zero sparse hits over all 49 frames. Cases '
                      'include quiet dangers and quiet legal dense hits. Frame -1 means no hit. '
                      'Static-point intersections do not establish physical outcomes or permission.')


def main(out, dense, model, fit, panel):
    pins = receipts(out, dict(dense=dense, model=model, fit=fit, panel=panel))
    with np.load(dense/'cases.npz') as s, np.load(model/'cases.npz') as m, \
            np.load(fit/'cases.npz') as f, np.load(panel/'cases.npz') as p:
        result = report(s, m, f, p)
    with (out/'done.json').open('x') as stream:
        json.dump(dict(**pins, script=digest(Path(__file__)), **result), stream,
                  separators=(',', ':'), allow_nan=False)
    print(result['columns'], result['panels']['all'], flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
