"""M25. OUT FIT OWNERS. Offline ranking of previously silent development candidates."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from . import wide
from .curve_fit import pinned


OWNERS = '21a66224681def5910f9a2bfe0397d7feb46261805984b81d244a0d58f57aec2'
SHAPE = (162, 34)
FOLDS = range(4)
TOP = (5, 1, 10)
ROC = (1, 5)


def receipts(out, fit, owners):
    paths = dict(fit=fit, owners=owners)
    pins = {k: pinned(out, folder) for k, folder in paths.items()}
    meta = {k: json.loads((folder/'done.json').read_bytes()) for k, folder in paths.items()}
    check(pins['owners'] == meta['fit']['owners'] == OWNERS, 'M24 owner receipt')
    for k, folder in paths.items():
        check(meta[k]['data'] == wide.DATA, 'M3 data '+k)
        check(digest(folder/'cases.npz') == meta[k]['files']['cases.npz'], 'cases hash '+k)
    methods = meta['fit']['methods']
    check(isinstance(methods, list) and methods and all(isinstance(m, str) and m for m in methods)
          and len(set(methods)) == len(methods) and not set(methods) & {'ids', 'fold', 'action', 'length'},
          'method roster')
    return pins, methods


def align(fit, owners):
    ids, fold, linked, quiet = (owners[k] for k in ('ids', 'fold', 'linked', 'quiet'))
    check(ids.shape == fold.shape == linked.shape == (SHAPE[0],) and linked.dtype == bool
          and set(fold) == set(FOLDS) and np.all(ids[1:] > ids[:-1])
          and all(v.dtype.kind in 'iu' and np.array_equal(v, fit[k]) and fit[k].dtype.kind in 'iu'
                  for k, v in [('ids', ids), ('fold', fold)]), 'history order or fold')
    y, contact, fixed, active = (owners[k] for k in ('y', 'contact', 'fixed_block', 'active_block'))
    check(all(x.shape == SHAPE and x.dtype == bool for x in (quiet, y, contact, fixed, active))
          and not (y & contact).any() and np.array_equal(y, fixed | active), 'physical labels')
    action, length = fit['action'], fit['length']
    check(action.shape == (*SHAPE, 3) and length.shape == SHAPE
          and all(x.dtype.kind == 'f' and np.isfinite(x).all() for x in (action, length))
          and (length >= 0).all()
          and np.allclose(np.linalg.norm(action.astype(float), axis=-1), length, rtol=0, atol=1e-6),
          'candidate lengths')
    labels = dict(danger=y, fixed=fixed, active=active, both=fixed & active,
                  free=~(y | contact), contact=contact)
    return ids, fold, linked, quiet, labels, action, length


def alternatives(quiet, labels, action, length):
    """Orient each pair from a quiet penetration to a quiet FREE in the same history."""
    eligible = quiet & (np.arange(quiet.shape[1]) >= 2)
    bad = eligible & labels['danger']
    good = eligible & labels['free']
    rounded = np.round(length, 5)
    h, a, b = np.where(bad[:, :, None] & good[:, None, :]
                       & (rounded[:, :, None] == rounded[:, None, :]))
    x = action.astype(float)
    distinct = np.linalg.norm(x[h, a]-x[h, b], axis=1) >= .001
    return h[distinct], a[distinct], b[distinct]


def compare(pairs, score, keep):
    h, a, b = pairs
    use = keep[h]
    bad, good = score[h, a][use], score[h, b][use]
    return dict(n=len(bad), histories=len(np.unique(h[use])), win=int((bad > good).sum()),
                tie=int((bad == good).sum()), loss=int((bad < good).sum()))


def counts(use, labels):
    def tally(mask):
        return dict(n=int(mask.sum()), **{k: int((v & mask).sum()) for k, v in labels.items()})
    return dict(**tally(use), original=tally(use & (np.arange(use.shape[1]) == 0)))


def tie_keys(ids, width):
    """Use one fixed permutation key per M3 candidate, shared by every method."""
    return np.array([sha256(f'm25:{h}:{a}'.encode()).hexdigest()
                     for h in ids for a in range(width)])


def rankings(score, folds, quiet, keys):
    for k in FOLDS:
        rows = np.flatnonzero(quiet & (folds == k)[:, None])
        yield rows[np.lexsort((keys[rows], -score.flat[rows]))]


def cuts(order, free):
    for p in TOP:
        yield 'top'+str(p), len(order)*p//100
    # Post-hoc only. Stop immediately before the first FREE beyond the allowance.
    positions = np.flatnonzero(free.flat[order])
    check(len(positions) > 0, 'fold without quiet FREE')
    for p in ROC:
        yield 'roc'+str(p), int(positions[len(positions)*p//100])


def boundary(values, n, roc):
    """The first excluded FREE sets the ROC boundary. For top-k use the last included score."""
    threshold = values[n if roc else max(0, n-1)]
    left = int((values > threshold).sum())
    size = int((values == threshold).sum())
    return dict(score=float(threshold), above=left, size=size, taken=n-left)


def hit_range(order, boundary_row, danger, roc):
    """Extrema under all permutations within the boundary tie in the full fold."""
    start, size, take = (boundary_row[k] for k in ('above', 'size', 'taken'))
    sure = int(danger.flat[order[:start]].sum())
    possible = int(danger.flat[order[start:start+size]].sum())
    if roc:
        # Any tied danger may precede or follow the first unpaid FREE.
        return sure, sure+possible
    return sure+max(0, take-(size-possible)), sure+min(take, possible)


def evaluate(score, orders, panels, labels, pairs, ids):
    results = {name: dict(pairs=compare(pairs, score, keep)) for name, keep in panels.items()}
    chosen, edges, cases = {}, {}, []
    for k, order in enumerate(orders):
        edge = edges[str(k)] = {}
        values = score.flat[order]
        for tag, n in cuts(order, labels['free']):
            edge[tag] = boundary(values, n, tag.startswith('roc'))
            chosen.setdefault(tag, np.zeros_like(score, dtype=bool)).flat[order[:n]] = True
            if tag == 'top5':
                h, a = np.unravel_index(order[:n], score.shape)
                cases.extend(np.column_stack([ids[h], a]).tolist())
    for name, keep in panels.items():
        danger = labels['danger'] & keep[:, None]
        for tag, mask in chosen.items():
            row = counts(mask & keep[:, None], labels)
            bounds = [hit_range(order, edges[str(k)][tag], danger, tag.startswith('roc'))
                      for k, order in enumerate(orders)]
            row['danger_range'] = np.sum(bounds, axis=0).tolist()
            results[name][tag] = row
    return results, edges, cases


def report(fit, owners, methods):
    ids, fold, linked, quiet, labels, action, length = align(fit, owners)
    pairs = alternatives(quiet, labels, action, length)
    panels = dict(all=np.ones_like(linked), remote=~linked)
    for k in FOLDS:
        panels[f'fold{k}'] = fold == k
        panels[f'remote_fold{k}'] = (fold == k) & ~linked
    tables = {name: dict(quiet=counts(quiet & keep[:, None], labels), methods={})
              for name, keep in panels.items()}
    keys = tie_keys(ids, quiet.shape[1])
    boundaries, cases = {}, {}
    for method in methods:
        score = fit[method]
        check(score.shape == SHAPE and score.dtype.kind == 'f' and np.isfinite(score).all(),
              'OOF score '+method)
        orders = list(rankings(score, fold, quiet, keys))
        rows, boundaries[method], cases[method] = evaluate(score, orders, panels, labels, pairs, ids)
        for name, result in rows.items():
            tables[name]['methods'][method] = result
    return dict(panels=tables, boundaries=boundaries, top5_cases=cases)


def main(out, fit, owners):
    pins, methods = receipts(out, fit, owners)
    with np.load(fit/'cases.npz') as f, np.load(owners/'cases.npz') as o:
        result = report(f, o, methods)
    with (out/'done.json').open('x') as fp:
        json.dump(dict(**pins, data=wide.DATA, script=digest(Path(__file__)), methods=methods,
            **result, scope='Train-side development ranking only. No action or alert policy change. '
            'Rank quiet M23 candidates by descending raw score within each fold, then ascending '
            'SHA256 of ASCII m25:{M3 history}:{dispatch}. Top5 primary, top1/top10 secondary, '
            'floor percent of quiet candidates. ROC uses labels post hoc, longest prefix with '
            'at most floor percent of quiet FREE. No deployable threshold. Remote slices the '
            'same selections at linked=False. Fixed and active are whole-path BLOCK, both is '
            'their overlap. Original is dispatch 0. Danger_range sums per-fold extrema over '
            'all boundary tie orders. Boundary size and taken concern just the tied block. '
            'Pairs use quiet ALT dispatches >=2, vector distance >=0.001m, lengths rounded '
            'to 5 decimals in metres, danger vs FREE, exact score ties. Top5_cases lists '
            '[M3 history, dispatch] ordered by fold and rank.'), fp, separators=(',', ':'), allow_nan=False)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
