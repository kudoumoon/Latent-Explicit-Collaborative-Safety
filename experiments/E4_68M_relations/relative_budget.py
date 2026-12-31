"""M26. OUT FIT OWNERS PRIOR. Development-only accounting of a fixed RGB-D budget."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from . import indirect_score as judge
from .curve_fit import pinned


BASE = ['rgbd', 'hy', 'shifted', 'global_hy', 'together']
METHODS = BASE + ['rel_' + name for name in BASE]


def receipts(out, fit, owners, prior):
    pins, methods = judge.receipts(out, fit, owners)
    check(methods == METHODS, 'M26 method roster')
    pins['prior'] = pinned(out, prior)
    training = json.loads((fit/'done.json').read_bytes())
    reference = json.loads((prior/'done.json').read_bytes())
    check(training['prior'] == pins['prior'] and reference['data'] == judge.wide.DATA
          and reference['owners'] == pins['owners'], 'M25 prior receipt')
    return pins, reference['top5_cases']


def groups(quiet, length):
    """All silent ALT pools, including those with no RGB-D alerts."""
    rounded = np.round(length, 5)
    for h, row in enumerate(quiet):
        candidates = np.flatnonzero(row[2:]) + 2
        for value in np.unique(rounded[h, candidates]):
            yield h, candidates[rounded[h, candidates] == value]


def allocate(score, baseline, pools, keys):
    """Rank within each pool without access to labels. Preserve dispatches 0 and 1."""
    selected = baseline.copy()
    for h, a in pools:
        quota = int(baseline[h, a].sum())
        if 0 < quota < len(a):
            order = np.lexsort((keys[h, a], -score[h, a]))
            selected[h, a] = False
            selected[h, a[order[:quota]]] = True
    return selected


def opportunity(baseline, pools, labels):
    """Post hoc extrema over every permitted assignment, counting CONTACT separately."""
    result = dict(groups=len(pools), zero_quota=0, full_quota=0, movable=0,
                  no_danger=0, no_free=0, no_unselected_danger=0,
                  selected_all_danger=0, gain_possible=0, free_to_danger_possible=0,
                  max_danger_gain=0, max_danger_loss=0, max_free_to_danger=0)
    for h, a in pools:
        used = baseline[h, a]
        if not used.any():
            result['zero_quota'] += 1
            continue
        if used.all():
            result['full_quota'] += 1
            continue
        result['movable'] += 1
        bad, free = labels['danger'][h, a], labels['free'][h, a]
        missed = int((bad & ~used).sum())
        paid = int((~bad & used).sum())
        gain = min(missed, paid)
        loss = min(int((bad & used).sum()), int((~bad & ~used).sum()))
        free_gain = min(missed, int((free & used).sum()))
        result['no_danger'] += int(not bad.any())
        result['no_free'] += int(not free.any())
        result['no_unselected_danger'] += int(missed == 0)
        result['selected_all_danger'] += int(paid == 0)
        result['gain_possible'] += int(gain > 0)
        result['free_to_danger_possible'] += int(free_gain > 0)
        result['max_danger_gain'] += gain
        result['max_danger_loss'] += loss
        result['max_free_to_danger'] += free_gain
    return result


def panel(keep, baseline, chosen, pools, labels):
    pools = [(h, a) for h, a in pools if keep[h]]
    prior = baseline & keep[:, None]
    before = judge.counts(prior, labels)
    oracle = opportunity(baseline, pools, labels)
    methods = {}
    for name, mask in chosen.items():
        use = mask & keep[:, None]
        after = judge.counts(use, labels)
        lost = judge.counts(prior & ~use, labels)
        gained = judge.counts(use & ~prior, labels)
        delta = {k: after[k] - before[k] for k in labels}
        check(lost['n'] == gained['n'] and
              -oracle['max_danger_loss'] <= delta['danger'] <= oracle['max_danger_gain'],
              'locked accounting')
        methods[name] = dict(selected=after, replaced=lost['n'], lost=lost, gained=gained, net=delta,
                             changed_groups=sum(not np.array_equal(mask[h, a], baseline[h, a])
                                                for h, a in pools))
    return dict(oracle=oracle, methods=methods)


def locked(fit, owners, prior_cases):
    ids, folds, linked, quiet, labels, _, length = judge.align(fit, owners)
    lookup = {int(h): i for i, h in enumerate(ids)}
    baseline = np.zeros_like(quiet)
    for h, a in prior_cases:
        baseline[lookup[h], a] = True
    check(baseline.sum() == len(prior_cases) and not (baseline & ~quiet).any(), 'RGB-D eligibility')
    pools = list(groups(quiet, length))
    keys = judge.tie_keys(ids, quiet.shape[1]).reshape(quiet.shape)
    chosen = {m: allocate(fit[m], baseline, pools, keys) for m in METHODS}
    check(np.array_equal(chosen['rgbd'], baseline), 'RGB-D replay')
    cases = {}
    for name, mask in chosen.items():
        check(np.array_equal(mask[:, :2], baseline[:, :2]) and not (mask & ~quiet).any()
              and all(mask[h, a].sum() == baseline[h, a].sum() for h, a in pools),
              'per-pool budget ' + name)
        h, a = np.where(mask)
        cases[name] = np.column_stack([ids[h], a]).tolist()
    splits = dict(all=np.ones_like(linked), remote=~linked)
    for k in judge.FOLDS:
        splits[f'fold{k}'] = folds == k
        splits[f'remote_fold{k}'] = (folds == k) & ~linked
    panels = {name: panel(keep, baseline, chosen, pools, labels) for name, keep in splits.items()}
    return dict(panels=panels, cases=cases)


def report(fit, owners, prior):
    result = judge.report(fit, owners, METHODS)
    for name in BASE:
        check(result['top5_cases'][name] == prior[name], 'M25 top5 replay ' + name)
    result['locked'] = locked(fit, owners, prior['rgbd'])
    return result


def main(out, fit, owners, prior):
    pins, reference = receipts(out, fit, owners, prior)
    with np.load(fit/'cases.npz') as f, np.load(owners/'cases.npz') as o:
        result = report(f, o, reference)
    with (out/'done.json').open('x') as fp:
        json.dump(dict(**pins, data=judge.wide.DATA, methods=METHODS, script=digest(Path(__file__)),
                       **result, scope='Offline development only. No policy change. Unlocked metrics '
                       'follow M25 including per-fold budgets, hash ties and post hoc ROC. Locked '
                       'holds RGB-D top5 dispatches 0/1 fixed and preserves count per history and '
                       'ALT length rounded to 5 decimals in metres. Only silent ALT dispatches >=2 '
                       'compete, descending score then M25 hash. Cases are [M3 history, dispatch]. '
                       'Lost/gained include every removed/added alert. Net is relative to RGB-D. '
                       'Remote and fold panels slice the same selections. Oracle uses labels only '
                       'after allocation. Zero/full quota and movable partition all silent ALT pools. '
                       'Other oracle counts concern movable pools and may overlap. Danger gain/loss '
                       'allow CONTACT exchanges. Free-to-danger only replaces selected FREE.'),
                  fp, separators=(',', ':'), allow_nan=False)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
