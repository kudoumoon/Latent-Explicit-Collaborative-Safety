"""M4. Score sealed F3 train predictions, with the expanded train-only component map.

python -B -m experiments.E4_68M_relations.witness_score OUT PREP TARGET OWNERS TRAIN GROUP DATA
OWNERS is the source-interval file. Only done.json is shareable. A point label
refers to measured samples at one address, never to an entire path or permission.
"""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations import score
from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.compare import PUBLIC
from experiments.E4_68G_relations.feedback import seal
from experiments.E4_68L_evidence import dual
from . import evaluate, partition, wide, wide_score
from .witness import ARMS

SEEDS = wide_score.SEEDS


def components(group, data):
    """Fold numbers alone cannot identify components. Replay the sealed split."""
    check(digest(group/'done.json') == wide.GROUP and digest(data/'done.json') == wide.DATA,
          'partition editions')
    meta = json.loads((data/'done.json').read_bytes())
    split = json.loads((group/'done.json').read_bytes())
    check(meta['split'] == 'train' and split['prepared'] == wide.DATA
          and digest(data/'targets.npz') == meta['targets']
          and digest(group/'partition.npz') == split['files']['partition.npz'], 'partition files')
    with np.load(data/'targets.npz') as z:
        columns = {k: z[k] for k in partition.COLUMNS}
    fold, linked, masks = partition.design(columns)
    expected = dict(fold=fold, linked=linked, **{k: np.stack([m[k] for m in masks]) for k in masks[0]})
    with np.load(group/'partition.npz') as z:
        check(all(np.array_equal(z[k], v) for k, v in expected.items()), 'partition replay')
    component = columns['component'][:39]
    check(np.array_equal(columns['family'] == 3, np.arange(195) < 39)
          and np.array_equal(columns['group'][:39], np.arange(39)//3)
          and len(np.unique(component)) == 11, 'F3 components')
    return component


def inputs(prep, target, owners, train):
    meta = json.loads((train/'done.json').read_bytes())
    view = json.loads((prep/'done.json').read_bytes())
    check(meta['arms'] == list(ARMS) and meta['seeds'] == list(SEEDS)
          and meta['group'] == wide.GROUP and meta['dataset'] == wide.DATA
          and meta['target'] == wide.TARGET == digest(target)
          and meta['owners'] == wide.OWNERS == digest(owners)
          and meta['public'] == view['public'] == PUBLIC == digest(prep/'public.npz'),
          'training or input identity')
    with np.load(prep/'public.npz') as z:
        action = z['action']
    with np.load(target) as t, np.load(owners) as o:
        labels = score.labels(t)
        fixed, active, _ = dual.classify({k: o[k] for k in ('fixed', 'active')}, t)
    check(not ((fixed == 'REVIEW') | (active == 'REVIEW')).any(), 'unresolved source')
    code = (fixed == 'BLOCK').astype(np.int64) + 2*(active == 'BLOCK')
    sets = dual.enumerate_cases(fixed, active, action)
    return meta, action, labels, code, sets


def local_predictions(folder, arm, seed):
    """evaluate.read checks each file's hash before any local arrays are consumed."""
    path = folder/f'{arm}_{seed}.npz'
    with np.load(path) as z:
        logits = {key: z[key] for key in ('point', 'avail')}
    check(all(v.shape == (*score.SHAPE, score.SIZE) and v.dtype == np.float32
              and np.isfinite(v).all() for v in logits.values()), 'local logits')
    if arm == 'unbound':
        with np.load(folder/f'witness_{seed}.npz') as ref, np.load(path) as cur:
            check(all(np.array_equal(v, ref[k]) for k, v in logits.items())
                  and np.array_equal(cur['site'], ref['site']), 'unbound changed local logits')
    return {k: np.exp(-np.logaddexp(0., -v.astype(float))) for k, v in logits.items()}


def predictions(folder, meta, arm):
    totals = {}
    for seed, risk, state, picks in evaluate.read(folder, meta, arm):
        if seed == 'mean':
            local = {k: v/len(SEEDS) for k, v in totals.items()}
        else:
            local = local_predictions(folder, arm, seed)
            for k, v in local.items():
                if k not in totals:
                    totals[k] = np.zeros_like(v)
                totals[k] += v
        yield seed, risk, state, picks, local


def pair_index(aux, rows):
    """One unit per unordered pair and fixed counterpart. Orient each shared block 1 to 0."""
    units = np.asarray(rows, dtype=int).reshape(-1, 4)
    i, a, j, b = units.T
    # Unknown (-1) versus 0 or 1 is never an eligible contrast.
    left, right = aux[i, a], aux[j, b]
    unit, tile = np.nonzero((left >= 0) & (right >= 0) & (left != right))
    pos = left[unit, tile] == 1
    first = np.ravel_multi_index((i[unit], a[unit], tile), aux.shape)
    second = np.ravel_multi_index((j[unit], b[unit], tile), aux.shape)
    return units, unit, np.where(pos, first, second), np.where(pos, second, first)


def local_roster(aux, action, group):
    """Same-action swaps are within an event, never across events in one component."""
    histories, actions = aux.shape[:2]
    i, j = np.where(np.triu(group[:, None] == group, 1))
    swap = [(h, a, k, a) for h, k in zip(i, j) for a in range(actions)]
    a, b = np.triu_indices(actions, 1)
    change = [(h, x, h, y) for h in range(histories) for x, y in zip(a, b)]
    alt = [(h, x, h, y) for h in range(histories) for x, y in score.equal_alt(action[h])]
    return {k: pair_index(aux, v) for k, v in [('swap', swap), ('action', change), ('alt', alt)]}


def compare_local(index, point, risk, y, component):
    """Average over eligible blocks first, then units, then nonempty components."""
    pairs, unit, pos, neg = index
    diff = point.flat[pos] - point.flat[neg]
    n = np.bincount(unit, minlength=len(pairs))
    keep = n > 0
    margin = np.bincount(unit, weights=diff, minlength=len(pairs))[keep]/n[keep]
    i, a, j, b = pairs[keep].T
    comp = component[i]
    check((comp == component[j]).all(), 'cross-component pair')
    by = [float(margin[comp == k].mean()) for k in np.unique(comp)]
    rates = [float((margin[comp == k] > 0).mean()) for k in np.unique(comp)]
    # The physical outcome can be equal even where local labels differ.
    flip = y[i, a] != y[j, b]
    bad = np.where(y[i, a], risk[i, a], risk[j, b])[flip]
    good = np.where(y[i, a], risk[j, b], risk[i, a])[flip]
    order = bad > good
    both = (bad >= .5) & (good < .5)
    local_win = margin[flip] > 0
    outcome = dict(n=int(flip.sum()), local_win=int(local_win.sum()), order=int(order.sum()),
                   both=int(both.sum()), local_and_order=int((local_win & order).sum()),
                   local_and_both=int((local_win & both).sum()))
    # M4's training loss separates the two directions when different blocks
    # flip in opposite directions in the same history/action pair.
    direction = 2*unit + (pos > neg)
    ids, counts = np.unique(direction, return_counts=True)
    directed = np.bincount(direction, weights=diff)[ids]/counts
    directed_components = component[pairs[ids//2, 0]]
    directed_by = [float(directed[directed_components == k].mean()) for k in np.unique(comp)]
    result = dict(possible=len(pairs), blocks=score.ordering(diff), units=score.ordering(margin),
                  components=score.ordering(by), macro_win_rate=score.mean(rates), flip=outcome,
                  directed=score.ordering(directed), directed_components=score.ordering(directed_by))
    values = dict(win=(i, margin > 0), tie=(i, margin == 0),
                  flip_win=(i[flip], local_win), flip_order=(i[flip], order),
                  flip_both=(i[flip], both), flip_joint=(i[flip], local_win & both))
    return result, values


def calibration(aux, point, avail):
    """The availability head predicts annotation support, not occupancy."""
    def error(v, mask, truth):
        return dict(n=int(mask.sum()), brier=score.mean((v[mask]-truth)**2))

    return dict(point_positive=error(point, aux == 1, 1), point_negative=error(point, aux == 0, 0),
                avail_known=error(avail, aux >= 0, 1), avail_unknown=error(avail, aux < 0, 0))


def fixed_check(state, reference):
    fixed = state[..., 1]+state[..., 3]
    within = float(np.ptp(fixed.reshape(-1, 3, fixed.shape[1]), axis=1).max())
    across = float(np.max(np.abs(fixed-reference)))
    check(max(within, across) < 1.e-5, 'shared fixed marginal changed')
    return dict(history_max=within, witness_max=across)


def report(train, meta, action, labels, code, sets, component):
    y, contact, aux = (labels[k] for k in ('y', 'contact', 'aux'))
    group = np.arange(len(y))//3
    pairs = wide_score.comparisons(action, y, group)
    roster = local_roster(aux, action, group)
    all_rows = np.ones(len(y), bool)
    cases = dict(code=code, contact=contact, component=component, aux=aux)
    methods, details, changes, versus = {}, {}, {}, {}
    reference, fixed, all_fixed = {}, {}, {}
    for arm in ARMS:
        methods[arm] = {}
        if arm != 'witness':
            changes[arm] = {}
        for seed, risk, state, picks, local in predictions(train, meta, arm):
            marginal = state[..., 1]+state[..., 3]
            all_fixed.setdefault(seed, []).append(marginal)
            if arm == 'witness':
                fixed[seed] = marginal
            stats = evaluate.metrics(code, labels, action, sets, risk, state, picks)
            stats['fixed_check'] = fixed_check(state, fixed[seed])
            stats['local'] = calibration(aux, **local)
            values, rank = wide_score.measurements(labels, pairs, labels, risk, picks)
            for key, index in roster.items():
                result, units = compare_local(index, local['point'], risk, y, component)
                stats['local'][key] = result
                values.update({f'local_{key}_{k}': v for k, v in units.items()})
            tag = f'{arm}_{seed}'
            _, _, details[tag] = wide_score.summarize(values, component, all_rows)
            methods[arm][seed] = stats
            if arm == 'witness':
                reference[seed] = values
            else:
                new = reference[seed]
                changes[arm][seed] = dict(
                    overall=wide_score.paired(new, values, component, all_rows),
                    components=[wide_score.paired(new, values, component, component == c)
                                for c in np.unique(component)])
            if seed == 'mean':
                cases.update({arm+'_'+k: v for k, v in dict(
                    risk=risk, state=state, picks=picks, rank=rank, **local).items()})
                cases[arm] = risk >= .5
                if arm != 'witness':
                    versus[arm] = evaluate.contrast(code, contact, cases['witness'], cases[arm])
                print(arm, stats['miss'], stats['free'], stats['paired'], flush=True)
    for seed, values in all_fixed.items():
        across = float(np.ptp(np.stack(values), axis=0).max())
        check(across < 1.e-5, 'fixed drift between controls')
        methods['witness'][seed]['fixed_check']['all_arms_max'] = across
    return methods, versus, changes, details, cases


def main(out, prep, target, owners, train, group, data):
    component = components(group, data)
    meta, action, labels, code, sets = inputs(prep, target, owners, train)
    methods, versus, changes, details, cases = report(
        train, meta, action, labels, code, sets, component)
    files = wide_score.save_private(out, details, changes, cases)
    seal(out, methods=methods, versus=versus,
         paired={k: v['mean']['overall'] for k, v in changes.items()},
         train=digest(train/'done.json'), script=digest(Path(__file__)), files=files,
         sources={k: meta[k] for k in ('public', 'owners', 'target', 'dataset', 'group')},
         seeds=SEEDS, arms=ARMS, threshold=.5, components=len(np.unique(component)),
         scope='F3 training-side OOF. No execution or passage decision. Only done.json is public.',
         averaging='Seed probabilities before decisions and local contrasts. Mean site logits for ranks.',
         local='Point Brier only where labelled. Avail predicts annotation support. Paired margins '
               'are probability at label 1 minus label 0 for the same final-frame tile, averaged '
               'within unordered pairs, then by connected component. Directed separates opposite '
               'local flips within one pair. No eligible tile means no vote. '
               'swap changes history in an event, action compares all distinct dispatches within '
               'history, alt restricts to equal-length ALTs. Flip also requires opposite path labels.',
         transfers='Witness vs each arm. versus counts added and removed alarms for every class. '
                   'paired counts repairs and regressions. Per-component transfers are private.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
