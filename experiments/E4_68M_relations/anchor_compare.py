"""M5 to M6 paired changes on the F3 training panel. No fitting or execution.

python -B -m experiments.E4_68M_relations.anchor_compare OUT TRAIN5 SCORE5 TRAIN6 SCORE6 PREP TARGET OWNERS GROUP DATA
OUT/dependencies pins the four absolute done.json paths with sha256sum.
Only done.json is shareable. The case ledger stays private.
"""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest, equal_alt
from experiments.E4_68G_relations.feedback import seal
from experiments.E4_68I_convergence.bind import save
from . import curve_score as cs
from .curve_fit import pinned


M5 = ('e32fe3c0a8a9092e97976886ff92025b8086cc05dd1ea774f1010a86feb0333d',
      '73558618a858985ed2dfec34e5e6e888cbfd5c3924744f80d015b7fad7e968b2')
STATES = ('quiet', 'reversed', 'correct', 'both_alarm')


def identity(version, pins, train, score):
    if version == 'm5':
        check(pins == M5 and 'architecture' not in train, 'original M5 required')
    else:
        check(version == 'm6' and train.get('architecture') == 'Anchored', 'Anchored M6 required')
    check(score['train'] == pins[0] and score['script'] == digest(Path(cs.__file__))
          and score['arms'] == train['arms'] == list(cs.ARMS)
          and score['seeds'] == train['seeds'] == list(cs.SEEDS)
          and score['components'] == 11 and score['threshold'] == cs.THRESHOLD
          and score['native_threshold_m'] == -cs.dual.TOL
          and score['sources'] == {k: train[k] for k in ('public', 'owners', 'target', 'dataset',
              'group', 'fixed_from', 'capture', 'field', 'geo', 'steps')}, 'unpaired score')


def replay(version, out, train, score, prep, target, owners, component):
    pin, meta, action, labels, code, bounds, sets = cs.inputs(out, prep, target, owners, train)
    pins = pin, pinned(out, score)
    archive = json.loads((score/'done.json').read_bytes())
    identity(version, pins, meta, archive)
    # cs.report verifies the 18 prediction hashes and fixed logits across all six arms.
    for folder, receipt, names in [
            (train, meta, ['training.json'] + [f'{a}_{s}_{k}.pt' for a in cs.ARMS
                                                for s in cs.SEEDS for k in range(4)]),
            (score, archive, ['cases.npz', 'components.json.gz'])]:
        for key in names:
            check(digest(folder/key) == receipt['files'][key], version+' hash '+key)
    summary, _, _, cases = cs.report(train, meta, action, labels, code, bounds, sets, component)
    check(all(archive[k] == v for k, v in summary.items()), version+' summary replay')
    with np.load(score/'cases.npz') as src:
        check(set(src.files) == set(cases), version+' ledger keys')
        for key, value in cases.items():
            stored = src[key]
            check(stored.dtype == value.dtype and np.array_equal(stored, value),
                  version+' ledger replay '+key)
    return dict(train=pin, score=pins[1], cases=archive['files']['cases.npz']), action, cases


def matched(component, correct):
    """Two rows in M5, M6 order. A gain or loss always refers to correctness."""
    old, new = correct
    check(old.shape == component.shape and correct.dtype == bool, 'unpaired outcomes')
    _, index, n = np.unique(component, return_inverse=True, return_counts=True)
    gain = np.bincount(index[new & ~old], minlength=len(n))
    loss = np.bincount(index[old & ~new], minlength=len(n))
    diff = gain-loss
    return dict(n=len(old), m5_correct=int(old.sum()), m6_correct=int(new.sum()),
                gain=int(gain.sum()), loss=int(loss.sum()), components=len(n),
                improved=int((diff > 0).sum()), worsened=int((diff < 0).sum()),
                tied=int((diff == 0).sum()), macro_delta=float((diff/n).mean()) if len(n) else None,
                leave_one=cs.leave_one(n, diff))


def candidates(code, contact, component, fixed, alarm):
    history, action = np.indices(code.shape)
    danger = code > 0
    masks = dict(danger=danger, fixed_only=code == 1, active_only=code == 2, dual=code == 3,
                 free=~(danger | contact), contact=contact)
    correct = alarm == danger

    def panel(mask):
        row = matched(component[history[mask]], correct[:, mask])
        row.update(m5_errors=row['n']-row['m5_correct'], m6_errors=row['n']-row['m6_correct'])
        return row

    return {name: dict(all=panel(mask), original=panel(mask & (action == 0)),
                       fixed_alarm=panel(mask & fixed), fixed_quiet=panel(mask & ~fixed))
            for name, mask in masks.items()}


def pair_changes(pairs, component, fixed, risk):
    i, a, j, b = pairs.T
    check(np.array_equal(component[i], component[j]), 'cross-component pair')
    win = risk[:, i, a] > risk[:, j, b]

    def state(flag):
        return 2*flag[..., i, a] + flag[..., j, b]

    base = state(fixed)
    status = state(risk >= cs.THRESHOLD)

    def panel(mask):
        ids = component[i[mask]]
        old, new = status[:, mask]
        matrix = np.bincount(4*old+new, minlength=16).reshape(4, 4)
        return dict(win=matched(ids, win[:, mask]), both=matched(ids, status[:, mask] == 2),
                    matrix=matrix.tolist())

    result = panel(np.ones(len(i), bool))
    result['by_fixed'] = {name: panel(base == k) for k, name in enumerate(STATES)}
    return result


def grid(action, bounds):
    """Build both single contrasts and their difference directly from closed intervals."""
    rows = np.array([(h+i, h+j, a, b) for h in range(0, len(action), 3)
                     for i, j in ((0, 1), (0, 2), (1, 2)) for a, b in equal_alt(action[h])])
    i, j, a, b = rows.T
    first = bounds[i, a] - bounds[j, a, ::-1]
    second = bounds[i, b] - bounds[j, b, ::-1]
    double = first - second[:, ::-1]
    intervals = np.stack((first, second, double), axis=1)
    signs = (intervals[..., 0] > 0).astype(int) - (intervals[..., 1] < 0)
    x, y = action[i, a].astype(float), action[i, b].astype(float)
    norm = np.linalg.norm(x, axis=1)*np.linalg.norm(y, axis=1)
    check((norm > 0).all(), 'zero ALT length')
    degrees = np.degrees(np.arccos(np.clip((x*y).sum(1)/norm, -1., 1.)))
    return dict(rows=rows, intervals=intervals, signs=signs, degrees=degrees)


def contrasts(table, component, gap):
    """Score each direction only where its own truth interval excludes zero."""
    i, j, a, b = table['rows'].T
    truth = table['signs']
    x, y, d = truth.T
    first = gap[:, i, a].astype(float) - gap[:, j, a]
    second = gap[:, i, b].astype(float) - gap[:, j, b]
    double = first-second
    lo, hi = table['intervals'][:, 2].T
    error = np.abs(double-np.clip(double, lo, hi))
    both = (first*x > 0) & (second*y > 0)
    right = double*d > 0

    def panel(mask):
        known_d = mask & (d != 0)
        singles = mask & (x*y != 0)
        joint = known_d & singles
        cross = [np.bincount(2*r[joint]+s[joint], minlength=4).reshape(2, 2).tolist()
                 for r, s in zip(right, both, strict=True)]
        angle = table['degrees'][mask]
        return dict(n=int(mask.sum()), components=len(np.unique(component[i[mask]])),
                    angle_range_deg=[float(angle.min()), float(angle.max())] if angle.size else None,
                    double_mae_m=error[:, mask].mean(1).tolist() if mask.any() else None,
                    double=matched(component[i[known_d]], right[:, known_d]),
                    both_singles=matched(component[i[singles]], both[:, singles]),
                    joint_n=int(joint.sum()), joint_matrix=cross)

    return dict(all=panel(np.ones(len(i), bool)), opposite=panel(x*y < 0),
                same=panel(x*y > 0), ambiguous_single=panel(x*y == 0))


def compare(old, new, action):
    for key in ('component', 'code', 'contact', 'bounds', 'alt', 'swap',
                *(f'fixed_logit_{s}' for s in cs.SEEDS)):
        check(np.array_equal(old[key], new[key]), 'M5/M6 mismatch '+key)
    component = old['component']
    fixed = old['curve_mean_fixed_prob'] >= cs.THRESHOLD
    table = grid(action, old['bounds'])
    check([len(old['alt']), len(old['swap']), len(table['rows']),
           np.count_nonzero(table['signs'][:, 2])] == [208, 90, 624, 603], 'F3 comparison census')
    cases = {k: old[k] for k in ('component', 'code', 'contact', 'alt', 'swap')}
    cases.update(table, fixed_alarm=fixed)
    methods = {}
    for arm in cs.ARMS:
        risk, gap = [np.stack([v[f'{arm}_mean_{key}'] for v in (old, new)])
                     for key in ('risk', 'gap')]
        alarm = risk >= cs.THRESHOLD
        check(not (fixed & ~alarm).any(), 'fixed alarm lost')
        cases[arm+'_risk'], cases[arm+'_gap'] = risk, gap
        methods[arm] = dict(actions=candidates(old['code'], old['contact'], component, fixed, alarm),
                            alt=pair_changes(old['alt'], component, fixed, risk),
                            swap=pair_changes(old['swap'], component, fixed, risk),
                            clearance=contrasts(table, component, gap))
    return methods, cases


def main(out, train5, score5, train6, score6, prep, target, owners, group, data):
    component = cs.witness_score.components(group, data)
    m5, action, old = replay('m5', out, train5, score5, prep, target, owners, component)
    m6, other, new = replay('m6', out, train6, score6, prep, target, owners, component)
    check(np.array_equal(action, other), 'action mismatch')
    methods, cases = compare(old, new, action)
    pin = save(out, 'cases.npz', **cases)
    seal(out, m5=m5, m6=m6, script=digest(Path(__file__)), files={'cases.npz': pin},
         scope='Post hoc paired F3 train-only OOF estimates. No execution. Only done.json is public.',
         arms=cs.ARMS, seeds=cs.SEEDS, threshold=cs.THRESHOLD, methods=methods,
         version_order=['m5', 'm6'], states=STATES,
         counts='Average probabilities and gaps before scoring. Original is action 0. Gain and loss '
                'count newly correct and newly incorrect units. Improved, worsened and tied refer '
                'to net component counts. Macro delta averages supported component accuracy changes. '
                'Leave_one drops one such component without refitting and reports the macro range.',
         pairs='Dangerous then legal. Win requires strictly higher risk, both requires correct alarms. '
               'Matrix rows M5, columns M6, in states order. By_fixed uses the same two alarms from '
               'the shared M5 fixed marginal alone. Candidate strata also use this marginal.',
         clearance='Rows i,j,a,b. Gap i minus j for each equal-length ALT, then a minus b. Opposite '
                   'and same refer to the two single signs. Intervals containing zero lack direction. '
                   'MAE in metres includes all rows. Joint matrices for M5 and M6 use rows with all '
                   'three signs known. Rows indicate double correctness, columns both single signs '
                   'correct, each false then true. Zero predictions never win on strict signs.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
