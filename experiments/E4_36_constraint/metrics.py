"""D02 paired accounting. Can rederive all decision tables from pairs.jsonl."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from .observer import LANES, METHODS
from .scene import CLASSES, GROUPS, POSE_GROUPS, layout


TRANSITIONS = ('PP', 'PA', 'AP', 'AA')


def binary(state):
    return state.translate(str.maketrans('FC', 'AA'))


def census(rows):
    groups = {key: [] for key in GROUPS}
    unique = set()
    for r in rows:
        group, seed, h, s = r['group'], r['seed'], r['h'], r['s']
        key = (group, seed, h, s)
        if (key in unique or h not in (0, 1) or s not in LANES or
                (r['family'], r['slot']) != layout(seed) or
                (group == 'dynamic' and r['family'] != 'door')):
            raise ValueError(f'invalid or repeated pair {key}')
        if any(len(r[k]) != 2 or set(r[k]) - set('PFC' if k == 'truth' else 'PFCU')
               for k in ('truth', 'both', 'left', 'hold')):
            raise ValueError('state alphabet mismatch')
        if r['hold'] != r['both'][0] * 2:
            raise ValueError('history control mismatch')
        unique.add(key)
        groups[group].append(r)
    count = sum(not g.startswith('corrected_') for g, *_ in unique)
    if count != 4116 or len(unique) != 5460:
        raise ValueError(f'incomplete ledger {count}/{len(unique)}')
    for name, records in groups.items():
        if name != 'dynamic' and Counter(r['truth'][0] for r in records) != dict(P=212, F=116, C=8):
            raise ValueError(f'history counts {name}')
        changed = name == 'half' or name.endswith('edit') or name == 'dynamic'
        expected = ((32, 26, 26, 0) if name == 'dynamic' else
                    (88, 124, 124, 0) if changed else (212, 0, 0, 124))
        actual = Counter(binary(r['truth']) for r in records)
        if tuple(actual[k] for k in TRANSITIONS) != expected:
            raise ValueError(f'true transitions {name}: {actual}')
        if changed:
            for family, total in zip(CLASSES, (42, 26, 14, 42), strict=True):
                if name == 'dynamic' and family != 'door':
                    continue
                counts = Counter(binary(r['truth']) for r in records if r['family'] == family)
                if counts['PA'] != total or counts['AP'] != total:
                    raise ValueError(f'transition count {name} {family}')
    return groups


def vectors(rows, method):
    """Each numerator and denominator is a Boolean mask on the exact same rows."""
    gh, gr = np.array([list(r['truth']) for r in rows]).T
    ph, pr = np.array([list(r[method]) for r in rows]).T
    total = np.ones(len(rows), bool)
    d = (ph != 'U') & (pr != 'U')
    ret = {'joint': (d, total), 'H_U': (ph == 'U', total), 'R_U': (pr == 'U', total)}
    for role, true, observed in [('H', gh, ph), ('R', gr, pr)]:
        for state in 'PFC':
            ret[role + '_coverage_' + state] = (observed != 'U', true == state)
        for state, error in [('P', 'miss'), ('A', 'reject')]:
            baseline = (true == 'P') == (state == 'P')
            wrong = ((observed == 'P') != (state == 'P')) & (observed != 'U')
            ret[role + '_' + error] = (wrong, baseline)
            ret[role + '_' + error + '_worst'] = (wrong | (observed == 'U'), baseline)
    exact_pair = d & ((ph == 'P') == (gh == 'P')) & ((pr == 'P') == (gr == 'P'))
    flip = (gh == 'P') != (gr == 'P')
    ret['full_detection'] = (exact_pair, flip)
    for label in ('PA', 'AP'):
        p = label == 'PA'
        source = (gh == 'P') == p
        target = (gr == 'P') != p
        predicted_source = (ph == 'P') == p
        predicted_target = (pr == 'P') != p
        ret['D_' + label[0]] = (d, source)
        ret['hybrid_' + label] = (predicted_target, d & source)
        ret['observed_' + label] = (predicted_target, d & predicted_source)
        ret['actual_' + label] = (target, source)
        ret['actual_on_D_' + label] = (target, d & source)
        ret['detect_' + label] = (exact_pair, source & target)
        stable = source & ~target
        ret['stable_false_' + label] = (d & predicted_source & predicted_target, stable)
        ret['stable_false_on_D_' + label] = (predicted_source & predicted_target, d & stable)
    return {key: (num & den, den) for key, (num, den) in ret.items()}


def matrices(rows, method):
    transitions = Counter((binary(r['truth']), 'U' if 'U' in r[method] else binary(r[method]))
                          for r in rows)
    outcome = [[transitions[(a, b)] for b in (*TRANSITIONS, 'U')] for a in TRANSITIONS]
    result = {'transitions': outcome}
    for j, side in enumerate(('H', 'R')):
        cases = Counter((r['truth'][j], r[method][j]) for r in rows)
        result[side] = [[cases[t, p] for p in 'PFCU'] for t in 'PFC']
    return result


def slot_weights():
    draws = np.random.default_rng(436).integers(0, 6, (10000, 6))
    return np.column_stack([(draws == i).sum(axis=1) for i in range(6)])


def interval(samples):
    valid = np.isfinite(samples)
    return dict(undefined=int((~valid).sum()),
                ci95=np.percentile(samples[valid], (2.5, 97.5)).tolist() if valid.any() else None)


def ratio(a, b):
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b != 0)


def group_stats(name, rows, method, weights, strata):
    masks = vectors(rows, method)
    slots = np.array([r['slot'] for r in rows])
    families = np.array([r['family'] for r in rows])
    seeds = np.array([r['seed'] for r in rows])
    ids = np.column_stack([slots == i for i in range(6)]).astype(int)
    nums = np.column_stack([a for a, _ in masks.values()]).astype(int)
    dens = np.column_stack([b for _, b in masks.values()]).astype(int)
    replicate = ratio(weights @ (ids.T @ nums), weights @ (ids.T @ dens))
    num, den = nums.sum(axis=0), dens.sum(axis=0)
    family_rates = []
    worst = []
    for field, data in [('family', families), ('slot', slots), ('seed', seeds)]:
        for value in np.unique(data):
            subset = data == value
            a, b = nums[subset].sum(axis=0), dens[subset].sum(axis=0)
            selected = [r for r, flag in zip(rows, subset, strict=True) if flag]
            strata.append(dict(group=name, method=method, field=field, value=value.item(),
                               n=int(subset.sum()), numerator=a.tolist(), denominator=b.tolist(),
                               **matrices(selected, method)))
            if field == 'family':
                family_rates.append(ratio(a, b))
            if field == 'seed':
                wrong = sum('U' not in r[method] and binary(r[method]) != binary(r['truth'])
                            for r in selected)
                unknown = sum('U' in r[method] for r in selected)
                worst.append((wrong, unknown, int(value)))
    rates = {}
    for idx, key in enumerate(masks):
        valid = [float(v[idx]) for v in family_rates if np.isfinite(v[idx])]
        rates[key] = dict(n=int(num[idx]), d=int(den[idx]),
                          ratio=float(num[idx] / den[idx]) if den[idx] else None,
                          equal_family=sum(valid) / 4 if len(valid) == 4 else None,
                          defined_families=len(valid), **interval(replicate[:, idx]))
    wrong, unknown, seed = max(worst)
    return dict(n=len(rows), rates=rates, **matrices(rows, method),
                worst_layout=dict(seed=seed, wrong_pair=wrong, undecided=unknown))


def summary_checks(rows):
    masks = vectors(rows, 'both')
    coverage, real_changes = {}, {}
    for state in 'PA':
        a, b = masks['D_' + state]
        coverage[state] = bool(b.any() and 5 * a.sum() >= 2 * b.sum())
    for direction in ('PA', 'AP'):
        a, b = masks['detect_' + direction]
        counts = {family: len({r['seed'] for r, ok in zip(rows, a, strict=True)
                              if ok and r['family'] == family}) for family in CLASSES}
        real_changes[direction] = dict(n=int(a.sum()), d=int(b.sum()), layouts=counts,
                                       met=bool(b.any() and a.sum() * 2 >= b.sum()
                                                and min(counts.values()) >= 3))
    wrong = sum(np.count_nonzero(masks[k][0]) for k in ('H_miss', 'H_reject', 'R_miss', 'R_reject'))
    evidence = sum(not x for r in rows for x in r['both_ok'])
    false_flip = sum(int(masks['stable_false_' + k][0].sum()) for k in ('PA', 'AP'))
    return dict(coverage=coverage, directions=real_changes, wrong_sides=int(wrong),
                invalid_witness_or_far=evidence, false_stable=false_flip,
                all_R_U=all(r['both'][1] == 'U' for r in rows))


def improvement(rows, weights):
    slot = np.array([r['slot'] for r in rows])
    contrast = np.zeros((6, 2), dtype=int)
    for col, method in enumerate(('both', 'left')):
        num, den = vectors(rows, method)['full_detection']
        contrast[:, col] = np.bincount(slot[num], minlength=6)
    total = np.bincount(slot[den], minlength=6)
    signed = contrast[:, 0] - contrast[:, 1]
    rep = ratio(weights @ signed, weights @ total)
    added = sum(b != 'U' and binary(b) != binary(t) and
                not (l != 'U' and binary(l) != binary(t))
                for r in rows for t, l, b in zip(r['truth'], r['left'], r['both'], strict=True))
    return dict(full_both=int(contrast[:, 0].sum()), full_left=int(contrast[:, 1].sum()),
                total=int(total.sum()), delta=float(signed.sum() / total.sum()),
                new_wrong_sides=added, **interval(rep),
                extra_frame=bool(20 * signed.sum() >= total.sum() and added == 0))


def decisions(groups):
    checks = {name: summary_checks(rows) for name, rows in groups.items() if name != 'dynamic'}

    def basic(check):
        return check['wrong_sides'] == 0 and check['invalid_witness_or_far'] == 0

    def main_arm(check):
        return basic(check) and all(check['coverage'].values())

    def changes(check):
        return basic(check) and all(d['met'] for d in check['directions'].values())

    primary = (all(main_arm(checks[g]) for g in ('same', 'appearance', 'edit'))
               and changes(checks['edit'])
               and all(checks[g]['false_stable'] == 0 for g in ('same', 'appearance')))
    blind = all(checks[g]['all_R_U'] for g in ('hidden_same', 'hidden_edit', 'outside', 'flat'))
    stress = {g: changes(checks[g]) if g == 'half' or g.endswith('edit') else main_arm(checks[g])
              for g in ('half', *('corrected_' + p for p in POSE_GROUPS))}
    return dict(primary=primary, blind=blind, stress=stress,
                ideal=primary and blind, next_calibration=primary and blind and all(stress.values())), checks


def summarize(rows):
    groups = census(rows)
    weights, strata = slot_weights(), []
    gates, checks = decisions(groups)
    tables = {g: {m: group_stats(g, data, m, weights, strata) for m in (*METHODS, 'hold')}
              for g, data in groups.items()}
    summary = dict(unique_pairs=4116, evaluations_per_method=len(rows),
                   matrix_axes=dict(H_and_R=['PFC', 'PFCU'],
                                    transitions=[TRANSITIONS, (*TRANSITIONS, 'U')]),
                   strata_order=list(vectors(groups['same'], 'both')),
                   bootstrap=dict(seed=436, draws=10000, blocks=6),
                   gates=gates, checks=checks, both_minus_left=improvement(groups['edit'], weights),
                   groups=tables)
    return summary, strata


if __name__ == '__main__':
    with Path(sys.argv[1]).open() as stream:
        table, _ = summarize([json.loads(line) for line in stream])
    print(json.dumps(table, sort_keys=True, separators=(',', ':'), allow_nan=False))
