"""M5. Score sealed F3 training-side out-of-fold clearance and alarm predictions.

python -B -m experiments.E4_68M_relations.curve_score OUT PREP TARGET OWNERS TRAIN GROUP DATA

OUT/dependencies must pin TRAIN/done.json. Only done.json is shareable.
"""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations import score
from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from experiments.E4_68L_evidence import dual
from . import contrast_grid, wide, wide_score, witness_fit, witness_score
from .curve_model import ARMS

SEEDS = witness_score.SEEDS
THRESHOLD = .5
FIXED_FROM = '716576435c3d532d1537a86f9591968847aabc2708a6a7d7ac77993ff95729ad'
CAPTURE = '13c313a355346239480288a86f85919383a2248ecda93ccdeb006ab00536df54'


def inputs(out, prep, target, owners, train):
    """Replay M4 input checks with M5's arm roster and retain active intervals."""
    manifest = train/'done.json'
    entries = [s.split(None, 1) for s in (out/'dependencies').read_text().splitlines()]
    pin = digest(manifest)
    check([p for p, name in entries if Path(name) == manifest] == [pin], 'training receipt')
    meta = json.loads(manifest.read_bytes())
    view = json.loads((prep/'done.json').read_bytes())
    check(meta['arms'] == list(ARMS) and meta['seeds'] == list(SEEDS)
          and meta['group'] == wide.GROUP and meta['dataset'] == wide.DATA
          and meta['fixed_from'] == FIXED_FROM and meta['steps'] == wide.STEPS
          and meta['field'] == witness_fit.FIELD and meta['geo'] == witness_fit.GEO
          and meta['capture'] == CAPTURE
          and meta['target'] == wide.TARGET == digest(target)
          and meta['owners'] == wide.OWNERS == digest(owners)
          and meta['public'] == view['public'] == witness_score.PUBLIC == digest(prep/'public.npz')
          and {f'{a}_{s}.npz' for a in ARMS for s in SEEDS} <= meta['files'].keys(),
          'training or input identity')
    with np.load(prep/'public.npz') as z:
        action = z['action']
    with np.load(target) as t, np.load(owners) as o:
        labels = score.labels(t)
        bounds = o['active']
        fixed, active, _ = dual.classify(dict(active=bounds, fixed=o['fixed']), t)
    check(not ((fixed == 'REVIEW') | (active == 'REVIEW')).any(), 'unresolved source')
    code = (fixed == 'BLOCK').astype(np.int64) + 2*(active == 'BLOCK')
    check(np.array_equal(code > 0, labels['y']) and np.bincount(code.ravel()).tolist()
          == [981, 249, 54, 42] and labels['contact'].sum() == 4, 'source census')
    available = (labels['aux'] == 1).any(-1)
    check(available.sum() == 95 and (code[available] >= 2).all(), 'sampled active support')
    return pin, meta, action, labels, code, bounds, dual.enumerate_cases(fixed, active, action)


def read(path, pin):
    check(digest(path) == pin, 'prediction hash '+path.name)
    shapes = dict(gap=(), fixed=(), state=(4,), risk=(), support=(score.SIZE,))
    with np.load(path) as z:
        row = {k: z[k] for k in shapes}
    check(all(v.shape == (*score.SHAPE, *shapes[k]) and v.dtype == np.float32
              and np.isfinite(v).all() for k, v in row.items()), 'prediction shape, type or values')
    p, risk = row['state'].astype(float), row['risk']
    check(((p >= 0) & (p <= 1)).all() and ((risk >= 0) & (risk <= 1)).all()
          and np.allclose(p.sum(-1), 1., atol=1.e-6, rtol=0)
          and np.allclose(1.-p[..., 0], risk, atol=1.e-6, rtol=0), 'joint distribution')
    fixed = np.exp(-np.logaddexp(0., -row['fixed'].astype(float)))
    check(np.allclose(p[..., 1]+p[..., 3], fixed, atol=1.e-6, rtol=0)
          and np.allclose(fixed, fixed[::3].repeat(3, 0), atol=1.e-5, rtol=0),
          'fixed marginal or history drift')
    row['fixed_prob'] = fixed
    return row


def predictions(train, files, arm, frozen):
    """Check identical logits per seed. Average probabilities before thresholding."""
    totals = {}
    for seed in SEEDS:
        key = f'{arm}_{seed}.npz'
        row = read(train/key, files[key])
        logit = row.pop('fixed')
        check(np.array_equal(frozen.setdefault(seed, logit), logit), 'changed fixed logits')
        for k, value in row.items():
            if k not in totals:
                totals[k] = np.zeros_like(value, dtype=float)
            totals[k] += value
        yield str(seed), row
    yield 'mean', {k: (v/len(SEEDS)).astype(np.float32) for k, v in totals.items()}


def roster(action, code, sets, component):
    groups = np.arange(len(code))//3
    check(np.array_equal(component, component[::3].repeat(3)), 'cross-component event')
    pairs = wide_score.comparisons(action, code > 0, groups)
    active = wide_score.comparisons(action, code >= 2, groups)
    siblings, quads = sets
    release = [(q['h'], q['a'], q['k'], q['a']) for q in siblings if q['release']]
    pairs['release'] = np.asarray(release, int).reshape(-1, 4)
    check(set(map(tuple, active['swap'])) == set(map(tuple, pairs['swap'])) | set(release),
          'activity flip coverage')
    pairs['active_alt'] = active['alt']
    for key in ('same', 'reverse'):
        rows = dual.layers(quads)[key]
        pairs[key] = np.array([[q[k] for k in ('h', 'a', 'k', 'b')] for q in rows], int).reshape(-1, 4)
    return pairs


def alarm_values(code, contact, pairs, alarm):
    """Units are candidate actions, oriented pairs and four-cell combinations."""
    y = code > 0
    h, a = np.indices(code.shape)
    values = {}
    for name, mask, error in [('miss', y, ~alarm), ('false_free', ~(y | contact), alarm),
                              ('false_contact', contact, alarm)]:
        for prefix, use in [('', mask), ('original_', mask & (a == 0))]:
            values[prefix+name] = h[use], error[use]
    for state, name in enumerate(('fixed', 'active', 'dual'), 1):
        mask = code == state
        values[name+'_miss'] = h[mask], ~alarm[mask]
    for name in ('swap', 'alt'):
        i, x, j, z = pairs[name].T
        values[name+'_both'] = i, alarm[i, x] & ~alarm[j, z]
    i, x, j, z = pairs['release'].T
    values['release_keep'] = i, alarm[i, x] & alarm[j, z]
    values['release_lose'] = i, alarm[i, x] & ~alarm[j, z]
    for name in ('same', 'reverse'):
        i, x, j, z = pairs[name].T
        bad, good = (i, j) if name == 'same' else (j, i)
        values[name+'_four'] = i, alarm[i, x] & alarm[j, x] & alarm[bad, z] & ~alarm[good, z]
    return values


def support_scores(aux, logits, alarm):
    """Rank the entire last frame before matching sampled synchronous positives."""
    picks = score.top_four(logits)
    positive = aux == 1
    rank = score.rank(positive, picks)
    use = positive.any(-1)
    history = np.where(use)[0]
    values = {}
    for n, hit in [(1, rank == 1), (4, rank > 0)]:
        values[f'hit{n}'] = history, hit[use]
        values[f'joint{n}'] = history, (alarm & hit)[use]
    return values, picks, rank


def measurements(code, labels, pairs, prediction):
    risk = prediction['risk'].astype(float)
    gap = prediction['gap']
    active = prediction['state'][..., 2:].sum(-1, dtype=float)
    alarm, fixed = risk >= THRESHOLD, prediction['fixed_prob'] >= THRESHOLD
    native = gap < np.float32(-dual.TOL)
    union = fixed | native
    record = dict(risk=risk, gap=gap, state=prediction['state'], fixed_prob=prediction['fixed_prob'],
                  active=active, alarm=alarm, native=native, union=union)
    values = alarm_values(code, labels['contact'], pairs, alarm)
    aux = alarm_values(code, labels['contact'], pairs, union)
    support, record['picks'], record['rank'] = support_scores(labels['aux'], prediction['support'], alarm)
    values.update(support)
    h = np.indices(code.shape)[0]
    for key, loss in [('brier', (risk-(code > 0))**2), ('active_brier', (active-(code >= 2))**2)]:
        values[key] = h.ravel(), loss.ravel()
        values['original_'+key] = h[:, 0], loss[:, 0]
    for name in ('swap', 'alt'):
        i, a, j, b = pairs[name].T
        values[name+'_win'] = i, risk[i, a] > risk[j, b]
        values[name+'_tie'] = i, risk[i, a] == risk[j, b]
    for source, strength, flag in [('native', -gap, native), ('active', active, active >= THRESHOLD)]:
        for name in ('swap', 'release', 'active_alt'):
            i, a, j, b = pairs[name].T
            direction = strength[i, a] > strength[j, b]
            flip = flag[i, a] & ~flag[j, b]
            values[name+'_'+source+'_win'] = i, direction
            values[name+'_'+source+'_tie'] = i, strength[i, a] == strength[j, b]
            values[name+'_'+source+'_flip'] = i, flip
            if name == 'release':
                values['release_'+source+'_kept'] = i, flip & values['release_keep'][1]
                aux['release_'+source+'_kept'] = i, flip & aux['release_keep'][1]
        for name in ('same', 'reverse'):
            i, a, j, b = pairs[name].T
            bad, good = (i, j) if name == 'same' else (j, i)
            both = (strength[i, a] > strength[j, a]) & (strength[bad, b] > strength[good, b])
            correct = flag[i, a] & ~flag[j, a] & flag[bad, b] & ~flag[good, b]
            values[name+'_'+source+'_win'] = i, both
            values[name+'_'+source+'_flip'] = i, correct
            values[name+'_'+source+'_joint'] = i, correct & values[name+'_four'][1]
            aux[name+'_'+source+'_joint'] = i, correct & aux[name+'_four'][1]
    return values, aux, record


def component_sums(values, component):
    ids, index = np.unique(component, return_inverse=True)
    totals = {}
    for key, (h, outcome) in values.items():
        where = index[h]
        n = np.bincount(where, minlength=len(ids))
        total = np.bincount(where, weights=outcome.astype(float), minlength=len(ids))
        totals[key] = n, total
    return totals


def intervals(gap, bounds, action, component):
    """Leave each event intact. Ambiguous intervals count towards MAE and coverage."""
    overall = contrast_grid.stats(gap, bounds, action)
    parts = []
    for c in np.unique(component):
        rows = component == c
        parts.append(contrast_grid.stats(gap[rows], bounds[rows], action[rows]))
    totals = {}
    for name, raw in overall.items():
        rows = [p[name] for p in parts]
        n = np.array([r['n'] for r in rows])
        sign_n = np.array([r['sign_n'] for r in rows])
        check(n.sum() == raw['n'] and sign_n.sum() == raw['sign_n'], 'interval census')
        for key in ('covered', 'correct', 'wrong', 'ties', 'mae_m', 'zero_mae_m'):
            denom = sign_n if key in ('correct', 'wrong', 'ties') else n
            total = np.array([r[key] for r in rows])
            if key.endswith('mae_m'):
                total = total*n
            totals[name+'_'+key] = denom, total
    return overall, totals


def leave_one(n, total):
    """Range of supported macro means after dropping one whole component, without refits."""
    use = n > 0
    means = total[use]/n[use]
    if len(means) < 2:
        return None
    remaining = (means.sum()-means)/(len(means)-1)
    return [float(remaining.min()), float(remaining.max())]


def summarize(totals):
    micro, macro, ranges, denom, private = {}, {}, {}, {}, {}
    for key, (n, total) in totals.items():
        valid = n > 0
        denom[key] = dict(n=int(n.sum()), components=int(valid.sum()))
        private[key] = dict(n=n.tolist(), total=total.tolist())
        macro[key] = score.mean(total[valid]/n[valid])
        ranges[key] = leave_one(n, total)
        if key.endswith(('brier', '_mae_m')):
            micro[key] = float(total.sum()/n.sum()) if n.sum() else None
        else:
            micro[key] = int(total.sum())
    return dict(micro=micro, macro=macro, leave_one=ranges), denom, private


def paired(new, old, current, previous, component):
    """Curve minus control. Preserve component counts even when changes cancel."""
    ids, index = np.unique(component, return_inverse=True)
    summary, details = {}, {}
    for key, (n, first) in current.items():
        other_n, second = previous[key]
        check(np.array_equal(n, other_n), 'unmatched component counts')
        diff = first-second
        valid = n > 0
        delta = diff[valid]/n[valid]
        row = dict(macro_delta=score.mean(delta), leave_one=leave_one(n, diff),
                   negative=int((delta < 0).sum()), positive=int((delta > 0).sum()),
                   zero=int((delta == 0).sum()))
        detail = dict(delta_sum=diff.tolist())
        if key in new:
            h, outcome = new[key]
            ref, baseline = old[key]
            check(np.array_equal(h, ref), 'unmatched units')
            change = outcome.astype(float)-baseline
            # A tie is not necessarily an improvement over the previous ordering.
            if not key.endswith('_tie'):
                if key.endswith(('brier', *wide_score.ERRORS, '_lose')):
                    change = -change
                for field, mask in [('gain', change > 0), ('loss', change < 0)]:
                    counts = np.bincount(index[h[mask]], minlength=len(ids))
                    row[field] = int(counts.sum())
                    detail[field] = counts.tolist()
        summary[key], details[key] = row, detail
    return summary, details


def report(train, meta, action, labels, code, bounds, sets, component):
    pairs = roster(action, code, sets, component)
    methods, auxiliary, fixed_only, denominators = {}, {}, {}, {}
    cases = dict(code=code, contact=labels['contact'], aux=labels['aux'], component=component,
                 bounds=bounds, **pairs)
    frozen, reference, changes, details, comparisons = {}, {}, {}, {}, {}
    for arm in ARMS:
        methods[arm], auxiliary[arm] = {}, {}
        if arm != 'curve':
            comparisons[arm], changes[arm] = {}, {}
        for seed, prediction in predictions(train, meta['files'], arm, frozen):
            values, union, record = measurements(code, labels, pairs, prediction)
            tag = f'{arm}_{seed}'
            cases.update({tag+'_'+k: v for k, v in record.items()})
            grid, sums = intervals(record['gap'], bounds, action, component)
            sums.update(component_sums(values, component))
            other = component_sums(union, component)
            details[tag] = {}
            for name, totals, target in [('methods', sums, methods[arm]),
                                         ('auxiliary', other, auxiliary[arm])]:
                target[seed], support, details[tag][name] = summarize(totals)
                check(denominators.setdefault(name, support) == support, 'changed denominators')
            methods[arm][seed]['intervals'] = grid
            combined = {**values, **{'union_'+k: v for k, v in union.items()}}
            grouped = {**sums, **{'union_'+k: v for k, v in other.items()}}
            if arm == 'curve':
                reference[seed] = combined, grouped
                fixed = record['fixed_prob'] >= THRESHOLD
                base = alarm_values(code, labels['contact'], pairs, fixed)
                fixed_only[seed], support, details[tag]['fixed_only'] = summarize(
                    component_sums(base, component))
                check(denominators.setdefault('fixed_only', support) == support, 'fixed denominators')
            else:
                new, current = reference[seed]
                comparisons[arm][seed], changes[arm][seed] = paired(
                    new, combined, current, grouped, component)
            if seed == 'mean':
                print(arm, methods[arm][seed]['micro'], flush=True)
    for seed, logit in frozen.items():
        cases[f'fixed_logit_{seed}'] = logit
    summary = dict(methods=methods, auxiliary=auxiliary, fixed_only=fixed_only,
                   denominators=denominators, paired=comparisons)
    private = dict(ids=np.unique(component).tolist(), measurements=details)
    return summary, private, changes, cases


def main(out, prep, target, owners, train, group, data):
    component = witness_score.components(group, data)
    pin, meta, action, labels, code, bounds, sets = inputs(out, prep, target, owners, train)
    summary, details, changes, cases = report(
        train, meta, action, labels, code, bounds, sets, component)
    denom = summary['denominators']['methods']
    check([denom[k]['n'] for k in ('miss', 'false_free', 'false_contact', 'swap_win', 'alt_win',
          'release_keep', 'same_four', 'reverse_four', 'hit4', 'double_mae_m')]
          == [345, 977, 4, 90, 208, 18, 21, 13, 95, 624], 'F3 reference counts')
    files = wide_score.save_private(out, details, changes, cases)
    seal(out, **summary, train=pin, files=files, script=digest(Path(__file__)),
         sources={k: meta[k] for k in ('public', 'owners', 'target', 'dataset', 'group',
                                         'fixed_from', 'capture', 'field', 'geo', 'steps')},
         seeds=SEEDS, arms=ARMS, components=len(np.unique(component)),
         threshold=THRESHOLD, native_threshold_m=-dual.TOL,
         scope='F3 train-only grouped out-of-fold estimates. No execution or permission. '
               'Only done.json is public. Component sums and predictions are private.',
         averaging='Mean seed probabilities, gap in metres and last-frame logits before decisions '
                   'and ranks. Micro counts except Brier and MAE means. Macro averages component '
                   'rates with support. Leave_one gives macro extrema dropping one component '
                   'without refitting. Null when fewer than two components contribute.',
         interval='Distance to closed active intervals. Delta changes history within event. '
                  'Double contrasts two equal-length ALT actions. Strict signs require intervals '
                  'excluding zero. Wrong and ties are separate. Zero MAE scores a constant zero.',
         decisions='Methods use calibrated union probability >= 0.5. Auxiliary uses fixed-only '
                   'probability >= 0.5 OR native gap < -0.001 m. Fixed_only omits the gap. '
                   'Original is dispatch 0. Source-specific misses use the overall alarm.',
         pairs='Swap changes history at the same action. Alt changes equal-length ALT action. '
               'Win requires strictly higher risk or smaller gap at the hazardous endpoint. '
               'Both requires two correct alarms. Active_alt uses active hazard labels. '
               'Release changes dual to fixed only. Keep requires both alarms and lose counts '
               'the first alarm alone. Native uses the gap, active the marginal >= 0.5. '
               'Flip requires both active labels correct. Kept also requires both total alarms. '
               'Same and reverse are four-cell combinations with a second action changing hazard '
               'in the same or opposite direction. Four requires four correct total alarms, '
               'joint requires both four and four correct activity labels.',
         localization='Only candidates with a sampled active synchronous point at frame 48 vote. '
                      'Rank all tiles before matching aux == 1. Joint1/4 also require a total alarm.',
         transfers='Curve minus named control. Union prefix compares auxiliary alarms. Negative, '
                   'zero and positive count supported component deltas. Gain and loss count matched '
                   'units improving or worsening on Brier, errors or successes. Ties and aggregate '
                   'intervals report component changes only.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
