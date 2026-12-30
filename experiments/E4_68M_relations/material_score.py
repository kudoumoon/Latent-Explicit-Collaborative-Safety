"""M7b. Grouped out-of-fold alarms and material diagnostics on F3 development only.

python -B -m experiments.E4_68M_relations.material_score OUT TRAIN CLOCK PREP TARGET OWNERS GROUP DATA

OUT/dependencies pins TRAIN/done.json and CLOCK/done.json. Only done.json is public.
"""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations import score
from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from experiments.E4_68G_relations.surface import view
from experiments.E4_68L_evidence import dual
from . import curve_score as cs, wide, wide_score, witness_fit, witness_score
from .curve_fit import pinned
from .material_model import ARMS
from .material_targets import FRAMES, MANIFEST

SEEDS, THRESHOLD = cs.SEEDS, cs.THRESHOLD


def material_truth(path, receipt, valid, xyz):
    """Keep only supervised centre indices. Each row has three past-minus-current vectors."""
    check(digest(path) == receipt['files']['material.npz'], 'material labels hash')
    with np.load(path) as z:
        mask, past = z['mask'], z['past']
    h, tiles = valid.shape
    check(mask.shape == (h, tiles) and mask.dtype == bool and not (mask & ~valid).any()
          and np.array_equal(mask, mask[::3].repeat(3, 0))
          and mask.sum() == receipt['usable_centres']
          and past.shape == (h, len(FRAMES), tiles, 3) and past.dtype == np.float64
          and np.isfinite(past).all() and not past.swapaxes(1, 2)[~mask].any(),
          'material supervision')
    truth = past.swapaxes(1, 2)[mask] - xyz[mask, None, :]
    return dict(valid=valid, mask=mask, displacement=truth)


def inputs(out, train, clock, prep, target, owners):
    pin, teacher = pinned(out, train), pinned(out, clock)
    meta = json.loads((train/'done.json').read_bytes())
    raw = json.loads((clock/'done.json').read_bytes())
    common = dict(group=wide.GROUP, dataset=wide.DATA, public=witness_score.PUBLIC,
                  target=wide.TARGET, owners=wide.OWNERS, pin=MANIFEST)
    expected = dict(**common, clock=teacher, architecture='Material', arms=list(ARMS),
                    seeds=list(SEEDS), steps=wide.STEPS, capture=cs.CAPTURE,
                    fixed_from=cs.FIXED_FROM, field=witness_fit.FIELD, geo=witness_fit.GEO)
    check(all(meta.get(k) == v for k, v in expected.items())
          and {f'{a}_{s}.npz' for a in ARMS for s in SEEDS} <= meta['files'].keys(),
          'training identity')
    public = prep/'public.npz'
    info = json.loads((prep/'done.json').read_bytes())
    check(all(raw[k] == v for k, v in common.items())
          and raw['order'] == meta['order'] == info['order']
          and digest(public) == info['public'] == common['public']
          and digest(target) == common['target'] and digest(owners) == common['owners'],
          'input identity')
    with np.load(public) as z:
        action = z['action']
        measured = view(z, 'cpu')
    truth = material_truth(clock/'material.npz', raw, measured.valid[:, -1].numpy(),
                           measured.xyz[:, -1].numpy())
    with np.load(target) as t, np.load(owners) as o:
        labels = score.labels(t)
        fixed, active, _ = dual.classify({k: o[k] for k in ('fixed', 'active')}, t)
    check(not ((fixed == 'REVIEW') | (active == 'REVIEW')).any(), 'unresolved source')
    code = (fixed == 'BLOCK').astype(np.int64) + 2*(active == 'BLOCK')
    supported = (labels['aux'] == 1).any(-1)
    check(np.array_equal(code > 0, labels['y']) and np.bincount(code.ravel()).tolist()
          == [981, 249, 54, 42] and labels['contact'].sum() == 4
          and supported.sum() == 95 and (code[supported] >= 2).all(), 'source census')
    sets = dual.enumerate_cases(fixed, active, action)
    return pin, meta, action, labels, code, sets, truth


def probability(logit):
    return np.exp(-np.logaddexp(0., -logit.astype(float)))


def read(path, pin):
    check(digest(path) == pin, 'prediction hash '+path.name)
    shape, n = score.SHAPE, score.SIZE
    shapes = dict(risk=shape, active=shape, fixed=shape, state=(*shape, 4), support=(*shape, n),
                  source=(shape[0], n), motion=(shape[0], len(FRAMES), n, 3))
    with np.load(path) as z:
        row = {k: z[k] for k in shapes}
    check(all(v.shape == shapes[k] and v.dtype == np.float32 and np.isfinite(v).all()
              for k, v in row.items()), 'prediction shape, type or values')
    p, risk, active = row['state'].astype(float), row['risk'], row['active']
    check(all(((v >= 0) & (v <= 1)).all() for v in (p, risk, active))
          and np.allclose(p.sum(-1), 1., atol=1.e-6, rtol=0)
          and np.allclose(1.-p[..., 0], risk, atol=1.e-6, rtol=0)
          and np.allclose(p[..., 2]+p[..., 3], active, atol=1.e-6, rtol=0), 'joint distribution')
    fixed = probability(row['fixed'])
    check(np.allclose(p[..., 1]+p[..., 3], fixed, atol=1.e-6, rtol=0)
          and np.allclose(fixed, fixed[::3].repeat(3, 0), atol=1.e-5, rtol=0), 'fixed marginal')
    check((row['support'] <= 0).all(), 'log support')
    row.update(fixed_prob=fixed, source=probability(row['source']),
               support=np.exp(row['support'].astype(float)))
    return row


def predictions(folder, files, arm, frozen):
    totals = {}
    for seed in SEEDS:
        key = f'{arm}_{seed}.npz'
        row = read(folder/key, files[key])
        logit = row.pop('fixed')
        check(np.array_equal(frozen.setdefault(seed, logit), logit), 'changed fixed logits')
        if arm == 'static':
            check(not row['motion'].any(), 'nonzero static motion')
        for k, value in row.items():
            if k not in totals:
                totals[k] = np.zeros_like(value, dtype=float)
            totals[k] += value
        yield str(seed), row
    yield 'mean', {k: v/len(SEEDS) for k, v in totals.items()}


def centre_scores(truth, source, motion):
    """Identity on all valid centres. Motion on true active centres independent of nominations."""
    valid, mask = truth['valid'], truth['mask']
    h = np.where(mask)[0]
    negative = valid & ~mask
    pred = motion.swapaxes(1, 2)[mask]
    distance = np.linalg.norm(pred-truth['displacement'], axis=-1)
    values = dict(source_miss=(h, source[mask] < THRESHOLD),
                  source_false=(np.where(negative)[0], source[negative] >= THRESHOLD),
                  source_brier=(np.where(valid)[0], (source[valid]-mask[valid])**2),
                  motion_mae_m=(h, distance.mean(1)))
    for k, frame in enumerate(FRAMES):
        values[f'motion_{frame}_mae_m'] = h, distance[:, k]
    # Only public depth validity constrains nominations. Pad unused slots with -1.
    picks = score.top_four(np.where(valid, source, -np.inf)[:, None, :])[:, 0]
    picks[np.arange(4) >= valid.sum(1, keepdims=True)] = -1
    rank = score.rank(mask, picks)
    rows = np.flatnonzero(mask.any(1))
    values['source_hit1'] = rows, rank[rows] == 1
    values['source_hit4'] = rows, rank[rows] > 0
    record = dict(source=source, source_picks=picks, source_rank=rank, motion=pred,
                  motion_error_m=distance)
    return values, record


def measurements(code, labels, pairs, truth, prediction):
    risk, active = prediction['risk'].astype(float), prediction['active'].astype(float)
    alarm, flag = risk >= THRESHOLD, active >= THRESHOLD
    values = cs.alarm_values(code, labels['contact'], pairs, alarm)
    support, picks, rank = cs.support_scores(labels['aux'], prediction['support'], alarm)
    values.update(support)
    h = np.indices(code.shape)[0]
    for key, loss in [('brier', (risk-(code > 0))**2), ('active_brier', (active-(code >= 2))**2)]:
        values[key] = h.ravel(), loss.ravel()
        values['original_'+key] = h[:, 0], loss[:, 0]
    for name in ('swap', 'alt'):
        i, a, j, b = pairs[name].T
        values[name+'_win'] = i, risk[i, a] > risk[j, b]
        values[name+'_tie'] = i, risk[i, a] == risk[j, b]
    i, a, j, b = pairs['swap'].T
    left, right = alarm[i, a], alarm[j, b]
    values['swap_reversed'] = i, ~left & right
    values['swap_double'] = i, left & right
    values['swap_quiet'] = i, ~left & ~right
    values['swap_joint4'] = i, left & ~right & (rank[i, a] > 0)
    for name in ('swap', 'release', 'active_alt'):
        i, a, j, b = pairs[name].T
        values[name+'_active_win'] = i, active[i, a] > active[j, b]
        values[name+'_active_tie'] = i, active[i, a] == active[j, b]
        values[name+'_active_flip'] = i, flag[i, a] & ~flag[j, b]
    values['release_active_kept'] = (pairs['release'][:, 0],
                                     values['release_active_flip'][1] & values['release_keep'][1])
    local, record = centre_scores(truth, prediction['source'], prediction['motion'])
    values.update(local)
    record.update(risk=risk, active=active, state=prediction['state'], fixed_prob=prediction['fixed_prob'],
                  alarm=alarm, picks=picks, rank=rank)
    return values, record


def swap_success(pairs, both, component):
    """Do not count the same hazardous endpoint twice when both siblings are legal."""
    endpoints = np.unique(pairs['swap'][both, :2], axis=0)
    h = endpoints[:, 0]
    return dict(endpoints=len(h), histories=len(np.unique(h)), components=len(np.unique(component[h])))


def paired(new, old, current, previous, component):
    """Keep raw component deltas. Invert matched-unit direction for additional error metrics."""
    # Double and quiet are descriptive categories. Neither is a success.
    units = {k: v for k, v in new.items() if k not in ('swap_double', 'swap_quiet')}
    summary, details = cs.paired(units, old, current, previous, component)
    for k in units:
        if k.endswith('_mae_m') or k in ('source_false', 'swap_reversed'):
            for row in (summary[k], details[k]):
                row['gain'], row['loss'] = row['loss'], row['gain']
    return summary, details


def report(train, meta, action, labels, code, sets, truth, component):
    pairs = cs.roster(action, code, sets, component)
    cases = dict(code=code, contact=labels['contact'], aux=labels['aux'], component=component,
                 **truth, **pairs)
    methods, fixed_only, denominators = {}, {}, {}
    frozen, reference, changes, details, comparisons = {}, {}, {}, {}, {}
    for arm in ARMS:
        methods[arm] = {}
        if arm != 'material':
            comparisons[arm], changes[arm] = {}, {}
        for seed, prediction in predictions(train, meta['files'], arm, frozen):
            values, record = measurements(code, labels, pairs, truth, prediction)
            tag = f'{arm}_{seed}'
            if arm == 'static':
                check(np.array_equal(record['source'], cases[f'material_{seed}_source']),
                      'static changed source predictions')
            cases.update({tag+'_'+k: v for k, v in record.items()})
            totals = cs.component_sums(values, component)
            methods[arm][seed], counts, details[tag] = cs.summarize(totals)
            methods[arm][seed]['swap_success'] = swap_success(pairs, values['swap_both'][1], component)
            check(denominators.setdefault('methods', counts) == counts, 'changed denominators')
            if arm == 'material':
                reference[seed] = values, totals
                fixed = record['fixed_prob'] >= THRESHOLD
                base = cs.alarm_values(code, labels['contact'], pairs, fixed)
                fixed_only[seed], counts, details['fixed_'+seed] = cs.summarize(
                    cs.component_sums(base, component))
                check(denominators.setdefault('fixed_only', counts) == counts, 'fixed denominators')
            else:
                new, current = reference[seed]
                comparisons[arm][seed], changes[arm][seed] = paired(
                    new, values, current, totals, component)
            if seed == 'mean':
                print(arm, methods[arm][seed]['micro'], flush=True)
    for seed, logit in frozen.items():
        cases[f'fixed_logit_{seed}'] = logit
    summary = dict(methods=methods, fixed_only=fixed_only, denominators=denominators,
                   paired=comparisons, missing_centres=int((~truth['mask'].any(1)).sum()))
    private = dict(ids=np.unique(component).tolist(), measurements=details)
    return summary, private, changes, cases


def main(out, train, clock, prep, target, owners, group, data):
    component = witness_score.components(group, data)
    pin, meta, action, labels, code, sets, truth = inputs(out, train, clock, prep, target, owners)
    summary, details, changes, cases = report(
        train, meta, action, labels, code, sets, truth, component)
    denom = summary['denominators']['methods']
    check([denom[k]['n'] for k in ('miss', 'false_free', 'false_contact', 'swap_win', 'alt_win',
          'release_keep', 'same_four', 'reverse_four', 'hit4')]
          == [345, 977, 4, 90, 208, 18, 21, 13, 95], 'F3 reference counts')
    files = wide_score.save_private(out, details, changes, cases)
    seal(out, **summary, train=pin, clock=meta['clock'], files=files, script=digest(Path(__file__)),
         sources={k: meta[k] for k in ('public', 'owners', 'target', 'dataset', 'group',
                                         'fixed_from', 'capture', 'field', 'geo', 'steps')},
         seeds=SEEDS, arms=ARMS, components=len(np.unique(component)), frames=FRAMES,
         threshold=THRESHOLD, scope='F3 development OOF only. No execution or permission. '
         'Only done.json is public. All per-component and case files are private.',
         averaging='Mean probabilities, exp(log support) and displacement vectors before scoring. '
         'Micro counts except Brier and MAE means. Macro averages supported component rates. '
         'Leave_one drops one supported component without refitting. Null below two components.',
         decisions='Risk >= 0.5 alarms. Active uses the active marginal. Fixed_only uses the fixed '
         'marginal alone. Original is dispatch 0. Fixed_miss, active_miss and dual_miss count '
         'total alarm misses on fixed alone, active alone and both sources, respectively.',
         pairs='Swap changes history for the same action. Alt changes equal-length actions. '
         'Win requires strictly higher risk at the dangerous endpoint. Both requires both correct. '
         'Double, quiet and reversed are both alarms, neither and only the legal endpoint. '
         'Swap_success counts unique dangerous endpoints, histories and components among both '
         'correct. Swap_joint4 requires both correct and a sampled top-four hit on the dangerous '
         'side, over all swaps. It does not establish a shared material point. '
         'Release goes dual to fixed only. Keep and lose count both alarms and first alarm only. '
         'Active flip requires both active labels correct. Kept also requires both alarms. '
         'Same_four and reverse_four require all four decisions correct when a second action '
         'changes active hazard in the same or opposite direction.',
         localization='Hit1/4 use sampled synchronous positives at frame 48 after ranking all '
         'tiles for each supported candidate. Joint also requires a total alarm. Source_hit1/4 '
         'rank valid depth centres per history with a true active centre. Source_miss and '
         'source_false use 0.5 on active and other valid centres. These identity scores have '
         'no separate probability calibration. Missing_centres counts '
         'histories without a true active centre, retained in alarm and negative metrics.',
         motion='Mean 3D Euclidean displacement error in metres on true active centres. '
         'Past minus current in frame-48 axes, rows in mask order. Earlier visibility unknown.',
         transfers='Material minus control. Signs count component rate differences. Gain and loss '
         'count individual improvements and regressions, reversing direction for errors. '
         'Ties, double and quiet have component differences only.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
