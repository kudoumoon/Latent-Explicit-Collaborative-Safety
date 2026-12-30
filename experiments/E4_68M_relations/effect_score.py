"""M9b. Score sealed F3 predictions and mirror-teacher errors on CPU.

python -B -m experiments.E4_68M_relations.effect_score OUT MODEL CLOCK PREP TARGET OWNERS GROUP DATA MATERIAL

OUT/dependencies pins MODEL, CLOCK and MATERIAL receipts. Only done.json is public.
"""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import curve_score as cs, material_score as ms, material_sweep, ray_motion, wide_score
from .curve_fit import pinned
from .transport_score import COMMON as BASE_FIELDS, risk_values

ARMS = ('effect', 'geometry', 'misplaced', 'broadcast', 'nochange', 'peak', 'terminal', 'static')
COMMON = (*BASE_FIELDS, 'field', 'geo')


def manifest(out, model, material):
    pin = pinned(out, model)
    meta = json.loads((model/'done.json').read_bytes())
    expected = dict(architecture='Effect', arms=list(ARMS), **{k: material[k] for k in COMMON})
    check(all(meta.get(k) == v for k, v in expected.items())
          and {f'{a}_{s}.npz' for a in ARMS for s in ms.SEEDS} <= meta['files'].keys(),
          'effect training identity')
    return pin, meta


def teacher(point, past, action, mask):
    """Independent float64 sweep of active centres only, on the shared one-second clock."""
    check(point.shape == (*mask.shape, 3) and past.shape == (len(mask), 3, mask.shape[1], 3)
          and action.shape[0] == len(mask) and mask.dtype == bool
          and np.array_equal(action, action[::3].repeat(3, 0))
          and np.array_equal(mask, mask[::3].repeat(3, 0))
          and np.array_equal(point, point[::3].repeat(3, 0)), 'teacher triples')
    target = np.zeros((*action.shape[:2], mask.shape[1]), dtype=float)
    for h, sites in enumerate(mask):
        if not sites.any():
            continue
        current = point[h, sites, None]
        # The three earlier timestamps are ordered 24, 36, 42 in the archive.
        mirror = 2*current - past[h].transpose(1, 0, 2)[sites, ::-1]
        trail = np.concatenate((current, mirror), axis=1)
        gap = material_sweep.sweep(trail, action[h])
        target[h, :, sites] = ms.probability(-gap/material_sweep.RADIUS)
    check(np.isfinite(target).all(), 'nonfinite mirror target')
    return target


def targets(prep, clock, truth):
    """Use the same inputs already hash-checked by ms.inputs. No future scoring fields."""
    with np.load(prep/'public.npz') as src:
        measured = ray_motion.estimate(src)
    check(np.array_equal(measured.valid, truth['valid']), 'teacher validity')
    with np.load(clock/'material.npz') as raw:
        return teacher(measured.point, raw['past'], measured.action, truth['mask'])


def local_errors(support, target, valid):
    """Max over common measured sites after differencing signed errors within triples."""
    h, a, n = support.shape
    check(h % 3 == 0 and support.shape == target.shape and valid.shape == (h, n)
          and valid.dtype == bool and valid.any(1).all()
          and np.array_equal(valid, valid[::3].repeat(3, 0)), 'local centre alignment')
    error = np.where(valid[:, None], support-target, 0.)
    triples = error.reshape(-1, 3, a, n)
    difference = triples - np.roll(triples, 1, axis=1)
    return dict(level=np.square(error).max(-1),
                change=np.square(difference).max(-1).reshape(h, a))


def local_summary(errors, component):
    """These continuous losses are neither counts nor Brier scores."""
    check(np.array_equal(component, component[::3].repeat(3)), 'cross-component triple')
    result = {}
    for key, values in errors.items():
        check(len(values) == len(component) and np.isfinite(values).all(), 'local error')
        h = np.repeat(np.arange(len(component)), values.shape[1])
        n, total = cs.component_sums({key: (h, values.ravel())}, component)[key]
        result[key] = dict(n=values.size, mean=float(values.mean()),
                           macro=float(np.mean(total/n)), leave_one=cs.leave_one(n, total))
    return result


def static_risk(path, row):
    """Static files were hash checked in ms.predictions. Only total risk is re-read."""
    with np.load(path) as z:
        risk = z['fixed_law_risk']
    check(risk.shape == row['risk'].shape and risk.dtype == np.float32
          and np.isfinite(risk).all() and (risk >= 0.).all() and (risk <= 1.).all()
          and (risk+1.e-6 >= row['fixed_prob']).all(), 'frozen risk or fixed floor')
    return risk


def report(model, meta, material, older, target, action, labels, code, sets, truth, component):
    pairs = cs.roster(action, code, sets, component)
    cases = dict(code=code, contact=labels['contact'], aux=labels['aux'], component=component,
                 **truth, **pairs)
    methods, fixed_only, denominators, local = {}, {}, {}, {}
    frozen, reference, comparisons, changes, details = {}, {}, {}, {}, {}
    static, risks = {}, []
    for arm in (*ARMS, 'material'):
        methods[arm], local[arm] = {}, {}
        if arm != 'effect':
            comparisons[arm], changes[arm] = {}, {}
        folder, receipt = (material, older) if arm == 'material' else (model, meta)
        for seed, row in ms.predictions(folder, receipt['files'], arm, frozen):
            tag = f'{arm}_{seed}'
            values, record = ms.measurements(code, labels, pairs, truth, row)
            values.update(risk_values(code, labels['contact'], pairs, record['risk'], record['rank']))
            errors = local_errors(row['support'], target, truth['valid'])
            local[arm][seed] = local_summary(errors, component)
            cases.update({tag+'_'+k: v for k, v in record.items()})
            cases.update({tag+'_local_'+k: v for k, v in errors.items()})
            totals = cs.component_sums(values, component)
            methods[arm][seed], counts, details[tag] = cs.summarize(totals)
            methods[arm][seed]['swap_success'] = ms.swap_success(
                pairs, values['swap_both'][1], component)
            check(denominators.setdefault('methods', counts) == counts, 'changed denominators')
            if arm == 'effect':
                reference[seed] = values, totals
                fixed = record['fixed_prob'] >= ms.THRESHOLD
                base = cs.alarm_values(code, labels['contact'], pairs, fixed)
                fixed_only[seed], counts, details['fixed_'+seed] = cs.summarize(
                    cs.component_sums(base, component))
                check(denominators.setdefault('fixed_only', counts) == counts, 'fixed denominators')
            else:
                new, current = reference[seed]
                comparisons[arm][seed], changes[arm][seed] = ms.paired(
                    new, values, current, totals, component)
            if arm == 'static':
                check(np.array_equal(record['source'], cases[f'effect_{seed}_source']),
                      'static changed source predictions')
                if seed == 'mean':
                    risk = np.mean(risks, axis=0, dtype=float)
                else:
                    risk = static_risk(model/(tag+'.npz'), row)
                    risks.append(risk)
                cases[tag+'_fixed_law_risk'] = risk
                test = risk_values(code, labels['contact'], pairs, risk, record['rank'])
                grouped = cs.component_sums(test, component)
                stat, counts, details[tag+'_fixed_law'] = cs.summarize(grouped)
                check(denominators.setdefault('fixed_law', counts) == counts, 'frozen denominators')
                diffs, changes[tag+'_fixed_law'] = ms.paired(
                    {k: new[k] for k in test}, test, {k: current[k] for k in test}, grouped, component)
                static[seed] = dict(**stat, paired=diffs)
            if seed == 'mean':
                print(arm, methods[arm][seed]['micro'], local[arm][seed], flush=True)
    for seed, logit in frozen.items():
        cases[f'fixed_logit_{seed}'] = logit
    summary = dict(methods=methods, fixed_only=fixed_only, denominators=denominators,
                   paired=comparisons, fixed_law={'static': static}, local=local,
                   missing_centres=int((~truth['mask'].any(1)).sum()))
    return summary, dict(ids=np.unique(component).tolist(), measurements=details), changes, cases


def main(out, model, clock, prep, target, owners, group, data, material):
    component = ms.witness_score.components(group, data)
    ref, older, action, labels, code, sets, truth = ms.inputs(
        out, material, clock, prep, target, owners)
    pin, meta = manifest(out, model, older)
    mirror = targets(prep, clock, truth)
    summary, details, changes, cases = report(
        model, meta, material, older, mirror, action, labels, code, sets, truth, component)
    denom = summary['denominators']['methods']
    check([denom[k]['n'] for k in ('miss', 'false_free', 'false_contact', 'swap_win', 'alt_win',
          'release_keep', 'same_four', 'reverse_four', 'hit4', 'original_swap_both')]
          == [345, 977, 4, 90, 208, 18, 21, 13, 95, 26], 'F3 reference counts')
    files = wide_score.save_private(out, details, changes, cases)
    seal(out, **summary, train=pin, material=ref, clock=meta['clock'], files=files,
         script=digest(Path(__file__)), sources={k: meta[k] for k in COMMON},
         seeds=ms.SEEDS, arms=ARMS, components=len(np.unique(component)),
         frames=ms.FRAMES, threshold=ms.THRESHOLD,
         scope='F3 development OOF only. No execution or permission. Only done.json is public.',
         averaging='Mean probabilities, exp(log support) and displacement vectors before scoring. '
         'Micro counts except Brier and MAE means. Macro averages supported component rates. '
         'Leave_one omits each supported component without refitting. Null below two components.',
         decisions='Risk >= 0.5 alarms. Original is dispatch 0. Fixed_miss, active_miss and '
         'dual_miss count total misses on fixed alone, active alone and both sources.',
         pairs='Swap changes history under one action. Alt varies equal-length actions. '
         'Win requires strict ordering. Both requires both decisions correct. Swap_hit4 requires '
         'a synchronous positive in the dangerous side nominations. Swap_joint4 also requires '
         'both decisions correct. Swap_success deduplicates dangerous endpoints.',
         controls='The eight M9 arms and M7b material share fixed logits. Static removes motion '
         'and recalibrates. Fixed_law uses the original Effect calibration on static scores. '
         'Paired differences are Effect minus comparator. Gains and losses count individual '
         'improvements and regressions. Component signs refer to raw rate differences.',
         local_definition='Level is the largest squared error across valid centres per action. '
         'Target is active identity times sigmoid of negative mirrored gap divided by radius. '
         'Change differences signed errors at the same site before taking the squared maximum. '
         'Rows compare histories 0-2, 1-0 and 2-1 in each triple. All 34 actions enter. '
         'The independent CPU float64 sweep uses past positions, not measured future outcomes. '
         'Mean scores the ensemble support, not the average of three losses.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
