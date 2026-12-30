"""M8b. Compare material path mixtures against frozen readout changes and fitted controls.

python -B -m experiments.E4_68M_relations.transport_score OUT MODEL CLOCK PREP TARGET OWNERS GROUP DATA MATERIAL

Only done.json is public. This program never trains, selects a seed or fits a threshold.
"""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import curve_score as cs, material_score as ms, ray_motion, wide_score
from .curve_fit import pinned
from .transport_basis import ARMS, PATHS, TRAINED

INTERVENTIONS = tuple(a for a in ARMS if a not in TRAINED)
COMMON = ('pin', 'order', 'owners', 'target', 'public', 'group', 'dataset', 'clock',
          'capture', 'fixed_from', 'cache', 'seeds', 'steps')


def manifest(out, model, material):
    """Require the same development roster, fixed predictor, cache and supervision as M7b."""
    pin = pinned(out, model)
    meta = json.loads((model/'done.json').read_bytes())
    expected = dict(architecture='Transport', arms=list(ARMS), paths=list(PATHS),
                    **{k: material[k] for k in COMMON})
    check(all(meta.get(k) == v for k, v in expected.items())
          and {f'{a}_{s}.npz' for a in ARMS for s in ms.SEEDS} <= meta['files'].keys(),
          'transport training identity')
    return pin, meta


def paths(prep, valid):
    """Recreate possible current-to-past motions from public measurements alone."""
    with np.load(prep/'public.npz') as src:
        measured = ray_motion.estimate(src)
    check(np.array_equal(valid, measured.valid), 'centre validity')
    available = np.stack([valid, *[measured.mask[p] for p in PATHS[1:]]], -1)
    moving = [measured.motion[p] for p in PATHS[1:]]
    motion = np.stack([np.zeros_like(moving[0]), *moving], 2).transpose(0, 3, 2, 1, 4)
    return available, np.where(available[..., None, None], motion, 0.).astype(np.float32)


def extra(path, row, arm, basis, saved):
    """M7b loader verifies the file hash and standard fields before this call."""
    with np.load(path) as z:
        source, weights, risk = z['source'], z['weights'], z['fixed_law_risk']
    available, motion = basis
    check(weights.shape == available.shape and weights.dtype == np.float32
          and np.isfinite(weights).all() and (weights >= 0.).all() and not weights[~available].any()
          and np.allclose(weights.sum(-1), available[..., 0], atol=1.e-6, rtol=0),
          'invalid path mass')
    check(risk.shape == row['risk'].shape and risk.dtype == np.float32
          and np.isfinite(risk).all() and (risk >= 0.).all() and (risk <= 1.).all()
          and (risk+1.e-6 >= row['fixed_prob']).all(), 'frozen risk or fixed floor')
    expected = (weights[..., None, None]*motion).sum(2).transpose(0, 2, 1, 3)
    check(np.allclose(expected, row['motion'], atol=1.e-5, rtol=1.e-6), 'motion replay')
    if arm in TRAINED:
        check(np.array_equal(risk, row['risk']), 'changed law for trained arm')
        if arm == 'transport':
            saved.update(source=source, weights=weights, motion=row['motion'])
    else:
        check(np.array_equal(saved['source'], source), 'changed membership')
        if arm == 'collapsed':
            check(np.array_equal(saved['weights'], weights)
                  and np.array_equal(saved['motion'], row['motion']), 'changed collapse inputs')
        if arm == 'static':
            check(not weights[..., 1:].any(), 'nonstatic mass')
    return risk


def predictions(model, files, arm, frozen, basis, saved):
    """Average seed probabilities, and keep the frozen law separate from the fitted law."""
    fixed_law = []
    for seed, row in ms.predictions(model, files, arm, frozen):
        if seed == 'mean':
            risk = np.mean(fixed_law, axis=0, dtype=float)
        else:
            risk = extra(model/f'{arm}_{seed}.npz', row, arm, basis, saved.setdefault(seed, {}))
            fixed_law.append(risk)
        yield seed, row, risk


def risk_values(code, contact, pairs, risk, rank):
    """Total risk only. A fixed-law intervention does not export a new active marginal."""
    alarm = risk >= ms.THRESHOLD
    values = cs.alarm_values(code, contact, pairs, alarm)
    history = np.indices(code.shape)[0]
    errors = (risk.astype(float)-(code > 0))**2
    values['brier'] = history.ravel(), errors.ravel()
    values['original_brier'] = history[:, 0], errors[:, 0]
    for name in ('swap', 'alt'):
        i, a, j, b = pairs[name].T
        values[name+'_win'] = i, risk[i, a] > risk[j, b]
        values[name+'_tie'] = i, risk[i, a] == risk[j, b]
    i, a, j, b = pairs['swap'].T
    left, right = alarm[i, a], alarm[j, b]
    values['swap_double'] = i, left & right
    values['swap_quiet'] = i, ~left & ~right
    values['swap_reversed'] = i, ~left & right
    values['swap_hit4'] = i, rank[i, a] > 0
    values['swap_joint4'] = i, left & ~right & (rank[i, a] > 0)
    original = a == 0
    for name in ('swap_both', 'swap_win', 'swap_tie', 'swap_hit4', 'swap_joint4'):
        values['original_'+name] = i[original], values[name][1][original]
    return values


def report(model, meta, material, older, basis, action, labels, code, sets, truth, component):
    pairs = cs.roster(action, code, sets, component)
    cases = dict(code=code, contact=labels['contact'], aux=labels['aux'], component=component,
                 **truth, **pairs)
    methods, fixed_only, denominators, interventions = {}, {}, {}, {}
    frozen, saved, reference, changes, details, comparisons = {}, {}, {}, {}, {}, {}
    for arm in (*ARMS, 'material'):
        methods[arm] = {}
        if arm != 'transport':
            comparisons[arm], changes[arm] = {}, {}
        if arm in INTERVENTIONS:
            interventions[arm] = {}
        if arm == 'material':
            stream = ((seed, row, None)
                      for seed, row in ms.predictions(material, older['files'], arm, frozen))
        else:
            stream = predictions(model, meta['files'], arm, frozen, basis, saved)
        for seed, row, risk in stream:
            values, record = ms.measurements(code, labels, pairs, truth, row)
            base = risk_values(code, labels['contact'], pairs, record['risk'], record['rank'])
            values.update(base)
            tag = f'{arm}_{seed}'
            cases.update({tag+'_'+k: v for k, v in record.items()})
            totals = cs.component_sums(values, component)
            methods[arm][seed], counts, details[tag] = cs.summarize(totals)
            methods[arm][seed]['swap_success'] = ms.swap_success(
                pairs, values['swap_both'][1], component)
            check(denominators.setdefault('methods', counts) == counts, 'changed denominators')
            if arm == 'transport':
                reference[seed] = values, totals
                fixed = record['fixed_prob'] >= ms.THRESHOLD
                fixed_stats = cs.alarm_values(code, labels['contact'], pairs, fixed)
                fixed_only[seed], counts, details['fixed_'+seed] = cs.summarize(
                    cs.component_sums(fixed_stats, component))
                check(denominators.setdefault('fixed_only', counts) == counts, 'fixed denominators')
            else:
                new, current = reference[seed]
                comparisons[arm][seed], changes[arm][seed] = ms.paired(
                    new, values, current, totals, component)
            if arm in INTERVENTIONS:
                cases[tag+'_fixed_law_risk'] = risk
                test = risk_values(code, labels['contact'], pairs, risk, record['rank'])
                grouped = cs.component_sums(test, component)
                stat, counts, details[tag+'_fixed_law'] = cs.summarize(grouped)
                check(denominators.setdefault('fixed_law', counts) == counts, 'frozen denominators')
                # Only risk was re-read, so no claims about changes in active marginal or identity.
                diffs, changes[tag+'_fixed_law'] = ms.paired(
                    {k: new[k] for k in test}, test, {k: current[k] for k in test}, grouped, component)
                interventions[arm][seed] = dict(**stat, paired=diffs)
            if seed == 'mean':
                print(arm, methods[arm][seed]['micro'], flush=True)
    for seed, logit in frozen.items():
        cases[f'fixed_logit_{seed}'] = logit
    summary = dict(methods=methods, fixed_only=fixed_only, denominators=denominators,
                   paired=comparisons, fixed_law=interventions,
                   missing_centres=int((~truth['mask'].any(1)).sum()))
    private = dict(ids=np.unique(component).tolist(), measurements=details)
    return summary, private, changes, cases


def main(out, model, clock, prep, target, owners, group, data, material):
    component = ms.witness_score.components(group, data)
    ref, older, action, labels, code, sets, truth = ms.inputs(
        out, material, clock, prep, target, owners)
    pin, meta = manifest(out, model, older)
    basis = paths(prep, truth['valid'])
    summary, details, changes, cases = report(
        model, meta, material, older, basis, action, labels, code, sets, truth, component)
    denom = summary['denominators']['methods']
    check([denom[k]['n'] for k in ('miss', 'false_free', 'false_contact', 'swap_win', 'alt_win',
          'release_keep', 'same_four', 'reverse_four', 'hit4', 'original_swap_both')]
          == [345, 977, 4, 90, 208, 18, 21, 13, 95, 26], 'F3 reference counts')
    files = wide_score.save_private(out, details, changes, cases)
    seal(out, **summary, train=pin, material=ref, clock=meta['clock'], files=files,
         script=digest(Path(__file__)), sources={k: meta[k] for k in COMMON},
         seeds=ms.SEEDS, arms=ARMS, paths=PATHS, components=len(np.unique(component)),
         frames=ms.FRAMES, threshold=ms.THRESHOLD,
         scope='F3 development OOF only. No execution or permission. Only done.json is public.',
         averaging='Average seed probabilities, support and displacement before scoring. '
         'Micro counts except Brier and MAE means. Macro averages supported component rates. '
         'Leave_one omits each supported component without refitting. Null below two components.',
         decisions='Risk >= 0.5 alarms. Original is dispatch 0. Fixed_miss, active_miss, '
         'dual_miss are total misses on fixed only, active only and both sources.',
         pairs='Swap varies history under one action. Alt varies equal-length actions. Win '
         'requires strict ordering. Both requires both alarms correct. Swap_hit4 requires a '
         'synchronous positive in the dangerous side nominations. Joint4 requires both and '
         'a hit. Swap_success deduplicates dangerous endpoints. Release goes dual to fixed only.',
         localization='M7b scores on valid centres and sampled synchronous positives. '
         'Motion error is on true active centres against privileged past positions. '
         'Hypothesis weights are not calibrated posteriors or proof of visibility.',
         controls='Methods include M7b material, trained controls and readout changes with '
         'separate train-fold calibration. Fixed_law reuses the full Transport calibration '
         'for four interventions with identical membership and fixed logits. '
         'Paired differences are Transport minus comparator. Signs refer to raw rates, '
         'gains and losses to improvements and regressions at matched units.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
