"""M10. Matched OOF comparison of frozen representational probes.

python -B -m experiments.E4_68M_relations.probe_score OUT MODEL CLOCK PREP TARGET OWNERS GROUP DATA MATERIAL EFFECT
"""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import curve_score as cs, material_score as ms, effect_score as es, wide_score
from .curve_fit import pinned
from .transport_score import risk_values

ARMS = ('rank', 'endpoint', 'teacher', 'geometry', 'misplaced', 'broadcast')
READOUTS = ('fixed_law_risk', 'static_risk')


def checks(out, model, parent, ref):
    meta = json.loads((model/'done.json').read_bytes())
    pin = pinned(out, model)
    expected = dict(effect=ref, architecture='Probe', parameters=297, arms=list(ARMS),
                    **{k: parent[k] for k in es.COMMON})
    check(all(meta[k] == v for k, v in expected.items()), 'probe input editions')
    return pin, meta


def probe_outputs(path, row):
    with np.load(path) as z:
        peak = z['support'].max(-1)
        scores = {k: z[k] for k in READOUTS}
    for p in scores.values():
        check(p.dtype == np.float32 and p.shape == row['risk'].shape and np.isfinite(p).all()
              and (p <= 1.).all() and (p+1.e-6 >= row['fixed_prob']).all(), 'probe risk')
    return dict(peak=peak, **scores)


def predictions(model, meta, effect, parent, arm, frozen):
    records = []
    prior = arm if arm in ARMS[3:] else 'effect'
    ref = arm == 'effect'
    loc, manifest = (effect, parent) if ref else (model, meta)
    for seed, row in ms.predictions(loc, manifest['files'], arm, frozen):
        if seed != 'mean':
            fname = f'{arm}_{seed}.npz'
            if ref:
                with np.load(loc/fname) as z:
                    extra = dict(peak=z['support'].max(-1))
            else:
                key = f'{prior}_{seed}.npz'
                check(digest(effect/key) == parent['files'][key], 'parent hash')
                with np.load(effect/key) as z:
                    check(np.array_equal(z['fixed'], frozen[int(seed)])
                          and np.array_equal(ms.probability(z['source']), row['source']),
                          'changed fixed or membership')
                extra = probe_outputs(loc/fname, row)
            records.append(extra)
        else:
            extra = {k:np.mean([r[k] for r in records], axis=0, dtype=float) for k in records[0]}
        yield seed, row, extra


def ordering(peak, pairs):
    scores = {}
    for name in ('swap', 'alt', 'release'):
        i, a, j, b = pairs[name].T
        x, y = peak[i, a], peak[j, b]
        scores[name+'_peak_win'] = i, x > y
        scores[name+'_peak_tie'] = i, x == y
    return scores


def compare(code, labels, pairs, risk):
    # Replacing the law or motion changes total risk. Never assign the learned motion's
    # nominations to a static intervention for which only risk was archived.
    out = cs.alarm_values(code, labels['contact'], pairs, risk >= ms.THRESHOLD)
    h = np.indices(code.shape)[0]
    out['brier'] = h.ravel(), ((risk.astype(float)-(code > 0))**2).ravel()
    for name in ('swap', 'alt'):
        i, a, j, b = pairs[name].T
        out[name+'_win'] = i, risk[i, a] > risk[j, b]
        out[name+'_tie'] = i, risk[i, a] == risk[j, b]
    return out


def main(out, model, clock, prep, target, owners, group, data, material, effect):
    component = ms.witness_score.components(group, data)
    ref, old, action, labels, code, sets, truth = ms.inputs(out, material, clock, prep, target, owners)
    upstream, parent = es.manifest(out, effect, old)
    pin, meta = checks(out, model, parent, upstream)
    pairs = cs.roster(action, code, sets, component)
    cases = dict(code=code, contact=labels['contact'], aux=labels['aux'], component=component,
                 **truth, **pairs)
    frozen, methods, details, comparisons, changes, reference = {}, {}, {}, {}, {}, {}
    denominators, controls = {}, {}
    for arm in (*ARMS, 'effect'):
        methods[arm] = {}
        if arm != 'rank':
            comparisons[arm], changes[arm] = {}, {}
        for seed, row, extra in predictions(model, meta, effect, parent, arm, frozen):
            tag = f'{arm}_{seed}'
            values, info = ms.measurements(code, labels, pairs, truth, row)
            values.update(risk_values(code, labels['contact'], pairs, info['risk'], info['rank']))
            values.update(ordering(extra['peak'], pairs))
            cases.update({tag+'_'+k:v for k, v in {**info, **extra}.items()})
            totals = cs.component_sums(values, component)
            stat, counts, details[tag] = cs.summarize(totals)
            check(denominators.setdefault('methods', counts) == counts, 'unmatched counts')
            stat['swap_success'] = ms.swap_success(pairs, values['swap_both'][1], component)
            methods[arm][seed] = stat
            if arm == 'rank':
                reference[seed] = values, totals
            else:
                new, current = reference[seed]
                comparisons[arm][seed], changes[arm][seed] = ms.paired(
                    new, values, current, totals, component)
            for key in READOUTS if arm in ARMS else ():
                audit = compare(code, labels, pairs, extra[key])
                grouped = cs.component_sums(audit, component)
                stat, counts, details[tag+'_'+key] = cs.summarize(grouped)
                check(denominators.setdefault('controls', counts) == counts, 'readout counts')
                controls.setdefault(key, {}).setdefault(arm, {})[seed] = stat
            if seed == 'mean':
                print(arm, methods[arm][seed]['micro'], flush=True)
    for seed, value in frozen.items():
        cases[f'fixed_logit_{seed}'] = value
    denom = denominators['methods']
    check([denom[k]['n'] for k in ('miss','false_free','false_contact','swap_peak_win',
           'alt_peak_win','release_peak_win','hit4')] == [345,977,4,90,208,18,95], 'F3 roster')
    files = wide_score.save_private(out, dict(ids=np.unique(component).tolist(), measurements=details),
                                    changes, cases)
    seal(out, methods=methods, controls=controls, denominators=denominators, paired=comparisons,
         files=files, train=pin, effect=upstream, material=ref, clock=meta['clock'],
         script=digest(Path(__file__)), arms=ARMS, seeds=ms.SEEDS, threshold=ms.THRESHOLD,
         scope='F3 train-side OOF only. No execution. Only done.json is public.',
         scoring='Average across seeds after spatial maximum of log support for peak comparisons. '
         'Average probabilities for alarms, centre support for nominations. Strict wins. '
         'Effect is the frozen parent. Paired compares rank to each arm. Fixed_law_risk '
         'uses parent calibration. Static_risk uses zero displacement with the new law. '
         'Neither control changes fixed source or infers a new contact label.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
