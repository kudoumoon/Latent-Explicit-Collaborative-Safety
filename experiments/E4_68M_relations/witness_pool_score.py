"""M14b. CPU scoring of F3 OOF predictions. OUT MODEL SITE TARGET PREP CLOCK PARENT.

The four dependency receipts are MODEL, SITE, CLOCK and PARENT. Only done.json
is public. Physical masks enter the offline readout audit after prediction.
"""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import SHAPE, SIZE, check, digest
from experiments.E4_68G_relations.feedback import seal
from . import curve_score as cs, material_score as ms, plane_score as ps
from . import quantile_draw as draw, signature_score as ss, signature_targets

ARMS = ('geometry', 'rgb', 'hy', 'shifted')
MODES = ('median', 'rank', 'any', 'action', 'witness', 'noid')
GRID = '5f9b4e92d93bf692ddbea100776c0587048b619b45745ecf7073c1421bf87677'
PAIRED = ('miss', 'active_miss', 'false_free', 'false_contact', 'swap_both', 'alt_both',
          'physical_hit4', 'physical_joint4', 'swap_contrast_joint4', 'active_decisive', 'brier')


def inputs(out, model, site, target, prep, clock, parent):
    pin = ps.pinned(out, model)
    parent_pin, old, panel, pairs = ps.inputs(out, parent, site, target, prep, clock)
    meta = json.loads((model/'done.json').read_bytes())
    check(meta['architecture'] == 'WitnessPool' and meta['arms'] == list(ARMS)
          and meta['modes'] == list(MODES) and meta['seeds'] == list(ms.SEEDS)
          and meta['parent'] == parent_pin == draw.PARENT and meta['grid'] == GRID
          and meta['identity'] == ps.signature_fit.PARENT and meta['labels'] == ps.signature_fit.LABELS
          and meta['target'] == ps.wide.TARGET and meta['owners'] == ps.wide.OWNERS
          and meta['group'] == ps.wide.GROUP and meta['data'] == ps.wide.DATA,
          'pool editions')
    return pin, meta, old, panel, pairs


def validate(row, ref, mode, fold):
    shapes = dict(support=(*SHAPE, SIZE), fixed=SHAPE, risk=SHAPE, source=(SHAPE[0], SIZE),
                  weight=SHAPE[:1], bias=SHAPE[:1])
    for key, shape in shapes.items():
        dtype = np.float64 if key in ('weight', 'bias') else np.float32
        value = row[key]
        check(value.shape == shape and value.dtype == dtype and np.isfinite(value).all(),
              'prediction field '+key)
    for key in ('fixed', 'source'):
        check(np.array_equal(row[key], ref[key]), 'changed '+key)
    if mode == 'median':
        check(np.array_equal(row['support'], ref['support']), 'median support replay')
        check(np.allclose(row['risk'], ref['risk'], atol=1.e-6, rtol=0)
              and np.array_equal(row['risk'] >= ms.THRESHOLD, ref['risk'] >= ms.THRESHOLD),
              'median risk replay')
    q = row['support']
    check((q >= 0).all() and (q <= 1).all() and not q.swapaxes(1, 2)[~ref['valid']].any(),
          'unsupported location or mass')
    check(((row['risk'] >= 0) & (row['risk'] <= 1)).all(), 'risk bounds')
    check((row['weight'] >= 0).all(), 'nonmonotone calibration')
    for key in ('weight', 'bias'):
        check(all(np.unique(row[key][fold == k]).size == 1 for k in range(4)), 'fold law '+key)


def readout(fixed, peak, weight, bias):
    conditional = ms.probability(weight[:, None]*peak + bias[:, None])
    return fixed + (1-fixed)*conditional


def audit(row, local):
    """Use the original per-history law for every mask, including the zero peak."""
    fixed = ms.probability(row['fixed'])
    q = row['support']
    pos = local == 1
    peaks = dict(full=q.max(-1), only=q.max(-1, where=pos, initial=0.),
                 removed=q.max(-1, where=~pos, initial=0.),
                 separated=q.max(-1, where=local == 0, initial=0.),
                 empty=np.zeros_like(fixed))
    result = dict(fixed=fixed)
    for name, peak in peaks.items():
        result[name] = readout(fixed, peak, row['weight'], row['bias'])
        if name != 'empty':
            result[name+'_peak'] = peak
    check(np.allclose(result['full'], row['risk'], atol=1.e-6, rtol=0)
          and np.array_equal(result['full'] >= ms.THRESHOLD, row['risk'] >= ms.THRESHOLD),
          'risk replay')
    result['risk'] = row['risk']
    return result


def predictions(model, meta, arm, mode, refs, panel):
    totals = {}
    for seed in ms.SEEDS:
        name = f'{arm}_{mode}_{seed}.npz'
        check(digest(model/name) == meta['files'][name], name+' hash')
        with np.load(model/name) as z:
            row = {k: z[k] for k in ('support', 'fixed', 'source', 'risk', 'weight', 'bias')}
        validate(row, refs[seed], mode, panel['fold'])
        values = audit(row, panel['local'])
        values['support'] = row['support']
        for key, val in values.items():
            if key not in totals:
                totals[key] = np.zeros_like(val, dtype=float)
            totals[key] += val
        yield str(seed), dict(**values, weight=row['weight'], bias=row['bias'])
    mean = {k: v/len(ms.SEEDS) for k, v in totals.items()}
    check(np.array_equal(mean['full'] >= ms.THRESHOLD, mean['risk'] >= ms.THRESHOLD),
          'ensemble threshold replay')
    yield 'mean', mean


def measurements(panel, pairs, row, fields):
    code = panel['code']
    values = ss.measurements(panel, pairs, row['risk'], fields)
    alarms = {k: row[k] >= ms.THRESHOLD for k in
              ('risk', 'fixed', 'only', 'removed', 'separated', 'empty')}
    decisive = alarms['risk'] & alarms['only'] & ~alarms['removed']
    for label, mask in [('active', code == 2), ('danger', code > 0), ('legal', code == 0)]:
        h = np.where(mask)[0]
        for key, alarm in alarms.items():
            values[f'{label}_{key}_alarm'] = h, alarm[mask]
        values[label+'_decisive'] = h, decisive[mask]
        values[label+'_zero'] = h, fields['positive'][mask] == 0
    return values


def compare(new, old, component):
    left, right = ({k: row[k] for k in PAIRED} for row in (new, old))
    result, _ = ms.paired(left, right, cs.component_sums(left, component),
                          cs.component_sums(right, component), component)
    return {k: {key: v[key] for key in ('gain', 'loss', 'macro_delta')} for k, v in result.items()}


def exchange(panel, pairs, cases, arm, mode, law):
    """Change only the activity readout. Keep input arm, prediction folds and seeds paired."""
    grouped = []
    for seed in ms.SEEDS:
        tag = f'{arm}_{mode}_{seed}_'
        ref = f'{arm}_{law}_{seed}_'
        fixed = cases[f'fixed_{seed}']
        row = {key: readout(fixed, cases[tag+key+'_peak'], cases[ref+'weight'], cases[ref+'bias'])
               for key in ('full', 'only', 'removed', 'separated')}
        row['empty'] = cases[ref+'empty']
        row['fixed'] = fixed
        row['risk'] = row.pop('full')
        grouped.append(row)
    mean = {k: np.mean([r[k] for r in grouped], axis=0) for k in grouped[0]}
    base = f'{arm}_{mode}_mean_'
    fields = {k: cases[base+k] for k in ('positive', 'rank', 'physical_rank', 'contrast_rank',
                                          'top_count', 'boundary_tie')}
    values = measurements(panel, pairs, mean, fields)
    keys = (*PAIRED, 'active_only_alarm', 'active_removed_alarm', 'active_empty_alarm',
            'active_separated_alarm', 'swap_win', 'swap_double', 'swap_quiet')
    totals = cs.component_sums({k: values[k] for k in keys}, panel['component'])
    stat, _, _ = cs.summarize(totals)
    return {k: stat[k] for k in ('micro', 'macro')}


def main(out, model, site, target, prep, clock, parent):
    pin, meta, old, panel, pairs = inputs(out, model, site, target, prep, clock, parent)
    component = panel['component']
    cases = {k: panel[k] for k in ('code', 'contact', 'component', 'fold', 'local', 'aux')}
    cases.update(pairs)
    methods, units, frozen, exchanged = {}, {}, {}, {}
    denominators = None
    for arm in ARMS:
        refs = {}
        for seed in ms.SEEDS:
            with draw.check_npz(parent, old, arm, seed) as z:
                refs[seed] = {k: z[k] for k in ('source', 'fixed', 'support', 'valid', 'risk')}
            for k in ('fixed', 'source', 'valid'):
                ref = refs[seed][k]
                check(np.array_equal(frozen.setdefault((k, seed), ref), ref), 'changed parent '+k)
        methods[arm] = {}
        for mode in MODES:
            methods[arm][mode] = {}
            for seed, row in predictions(model, meta, arm, mode, refs, panel):
                fields = ss.evidence(panel, pairs, row.pop('support'))
                values = measurements(panel, pairs, row, fields)
                stat, counts, _ = cs.summarize(cs.component_sums(values, component))
                if denominators is None:
                    denominators = counts
                check(counts == denominators, 'changed denominators')
                methods[arm][mode][seed] = {k: stat[k] for k in ('micro', 'macro')}
                units[arm, mode, seed] = {k: values[k] for k in PAIRED}
                tag = f'{arm}_{mode}_{seed}_'
                cases['fixed_'+seed] = row['fixed']
                if seed != 'mean':
                    for k in ('weight', 'bias', 'full_peak', 'only_peak', 'removed_peak', 'separated_peak'):
                        cases[tag+k] = row[k]
                for k in ('risk', 'only', 'removed', 'separated', 'empty'):
                    cases[tag+k] = row[k]
                for k in ('picks', 'mass', 'positive', 'rank', 'physical_rank', 'contrast_rank',
                          'top_count', 'boundary_tie'):
                    cases[tag+k] = fields[k]
            print(arm, mode, methods[arm][mode]['mean']['micro'], flush=True)
        exchanged[arm] = {}
        for other in ('action', 'rank'):
            for mode, law in (('witness', other), (other, 'witness')):
                exchanged[arm].setdefault(mode, {})[law] = exchange(panel, pairs, cases, arm, mode, law)
    paired = dict(witness={}, hy={})
    for (arm, mode, seed), values in units.items():
        if mode != 'witness':
            paired['witness'].setdefault(arm, {}).setdefault(mode, {})[seed] = compare(
                units[arm, 'witness', seed], values, component)
        if arm != 'hy':
            paired['hy'].setdefault(arm, {}).setdefault(mode, {})[seed] = compare(
                units['hy', mode, seed], values, component)
    files = {'cases.npz': signature_targets.save(out, 'cases.npz', **cases)}
    seal(out, train=pin, parent=draw.PARENT, grid=GRID, site=ps.probe_edit.SITE,
         clock=ps.ray_score.CLOCK, target=ps.wide.TARGET, public=ps.witness_score.PUBLIC,
         script=digest(Path(__file__)), files=files, arms=ARMS, modes=MODES, seeds=ms.SEEDS,
         threshold=ms.THRESHOLD, methods=methods, paired=paired, denominators=denominators,
         exchanged=exchanged,
         scope='F3 development OOF. No execution. Readout sensitivity only. No causal inference.',
         scoring='Separate fold laws. Mean probabilities before threshold. Positive mean support '
         'ranked by mass then site index. Physical hits require certified penetration, joint adds '
         'alarm. Swap joint requires both decisions. Contrast also requires certified separation '
         'at that site on the legal side. Active denotes 54 active-only dangers. Fixed is the '
         'fixed branch alone. Empty retains the active intercept at zero support. Only keeps '
         'certified penetration, removed keeps its complement including unknowns, separated '
         'keeps certified separation. Decisive requires full and only alarms with removed quiet. '
         'Micro counts except mean Brier. Macro averages supported component rates. '
         'Exchanged indexes arm, support mode, then calibration donor. Mean probabilities only. '
         'Paired compares witness to each mode within arm and HY to each arm within mode. '
         'Gain and loss count improved and worsened units. Macro delta uses raw differences.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
